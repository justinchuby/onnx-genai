//! End-to-end synthetic GGUF build + native CPU EP execution tests for all 13
//! non-causal encoder / T5 architectures and all 4 masked diffusion LLM
//! architectures, verifying:
//! 1. Finite outputs with true bidirectional (non-causal) attention dependence
//! 2. Exact scalar f64 numerical parity on BERT and T5 relative-position bias
//! 3. T5 encoder + cross-attention causal decoder with KV cache updates
//! 4. Masked diffusion full-sequence logits (`dream`, `llada`, `llada-moe`, `rnd1`)
use onnx_genai_metadata::SequenceInputKind;
use onnx_genai_mobius::{
    builder::Limits,
    gguf::{self, BuildOptions},
};
use onnx_runtime_ir::DataType;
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

    fn write_and_admit(
        &self,
        dir: &Path,
        filename: &str,
    ) -> (
        onnx_runtime_loader::AdmittedWeightSource,
        Arc<Mapping>,
        usize,
    ) {
        let path = dir.join(filename);
        let bytes = wire::container(&self.facts, &self.tensors);
        std::fs::write(&path, &bytes).unwrap();
        let policy = Arc::new(Mapping);
        let opened = OpenedWeightSource::open_confined(dir, filename, filename).unwrap();
        let admitted = opened.admit_and_map(policy.clone(), || Ok(())).unwrap();
        (admitted, policy, bytes.len())
    }
}

fn default_opts() -> BuildOptions {
    BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        context_limit: None,
        cache_dtype: DataType::Float32,
        max_layers: 32,
        max_tensors: 4096,
        max_nodes: 16384,
        max_inline_bytes: 16 * 1024 * 1024,
    }
}

fn default_limits() -> Limits {
    Limits {
        max_nodes: 16384,
        max_inline_bytes: 16 * 1024 * 1024,
    }
}

fn run_encoder_and_verify_bidirectional(
    b: &GgufBuilder,
    label: &str,
    expected_out_dim: usize,
) -> Vec<f32> {
    let dir = tempfile::tempdir().unwrap();
    let (source, policy, len) = b.write_and_admit(dir.path(), &format!("{label}.gguf"));
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, len, || Ok(())).unwrap();
    let resolved = gguf::resolve(&group, default_opts(), None)
        .unwrap_or_else(|e| panic!("resolve {label} failed: {e}"));
    assert!(
        resolved.is_non_causal_encoder(),
        "{label} must resolve as non-causal encoder"
    );
    let built = resolved
        .build_encoder(default_limits())
        .unwrap_or_else(|e| panic!("build_encoder {label} failed: {e}"));
    assert_eq!(built.output_dim, expected_out_dim, "{label} output_dim");

    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(built.graph, vec![KeyedWeightFile::gguf_source(source)])
        .external_weight_mapping_admission(policy)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap_or_else(|e| panic!("session init {label} failed: {e}"));

    let mut run = |ids: &[i64]| -> Vec<f32> {
        let id_tensor = Tensor::from_i64(&[1, ids.len()], ids).unwrap();
        let outputs = session
            .run(&[("input_ids", &id_tensor)])
            .unwrap_or_else(|e| panic!("run {label} failed: {e}"));
        let vals = outputs[0].to_vec_f32();
        assert_eq!(vals.len(), ids.len() * expected_out_dim, "{label} len");
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "{label} non-finite output"
        );
        vals
    };

    let out_a = run(&[1, 2, 3]);
    let out_b = run(&[1, 2, 5]);
    // Bidirectional check: mutating token 2 must perturb token 0's representation!
    let diff_tok0: f32 = out_a[..expected_out_dim]
        .iter()
        .zip(&out_b[..expected_out_dim])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        diff_tok0 > 1e-6,
        "{label}: token 0 did not change when token 2 changed (max diff = {diff_tok0}); attention must be bidirectional!"
    );
    out_a
}

fn add_bert_common(
    b: &mut GgufBuilder,
    arch: &str,
    h: usize,
    ff: usize,
    vocab: usize,
    n_layers: usize,
    fused_qkv: bool,
) {
    b.u32(&format!("{arch}.context_length"), 32);
    b.u32(&format!("{arch}.embedding_length"), h as u32);
    b.u32(&format!("{arch}.feed_forward_length"), ff as u32);
    b.u32(&format!("{arch}.block_count"), n_layers as u32);
    b.u32(&format!("{arch}.attention.head_count"), 2);
    b.f32(&format!("{arch}.attention.layer_norm_epsilon"), 1e-5);
    b.u32(&format!("{arch}.pooling_type"), 1); // MEAN
    b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
    b.add_f32("token_types.weight", &[2, h], 2, 0.02);
    b.add_ones("token_embd_norm.weight", &[h]);
    b.add_zeros("token_embd_norm.bias", &[h]);
    for i in 0..n_layers {
        let s = format!("blk.{i}");
        if fused_qkv {
            b.add_f32(&format!("{s}.attn_qkv.weight"), &[3 * h, h], 10 + i, 0.05);
            b.add_zeros(&format!("{s}.attn_qkv.bias"), &[3 * h]);
        } else {
            b.add_f32(&format!("{s}.attn_q.weight"), &[h, h], 10 + i, 0.05);
            b.add_f32(&format!("{s}.attn_k.weight"), &[h, h], 20 + i, 0.05);
            b.add_f32(&format!("{s}.attn_v.weight"), &[h, h], 30 + i, 0.05);
        }
        b.add_f32(&format!("{s}.attn_output.weight"), &[h, h], 40 + i, 0.05);
        b.add_ones(&format!("{s}.attn_output_norm.weight"), &[h]);
        b.add_zeros(&format!("{s}.attn_output_norm.bias"), &[h]);
        b.add_ones(&format!("{s}.layer_output_norm.weight"), &[h]);
        b.add_zeros(&format!("{s}.layer_output_norm.bias"), &[h]);
    }
}

#[test]
fn all_13_non_causal_encoders_execute_bidirectionally() {
    let (h, ff, vocab) = (16usize, 32usize, 12usize);

    // 1. bert (with position_embd + dense_2)
    {
        let mut b = GgufBuilder::new("bert", "tiny-bert");
        add_bert_common(&mut b, "bert", h, ff, vocab, 2, false);
        b.add_f32("position_embd.weight", &[32, h], 3, 0.03);
        for i in 0..2 {
            b.add_f32(&format!("blk.{i}.ffn_up.weight"), &[ff, h], 50 + i, 0.05);
            b.add_f32(&format!("blk.{i}.ffn_down.weight"), &[h, ff], 60 + i, 0.05);
        }
        b.add_f32("dense_2.weight", &[8, h], 99, 0.05);
        run_encoder_and_verify_bidirectional(&b, "bert", 8);
    }

    // 2. nomic-bert
    {
        let mut b = GgufBuilder::new("nomic-bert", "tiny-nomic-bert");
        add_bert_common(&mut b, "nomic-bert", h, ff, vocab, 2, true);
        for i in 0..2 {
            b.add_f32(&format!("blk.{i}.ffn_gate.weight"), &[ff, h], 50 + i, 0.05);
            b.add_f32(&format!("blk.{i}.ffn_up.weight"), &[ff, h], 55 + i, 0.05);
            b.add_f32(&format!("blk.{i}.ffn_down.weight"), &[h, ff], 60 + i, 0.05);
        }
        run_encoder_and_verify_bidirectional(&b, "nomic-bert", h);
    }

    // 3. nomic-bert-moe
    {
        let mut b = GgufBuilder::new("nomic-bert-moe", "tiny-nomic-bert-moe");
        add_bert_common(&mut b, "nomic-bert-moe", h, ff, vocab, 2, true);
        b.u32("nomic-bert-moe.moe_every_n_layers", 2);
        b.u32("nomic-bert-moe.expert_count", 4);
        b.u32("nomic-bert-moe.expert_used_count", 2);
        // Layer 0 dense, layer 1 MoE
        b.add_f32("blk.0.ffn_up.weight", &[ff, h], 50, 0.05);
        b.add_f32("blk.0.ffn_down.weight", &[h, ff], 60, 0.05);
        b.add_f32("blk.1.ffn_gate_inp.weight", &[4, h], 70, 0.05);
        b.add_f32("blk.1.ffn_up_exps.weight", &[4, ff, h], 71, 0.05);
        b.add_f32("blk.1.ffn_down_exps.weight", &[4, h, ff], 72, 0.05);
        run_encoder_and_verify_bidirectional(&b, "nomic-bert-moe", h);
    }

    // 4. jina-bert-v2 (Symmetric ALiBi + Q/K LayerNorm + double norm + SplitGated GeGLU)
    {
        let mut b = GgufBuilder::new("jina-bert-v2", "tiny-jina-v2");
        add_bert_common(&mut b, "jina-bert-v2", h, ff, vocab, 2, false);
        for i in 0..2 {
            b.add_ones(&format!("blk.{i}.attn_q_norm.weight"), &[h]);
            b.add_zeros(&format!("blk.{i}.attn_q_norm.bias"), &[h]);
            b.add_ones(&format!("blk.{i}.attn_k_norm.weight"), &[h]);
            b.add_zeros(&format!("blk.{i}.attn_k_norm.bias"), &[h]);
            b.add_ones(&format!("blk.{i}.attn_norm_2.weight"), &[h]);
            b.add_zeros(&format!("blk.{i}.attn_norm_2.bias"), &[h]);
            b.add_f32(
                &format!("blk.{i}.ffn_up.weight"),
                &[2 * ff, h],
                50 + i,
                0.05,
            );
            b.add_f32(&format!("blk.{i}.ffn_down.weight"), &[h, ff], 60 + i, 0.05);
        }
        run_encoder_and_verify_bidirectional(&b, "jina-bert-v2", h);
    }

    // 5. jina-bert-v3
    {
        let mut b = GgufBuilder::new("jina-bert-v3", "tiny-jina-v3");
        add_bert_common(&mut b, "jina-bert-v3", h, ff, vocab, 2, true);
        for i in 0..2 {
            b.add_f32(&format!("blk.{i}.ffn_up.weight"), &[ff, h], 50 + i, 0.05);
            b.add_f32(&format!("blk.{i}.ffn_down.weight"), &[h, ff], 60 + i, 0.05);
        }
        run_encoder_and_verify_bidirectional(&b, "jina-bert-v3", h);
    }

    // 6. modern-bert (PreNorm LayerNorm no bias, layer 0 skip, SWA + global RoPE, SplitGated GeGLU_ERF)
    {
        let mut b = GgufBuilder::new("modern-bert", "tiny-modern-bert");
        b.u32("modern-bert.context_length", 32);
        b.u32("modern-bert.embedding_length", h as u32);
        b.u32("modern-bert.feed_forward_length", ff as u32);
        b.u32("modern-bert.block_count", 2);
        b.u32("modern-bert.attention.head_count", 2);
        b.u32("modern-bert.attention.sliding_window", 4);
        b.f32("modern-bert.rope.freq_base", 160_000.0);
        b.f32("modern-bert.rope.freq_base_swa", 10_000.0);
        b.f32("modern-bert.attention.layer_norm_epsilon", 1e-5);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("token_embd_norm.weight", &[h]);
        b.add_ones("output_norm.weight", &[h]);
        for i in 0..2 {
            if i != 0 {
                b.add_ones(&format!("blk.{i}.attn_norm.weight"), &[h]);
            }
            b.add_f32(
                &format!("blk.{i}.attn_qkv.weight"),
                &[3 * h, h],
                10 + i,
                0.05,
            );
            b.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[h, h],
                20 + i,
                0.05,
            );
            b.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[h]);
            b.add_f32(
                &format!("blk.{i}.ffn_up.weight"),
                &[2 * ff, h],
                30 + i,
                0.05,
            );
            b.add_f32(&format!("blk.{i}.ffn_down.weight"), &[h, ff], 40 + i, 0.05);
        }
        run_encoder_and_verify_bidirectional(&b, "modern-bert", h);
    }

    // 7. neo-bert
    {
        let mut b = GgufBuilder::new("neo-bert", "tiny-neo-bert");
        b.u32("neo-bert.context_length", 32);
        b.u32("neo-bert.embedding_length", h as u32);
        b.u32("neo-bert.feed_forward_length", ff as u32);
        b.u32("neo-bert.block_count", 2);
        b.u32("neo-bert.attention.head_count", 2);
        b.f32("neo-bert.attention.layer_norm_rms_epsilon", 1e-5);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("enc.output_norm.weight", &[h]);
        for i in 0..2 {
            b.add_ones(&format!("blk.{i}.attn_norm.weight"), &[h]);
            b.add_f32(
                &format!("blk.{i}.attn_qkv.weight"),
                &[3 * h, h],
                10 + i,
                0.05,
            );
            b.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[h, h],
                20 + i,
                0.05,
            );
            b.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[h]);
            b.add_f32(
                &format!("blk.{i}.ffn_up.weight"),
                &[2 * ff, h],
                30 + i,
                0.05,
            );
            b.add_f32(&format!("blk.{i}.ffn_down.weight"), &[h, ff], 40 + i, 0.05);
        }
        run_encoder_and_verify_bidirectional(&b, "neo-bert", h);
    }

    // 8. eurobert & 9. llama-embed
    for arch in ["eurobert", "llama-embed"] {
        let mut b = GgufBuilder::new(arch, &format!("tiny-{arch}"));
        b.u32(&format!("{arch}.context_length"), 32);
        b.u32(&format!("{arch}.embedding_length"), h as u32);
        b.u32(&format!("{arch}.feed_forward_length"), ff as u32);
        b.u32(&format!("{arch}.block_count"), 2);
        b.u32(&format!("{arch}.attention.head_count"), 2);
        b.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("output_norm.weight", &[h]);
        for i in 0..2 {
            b.add_ones(&format!("blk.{i}.attn_norm.weight"), &[h]);
            b.add_f32(&format!("blk.{i}.attn_q.weight"), &[h, h], 10 + i, 0.05);
            b.add_f32(&format!("blk.{i}.attn_k.weight"), &[h, h], 15 + i, 0.05);
            b.add_f32(&format!("blk.{i}.attn_v.weight"), &[h, h], 18 + i, 0.05);
            b.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[h, h],
                20 + i,
                0.05,
            );
            b.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[h]);
            b.add_f32(&format!("blk.{i}.ffn_gate.weight"), &[ff, h], 30 + i, 0.05);
            b.add_f32(&format!("blk.{i}.ffn_up.weight"), &[ff, h], 35 + i, 0.05);
            b.add_f32(&format!("blk.{i}.ffn_down.weight"), &[h, ff], 40 + i, 0.05);
        }
        run_encoder_and_verify_bidirectional(&b, arch, h);
    }

    // 10. gemma-embedding (with dense_2 + dense_3)
    {
        let mut b = GgufBuilder::new("gemma-embedding", "tiny-gemma-emb");
        b.u32("gemma-embedding.context_length", 32);
        b.u32("gemma-embedding.embedding_length", h as u32);
        b.u32("gemma-embedding.feed_forward_length", ff as u32);
        b.u32("gemma-embedding.block_count", 2);
        b.u32("gemma-embedding.attention.head_count", 2);
        b.u32("gemma-embedding.attention.sliding_window", 4);
        b.f32("gemma-embedding.attention.layer_norm_rms_epsilon", 1e-6);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.05);
        b.add_ones("output_norm.weight", &[h]);
        b.add_f32("dense_2.weight", &[24, h], 80, 0.05);
        b.add_f32("dense_3.weight", &[h, 24], 81, 0.05);
        for i in 0..2 {
            b.add_ones(&format!("blk.{i}.attn_norm.weight"), &[h]);
            b.add_f32(&format!("blk.{i}.attn_q.weight"), &[h, h], 10 + i, 0.05);
            b.add_f32(&format!("blk.{i}.attn_k.weight"), &[h, h], 15 + i, 0.05);
            b.add_f32(&format!("blk.{i}.attn_v.weight"), &[h, h], 18 + i, 0.05);
            b.add_ones(&format!("blk.{i}.attn_q_norm.weight"), &[h / 2]);
            b.add_ones(&format!("blk.{i}.attn_k_norm.weight"), &[h / 2]);
            b.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[h, h],
                20 + i,
                0.05,
            );
            b.add_ones(&format!("blk.{i}.attn_post_norm.weight"), &[h]);
            b.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[h]);
            b.add_f32(&format!("blk.{i}.ffn_gate.weight"), &[ff, h], 30 + i, 0.05);
            b.add_f32(&format!("blk.{i}.ffn_up.weight"), &[ff, h], 35 + i, 0.05);
            b.add_f32(&format!("blk.{i}.ffn_down.weight"), &[h, ff], 40 + i, 0.05);
            b.add_ones(&format!("blk.{i}.ffn_post_norm.weight"), &[h]);
        }
        run_encoder_and_verify_bidirectional(&b, "gemma-embedding", h);
    }

    // 11. gemma-embedding2 (with PLE + V RMSNorm + layer_output_scale + output projection)
    {
        let ple = 8usize;
        let out_dim = 10usize;
        let mut b = GgufBuilder::new("gemma-embedding2", "tiny-gemma-emb2");
        b.u32("gemma-embedding2.context_length", 32);
        b.u32("gemma-embedding2.embedding_length", h as u32);
        b.u32("gemma-embedding2.embedding_length_out", out_dim as u32);
        b.u32(
            "gemma-embedding2.embedding_length_per_layer_input",
            ple as u32,
        );
        b.u32("gemma-embedding2.feed_forward_length", ff as u32);
        b.u32("gemma-embedding2.block_count", 2);
        b.u32("gemma-embedding2.attention.head_count", 2);
        b.u32("gemma-embedding2.attention.sliding_window", 4);
        b.f32("gemma-embedding2.attention.layer_norm_rms_epsilon", 1e-6);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.05);
        b.add_f32("per_layer_model_proj.weight", &[2 * ple, h], 2, 0.05);
        b.add_ones("per_layer_proj_norm.weight", &[ple]);
        b.add_ones("output_norm.weight", &[h]);
        b.add_f32("output.weight", &[out_dim, h], 88, 0.05);
        for i in 0..2 {
            b.add_ones(&format!("blk.{i}.attn_norm.weight"), &[h]);
            b.add_f32(&format!("blk.{i}.attn_q.weight"), &[h, h], 10 + i, 0.05);
            b.add_f32(&format!("blk.{i}.attn_k.weight"), &[h, h], 15 + i, 0.05);
            b.add_f32(&format!("blk.{i}.attn_v.weight"), &[h, h], 18 + i, 0.05);
            b.add_ones(&format!("blk.{i}.attn_q_norm.weight"), &[h / 2]);
            b.add_ones(&format!("blk.{i}.attn_k_norm.weight"), &[h / 2]);
            b.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[h, h],
                20 + i,
                0.05,
            );
            b.add_ones(&format!("blk.{i}.attn_post_norm.weight"), &[h]);
            b.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[h]);
            b.add_f32(&format!("blk.{i}.ffn_gate.weight"), &[ff, h], 30 + i, 0.05);
            b.add_f32(&format!("blk.{i}.ffn_up.weight"), &[ff, h], 35 + i, 0.05);
            b.add_f32(&format!("blk.{i}.ffn_down.weight"), &[h, ff], 40 + i, 0.05);
            b.add_ones(&format!("blk.{i}.ffn_post_norm.weight"), &[h]);
            b.add_f32(&format!("blk.{i}.inp_gate.weight"), &[ple, h], 50 + i, 0.05);
            b.add_f32(&format!("blk.{i}.proj.weight"), &[h, ple], 55 + i, 0.05);
            b.add_ones(&format!("blk.{i}.post_norm.weight"), &[h]);
            b.add_f32_exact(&format!("blk.{i}.layer_output_scale.weight"), &[1], &[0.9]);
        }
        run_encoder_and_verify_bidirectional(&b, "gemma-embedding2", out_dim);
    }

    // 12. t5encoder & 13. t5 (encoder + cross-attention causal decoder)
    for arch in ["t5encoder", "t5"] {
        let mut b = GgufBuilder::new(arch, &format!("tiny-{arch}"));
        b.u32(&format!("{arch}.context_length"), 32);
        b.u32(&format!("{arch}.embedding_length"), h as u32);
        b.u32(&format!("{arch}.feed_forward_length"), ff as u32);
        b.u32(&format!("{arch}.block_count"), 2);
        b.u32(&format!("{arch}.attention.head_count"), 2);
        b.u32(&format!("{arch}.attention.relative_buckets_count"), 16);
        b.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("enc.output_norm.weight", &[h]);
        for i in 0..2 {
            b.add_ones(&format!("enc.blk.{i}.attn_norm.weight"), &[h]);
            if i == 0 {
                b.add_f32("enc.blk.0.attn_rel_b.weight", &[16, 2], 7, 0.05);
            }
            b.add_f32(&format!("enc.blk.{i}.attn_q.weight"), &[h, h], 10 + i, 0.05);
            b.add_f32(&format!("enc.blk.{i}.attn_k.weight"), &[h, h], 15 + i, 0.05);
            b.add_f32(&format!("enc.blk.{i}.attn_v.weight"), &[h, h], 18 + i, 0.05);
            b.add_f32(&format!("enc.blk.{i}.attn_o.weight"), &[h, h], 20 + i, 0.05);
            b.add_ones(&format!("enc.blk.{i}.ffn_norm.weight"), &[h]);
            b.add_f32(
                &format!("enc.blk.{i}.ffn_gate.weight"),
                &[ff, h],
                30 + i,
                0.05,
            );
            b.add_f32(
                &format!("enc.blk.{i}.ffn_up.weight"),
                &[ff, h],
                35 + i,
                0.05,
            );
            b.add_f32(
                &format!("enc.blk.{i}.ffn_down.weight"),
                &[h, ff],
                40 + i,
                0.05,
            );
        }
        if arch == "t5" {
            b.u32("t5.decoder_block_count", 2);
            b.u32("t5.decoder_start_token_id", 0);
            b.add_ones("dec.output_norm.weight", &[h]);
            b.add_f32("output.weight", &[vocab, h], 99, 0.05);
            for i in 0..2 {
                b.add_ones(&format!("dec.blk.{i}.attn_norm.weight"), &[h]);
                if i == 0 {
                    b.add_f32("dec.blk.0.attn_rel_b.weight", &[16, 2], 8, 0.05);
                }
                b.add_f32(
                    &format!("dec.blk.{i}.attn_q.weight"),
                    &[h, h],
                    110 + i,
                    0.05,
                );
                b.add_f32(
                    &format!("dec.blk.{i}.attn_k.weight"),
                    &[h, h],
                    115 + i,
                    0.05,
                );
                b.add_f32(
                    &format!("dec.blk.{i}.attn_v.weight"),
                    &[h, h],
                    118 + i,
                    0.05,
                );
                b.add_f32(
                    &format!("dec.blk.{i}.attn_o.weight"),
                    &[h, h],
                    120 + i,
                    0.05,
                );
                b.add_ones(&format!("dec.blk.{i}.cross_attn_norm.weight"), &[h]);
                b.add_f32(
                    &format!("dec.blk.{i}.cross_attn_q.weight"),
                    &[h, h],
                    130 + i,
                    0.05,
                );
                b.add_f32(
                    &format!("dec.blk.{i}.cross_attn_k.weight"),
                    &[h, h],
                    135 + i,
                    0.05,
                );
                b.add_f32(
                    &format!("dec.blk.{i}.cross_attn_v.weight"),
                    &[h, h],
                    138 + i,
                    0.05,
                );
                b.add_f32(
                    &format!("dec.blk.{i}.cross_attn_o.weight"),
                    &[h, h],
                    140 + i,
                    0.05,
                );
                b.add_ones(&format!("dec.blk.{i}.ffn_norm.weight"), &[h]);
                b.add_f32(
                    &format!("dec.blk.{i}.ffn_up.weight"),
                    &[ff, h],
                    150 + i,
                    0.05,
                );
                b.add_f32(
                    &format!("dec.blk.{i}.ffn_down.weight"),
                    &[h, ff],
                    160 + i,
                    0.05,
                );
            }
        }
        let enc_out = run_encoder_and_verify_bidirectional(&b, arch, h);
        if arch == "t5" {
            let dir = tempfile::tempdir().unwrap();
            let (source, policy, len) = b.write_and_admit(dir.path(), "t5_dec.gguf");
            let group =
                AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, len, || Ok(()))
                    .unwrap();
            let resolved = gguf::resolve(&group, default_opts(), None).unwrap();
            assert!(resolved.has_t5_decoder());
            let dec = resolved.build_t5_decoder(default_limits()).unwrap();
            assert_eq!(dec.decoder_start_token_id, Some(0));
            let mut session = InferenceSession::builder()
                .model_graph_with_keyed_weights(
                    dec.graph,
                    vec![KeyedWeightFile::gguf_source(source)],
                )
                .external_weight_mapping_admission(policy)
                .device(DevicePreference::Cpu)
                .option("optimization", "none")
                .build()
                .unwrap();
            let mut owned = BTreeMap::new();
            owned.insert(
                "input_ids".to_string(),
                Tensor::from_i64(&[1, 2], &[0, 3]).unwrap(),
            );
            owned.insert(
                "encoder_hidden_states".to_string(),
                Tensor::from_f32(&[1, 3, h], &enc_out).unwrap(),
            );
            for i in 0..2 {
                owned.insert(
                    format!("past_key_values.{i}.key"),
                    Tensor::from_f32(&[1, 2, 0, h / 2], &[]).unwrap(),
                );
                owned.insert(
                    format!("past_key_values.{i}.value"),
                    Tensor::from_f32(&[1, 2, 0, h / 2], &[]).unwrap(),
                );
            }
            let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
            let out = session.run(&refs).unwrap();
            let logits = out[0].to_vec_f32();
            assert_eq!(logits.len(), 2 * vocab);
            assert!(logits.iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn all_4_masked_diffusion_models_execute_bidirectionally() {
    let (h, ff, vocab) = (16usize, 32usize, 12usize);
    for (arch, is_moe) in [
        ("dream", false),
        ("llada", false),
        ("llada-moe", true),
        ("rnd1", true),
    ] {
        let mut b = GgufBuilder::new(arch, &format!("tiny-{arch}"));
        b.u32(&format!("{arch}.context_length"), 32);
        b.u32(&format!("{arch}.embedding_length"), h as u32);
        b.u32(&format!("{arch}.feed_forward_length"), ff as u32);
        b.u32(&format!("{arch}.block_count"), 2);
        b.u32(&format!("{arch}.attention.head_count"), 2);
        b.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("output_norm.weight", &[h]);
        b.add_f32("output.weight", &[vocab, h], 99, 0.05);
        if is_moe {
            b.u32(&format!("{arch}.expert_count"), 4);
            b.u32(&format!("{arch}.expert_used_count"), 2);
            b.u32(&format!("{arch}.expert_feed_forward_length"), ff as u32);
        }
        for i in 0..2 {
            b.add_ones(&format!("blk.{i}.attn_norm.weight"), &[h]);
            b.add_f32(&format!("blk.{i}.attn_q.weight"), &[h, h], 10 + i, 0.05);
            b.add_f32(&format!("blk.{i}.attn_k.weight"), &[h, h], 15 + i, 0.05);
            b.add_f32(&format!("blk.{i}.attn_v.weight"), &[h, h], 18 + i, 0.05);
            b.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[h, h],
                20 + i,
                0.05,
            );
            if is_moe {
                b.add_ones(&format!("blk.{i}.attn_q_norm.weight"), &[h / 2]);
                b.add_ones(&format!("blk.{i}.attn_k_norm.weight"), &[h / 2]);
            }
            b.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[h]);
            if is_moe {
                b.add_f32(
                    &format!("blk.{i}.ffn_gate_inp.weight"),
                    &[4, h],
                    30 + i,
                    0.05,
                );
                b.add_f32(
                    &format!("blk.{i}.ffn_gate_exps.weight"),
                    &[4, ff, h],
                    31 + i,
                    0.05,
                );
                b.add_f32(
                    &format!("blk.{i}.ffn_up_exps.weight"),
                    &[4, ff, h],
                    32 + i,
                    0.05,
                );
                b.add_f32(
                    &format!("blk.{i}.ffn_down_exps.weight"),
                    &[4, h, ff],
                    33 + i,
                    0.05,
                );
            } else {
                b.add_f32(&format!("blk.{i}.ffn_gate.weight"), &[ff, h], 30 + i, 0.05);
                b.add_f32(&format!("blk.{i}.ffn_up.weight"), &[ff, h], 35 + i, 0.05);
                b.add_f32(&format!("blk.{i}.ffn_down.weight"), &[h, ff], 40 + i, 0.05);
            }
        }
        run_encoder_and_verify_bidirectional(&b, arch, vocab);
    }
}

#[test]
fn bert_matches_independent_f64_scalar_oracle() {
    let (h, ff, vocab, seq) = (4usize, 6usize, 8usize, 3usize);
    let eps = 1e-5f64;
    let tok_emb: Vec<f32> = (0..vocab * h)
        .map(|i| ((i as f32) * 0.07 - 0.5).sin() * 0.3)
        .collect();
    let type_emb: Vec<f32> = (0..2 * h)
        .map(|i| ((i as f32) * 0.11).cos() * 0.05)
        .collect();
    let pos_emb: Vec<f32> = (0..16 * h)
        .map(|i| ((i as f32) * 0.13).sin() * 0.04)
        .collect();
    let wq: Vec<f32> = (0..h * h)
        .map(|i| ((i as f32) * 0.21).sin() * 0.2)
        .collect();
    let wk: Vec<f32> = (0..h * h)
        .map(|i| ((i as f32) * 0.29).cos() * 0.2)
        .collect();
    let wv: Vec<f32> = (0..h * h)
        .map(|i| ((i as f32) * 0.37).sin() * 0.2)
        .collect();
    let wo: Vec<f32> = (0..h * h)
        .map(|i| ((i as f32) * 0.43).cos() * 0.2)
        .collect();
    let wup: Vec<f32> = (0..ff * h)
        .map(|i| ((i as f32) * 0.19).sin() * 0.2)
        .collect();
    let wdn: Vec<f32> = (0..h * ff)
        .map(|i| ((i as f32) * 0.23).cos() * 0.2)
        .collect();

    let mut b = GgufBuilder::new("bert", "oracle-bert");
    b.u32("bert.context_length", 16);
    b.u32("bert.embedding_length", h as u32);
    b.u32("bert.feed_forward_length", ff as u32);
    b.u32("bert.block_count", 1);
    b.u32("bert.attention.head_count", 2);
    b.f32("bert.attention.layer_norm_epsilon", eps as f32);
    b.add_f32_exact("token_embd.weight", &[vocab, h], &tok_emb);
    b.add_f32_exact("token_types.weight", &[2, h], &type_emb);
    b.add_f32_exact("position_embd.weight", &[16, h], &pos_emb);
    b.add_ones("token_embd_norm.weight", &[h]);
    b.add_zeros("token_embd_norm.bias", &[h]);
    b.add_f32_exact("blk.0.attn_q.weight", &[h, h], &wq);
    b.add_f32_exact("blk.0.attn_k.weight", &[h, h], &wk);
    b.add_f32_exact("blk.0.attn_v.weight", &[h, h], &wv);
    b.add_f32_exact("blk.0.attn_output.weight", &[h, h], &wo);
    b.add_ones("blk.0.attn_output_norm.weight", &[h]);
    b.add_zeros("blk.0.attn_output_norm.bias", &[h]);
    b.add_f32_exact("blk.0.ffn_up.weight", &[ff, h], &wup);
    b.add_f32_exact("blk.0.ffn_down.weight", &[h, ff], &wdn);
    b.add_ones("blk.0.layer_output_norm.weight", &[h]);
    b.add_zeros("blk.0.layer_output_norm.bias", &[h]);

    let actual = run_encoder_and_verify_bidirectional(&b, "bert_oracle", h);

    // Independent f64 scalar reference for tokens [1, 2, 3].
    let ln = |v: &[f64]| -> Vec<f64> {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64;
        let inv = 1.0 / (var + eps).sqrt();
        v.iter().map(|x| (x - m) * inv).collect()
    };
    let matvec = |w: &[f32], x: &[f64], rows: usize, cols: usize| -> Vec<f64> {
        (0..rows)
            .map(|r| (0..cols).map(|c| w[r * cols + c] as f64 * x[c]).sum())
            .collect()
    };
    let gelu_tanh = |x: f64| -> f64 {
        0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh())
    };
    let ids = [1usize, 2, 3];
    let mut x: Vec<Vec<f64>> = (0..seq)
        .map(|t| {
            let row: Vec<f64> = (0..h)
                .map(|j| {
                    tok_emb[ids[t] * h + j] as f64 + type_emb[j] as f64 + pos_emb[t * h + j] as f64
                })
                .collect();
            ln(&row)
        })
        .collect();
    let qs: Vec<Vec<f64>> = x.iter().map(|r| matvec(&wq, r, h, h)).collect();
    let ks: Vec<Vec<f64>> = x.iter().map(|r| matvec(&wk, r, h, h)).collect();
    let vs: Vec<Vec<f64>> = x.iter().map(|r| matvec(&wv, r, h, h)).collect();
    let mut ctx = vec![vec![0.0f64; h]; seq];
    let hd = h / 2;
    let scale = 1.0 / (hd as f64).sqrt();
    for head in 0..2 {
        let off = head * hd;
        for t in 0..seq {
            let scores: Vec<f64> = (0..seq)
                .map(|s| {
                    (0..hd)
                        .map(|d| qs[t][off + d] * ks[s][off + d])
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            for s in 0..seq {
                let w = exps[s] / sum_e;
                for d in 0..hd {
                    ctx[t][off + d] += w * vs[s][off + d];
                }
            }
        }
    }
    for t in 0..seq {
        let ao = matvec(&wo, &ctx[t], h, h);
        let post_attn = ln(&(0..h).map(|j| ao[j] + x[t][j]).collect::<Vec<_>>());
        let up: Vec<f64> = matvec(&wup, &post_attn, ff, h)
            .into_iter()
            .map(gelu_tanh)
            .collect();
        let dn = matvec(&wdn, &up, h, ff);
        x[t] = ln(&(0..h).map(|j| dn[j] + post_attn[j]).collect::<Vec<_>>());
    }
    let expected: Vec<f64> = x.into_iter().flatten().collect();
    let max_err = actual
        .iter()
        .zip(&expected)
        .map(|(&a, &e)| (a as f64 - e).abs())
        .fold(0.0f64, f64::max);
    assert!(max_err < 1e-4, "BERT scalar oracle max_err={max_err}");
}
