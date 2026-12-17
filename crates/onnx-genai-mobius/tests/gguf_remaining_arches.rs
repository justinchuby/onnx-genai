//! Native CPU execution tests for Wave 4B + Wave 5 remaining GGUF architectures:
//! - Audio / TTS / ASR sidecars: `wavtokenizer-dec`, `kokoro`, `tiny-voca`,
//!   `cohere_asr_v2`, `pockettts`, `qwen3tts`, `talkie`, `zonos3`
//! - Remaining dense / MoE / hybrid causal decoders: `gptj`, `sensenova_u1`,
//!   `vllm-decision2`, `graniteswitch`, `gemma4-assistant`, `muse-glimmer`,
//!   `hrm_text`, `limite`, `ricursive`, `inkling2_loop`, `clef-omni`,
//!   `muse-spark`, `laguna`, `grovemoe`, `minimax-01`, `minimax-m3`,
//!   `k2-horizon`, `beam`, `ergo`, `inkling2`, `plamo2`, `zaya1`,
//!   `clover_moe`, `clef`.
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
                (((i.wrapping_mul(31).wrapping_add(seed.wrapping_mul(17))) % 29) as f32 - 14.0)
                    * scale
            })
            .collect();
        self.add_f32_exact(name, shape, &data);
    }
    fn add_ones(&mut self, name: &str, shape: &[usize]) {
        self.add_f32_exact(name, shape, &vec![1.0f32; shape.iter().product()]);
    }
    fn add_zeros(&mut self, name: &str, shape: &[usize]) {
        self.add_f32_exact(name, shape, &vec![0.0f32; shape.iter().product()]);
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

fn default_opts() -> BuildOptions {
    BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        context_limit: None,
        cache_dtype: DataType::Float32,
        max_layers: 16,
        max_tensors: 1024,
        max_nodes: 16384,
        max_inline_bytes: 4 * 1024 * 1024,
    }
}

fn default_limits() -> Limits {
    Limits {
        max_nodes: 16384,
        max_inline_bytes: 4 * 1024 * 1024,
    }
}

#[test]
fn wavtokenizer_kokoro_tiny_voca_and_cohere_asr_v2_execute_on_native_cpu() {
    let (h, ff, vocab) = (8usize, 16usize, 10usize);

    // 1. wavtokenizer-dec
    {
        let mut b = GgufBuilder::new("wavtokenizer-dec", "tiny-wavtokenizer");
        b.u32("wavtokenizer-dec.context_length", 64);
        b.u32("wavtokenizer-dec.embedding_length", h as u32);
        b.u32("wavtokenizer-dec.posnet.block_count", 6);
        b.u32("wavtokenizer-dec.convnext.block_count", 2);
        b.f32("wavtokenizer-dec.attention.layer_norm_epsilon", 1e-5);
        b.f32("wavtokenizer-dec.attention.group_norm_epsilon", 1e-6);
        b.u32("wavtokenizer-dec.attention.group_norm_groups", 2);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_f32("conv1d.weight", &[h, h, 7], 2, 0.04);
        b.add_zeros("conv1d.bias", &[h, 1]);
        for i in [0usize, 1, 3, 4] {
            let s = format!("posnet.{i}");
            b.add_ones(&format!("{s}.norm1.weight"), &[h, 1]);
            b.add_zeros(&format!("{s}.norm1.bias"), &[h, 1]);
            b.add_f32(&format!("{s}.conv1.weight"), &[h, h, 3], 10 + i, 0.04);
            b.add_zeros(&format!("{s}.conv1.bias"), &[h, 1]);
            b.add_ones(&format!("{s}.norm2.weight"), &[h, 1]);
            b.add_zeros(&format!("{s}.norm2.bias"), &[h, 1]);
            b.add_f32(&format!("{s}.conv2.weight"), &[h, h, 3], 20 + i, 0.04);
            b.add_zeros(&format!("{s}.conv2.bias"), &[h, 1]);
        }
        b.add_ones("posnet.2.attn_norm.weight", &[h, 1]);
        b.add_zeros("posnet.2.attn_norm.bias", &[h, 1]);
        for p in ["attn_q", "attn_k", "attn_v", "attn_output"] {
            b.add_f32(&format!("posnet.2.{p}.weight"), &[h, h, 1], 30, 0.05);
            b.add_zeros(&format!("posnet.2.{p}.bias"), &[h, 1]);
        }
        b.add_ones("posnet.5.attn_norm.weight", &[h, 1]);
        b.add_zeros("posnet.5.attn_norm.bias", &[h, 1]);
        b.add_ones("token_embd_norm.weight", &[h]);
        b.add_zeros("token_embd_norm.bias", &[h]);
        for i in 0..2 {
            let s = format!("convnext.{i}");
            b.add_f32(&format!("{s}.dw.weight"), &[h, 1, 7], 40 + i, 0.05);
            b.add_zeros(&format!("{s}.dw.bias"), &[h, 1]);
            b.add_ones(&format!("{s}.norm.weight"), &[h]);
            b.add_zeros(&format!("{s}.norm.bias"), &[h]);
            b.add_f32(&format!("{s}.pw1.weight"), &[ff, h], 41 + i, 0.05);
            b.add_zeros(&format!("{s}.pw1.bias"), &[ff]);
            b.add_f32(&format!("{s}.pw2.weight"), &[h, ff], 42 + i, 0.05);
            b.add_zeros(&format!("{s}.pw2.bias"), &[h]);
            b.add_ones(&format!("{s}.gamma.weight"), &[h]);
        }
        b.add_ones("output_norm.weight", &[h]);
        b.add_zeros("output_norm.bias", &[h]);
        b.add_f32("output.weight", &[12, h], 99, 0.05);
        b.add_zeros("output.bias", &[12]);

        let dir = tempfile::tempdir().unwrap();
        let bytes = wire::container(&b.facts, &b.tensors);
        std::fs::write(dir.path().join("wt.gguf"), &bytes).unwrap();
        let policy = Arc::new(Mapping);
        let source = OpenedWeightSource::open_confined(dir.path(), "wt.gguf", "wt.gguf")
            .unwrap()
            .admit_and_map(policy.clone(), || Ok(()))
            .unwrap();
        let group =
            AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || {
                Ok(())
            })
            .unwrap();
        let resolved = gguf::resolve(&group, default_opts(), None).unwrap();
        assert!(resolved.is_wavtokenizer());
        let built = resolved.build_wavtokenizer(default_limits()).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(built.graph, vec![KeyedWeightFile::gguf_source(source)])
            .external_weight_mapping_admission(policy)
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let ids = Tensor::from_i64(&[1, 4], &[1, 2, 3, 4]).unwrap();
        let out = session.run(&[("input_ids", &ids)]).unwrap();
        let vals = out[0].to_vec_f32();
        assert_eq!(vals.len(), 4 * 12);
        assert!(vals.iter().all(|v| v.is_finite()));
    }

    // 2. kokoro (ALBERT phoneme encoder with shared blk.0)
    {
        let tok_w = 4usize;
        let mut b = GgufBuilder::new("kokoro", "tiny-kokoro");
        b.u32("kokoro.context_length", 32);
        b.u32("kokoro.embedding_length", h as u32);
        b.u32("kokoro.feed_forward_length", ff as u32);
        b.u32("kokoro.block_count", 3);
        b.u32("kokoro.attention.head_count", 2);
        b.f32("kokoro.attention.layer_norm_epsilon", 1e-5);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_f32("position_embd.weight", &[32, tok_w], 2, 0.04);
        b.add_ones("token_embd_norm.weight", &[tok_w]);
        b.add_zeros("token_embd_norm.bias", &[tok_w]);
        b.add_f32("token_embd_proj.weight", &[h, tok_w], 3, 0.05);
        b.add_zeros("token_embd_proj.bias", &[h]);
        b.add_f32("blk.0.attn_q.weight", &[h, h], 10, 0.05);
        b.add_f32("blk.0.attn_k.weight", &[h, h], 11, 0.05);
        b.add_f32("blk.0.attn_v.weight", &[h, h], 12, 0.05);
        b.add_f32("blk.0.attn_output.weight", &[h, h], 13, 0.05);
        b.add_ones("blk.0.attn_output_norm.weight", &[h]);
        b.add_zeros("blk.0.attn_output_norm.bias", &[h]);
        b.add_f32("blk.0.ffn_up.weight", &[ff, h], 14, 0.05);
        b.add_f32("blk.0.ffn_down.weight", &[h, ff], 15, 0.05);
        b.add_ones("blk.0.layer_output_norm.weight", &[h]);
        b.add_zeros("blk.0.layer_output_norm.bias", &[h]);

        let dir = tempfile::tempdir().unwrap();
        let bytes = wire::container(&b.facts, &b.tensors);
        std::fs::write(dir.path().join("kokoro.gguf"), &bytes).unwrap();
        let policy = Arc::new(Mapping);
        let source = OpenedWeightSource::open_confined(dir.path(), "kokoro.gguf", "kokoro.gguf")
            .unwrap()
            .admit_and_map(policy.clone(), || Ok(()))
            .unwrap();
        let group =
            AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || {
                Ok(())
            })
            .unwrap();
        let resolved = gguf::resolve(&group, default_opts(), None).unwrap();
        let built = resolved.build_encoder(default_limits()).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(built.graph, vec![KeyedWeightFile::gguf_source(source)])
            .external_weight_mapping_admission(policy)
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let ids = Tensor::from_i64(&[1, 3], &[1, 2, 3]).unwrap();
        let out = session.run(&[("input_ids", &ids)]).unwrap();
        let vals = out[0].to_vec_f32();
        assert_eq!(vals.len(), 3 * h);
        assert!(vals.iter().all(|v| v.is_finite()));
    }

    // 3. tiny-voca (bidirectional encoder with 7-tap depthwise conv)
    {
        let mut b = GgufBuilder::new("tiny-voca", "tiny-voca");
        b.u32("tiny-voca.context_length", 32);
        b.u32("tiny-voca.embedding_length", h as u32);
        b.u32("tiny-voca.feed_forward_length", ff as u32);
        b.u32("tiny-voca.block_count", 2);
        b.u32("tiny-voca.attention.head_count", 2);
        b.f32("tiny-voca.attention.layer_norm_epsilon", 1e-5);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("output_norm.weight", &[h]);
        b.add_zeros("output_norm.bias", &[h]);
        for i in 0..2 {
            let s = format!("blk.{i}");
            b.add_ones(&format!("{s}.attn_norm.weight"), &[h]);
            b.add_zeros(&format!("{s}.attn_norm.bias"), &[h]);
            b.add_f32(&format!("{s}.attn_q.weight"), &[h, h], 10 + i, 0.05);
            b.add_f32(&format!("{s}.attn_k.weight"), &[h, h], 11 + i, 0.05);
            b.add_f32(&format!("{s}.attn_v.weight"), &[h, h], 12 + i, 0.05);
            b.add_f32(&format!("{s}.attn_output.weight"), &[h, h], 13 + i, 0.05);
            b.add_ones(&format!("{s}.ffn_norm.weight"), &[h]);
            b.add_zeros(&format!("{s}.ffn_norm.bias"), &[h]);
            b.add_f32(&format!("{s}.ssm_conv1d.weight"), &[h, 7], 14 + i, 0.04);
            b.add_zeros(&format!("{s}.ssm_conv1d.bias"), &[h]);
            b.add_f32(&format!("{s}.ffn_up.weight"), &[ff, h], 15 + i, 0.05);
            b.add_f32(&format!("{s}.ffn_down.weight"), &[h, ff], 16 + i, 0.05);
        }
        let dir = tempfile::tempdir().unwrap();
        let bytes = wire::container(&b.facts, &b.tensors);
        std::fs::write(dir.path().join("tv.gguf"), &bytes).unwrap();
        let policy = Arc::new(Mapping);
        let source = OpenedWeightSource::open_confined(dir.path(), "tv.gguf", "tv.gguf")
            .unwrap()
            .admit_and_map(policy.clone(), || Ok(()))
            .unwrap();
        let group =
            AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || {
                Ok(())
            })
            .unwrap();
        let resolved = gguf::resolve(&group, default_opts(), None).unwrap();
        let built = resolved.build_encoder(default_limits()).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(built.graph, vec![KeyedWeightFile::gguf_source(source)])
            .external_weight_mapping_admission(policy.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let ids = Tensor::from_i64(&[1, 3], &[1, 2, 3]).unwrap();
        let out = session.run(&[("input_ids", &ids)]).unwrap();
        let vals = out[0].to_vec_f32();
        assert_eq!(vals.len(), 3 * h);
        assert!(vals.iter().all(|v| v.is_finite()));
        // Also verify conditioned `InputsEmbeds` mode (voice + stress embeddings) perturbs output.
        let built_emb = resolved
            .build_encoder_with_source(SequenceInputKind::InputsEmbeds, default_limits())
            .unwrap();
        let source2 = OpenedWeightSource::open_confined(dir.path(), "tv.gguf", "tv.gguf")
            .unwrap()
            .admit_and_map(policy.clone(), || Ok(()))
            .unwrap();
        let mut emb_session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built_emb.graph,
                vec![KeyedWeightFile::gguf_source(source2)],
            )
            .external_weight_mapping_admission(policy)
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let e1 = Tensor::from_f32(&[1, 3, h], &vec![0.1f32; 3 * h]).unwrap();
        let e2 = Tensor::from_f32(&[1, 3, h], &vec![0.5f32; 3 * h]).unwrap();
        let v1 = emb_session.run(&[("inputs_embeds", &e1)]).unwrap()[0].to_vec_f32();
        let v2 = emb_session.run(&[("inputs_embeds", &e2)]).unwrap()[0].to_vec_f32();
        let max_d = v1
            .iter()
            .zip(&v2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_d > 1e-5,
            "tiny-voca InputsEmbeds must react to conditioned inputs"
        );
    }

    // 4. cohere_asr_v2 (cross-attention ASR decoder with fused QKV + partial RoPE + nonempty past KV)
    {
        let mut b = GgufBuilder::new("cohere_asr_v2", "tiny-cohere-asr");
        b.u32("cohere_asr_v2.context_length", 32);
        b.u32("cohere_asr_v2.embedding_length", h as u32);
        b.u32("cohere_asr_v2.feed_forward_length", ff as u32);
        b.u32("cohere_asr_v2.block_count", 2);
        b.u32("cohere_asr_v2.attention.head_count", 2);
        b.u32("cohere_asr_v2.rope.dimension_count", 2); // partial RoPE (2 of 4 dims)
        b.u32("cohere_asr_v2.decoder_start_token_id", 1);
        b.f32("cohere_asr_v2.attention.layer_norm_rms_epsilon", 1e-5);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("output_norm.weight", &[h]);
        for i in 0..2 {
            let s = format!("blk.{i}");
            let d = format!("dec.blk.{i}");
            b.add_ones(&format!("{s}.attn_norm.weight"), &[h]);
            b.add_f32(&format!("{s}.attn_qkv.weight"), &[3 * h, h], 10 + i, 0.05);
            b.add_f32(&format!("{s}.attn_output.weight"), &[h, h], 13 + i, 0.05);
            b.add_ones(&format!("{s}.attn_q_norm.weight"), &[h / 2]);
            b.add_ones(&format!("{s}.attn_k_norm.weight"), &[h / 2]);
            b.add_ones(&format!("{d}.cross_attn_norm.weight"), &[h]);
            b.add_f32(&format!("{d}.cross_attn_q.weight"), &[h, h], 20 + i, 0.05);
            b.add_f32(&format!("{d}.cross_attn_k.weight"), &[h, h], 21 + i, 0.05);
            b.add_f32(&format!("{d}.cross_attn_v.weight"), &[h, h], 22 + i, 0.05);
            b.add_f32(&format!("{d}.cross_attn_o.weight"), &[h, h], 23 + i, 0.05);
            b.add_ones(&format!("{d}.cross_attn_q_norm.weight"), &[h / 2]);
            b.add_ones(&format!("{d}.cross_attn_k_norm.weight"), &[h / 2]);
            b.add_ones(&format!("{s}.ffn_norm.weight"), &[h]);
            b.add_f32(&format!("{s}.ffn_gate.weight"), &[ff, h], 30 + i, 0.05);
            b.add_f32(&format!("{s}.ffn_up.weight"), &[ff, h], 31 + i, 0.05);
            b.add_f32(&format!("{s}.ffn_down.weight"), &[h, ff], 32 + i, 0.05);
        }
        let dir = tempfile::tempdir().unwrap();
        let bytes = wire::container(&b.facts, &b.tensors);
        std::fs::write(dir.path().join("asr.gguf"), &bytes).unwrap();
        let policy = Arc::new(Mapping);
        let source = OpenedWeightSource::open_confined(dir.path(), "asr.gguf", "asr.gguf")
            .unwrap()
            .admit_and_map(policy.clone(), || Ok(()))
            .unwrap();
        let group =
            AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || {
                Ok(())
            })
            .unwrap();
        let resolved = gguf::resolve(&group, default_opts(), None).unwrap();
        assert!(resolved.has_t5_decoder());
        let dec = resolved.build_t5_decoder(default_limits()).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(dec.graph, vec![KeyedWeightFile::gguf_source(source)])
            .external_weight_mapping_admission(policy)
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let mut owned = BTreeMap::new();
        owned.insert(
            "input_ids".to_string(),
            Tensor::from_i64(&[1, 2], &[1, 3]).unwrap(),
        );
        owned.insert(
            "encoder_hidden_states".to_string(),
            Tensor::from_f32(&[1, 4, h], &vec![0.1f32; 4 * h]).unwrap(),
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

        // Step 2: decode 1 token with nonempty past KV (verifies partial RoPE offset + KV append).
        let mut step2 = BTreeMap::new();
        step2.insert(
            "input_ids".to_string(),
            Tensor::from_i64(&[1, 1], &[4]).unwrap(),
        );
        step2.insert(
            "encoder_hidden_states".to_string(),
            Tensor::from_f32(&[1, 4, h], &vec![0.1f32; 4 * h]).unwrap(),
        );
        for i in 0..2 {
            step2.insert(format!("past_key_values.{i}.key"), out[1 + 2 * i].clone());
            step2.insert(format!("past_key_values.{i}.value"), out[2 + 2 * i].clone());
        }
        let refs2: Vec<(&str, &Tensor)> = step2.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let out2 = session.run(&refs2).unwrap();
        let logits2 = out2[0].to_vec_f32();
        assert_eq!(logits2.len(), vocab);
        assert!(logits2.iter().all(|v| v.is_finite()));
    }
}

fn run_causal_prefill_and_decode(
    arch: &str,
    graph: onnx_runtime_ir::Graph,
    source: onnx_runtime_loader::AdmittedWeightSource,
    policy: Arc<Mapping>,
    vocab: usize,
) {
    let out_names: Vec<String> = graph
        .outputs()
        .iter()
        .map(|&v| graph.value(v).name.clone().unwrap_or_default())
        .collect();
    let logits_idx = out_names
        .iter()
        .position(|n| n == "logits")
        .unwrap_or_else(|| panic!("{arch} missing logits output in {out_names:?}"));
    let pk_idx = out_names
        .iter()
        .position(|n| n == "present.0.key")
        .unwrap_or_else(|| panic!("{arch} missing present.0.key in {out_names:?}"));
    let pv_idx = out_names
        .iter()
        .position(|n| n == "present.0.value")
        .unwrap_or_else(|| panic!("{arch} missing present.0.value in {out_names:?}"));
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph, vec![KeyedWeightFile::gguf_source(source)])
        .external_weight_mapping_admission(policy)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap_or_else(|e| panic!("session build {arch} failed: {e}"));
    let mut prefill = BTreeMap::new();
    prefill.insert(
        "input_ids".to_string(),
        Tensor::from_i64(&[1, 2], &[1, 2]).unwrap(),
    );
    prefill.insert(
        "position_ids".to_string(),
        Tensor::from_i64(&[1, 2], &[0, 1]).unwrap(),
    );
    prefill.insert(
        "past_key_values.0.key".to_string(),
        Tensor::from_f32(&[1, 2, 0, 4], &[]).unwrap(),
    );
    prefill.insert(
        "past_key_values.0.value".to_string(),
        Tensor::from_f32(&[1, 2, 0, 4], &[]).unwrap(),
    );
    let refs: Vec<(&str, &Tensor)> = prefill.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let out = session
        .run(&refs)
        .unwrap_or_else(|e| panic!("prefill {arch} failed: {e}"));
    let logits = out[logits_idx].to_vec_f32();
    assert_eq!(logits.len(), 2 * vocab, "{arch} prefill logits len");
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "{arch} non-finite prefill"
    );

    let mut decode = BTreeMap::new();
    decode.insert(
        "input_ids".to_string(),
        Tensor::from_i64(&[1, 1], &[3]).unwrap(),
    );
    decode.insert(
        "position_ids".to_string(),
        Tensor::from_i64(&[1, 1], &[2]).unwrap(),
    );
    decode.insert("past_key_values.0.key".to_string(), out[pk_idx].clone());
    decode.insert("past_key_values.0.value".to_string(), out[pv_idx].clone());
    let refs2: Vec<(&str, &Tensor)> = decode.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let out2 = session
        .run(&refs2)
        .unwrap_or_else(|e| panic!("decode {arch} failed: {e}"));
    let logits2 = out2[logits_idx].to_vec_f32();
    assert_eq!(logits2.len(), vocab, "{arch} decode logits len");
    assert!(
        logits2.iter().all(|v| v.is_finite()),
        "{arch} non-finite decode"
    );
}

#[test]
fn remaining_dense_moe_and_hybrid_causal_profiles_build_and_execute() {
    let (h, ff, vocab) = (8usize, 16usize, 10usize);
    for (arch, is_ln, has_gate) in [
        ("gptj", true, false),
        ("pockettts", true, false),
        ("qwen3tts", false, true),
        ("talkie", false, true),
        ("vllm-decision2", false, true),
        ("graniteswitch", false, true),
        ("gemma4-assistant", false, true),
        ("sensenova_u1", false, true),
        ("muse-glimmer", false, true),
        ("hrm_text", false, true),
        ("limite", false, true),
        ("ricursive", false, true),
        ("inkling2_loop", false, true),
    ] {
        let mut b = GgufBuilder::new(arch, &format!("tiny-{arch}"));
        b.u32(&format!("{arch}.context_length"), 32);
        b.u32(&format!("{arch}.embedding_length"), h as u32);
        b.u32(&format!("{arch}.feed_forward_length"), ff as u32);
        b.u32(&format!("{arch}.block_count"), 1);
        b.u32(&format!("{arch}.attention.head_count"), 2);
        if is_ln {
            b.f32(&format!("{arch}.attention.layer_norm_epsilon"), 1e-5);
        } else {
            b.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
        }
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("output_norm.weight", &[h]);
        if is_ln {
            b.add_zeros("output_norm.bias", &[h]);
        }
        b.add_f32("output.weight", &[vocab, h], 99, 0.05);
        b.add_ones("blk.0.attn_norm.weight", &[h]);
        if is_ln {
            b.add_zeros("blk.0.attn_norm.bias", &[h]);
        }
        b.add_f32("blk.0.attn_q.weight", &[h, h], 10, 0.05);
        b.add_f32("blk.0.attn_k.weight", &[h, h], 11, 0.05);
        b.add_f32("blk.0.attn_v.weight", &[h, h], 12, 0.05);
        b.add_f32("blk.0.attn_output.weight", &[h, h], 13, 0.05);
        if arch != "gptj" {
            b.add_ones("blk.0.ffn_norm.weight", &[h]);
            if is_ln {
                b.add_zeros("blk.0.ffn_norm.bias", &[h]);
            }
        }
        if has_gate {
            b.add_f32("blk.0.ffn_gate.weight", &[ff, h], 14, 0.05);
        }
        b.add_f32("blk.0.ffn_up.weight", &[ff, h], 15, 0.05);
        b.add_f32("blk.0.ffn_down.weight", &[h, ff], 16, 0.05);

        let dir = tempfile::tempdir().unwrap();
        let bytes = wire::container(&b.facts, &b.tensors);
        let fname = format!("{arch}.gguf");
        std::fs::write(dir.path().join(&fname), &bytes).unwrap();
        let policy = Arc::new(Mapping);
        let source = OpenedWeightSource::open_confined(dir.path(), &fname, &fname)
            .unwrap()
            .admit_and_map(policy.clone(), || Ok(()))
            .unwrap();
        let group =
            AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || {
                Ok(())
            })
            .unwrap();
        let resolved = gguf::resolve(&group, default_opts(), None)
            .unwrap_or_else(|e| panic!("resolve {arch} failed: {e}"));
        let built = resolved
            .build(SequenceInputKind::TokenIds, default_limits())
            .unwrap_or_else(|e| panic!("build {arch} failed: {e}"));
        assert!(built.graph.num_nodes() > 0, "{arch} empty graph");
        run_causal_prefill_and_decode(arch, built.graph, source, policy, vocab);
    }

    for arch in [
        "clef-omni",
        "muse-spark",
        "laguna",
        "grovemoe",
        "minimax-01",
        "minimax-m3",
        "k2-horizon",
        "beam",
        "ergo",
        "inkling2",
    ] {
        let mut b = GgufBuilder::new(arch, &format!("tiny-{arch}"));
        b.u32(&format!("{arch}.context_length"), 32);
        b.u32(&format!("{arch}.embedding_length"), h as u32);
        b.u32(&format!("{arch}.feed_forward_length"), ff as u32);
        b.u32(&format!("{arch}.expert_feed_forward_length"), ff as u32);
        b.u32(&format!("{arch}.block_count"), 1);
        b.u32(&format!("{arch}.attention.head_count"), 2);
        b.u32(&format!("{arch}.expert_count"), 4);
        b.u32(&format!("{arch}.expert_used_count"), 2);
        b.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("output_norm.weight", &[h]);
        b.add_f32("output.weight", &[vocab, h], 99, 0.05);
        b.add_ones("blk.0.attn_norm.weight", &[h]);
        b.add_f32("blk.0.attn_q.weight", &[h, h], 10, 0.05);
        b.add_f32("blk.0.attn_k.weight", &[h, h], 11, 0.05);
        b.add_f32("blk.0.attn_v.weight", &[h, h], 12, 0.05);
        b.add_f32("blk.0.attn_output.weight", &[h, h], 13, 0.05);
        b.add_ones("blk.0.ffn_norm.weight", &[h]);
        b.add_f32("blk.0.ffn_gate_inp.weight", &[4, h], 14, 0.05);
        b.add_f32("blk.0.ffn_gate_exps.weight", &[4, ff, h], 15, 0.05);
        b.add_f32("blk.0.ffn_up_exps.weight", &[4, ff, h], 16, 0.05);
        b.add_f32("blk.0.ffn_down_exps.weight", &[4, h, ff], 17, 0.05);

        let dir = tempfile::tempdir().unwrap();
        let bytes = wire::container(&b.facts, &b.tensors);
        let fname = format!("{arch}.gguf");
        std::fs::write(dir.path().join(&fname), &bytes).unwrap();
        let policy = Arc::new(Mapping);
        let source = OpenedWeightSource::open_confined(dir.path(), &fname, &fname)
            .unwrap()
            .admit_and_map(policy.clone(), || Ok(()))
            .unwrap();
        let group =
            AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || {
                Ok(())
            })
            .unwrap();
        let resolved = gguf::resolve(&group, default_opts(), None)
            .unwrap_or_else(|e| panic!("resolve {arch} failed: {e}"));
        let built = resolved
            .build(SequenceInputKind::TokenIds, default_limits())
            .unwrap_or_else(|e| panic!("build {arch} failed: {e}"));
        assert!(built.graph.num_nodes() > 0, "{arch} empty graph");
        run_causal_prefill_and_decode(arch, built.graph, source, policy, vocab);
    }

    for arch in ["plamo2", "zaya1", "clover_moe", "clef", "zonos3"] {
        let mut b = GgufBuilder::new(arch, &format!("tiny-{arch}"));
        b.u32(&format!("{arch}.context_length"), 32);
        b.u32(&format!("{arch}.embedding_length"), h as u32);
        b.u32(&format!("{arch}.feed_forward_length"), ff as u32);
        b.u32(&format!("{arch}.block_count"), 1);
        b.u32(&format!("{arch}.attention.head_count"), 2);
        b.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("output_norm.weight", &[h]);
        b.add_f32("output.weight", &[vocab, h], 99, 0.05);
        b.add_ones("blk.0.attn_norm.weight", &[h]);
        b.add_f32("blk.0.attn_q.weight", &[h, h], 10, 0.05);
        b.add_f32("blk.0.attn_k.weight", &[h, h], 11, 0.05);
        b.add_f32("blk.0.attn_v.weight", &[h, h], 12, 0.05);
        b.add_f32("blk.0.attn_output.weight", &[h, h], 13, 0.05);
        b.add_ones("blk.0.ffn_norm.weight", &[h]);
        b.add_f32("blk.0.ffn_gate.weight", &[ff, h], 14, 0.05);
        b.add_f32("blk.0.ffn_up.weight", &[ff, h], 15, 0.05);
        b.add_f32("blk.0.ffn_down.weight", &[h, ff], 16, 0.05);

        let dir = tempfile::tempdir().unwrap();
        let bytes = wire::container(&b.facts, &b.tensors);
        let fname = format!("{arch}.gguf");
        std::fs::write(dir.path().join(&fname), &bytes).unwrap();
        let policy = Arc::new(Mapping);
        let source = OpenedWeightSource::open_confined(dir.path(), &fname, &fname)
            .unwrap()
            .admit_and_map(policy.clone(), || Ok(()))
            .unwrap();
        let group =
            AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || {
                Ok(())
            })
            .unwrap();
        let resolved = gguf::resolve(&group, default_opts(), None)
            .unwrap_or_else(|e| panic!("resolve {arch} failed: {e}"));
        let built = resolved
            .build(SequenceInputKind::TokenIds, default_limits())
            .unwrap_or_else(|e| panic!("build {arch} failed: {e}"));
        assert!(built.graph.num_nodes() > 0, "{arch} empty graph");
        run_causal_prefill_and_decode(arch, built.graph, source, policy, vocab);
    }
}
