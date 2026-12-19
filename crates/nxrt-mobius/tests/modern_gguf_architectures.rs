//! End-to-end synthetic GGUF build + native CPU EP execution tests for modern
//! 2024-2026 `llama.cpp` architectures, verifying:
//! 1. Finite prefill + decode logits and state/KV carry updates through `InferenceSession`
//! 2. Zero consecutive `Reshape -> Reshape` chains in built graphs
//! 3. Namescoped node names, `graph.name` model identifier, and `ai.ggml.gguf.*` metadata
//! 4. Both plain F32 and packed Q4_0 weight execution
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedGgufGroup, KeyedWeightFile, OpenedWeightSource};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_metadata::SequenceInputKind;
use nxrt_mobius::{
    builder::Limits,
    gguf::{self, BuildOptions},
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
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
    fn new(arch: &str, name: &str, file_type: u32) -> Self {
        let mut b = Self {
            facts: Vec::new(),
            tensors: Vec::new(),
        };
        b.str("general.architecture", arch);
        b.str("general.name", name);
        b.u32("general.file_type", file_type);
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

    fn bool(&mut self, key: &str, val: bool) {
        self.facts.push((key.to_owned(), 7, vec![u8::from(val)]));
    }

    fn f32_array(&mut self, key: &str, vals: &[f32]) {
        let mut buf = Vec::with_capacity(4 + 8 + vals.len() * 4);
        buf.extend_from_slice(&6u32.to_le_bytes()); // GGUF_TYPE_FLOAT32
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.facts.push((key.to_owned(), 9, buf));
    }

    fn bool_array(&mut self, key: &str, vals: &[bool]) {
        let mut buf = Vec::with_capacity(4 + 8 + vals.len());
        buf.extend_from_slice(&7u32.to_le_bytes()); // GGUF_TYPE_BOOL
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.push(u8::from(v));
        }
        self.facts.push((key.to_owned(), 9, buf));
    }

    fn u32_array(&mut self, key: &str, vals: &[u32]) {
        let mut buf = Vec::with_capacity(4 + 8 + vals.len() * 4);
        buf.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.facts.push((key.to_owned(), 9, buf));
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

    fn add_ones(&mut self, name: &str, shape: &[usize]) {
        let n: usize = shape.iter().product();
        self.add_f32_exact(name, shape, &vec![1.0f32; n]);
    }

    fn add_q4_0(&mut self, name: &str, shape: &[usize], seed: usize) {
        let n: usize = shape.iter().product();
        assert_eq!(n % 32, 0, "Q4_0 tensor {name} must be multiple of 32");
        let mut bytes = Vec::with_capacity((n / 32) * 18);
        for blk in 0..(n / 32) {
            // F16 0x2800 = 1/32
            bytes.extend_from_slice(&0x2800u16.to_le_bytes());
            for j in 0..16 {
                let lo = (((blk * 7 + j + seed) % 7) + 5) as u8;
                let hi = (((blk * 11 + j + seed + 3) % 7) + 5) as u8;
                bytes.push(lo | (hi << 4));
            }
        }
        self.tensors.push((
            name.to_owned(),
            2,
            shape.iter().map(|&d| d as u64).collect(),
            bytes,
        ));
    }

    fn finish(self) -> Vec<u8> {
        wire::container(&self.facts, &self.tensors)
    }
}

fn assert_graph_hygiene(graph: &Graph, expected_name: &str, expected_arch: &str) {
    assert_eq!(graph.name, expected_name, "graph.name mismatch");
    let props: BTreeMap<&str, &str> = graph
        .model_metadata_props
        .iter()
        .map(|p| (p.key.as_str(), p.value.as_str()))
        .collect();
    assert_eq!(
        props.get("ai.ggml.gguf.general.architecture").copied(),
        Some(expected_arch)
    );
    assert_eq!(
        props.get("ai.ggml.gguf.general.name").copied(),
        Some(expected_name)
    );
    assert!(
        props.contains_key("ai.ggml.gguf.general.file_type"),
        "missing general.file_type metadata"
    );
    assert!(
        props.contains_key("ai.ggml.gguf.general.quantization_version"),
        "missing general.quantization_version metadata"
    );

    // Every node should have a non-empty name, and zero consecutive Reshape -> Reshape chains.
    let mut producer_op: BTreeMap<nxrt_ir::ValueId, &str> = BTreeMap::new();
    for (_, node) in graph.nodes().iter() {
        assert!(
            !node.name.is_empty(),
            "node {:?} missing name",
            node.op_type
        );
        for &out in node.outputs() {
            if let Some(vid) = out {
                producer_op.insert(vid, node.op_type.as_str());
            }
        }
    }
    let mut consecutive_reshapes = 0usize;
    for (_, node) in graph.nodes().iter() {
        if node.op_type == "Reshape"
            && let Some(Some(inp)) = node.inputs().first()
            && producer_op.get(inp).copied() == Some("Reshape")
        {
            consecutive_reshapes += 1;
        }
    }
    assert_eq!(
        consecutive_reshapes, 0,
        "found {consecutive_reshapes} consecutive Reshape ops in {expected_arch} graph"
    );
}

fn build_and_run_prefill_decode(
    gguf_bytes: &[u8],
    expected_name: &str,
    expected_arch: &str,
    vocab: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.gguf"), gguf_bytes).unwrap();
    let policy = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "model.gguf", "model.gguf")
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, gguf_bytes.len(), || {
            Ok(())
        })
        .unwrap();
    let opts = BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        cache_dtype: DataType::Float32,
        context_limit: None,
        max_layers: 16,
        max_tensors: 512,
        max_nodes: 8192,
        max_inline_bytes: 262_144,
    };
    let module = gguf::resolve(&group, opts, None)
        .unwrap_or_else(|e| panic!("resolve {expected_arch} failed: {e}"));
    let built = module
        .build(
            opts.sequence_source,
            Limits {
                max_nodes: opts.max_nodes,
                max_inline_bytes: opts.max_inline_bytes,
            },
        )
        .unwrap_or_else(|e| panic!("build {expected_arch} failed: {e}"));

    assert_graph_hygiene(&built.graph, expected_name, expected_arch);

    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(built.graph, vec![KeyedWeightFile::gguf_source(source)])
        .external_weight_mapping_admission(policy)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap_or_else(|e| panic!("session build {expected_arch} failed: {e}"));

    // Construct initial zero states dynamically from graph input shapes.
    let mut state_inputs: BTreeMap<String, Tensor> = BTreeMap::new();
    let mut state_pairs: Vec<(String, String)> = Vec::new();
    let mut pos_dtype = DataType::Int64;
    for info in session.inputs() {
        let name = info.name.as_str();
        if name == "input_ids" {
            continue;
        }
        if name == "position_ids" {
            pos_dtype = info.dtype;
            continue;
        }
        let shape: Vec<usize> = info
            .shape
            .iter()
            .enumerate()
            .map(|(axis, dim)| match dim {
                nxrt_ir::Dim::Static(n) => *n,
                _ => {
                    if axis == 0 {
                        1
                    } else {
                        0
                    }
                }
            })
            .collect();
        state_inputs.insert(name.to_owned(), Tensor::zeros(info.dtype, shape).unwrap());
    }
    let output_names: Vec<String> = session.outputs().iter().map(|o| o.name.clone()).collect();
    for in_name in state_inputs.keys() {
        let out_name = if let Some(rest) = in_name.strip_prefix("past_key_values.") {
            format!("present.{rest}")
        } else if let Some(rest) = in_name.strip_prefix("past_") {
            format!("present_{rest}")
        } else {
            in_name.replace("past", "present")
        };
        if output_names.contains(&out_name) {
            state_pairs.push((in_name.clone(), out_name));
        }
    }

    let make_positions = |vals: &[i64]| -> Tensor {
        if pos_dtype == DataType::Int32 {
            let bytes: Vec<u8> = vals
                .iter()
                .flat_map(|&v| (v as i32).to_le_bytes())
                .collect();
            Tensor::from_raw(DataType::Int32, vec![1, vals.len()], &bytes).unwrap()
        } else {
            Tensor::from_i64(&[1, vals.len()], vals).unwrap()
        }
    };

    // Prefill step: 3 tokens.
    let mut feeds: Vec<(String, Tensor)> = vec![
        (
            "input_ids".into(),
            Tensor::from_i64(&[1, 3], &[1, 2, 0]).unwrap(),
        ),
        ("position_ids".into(), make_positions(&[0, 1, 2])),
    ];
    for (k, v) in &state_inputs {
        feeds.push((k.clone(), v.clone()));
    }
    let feed_refs: Vec<(&str, &Tensor)> = feeds.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let prefill_out = session
        .run(&feed_refs)
        .unwrap_or_else(|e| panic!("prefill {expected_arch} failed: {e}"));

    let logits_idx = output_names.iter().position(|n| n == "logits").unwrap();
    let prefill_logits = prefill_out[logits_idx].to_vec_f32();
    assert_eq!(prefill_logits.len(), 3 * vocab);
    assert!(
        prefill_logits.iter().all(|v| v.is_finite()),
        "non-finite prefill logits in {expected_arch}: {prefill_logits:?}"
    );

    // Feed present states into a 1-token decode step.
    let mut decode_feeds: Vec<(String, Tensor)> = vec![
        ("input_ids".into(), Tensor::from_i64(&[1, 1], &[3]).unwrap()),
        ("position_ids".into(), make_positions(&[3])),
    ];
    for (in_name, out_name) in &state_pairs {
        let out_idx = output_names.iter().position(|n| n == out_name).unwrap();
        decode_feeds.push((in_name.clone(), prefill_out[out_idx].clone()));
    }
    let decode_refs: Vec<(&str, &Tensor)> =
        decode_feeds.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let decode_out = session
        .run(&decode_refs)
        .unwrap_or_else(|e| panic!("decode {expected_arch} failed: {e}"));
    let decode_logits = decode_out[logits_idx].to_vec_f32();
    assert_eq!(decode_logits.len(), vocab);
    assert!(
        decode_logits.iter().all(|v| v.is_finite()),
        "non-finite decode logits in {expected_arch}: {decode_logits:?}"
    );
}

#[test]
fn gemma3_swa_dual_rope_qk_norm_executes() {
    const D: usize = 16;
    const H: usize = 2;
    const KV: usize = 1;
    const HD: usize = 8;
    const FF: usize = 24;
    const V: usize = 7;
    const L: usize = 2;
    let mut g = GgufBuilder::new("gemma3", "gemma-3-test", 0);
    g.u32("gemma3.block_count", L as u32);
    g.u32("gemma3.embedding_length", D as u32);
    g.u32("gemma3.context_length", 32);
    g.u32("gemma3.vocab_size", V as u32);
    g.u32("gemma3.feed_forward_length", FF as u32);
    g.u32("gemma3.attention.head_count", H as u32);
    g.u32("gemma3.attention.head_count_kv", KV as u32);
    g.u32("gemma3.attention.key_length", HD as u32);
    g.u32("gemma3.attention.value_length", HD as u32);
    g.u32("gemma3.attention.sliding_window", 4);
    g.u32("gemma3.attention.sliding_window_pattern", 2);
    g.f32("gemma3.attention.layer_norm_rms_epsilon", 1e-6);
    g.f32("gemma3.rope.freq_base", 1_000_000.0);
    g.f32("gemma3.rope.freq_base_swa", 10_000.0);
    g.str("gemma3.rope.scaling.type", "linear");
    g.f32("gemma3.rope.scaling.factor", 8.0);
    g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
    g.add_ones("output_norm.weight", &[D]);
    for i in 0..L {
        let s = format!("blk.{i}");
        for r in [
            "attn_norm.weight",
            "post_attention_norm.weight",
            "ffn_norm.weight",
            "post_ffw_norm.weight",
        ] {
            g.add_ones(&format!("{s}.{r}"), &[D]);
        }
        g.add_ones(&format!("{s}.attn_q_norm.weight"), &[HD]);
        g.add_ones(&format!("{s}.attn_k_norm.weight"), &[HD]);
        g.add_f32(&format!("{s}.attn_q.weight"), &[H * HD, D], i + 2, 0.04);
        g.add_f32(&format!("{s}.attn_k.weight"), &[KV * HD, D], i + 3, 0.04);
        g.add_f32(&format!("{s}.attn_v.weight"), &[KV * HD, D], i + 4, 0.04);
        g.add_f32(
            &format!("{s}.attn_output.weight"),
            &[D, H * HD],
            i + 5,
            0.04,
        );
        g.add_f32(&format!("{s}.ffn_gate.weight"), &[FF, D], i + 6, 0.04);
        g.add_f32(&format!("{s}.ffn_up.weight"), &[FF, D], i + 7, 0.04);
        g.add_f32(&format!("{s}.ffn_down.weight"), &[D, FF], i + 8, 0.04);
    }
    build_and_run_prefill_decode(&g.finish(), "gemma-3-test", "gemma3", V);
}

#[test]
fn cohere2_parallel_swa_nope_executes() {
    const D: usize = 16;
    const H: usize = 2;
    const HD: usize = 8;
    const FF: usize = 24;
    const V: usize = 6;
    const L: usize = 2;
    let mut g = GgufBuilder::new("cohere2", "command-a-test", 0);
    g.u32("cohere2.block_count", L as u32);
    g.u32("cohere2.embedding_length", D as u32);
    g.u32("cohere2.context_length", 32);
    g.u32("cohere2.vocab_size", V as u32);
    g.u32("cohere2.feed_forward_length", FF as u32);
    g.u32("cohere2.attention.head_count", H as u32);
    g.u32("cohere2.attention.head_count_kv", 1);
    g.u32("cohere2.attention.sliding_window", 4);
    g.u32("cohere2.attention.sliding_window_pattern", 2);
    g.f32("cohere2.attention.layer_norm_epsilon", 1e-5);
    g.f32("cohere2.logit_scale", 0.25);
    g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
    g.add_ones("output_norm.weight", &[D]);
    for i in 0..L {
        let s = format!("blk.{i}");
        g.add_ones(&format!("{s}.attn_norm.weight"), &[D]);
        g.add_f32(&format!("{s}.attn_q.weight"), &[H * HD, D], i + 2, 0.04);
        g.add_f32(&format!("{s}.attn_k.weight"), &[HD, D], i + 3, 0.04);
        g.add_f32(&format!("{s}.attn_v.weight"), &[HD, D], i + 4, 0.04);
        g.add_f32(
            &format!("{s}.attn_output.weight"),
            &[D, H * HD],
            i + 5,
            0.04,
        );
        g.add_f32(&format!("{s}.ffn_gate.weight"), &[FF, D], i + 6, 0.04);
        g.add_f32(&format!("{s}.ffn_up.weight"), &[FF, D], i + 7, 0.04);
        g.add_f32(&format!("{s}.ffn_down.weight"), &[D, FF], i + 8, 0.04);
    }
    build_and_run_prefill_decode(&g.finish(), "command-a-test", "cohere2", V);
}

#[test]
fn smollm3_and_apertus_xielu_execute() {
    const D: usize = 16;
    const H: usize = 2;
    const HD: usize = 8;
    const FF: usize = 24;
    const V: usize = 6;
    // SmolLM3: layer 0 RoPE, layer 1 NoPE (no_rope_layer_step = 2).
    {
        let mut g = GgufBuilder::new("smollm3", "smollm3-test", 0);
        g.u32("smollm3.block_count", 2);
        g.u32("smollm3.embedding_length", D as u32);
        g.u32("smollm3.context_length", 32);
        g.u32("smollm3.vocab_size", V as u32);
        g.u32("smollm3.feed_forward_length", FF as u32);
        g.u32("smollm3.attention.head_count", H as u32);
        g.u32("smollm3.attention.head_count_kv", 1);
        g.u32("smollm3.rope.no_rope_layer_step", 2);
        g.f32("smollm3.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        for i in 0..2 {
            let s = format!("blk.{i}");
            g.add_ones(&format!("{s}.attn_norm.weight"), &[D]);
            g.add_ones(&format!("{s}.ffn_norm.weight"), &[D]);
            g.add_f32(&format!("{s}.attn_q.weight"), &[H * HD, D], i + 2, 0.04);
            g.add_f32(&format!("{s}.attn_k.weight"), &[HD, D], i + 3, 0.04);
            g.add_f32(&format!("{s}.attn_v.weight"), &[HD, D], i + 4, 0.04);
            g.add_f32(
                &format!("{s}.attn_output.weight"),
                &[D, H * HD],
                i + 5,
                0.04,
            );
            g.add_f32(&format!("{s}.ffn_gate.weight"), &[FF, D], i + 6, 0.04);
            g.add_f32(&format!("{s}.ffn_up.weight"), &[FF, D], i + 7, 0.04);
            g.add_f32(&format!("{s}.ffn_down.weight"), &[D, FF], i + 8, 0.04);
        }
        build_and_run_prefill_decode(&g.finish(), "smollm3-test", "smollm3", V);
    }

    // Apertus: xIELU MLP (`ffn_act.alpha_p`, `ffn_act.alpha_n`) + per-head Q/K RMSNorm.
    {
        let mut g = GgufBuilder::new("apertus", "apertus-8b-test", 0);
        g.u32("apertus.block_count", 1);
        g.u32("apertus.embedding_length", D as u32);
        g.u32("apertus.context_length", 32);
        g.u32("apertus.vocab_size", V as u32);
        g.u32("apertus.feed_forward_length", FF as u32);
        g.u32("apertus.attention.head_count", H as u32);
        g.u32("apertus.attention.head_count_kv", 1);
        g.f32("apertus.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_ones("blk.0.attn_q_norm.weight", &[HD]);
        g.add_ones("blk.0.attn_k_norm.weight", &[HD]);
        g.add_f32("blk.0.attn_q.weight", &[H * HD, D], 2, 0.04);
        g.add_f32("blk.0.attn_k.weight", &[HD, D], 3, 0.04);
        g.add_f32("blk.0.attn_v.weight", &[HD, D], 4, 0.04);
        g.add_f32("blk.0.attn_output.weight", &[D, H * HD], 5, 0.04);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 6, 0.04);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 7, 0.04);
        g.add_f32_exact("blk.0.ffn_act.alpha_p", &[1], &[0.8]);
        g.add_f32_exact("blk.0.ffn_act.alpha_n", &[1], &[0.8]);
        build_and_run_prefill_decode(&g.finish(), "apertus-8b-test", "apertus", V);
    }
}

#[test]
fn llama4_temp_tuning_nope_moe_and_gpt_oss_sinks_clamped_swiglu_execute() {
    const D: usize = 16;
    const H: usize = 2;
    const HD: usize = 8;
    const FF: usize = 16;
    const E: usize = 4;
    const V: usize = 6;

    // Llama 4: layer 0 RoPE + chunked SWA + dense FFN, layer 1 NoPE + temp tuning + Sigmoid MoE + shared expert.
    {
        let mut g = GgufBuilder::new("llama4", "llama-4-scout-test", 0);
        g.u32("llama4.block_count", 2);
        g.u32("llama4.embedding_length", D as u32);
        g.u32("llama4.context_length", 32);
        g.u32("llama4.vocab_size", V as u32);
        g.u32("llama4.feed_forward_length", FF as u32);
        g.u32("llama4.attention.head_count", H as u32);
        g.u32("llama4.attention.head_count_kv", 1);
        g.u32("llama4.attention.chunk_size", 4);
        g.u32("llama4.rope.no_rope_layer_step", 2);
        g.u32("llama4.expert_count", E as u32);
        g.u32("llama4.expert_used_count", 1);
        g.u32("llama4.expert_feed_forward_length", FF as u32);
        g.f32("llama4.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        for i in 0..2 {
            let s = format!("blk.{i}");
            g.add_ones(&format!("{s}.attn_norm.weight"), &[D]);
            g.add_ones(&format!("{s}.ffn_norm.weight"), &[D]);
            g.add_f32(&format!("{s}.attn_q.weight"), &[H * HD, D], i + 2, 0.04);
            g.add_f32(&format!("{s}.attn_k.weight"), &[HD, D], i + 3, 0.04);
            g.add_f32(&format!("{s}.attn_v.weight"), &[HD, D], i + 4, 0.04);
            g.add_f32(
                &format!("{s}.attn_output.weight"),
                &[D, H * HD],
                i + 5,
                0.04,
            );
            if i == 0 {
                g.add_f32(&format!("{s}.ffn_gate.weight"), &[FF, D], 6, 0.04);
                g.add_f32(&format!("{s}.ffn_up.weight"), &[FF, D], 7, 0.04);
                g.add_f32(&format!("{s}.ffn_down.weight"), &[D, FF], 8, 0.04);
            } else {
                g.add_f32(&format!("{s}.ffn_gate_inp.weight"), &[E, D], 9, 0.04);
                g.add_f32(&format!("{s}.ffn_gate_exps.weight"), &[E, FF, D], 10, 0.03);
                g.add_f32(&format!("{s}.ffn_up_exps.weight"), &[E, FF, D], 11, 0.03);
                g.add_f32(&format!("{s}.ffn_down_exps.weight"), &[E, D, FF], 12, 0.03);
                g.add_f32(&format!("{s}.ffn_gate_shexp.weight"), &[FF, D], 13, 0.04);
                g.add_f32(&format!("{s}.ffn_up_shexp.weight"), &[FF, D], 14, 0.04);
                g.add_f32(&format!("{s}.ffn_down_shexp.weight"), &[D, FF], 15, 0.04);
            }
        }
        build_and_run_prefill_decode(&g.finish(), "llama-4-scout-test", "llama4", V);
    }

    // GPT-OSS: alternating SWA, attention sinks, YaRN RoPE, TopKSoftmax + router/expert biases + ClampedSwiglu.
    {
        let mut g = GgufBuilder::new("gpt-oss", "gpt-oss-20b-test", 38);
        g.u32("gpt-oss.block_count", 2);
        g.u32("gpt-oss.embedding_length", D as u32);
        g.u32("gpt-oss.context_length", 64);
        g.u32("gpt-oss.vocab_size", V as u32);
        g.u32("gpt-oss.attention.head_count", H as u32);
        g.u32("gpt-oss.attention.head_count_kv", 1);
        g.u32("gpt-oss.attention.sliding_window", 4);
        g.u32("gpt-oss.expert_count", E as u32);
        g.u32("gpt-oss.expert_used_count", 2);
        g.u32("gpt-oss.expert_feed_forward_length", FF as u32);
        g.f32("gpt-oss.attention.layer_norm_rms_epsilon", 1e-5);
        g.str("gpt-oss.rope.scaling.type", "yarn");
        g.f32("gpt-oss.rope.scaling.factor", 32.0);
        g.u32("gpt-oss.rope.scaling.original_context_length", 16);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_f32("output.weight", &[V, D], 2, 0.05);
        for i in 0..2 {
            let s = format!("blk.{i}");
            g.add_ones(&format!("{s}.attn_norm.weight"), &[D]);
            g.add_ones(&format!("{s}.ffn_norm.weight"), &[D]);
            g.add_f32(&format!("{s}.attn_q.weight"), &[H * HD, D], i + 2, 0.04);
            g.add_f32(&format!("{s}.attn_q.bias"), &[H * HD], i + 20, 0.01);
            g.add_f32(&format!("{s}.attn_k.weight"), &[HD, D], i + 3, 0.04);
            g.add_f32(&format!("{s}.attn_k.bias"), &[HD], i + 21, 0.01);
            g.add_f32(&format!("{s}.attn_v.weight"), &[HD, D], i + 4, 0.04);
            g.add_f32(&format!("{s}.attn_v.bias"), &[HD], i + 22, 0.01);
            g.add_f32(
                &format!("{s}.attn_output.weight"),
                &[D, H * HD],
                i + 5,
                0.04,
            );
            g.add_f32(&format!("{s}.attn_output.bias"), &[D], i + 23, 0.01);
            g.add_f32(&format!("{s}.attn_sinks.weight"), &[H], i + 24, 0.1);
            g.add_f32(&format!("{s}.ffn_gate_inp.weight"), &[E, D], i + 9, 0.04);
            g.add_f32(&format!("{s}.ffn_gate_inp.bias"), &[E], i + 25, 0.02);
            g.add_f32(
                &format!("{s}.ffn_gate_exps.weight"),
                &[E, FF, D],
                i + 10,
                0.03,
            );
            g.add_f32(&format!("{s}.ffn_gate_exps.bias"), &[E, FF], i + 26, 0.01);
            g.add_f32(
                &format!("{s}.ffn_up_exps.weight"),
                &[E, FF, D],
                i + 11,
                0.03,
            );
            g.add_f32(&format!("{s}.ffn_up_exps.bias"), &[E, FF], i + 27, 0.01);
            g.add_f32(
                &format!("{s}.ffn_down_exps.weight"),
                &[E, D, FF],
                i + 12,
                0.03,
            );
            g.add_f32(&format!("{s}.ffn_down_exps.bias"), &[E, D], i + 28, 0.01);
        }
        build_and_run_prefill_decode(&g.finish(), "gpt-oss-20b-test", "gpt-oss", V);
    }
}

#[test]
fn deepseek2_mla_direct_and_lowrank_split_kv_b_execute() {
    const D: usize = 16;
    const H: usize = 2;
    const NOPE: usize = 6;
    const ROPE: usize = 4;
    const DK: usize = NOPE + ROPE;
    const DV: usize = 8;
    const KV_LORA: usize = 8;
    const Q_LORA: usize = 10;
    const FF: usize = 20;
    const E: usize = 4;
    const V: usize = 6;

    // DeepSeek-V3/R1 style: LowRank Q + Split attn_k_b/attn_v_b + YaRN + leading dense + Sigmoid MoE + exp_probs_b + shared expert.
    {
        let mut g = GgufBuilder::new("deepseek2", "deepseek-r1-test", 15);
        g.u32("deepseek2.block_count", 2);
        g.u32("deepseek2.embedding_length", D as u32);
        g.u32("deepseek2.context_length", 64);
        g.u32("deepseek2.vocab_size", V as u32);
        g.u32("deepseek2.feed_forward_length", FF as u32);
        g.u32("deepseek2.attention.head_count", H as u32);
        g.u32("deepseek2.attention.q_lora_rank", Q_LORA as u32);
        g.u32("deepseek2.attention.kv_lora_rank", KV_LORA as u32);
        g.u32("deepseek2.attention.key_length", DK as u32);
        g.u32("deepseek2.attention.value_length", DV as u32);
        g.u32("deepseek2.rope.dimension_count", ROPE as u32);
        g.f32("deepseek2.attention.layer_norm_rms_epsilon", 1e-6);
        g.str("deepseek2.rope.scaling.type", "yarn");
        g.f32("deepseek2.rope.scaling.factor", 40.0);
        g.u32("deepseek2.rope.scaling.original_context_length", 16);
        g.u32("deepseek2.expert_count", E as u32);
        g.u32("deepseek2.expert_used_count", 2);
        g.u32("deepseek2.expert_feed_forward_length", FF as u32);
        g.u32("deepseek2.expert_gating_func", 2);
        g.bool("deepseek2.expert_weights_norm", true);
        g.f32("deepseek2.expert_weights_scale", 2.5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_f32("output.weight", &[V, D], 2, 0.05);
        for i in 0..2 {
            let s = format!("blk.{i}");
            g.add_ones(&format!("{s}.attn_norm.weight"), &[D]);
            g.add_ones(&format!("{s}.ffn_norm.weight"), &[D]);
            g.add_f32(&format!("{s}.attn_q_a.weight"), &[Q_LORA, D], i + 3, 0.04);
            g.add_ones(&format!("{s}.attn_q_a_norm.weight"), &[Q_LORA]);
            g.add_f32(
                &format!("{s}.attn_q_b.weight"),
                &[H * DK, Q_LORA],
                i + 4,
                0.04,
            );
            g.add_f32(
                &format!("{s}.attn_kv_a_mqa.weight"),
                &[KV_LORA + ROPE, D],
                i + 5,
                0.04,
            );
            g.add_ones(&format!("{s}.attn_kv_a_norm.weight"), &[KV_LORA]);
            g.add_f32(
                &format!("{s}.attn_k_b.weight"),
                &[H, KV_LORA, NOPE],
                i + 6,
                0.04,
            );
            g.add_f32(
                &format!("{s}.attn_v_b.weight"),
                &[H, DV, KV_LORA],
                i + 7,
                0.04,
            );
            g.add_f32(
                &format!("{s}.attn_output.weight"),
                &[D, H * DV],
                i + 8,
                0.04,
            );
            if i == 0 {
                g.add_f32(&format!("{s}.ffn_gate.weight"), &[FF, D], 9, 0.04);
                g.add_f32(&format!("{s}.ffn_up.weight"), &[FF, D], 10, 0.04);
                g.add_f32(&format!("{s}.ffn_down.weight"), &[D, FF], 11, 0.04);
            } else {
                g.add_f32(&format!("{s}.ffn_gate_inp.weight"), &[E, D], 12, 0.04);
                g.add_f32(&format!("{s}.exp_probs_b.bias"), &[E], 13, 0.05);
                g.add_f32(&format!("{s}.ffn_gate_exps.weight"), &[E, FF, D], 14, 0.03);
                g.add_f32(&format!("{s}.ffn_up_exps.weight"), &[E, FF, D], 15, 0.03);
                g.add_f32(&format!("{s}.ffn_down_exps.weight"), &[E, D, FF], 16, 0.03);
                g.add_f32(&format!("{s}.ffn_gate_shexp.weight"), &[FF, D], 17, 0.04);
                g.add_f32(&format!("{s}.ffn_up_shexp.weight"), &[FF, D], 18, 0.04);
                g.add_f32(&format!("{s}.ffn_down_shexp.weight"), &[D, FF], 19, 0.04);
            }
        }
        build_and_run_prefill_decode(&g.finish(), "deepseek-r1-test", "deepseek2", V);
    }

    // DeepSeek-V2-Lite style: Direct Q + Fused attn_kv_b.
    {
        let mut g = GgufBuilder::new("deepseek2", "deepseek-v2-lite-test", 0);
        g.u32("deepseek2.block_count", 1);
        g.u32("deepseek2.embedding_length", D as u32);
        g.u32("deepseek2.context_length", 32);
        g.u32("deepseek2.vocab_size", V as u32);
        g.u32("deepseek2.feed_forward_length", FF as u32);
        g.u32("deepseek2.attention.head_count", H as u32);
        g.u32("deepseek2.attention.kv_lora_rank", KV_LORA as u32);
        g.u32("deepseek2.attention.key_length", DK as u32);
        g.u32("deepseek2.attention.value_length", DV as u32);
        g.u32("deepseek2.rope.dimension_count", ROPE as u32);
        g.f32("deepseek2.attention.layer_norm_rms_epsilon", 1e-6);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q.weight", &[H * DK, D], 2, 0.04);
        g.add_f32("blk.0.attn_kv_a_mqa.weight", &[KV_LORA + ROPE, D], 3, 0.04);
        g.add_ones("blk.0.attn_kv_a_norm.weight", &[KV_LORA]);
        g.add_f32(
            "blk.0.attn_kv_b.weight",
            &[H * (NOPE + DV), KV_LORA],
            4,
            0.04,
        );
        g.add_f32("blk.0.attn_output.weight", &[D, H * DV], 5, 0.04);
        g.add_f32("blk.0.ffn_gate.weight", &[FF, D], 6, 0.04);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 7, 0.04);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 8, 0.04);
        build_and_run_prefill_decode(&g.finish(), "deepseek-v2-lite-test", "deepseek2", V);
    }
}

#[test]
fn lfm2_mamba2_nemotron_h_moe_and_falcon_h1_hybrids_execute() {
    const D: usize = 32;
    const H: usize = 2;
    const HD: usize = 16;
    const FF: usize = 32;
    const E: usize = 4;
    const V: usize = 6;

    // 1. LFM2-MoE (layer 0 ShortConv + dense FFN, layer 1 GQA Attention + Sigmoid MoE + Q4_0 weights!)
    {
        let mut g = GgufBuilder::new("lfm2moe", "lfm2-8b-a1b-test", 2);
        g.u32("lfm2moe.block_count", 2);
        g.u32("lfm2moe.embedding_length", D as u32);
        g.u32("lfm2moe.context_length", 32);
        g.u32("lfm2moe.vocab_size", V as u32);
        g.u32("lfm2moe.feed_forward_length", FF as u32);
        g.u32("lfm2moe.attention.head_count", H as u32);
        g.u32("lfm2moe.attention.head_count_kv", 1);
        g.u32("lfm2moe.expert_count", E as u32);
        g.u32("lfm2moe.expert_used_count", 2);
        g.u32("lfm2moe.expert_feed_forward_length", FF as u32);
        g.f32("lfm2moe.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        // Layer 0: ShortConv + dense SwiGLU (with Q4_0 weights)
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_q4_0("blk.0.shortconv.in_proj.weight", &[3 * D, D], 2);
        g.add_f32("blk.0.shortconv.conv.weight", &[D, 3], 3, 0.05);
        g.add_q4_0("blk.0.shortconv.out_proj.weight", &[D, D], 4);
        g.add_q4_0("blk.0.ffn_gate.weight", &[FF, D], 5);
        g.add_q4_0("blk.0.ffn_up.weight", &[FF, D], 6);
        g.add_q4_0("blk.0.ffn_down.weight", &[D, FF], 7);
        // Layer 1: GQA + QK-norm + Sigmoid MoE + exp_probs_b
        g.add_ones("blk.1.attn_norm.weight", &[D]);
        g.add_ones("blk.1.ffn_norm.weight", &[D]);
        g.add_ones("blk.1.attn_q_norm.weight", &[HD]);
        g.add_ones("blk.1.attn_k_norm.weight", &[HD]);
        g.add_q4_0("blk.1.attn_q.weight", &[H * HD, D], 8);
        g.add_q4_0("blk.1.attn_k.weight", &[HD, D], 9);
        g.add_q4_0("blk.1.attn_v.weight", &[HD, D], 10);
        g.add_q4_0("blk.1.attn_output.weight", &[D, H * HD], 11);
        g.add_f32("blk.1.ffn_gate_inp.weight", &[E, D], 12, 0.04);
        g.add_f32("blk.1.exp_probs_b.bias", &[E], 13, 0.02);
        g.add_q4_0("blk.1.ffn_gate_exps.weight", &[E, FF, D], 14);
        g.add_q4_0("blk.1.ffn_up_exps.weight", &[E, FF, D], 15);
        g.add_q4_0("blk.1.ffn_down_exps.weight", &[E, D, FF], 16);
        build_and_run_prefill_decode(&g.finish(), "lfm2-8b-a1b-test", "lfm2moe", V);
    }

    // 1b. LFM2 & LFM2-MoE with real llama.cpp `token_embd_norm.weight` final norm (no `output_norm.weight`).
    for arch in ["lfm2", "lfm2moe"] {
        let mut g = GgufBuilder::new(arch, &format!("{arch}-token-embd-norm-test"), 2);
        g.u32(&format!("{arch}.block_count"), 2);
        g.u32(&format!("{arch}.embedding_length"), D as u32);
        g.u32(&format!("{arch}.context_length"), 32);
        g.u32(&format!("{arch}.vocab_size"), V as u32);
        g.u32(&format!("{arch}.feed_forward_length"), FF as u32);
        g.u32(&format!("{arch}.attention.head_count"), H as u32);
        g.u32(&format!("{arch}.attention.head_count_kv"), 1);
        g.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5);
        if arch == "lfm2moe" {
            g.u32("lfm2moe.expert_count", E as u32);
            g.u32("lfm2moe.expert_used_count", 2);
            g.u32("lfm2moe.expert_feed_forward_length", FF as u32);
        }
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("token_embd_norm.weight", &[D]);
        // Layer 0: ShortConv + dense SwiGLU
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_q4_0("blk.0.shortconv.in_proj.weight", &[3 * D, D], 2);
        g.add_f32("blk.0.shortconv.conv.weight", &[D, 3], 3, 0.05);
        g.add_q4_0("blk.0.shortconv.out_proj.weight", &[D, D], 4);
        g.add_q4_0("blk.0.ffn_gate.weight", &[FF, D], 5);
        g.add_q4_0("blk.0.ffn_up.weight", &[FF, D], 6);
        g.add_q4_0("blk.0.ffn_down.weight", &[D, FF], 7);
        // Layer 1: GQA + QK-norm + FFN (or MoE)
        g.add_ones("blk.1.attn_norm.weight", &[D]);
        g.add_ones("blk.1.ffn_norm.weight", &[D]);
        g.add_ones("blk.1.attn_q_norm.weight", &[HD]);
        g.add_ones("blk.1.attn_k_norm.weight", &[HD]);
        g.add_q4_0("blk.1.attn_q.weight", &[H * HD, D], 8);
        g.add_q4_0("blk.1.attn_k.weight", &[HD, D], 9);
        g.add_q4_0("blk.1.attn_v.weight", &[HD, D], 10);
        g.add_q4_0("blk.1.attn_output.weight", &[D, H * HD], 11);
        if arch == "lfm2moe" {
            g.add_f32("blk.1.ffn_gate_inp.weight", &[E, D], 12, 0.04);
            g.add_f32("blk.1.exp_probs_b.bias", &[E], 13, 0.02);
            g.add_q4_0("blk.1.ffn_gate_exps.weight", &[E, FF, D], 14);
            g.add_q4_0("blk.1.ffn_up_exps.weight", &[E, FF, D], 15);
            g.add_q4_0("blk.1.ffn_down_exps.weight", &[E, D, FF], 16);
        } else {
            g.add_q4_0("blk.1.ffn_gate.weight", &[FF, D], 12);
            g.add_q4_0("blk.1.ffn_up.weight", &[FF, D], 13);
            g.add_q4_0("blk.1.ffn_down.weight", &[D, FF], 14);
        }
        build_and_run_prefill_decode(
            &g.finish(),
            &format!("{arch}-token-embd-norm-test"),
            arch,
            V,
        );
    }

    // 2. Nemotron-H-MoE: 4 single-stage layers (Mamba-2, Attention NoPE, Relu2 MLP, Relu2 MoE + shared)
    {
        const D_INNER: usize = 32;
        const D_STATE: usize = 8;
        const N_GROUPS: usize = 2;
        const N_HEADS: usize = 4;
        const CONV_K: usize = 4;
        let conv_c = D_INNER + 2 * N_GROUPS * D_STATE;
        let proj_out = D_INNER + conv_c + N_HEADS;

        let mut g = GgufBuilder::new("nemotron_h_moe", "nemotron-3-nano-test", 0);
        g.u32("nemotron_h_moe.block_count", 4);
        g.u32("nemotron_h_moe.embedding_length", D as u32);
        g.u32("nemotron_h_moe.context_length", 32);
        g.u32("nemotron_h_moe.vocab_size", V as u32);
        g.u32("nemotron_h_moe.feed_forward_length", FF as u32);
        g.u32("nemotron_h_moe.attention.head_count", H as u32);
        g.u32("nemotron_h_moe.attention.head_count_kv", 1);
        g.u32("nemotron_h_moe.ssm.inner_size", D_INNER as u32);
        g.u32("nemotron_h_moe.ssm.state_size", D_STATE as u32);
        g.u32("nemotron_h_moe.ssm.group_count", N_GROUPS as u32);
        g.u32("nemotron_h_moe.ssm.time_step_rank", N_HEADS as u32);
        g.u32("nemotron_h_moe.ssm.conv_kernel", CONV_K as u32);
        g.u32("nemotron_h_moe.expert_count", E as u32);
        g.u32("nemotron_h_moe.expert_used_count", 2);
        g.u32("nemotron_h_moe.expert_feed_forward_length", FF as u32);
        g.f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        // Layer 0: Mamba-2
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_f32("blk.0.ssm_in.weight", &[proj_out, D], 2, 0.03);
        g.add_f32("blk.0.ssm_conv1d.weight", &[conv_c, CONV_K], 3, 0.03);
        g.add_f32("blk.0.ssm_conv1d.bias", &[conv_c], 4, 0.01);
        g.add_f32("blk.0.ssm_dt.bias", &[N_HEADS], 5, 0.02);
        g.add_f32_exact("blk.0.ssm_a", &[N_HEADS], &[-0.5, -0.8, -1.0, -1.2]);
        g.add_ones("blk.0.ssm_d", &[N_HEADS]);
        g.add_ones("blk.0.ssm_norm.weight", &[D_INNER]);
        g.add_f32("blk.0.ssm_out.weight", &[D, D_INNER], 6, 0.03);
        // Layer 1: Attention (NoPE)
        g.add_ones("blk.1.attn_norm.weight", &[D]);
        g.add_f32("blk.1.attn_q.weight", &[H * HD, D], 7, 0.03);
        g.add_f32("blk.1.attn_k.weight", &[HD, D], 8, 0.03);
        g.add_f32("blk.1.attn_v.weight", &[HD, D], 9, 0.03);
        g.add_f32("blk.1.attn_output.weight", &[D, H * HD], 10, 0.03);
        // Layer 2: Plain ReluSquared MLP (norm stored under attn_norm)
        g.add_ones("blk.2.attn_norm.weight", &[D]);
        g.add_f32("blk.2.ffn_up.weight", &[FF, D], 11, 0.03);
        g.add_f32("blk.2.ffn_down.weight", &[D, FF], 12, 0.03);
        // Layer 3: Plain ReluSquared MoE + Plain ReluSquared shared expert
        g.add_ones("blk.3.attn_norm.weight", &[D]);
        g.add_f32("blk.3.ffn_gate_inp.weight", &[E, D], 13, 0.03);
        g.add_f32("blk.3.exp_probs_b.bias", &[E], 14, 0.02);
        g.add_f32("blk.3.ffn_up_exps.weight", &[E, FF, D], 15, 0.03);
        g.add_f32("blk.3.ffn_down_exps.weight", &[E, D, FF], 16, 0.03);
        g.add_f32("blk.3.ffn_up_shexp.weight", &[FF, D], 17, 0.03);
        g.add_f32("blk.3.ffn_down_shexp.weight", &[D, FF], 18, 0.03);
        build_and_run_prefill_decode(&g.finish(), "nemotron-3-nano-test", "nemotron_h_moe", V);
    }

    // 3. Falcon-H1: Parallel Attention + Mamba-2 in the same layer!
    {
        const D_INNER: usize = 32;
        const D_STATE: usize = 8;
        const N_GROUPS: usize = 2;
        const N_HEADS: usize = 4;
        const CONV_K: usize = 4;
        let conv_c = D_INNER + 2 * N_GROUPS * D_STATE;
        let proj_out = D_INNER + conv_c + N_HEADS;

        let mut g = GgufBuilder::new("falcon-h1", "falcon-h1-test", 0);
        g.u32("falcon-h1.block_count", 1);
        g.u32("falcon-h1.embedding_length", D as u32);
        g.u32("falcon-h1.context_length", 32);
        g.u32("falcon-h1.vocab_size", V as u32);
        g.u32("falcon-h1.feed_forward_length", FF as u32);
        g.u32("falcon-h1.attention.head_count", H as u32);
        g.u32("falcon-h1.attention.head_count_kv", 1);
        g.u32("falcon-h1.ssm.inner_size", D_INNER as u32);
        g.u32("falcon-h1.ssm.state_size", D_STATE as u32);
        g.u32("falcon-h1.ssm.group_count", N_GROUPS as u32);
        g.u32("falcon-h1.ssm.time_step_rank", N_HEADS as u32);
        g.u32("falcon-h1.ssm.conv_kernel", CONV_K as u32);
        g.f32("falcon-h1.attention.layer_norm_rms_epsilon", 1e-5);
        g.f32("falcon-h1.embedding_scale", 2.0);
        g.f32("falcon-h1.ssm.out_scale", 0.5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q.weight", &[H * HD, D], 2, 0.03);
        g.add_f32("blk.0.attn_k.weight", &[HD, D], 3, 0.03);
        g.add_f32("blk.0.attn_v.weight", &[HD, D], 4, 0.03);
        g.add_f32("blk.0.attn_output.weight", &[D, H * HD], 5, 0.03);
        g.add_f32("blk.0.ssm_in.weight", &[proj_out, D], 6, 0.03);
        g.add_f32("blk.0.ssm_conv1d.weight", &[conv_c, CONV_K], 7, 0.03);
        g.add_f32("blk.0.ssm_dt.bias", &[N_HEADS], 8, 0.02);
        g.add_f32_exact("blk.0.ssm_a", &[N_HEADS], &[-0.5, -0.8, -1.0, -1.2]);
        g.add_ones("blk.0.ssm_d", &[N_HEADS]);
        g.add_f32("blk.0.ssm_out.weight", &[D, D_INNER], 9, 0.03);
        g.add_f32("blk.0.ffn_gate.weight", &[FF, D], 10, 0.03);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 11, 0.03);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 12, 0.03);
        build_and_run_prefill_decode(&g.finish(), "falcon-h1-test", "falcon-h1", V);
    }
}

/// Gemma 4 Edge (E2B/E4B style): Per-Layer Embeddings, layers 0 (SWA) and 1
/// (global) with their own KV, and layers 2..3 sharing it.
fn gemma4_edge_gguf() -> Vec<u8> {
    const V: usize = 16;
    const D: usize = 16;
    const H: usize = 2;
    const HD_SWA: usize = 8;
    const HD_FULL: usize = 8;
    const FF: usize = 16;
    const PLE_DIM: usize = 8;
    const LAYERS: usize = 4;
    let mut g = GgufBuilder::new("gemma4", "gemma4-edge-ple-kvshare-test", 0);
    g.u32("gemma4.block_count", LAYERS as u32);
    g.u32("gemma4.embedding_length", D as u32);
    g.u32("gemma4.context_length", 32);
    g.u32("gemma4.vocab_size", V as u32);
    g.u32("gemma4.feed_forward_length", FF as u32);
    g.u32("gemma4.embedding_length_per_layer_input", PLE_DIM as u32);
    g.u32("gemma4.attention.shared_kv_layers", 2);
    g.u32("gemma4.attention.head_count", H as u32);
    g.u32("gemma4.attention.head_count_kv", 1);
    g.u32("gemma4.attention.key_length", HD_FULL as u32);
    g.u32("gemma4.attention.value_length", HD_FULL as u32);
    g.u32("gemma4.attention.key_length_swa", HD_SWA as u32);
    g.u32("gemma4.attention.value_length_swa", HD_SWA as u32);
    g.u32("gemma4.attention.sliding_window", 4);
    // Layers 0 (SWA, own KV), 1 (Global, own KV), 2 (SWA -> shares layer 0), 3 (Global -> shares layer 1)
    g.bool_array(
        "gemma4.attention.sliding_window_pattern",
        &[true, false, true, false],
    );
    g.f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6);
    g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
    g.add_ones("output_norm.weight", &[D]);
    g.add_ones("rope_freqs.weight", &[HD_FULL / 2]);
    g.add_f32(
        "per_layer_token_embd.weight",
        &[V, LAYERS * PLE_DIM],
        2,
        0.04,
    );
    g.add_f32(
        "per_layer_model_proj.weight",
        &[LAYERS * PLE_DIM, D],
        3,
        0.04,
    );
    g.add_ones("per_layer_proj_norm.weight", &[PLE_DIM]);
    for i in 0..LAYERS {
        g.add_ones(&format!("blk.{i}.attn_norm.weight"), &[D]);
        g.add_ones(&format!("blk.{i}.post_attention_norm.weight"), &[D]);
        g.add_ones(&format!("blk.{i}.attn_q_norm.weight"), &[HD_FULL]);
        g.add_f32(
            &format!("blk.{i}.attn_q.weight"),
            &[H * HD_FULL, D],
            10 + i,
            0.04,
        );
        if i < 2 {
            g.add_ones(&format!("blk.{i}.attn_k_norm.weight"), &[HD_FULL]);
            g.add_f32(
                &format!("blk.{i}.attn_k.weight"),
                &[HD_FULL, D],
                20 + i,
                0.04,
            );
            g.add_f32(
                &format!("blk.{i}.attn_v.weight"),
                &[HD_FULL, D],
                30 + i,
                0.04,
            );
        } else if i == 2 {
            // Published Unsloth E2B/E4B GGUFs retain unused K/V tensors on shared layer 2
            g.add_ones("blk.2.attn_k_norm.weight", &[HD_FULL]);
            g.add_f32("blk.2.attn_k.weight", &[HD_FULL, D], 22, 0.04);
            g.add_f32("blk.2.attn_v.weight", &[HD_FULL, D], 32, 0.04);
        }
        g.add_f32(
            &format!("blk.{i}.attn_output.weight"),
            &[D, H * HD_FULL],
            40 + i,
            0.04,
        );
        g.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[D]);
        g.add_ones(&format!("blk.{i}.post_ffw_norm.weight"), &[D]);
        g.add_f32(&format!("blk.{i}.ffn_gate.weight"), &[FF, D], 50 + i, 0.04);
        g.add_f32(&format!("blk.{i}.ffn_up.weight"), &[FF, D], 60 + i, 0.04);
        g.add_f32(&format!("blk.{i}.ffn_down.weight"), &[D, FF], 70 + i, 0.04);
        g.add_f32(
            &format!("blk.{i}.inp_gate.weight"),
            &[PLE_DIM, D],
            80 + i,
            0.04,
        );
        g.add_f32(&format!("blk.{i}.proj.weight"), &[D, PLE_DIM], 90 + i, 0.04);
        g.add_ones(&format!("blk.{i}.post_norm.weight"), &[D]);
    }
    g.finish()
}

fn build_graph_from_gguf(
    gguf_bytes: &[u8],
) -> (
    tempfile::TempDir,
    Arc<Mapping>,
    nxrt_loader::AdmittedWeightSource,
    Graph,
) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.gguf"), gguf_bytes).unwrap();
    let policy = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "model.gguf", "model.gguf")
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, gguf_bytes.len(), || {
            Ok(())
        })
        .unwrap();
    let opts = BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        cache_dtype: DataType::Float32,
        context_limit: None,
        max_layers: 16,
        max_tensors: 512,
        max_nodes: 8192,
        max_inline_bytes: 262_144,
    };
    let module = gguf::resolve(&group, opts, None).expect("resolve");
    let built = module
        .build(
            opts.sequence_source,
            Limits {
                max_nodes: opts.max_nodes,
                max_inline_bytes: opts.max_inline_bytes,
            },
        )
        .expect("build");
    (dir, policy, source, built.graph)
}

fn run_session_tokens(
    graph: Graph,
    source: nxrt_loader::AdmittedWeightSource,
    policy: Arc<Mapping>,
    token_steps: &[Vec<i64>],
) -> Vec<Vec<f32>> {
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph, vec![KeyedWeightFile::gguf_source(source)])
        .external_weight_mapping_admission(policy)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .expect("session build");

    let mut state_inputs: BTreeMap<String, Tensor> = BTreeMap::new();
    let mut state_pairs: Vec<(String, String)> = Vec::new();
    let mut pos_dtype = DataType::Int64;
    for info in session.inputs() {
        let name = info.name.as_str();
        if name == "input_ids" {
            continue;
        }
        if name == "position_ids" {
            pos_dtype = info.dtype;
            continue;
        }
        let shape: Vec<usize> = info
            .shape
            .iter()
            .enumerate()
            .map(|(axis, dim)| match dim {
                nxrt_ir::Dim::Static(n) => *n,
                _ => usize::from(axis == 0),
            })
            .collect();
        state_inputs.insert(name.to_owned(), Tensor::zeros(info.dtype, shape).unwrap());
    }
    let output_names: Vec<String> = session.outputs().iter().map(|o| o.name.clone()).collect();
    for in_name in state_inputs.keys() {
        let out_name = if let Some(rest) = in_name.strip_prefix("past_key_values.") {
            format!("present.{rest}")
        } else if let Some(rest) = in_name.strip_prefix("past_") {
            format!("present_{rest}")
        } else {
            in_name.replace("past", "present")
        };
        if output_names.contains(&out_name) {
            state_pairs.push((in_name.clone(), out_name));
        }
    }

    let mut pos_offset = 0i64;
    let mut all_logits = Vec::new();
    for tokens in token_steps {
        let seq = tokens.len();
        let ids = Tensor::from_i64(&[1, seq], tokens).unwrap();
        let pos_vals: Vec<i64> = (pos_offset..pos_offset + seq as i64).collect();
        let pos = if pos_dtype == DataType::Int32 {
            let bytes: Vec<u8> = pos_vals
                .iter()
                .flat_map(|&p| (p as i32).to_le_bytes())
                .collect();
            Tensor::from_raw(DataType::Int32, vec![1, seq], &bytes).unwrap()
        } else {
            Tensor::from_i64(&[1, seq], &pos_vals).unwrap()
        };
        let mut feeds: Vec<(&str, &Tensor)> = vec![("input_ids", &ids), ("position_ids", &pos)];
        for (name, tensor) in &state_inputs {
            feeds.push((name.as_str(), tensor));
        }
        let out = session.run(&feeds).expect("session run");
        let logits_idx = output_names
            .iter()
            .position(|n| n == "logits")
            .expect("logits output");
        let logits = out[logits_idx].to_vec_f32();
        all_logits.push(logits);
        for (past, present) in &state_pairs {
            if let Some(idx) = output_names.iter().position(|n| n == present) {
                state_inputs.insert(past.clone(), out[idx].clone());
            }
        }
        pos_offset += seq as i64;
    }
    all_logits
}

#[test]
fn package_gguf_functions_executes_directly_on_cpu_ep_with_optimization_none() {
    // Packed Q4_0 MoE GGUF exercises pkg.gguf::GetRows, MulMat, and MulMatId with
    // opset-29 model-local functions and zero pkg.nxrt.* nodes in the Mobius graph.
    const V: usize = 32;
    const D: usize = 32;
    const H: usize = 4;
    const HD: usize = 8;
    const FF: usize = 32;
    const E: usize = 4;
    const K: usize = 2;

    let mut g = GgufBuilder::new("qwen3moe", "pkg-gguf-direct-test", 2);
    g.u32("qwen3moe.block_count", 1);
    g.u32("qwen3moe.embedding_length", D as u32);
    g.u32("qwen3moe.context_length", 32);
    g.u32("qwen3moe.vocab_size", V as u32);
    g.u32("qwen3moe.feed_forward_length", FF as u32);
    g.u32("qwen3moe.expert_feed_forward_length", FF as u32);
    g.u32("qwen3moe.expert_count", E as u32);
    g.u32("qwen3moe.expert_used_count", K as u32);
    g.u32("qwen3moe.attention.head_count", H as u32);
    g.u32("qwen3moe.attention.head_count_kv", 2);
    g.f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-5);
    g.add_q4_0("token_embd.weight", &[V, D], 1);
    g.add_ones("output_norm.weight", &[D]);
    g.add_ones("blk.0.attn_norm.weight", &[D]);
    g.add_ones("blk.0.ffn_norm.weight", &[D]);
    g.add_ones("blk.0.attn_q_norm.weight", &[HD]);
    g.add_ones("blk.0.attn_k_norm.weight", &[HD]);
    g.add_q4_0("blk.0.attn_q.weight", &[H * HD, D], 2);
    g.add_q4_0("blk.0.attn_k.weight", &[2 * HD, D], 3);
    g.add_q4_0("blk.0.attn_v.weight", &[2 * HD, D], 4);
    g.add_q4_0("blk.0.attn_output.weight", &[D, H * HD], 5);
    g.add_f32("blk.0.ffn_gate_inp.weight", &[E, D], 6, 0.05);
    g.add_q4_0("blk.0.ffn_gate_exps.weight", &[E, FF, D], 7);
    g.add_q4_0("blk.0.ffn_up_exps.weight", &[E, FF, D], 8);
    g.add_q4_0("blk.0.ffn_down_exps.weight", &[E, D, FF], 9);
    let bytes = g.finish();

    let (_dir1, policy1, source1, mut pkg_graph) = build_graph_from_gguf(&bytes);
    let (_dir2, policy2, source2, ref_pkg_graph) = build_graph_from_gguf(&bytes);

    // `gguf::build` packages `pkg.gguf` calls by default; calling the pass again is idempotent.
    let repackaged =
        gguf::package_gguf_functions(&mut pkg_graph).expect("idempotent package_gguf_functions");
    assert_eq!(
        repackaged, 0,
        "default GGUF build should already be packaged"
    );

    let mut mul_mat_calls = 0usize;
    let mut get_rows_calls = 0usize;
    let mut mul_mat_id_calls = 0usize;
    for (_, node) in pkg_graph.nodes().iter() {
        assert!(
            !node.domain().starts_with("pkg.nxrt"),
            "Mobius graph must never emit EP-private pkg.nxrt ops: {}",
            node.domain()
        );
        if node.domain() == nxrt_ir::gguf_functions::DOMAIN {
            assert!(
                node.verified_function_specialization().is_some(),
                "pkg.gguf node {} must be stamped verified",
                node.op_type
            );
            match node.op_type.as_str() {
                "MulMat" => mul_mat_calls += 1,
                "GetRows" => get_rows_calls += 1,
                "MulMatId" => mul_mat_id_calls += 1,
                _ => {}
            }
        }
    }
    assert!(
        mul_mat_calls >= 5,
        "expected MulMat calls, got {mul_mat_calls}"
    );
    assert_eq!(get_rows_calls, 1, "expected 1 GetRows call");
    assert_eq!(mul_mat_id_calls, 3, "expected 3 MulMatId calls");
    assert!(!pkg_graph.model_functions.is_empty());
    for func in pkg_graph.model_functions.values() {
        assert!(
            func.declaration
                .opset_import
                .iter()
                .all(|op| op.domain.is_empty() && op.version == 29),
            "pkg.gguf model-local function {} must lower strictly to standard ONNX opset 29",
            func.declaration.name
        );
    }

    // Round-trip `ref_pkg_graph` through ONNX protobuf with `retain = false` so
    // every `pkg.gguf` model-local function inlines to pure standard ONNX opset 29,
    // then verify numerical parity against direct CPU EP execution (`optimization=none`).
    let (bound_ref_graph, bound_weights) = nxrt_loader::bind_graph_keyed_weights(
        ref_pkg_graph,
        &[KeyedWeightFile::gguf_source(source2.clone())],
        Some(policy2.clone()),
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .expect("bind keyed weights for reference export");
    let model_bytes = nxrt_loader::encode_model(
        &nxrt_loader::Model::new(&bound_ref_graph).with_weights(&bound_weights),
    )
    .expect("encode packaged pkg.gguf model");
    let (ref_graph, ref_weights) = nxrt_loader::load_model_bytes_with_keyed_weights_filtered(
        &model_bytes,
        _dir2.path(),
        &[],
        &|_, _, _, _, _| false,
        Some(policy2.clone()),
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .expect("inline pkg.gguf model-local functions to opset 29");
    assert!(
        ref_graph
            .nodes()
            .values()
            .all(|n| n.domain() != nxrt_ir::gguf_functions::DOMAIN),
        "inlined reference graph must contain zero pkg.gguf nodes"
    );

    let steps = vec![vec![1i64, 5, 12], vec![3i64]];
    let mut ref_session = InferenceSession::builder()
        .model_graph(ref_graph, ref_weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .expect("build inlined opset-29 reference session");
    let mut ref_out = Vec::new();
    let mut cache: BTreeMap<String, Tensor> = BTreeMap::new();
    let mut offset = 0usize;
    for chunk in &steps {
        let tokens = Tensor::from_i64(&[1, chunk.len()], chunk).unwrap();
        let positions = Tensor::from_i64(
            &[1, chunk.len()],
            &(offset..offset + chunk.len())
                .map(|p| p as i64)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut owned_inputs: Vec<(String, Tensor)> = Vec::new();
        for input in ref_session.inputs() {
            if input.name == "input_ids" || input.name == "position_ids" {
                continue;
            }
            if let Some(prev) = cache.get(&input.name) {
                owned_inputs.push((input.name.clone(), prev.clone()));
            } else {
                let shape: Vec<usize> = input
                    .shape
                    .iter()
                    .enumerate()
                    .map(|(idx, d)| d.as_static().unwrap_or(if idx == 0 { 1 } else { 0 }))
                    .collect();
                owned_inputs.push((
                    input.name.clone(),
                    Tensor::zeros(input.dtype, shape).unwrap(),
                ));
            }
        }
        let mut feed: Vec<(&str, &Tensor)> =
            vec![("input_ids", &tokens), ("position_ids", &positions)];
        for (name, tensor) in &owned_inputs {
            feed.push((name.as_str(), tensor));
        }
        let out_names: Vec<String> = ref_session
            .outputs()
            .iter()
            .map(|o| o.name.clone())
            .collect();
        let results = ref_session.run(&feed).unwrap();
        let mut next_cache = BTreeMap::new();
        for (name, tensor) in out_names.into_iter().zip(results) {
            if name == "logits" {
                ref_out.push(tensor.to_vec_f32());
            } else if let Some(rest) = name.strip_prefix("present.") {
                next_cache.insert(format!("past_key_values.{rest}"), tensor);
            }
        }
        cache = next_cache;
        offset += chunk.len();
    }
    let pkg_out = run_session_tokens(pkg_graph, source1, policy1, &steps);
    for (step_idx, (r, p)) in ref_out.iter().zip(&pkg_out).enumerate() {
        assert_eq!(r.len(), p.len());
        let max_diff = r
            .iter()
            .zip(p)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "step {step_idx} packaged vs unpackaged parity max_diff={max_diff}"
        );
    }
}

#[test]
fn deepseek_mla_respects_mla_projection_widths_and_decoupled_yarn_mscale() {
    // key_length_mla (12) != compressed cache key_length (kv_lora_rank 4 + rope 4 = 8),
    // and yarn_log_multiplier scales QK attention by mscale^2 without scaling cos/sin tables.
    const V: usize = 16;
    const D: usize = 16;
    const H: usize = 2;
    const KV_LORA: usize = 4;
    const ROPE_DIM: usize = 4;
    const NOPE_DIM: usize = 8;
    const K_MLA: usize = NOPE_DIM + ROPE_DIM; // 12
    const V_MLA: usize = 8;
    const FF: usize = 16;

    let build = |yarn_log_mult: f32, factor: f32| {
        let mut g = GgufBuilder::new("deepseek2", "ds2-mla-yarn-test", 0);
        g.u32("deepseek2.block_count", 1);
        g.u32("deepseek2.embedding_length", D as u32);
        g.u32("deepseek2.context_length", 32);
        g.u32("deepseek2.vocab_size", V as u32);
        g.u32("deepseek2.feed_forward_length", FF as u32);
        g.u32("deepseek2.attention.head_count", H as u32);
        g.u32("deepseek2.attention.head_count_kv", H as u32);
        // Compressed cache widths (kv_lora_rank + rope_dim = 8, kv_lora_rank = 4)
        g.u32(
            "deepseek2.attention.key_length",
            (KV_LORA + ROPE_DIM) as u32,
        );
        g.u32("deepseek2.attention.value_length", KV_LORA as u32);
        // Expanded MLA projection widths
        g.u32("deepseek2.attention.key_length_mla", K_MLA as u32);
        g.u32("deepseek2.attention.value_length_mla", V_MLA as u32);
        g.u32("deepseek2.attention.kv_lora_rank", KV_LORA as u32);
        g.u32("deepseek2.rope.dimension_count", ROPE_DIM as u32);
        g.str("deepseek2.rope.scaling.type", "yarn");
        g.f32("deepseek2.rope.scaling.factor", factor);
        g.u32("deepseek2.rope.scaling.original_context_length", 8);
        g.f32("deepseek2.rope.scaling.yarn_log_multiplier", yarn_log_mult);
        g.f32("deepseek2.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.08);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q.weight", &[H * K_MLA, D], 2, 0.06);
        g.add_f32(
            "blk.0.attn_kv_a_mqa.weight",
            &[KV_LORA + ROPE_DIM, D],
            3,
            0.06,
        );
        g.add_ones("blk.0.attn_kv_a_norm.weight", &[KV_LORA]);
        g.add_f32("blk.0.attn_k_b.weight", &[H, NOPE_DIM, KV_LORA], 4, 0.06);
        g.add_f32("blk.0.attn_v_b.weight", &[H, V_MLA, KV_LORA], 5, 0.06);
        g.add_f32("blk.0.attn_output.weight", &[D, H * V_MLA], 6, 0.06);
        g.add_f32("blk.0.ffn_gate.weight", &[FF, D], 7, 0.05);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 8, 0.05);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 9, 0.05);
        g.finish()
    };

    let bytes_base = build(0.0, 1.0);
    let bytes_yarn = build(0.25, 4.0);
    let (_d1, p1, s1, g1) = build_graph_from_gguf(&bytes_base);
    let (_d2, p2, s2, g2) = build_graph_from_gguf(&bytes_yarn);

    let out_base = run_session_tokens(g1, s1, p1, &[vec![1i64, 4, 7]]);
    let out_yarn = run_session_tokens(g2, s2, p2, &[vec![1i64, 4, 7]]);
    assert!(out_yarn[0].iter().all(|v| v.is_finite()));
    let max_diff = out_base[0]
        .iter()
        .zip(&out_yarn[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-4,
        "YaRN log_multiplier/factor must affect DeepSeek MLA attention logits (diff={max_diff})"
    );
}

#[test]
fn deepseek_grouped_moe_uses_top2_group_sum_for_softmax_and_sigmoid() {
    // 4 experts split into 2 groups of 2:
    // Router logits = [2.5, -5.0, 2.0, 1.9]:
    //   softmax probs ~ [0.464, 0.0003, 0.281, 0.255]
    //     Group 0: max=0.464, top2_sum=0.464
    //     Group 1: max=0.281, top2_sum=0.536  (> 0.464!)
    //   - Global TopK (k=2): picks experts {0, 2}
    //   - Softmax grouped top2-sum (`llama.cpp` contract): picks Group 1 -> experts {2, 3}
    //   - Sigmoid grouped top2-sum: also picks Group 1 -> experts {2, 3}, with sigmoid weights.
    // Using distinct expert weights for each expert verifies both grouped modes differ from
    // global TopK and that Softmax vs Sigmoid grouped modes produce distinct mixture weights.
    const V: usize = 8;
    const D: usize = 8;
    const H: usize = 2;
    const HD: usize = 4;
    const FF: usize = 8;
    const E: usize = 4;

    let build_moe = |gating_func: u32, n_group: Option<u32>, topk_group: Option<u32>| {
        let mut g = GgufBuilder::new("deepseek2", "ds-group-moe-test", 0);
        g.u32("deepseek2.block_count", 1);
        g.u32("deepseek2.embedding_length", D as u32);
        g.u32("deepseek2.context_length", 16);
        g.u32("deepseek2.vocab_size", V as u32);
        g.u32("deepseek2.feed_forward_length", FF as u32);
        g.u32("deepseek2.expert_feed_forward_length", FF as u32);
        g.u32("deepseek2.expert_count", E as u32);
        g.u32("deepseek2.expert_used_count", 2);
        g.u32("deepseek2.expert_gating_func", gating_func);
        g.bool("deepseek2.expert_weights_norm", true);
        if let Some(ng) = n_group {
            g.u32("deepseek2.expert_group_count", ng);
        }
        if let Some(tg) = topk_group {
            g.u32("deepseek2.expert_group_used_count", tg);
        }
        g.u32("deepseek2.attention.head_count", H as u32);
        g.u32("deepseek2.attention.head_count_kv", H as u32);
        g.u32("deepseek2.attention.key_length", HD as u32);
        g.u32("deepseek2.attention.value_length", HD as u32);
        g.u32("deepseek2.attention.kv_lora_rank", 4);
        g.u32("deepseek2.rope.dimension_count", 2);
        g.f32("deepseek2.attention.layer_norm_rms_epsilon", 1e-5);

        let mut emb = vec![0.0f32; V * D];
        for v in 0..V {
            for d in 0..D {
                emb[v * D + d] = ((((v * 3 + d * 5) % 11) as f32) - 5.0) * 0.1;
            }
        }
        // Token 1 has a clean [1, 0, ...] embedding so router logits are exact.
        for d in 0..D {
            emb[D + d] = if d == 0 { 1.0 } else { 0.0 };
        }
        g.add_f32_exact("token_embd.weight", &[V, D], &emb);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32_exact("blk.0.attn_q.weight", &[H * HD, D], &[0.0; H * HD * D]);
        g.add_f32_exact("blk.0.attn_kv_a_mqa.weight", &[6, D], &[0.0; 6 * D]);
        g.add_ones("blk.0.attn_kv_a_norm.weight", &[4]);
        g.add_f32_exact("blk.0.attn_k_b.weight", &[H, 2, 4], &[0.0; H * 8]);
        g.add_f32_exact("blk.0.attn_v_b.weight", &[H, HD, 4], &[0.0; H * HD * 4]);
        g.add_f32_exact("blk.0.attn_output.weight", &[D, H * HD], &[0.0; D * H * HD]);

        // Router logits [2.5, -5.0, 2.0, 1.9] after RMSNorm([1, 0, ...]) = [sqrt(D), 0, ...].
        let inv = 1.0 / (D as f32).sqrt();
        let mut router = vec![0.0f32; E * D];
        router[0] = 2.5 * inv;
        router[D] = -5.0 * inv;
        router[2 * D] = 2.0 * inv;
        router[3 * D] = 1.9 * inv;
        g.add_f32_exact("blk.0.ffn_gate_inp.weight", &[E, D], &router);
        let mut gate_exps = vec![0.0f32; E * FF * D];
        let mut up_exps = vec![0.0f32; E * FF * D];
        let mut down_exps = vec![0.0f32; E * D * FF];
        for e in 0..E {
            let scale = match e {
                0 => 1.0,
                1 => -1.0,
                2 => 0.4,
                _ => -0.8,
            };
            for j in 0..(FF * D) {
                gate_exps[e * FF * D + j] = scale * (((j % 7) as f32) - 2.5) * 0.25;
                up_exps[e * FF * D + j] = scale * (((j % 5) as f32) - 1.5) * 0.25;
                down_exps[e * D * FF + j] = scale * (((j % 11) as f32) - 4.5) * 0.2;
            }
        }
        g.add_f32_exact("blk.0.ffn_gate_exps.weight", &[E, FF, D], &gate_exps);
        g.add_f32_exact("blk.0.ffn_up_exps.weight", &[E, FF, D], &up_exps);
        g.add_f32_exact("blk.0.ffn_down_exps.weight", &[E, D, FF], &down_exps);
        g.finish()
    };

    let b_global = build_moe(1, None, None);
    let b_softmax_group = build_moe(1, Some(2), Some(1));
    let b_sigmoid_group = build_moe(2, Some(2), Some(1));

    let (_d1, p1, s1, g1) = build_graph_from_gguf(&b_global);
    let (_d2, p2, s2, g2) = build_graph_from_gguf(&b_softmax_group);
    let (_d3, p3, s3, g3) = build_graph_from_gguf(&b_sigmoid_group);

    // Verify Softmax grouped MoE emits TopK-2 + ReduceSum for group scoring (matching llama.cpp).
    let has_group_topk = g2.nodes().values().filter(|n| n.op_type == "TopK").count();
    assert_eq!(
        has_group_topk, 3,
        "Softmax grouped MoE must run TopK-2 per group + TopK groups + final TopK experts"
    );

    let o_global = run_session_tokens(g1, s1, p1, &[vec![1i64]])[0].clone();
    let o_sgroup = run_session_tokens(g2, s2, p2, &[vec![1i64]])[0].clone();
    let o_noaux = run_session_tokens(g3, s3, p3, &[vec![1i64]])[0].clone();

    let diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    };
    assert!(
        diff(&o_global, &o_sgroup) > 1e-3,
        "Softmax top2-sum group routing must pick Group 1 instead of global TopK {{0, 2}}"
    );
    assert!(
        diff(&o_sgroup, &o_noaux) > 1e-4,
        "Softmax vs Sigmoid grouped routing must differ in mixture weights"
    );
    assert!(
        diff(&o_global, &o_noaux) > 1e-3,
        "Sigmoid noaux_tc group routing must differ from global TopK"
    );
}

#[test]
fn llama4_chunked_attention_masks_across_chunks_and_zero_disables_chunking_and_nope() {
    // Chunk size = 2:
    // Prefill tokens [t0, t1, t2, t3]:
    //   Chunk 0 = {pos 0, pos 1}, Chunk 1 = {pos 2, pos 3}.
    // Perturbing t0 MUST NOT change logits at pos 2 or pos 3!
    // Decode pos 4 (chunk 2) MUST NOT depend on pos 0..3, while pos 5 (chunk 2) depends on pos 4.
    const V: usize = 16;
    const D: usize = 16;
    const H: usize = 2;
    const HD: usize = 8;
    const FF: usize = 16;
    const E: usize = 2;

    let build_llama4 = |chunk_size: u32| {
        let mut g = GgufBuilder::new("llama4", "llama4-chunk-test", 0);
        g.u32("llama4.block_count", 1);
        g.u32("llama4.embedding_length", D as u32);
        g.u32("llama4.context_length", 32);
        g.u32("llama4.vocab_size", V as u32);
        g.u32("llama4.feed_forward_length", FF as u32);
        g.u32("llama4.expert_feed_forward_length", FF as u32);
        g.u32("llama4.expert_count", E as u32);
        g.u32("llama4.expert_used_count", 1);
        g.u32("llama4.attention.head_count", H as u32);
        g.u32("llama4.attention.head_count_kv", 1);
        g.u32("llama4.attention.sliding_window", chunk_size);
        g.u32("llama4.attention.sliding_window_pattern", 4);
        g.f32("llama4.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.25);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q.weight", &[H * HD, D], 2, 0.15);
        g.add_f32("blk.0.attn_k.weight", &[HD, D], 3, 0.15);
        g.add_f32("blk.0.attn_v.weight", &[HD, D], 4, 0.15);
        g.add_f32("blk.0.attn_output.weight", &[D, H * HD], 5, 0.15);
        g.add_f32("blk.0.ffn_gate_inp.weight", &[E, D], 6, 0.15);
        g.add_f32("blk.0.ffn_gate_exps.weight", &[E, FF, D], 7, 0.08);
        g.add_f32("blk.0.ffn_up_exps.weight", &[E, FF, D], 8, 0.08);
        g.add_f32("blk.0.ffn_down_exps.weight", &[E, D, FF], 9, 0.08);
        g.finish()
    };

    // Case 1: chunk_size = 2 -> cross-chunk invariance on prefill + decode!
    let bytes_chunk2 = build_llama4(2);
    let (_d1, p1, s1, g1) = build_graph_from_gguf(&bytes_chunk2);
    let (_d2, p2, s2, g2) = build_graph_from_gguf(&bytes_chunk2);
    let run_a = run_session_tokens(g1, s1, p1, &[vec![1i64, 2, 3, 4], vec![5i64], vec![6i64]]);
    let run_b = run_session_tokens(g2, s2, p2, &[vec![9i64, 2, 3, 4], vec![5i64], vec![6i64]]);

    // Position 1 (chunk 0) MUST change when pos 0 changes (1 -> 9)
    let pos1_diff: f32 = run_a[0][V..2 * V]
        .iter()
        .zip(&run_b[0][V..2 * V])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(pos1_diff > 1e-4, "pos 1 in chunk 0 must attend to pos 0");

    // Positions 2 & 3 (chunk 1) MUST be completely invariant to pos 0!
    let chunk1_diff: f32 = run_a[0][2 * V..4 * V]
        .iter()
        .zip(&run_b[0][2 * V..4 * V])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        chunk1_diff < 1e-5,
        "chunk 1 positions must not attend to chunk 0 (diff={chunk1_diff})"
    );

    // Decode pos 4 (chunk 2) MUST also be invariant to pos 0!
    let dec4_diff: f32 = run_a[1]
        .iter()
        .zip(&run_b[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        dec4_diff < 1e-5,
        "decode pos 4 in chunk 2 must not attend to chunk 0 (diff={dec4_diff})"
    );

    // Case 2: chunk_size = 0 disables chunked attention (full causal: pos 2 DOES see pos 0!)
    let bytes_chunk0 = build_llama4(0);
    let (_d3, p3, s3, g3) = build_graph_from_gguf(&bytes_chunk0);
    let (_d4, p4, s4, g4) = build_graph_from_gguf(&bytes_chunk0);
    let full_a = run_session_tokens(g3, s3, p3, &[vec![1i64, 2, 3, 4]]);
    let full_b = run_session_tokens(g4, s4, p4, &[vec![9i64, 2, 3, 4]]);
    let pos2_full_diff: f32 = full_a[0][2 * V..3 * V]
        .iter()
        .zip(&full_b[0][2 * V..3 * V])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        pos2_full_diff > 1e-4,
        "sliding_window=0 must disable chunked attention so pos 2 attends to pos 0 (diff={pos2_full_diff})"
    );
}

#[test]
fn llama4_moe_applies_unnormalized_sigmoid_weight_to_expert_input() {
    // With expert_weights_norm omitted (defaults to false for llama4) and 1 selected expert,
    // sigmoid(0.0) = 0.5 is applied to the expert INPUT before nonlinear SwiGLU:
    //   silu(W_g * (0.5 * x)) * (W_u * (0.5 * x)) != 0.5 * (silu(W_g * x) * (W_u * x)).
    // Verify that shifting router logit from 0.0 (s=0.5) to +20.0 (s~1.0) changes the
    // expert output by MORE than a linear factor of 2x (because s enters BOTH gate & up!).
    const V: usize = 8;
    const D: usize = 8;
    const H: usize = 2;
    const HD: usize = 4;
    const FF: usize = 8;

    let run_with_router_logit = |logit0: f32| {
        let mut g = GgufBuilder::new("llama4", "llama4-input-weight-test", 0);
        g.u32("llama4.block_count", 1);
        g.u32("llama4.embedding_length", D as u32);
        g.u32("llama4.context_length", 16);
        g.u32("llama4.vocab_size", V as u32);
        g.u32("llama4.feed_forward_length", FF as u32);
        g.u32("llama4.expert_feed_forward_length", FF as u32);
        g.u32("llama4.expert_count", 2);
        g.u32("llama4.expert_used_count", 1);
        g.u32("llama4.attention.head_count", H as u32);
        g.u32("llama4.attention.head_count_kv", 1);
        g.f32("llama4.attention.layer_norm_rms_epsilon", 1e-5);
        // Embed token 1 as [1, 1, ..., 1] -> RMSNorm = [1, 1, ..., 1].
        let mut emb = vec![0.0f32; V * D];
        for j in 0..D {
            emb[D + j] = 1.0;
        }
        g.add_f32_exact("token_embd.weight", &[V, D], &emb);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        // Zero attention so FFN receives [1, ..., 1].
        g.add_f32_exact("blk.0.attn_q.weight", &[H * HD, D], &[0.0; H * HD * D]);
        g.add_f32_exact("blk.0.attn_k.weight", &[HD, D], &[0.0; HD * D]);
        g.add_f32_exact("blk.0.attn_v.weight", &[HD, D], &[0.0; HD * D]);
        g.add_f32_exact("blk.0.attn_output.weight", &[D, H * HD], &[0.0; D * H * HD]);
        // Router: expert 0 gets logit0, expert 1 gets -20.0.
        let mut router = vec![0.0f32; 2 * D];
        router[0] = logit0;
        router[D] = -20.0;
        g.add_f32_exact("blk.0.ffn_gate_inp.weight", &[2, D], &router);
        // Positive expert weights: gate=up=0.25, down=0.25 on expert 0
        g.add_f32_exact(
            "blk.0.ffn_gate_exps.weight",
            &[2, FF, D],
            &[0.25; 2 * FF * D],
        );
        g.add_f32_exact("blk.0.ffn_up_exps.weight", &[2, FF, D], &[0.25; 2 * FF * D]);
        g.add_f32_exact(
            "blk.0.ffn_down_exps.weight",
            &[2, D, FF],
            &[0.25; 2 * D * FF],
        );
        // Separate output head = identity on first D vocab tokens so logits directly expose hidden state!
        let mut lm_head = vec![0.0f32; V * D];
        for i in 0..D {
            lm_head[i * D + i] = 1.0;
        }
        g.add_f32_exact("output.weight", &[V, D], &lm_head);
        let bytes = g.finish();
        let (_d, p, s, graph) = build_graph_from_gguf(&bytes);
        run_session_tokens(graph, s, p, &[vec![1i64]])[0][0]
    };

    // With identity output_norm + residual [1..1], compare expert delta via output_head:
    // Actually output_norm is RMSNorm so if all D entries are equal c, RMSNorm([c..c]) = [1..1]!
    // Let's make down_exps only write to channel 0 so RMSNorm preserves the ratio vs channel 1!
    let _ = run_with_router_logit;

    let run_channel0_ratio = |logit0: f32| {
        let mut g = GgufBuilder::new("llama4", "llama4-input-weight-ratio", 0);
        g.u32("llama4.block_count", 1);
        g.u32("llama4.embedding_length", D as u32);
        g.u32("llama4.context_length", 16);
        g.u32("llama4.vocab_size", V as u32);
        g.u32("llama4.feed_forward_length", FF as u32);
        g.u32("llama4.expert_feed_forward_length", FF as u32);
        g.u32("llama4.expert_count", 2);
        g.u32("llama4.expert_used_count", 1);
        g.u32("llama4.attention.head_count", H as u32);
        g.u32("llama4.attention.head_count_kv", 1);
        g.f32("llama4.attention.layer_norm_rms_epsilon", 1e-5);
        let mut emb = vec![0.0f32; V * D];
        for j in 0..D {
            emb[D + j] = 1.0;
        }
        g.add_f32_exact("token_embd.weight", &[V, D], &emb);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32_exact("blk.0.attn_q.weight", &[H * HD, D], &[0.0; H * HD * D]);
        g.add_f32_exact("blk.0.attn_k.weight", &[HD, D], &[0.0; HD * D]);
        g.add_f32_exact("blk.0.attn_v.weight", &[HD, D], &[0.0; HD * D]);
        g.add_f32_exact("blk.0.attn_output.weight", &[D, H * HD], &[0.0; D * H * HD]);
        let mut router = vec![0.0f32; 2 * D];
        router[0] = logit0;
        router[D] = -20.0;
        g.add_f32_exact("blk.0.ffn_gate_inp.weight", &[2, D], &router);
        g.add_f32_exact(
            "blk.0.ffn_gate_exps.weight",
            &[2, FF, D],
            &[0.25; 2 * FF * D],
        );
        g.add_f32_exact("blk.0.ffn_up_exps.weight", &[2, FF, D], &[0.25; 2 * FF * D]);
        // Write only to hidden channel 0 so h[0]/h[1] = 1 + expert_delta!
        let mut down = vec![0.0f32; 2 * D * FF];
        down[..FF].fill(0.25); // expert 0, output dim 0
        g.add_f32_exact("blk.0.ffn_down_exps.weight", &[2, D, FF], &down);
        let mut lm_head = vec![0.0f32; V * D];
        for i in 0..D {
            lm_head[i * D + i] = 1.0;
        }
        g.add_f32_exact("output.weight", &[V, D], &lm_head);
        let bytes = g.finish();
        let (_d, p, s, graph) = build_graph_from_gguf(&bytes);
        let logits = run_session_tokens(graph, s, p, &[vec![1i64]])[0].clone();
        // h[0]/h[1] - 1 == expert_delta!
        logits[0] / logits[1] - 1.0
    };

    let delta_half = run_channel0_ratio(0.0); // s = sigmoid(0) = 0.5
    let delta_one = run_channel0_ratio(20.0); // s = sigmoid(20) ~ 1.0
    // Analytic check for x = [1..1], W_g*x = W_u*x = 2.0, down sum = 2.0:
    //   s=1.0: u = 2.0, silu(2.0)*2.0*2.0 = (2*sigmoid(2))*4 = 7.046376
    //   s=0.5 (input-side): u = 1.0, silu(1.0)*1.0*2.0 = (1*sigmoid(1))*2 = 1.462117
    //   If output-side were used: 0.5 * 7.046376 = 3.523188!
    //   If weights were wrongly normalized to 1.0: delta_half == delta_one = 7.046376!
    assert!(
        (delta_one - 7.046_376).abs() < 1e-3,
        "expected s=1.0 delta ~7.046, got {delta_one}"
    );
    assert!(
        (delta_half - 1.462_117).abs() < 1e-3,
        "expected s=0.5 input-side unnormalized delta ~1.462, got {delta_half}"
    );
}

#[test]
fn swa_array_pattern_and_mamba2_converter_layouts_and_apertus_xielu_metadata_work() {
    // 1. Array-valued attention.sliding_window_pattern ([true, false]) in modern_dense
    {
        const V: usize = 16;
        const D: usize = 16;
        const H: usize = 2;
        const HD: usize = 8;
        const FF: usize = 16;
        let mut g = GgufBuilder::new("gemma3", "gemma3-arr-swa-test", 0);
        g.u32("gemma3.block_count", 2);
        g.u32("gemma3.embedding_length", D as u32);
        g.u32("gemma3.context_length", 32);
        g.u32("gemma3.vocab_size", V as u32);
        g.u32("gemma3.feed_forward_length", FF as u32);
        g.u32("gemma3.attention.head_count", H as u32);
        g.u32("gemma3.attention.head_count_kv", 1);
        g.u32("gemma3.attention.key_length", HD as u32);
        g.u32("gemma3.attention.value_length", HD as u32);
        g.u32("gemma3.attention.sliding_window", 4);
        g.bool_array("gemma3.attention.sliding_window_pattern", &[true, false]);
        g.f32("gemma3.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        for i in 0..2 {
            g.add_ones(&format!("blk.{i}.attn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.post_attention_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.post_ffw_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.attn_q_norm.weight"), &[HD]);
            g.add_ones(&format!("blk.{i}.attn_k_norm.weight"), &[HD]);
            g.add_f32(&format!("blk.{i}.attn_q.weight"), &[H * HD, D], 2 + i, 0.03);
            g.add_f32(&format!("blk.{i}.attn_k.weight"), &[HD, D], 4 + i, 0.03);
            g.add_f32(&format!("blk.{i}.attn_v.weight"), &[HD, D], 6 + i, 0.03);
            g.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[D, H * HD],
                8 + i,
                0.03,
            );
            g.add_f32(&format!("blk.{i}.ffn_gate.weight"), &[FF, D], 10 + i, 0.03);
            g.add_f32(&format!("blk.{i}.ffn_up.weight"), &[FF, D], 12 + i, 0.03);
            g.add_f32(&format!("blk.{i}.ffn_down.weight"), &[D, FF], 14 + i, 0.03);
        }
        build_and_run_prefill_decode(&g.finish(), "gemma3-arr-swa-test", "gemma3", V);
    }

    // 2. Mamba-2 converter layouts: [n_heads, 1] for dt_bias/ssm_a/ssm_d and [n_groups, d_inner/n_groups] for ssm_norm
    {
        const V: usize = 16;
        const D: usize = 16;
        const D_INNER: usize = 32;
        const D_STATE: usize = 8;
        const N_GROUPS: usize = 2;
        const N_HEADS: usize = 4;
        const CONV_K: usize = 4;
        let conv_c = D_INNER + 2 * N_GROUPS * D_STATE;
        let proj_out = D_INNER + conv_c + N_HEADS;

        let mut g = GgufBuilder::new("mamba2", "mamba2-converter-shapes-test", 0);
        g.u32("mamba2.block_count", 1);
        g.u32("mamba2.embedding_length", D as u32);
        g.u32("mamba2.context_length", 32);
        g.u32("mamba2.vocab_size", V as u32);
        g.u32("mamba2.ssm.inner_size", D_INNER as u32);
        g.u32("mamba2.ssm.state_size", D_STATE as u32);
        g.u32("mamba2.ssm.group_count", N_GROUPS as u32);
        g.u32("mamba2.ssm.time_step_rank", N_HEADS as u32);
        g.u32("mamba2.ssm.conv_kernel", CONV_K as u32);
        g.f32("mamba2.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_f32("blk.0.ssm_in.weight", &[proj_out, D], 2, 0.03);
        g.add_f32("blk.0.ssm_conv1d.weight", &[conv_c, CONV_K], 3, 0.03);
        g.add_f32("blk.0.ssm_dt.bias", &[N_HEADS, 1], 4, 0.02);
        g.add_f32_exact("blk.0.ssm_a", &[N_HEADS, 1], &[-0.5, -0.8, -1.0, -1.2]);
        g.add_ones("blk.0.ssm_d", &[N_HEADS, 1]);
        g.add_ones("blk.0.ssm_norm.weight", &[N_GROUPS, D_INNER / N_GROUPS]);
        g.add_f32("blk.0.ssm_out.weight", &[D, D_INNER], 5, 0.03);
        build_and_run_prefill_decode(&g.finish(), "mamba2-converter-shapes-test", "mamba2", V);
    }

    // 3. Apertus xIELU per-layer metadata arrays (apertus.xielu.{alpha_p,alpha_n,beta,eps}) + incomplete rejection
    {
        const V: usize = 16;
        const D: usize = 16;
        const H: usize = 2;
        const HD: usize = 8;
        const FF: usize = 16;
        let build_apertus = |include_alpha_p: bool| {
            let mut g = GgufBuilder::new("apertus", "apertus-meta-xielu-test", 0);
            g.u32("apertus.block_count", 1);
            g.u32("apertus.embedding_length", D as u32);
            g.u32("apertus.context_length", 32);
            g.u32("apertus.vocab_size", V as u32);
            g.u32("apertus.feed_forward_length", FF as u32);
            g.u32("apertus.attention.head_count", H as u32);
            g.u32("apertus.attention.head_count_kv", 1);
            g.f32("apertus.attention.layer_norm_rms_epsilon", 1e-5);
            if include_alpha_p {
                g.f32_array("xielu.alpha_p", &[0.8]);
            }
            g.f32_array("xielu.alpha_n", &[0.6]);
            g.f32_array("xielu.beta", &[0.5]);
            g.f32_array("xielu.eps", &[-1e-6]);
            g.add_f32("token_embd.weight", &[V, D], 1, 0.15);
            g.add_ones("output_norm.weight", &[D]);
            g.add_ones("blk.0.attn_norm.weight", &[D]);
            g.add_ones("blk.0.ffn_norm.weight", &[D]);
            g.add_ones("blk.0.attn_q_norm.weight", &[HD]);
            g.add_ones("blk.0.attn_k_norm.weight", &[HD]);
            g.add_f32("blk.0.attn_q.weight", &[H * HD, D], 2, 0.05);
            g.add_f32("blk.0.attn_k.weight", &[HD, D], 3, 0.05);
            g.add_f32("blk.0.attn_v.weight", &[HD, D], 4, 0.05);
            g.add_f32("blk.0.attn_output.weight", &[D, H * HD], 5, 0.05);
            // Mixed-sign up weights exercise both x > 0 and x <= 0 xIELU branches
            g.add_f32("blk.0.ffn_up.weight", &[FF, D], 6, 0.15);
            g.add_f32("blk.0.ffn_down.weight", &[D, FF], 7, 0.1);
            g.finish()
        };

        build_and_run_prefill_decode(
            &build_apertus(true),
            "apertus-meta-xielu-test",
            "apertus",
            V,
        );

        // Incomplete xIELU metadata (missing alpha_p) must be rejected with an actionable error.
        let incomplete = build_apertus(false);
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("bad.gguf"), &incomplete).unwrap();
        let policy = Arc::new(Mapping);
        let source = OpenedWeightSource::open_confined(dir.path(), "bad.gguf", "bad.gguf")
            .unwrap()
            .admit_and_map(policy, || Ok(()))
            .unwrap();
        let group = AdmittedGgufGroup::from_sources(
            std::slice::from_ref(&source),
            1,
            incomplete.len(),
            || Ok(()),
        )
        .unwrap();
        let err = gguf::resolve(
            &group,
            BuildOptions {
                sequence_source: SequenceInputKind::TokenIds,
                cache_dtype: DataType::Float32,
                context_limit: None,
                max_layers: 16,
                max_tensors: 512,
                max_nodes: 8192,
                max_inline_bytes: 262_144,
            },
            None,
        )
        .err()
        .expect("incomplete apertus xIELU metadata must fail");
        assert!(
            err.to_string().contains("xIELU") || err.to_string().contains("alpha_p"),
            "unexpected error: {err}"
        );
    }
}

#[test]
fn llama4_weightless_post_rope_qk_norm_and_rope_pattern_affect_logits() {
    // Llama 4 applies weightless per-head post-RoPE Q/K RMSNorm on RoPE layers
    // (`use_kq_norm=true` by default) and respects `attention.rope_pattern`
    // (`[1, 0]` => layer 0 RoPE + weightless QK norm, layer 1 NoPE without QK norm).
    const V: usize = 16;
    const D: usize = 16;
    const H: usize = 2;
    const HD: usize = 8;
    const FF: usize = 16;

    let build = |use_kq_norm: bool, rope_pattern: &[u32]| {
        let mut g = GgufBuilder::new("llama4", "llama4-kq-norm-test", 0);
        g.u32("llama4.block_count", 2);
        g.u32("llama4.embedding_length", D as u32);
        g.u32("llama4.context_length", 32);
        g.u32("llama4.vocab_size", V as u32);
        g.u32("llama4.feed_forward_length", FF as u32);
        g.u32("llama4.expert_feed_forward_length", FF as u32);
        g.u32("llama4.expert_count", 2);
        g.u32("llama4.expert_used_count", 1);
        g.u32("llama4.attention.head_count", H as u32);
        g.u32("llama4.attention.head_count_kv", 1);
        g.bool("llama4.attention.use_kq_norm", use_kq_norm);
        g.u32_array("llama4.attention.rope_pattern", rope_pattern);
        g.f32("llama4.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.25);
        g.add_ones("output_norm.weight", &[D]);
        for i in 0..2 {
            g.add_ones(&format!("blk.{i}.attn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[D]);
            g.add_f32(&format!("blk.{i}.attn_q.weight"), &[H * HD, D], 2 + i, 0.25);
            g.add_f32(&format!("blk.{i}.attn_k.weight"), &[HD, D], 4 + i, 0.25);
            g.add_f32(&format!("blk.{i}.attn_v.weight"), &[HD, D], 6 + i, 0.15);
            g.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[D, H * HD],
                8 + i,
                0.15,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_gate_inp.weight"),
                &[2, D],
                10 + i,
                0.1,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_gate_exps.weight"),
                &[2, FF, D],
                12 + i,
                0.08,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_up_exps.weight"),
                &[2, FF, D],
                14 + i,
                0.08,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_down_exps.weight"),
                &[2, D, FF],
                16 + i,
                0.08,
            );
        }
        g.finish()
    };

    let b_kq_on = build(true, &[1, 0]);
    let b_kq_off = build(false, &[1, 0]);
    let b_all_nope = build(true, &[0, 0]);

    let (_d1, p1, s1, g1) = build_graph_from_gguf(&b_kq_on);
    let (_d2, p2, s2, g2) = build_graph_from_gguf(&b_kq_off);
    let (_d3, p3, s3, g3) = build_graph_from_gguf(&b_all_nope);

    // Layer 0 has RotaryEmbedding and post-RoPE weightless QK norm when rope_pattern=[1,0];
    // when rope_pattern=[0,0], neither layer has RotaryEmbedding.
    let count_rotary = |graph: &Graph| {
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "RotaryEmbedding")
            .count()
    };
    assert!(
        count_rotary(&g1) > 0,
        "rope_pattern=[1,0] must emit RotaryEmbedding on layer 0"
    );
    assert_eq!(
        count_rotary(&g3),
        0,
        "rope_pattern=[0,0] must disable RoPE on both layers"
    );

    let o_on = run_session_tokens(g1, s1, p1, &[vec![1i64, 3, 5]]);
    let o_off = run_session_tokens(g2, s2, p2, &[vec![1i64, 3, 5]]);
    let o_nope = run_session_tokens(g3, s3, p3, &[vec![1i64, 3, 5]]);
    assert!(o_on[0].iter().all(|v| v.is_finite()));

    let diff_kq: f32 = o_on[0]
        .iter()
        .zip(&o_off[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        diff_kq > 1e-4,
        "Llama 4 weightless post-RoPE QK norm (use_kq_norm=true) must change attention logits (diff={diff_kq})"
    );
    let diff_nope: f32 = o_on[0]
        .iter()
        .zip(&o_nope[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        diff_nope > 1e-4,
        "rope_pattern=[1,0] must differ from [0,0] (diff={diff_nope})"
    );
}

#[test]
fn exaone4_64_layer_defaults_apply_sliding_window_and_global_nope() {
    // EXAONE 4 32B (64 layers) defaults to 3 SWA layers + 1 global NoPE layer (every 4th layer)
    // when `attention.sliding_window` is omitted (default 4096), explicitly positive, or explicitly 0
    // (where 0 disables numeric window masking while preserving the RoPE/NoPE schedule).
    for explicit_window in [None, Some(2048u32), Some(0u32)] {
        const V: usize = 8;
        const D: usize = 8;
        const H: usize = 2;
        const HD: usize = 4;
        const FF: usize = 8;
        const LAYERS: usize = 64;

        let mut g = GgufBuilder::new("exaone4", "exaone4-64l-defaults", 0);
        g.u32("exaone4.block_count", LAYERS as u32);
        g.u32("exaone4.embedding_length", D as u32);
        g.u32("exaone4.context_length", 32);
        g.u32("exaone4.vocab_size", V as u32);
        g.u32("exaone4.feed_forward_length", FF as u32);
        g.u32("exaone4.attention.head_count", H as u32);
        g.u32("exaone4.attention.head_count_kv", 1);
        if let Some(w) = explicit_window {
            g.u32("exaone4.attention.sliding_window", w);
        }
        g.f32("exaone4.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        for i in 0..LAYERS {
            g.add_ones(&format!("blk.{i}.attn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[D]);
            g.add_f32(&format!("blk.{i}.attn_q.weight"), &[H * HD, D], 2 + i, 0.02);
            g.add_f32(&format!("blk.{i}.attn_k.weight"), &[HD, D], 3 + i, 0.02);
            g.add_f32(&format!("blk.{i}.attn_v.weight"), &[HD, D], 4 + i, 0.02);
            g.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[D, H * HD],
                5 + i,
                0.02,
            );
            g.add_f32(&format!("blk.{i}.ffn_gate.weight"), &[FF, D], 6 + i, 0.02);
            g.add_f32(&format!("blk.{i}.ffn_up.weight"), &[FF, D], 7 + i, 0.02);
            g.add_f32(&format!("blk.{i}.ffn_down.weight"), &[D, FF], 8 + i, 0.02);
        }
        let bytes = g.finish();

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model.gguf"), &bytes).unwrap();
        let policy = Arc::new(Mapping);
        let source = OpenedWeightSource::open_confined(dir.path(), "model.gguf", "model.gguf")
            .unwrap()
            .admit_and_map(policy, || Ok(()))
            .unwrap();
        let group =
            AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || {
                Ok(())
            })
            .unwrap();
        let opts = BuildOptions {
            sequence_source: SequenceInputKind::TokenIds,
            cache_dtype: DataType::Float32,
            context_limit: None,
            max_layers: 64,
            max_tensors: 2048,
            max_nodes: 32768,
            max_inline_bytes: 2 * 1024 * 1024,
        };
        let module = gguf::resolve(&group, opts, None).expect("resolve 64-layer exaone4");
        let built = module
            .build(
                opts.sequence_source,
                Limits {
                    max_nodes: opts.max_nodes,
                    max_inline_bytes: opts.max_inline_bytes,
                },
            )
            .expect("build 64-layer exaone4");

        let layer_has_rotary = |layer_idx: usize| {
            let prefix = format!("/model/layers.{layer_idx}/");
            built
                .graph
                .nodes()
                .values()
                .any(|n| n.op_type == "RotaryEmbedding" && n.name.starts_with(&prefix))
        };
        assert!(layer_has_rotary(0), "EXAONE 4 layer 0 (SWA) must use RoPE");
        assert!(layer_has_rotary(1), "EXAONE 4 layer 1 (SWA) must use RoPE");
        assert!(layer_has_rotary(2), "EXAONE 4 layer 2 (SWA) must use RoPE");
        assert!(
            !layer_has_rotary(3),
            "EXAONE 4 layer 3 (global) must be NoPE (explicit_window={explicit_window:?})"
        );
        assert!(
            layer_has_rotary(62),
            "EXAONE 4 layer 62 (SWA) must use RoPE"
        );
        assert!(
            !layer_has_rotary(63),
            "EXAONE 4 layer 63 (global) must be NoPE (explicit_window={explicit_window:?})"
        );
    }
}

#[test]
fn gemma3n_rejects_with_actionable_error() {
    let (arch, expected_substr) = ("gemma3n", "AltUp");
    let mut g = GgufBuilder::new(arch, &format!("{arch}-reject-test"), 0);
    g.u32(&format!("{arch}.block_count"), 1);
    g.u32(&format!("{arch}.embedding_length"), 8);
    g.u32(&format!("{arch}.context_length"), 16);
    g.u32(&format!("{arch}.vocab_size"), 8);
    g.add_f32("token_embd.weight", &[8, 8], 1, 0.05);
    let bytes = g.finish();

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.gguf"), &bytes).unwrap();
    let policy = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "model.gguf", "model.gguf")
        .unwrap()
        .admit_and_map(policy, || Ok(()))
        .unwrap();
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || Ok(()))
            .unwrap();
    let err = gguf::resolve(
        &group,
        BuildOptions {
            sequence_source: SequenceInputKind::TokenIds,
            cache_dtype: DataType::Float32,
            context_limit: None,
            max_layers: 16,
            max_tensors: 512,
            max_nodes: 8192,
            max_inline_bytes: 262_144,
        },
        None,
    )
    .err()
    .unwrap_or_else(|| panic!("{arch} must be rejected"));
    let msg = err.to_string();
    assert!(
        msg.contains(arch) && msg.contains(expected_substr),
        "expected actionable {arch} error containing {expected_substr:?}, got: {msg}"
    );
}

#[test]
fn deepseek2_mla_split_compressed_kv_matches_fused_expanded_kv_numerically() {
    // Prove MLA `Split` (compressed latent KV cache: `[1, 1, seq, kv_lora+rope]` / `[1, 1, seq, kv_lora]`)
    // is mathematically equivalent to MLA `Fused` (expanded KV cache: `[1, H, seq, nope+rope]` / `[1, H, seq, v_w]`)
    // across both prefill and multi-step autoregressive decode!
    const V: usize = 16;
    const D: usize = 16;
    const H: usize = 2;
    const KV_LORA: usize = 6;
    const NOPE: usize = 4;
    const ROPE: usize = 4;
    const V_W: usize = 4;
    const QK_HEAD: usize = NOPE + ROPE;
    const FF: usize = 16;

    // Deterministic W_uk [H, NOPE, KV_LORA] and W_uv [H, V_W, KV_LORA]
    let w_uk: Vec<f32> = (0..(H * NOPE * KV_LORA))
        .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.04)
        .collect();
    let w_uv: Vec<f32> = (0..(H * V_W * KV_LORA))
        .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.04)
        .collect();
    // Fused attn_kv_b.weight has shape [H * (NOPE + V_W), KV_LORA], concatenating
    // W_uk[h] (NOPE rows) and W_uv[h] (V_W rows) per head h.
    let mut w_kv_b = Vec::with_capacity(H * (NOPE + V_W) * KV_LORA);
    for h in 0..H {
        let uk_start = h * NOPE * KV_LORA;
        w_kv_b.extend_from_slice(&w_uk[uk_start..uk_start + NOPE * KV_LORA]);
        let uv_start = h * V_W * KV_LORA;
        w_kv_b.extend_from_slice(&w_uv[uv_start..uv_start + V_W * KV_LORA]);
    }

    let make_model = |split: bool| {
        let mut g = GgufBuilder::new(
            "deepseek2",
            if split { "mla-split" } else { "mla-fused" },
            0,
        );
        g.u32("deepseek2.block_count", 1);
        g.u32("deepseek2.embedding_length", D as u32);
        g.u32("deepseek2.context_length", 32);
        g.u32("deepseek2.vocab_size", V as u32);
        g.u32("deepseek2.feed_forward_length", FF as u32);
        g.u32("deepseek2.attention.head_count", H as u32);
        g.u32("deepseek2.attention.head_count_kv", H as u32);
        g.u32("deepseek2.attention.key_length_mla", QK_HEAD as u32);
        g.u32("deepseek2.attention.value_length_mla", V_W as u32);
        g.u32("deepseek2.attention.kv_lora_rank", KV_LORA as u32);
        g.u32("deepseek2.rope.dimension_count", ROPE as u32);
        g.f32("deepseek2.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.08);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q.weight", &[H * QK_HEAD, D], 2, 0.06);
        g.add_f32("blk.0.attn_kv_a_mqa.weight", &[KV_LORA + ROPE, D], 3, 0.06);
        g.add_ones("blk.0.attn_kv_a_norm.weight", &[KV_LORA]);
        if split {
            g.add_f32_exact("blk.0.attn_k_b.weight", &[H, NOPE, KV_LORA], &w_uk);
            g.add_f32_exact("blk.0.attn_v_b.weight", &[H, V_W, KV_LORA], &w_uv);
        } else {
            g.add_f32_exact(
                "blk.0.attn_kv_b.weight",
                &[H * (NOPE + V_W), KV_LORA],
                &w_kv_b,
            );
        }
        g.add_f32("blk.0.attn_output.weight", &[D, H * V_W], 6, 0.06);
        g.add_f32("blk.0.ffn_gate.weight", &[FF, D], 7, 0.05);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 8, 0.05);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 9, 0.05);
        g.finish()
    };

    let b_split = make_model(true);
    let b_fused = make_model(false);
    let (_d1, p1, s1, g_split) = build_graph_from_gguf(&b_split);
    let (_d2, p2, s2, g_fused) = build_graph_from_gguf(&b_fused);

    // Verify compressed latent KV cache geometry vs expanded KV cache geometry.
    let kv_dims = |graph: &Graph, name: &str| {
        let vid = graph
            .inputs()
            .iter()
            .copied()
            .find(|&id| graph.value(id).name.as_deref() == Some(name))
            .expect("kv input");
        let shape = graph.value(vid).shape();
        (shape[1].as_static(), shape[3].as_static())
    };
    assert_eq!(
        kv_dims(&g_split, "past_key_values.0.key"),
        (Some(1), Some(KV_LORA + ROPE)),
        "MLA Split must cache 1 compressed key head of width kv_lora + rope"
    );
    assert_eq!(
        kv_dims(&g_split, "past_key_values.0.value"),
        (Some(1), Some(KV_LORA)),
        "MLA Split must cache 1 compressed value head of width kv_lora"
    );
    assert_eq!(
        kv_dims(&g_fused, "past_key_values.0.key"),
        (Some(H), Some(NOPE + ROPE)),
        "MLA Fused caches H expanded key heads"
    );
    assert_eq!(
        kv_dims(&g_fused, "past_key_values.0.value"),
        (Some(H), Some(V_W)),
        "MLA Fused caches H expanded value heads"
    );

    let steps = vec![vec![1i64, 4, 7], vec![2i64], vec![5i64]];
    let out_split = run_session_tokens(g_split, s1, p1, &steps);
    let out_fused = run_session_tokens(g_fused, s2, p2, &steps);
    for (step_idx, (a, b)) in out_split.iter().zip(&out_fused).enumerate() {
        let max_diff = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "MLA Split compressed KV vs Fused expanded KV diverged at step {step_idx}: max_diff={max_diff}"
        );
    }
}

#[test]
fn gemma3_27b_default_attention_scale_uses_hidden_over_heads() {
    // Gemma 3 27B (62 layers) without explicit attention.scale or query_pre_attn_scalar
    // uses `1 / sqrt(hidden / head_count)` (NOT `1 / sqrt(head_dim)`).
    // Choose hidden=16, head_count=2 (hidden/heads = 8), head_dim=4 -> scale = 1/sqrt(8).
    const V: usize = 8;
    const D: usize = 16;
    const H: usize = 2;
    const HD: usize = 4;
    const FF: usize = 8;
    const LAYERS: usize = 62;

    let mut g = GgufBuilder::new("gemma3", "gemma3-27b-scale-test", 0);
    g.u32("gemma3.block_count", LAYERS as u32);
    g.u32("gemma3.embedding_length", D as u32);
    g.u32("gemma3.context_length", 32);
    g.u32("gemma3.vocab_size", V as u32);
    g.u32("gemma3.feed_forward_length", FF as u32);
    g.u32("gemma3.attention.head_count", H as u32);
    g.u32("gemma3.attention.head_count_kv", 1);
    g.u32("gemma3.attention.key_length", HD as u32);
    g.u32("gemma3.attention.value_length", HD as u32);
    g.u32("gemma3.attention.sliding_window", 4);
    g.f32("gemma3.attention.layer_norm_rms_epsilon", 1e-6);
    g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
    g.add_ones("output_norm.weight", &[D]);
    for i in 0..LAYERS {
        g.add_ones(&format!("blk.{i}.attn_norm.weight"), &[D]);
        g.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[D]);
        g.add_f32(&format!("blk.{i}.attn_q.weight"), &[H * HD, D], 2 + i, 0.02);
        g.add_f32(&format!("blk.{i}.attn_k.weight"), &[HD, D], 3 + i, 0.02);
        g.add_f32(&format!("blk.{i}.attn_v.weight"), &[HD, D], 4 + i, 0.02);
        g.add_f32(
            &format!("blk.{i}.attn_output.weight"),
            &[D, H * HD],
            5 + i,
            0.02,
        );
        g.add_f32(&format!("blk.{i}.ffn_gate.weight"), &[FF, D], 6 + i, 0.02);
        g.add_f32(&format!("blk.{i}.ffn_up.weight"), &[FF, D], 7 + i, 0.02);
        g.add_f32(&format!("blk.{i}.ffn_down.weight"), &[D, FF], 8 + i, 0.02);
    }
    let bytes = g.finish();

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.gguf"), &bytes).unwrap();
    let policy = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "model.gguf", "model.gguf")
        .unwrap()
        .admit_and_map(policy, || Ok(()))
        .unwrap();
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || Ok(()))
            .unwrap();
    let opts = BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        cache_dtype: DataType::Float32,
        context_limit: None,
        max_layers: 64,
        max_tensors: 2048,
        max_nodes: 32768,
        max_inline_bytes: 2 * 1024 * 1024,
    };
    let module = gguf::resolve(&group, opts, None).expect("resolve 62-layer gemma3");
    let built = module
        .build(
            opts.sequence_source,
            Limits {
                max_nodes: opts.max_nodes,
                max_inline_bytes: opts.max_inline_bytes,
            },
        )
        .expect("build 62-layer gemma3");
    let expected = 1.0f32 / ((D / H) as f32).sqrt();
    let attn_nodes: Vec<_> = built
        .graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "Attention")
        .collect();
    assert_eq!(attn_nodes.len(), LAYERS);
    for node in attn_nodes {
        let scale = node
            .attr("scale")
            .and_then(|a| a.as_float())
            .expect("Gemma 3 27B Attention must carry explicit scale attribute");
        assert!(
            (scale - expected).abs() < 1e-6,
            "expected Gemma 3 27B scale {expected}, got {scale}"
        );
    }
}

#[test]
fn nemotron_h_moe_supports_per_layer_expert_counts_and_latent_projections() {
    // 2-layer Nemotron-H MoE with per-layer array `expert_used_count = [1, 2]`,
    // heterogeneous router expert counts (layer 0 = 3 experts, layer 1 = 4 experts),
    // and latent projections (`ffn_latent_down`/`ffn_latent_up`, latent=8 < hidden=16)
    // plus a full-width shared expert on layer 1.
    const V: usize = 16;
    const D: usize = 16;
    const LATENT: usize = 8;
    const FF: usize = 12;

    let mut g = GgufBuilder::new("nemotron_h_moe", "nemotron-h-latent-moe-test", 0);
    g.u32("nemotron_h_moe.block_count", 2);
    g.u32("nemotron_h_moe.embedding_length", D as u32);
    g.u32("nemotron_h_moe.context_length", 32);
    g.u32("nemotron_h_moe.vocab_size", V as u32);
    g.u32("nemotron_h_moe.feed_forward_length", FF as u32);
    g.u32("nemotron_h_moe.attention.head_count", 2);
    g.u32("nemotron_h_moe.attention.head_count_kv", 1);
    g.u32_array("nemotron_h_moe.expert_used_count", &[1, 2]);
    g.u32("nemotron_h_moe.expert_feed_forward_length", FF as u32);
    g.f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5);
    g.add_f32("token_embd.weight", &[V, D], 1, 0.1);
    g.add_ones("output_norm.weight", &[D]);

    // Layer 0: 3 experts, k=1, no latent projection
    g.add_ones("blk.0.attn_norm.weight", &[D]);
    g.add_f32("blk.0.ffn_gate_inp.weight", &[3, D], 2, 0.05);
    g.add_f32("blk.0.ffn_up_exps.weight", &[3, FF, D], 3, 0.05);
    g.add_f32("blk.0.ffn_down_exps.weight", &[3, D, FF], 4, 0.05);

    // Layer 1: 4 experts, k=2, latent down/up [8, 16] / [16, 8], plus full-width shared expert
    g.add_ones("blk.1.attn_norm.weight", &[D]);
    g.add_f32("blk.1.ffn_gate_inp.weight", &[4, D], 5, 0.05);
    g.add_f32("blk.1.ffn_latent_down.weight", &[LATENT, D], 6, 0.05);
    g.add_f32("blk.1.ffn_latent_up.weight", &[D, LATENT], 7, 0.05);
    g.add_f32("blk.1.ffn_up_exps.weight", &[4, FF, LATENT], 8, 0.05);
    g.add_f32("blk.1.ffn_down_exps.weight", &[4, LATENT, FF], 9, 0.05);
    g.add_f32("blk.1.ffn_up_shexp.weight", &[FF, D], 10, 0.05);
    g.add_f32("blk.1.ffn_down_shexp.weight", &[D, FF], 11, 0.05);

    build_and_run_prefill_decode(
        &g.finish(),
        "nemotron-h-latent-moe-test",
        "nemotron_h_moe",
        V,
    );
}

#[test]
fn llama4_maverick_128_experts_disables_kq_norm_by_default_and_honors_override() {
    // Upstream `llama4.cpp`: `use_kq_norm` defaults to false when `expert_count == 128` (Maverick)
    // and true for other expert counts (e.g. Scout 16 experts), unless explicitly overridden via
    // `llama4.attention.use_kq_norm`.
    const V: usize = 8;
    const D: usize = 8;
    const H: usize = 2;
    const HD: usize = 4;
    const FF: usize = 4;

    let build_maverick = |experts: usize, explicit_use_kq_norm: Option<bool>| {
        let mut g = GgufBuilder::new("llama4", "llama4-maverick-kq-test", 0);
        g.u32("llama4.block_count", 1);
        g.u32("llama4.embedding_length", D as u32);
        g.u32("llama4.context_length", 16);
        g.u32("llama4.vocab_size", V as u32);
        g.u32("llama4.feed_forward_length", FF as u32);
        g.u32("llama4.expert_feed_forward_length", FF as u32);
        g.u32("llama4.expert_count", experts as u32);
        g.u32("llama4.expert_used_count", 1);
        g.u32("llama4.attention.head_count", H as u32);
        g.u32("llama4.attention.head_count_kv", 1);
        if let Some(flag) = explicit_use_kq_norm {
            g.bool("llama4.attention.use_kq_norm", flag);
        }
        g.f32("llama4.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.25);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q.weight", &[H * HD, D], 2, 0.2);
        g.add_f32("blk.0.attn_k.weight", &[HD, D], 3, 0.2);
        g.add_f32("blk.0.attn_v.weight", &[HD, D], 4, 0.2);
        g.add_f32("blk.0.attn_output.weight", &[D, H * HD], 5, 0.2);
        g.add_f32("blk.0.ffn_gate_inp.weight", &[experts, D], 6, 0.05);
        g.add_f32("blk.0.ffn_gate_exps.weight", &[experts, FF, D], 7, 0.05);
        g.add_f32("blk.0.ffn_up_exps.weight", &[experts, FF, D], 8, 0.05);
        g.add_f32("blk.0.ffn_down_exps.weight", &[experts, D, FF], 9, 0.05);
        g.finish()
    };

    let has_kq_norm = |bytes: &[u8]| {
        let (_d, _p, _s, graph) = build_graph_from_gguf(bytes);
        graph
            .nodes()
            .values()
            .any(|n| n.name.contains("/post_rotary_qk_norm/"))
    };

    assert!(
        !has_kq_norm(&build_maverick(128, None)),
        "Llama 4 Maverick (128 experts) must disable weightless KQ norm by default"
    );
    assert!(
        has_kq_norm(&build_maverick(16, None)),
        "Llama 4 Scout (16 experts) must enable weightless KQ norm by default"
    );
    assert!(
        has_kq_norm(&build_maverick(128, Some(true))),
        "Explicit llama4.attention.use_kq_norm=true must override 128-expert Maverick default"
    );
}

#[test]
fn alibi_fused_qkv_rejects_oversized_head_count_before_slope_allocation() {
    const V: usize = 8;
    const D: usize = 8;
    let mut g = GgufBuilder::new("falcon", "falcon-bad-alibi-qkv", 0);
    g.u32("falcon.block_count", 1);
    g.u32("falcon.embedding_length", D as u32);
    g.u32("falcon.context_length", 16);
    g.u32("falcon.vocab_size", V as u32);
    g.u32("falcon.feed_forward_length", 16);
    g.u32("falcon.attention.head_count", 1_000_000);
    g.u32("falcon.attention.head_count_kv", 1);
    g.f32("falcon.attention.max_alibi_bias", 8.0);
    g.f32("falcon.attention.layer_norm_epsilon", 1e-5);
    g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
    g.add_ones("output_norm.weight", &[D]);
    g.add_ones("blk.0.attn_norm.weight", &[D]);
    g.add_f32("blk.0.attn_qkv.weight", &[24, D], 2, 0.05);
    g.add_f32("blk.0.attn_output.weight", &[D, D], 3, 0.05);
    g.add_f32("blk.0.ffn_up.weight", &[16, D], 4, 0.05);
    g.add_f32("blk.0.ffn_down.weight", &[D, 16], 5, 0.05);
    let bytes = g.finish();

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("bad_alibi.gguf"), &bytes).unwrap();
    let policy = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "bad_alibi.gguf", "bad_alibi.gguf")
        .unwrap()
        .admit_and_map(policy, || Ok(()))
        .unwrap();
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || Ok(()))
            .unwrap();
    let err = gguf::resolve(
        &group,
        BuildOptions {
            sequence_source: SequenceInputKind::TokenIds,
            cache_dtype: DataType::Float32,
            context_limit: None,
            max_layers: 16,
            max_tensors: 512,
            max_nodes: 8192,
            max_inline_bytes: 262_144,
        },
        None,
    )
    .err()
    .expect("oversized fused-QKV ALiBi head_count must fail cleanly");
    assert!(
        err.to_string().contains("ALiBi") && err.to_string().contains("attn_qkv.weight"),
        "expected actionable ALiBi fused-QKV mismatch error, got: {err}"
    );
}

#[test]
fn nemotron_h_accepts_one_sided_square_latent_projection_and_rejects_mismatched_width() {
    const V: usize = 8;
    const D: usize = 8;
    const FF: usize = 8;

    let build_one_sided = |down_out: usize| {
        let mut g = GgufBuilder::new("nemotron_h_moe", "nemotron-h-one-sided-latent", 0);
        g.u32("nemotron_h_moe.block_count", 1);
        g.u32("nemotron_h_moe.embedding_length", D as u32);
        g.u32("nemotron_h_moe.context_length", 16);
        g.u32("nemotron_h_moe.vocab_size", V as u32);
        g.u32("nemotron_h_moe.feed_forward_length", FF as u32);
        g.u32("nemotron_h_moe.attention.head_count", 2);
        g.u32("nemotron_h_moe.attention.head_count_kv", 1);
        g.u32("nemotron_h_moe.expert_used_count", 1);
        g.u32("nemotron_h_moe.expert_feed_forward_length", FF as u32);
        g.f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.1);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_f32("blk.0.ffn_gate_inp.weight", &[2, D], 2, 0.05);
        g.add_f32("blk.0.ffn_latent_down.weight", &[down_out, D], 3, 0.05);
        g.add_f32("blk.0.ffn_up_exps.weight", &[2, FF, down_out], 4, 0.05);
        g.add_f32("blk.0.ffn_down_exps.weight", &[2, down_out, FF], 5, 0.05);
        g.finish()
    };

    // Valid: square one-sided `ffn_latent_down` ([D, D]) with no `ffn_latent_up` (down_exps returns D).
    build_and_run_prefill_decode(
        &build_one_sided(D),
        "nemotron-h-one-sided-latent",
        "nemotron_h_moe",
        V,
    );

    // Invalid: non-square `ffn_latent_down` ([4, D]) without `ffn_latent_up` leaves down_exps output width 4 != D.
    let bad = build_one_sided(4);
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("bad_latent.gguf"), &bad).unwrap();
    let policy = Arc::new(Mapping);
    let source =
        OpenedWeightSource::open_confined(dir.path(), "bad_latent.gguf", "bad_latent.gguf")
            .unwrap()
            .admit_and_map(policy, || Ok(()))
            .unwrap();
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bad.len(), || Ok(()))
            .unwrap();
    assert!(
        gguf::resolve(
            &group,
            BuildOptions {
                sequence_source: SequenceInputKind::TokenIds,
                cache_dtype: DataType::Float32,
                context_limit: None,
                max_layers: 16,
                max_tensors: 512,
                max_nodes: 8192,
                max_inline_bytes: 262_144,
            },
            None,
        )
        .is_err(),
        "non-square one-sided latent projection without matching latent_up must be rejected"
    );
}

#[test]
fn alibi_rejects_invalid_head_counts_cleanly() {
    const V: usize = 8;
    const D: usize = 8;
    const FF: usize = 8;

    let mut g = GgufBuilder::new("falcon", "bad-alibi-heads", 0);
    g.u32("falcon.block_count", 1);
    g.u32("falcon.embedding_length", D as u32);
    g.u32("falcon.context_length", 16);
    g.u32("falcon.vocab_size", V as u32);
    g.u32("falcon.feed_forward_length", FF as u32);
    g.u32("falcon.attention.head_count", 3); // does not divide Q width 8
    g.u32("falcon.attention.head_count_kv", 1);
    g.f32("falcon.attention.max_alibi_bias", 8.0);
    g.f32("falcon.attention.layer_norm_epsilon", 1e-5);
    g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
    g.add_ones("output_norm.weight", &[D]);
    g.add_ones("blk.0.attn_norm.weight", &[D]);
    g.add_f32("blk.0.attn_q.weight", &[D, D], 2, 0.05);
    g.add_f32("blk.0.attn_k.weight", &[D, D], 3, 0.05);
    g.add_f32("blk.0.attn_v.weight", &[D, D], 4, 0.05);
    g.add_f32("blk.0.attn_output.weight", &[D, D], 5, 0.05);
    g.add_f32("blk.0.ffn_up.weight", &[FF, D], 6, 0.05);
    g.add_f32("blk.0.ffn_down.weight", &[D, FF], 7, 0.05);
    let bytes = g.finish();

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("bad.gguf"), &bytes).unwrap();
    let policy = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "bad.gguf", "bad.gguf")
        .unwrap()
        .admit_and_map(policy, || Ok(()))
        .unwrap();
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || Ok(()))
            .unwrap();
    let opts = BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        cache_dtype: DataType::Float32,
        context_limit: None,
        max_layers: 4,
        max_tensors: 128,
        max_nodes: 4096,
        max_inline_bytes: 1024 * 1024,
    };
    let err = gguf::resolve(&group, opts, None)
        .err()
        .expect("incompatible ALiBi head_count must fail cleanly instead of panicking");
    assert!(
        err.to_string().contains("ALiBi head_count"),
        "expected actionable ALiBi head_count error, got: {err}"
    );
}

#[test]
fn wave2a_dense_architectures_build_and_execute() {
    const V: usize = 16;
    const D: usize = 16;
    const H: usize = 2;
    const HD: usize = 8;
    const FF: usize = 16;

    // 1. BLOOM (LayerNorm + token_embd_norm + ALiBi + Plain GELU, no RoPE)
    {
        let mut g = GgufBuilder::new("bloom", "bloom-test", 0);
        g.u32("bloom.block_count", 1);
        g.u32("bloom.embedding_length", D as u32);
        g.u32("bloom.context_length", 32);
        g.u32("bloom.vocab_size", V as u32);
        g.u32("bloom.feed_forward_length", FF as u32);
        g.u32("bloom.attention.head_count", H as u32);
        g.f32("bloom.attention.layer_norm_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("token_embd_norm.weight", &[D]);
        g.add_f32("token_embd_norm.bias", &[D], 2, 0.01);
        g.add_ones("output_norm.weight", &[D]);
        g.add_f32("output_norm.bias", &[D], 3, 0.01);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_norm.bias", &[D], 4, 0.01);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.ffn_norm.bias", &[D], 5, 0.01);
        g.add_f32("blk.0.attn_qkv.weight", &[3 * D, D], 6, 0.03);
        g.add_f32("blk.0.attn_output.weight", &[D, D], 7, 0.03);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 8, 0.03);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 9, 0.03);
        let bytes = g.finish();
        let (_d, _p, _s, graph) = build_graph_from_gguf(&bytes);
        assert!(
            graph
                .nodes()
                .values()
                .any(|n| n.name.contains("embedding_norm")),
            "BLOOM must emit token_embd_norm"
        );
        assert!(
            graph
                .nodes()
                .values()
                .all(|n| n.op_type != "RotaryEmbedding"),
            "BLOOM uses ALiBi without RoPE"
        );
        build_and_run_prefill_decode(&bytes, "bloom-test", "bloom", V);
    }

    // 2. BitNet (RMSNorm + attn_sub_norm + ffn_sub_norm + SwiGLU + NEOX RoPE)
    {
        let mut g = GgufBuilder::new("bitnet", "bitnet-test", 0);
        g.u32("bitnet.block_count", 1);
        g.u32("bitnet.embedding_length", D as u32);
        g.u32("bitnet.context_length", 32);
        g.u32("bitnet.vocab_size", V as u32);
        g.u32("bitnet.feed_forward_length", FF as u32);
        g.u32("bitnet.attention.head_count", H as u32);
        g.u32("bitnet.attention.head_count_kv", 1);
        g.f32("bitnet.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.attn_sub_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_sub_norm.weight", &[FF]);
        g.add_f32("blk.0.attn_q.weight", &[H * HD, D], 2, 0.04);
        g.add_f32("blk.0.attn_k.weight", &[HD, D], 3, 0.04);
        g.add_f32("blk.0.attn_v.weight", &[HD, D], 4, 0.04);
        g.add_f32("blk.0.attn_output.weight", &[D, H * HD], 5, 0.04);
        g.add_f32("blk.0.ffn_gate.weight", &[FF, D], 6, 0.04);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 7, 0.04);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 8, 0.04);
        let bytes = g.finish();
        let (_d, _p, _s, graph) = build_graph_from_gguf(&bytes);
        assert!(
            graph
                .nodes()
                .values()
                .any(|n| n.name.contains("attn_sub_norm")),
            "BitNet must emit attn_sub_norm before o_proj"
        );
        assert!(
            graph
                .nodes()
                .values()
                .any(|n| n.name.contains("ffn_sub_norm")),
            "BitNet must emit ffn_sub_norm before ffn_down"
        );
        build_and_run_prefill_decode(&bytes, "bitnet-test", "bitnet", V);
    }

    // 3. MainCoder (post-RoPE weighted per-head Q/K RMSNorm + NORM RoPE)
    {
        let mut g = GgufBuilder::new("maincoder", "maincoder-test", 0);
        g.u32("maincoder.block_count", 1);
        g.u32("maincoder.embedding_length", D as u32);
        g.u32("maincoder.context_length", 32);
        g.u32("maincoder.vocab_size", V as u32);
        g.u32("maincoder.feed_forward_length", FF as u32);
        g.u32("maincoder.attention.head_count", H as u32);
        g.u32("maincoder.attention.head_count_kv", 1);
        g.f32("maincoder.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_ones("blk.0.attn_q_norm.weight", &[HD]);
        g.add_ones("blk.0.attn_k_norm.weight", &[HD]);
        g.add_f32("blk.0.attn_q.weight", &[H * HD, D], 2, 0.04);
        g.add_f32("blk.0.attn_k.weight", &[HD, D], 3, 0.04);
        g.add_f32("blk.0.attn_v.weight", &[HD, D], 4, 0.04);
        g.add_f32("blk.0.attn_output.weight", &[D, H * HD], 5, 0.04);
        g.add_f32("blk.0.ffn_gate.weight", &[FF, D], 6, 0.04);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 7, 0.04);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 8, 0.04);
        let bytes = g.finish();
        let (_d, _p, _s, graph) = build_graph_from_gguf(&bytes);
        assert!(
            graph
                .nodes()
                .values()
                .any(|n| n.name.contains("post_rotary_qk_norm")),
            "MainCoder must apply Q/K RMSNorm after RoPE"
        );
        build_and_run_prefill_decode(&bytes, "maincoder-test", "maincoder", V);
    }

    // 4. JAIS (LayerNorm + ALiBi + 1/head_dim attention scaling + SwiGLU, no RoPE)
    {
        let mut g = GgufBuilder::new("jais", "jais-test", 0);
        g.u32("jais.block_count", 1);
        g.u32("jais.embedding_length", D as u32);
        g.u32("jais.context_length", 32);
        g.u32("jais.vocab_size", V as u32);
        g.u32("jais.feed_forward_length", FF as u32);
        g.u32("jais.attention.head_count", H as u32);
        g.f32("jais.attention.max_alibi_bias", 8.0);
        g.f32("jais.attention.layer_norm_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_qkv.weight", &[3 * D, D], 2, 0.04);
        g.add_f32("blk.0.attn_output.weight", &[D, D], 3, 0.04);
        g.add_f32("blk.0.ffn_gate.weight", &[FF, D], 4, 0.04);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 5, 0.04);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 6, 0.04);
        build_and_run_prefill_decode(&g.finish(), "jais-test", "jais", V);
    }

    // 5. PLaMo (ParallelSharedNorm + RMSNorm + SwiGLU) & PLaMo 3 (fused QKV + fused gate/up + post-norms + SWA)
    {
        let mut g = GgufBuilder::new("plamo", "plamo-test", 0);
        g.u32("plamo.block_count", 1);
        g.u32("plamo.embedding_length", D as u32);
        g.u32("plamo.context_length", 32);
        g.u32("plamo.vocab_size", V as u32);
        g.u32("plamo.feed_forward_length", FF as u32);
        g.u32("plamo.attention.head_count", H as u32);
        g.u32("plamo.attention.head_count_kv", 1);
        g.f32("plamo.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q.weight", &[H * HD, D], 2, 0.04);
        g.add_f32("blk.0.attn_k.weight", &[HD, D], 3, 0.04);
        g.add_f32("blk.0.attn_v.weight", &[HD, D], 4, 0.04);
        g.add_f32("blk.0.attn_output.weight", &[D, H * HD], 5, 0.04);
        g.add_f32("blk.0.ffn_gate.weight", &[FF, D], 6, 0.04);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 7, 0.04);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 8, 0.04);
        build_and_run_prefill_decode(&g.finish(), "plamo-test", "plamo", V);
    }
    {
        let mut g = GgufBuilder::new("plamo3", "plamo3-test", 0);
        g.u32("plamo3.block_count", 2);
        g.u32("plamo3.embedding_length", D as u32);
        g.u32("plamo3.context_length", 32);
        g.u32("plamo3.vocab_size", V as u32);
        g.u32("plamo3.feed_forward_length", FF as u32);
        g.u32("plamo3.attention.head_count", H as u32);
        g.u32("plamo3.attention.head_count_kv", 1);
        g.u32("plamo3.attention.sliding_window", 4);
        g.f32("plamo3.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        for i in 0..2 {
            g.add_ones(&format!("blk.{i}.attn_norm.weight"), &[D]);
            // Upstream `plamo3.cpp:50,53`: unsuffixed post_attention_norm & post_ffw_norm
            g.add_ones(&format!("blk.{i}.post_attention_norm"), &[D]);
            g.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.post_ffw_norm"), &[D]);
            g.add_ones(&format!("blk.{i}.attn_q_norm.weight"), &[HD]);
            g.add_ones(&format!("blk.{i}.attn_k_norm.weight"), &[HD]);
            g.add_f32(
                &format!("blk.{i}.attn_qkv.weight"),
                &[H * HD + 2 * HD, D],
                2 + i,
                0.04,
            );
            g.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[D, H * HD],
                4 + i,
                0.04,
            );
            g.add_f32(&format!("blk.{i}.ffn_up.weight"), &[2 * FF, D], 6 + i, 0.04);
            g.add_f32(&format!("blk.{i}.ffn_down.weight"), &[D, FF], 8 + i, 0.04);
        }
        build_and_run_prefill_decode(&g.finish(), "plamo3-test", "plamo3", V);
    }

    // 5b. Nanbeige4.2 (num_loops=2 expands 1 physical block into 2 logical KV layers + inter-loop output_norm)
    {
        let mut g = GgufBuilder::new("nanbeige", "nanbeige-loop-test", 0);
        g.u32("nanbeige.block_count", 1);
        g.u32("nanbeige.num_loops", 2);
        g.bool("nanbeige.skip_loop_final_norm", false);
        g.u32("nanbeige.embedding_length", D as u32);
        g.u32("nanbeige.context_length", 32);
        g.u32("nanbeige.vocab_size", V as u32);
        g.u32("nanbeige.feed_forward_length", FF as u32);
        g.u32("nanbeige.attention.head_count", H as u32);
        g.u32("nanbeige.attention.head_count_kv", 1);
        g.f32("nanbeige.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q.weight", &[H * HD, D], 2, 0.04);
        g.add_f32("blk.0.attn_k.weight", &[HD, D], 3, 0.04);
        g.add_f32("blk.0.attn_v.weight", &[HD, D], 4, 0.04);
        g.add_f32("blk.0.attn_output.weight", &[D, H * HD], 5, 0.04);
        g.add_f32("blk.0.ffn_gate.weight", &[FF, D], 6, 0.04);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 7, 0.04);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 8, 0.04);
        let bytes = g.finish();
        let (_d, _p, _s, graph) = build_graph_from_gguf(&bytes);
        assert!(
            graph.nodes().values().any(|n| n.name.contains("loop_norm")),
            "Nanbeige4.2 with num_loops=2 and skip_loop_final_norm=false must emit inter-loop norm"
        );
        let kv_inputs = graph
            .inputs()
            .iter()
            .filter(|v| {
                graph
                    .value(**v)
                    .name
                    .as_deref()
                    .is_some_and(|s| s.contains("past_key_values."))
            })
            .count();
        assert_eq!(
            kv_inputs, 4,
            "Nanbeige4.2 num_loops=2 must allocate 2 logical layers (4 KV inputs)"
        );
        build_and_run_prefill_decode(&bytes, "nanbeige-loop-test", "nanbeige", V);
    }

    // 6. CodeShell (LayerNorm + Plain GELU + NEOX RoPE), Refact (RMSNorm + ALiBi), and remaining
    //    SwiGLU dense / VLM-text-backbone architectures (xverse, openelm, pangu-embedded, nanbeige,
    //    hunyuan_vl, qwen2vl, qwen3vl, paddleocr, moshi, cogvlm).
    {
        let mut g = GgufBuilder::new("codeshell", "codeshell-test", 0);
        g.u32("codeshell.block_count", 1);
        g.u32("codeshell.embedding_length", D as u32);
        g.u32("codeshell.context_length", 32);
        g.u32("codeshell.vocab_size", V as u32);
        g.u32("codeshell.feed_forward_length", FF as u32);
        g.u32("codeshell.attention.head_count", H as u32);
        g.u32("codeshell.attention.head_count_kv", 1);
        g.f32("codeshell.attention.layer_norm_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q.weight", &[H * HD, D], 2, 0.04);
        g.add_f32("blk.0.attn_k.weight", &[HD, D], 3, 0.04);
        g.add_f32("blk.0.attn_v.weight", &[HD, D], 4, 0.04);
        g.add_f32("blk.0.attn_output.weight", &[D, H * HD], 5, 0.04);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 6, 0.04);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 7, 0.04);
        build_and_run_prefill_decode(&g.finish(), "codeshell-test", "codeshell", V);
    }

    for &(arch, fused_qkv, qk_norm, swa) in &[
        ("refact", false, false, false),
        ("xverse", false, false, false),
        ("openelm", true, true, false),
        ("pangu-embedded", false, false, false),
        ("nanbeige", false, false, false),
        ("hunyuan_vl", false, true, false),
        ("qwen2vl", false, false, false),
        ("qwen3vl", false, true, false),
        ("paddleocr", false, false, false),
        ("moshi", false, false, true),
        ("cogvlm", true, false, false),
    ] {
        let mut g = GgufBuilder::new(arch, &format!("{arch}-test"), 0);
        g.u32(&format!("{arch}.block_count"), 1);
        g.u32(&format!("{arch}.embedding_length"), D as u32);
        g.u32(&format!("{arch}.context_length"), 32);
        g.u32(&format!("{arch}.vocab_size"), V as u32);
        g.u32(&format!("{arch}.feed_forward_length"), FF as u32);
        g.u32(&format!("{arch}.attention.head_count"), H as u32);
        g.u32(&format!("{arch}.attention.head_count_kv"), 1);
        if swa {
            g.u32(&format!("{arch}.attention.sliding_window"), 4);
        }
        if arch == "hunyuan_vl" {
            g.f32("hunyuan_vl.rope.scaling.alpha", 1000.0);
        }
        g.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        if qk_norm {
            g.add_ones("blk.0.attn_q_norm.weight", &[HD]);
            g.add_ones("blk.0.attn_k_norm.weight", &[HD]);
        }
        if fused_qkv {
            g.add_f32("blk.0.attn_qkv.weight", &[H * HD + 2 * HD, D], 2, 0.04);
        } else {
            g.add_f32("blk.0.attn_q.weight", &[H * HD, D], 2, 0.04);
            g.add_f32("blk.0.attn_k.weight", &[HD, D], 3, 0.04);
            g.add_f32("blk.0.attn_v.weight", &[HD, D], 4, 0.04);
        }
        g.add_f32("blk.0.attn_output.weight", &[D, H * HD], 5, 0.04);
        g.add_f32("blk.0.ffn_gate.weight", &[FF, D], 6, 0.04);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 7, 0.04);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 8, 0.04);
        build_and_run_prefill_decode(&g.finish(), &format!("{arch}-test"), arch, V);
    }
}

#[test]
fn wave2a_moe_and_mla_architectures_build_and_execute() {
    const V: usize = 16;
    const D: usize = 16;
    const H: usize = 2;
    const HD: usize = 8;
    const FF: usize = 16;
    const E: usize = 4;

    // 1. Cohere 2 MoE (ParallelSharedNorm + fused ffn_gate_up_exps + 0.5x shared sum + logit_scale + dense-first SWA)
    {
        let mut g = GgufBuilder::new("cohere2moe", "cohere2moe-test", 0);
        g.u32("cohere2moe.block_count", 2);
        g.u32("cohere2moe.embedding_length", D as u32);
        g.u32("cohere2moe.context_length", 32);
        g.u32("cohere2moe.vocab_size", V as u32);
        g.u32("cohere2moe.feed_forward_length", FF as u32);
        g.u32("cohere2moe.expert_feed_forward_length", FF as u32);
        g.u32("cohere2moe.expert_count", E as u32);
        g.u32("cohere2moe.expert_used_count", 2);
        g.u32("cohere2moe.leading_dense_block_count", 1);
        g.u32("cohere2moe.attention.head_count", H as u32);
        g.u32("cohere2moe.attention.head_count_kv", 1);
        g.u32("cohere2moe.attention.sliding_window", 4);
        g.f32("cohere2moe.logit_scale", 0.5);
        g.f32("cohere2moe.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        for i in 0..2 {
            g.add_ones(&format!("blk.{i}.attn_norm.weight"), &[D]);
            g.add_f32(&format!("blk.{i}.attn_q.weight"), &[H * HD, D], 2 + i, 0.04);
            g.add_f32(&format!("blk.{i}.attn_k.weight"), &[HD, D], 4 + i, 0.04);
            g.add_f32(&format!("blk.{i}.attn_v.weight"), &[HD, D], 6 + i, 0.04);
            g.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[D, H * HD],
                8 + i,
                0.04,
            );
            if i == 0 {
                g.add_f32("blk.0.ffn_gate.weight", &[FF, D], 10, 0.04);
                g.add_f32("blk.0.ffn_up.weight", &[FF, D], 11, 0.04);
                g.add_f32("blk.0.ffn_down.weight", &[D, FF], 12, 0.04);
            } else {
                g.add_f32("blk.1.ffn_gate_inp.weight", &[E, D], 13, 0.04);
                g.add_f32("blk.1.ffn_gate_up_exps.weight", &[E, 2 * FF, D], 14, 0.03);
                g.add_f32("blk.1.ffn_down_exps.weight", &[E, D, FF], 15, 0.03);
                g.add_f32("blk.1.ffn_gate_shexp.weight", &[FF, D], 16, 0.04);
                g.add_f32("blk.1.ffn_up_shexp.weight", &[FF, D], 17, 0.04);
                g.add_f32("blk.1.ffn_down_shexp.weight", &[D, FF], 18, 0.04);
            }
        }
        build_and_run_prefill_decode(&g.finish(), "cohere2moe-test", "cohere2moe", V);
    }

    // 2. Step3.5 (per-head sigmoid attn_gate [H, D] + SWA + global half-RoPE + SwiGLU clamps + NextN)
    {
        let mut g = GgufBuilder::new("step35", "step35-test", 0);
        g.u32("step35.block_count", 3);
        g.u32("step35.nextn_predict_layers", 1);
        g.u32("step35.embedding_length", D as u32);
        g.u32("step35.context_length", 32);
        g.u32("step35.vocab_size", V as u32);
        g.u32("step35.expert_feed_forward_length", FF as u32);
        g.u32("step35.expert_count", E as u32);
        g.u32("step35.expert_used_count", 2);
        g.u32("step35.attention.head_count", H as u32);
        g.u32("step35.attention.head_count_kv", 1);
        g.u32("step35.attention.sliding_window", 4);
        g.bool_array(
            "step35.attention.sliding_window_pattern",
            &[true, false, true],
        );
        g.f32_array("step35.swiglu_clamp_exp", &[7.0, 7.0, 7.0]);
        g.f32_array("step35.swiglu_clamp_shexp", &[16.0, 16.0, 16.0]);
        g.f32("step35.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        for i in 0..2 {
            g.add_ones(&format!("blk.{i}.attn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.attn_q_norm.weight"), &[HD]);
            g.add_ones(&format!("blk.{i}.attn_k_norm.weight"), &[HD]);
            g.add_f32(&format!("blk.{i}.attn_q.weight"), &[H * HD, D], 2 + i, 0.04);
            g.add_f32(&format!("blk.{i}.attn_k.weight"), &[HD, D], 3 + i, 0.04);
            g.add_f32(&format!("blk.{i}.attn_v.weight"), &[HD, D], 4 + i, 0.04);
            g.add_f32(&format!("blk.{i}.attn_gate.weight"), &[H, D], 5 + i, 0.04);
            g.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[D, H * HD],
                6 + i,
                0.04,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_gate_inp.weight"),
                &[E, D],
                7 + i,
                0.04,
            );
            g.add_f32(&format!("blk.{i}.exp_probs_b.bias"), &[E], 8 + i, 0.02);
            g.add_f32(
                &format!("blk.{i}.ffn_gate_exps.weight"),
                &[E, FF, D],
                9 + i,
                0.03,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_up_exps.weight"),
                &[E, FF, D],
                10 + i,
                0.03,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_down_exps.weight"),
                &[E, D, FF],
                11 + i,
                0.03,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_gate_shexp.weight"),
                &[FF, D],
                12 + i,
                0.04,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_up_shexp.weight"),
                &[FF, D],
                13 + i,
                0.04,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_down_shexp.weight"),
                &[D, FF],
                14 + i,
                0.04,
            );
        }
        // Bundled NextN draft block (blk.2.*) must be ignored by trunk builder
        g.add_f32("blk.2.nextn.eh_proj.weight", &[D, 2 * D], 30, 0.02);
        let bytes = g.finish();
        let (_d, _p, _s, graph) = build_graph_from_gguf(&bytes);
        assert!(
            graph.nodes().values().any(|n| n.name.contains("attn_gate")),
            "Step3.5 must emit per-head attn_gate"
        );
        let rot_dims: Vec<i64> = graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "RotaryEmbedding")
            .filter_map(|n| n.attributes.get("rotary_embedding_dim")?.as_int())
            .collect();
        assert!(
            rot_dims.contains(&(HD as i64)) && rot_dims.contains(&((HD / 2) as i64)),
            "Step3.5 must use full rotary width on SWA layer and half rotary width on global layer, got {rot_dims:?}"
        );
        build_and_run_prefill_decode(&bytes, "step35-test", "step35", V);
    }

    // 2b. MiMo2 (unequal key_length=12 != value_length=8 + attention.value_scale=0.707 + sinks)
    {
        const DK: usize = 12;
        const DV: usize = 8;
        let mut g = GgufBuilder::new("mimo2", "mimo2-unequal-kv-test", 0);
        g.u32("mimo2.block_count", 1);
        g.u32("mimo2.embedding_length", D as u32);
        g.u32("mimo2.context_length", 32);
        g.u32("mimo2.vocab_size", V as u32);
        g.u32("mimo2.expert_feed_forward_length", FF as u32);
        g.u32("mimo2.expert_count", E as u32);
        g.u32("mimo2.expert_used_count", 2);
        g.u32("mimo2.attention.head_count", H as u32);
        g.u32("mimo2.attention.head_count_kv", 1);
        g.u32("mimo2.attention.key_length", DK as u32);
        g.u32("mimo2.attention.value_length", DV as u32);
        g.f32("mimo2.attention.value_scale", 0.707);
        g.u32("mimo2.attention.sliding_window", 4);
        g.bool_array("mimo2.attention.sliding_window_pattern", &[true]);
        g.f32("mimo2.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q.weight", &[H * DK, D], 2, 0.04);
        g.add_f32("blk.0.attn_k.weight", &[DK, D], 3, 0.04);
        g.add_f32("blk.0.attn_v.weight", &[DV, D], 4, 0.04);
        g.add_f32("blk.0.attn_sinks.weight", &[H], 5, 0.05);
        g.add_f32("blk.0.attn_output.weight", &[D, H * DV], 6, 0.04);
        g.add_f32("blk.0.ffn_gate_inp.weight", &[E, D], 7, 0.04);
        g.add_f32("blk.0.ffn_gate_exps.weight", &[E, FF, D], 8, 0.03);
        g.add_f32("blk.0.ffn_up_exps.weight", &[E, FF, D], 9, 0.03);
        g.add_f32("blk.0.ffn_down_exps.weight", &[E, D, FF], 10, 0.03);
        build_and_run_prefill_decode(&g.finish(), "mimo2-unequal-kv-test", "mimo2", V);
    }

    // 3. Granite SWA (both dense-only without expert_count AND routed with fused gate_up_exps + fused shexp)
    {
        let mut g = GgufBuilder::new("granite_swa", "granite-swa-dense-test", 0);
        g.u32("granite_swa.block_count", 1);
        g.u32("granite_swa.embedding_length", D as u32);
        g.u32("granite_swa.context_length", 32);
        g.u32("granite_swa.vocab_size", V as u32);
        g.u32("granite_swa.feed_forward_length", FF as u32);
        g.u32("granite_swa.attention.head_count", H as u32);
        g.u32("granite_swa.attention.head_count_kv", 1);
        g.u32("granite_swa.attention.sliding_window", 4);
        g.bool_array("granite_swa.attention.sliding_window_pattern", &[true]);
        g.f32("granite_swa.logit_scale", 4.0);
        g.f32("granite_swa.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q.weight", &[H * HD, D], 2, 0.04);
        g.add_f32("blk.0.attn_k.weight", &[HD, D], 3, 0.04);
        g.add_f32("blk.0.attn_v.weight", &[HD, D], 4, 0.04);
        g.add_f32("blk.0.attn_output.weight", &[D, H * HD], 5, 0.04);
        g.add_f32("blk.0.ffn_gate.weight", &[FF, D], 6, 0.04);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 7, 0.04);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 8, 0.04);
        build_and_run_prefill_decode(&g.finish(), "granite-swa-dense-test", "granite_swa", V);
    }
    {
        let mut g = GgufBuilder::new("granite_swa", "granite-swa-test", 0);
        g.u32("granite_swa.block_count", 1);
        g.u32("granite_swa.embedding_length", D as u32);
        g.u32("granite_swa.context_length", 32);
        g.u32("granite_swa.vocab_size", V as u32);
        g.u32("granite_swa.expert_feed_forward_length", FF as u32);
        g.u32("granite_swa.expert_count", E as u32);
        g.u32("granite_swa.expert_used_count", 2);
        g.u32("granite_swa.attention.head_count", H as u32);
        g.u32("granite_swa.attention.head_count_kv", 1);
        g.u32("granite_swa.attention.sliding_window", 4);
        g.bool_array("granite_swa.attention.sliding_window_pattern", &[true]);
        g.f32("granite_swa.embedding_scale", 2.0);
        g.f32("granite_swa.residual_scale", 0.5);
        g.f32("granite_swa.logit_scale", 4.0);
        g.f32("granite_swa.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q.weight", &[H * HD, D], 2, 0.04);
        g.add_f32("blk.0.attn_k.weight", &[HD, D], 3, 0.04);
        g.add_f32("blk.0.attn_v.weight", &[HD, D], 4, 0.04);
        g.add_f32("blk.0.attn_sinks.weight", &[H], 5, 0.05);
        g.add_f32("blk.0.attn_output.weight", &[D, H * HD], 6, 0.04);
        g.add_f32("blk.0.ffn_gate_inp.weight", &[E, D], 7, 0.04);
        g.add_f32("blk.0.ffn_gate_up_exps.weight", &[E, 2 * FF, D], 8, 0.03);
        g.add_f32("blk.0.ffn_down_exps.weight", &[E, D, FF], 9, 0.03);
        g.add_f32("blk.0.ffn_up_shexp.weight", &[2 * FF, D], 10, 0.04);
        g.add_f32("blk.0.ffn_down_shexp.weight", &[D, FF], 11, 0.04);
        build_and_run_prefill_decode(&g.finish(), "granite-swa-test", "granite_swa", V);
    }

    // 4. Remaining Wave 2A MoE architectures: exaone-moe, qwen3vlmoe, deepseek2-ocr (NEOX RoPE),
    //    flint, hy_v3, mellum, maple (swiglu_clamp_exp), bienenelfe1/kolibri1 (logit-space bias), maion-coder.
    for &(arch, qk_norm, sinks, post_norms, latent, swa) in &[
        ("exaone-moe", true, false, false, false, true),
        ("qwen3vlmoe", true, false, false, false, false),
        ("deepseek2-ocr", false, false, false, false, false),
        ("flint", true, true, false, false, true),
        ("hy_v3", true, false, false, false, false),
        ("mellum", true, false, false, false, true),
        ("maple", true, false, false, false, true),
        ("bienenelfe1", true, false, true, false, true),
        ("kolibri1", true, false, true, false, true),
        ("maion-coder", true, false, true, true, true),
    ] {
        let mut g = GgufBuilder::new(arch, &format!("{arch}-test"), 0);
        g.u32(&format!("{arch}.block_count"), 1);
        g.u32(&format!("{arch}.embedding_length"), D as u32);
        g.u32(&format!("{arch}.context_length"), 32);
        g.u32(&format!("{arch}.vocab_size"), V as u32);
        g.u32(&format!("{arch}.expert_feed_forward_length"), FF as u32);
        g.u32(&format!("{arch}.expert_count"), E as u32);
        g.u32(&format!("{arch}.expert_used_count"), 2);
        g.u32(&format!("{arch}.attention.head_count"), H as u32);
        g.u32(&format!("{arch}.attention.head_count_kv"), 1);
        if swa {
            g.u32(&format!("{arch}.attention.sliding_window"), 4);
            g.bool_array(&format!("{arch}.attention.sliding_window_pattern"), &[true]);
        }
        if arch == "maple" {
            g.f32_array("maple.swiglu_clamp_exp", &[7.0]);
        }
        g.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        if post_norms {
            g.add_ones("blk.0.post_attention_norm.weight", &[D]);
            g.add_ones("blk.0.post_ffw_norm.weight", &[D]);
        }
        if qk_norm {
            g.add_ones("blk.0.attn_q_norm.weight", &[HD]);
            g.add_ones("blk.0.attn_k_norm.weight", &[HD]);
        }
        if sinks {
            g.add_f32("blk.0.attn_sinks.weight", &[H], 2, 0.05);
        }
        g.add_f32("blk.0.attn_q.weight", &[H * HD, D], 3, 0.04);
        g.add_f32("blk.0.attn_k.weight", &[HD, D], 4, 0.04);
        g.add_f32("blk.0.attn_v.weight", &[HD, D], 5, 0.04);
        g.add_f32("blk.0.attn_output.weight", &[D, H * HD], 6, 0.04);
        g.add_f32("blk.0.ffn_gate_inp.weight", &[E, D], 7, 0.04);
        if arch == "bienenelfe1" || arch == "kolibri1" {
            g.add_f32("blk.0.exp_probs_b.bias", &[E], 70, 0.1);
        }
        let exp_in = if latent {
            const LAT: usize = 8;
            g.add_f32("blk.0.ffn_latent_down.weight", &[LAT, D], 8, 0.04);
            g.add_f32("blk.0.ffn_latent_up.weight", &[D, LAT], 9, 0.04);
            LAT
        } else {
            D
        };
        g.add_f32("blk.0.ffn_gate_exps.weight", &[E, FF, exp_in], 10, 0.03);
        g.add_f32("blk.0.ffn_up_exps.weight", &[E, FF, exp_in], 11, 0.03);
        g.add_f32("blk.0.ffn_down_exps.weight", &[E, exp_in, FF], 12, 0.03);
        let bytes = g.finish();
        if arch == "deepseek2-ocr" {
            let (_d, _p, _s, graph) = build_graph_from_gguf(&bytes);
            assert!(
                graph
                    .nodes()
                    .values()
                    .filter(|n| n.op_type == "RotaryEmbedding")
                    .all(|n| n.attributes.get("interleaved").and_then(|a| a.as_int()) == Some(0)),
                "DeepSeek2-OCR must use NEOX (interleaved=0) RoPE"
            );
        }
        build_and_run_prefill_decode(&bytes, &format!("{arch}-test"), arch, V);
    }

    // 5. MiniCPM3 (omitted attention.value_length defaults to D/H + LongRoPE short/long factors + gains)
    {
        const Q_LORA: usize = 8;
        const KV_LORA: usize = 8;
        const NOPE: usize = 4;
        const ROPE: usize = 4;
        const DK: usize = NOPE + ROPE;
        const DV: usize = D / H;
        let mut g = GgufBuilder::new("minicpm3", "minicpm3-test", 0);
        g.u32("minicpm3.block_count", 1);
        g.u32("minicpm3.embedding_length", D as u32);
        g.u32("minicpm3.context_length", 32);
        g.u32("minicpm3.rope.scaling.original_context_length", 16);
        g.u32("minicpm3.vocab_size", V as u32);
        g.u32("minicpm3.feed_forward_length", FF as u32);
        g.u32("minicpm3.attention.head_count", H as u32);
        g.u32("minicpm3.attention.q_lora_rank", Q_LORA as u32);
        g.u32("minicpm3.attention.kv_lora_rank", KV_LORA as u32);
        g.u32("minicpm3.attention.key_length", DK as u32);
        g.u32("minicpm3.rope.dimension_count", ROPE as u32);
        g.f32("minicpm3.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("rope_factors_short.weight", &[ROPE / 2]);
        g.add_ones("rope_factors_long.weight", &[ROPE / 2]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q_a.weight", &[Q_LORA, D], 2, 0.04);
        g.add_ones("blk.0.attn_q_a_norm.weight", &[Q_LORA]);
        g.add_f32("blk.0.attn_q_b.weight", &[H * DK, Q_LORA], 3, 0.04);
        g.add_f32("blk.0.attn_kv_a_mqa.weight", &[KV_LORA + ROPE, D], 4, 0.04);
        g.add_ones("blk.0.attn_kv_a_norm.weight", &[KV_LORA]);
        g.add_f32(
            "blk.0.attn_kv_b.weight",
            &[H * (NOPE + DV), KV_LORA],
            5,
            0.04,
        );
        g.add_f32("blk.0.attn_output.weight", &[D, H * DV], 6, 0.04);
        g.add_f32("blk.0.ffn_gate.weight", &[FF, D], 7, 0.04);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 8, 0.04);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 9, 0.04);
        build_and_run_prefill_decode(&g.finish(), "minicpm3-test", "minicpm3", V);
    }

    // 6. PLM (MLA direct wq + fused attn_kv_b + NORM RoPE + Plain ReLU² FFN)
    {
        const KV_LORA: usize = 8;
        const NOPE: usize = 4;
        const ROPE: usize = 4;
        const DK: usize = NOPE + ROPE;
        const DV: usize = 8;
        let mut g = GgufBuilder::new("plm", "plm-test", 0);
        g.u32("plm.block_count", 1);
        g.u32("plm.embedding_length", D as u32);
        g.u32("plm.context_length", 32);
        g.u32("plm.vocab_size", V as u32);
        g.u32("plm.feed_forward_length", FF as u32);
        g.u32("plm.attention.head_count", H as u32);
        g.u32("plm.attention.kv_lora_rank", KV_LORA as u32);
        g.u32("plm.attention.key_length", DK as u32);
        g.u32("plm.attention.value_length", DV as u32);
        g.u32("plm.rope.dimension_count", ROPE as u32);
        g.f32("plm.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q.weight", &[H * DK, D], 2, 0.04);
        g.add_f32("blk.0.attn_kv_a_mqa.weight", &[KV_LORA + ROPE, D], 3, 0.04);
        g.add_ones("blk.0.attn_kv_a_norm.weight", &[KV_LORA]);
        g.add_f32(
            "blk.0.attn_kv_b.weight",
            &[H * (NOPE + DV), KV_LORA],
            4,
            0.04,
        );
        g.add_f32("blk.0.attn_output.weight", &[D, H * DV], 5, 0.04);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 6, 0.04);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 7, 0.04);
        build_and_run_prefill_decode(&g.finish(), "plm-test", "plm", V);
    }
}

#[test]
fn wave2b_mamba1_jamba_mistral4_spark25_domynedge_smallthinker_execute() {
    const V: usize = 16;
    const D: usize = 16;
    const H: usize = 2;
    const HD: usize = 8;
    const FF: usize = 16;
    const E: usize = 4;

    // 1. Mamba-1 (standard + Falcon-Mamba ssm.dt_b_c_rms=true)
    for dt_b_c_rms in [false, true] {
        const D_INNER: usize = 32;
        const D_STATE: usize = 8;
        const DT_RANK: usize = 4;
        const D_CONV: usize = 4;
        let name = if dt_b_c_rms {
            "falcon-mamba-test"
        } else {
            "mamba1-test"
        };
        let mut g = GgufBuilder::new("mamba", name, 0);
        g.u32("mamba.block_count", 1);
        g.u32("mamba.embedding_length", D as u32);
        g.u32("mamba.context_length", 32);
        g.u32("mamba.vocab_size", V as u32);
        g.u32("mamba.ssm.inner_size", D_INNER as u32);
        g.u32("mamba.ssm.state_size", D_STATE as u32);
        g.u32("mamba.ssm.time_step_rank", DT_RANK as u32);
        g.u32("mamba.ssm.conv_kernel", D_CONV as u32);
        g.bool("mamba.ssm.dt_b_c_rms", dt_b_c_rms);
        g.f32("mamba.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_f32("blk.0.ssm_in.weight", &[2 * D_INNER, D], 2, 0.04);
        g.add_f32("blk.0.ssm_conv1d.weight", &[D_INNER, D_CONV], 3, 0.04);
        g.add_f32("blk.0.ssm_conv1d.bias", &[D_INNER], 4, 0.01);
        g.add_f32(
            "blk.0.ssm_x.weight",
            &[DT_RANK + 2 * D_STATE, D_INNER],
            5,
            0.04,
        );
        g.add_f32("blk.0.ssm_dt.weight", &[D_INNER, DT_RANK], 6, 0.04);
        g.add_f32("blk.0.ssm_dt.bias", &[D_INNER], 7, 0.01);
        let a_neg = vec![-0.5f32; D_INNER * D_STATE];
        g.add_f32_exact("blk.0.ssm_a", &[D_INNER, D_STATE], &a_neg);
        g.add_ones("blk.0.ssm_d", &[D_INNER]);
        g.add_f32("blk.0.ssm_out.weight", &[D, D_INNER], 8, 0.04);
        build_and_run_prefill_decode(&g.finish(), name, "mamba", V);
    }

    // 2. Jamba (layer 0: Mamba-1 with weighted dt/b/c RMSNorm + dense SwiGLU;
    //           layer 1: NoPE GQA Attention + Softmax unnormalized MoE)
    {
        const D_INNER: usize = 32;
        const D_STATE: usize = 8;
        const DT_RANK: usize = 4;
        const D_CONV: usize = 4;
        let mut g = GgufBuilder::new("jamba", "jamba-test", 0);
        g.u32("jamba.block_count", 2);
        g.u32("jamba.embedding_length", D as u32);
        g.u32("jamba.context_length", 32);
        g.u32("jamba.vocab_size", V as u32);
        g.u32("jamba.feed_forward_length", FF as u32);
        g.u32("jamba.expert_feed_forward_length", FF as u32);
        g.u32("jamba.expert_count", E as u32);
        g.u32("jamba.expert_used_count", 2);
        g.u32_array("jamba.attention.head_count", &[0, H as u32]);
        g.u32_array("jamba.attention.head_count_kv", &[0, 1]);
        g.u32("jamba.ssm.inner_size", D_INNER as u32);
        g.u32("jamba.ssm.state_size", D_STATE as u32);
        g.u32("jamba.ssm.time_step_rank", DT_RANK as u32);
        g.u32("jamba.ssm.conv_kernel", D_CONV as u32);
        g.f32("jamba.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        // Layer 0: Mamba-1 + weighted dt/b/c norms + dense SwiGLU
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.ssm_in.weight", &[2 * D_INNER, D], 2, 0.04);
        g.add_f32("blk.0.ssm_conv1d.weight", &[D_INNER, D_CONV], 3, 0.04);
        g.add_f32("blk.0.ssm_conv1d.bias", &[D_INNER], 4, 0.01);
        g.add_f32(
            "blk.0.ssm_x.weight",
            &[DT_RANK + 2 * D_STATE, D_INNER],
            5,
            0.04,
        );
        g.add_ones("blk.0.ssm_dt_norm.weight", &[DT_RANK]);
        g.add_ones("blk.0.ssm_b_norm.weight", &[D_STATE]);
        g.add_ones("blk.0.ssm_c_norm.weight", &[D_STATE]);
        g.add_f32("blk.0.ssm_dt.weight", &[D_INNER, DT_RANK], 6, 0.04);
        g.add_f32("blk.0.ssm_dt.bias", &[D_INNER], 7, 0.01);
        let a_neg = vec![-0.5f32; D_INNER * D_STATE];
        g.add_f32_exact("blk.0.ssm_a", &[D_INNER, D_STATE], &a_neg);
        g.add_ones("blk.0.ssm_d", &[D_INNER]);
        g.add_f32("blk.0.ssm_out.weight", &[D, D_INNER], 8, 0.04);
        g.add_f32("blk.0.ffn_gate.weight", &[FF, D], 9, 0.04);
        g.add_f32("blk.0.ffn_up.weight", &[FF, D], 10, 0.04);
        g.add_f32("blk.0.ffn_down.weight", &[D, FF], 11, 0.04);
        // Layer 1: NoPE GQA Attention + MoE
        g.add_ones("blk.1.attn_norm.weight", &[D]);
        g.add_ones("blk.1.ffn_norm.weight", &[D]);
        g.add_f32("blk.1.attn_q.weight", &[H * HD, D], 12, 0.04);
        g.add_f32("blk.1.attn_k.weight", &[HD, D], 13, 0.04);
        g.add_f32("blk.1.attn_v.weight", &[HD, D], 14, 0.04);
        g.add_f32("blk.1.attn_output.weight", &[D, H * HD], 15, 0.04);
        g.add_f32("blk.1.ffn_gate_inp.weight", &[E, D], 16, 0.04);
        g.add_f32("blk.1.ffn_gate_exps.weight", &[E, FF, D], 17, 0.03);
        g.add_f32("blk.1.ffn_up_exps.weight", &[E, FF, D], 18, 0.03);
        g.add_f32("blk.1.ffn_down_exps.weight", &[E, D, FF], 19, 0.03);
        build_and_run_prefill_decode(&g.finish(), "jamba-test", "jamba", V);
    }

    // 3. Mistral 4 (MLA + MoE inheriting DeepSeek2)
    {
        const Q_LORA: usize = 8;
        const KV_LORA: usize = 8;
        const NOPE: usize = 4;
        const ROPE: usize = 4;
        const DK: usize = NOPE + ROPE;
        const DV: usize = 8;
        let mut g = GgufBuilder::new("mistral4", "mistral4-test", 0);
        g.u32("mistral4.block_count", 1);
        g.u32("mistral4.embedding_length", D as u32);
        g.u32("mistral4.context_length", 32);
        g.u32("mistral4.vocab_size", V as u32);
        g.u32("mistral4.expert_feed_forward_length", FF as u32);
        g.u32("mistral4.expert_count", E as u32);
        g.u32("mistral4.expert_used_count", 2);
        g.u32("mistral4.attention.head_count", H as u32);
        g.u32("mistral4.attention.q_lora_rank", Q_LORA as u32);
        g.u32("mistral4.attention.kv_lora_rank", KV_LORA as u32);
        g.u32("mistral4.attention.key_length_mla", DK as u32);
        g.u32("mistral4.attention.value_length_mla", DV as u32);
        g.u32("mistral4.rope.dimension_count", ROPE as u32);
        g.f32("mistral4.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("blk.0.attn_norm.weight", &[D]);
        g.add_ones("blk.0.ffn_norm.weight", &[D]);
        g.add_f32("blk.0.attn_q_a.weight", &[Q_LORA, D], 2, 0.04);
        g.add_ones("blk.0.attn_q_a_norm.weight", &[Q_LORA]);
        g.add_f32("blk.0.attn_q_b.weight", &[H * DK, Q_LORA], 3, 0.04);
        g.add_f32("blk.0.attn_kv_a_mqa.weight", &[KV_LORA + ROPE, D], 4, 0.04);
        g.add_ones("blk.0.attn_kv_a_norm.weight", &[KV_LORA]);
        g.add_f32(
            "blk.0.attn_kv_b.weight",
            &[H * (NOPE + DV), KV_LORA],
            5,
            0.04,
        );
        g.add_f32("blk.0.attn_output.weight", &[D, H * DV], 6, 0.04);
        g.add_f32("blk.0.ffn_gate_inp.weight", &[E, D], 7, 0.04);
        g.add_f32("blk.0.ffn_gate_exps.weight", &[E, FF, D], 8, 0.03);
        g.add_f32("blk.0.ffn_up_exps.weight", &[E, FF, D], 9, 0.03);
        g.add_f32("blk.0.ffn_down_exps.weight", &[E, D, FF], 10, 0.03);
        build_and_run_prefill_decode(&g.finish(), "mistral4-test", "mistral4", V);
    }

    // 4. Spark 2.5 (SWA + per-head sigmoid attn_gate + GeGLU-erf + NEOX RoPE)
    {
        let mut g = GgufBuilder::new("spark2_5", "spark25-test", 0);
        g.u32("spark2_5.block_count", 2);
        g.u32("spark2_5.embedding_length", D as u32);
        g.u32("spark2_5.context_length", 32);
        g.u32("spark2_5.vocab_size", V as u32);
        g.u32("spark2_5.feed_forward_length", FF as u32);
        g.u32("spark2_5.attention.head_count", H as u32);
        g.u32("spark2_5.attention.head_count_kv", 1);
        g.u32("spark2_5.attention.sliding_window", 4);
        g.bool_array("spark2_5.attention.sliding_window_pattern", &[true, false]);
        g.f32("spark2_5.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        for i in 0..2 {
            g.add_ones(&format!("blk.{i}.attn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[D]);
            g.add_f32(&format!("blk.{i}.attn_q.weight"), &[H * HD, D], 2 + i, 0.04);
            g.add_f32(&format!("blk.{i}.attn_k.weight"), &[HD, D], 4 + i, 0.04);
            g.add_f32(&format!("blk.{i}.attn_v.weight"), &[HD, D], 6 + i, 0.04);
            g.add_f32(&format!("blk.{i}.attn_gate.weight"), &[H, D], 8 + i, 0.04);
            g.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[D, H * HD],
                10 + i,
                0.04,
            );
            g.add_f32(&format!("blk.{i}.ffn_gate.weight"), &[FF, D], 12 + i, 0.04);
            g.add_f32(&format!("blk.{i}.ffn_up.weight"), &[FF, D], 14 + i, 0.04);
            g.add_f32(&format!("blk.{i}.ffn_down.weight"), &[D, FF], 16 + i, 0.04);
        }
        build_and_run_prefill_decode(&g.finish(), "spark25-test", "spark2_5", V);
    }

    // 5. DomynEdge (weightless Q RMSNorm + weighted K RMSNorm + rope.dimension_count_swa + post-norms)
    {
        let mut g = GgufBuilder::new("domynedge", "domynedge-test", 0);
        g.u32("domynedge.block_count", 2);
        g.u32("domynedge.embedding_length", D as u32);
        g.u32("domynedge.context_length", 32);
        g.u32("domynedge.vocab_size", V as u32);
        g.u32("domynedge.feed_forward_length", FF as u32);
        g.u32("domynedge.attention.head_count", H as u32);
        g.u32("domynedge.attention.head_count_kv", 1);
        g.u32("domynedge.attention.sliding_window", 4);
        g.u32("domynedge.rope.dimension_count", HD as u32);
        g.u32("domynedge.rope.dimension_count_swa", (HD / 2) as u32);
        g.bool_array("domynedge.attention.sliding_window_pattern", &[true, false]);
        // Published Domyn-Edge GGUFs store attention.rope_pattern as a boolean array
        g.bool_array("domynedge.attention.rope_pattern", &[true, false]);
        g.f32("domynedge.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        for i in 0..2 {
            g.add_ones(&format!("blk.{i}.attn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.post_attention_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.post_ffw_norm.weight"), &[D]);
            // Only K-norm has a learnable weight; Q-norm is weightless
            g.add_ones(&format!("blk.{i}.attn_k_norm.weight"), &[HD]);
            g.add_f32(&format!("blk.{i}.attn_q.weight"), &[H * HD, D], 2 + i, 0.04);
            g.add_f32(&format!("blk.{i}.attn_k.weight"), &[HD, D], 4 + i, 0.04);
            g.add_f32(&format!("blk.{i}.attn_v.weight"), &[HD, D], 6 + i, 0.04);
            g.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[D, H * HD],
                8 + i,
                0.04,
            );
            g.add_f32(&format!("blk.{i}.ffn_gate.weight"), &[FF, D], 10 + i, 0.04);
            g.add_f32(&format!("blk.{i}.ffn_up.weight"), &[FF, D], 12 + i, 0.04);
            g.add_f32(&format!("blk.{i}.ffn_down.weight"), &[D, FF], 14 + i, 0.04);
        }
        let bytes = g.finish();
        let (_d, _p, _s, graph) = build_graph_from_gguf(&bytes);
        let rotary_count = graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "RotaryEmbedding")
            .count();
        assert_eq!(
            rotary_count, 2,
            "DomynEdge rope_pattern=[true, false] must emit RoPE only on layer 0 (Q+K = 2 nodes), got {rotary_count}"
        );
        build_and_run_prefill_decode(&bytes, "domynedge-test", "domynedge", V);
    }

    // 6. SmallThinker (ReGLU gated MoE + pre-attention router on inpL + optional SWA with default NoPE step 4)
    {
        let mut g = GgufBuilder::new("smallthinker", "smallthinker-test", 0);
        g.u32("smallthinker.block_count", 2);
        g.u32("smallthinker.embedding_length", D as u32);
        g.u32("smallthinker.context_length", 32);
        g.u32("smallthinker.vocab_size", V as u32);
        g.u32("smallthinker.expert_feed_forward_length", FF as u32);
        g.u32("smallthinker.expert_count", E as u32);
        g.u32("smallthinker.expert_used_count", 2);
        g.u32("smallthinker.attention.head_count", H as u32);
        g.u32("smallthinker.attention.head_count_kv", 1);
        g.u32("smallthinker.attention.sliding_window", 4096);
        g.f32("smallthinker.attention.layer_norm_rms_epsilon", 1e-5);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        for i in 0..2 {
            g.add_ones(&format!("blk.{i}.attn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[D]);
            g.add_f32(&format!("blk.{i}.attn_q.weight"), &[H * HD, D], 2 + i, 0.04);
            g.add_f32(&format!("blk.{i}.attn_k.weight"), &[HD, D], 4 + i, 0.04);
            g.add_f32(&format!("blk.{i}.attn_v.weight"), &[HD, D], 6 + i, 0.04);
            g.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[D, H * HD],
                8 + i,
                0.04,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_gate_inp.weight"),
                &[E, D],
                10 + i,
                0.04,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_gate_exps.weight"),
                &[E, FF, D],
                12 + i,
                0.03,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_up_exps.weight"),
                &[E, FF, D],
                14 + i,
                0.03,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_down_exps.weight"),
                &[E, D, FF],
                16 + i,
                0.03,
            );
        }
        let bytes = g.finish();
        let (_d, _p, _s, graph) = build_graph_from_gguf(&bytes);
        assert!(
            graph.nodes().values().any(|n| n.op_type == "Relu"),
            "SmallThinker must use ReLU (ReGLU) activation"
        );
        let rotary_count = graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "RotaryEmbedding")
            .count();
        assert_eq!(
            rotary_count, 2,
            "SmallThinker with SWA enabled must skip RoPE on layer 0 (NoPE step 4) and apply RoPE on layer 1 (Q+K = 2 nodes), got {rotary_count}"
        );
        build_and_run_prefill_decode(&bytes, "smallthinker-test", "smallthinker", V);
    }
}

#[test]
fn wave2c_gemma4_dense_moe_and_edge_ple_kv_sharing_execute() {
    const V: usize = 16;
    const D: usize = 16;
    const H: usize = 2;
    const HD_SWA: usize = 8;
    const HD_FULL: usize = 8;
    const FF: usize = 16;
    const E: usize = 4;

    // 1. Gemma 4 Dense (31B/12B style: SWA + Global with proportional rope_freqs + weightless V norm + out_scale + softcap)
    {
        let mut g = GgufBuilder::new("gemma4", "gemma4-dense-test", 0);
        g.u32("gemma4.block_count", 2);
        g.u32("gemma4.embedding_length", D as u32);
        g.u32("gemma4.context_length", 32);
        g.u32("gemma4.vocab_size", V as u32);
        g.u32("gemma4.feed_forward_length", FF as u32);
        g.u32("gemma4.embedding_length_per_layer", 0);
        g.u32("gemma4.attention.head_count", H as u32);
        g.u32("gemma4.attention.head_count_kv", 1);
        g.u32("gemma4.attention.key_length", HD_FULL as u32);
        g.u32("gemma4.attention.value_length", HD_FULL as u32);
        g.u32("gemma4.attention.key_length_swa", HD_SWA as u32);
        g.u32("gemma4.attention.value_length_swa", HD_SWA as u32);
        g.u32("gemma4.attention.sliding_window", 4);
        g.bool_array("gemma4.attention.sliding_window_pattern", &[true, false]);
        g.f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6);
        g.f32("gemma4.final_logit_softcapping", 30.0);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("rope_freqs.weight", &[HD_FULL / 2]);
        for i in 0..2 {
            g.add_ones(&format!("blk.{i}.attn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.post_attention_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.attn_q_norm.weight"), &[HD_FULL]);
            g.add_ones(&format!("blk.{i}.attn_k_norm.weight"), &[HD_FULL]);
            g.add_f32(
                &format!("blk.{i}.attn_q.weight"),
                &[H * HD_FULL, D],
                2 + i,
                0.04,
            );
            g.add_f32(
                &format!("blk.{i}.attn_k.weight"),
                &[HD_FULL, D],
                4 + i,
                0.04,
            );
            g.add_f32(
                &format!("blk.{i}.attn_v.weight"),
                &[HD_FULL, D],
                6 + i,
                0.04,
            );
            g.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[D, H * HD_FULL],
                8 + i,
                0.04,
            );
            g.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.post_ffw_norm.weight"), &[D]);
            g.add_f32(&format!("blk.{i}.ffn_gate.weight"), &[FF, D], 10 + i, 0.04);
            g.add_f32(&format!("blk.{i}.ffn_up.weight"), &[FF, D], 12 + i, 0.04);
            g.add_f32(&format!("blk.{i}.ffn_down.weight"), &[D, FF], 14 + i, 0.04);
            g.add_ones(&format!("blk.{i}.layer_output_scale.weight"), &[1]);
        }
        build_and_run_prefill_decode(&g.finish(), "gemma4-dense-test", "gemma4", V);
    }

    // 2. Gemma 4 MoE (26B-A4B style: parallel dense + MoE with scaled RMS router, fused gate_up_exps, and ffn_down_exps.scale)
    {
        let mut g = GgufBuilder::new("gemma4", "gemma4-moe-test", 0);
        g.u32("gemma4.block_count", 2);
        g.u32("gemma4.embedding_length", D as u32);
        g.u32("gemma4.context_length", 32);
        g.u32("gemma4.vocab_size", V as u32);
        g.u32("gemma4.feed_forward_length", FF as u32);
        g.u32("gemma4.expert_feed_forward_length", FF as u32);
        g.u32("gemma4.expert_count", E as u32);
        g.u32("gemma4.expert_used_count", 2);
        g.u32("gemma4.embedding_length_per_layer", 0);
        g.u32("gemma4.attention.head_count", H as u32);
        g.u32("gemma4.attention.head_count_kv", 1);
        g.u32("gemma4.attention.key_length", HD_FULL as u32);
        g.u32("gemma4.attention.value_length", HD_FULL as u32);
        g.u32("gemma4.attention.key_length_swa", HD_SWA as u32);
        g.u32("gemma4.attention.value_length_swa", HD_SWA as u32);
        g.u32("gemma4.attention.sliding_window", 4);
        g.bool_array("gemma4.attention.sliding_window_pattern", &[true, false]);
        g.f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6);
        g.add_f32("token_embd.weight", &[V, D], 1, 0.05);
        g.add_ones("output_norm.weight", &[D]);
        g.add_ones("rope_freqs.weight", &[HD_FULL / 2]);
        for i in 0..2 {
            g.add_ones(&format!("blk.{i}.attn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.post_attention_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.attn_q_norm.weight"), &[HD_FULL]);
            g.add_ones(&format!("blk.{i}.attn_k_norm.weight"), &[HD_FULL]);
            g.add_f32(
                &format!("blk.{i}.attn_q.weight"),
                &[H * HD_FULL, D],
                2 + i,
                0.04,
            );
            g.add_f32(
                &format!("blk.{i}.attn_k.weight"),
                &[HD_FULL, D],
                4 + i,
                0.04,
            );
            // Omit attn_v on layer 1 to also verify `use_alternative_attention` (V = raw K)!
            if i == 0 {
                g.add_f32(
                    &format!("blk.{i}.attn_v.weight"),
                    &[HD_FULL, D],
                    6 + i,
                    0.04,
                );
            }
            g.add_f32(
                &format!("blk.{i}.attn_output.weight"),
                &[D, H * HD_FULL],
                8 + i,
                0.04,
            );
            g.add_ones(&format!("blk.{i}.ffn_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.post_ffw_norm.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.post_ffw_norm_1.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.pre_ffw_norm_2.weight"), &[D]);
            g.add_ones(&format!("blk.{i}.post_ffw_norm_2.weight"), &[D]);
            g.add_f32(&format!("blk.{i}.ffn_gate.weight"), &[FF, D], 10 + i, 0.04);
            g.add_f32(&format!("blk.{i}.ffn_up.weight"), &[FF, D], 12 + i, 0.04);
            g.add_f32(&format!("blk.{i}.ffn_down.weight"), &[D, FF], 14 + i, 0.04);
            g.add_f32(
                &format!("blk.{i}.ffn_gate_inp.weight"),
                &[E, D],
                16 + i,
                0.04,
            );
            g.add_ones(&format!("blk.{i}.ffn_gate_inp.scale"), &[D]);
            g.add_f32(
                &format!("blk.{i}.ffn_gate_up_exps.weight"),
                &[E, 2 * FF, D],
                18 + i,
                0.03,
            );
            g.add_f32(
                &format!("blk.{i}.ffn_down_exps.weight"),
                &[E, D, FF],
                20 + i,
                0.03,
            );
            g.add_ones(&format!("blk.{i}.ffn_down_exps.scale"), &[E]);
        }
        build_and_run_prefill_decode(&g.finish(), "gemma4-moe-test", "gemma4", V);
    }

    // 3. Gemma 4 Edge (E2B/E4B style: Per-Layer Embeddings + KV-cache sharing across layers 2..3!)
    {
        let bytes = gemma4_edge_gguf();
        let (_d, _p, _s, graph) = build_graph_from_gguf(&bytes);
        let mut kv_inputs = 0usize;
        for v in graph.inputs() {
            if let Some(name) = graph.value(*v).name.as_deref()
                && (name.contains("past_key_values.") || name.contains("past_state."))
            {
                kv_inputs += 1;
            }
        }
        assert_eq!(
            kv_inputs, 4,
            "Gemma 4 E2B/E4B with 4 layers and 2 shared KV layers must declare only 2 KV layers (4 state ports: 2 bounded SWA + 2 append global), got {kv_inputs}"
        );
        build_and_run_prefill_decode(&bytes, "gemma4-edge-ple-kvshare-test", "gemma4", V);
    }
}

/// Gemma 4 layers after the last KV-producing layer compute only the
/// contiguous row block that covers the `logits_indices` request. Selected
/// logits and hidden states match the full graph's rows, KV carried into decode
/// is unchanged, and a row outside the block is rejected rather than answered
/// with another row's logits.
#[test]
fn gemma4_kv_shared_layers_run_only_the_output_row_suffix() {
    const V: usize = 16;
    let bytes = gemma4_edge_gguf();
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.gguf"), &bytes).unwrap();
    let policy = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "model.gguf", "model.gguf")
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || Ok(()))
            .unwrap();
    let opts = BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        cache_dtype: DataType::Float32,
        context_limit: None,
        max_layers: 16,
        max_tensors: 512,
        max_nodes: 8192,
        max_inline_bytes: 262_144,
    };
    let module = gguf::resolve(&group, opts, None).unwrap();
    let limits = Limits {
        max_nodes: opts.max_nodes,
        max_inline_bytes: opts.max_inline_bytes,
    };
    // Without a mask, shared layers attend through an explicit causal mask;
    // with `attention_mask`, through `nonpad_kv_seqlen` on fixed-capacity KV.
    for mask in [None, Some("attention_mask")] {
        let session = |indices: Option<&str>| {
            let built = module
                .build_with_attention_mask_and_hybrid_extras(
                    opts.sequence_source,
                    limits,
                    indices,
                    mask,
                    None,
                    false,
                    false,
                    gguf::HybridExportExtras::default(),
                )
                .unwrap();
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
        let mut full = session(None);
        let mut pruned = session(Some("logits_indices"));
        let names = |s: &InferenceSession| -> Vec<String> {
            s.outputs().iter().map(|o| o.name.clone()).collect()
        };
        let (full_names, pruned_names) = (names(&full), names(&pruned));
        let states: BTreeMap<String, Tensor> = full
            .inputs()
            .iter()
            .filter(|info| {
                !["input_ids", "position_ids", "attention_mask"].contains(&info.name.as_str())
            })
            .map(|info| {
                let shape = info
                    .shape
                    .iter()
                    .enumerate()
                    .map(|(axis, dim)| match dim {
                        nxrt_ir::Dim::Static(n) => *n,
                        _ => usize::from(axis == 0),
                    })
                    .collect();
                (info.name.clone(), Tensor::zeros(info.dtype, shape).unwrap())
            })
            .collect();
        let run = |session: &mut InferenceSession,
                   states: &BTreeMap<String, Tensor>,
                   ids: &[i64],
                   start: i64,
                   indices: Option<&[i64]>| {
            let ids_tensor = Tensor::from_i64(&[1, ids.len()], ids).unwrap();
            let positions: Vec<i64> = (start..start + ids.len() as i64).collect();
            let positions = Tensor::from_i64(&[1, ids.len()], &positions).unwrap();
            let indices = indices.map(|rows| Tensor::from_i64(&[rows.len()], rows).unwrap());
            let total = start as usize + ids.len();
            let attention_mask = Tensor::from_i64(&[1, total], &vec![1; total]).unwrap();
            let mut feeds: Vec<(&str, &Tensor)> =
                vec![("input_ids", &ids_tensor), ("position_ids", &positions)];
            if let Some(indices) = &indices {
                feeds.push(("logits_indices", indices));
            }
            if let Some(name) = mask {
                feeds.push((name, &attention_mask));
            }
            feeds.extend(states.iter().map(|(name, tensor)| (name.as_str(), tensor)));
            session.run(&feeds).map_err(|error| error.to_string())
        };
        let output = |names: &[String], outputs: &[Tensor], name: &str| {
            outputs[names.iter().position(|n| n == name).unwrap()].clone()
        };
        let carried = |names: &[String], outputs: &[Tensor]| -> BTreeMap<String, Tensor> {
            states
                .keys()
                .map(|past| {
                    let present = if let Some(rest) = past.strip_prefix("past_key_values.") {
                        format!("present.{rest}")
                    } else if let Some(rest) = past.strip_prefix("past_") {
                        format!("present_{rest}")
                    } else {
                        past.replace("past", "present")
                    };
                    (past.clone(), output(names, outputs, &present))
                })
                .collect()
        };
        let close = |got: &[f32], want: &[f32], what: &str| {
            assert_eq!(got.len(), want.len(), "{what}");
            for (index, (&g, &w)) in got.iter().zip(want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-5 * (1.0 + w.abs()),
                    "{what} [{index}]: pruned {g} vs full {w}"
                );
            }
        };

        let prompt = [1i64, 2, 0, 5, 3];
        let full_out = run(&mut full, &states, &prompt, 0, None).unwrap();
        let full_logits = output(&full_names, &full_out, "logits").to_vec_f32();
        let full_hidden = output(&full_names, &full_out, "last_hidden_state");
        let width = full_hidden.shape[2];
        let full_hidden = full_hidden.to_vec_f32();
        let row = |r: usize| &full_logits[r * V..(r + 1) * V];
        for indices in [&[4i64][..], &[-1], &[0, 1, 2, 3, 4], &[4, 3, 4], &[2]] {
            let out = run(&mut pruned, &states, &prompt, 0, Some(indices)).unwrap();
            let rows: Vec<usize> = indices
                .iter()
                .map(|&i| i.rem_euclid(prompt.len() as i64) as usize)
                .collect();
            let expected: Vec<f32> = rows.iter().flat_map(|&r| row(r).to_vec()).collect();
            close(
                &output(&pruned_names, &out, "logits").to_vec_f32(),
                &expected,
                &format!("{mask:?} prefill logits for rows {indices:?}"),
            );
            let expected_hidden: Vec<f32> = rows
                .iter()
                .flat_map(|&r| full_hidden[r * width..(r + 1) * width].to_vec())
                .collect();
            close(
                &output(&pruned_names, &out, "last_hidden_state").to_vec_f32(),
                &expected_hidden,
                &format!("last_hidden_state for rows {indices:?}"),
            );
            for (past, tensor) in carried(&pruned_names, &out) {
                close(
                    &tensor.to_vec_f32(),
                    &carried(&full_names, &full_out)[&past].to_vec_f32(),
                    &format!("{past} after rows {indices:?}"),
                );
            }
        }
        // Row 4 lies outside the two-row block [0, 1] that starts at row 0.
        assert!(run(&mut pruned, &states, &prompt, 0, Some(&[0, 4])).is_err());

        let pruned_out = run(&mut pruned, &states, &prompt, 0, Some(&[4])).unwrap();
        let full_step = run(
            &mut full,
            &carried(&full_names, &full_out),
            &[7],
            prompt.len() as i64,
            None,
        )
        .unwrap();
        let pruned_step = run(
            &mut pruned,
            &carried(&pruned_names, &pruned_out),
            &[7],
            prompt.len() as i64,
            Some(&[0]),
        )
        .unwrap();
        close(
            &output(&pruned_names, &pruned_step, "logits").to_vec_f32(),
            &output(&full_names, &full_step, "logits").to_vec_f32(),
            "decode logits",
        );
    }
}
