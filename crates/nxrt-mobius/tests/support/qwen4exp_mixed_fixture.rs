// Synthetic complete tiny trunk, not weights from a public checkpoint.
// Original tensor names, effective coefficients and saved GGUF views follow
// pinned qwen4exp conversion. Numerical executions are separately reported.
#[allow(dead_code)] // Canonical writer contains adapter-specific helpers too.
mod wire {
    include!("build_gguf_lora.rs");
}
pub use wire::{Fact, Tensor};
pub struct MixedQwen4Fixture {
    facts: Vec<Fact>,
    tensors: Vec<Tensor>,
}
pub const TOKENS: [i64; 7] = [0, 1, 3, 2, 4, 5, 6];
pub const UNEQUAL_TOKENS: [i64; 17] = [0, 1, 3, 2, 4, 5, 6, 1, 0, 2, 3, 5, 1, 6, 4, 0, 3];
pub const UNEQUAL_CHUNKS: [usize; 5] = [3, 1, 5, 2, 6];
fn integer(key: &str, value: u32) -> wire::Fact {
    (format!("qwen4exp.{key}"), 4, value.to_le_bytes().to_vec())
}
fn real(key: &str, value: f32) -> wire::Fact {
    (format!("qwen4exp.{key}"), 6, value.to_le_bytes().to_vec())
}
fn array(key: &str, kind: u32, values: &[i64]) -> wire::Fact {
    let mut bytes = kind.to_le_bytes().to_vec();
    bytes.extend(u64::try_from(values.len()).unwrap().to_le_bytes());
    for &value in values {
        match kind {
            4 => bytes.extend(u32::try_from(value).unwrap().to_le_bytes()),
            7 => bytes.push(u8::try_from(value).unwrap()),
            11 => bytes.extend(value.to_le_bytes()),
            _ => unreachable!(),
        }
    }
    (format!("qwen4exp.{key}"), 9, bytes)
}
// These are authored original quantized blocks, not an approximate float
// encoder. Every block/lane has deterministic nontrivial values; the independent
// Python GGUF decoder supplies numeric values from these exact bytes.
fn tensor(name: &str, shape: &[usize]) -> wire::Tensor {
    let count = shape.iter().product::<usize>();
    let salt = name.bytes().fold(2166136261u32, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(16777619)
    });
    let phase = |i: usize| (i as u32).wrapping_mul(17).wrapping_add(salt) as usize;
    let kind = if name == "per_layer_token_embd.weight" {
        20
    } else if name.contains("_exps.weight") {
        12
    } else if name.contains("norm")
        || name.ends_with(".scale")
        || shape.len() == 1
        || name.ends_with("ssm_conv1d.weight")
        || name.ends_with("ffn_gate_inp.weight")
    {
        0
    } else if name.contains("ssm_beta_alpha")
        || name.contains("hc_ffn_")
        || name.contains("ple_conv1d")
        || name.starts_with("output_hc")
    {
        30
    } else {
        8
    };
    let mut bytes = Vec::new();
    match kind {
        // GGML enum12 is Q4_K (Q2_K is enum10). Each256-value block
        // is144 bytes: d/dmin f16,12 packed six-bit scale/min bytes,128
        // paired32-lane nibbles. See ggml-common.h::block_q4_K and
        // ggml-quants.c::get_scale_min_k4; no source basis is repacked.
        12 => {
            assert!(
                shape.last().unwrap().is_multiple_of(256),
                "real Q4_K full blocks: {name}"
            );
            for block in 0..count / 256 {
                let d = half::f16::from_f32((1 + (phase(block) % 3)) as f32 / 32768.);
                let min = half::f16::from_f32((1 + (phase(block + 11) % 3)) as f32 / 4096.);
                bytes.extend(d.to_le_bytes());
                bytes.extend(min.to_le_bytes());
                // All eight subblocks have separately varying true six-bit
                // scales/minima, including their upper two bits.
                let scales: [u8; 8] =
                    std::array::from_fn(|j| (1 + phase(block * 37 + j) % 63) as u8);
                let minima: [u8; 8] =
                    std::array::from_fn(|j| (1 + phase(block * 43 + j + 19) % 63) as u8);
                let mut packed = [0u8; 12];
                for j in 0..4 {
                    packed[j] = scales[j] | ((scales[j + 4] & 0x30) << 2);
                    packed[j + 4] = minima[j] | ((minima[j + 4] & 0x30) << 2);
                    packed[j + 8] = (scales[j + 4] & 0x0f) | ((minima[j + 4] & 0x0f) << 4);
                }
                bytes.extend(packed);
                // Each64-value pair stores the first32 values in low
                // nibbles and the next32 in high nibbles of the same bytes.
                for pair in 0..4 {
                    for lane in 0..32 {
                        let low = (phase(block * 257 + pair * 64 + lane) % 16) as u8;
                        let high = (phase(block * 263 + pair * 64 + lane + 47) / 13 % 16) as u8;
                        bytes.push(low | (high << 4));
                    }
                }
            }
            assert_eq!(bytes.len(), count / 256 * 144, "original Q4_K byte extent");
        }
        8 | 20 => {
            assert!(
                shape.last().unwrap().is_multiple_of(32),
                "real GGML 32-lane blocks: {name}"
            );
            for block in 0..count / 32 {
                let d = half::f16::from_f32((1 + (phase(block) % 3)) as f32 / 4096.);
                bytes.extend(d.to_le_bytes());
                if kind == 8 {
                    for lane in 0..32 {
                        bytes.push(((phase(block * 43 + lane) % 255) as i16 - 127) as i8 as u8);
                    }
                } else {
                    for lane in 0..16 {
                        let v = phase(block * 31 + lane);
                        bytes.push(((v % 16) | (((v / 13) % 16) << 4)) as u8);
                    }
                }
            }
        }
        0 | 30 => {
            for i in 0..count {
                let v = (phase(i) % 37) as f32;
                let value = if name.ends_with("ssm_a") {
                    -0.25 - v / 73.
                } else if name.contains("norm") || name.ends_with(".scale") {
                    0.65 + v / 41.
                } else {
                    (v - 18.) / 89.
                };
                if kind == 30 {
                    bytes.extend(half::bf16::from_f32(value).to_le_bytes());
                } else {
                    bytes.extend(value.to_le_bytes());
                }
            }
        }
        _ => unreachable!(),
    }
    (
        name.into(),
        kind,
        shape.iter().map(|&n| n as u64).collect(),
        bytes,
    )
}
fn tokenizer_facts() -> Vec<Fact> {
    let mut tokens = 8u32.to_le_bytes().to_vec();
    tokens.extend(7u64.to_le_bytes());
    for token in ["a", "b", "</s>", "c", "d", "e", "f"] {
        tokens.extend(wire::string(token));
    }
    let mut types = 5u32.to_le_bytes().to_vec();
    types.extend(7u64.to_le_bytes());
    for ty in [1i32, 1, 3, 1, 1, 1, 1] {
        types.extend(ty.to_le_bytes());
    }
    // This tiny synthetic model has seven actual tokens, not a complete
    // GPT2 byte alphabet. Its explicit self-contained HF BPE handles the
    // fixture text abc as a/b/c and decodes selected pieces with Fuse.
    // It is deliberately not the official Qwen4 248k tokenizer profile.
    let tokenizer = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":2,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{"type":"Fuse"},"model":{"type":"BPE","dropout":null,"unk_token":"</s>","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1,"</s>":2,"c":3,"d":4,"e":5,"f":6},"merges":[]}}"#;
    vec![
        (
            "general.name".into(),
            8,
            wire::string("synthetic-qwen4exp-mixed-storage-no-checkpoint"),
        ),
        (
            "tokenizer.huggingface.json".into(),
            8,
            wire::string(tokenizer),
        ),
        ("tokenizer.ggml.tokens".into(), 9, tokens),
        ("tokenizer.ggml.token_type".into(), 9, types),
        (
            "tokenizer.ggml.eos_token_id".into(),
            4,
            2u32.to_le_bytes().to_vec(),
        ),
        (
            "tokenizer.chat_template".into(),
            8,
            wire::string("{% for m in messages %}{{ m['content'] }}{% endfor %}"),
        ),
    ]
}
fn residual(tensors: &mut Vec<wire::Tensor>, stem: &str, hidden: usize, write: bool) {
    let width = 4 * hidden;
    tensors.push(tensor(&format!("{stem}_norm.weight"), &[4, hidden]));
    tensors.push(tensor(&format!("{stem}_up.weight"), &[width, 32]));
    tensors.push(tensor(
        &format!(
            "{stem}_{}.weight",
            if write { "down_inject" } else { "down" }
        ),
        &[if write { 36 } else { 32 }, width],
    ));
}
#[derive(Clone, Copy)]
struct QsaGeometry {
    query_heads: u32,
    kv_heads: u32,
    attention_width: u32,
    index_heads: u32,
    index_width: u32,
    rotary_width: u32,
    sections: &'static [i64],
    compression: u32,
    token_budget: u32,
}
impl MixedQwen4Fixture {
    /// Change only declared source capacity; original nonzero weight bytes stay identical.
    pub fn with_context(context: u32) -> Self {
        let mut fixture = Self::new();
        let fact = fixture
            .facts
            .iter_mut()
            .find(|(key, _, _)| key == "qwen4exp.context_length")
            .unwrap();
        fact.2 = context.to_le_bytes().to_vec();
        fixture
    }
    pub fn new() -> Self {
        Self::with_attention_geometry(QsaGeometry {
            query_heads: 2,
            kv_heads: 1,
            attention_width: 32,
            index_heads: 1,
            index_width: 32,
            rotary_width: 32,
            sections: &[6, 5, 5],
            compression: 2,
            token_budget: 4,
        })
    }
    /// Actual public-source attention/index/rotary widths, with independent
    /// smaller GDN geometry and modest original quantized parameter sizes.
    pub fn unequal_widths() -> Self {
        Self::with_attention_geometry(QsaGeometry {
            query_heads: 4,
            kv_heads: 2,
            attention_width: 256,
            index_heads: 4,
            index_width: 128,
            rotary_width: 64,
            sections: &[11, 11, 10, 0],
            compression: 4,
            token_budget: 4,
        })
    }
    fn with_attention_geometry(qsa: QsaGeometry) -> Self {
        let hidden = 256;
        let stored = 2;
        let mut facts = vec![
            ("general.architecture".into(), 8, wire::string("qwen4exp")),
            integer("block_count", stored),
            integer("nextn_predict_layers", 0),
            integer("embedding_length", u32::try_from(hidden).unwrap()),
            integer("context_length", 32),
            integer("hyper_connection.count", 4),
            integer("hyper_connection.low_rank", 32),
            real("attention.layer_norm_rms_epsilon", 0.00001),
            integer("attention.head_count", qsa.query_heads),
            integer("attention.head_count_kv", qsa.kv_heads),
            integer("attention.key_length", qsa.attention_width),
            integer("attention.value_length", qsa.attention_width),
            integer("rope.dimension_count", qsa.rotary_width),
            real("rope.freq_base", 10_000_000.0),
            array("rope.dimension_sections", 4, qsa.sections),
            integer("ssm.conv_kernel", 4),
            integer("ssm.state_size", 8),
            integer("ssm.group_count", 2),
            integer("ssm.time_step_rank", 4),
            integer("ssm.inner_size", 32),
            integer("attention.indexer.head_count", qsa.index_heads),
            integer("attention.indexer.key_length", qsa.index_width),
            integer("attention.indexer.top_k", qsa.token_budget),
            array("attention.compress_ratios", 4, &[0, qsa.compression.into()]),
            array("attention.recurrent_layers", 7, &[1, 0]),
            integer("expert_count", 4),
            integer("expert_used_count", 2),
            integer("expert_feed_forward_length", 256),
            integer("expert_shared_feed_forward_length", 64),
            real("expert_weights_scale", 0.75),
            array("ple.layers", 4, &[0]),
            integer("ple.ngram_size", 3),
            integer("ple.heads_per_ngram", 1),
            integer("ple.conv_kernel", 4),
            integer("ple.eos_token_id", 2),
            integer("ple.image_token_id", 0),
            integer(
                "embedding_length_per_layer_input",
                u32::try_from(hidden / 2).unwrap(),
            ),
            array(
                "ple.layer_multipliers",
                11,
                &[9_223_372_036_854_775_707, -9_223_372_036_854_775_706, 13],
            ),
            array("ple.head_offsets", 11, &[0, 4096]),
            array("ple.head_vocab_sizes", 11, &[4093, 4093]),
        ];
        // Keep the source type strings/shape arrays real; no metadata-only tensor aliases.
        let mut tensors = vec![
            tensor("token_embd.weight", &[7, hidden]),
            tensor("output.weight", &[7, hidden]),
            tensor("per_layer_token_embd.weight", &[8192, hidden / 2]),
            tensor("per_layer_token_embd.scale", &[1]),
        ];
        residual(&mut tensors, "output_hc", hidden, false);
        for layer in 0..usize::try_from(stored).unwrap() {
            let stem = format!("blk.{layer}");
            residual(&mut tensors, &format!("{stem}.hc_attn"), hidden, true);
            residual(&mut tensors, &format!("{stem}.hc_ffn"), hidden, true);
            if layer == 0 {
                tensors.extend([
                    tensor(&format!("{stem}.attn_qkv_gate.weight"), &[96, hidden]),
                    tensor(&format!("{stem}.ssm_beta_alpha.weight"), &[8, hidden]),
                    tensor(&format!("{stem}.ssm_a"), &[4]),
                    tensor(&format!("{stem}.ssm_dt.bias"), &[4]),
                    tensor(&format!("{stem}.ssm_conv1d.weight"), &[64, 4]),
                    tensor(&format!("{stem}.ssm_norm.weight"), &[8]),
                    tensor(&format!("{stem}.ssm_out.weight"), &[hidden, 32]),
                ]);
                tensors.extend([
                    tensor(&format!("{stem}.ple_key.weight"), &[4 * hidden, hidden]),
                    tensor(&format!("{stem}.ple_value.weight"), &[hidden, hidden]),
                    tensor(&format!("{stem}.ple_norm_key.weight"), &[4, hidden]),
                    tensor(&format!("{stem}.ple_norm_query.weight"), &[4, hidden]),
                    tensor(&format!("{stem}.ple_norm_conv.weight"), &[4, hidden]),
                    tensor(&format!("{stem}.ple_conv1d.weight"), &[4 * hidden, 4]),
                ]);
            } else {
                for (suffix, shape) in [
                    (
                        "attn_q.weight",
                        vec![(2 * qsa.query_heads * qsa.attention_width) as usize, hidden],
                    ),
                    (
                        "attn_k.weight",
                        vec![(qsa.kv_heads * qsa.attention_width) as usize, hidden],
                    ),
                    (
                        "attn_v.weight",
                        vec![(qsa.kv_heads * qsa.attention_width) as usize, hidden],
                    ),
                    (
                        "attn_output.weight",
                        vec![hidden, (qsa.query_heads * qsa.attention_width) as usize],
                    ),
                    ("attn_q_norm.weight", vec![qsa.attention_width as usize]),
                    ("attn_k_norm.weight", vec![qsa.attention_width as usize]),
                    (
                        "indexer.q_proj.weight",
                        vec![(qsa.index_heads * qsa.index_width) as usize, hidden],
                    ),
                    (
                        "indexer.k_proj.weight",
                        vec![qsa.index_width as usize, hidden],
                    ),
                    ("indexer.q_norm.weight", vec![qsa.index_width as usize]),
                    ("indexer.k_norm.weight", vec![qsa.index_width as usize]),
                ] {
                    tensors.push(tensor(&format!("{stem}.{suffix}"), &shape));
                }
            }
            for (suffix, shape) in [
                ("ffn_gate_inp.weight", vec![4, hidden]),
                ("ffn_gate_exps.weight", vec![4, 256, hidden]),
                ("ffn_up_exps.weight", vec![4, 256, hidden]),
                ("ffn_down_exps.weight", vec![4, hidden, 256]),
                ("ffn_gate_shexp.weight", vec![64, hidden]),
                ("ffn_up_shexp.weight", vec![64, hidden]),
                ("ffn_down_shexp.weight", vec![hidden, 64]),
                ("ffn_gate_inp_shexp.weight", vec![hidden]),
            ] {
                tensors.push(tensor(&format!("{stem}.{suffix}"), &shape));
            }
        }

        facts.push((
            "general.quantization_version".into(),
            4,
            2u32.to_le_bytes().to_vec(),
        ));
        facts.extend(tokenizer_facts());
        Self { facts, tensors }
    }
    pub fn facts(&self) -> &[Fact] {
        &self.facts
    }
    pub fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }
    pub fn single_file(&self) -> Vec<u8> {
        wire::container(&self.facts, &self.tensors)
    }
    /// Real metadata-only shard zero and two original tensor payload members.
    pub fn split_files(&self) -> [Vec<u8>; 3] {
        let total = i32::try_from(self.tensors.len()).expect("tiny tensor count");
        let split = |number: u16| {
            vec![
                ("split.no".into(), 2, number.to_le_bytes().to_vec()),
                ("split.count".into(), 2, 3u16.to_le_bytes().to_vec()),
                (
                    "split.tensors.count".into(),
                    5,
                    total.to_le_bytes().to_vec(),
                ),
            ]
        };
        let mut metadata = self.facts.clone();
        metadata.extend(split(0));
        // Split by actual source tensors, never split/repack one tensor payload.
        let middle = self.tensors.len() / 2;
        [
            wire::container(&metadata, &[]),
            wire::container(&split(1), &self.tensors[..middle]),
            wire::container(&split(2), &self.tensors[middle..]),
        ]
    }
    /// Original source locator, independent of relative byte offsets per member.
    pub fn tensor_member(&self, name: &str) -> Option<usize> {
        self.tensors
            .iter()
            .position(|t| t.0 == name)
            .map(|i| if i < self.tensors.len() / 2 { 1 } else { 2 })
    }
}
impl Default for MixedQwen4Fixture {
    fn default() -> Self {
        Self::new()
    }
}
