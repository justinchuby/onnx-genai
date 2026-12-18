// Synthetic complete tiny trunk, not weights from a public checkpoint.
// Original tensor names, effective coefficients and saved GGUF views follow
// pinned qwen4exp conversion. Numerical executions are separately reported.
#[allow(dead_code)] // Canonical writer contains adapter-specific helpers too.
mod wire {
    include!("build_gguf_lora.rs");
}
pub use wire::{Fact, Tensor};
pub struct SyntheticQwen4Fixture {
    facts: Vec<Fact>,
    tensors: Vec<Tensor>,
}
pub const TOKENS: [i64; 7] = [0, 1, 3, 2, 4, 5, 6];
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
fn tensor(name: &str, shape: &[usize]) -> wire::Tensor {
    let count = shape.iter().product::<usize>();
    let salt = name.bytes().fold(2166136261u32, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(16777619)
    });
    let mut bytes = Vec::with_capacity(count * 4);
    for i in 0..count {
        let phase = ((i as u32).wrapping_mul(17).wrapping_add(salt) % 37) as f32;
        let value = if name.ends_with("ssm_a") {
            // The effective converted coefficient is -exp(A_log), never A_log.
            -0.25 - phase / 73.
        } else if name.contains("norm") || name.ends_with(".scale") {
            // Saved GGUF norms are effective and nonunit; no further +1.
            0.65 + phase / 41.
        } else {
            (phase - 18.) / 89.
        };
        bytes.extend(value.to_le_bytes());
    }
    (
        name.into(),
        0,
        shape.iter().map(|&n| u64::try_from(n).unwrap()).collect(),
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
            wire::string("synthetic-qwen4exp-two-layer-no-checkpoint"),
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
    let width = 2 * hidden;
    tensors.push(tensor(&format!("{stem}_norm.weight"), &[2, hidden]));
    tensors.push(tensor(&format!("{stem}_up.weight"), &[width, 2]));
    tensors.push(tensor(
        &format!(
            "{stem}_{}.weight",
            if write { "down_inject" } else { "down" }
        ),
        &[if write { 4 } else { 2 }, width],
    ));
}
impl SyntheticQwen4Fixture {
    pub fn new() -> Self {
        let hidden = 4;
        let stored = 2;
        let mut facts = vec![
            ("general.architecture".into(), 8, wire::string("qwen4exp")),
            integer("block_count", stored),
            integer("nextn_predict_layers", 0),
            integer("embedding_length", u32::try_from(hidden).unwrap()),
            integer("context_length", 32),
            integer("hyper_connection.count", 2),
            integer("hyper_connection.low_rank", 2),
            real("attention.layer_norm_rms_epsilon", 0.00001),
            integer("attention.head_count", 2),
            integer("attention.head_count_kv", 1),
            integer("attention.key_length", 2),
            integer("attention.value_length", 2),
            integer("rope.dimension_count", 2),
            real("rope.freq_base", 10_000_000.0),
            array("rope.dimension_sections", 4, &[1, 0, 0]),
            integer("ssm.conv_kernel", 2),
            integer("ssm.state_size", 2),
            integer("ssm.group_count", 2),
            integer("ssm.time_step_rank", 4),
            integer("ssm.inner_size", 8),
            integer("attention.indexer.head_count", 1),
            integer("attention.indexer.key_length", 2),
            integer("attention.indexer.top_k", 4),
            array("attention.compress_ratios", 4, &[0, 2]),
            array("attention.recurrent_layers", 7, &[1, 0]),
            integer("expert_count", 3),
            integer("expert_used_count", 2),
            integer("expert_feed_forward_length", 3),
            integer("expert_shared_feed_forward_length", 5),
            real("expert_weights_scale", 0.75),
            array("ple.layers", 4, &[0]),
            integer("ple.ngram_size", 3),
            integer("ple.heads_per_ngram", 1),
            integer("ple.conv_kernel", 2),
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
            array("ple.head_offsets", 11, &[0, 3]),
            array("ple.head_vocab_sizes", 11, &[3, 5]),
        ];
        // Keep the source type strings/shape arrays real; no metadata-only tensor aliases.
        let mut tensors = vec![
            tensor("token_embd.weight", &[7, hidden]),
            tensor("per_layer_token_embd.weight", &[8, hidden / 2]),
            tensor("per_layer_token_embd.scale", &[1]),
        ];
        residual(&mut tensors, "output_hc", hidden, false);
        for layer in 0..usize::try_from(stored).unwrap() {
            let stem = format!("blk.{layer}");
            residual(&mut tensors, &format!("{stem}.hc_attn"), hidden, true);
            residual(&mut tensors, &format!("{stem}.hc_ffn"), hidden, true);
            if layer == 0 {
                tensors.extend([
                    tensor(&format!("{stem}.attn_qkv_gate.weight"), &[24, hidden]),
                    tensor(&format!("{stem}.ssm_beta_alpha.weight"), &[8, hidden]),
                    tensor(&format!("{stem}.ssm_a"), &[4]),
                    tensor(&format!("{stem}.ssm_dt.bias"), &[4]),
                    tensor(&format!("{stem}.ssm_conv1d.weight"), &[16, 2]),
                    tensor(&format!("{stem}.ssm_norm.weight"), &[2]),
                    tensor(&format!("{stem}.ssm_out.weight"), &[hidden, 8]),
                ]);
                tensors.extend([
                    tensor(&format!("{stem}.ple_key.weight"), &[2 * hidden, hidden]),
                    tensor(&format!("{stem}.ple_value.weight"), &[hidden, hidden]),
                    tensor(&format!("{stem}.ple_norm_key.weight"), &[2, hidden]),
                    tensor(&format!("{stem}.ple_norm_query.weight"), &[2, hidden]),
                    tensor(&format!("{stem}.ple_norm_conv.weight"), &[2, hidden]),
                    tensor(&format!("{stem}.ple_conv1d.weight"), &[2 * hidden, 2]),
                ]);
            } else {
                for (suffix, shape) in [
                    ("attn_q.weight", vec![8, hidden]),
                    ("attn_k.weight", vec![2, hidden]),
                    ("attn_v.weight", vec![2, hidden]),
                    ("attn_output.weight", vec![hidden, 4]),
                    ("attn_q_norm.weight", vec![2]),
                    ("attn_k_norm.weight", vec![2]),
                    ("indexer.q_proj.weight", vec![2, hidden]),
                    ("indexer.k_proj.weight", vec![2, hidden]),
                    ("indexer.q_norm.weight", vec![2]),
                    ("indexer.k_norm.weight", vec![2]),
                ] {
                    tensors.push(tensor(&format!("{stem}.{suffix}"), &shape));
                }
            }
            for (suffix, shape) in [
                ("ffn_gate_inp.weight", vec![3, hidden]),
                ("ffn_gate_up_exps.weight", vec![3, 6, hidden]),
                ("ffn_down_exps.weight", vec![3, hidden, 3]),
                ("ffn_gate_shexp.weight", vec![5, hidden]),
                ("ffn_up_shexp.weight", vec![5, hidden]),
                ("ffn_down_shexp.weight", vec![hidden, 5]),
                ("ffn_gate_inp_shexp.weight", vec![hidden]),
            ] {
                tensors.push(tensor(&format!("{stem}.{suffix}"), &shape));
            }
        }

        facts.extend(tokenizer_facts());
        Self { facts, tensors }
    }
    pub fn facts(&self) -> &[Fact] {
        &self.facts
    }
    pub fn with_indexer_budget(mut self, token_budget: u32, group_size: u32) -> Self {
        for fact in [
            integer("attention.indexer.top_k", token_budget),
            array("attention.compress_ratios", 4, &[0, i64::from(group_size)]),
            integer("context_length", 4096),
        ] {
            let slot = self.facts.iter_mut().find(|old| old.0 == fact.0).unwrap();
            *slot = fact;
        }
        self
    }
    pub fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }
    pub fn with_aligned_heads(&self) -> Vec<u8> {
        let mut facts = self.facts.clone();
        for (name, _, data) in &mut facts {
            if matches!(name.as_str(), "qwen4exp.attention.head_count") {
                *data = 1u32.to_le_bytes().to_vec();
            } else if matches!(
                name.as_str(),
                "qwen4exp.attention.key_length"
                    | "qwen4exp.attention.value_length"
                    | "qwen4exp.rope.dimension_count"
                    | "qwen4exp.attention.indexer.key_length"
            ) {
                *data = 4u32.to_le_bytes().to_vec();
            } else if name == "qwen4exp.rope.dimension_sections" {
                *data = array("rope.dimension_sections", 4, &[2, 0, 0]).2;
            }
        }
        let mut tensors = self.tensors.clone();
        for (name, _, shape, data) in &mut tensors {
            let projection = (name.ends_with(".attn_k.weight")
                || name.ends_with(".attn_v.weight")
                || name.ends_with(".indexer.q_proj.weight")
                || name.ends_with(".indexer.k_proj.weight"))
                && shape == &[2, 4];
            let norm = (name.ends_with(".attn_q_norm.weight")
                || name.ends_with(".attn_k_norm.weight")
                || name.ends_with(".indexer.q_norm.weight")
                || name.ends_with(".indexer.k_norm.weight"))
                && shape == &[2];
            if projection || norm {
                let values = data.clone();
                shape[0] = 4;
                data.extend(values);
            }
        }
        wire::container(&facts, &tensors)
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
impl Default for SyntheticQwen4Fixture {
    fn default() -> Self {
        Self::new()
    }
}
