// Independent scalar fixture adapter; original GGUF stores contiguous Q/K/V.
impl Fixture {
    fn neox_replace(&mut self, name: String, shape: &[usize], norm: bool) {
        self.weights.remove(&name);
        self.wire.retain(|t| t.0 != name);
        self.add(name, shape, norm);
    }
    pub fn gptneox(parallel: bool, kv_heads: usize, rotary: Option<usize>, ffn: usize) -> Self {
        let mut f = Self::new(16, vec![8, 8]);
        f.layer_norm = true;
        f.plain_mlp = true;
        f.gelu_tanh = true;
        f.rotary_split_half = true;
        f.rotary_width = rotary;
        f.kv_heads = kv_heads;
        f.feed_forward_width = Some(ffn);
        f.residual_layout = if parallel {
            ResidualLayout::ParallelDualNorm
        } else {
            ResidualLayout::Sequential
        };
        for layer in 0..2 {
            let gate = format!("blk.{layer}.ffn_gate.weight");
            f.weights.remove(&gate);
            f.wire.retain(|t| t.0 != gate);
            for role in ["attn_k", "attn_v"] {
                f.neox_replace(
                    format!("blk.{layer}.{role}.weight"),
                    &[kv_heads * 8, 16],
                    false,
                );
            }
            f.neox_replace(format!("blk.{layer}.ffn_up.weight"), &[ffn, 16], false);
            f.neox_replace(format!("blk.{layer}.ffn_down.weight"), &[16, ffn], false);
            for (branch, role) in ["attn_norm", "ffn_norm"].into_iter().enumerate() {
                let name = format!("blk.{layer}.{role}.weight");
                let values = (0..16)
                    .map(|i| 0.75 + ((i * 3 + layer * 5 + branch * 7) % 13) as f32 * 0.03)
                    .collect::<Vec<_>>();
                f.weights.insert(name.clone(), values.clone());
                f.wire.iter_mut().find(|t| t.0 == name).unwrap().3 =
                    values.iter().flat_map(|v| v.to_le_bytes()).collect();
                f.add(format!("blk.{layer}.{role}.bias"), &[16], false);
            }
            for (role, rows) in [
                ("attn_q", 16),
                ("attn_k", kv_heads * 8),
                ("attn_v", kv_heads * 8),
                ("attn_output", 16),
                ("ffn_up", ffn),
                ("ffn_down", 16),
            ] {
                f.add(format!("blk.{layer}.{role}.bias"), &[rows], false);
            }
        }
        f.add("output_norm.bias".into(), &[16], false);
        f
    }
    pub fn gptneox_bytes(&self) -> Vec<u8> {
        self.gptneox_bytes_with_facts(&[])
    }
    /// Opt-in authored tokenizer only; the default writer remains unchanged.
    #[allow(dead_code)] // Numerical-only consumers keep their original tokenizer-free bytes.
    pub fn gptneox_bytes_with_tokenizer(&self) -> Vec<u8> {
        self.gptneox_bytes_with_facts(&wire::engine_tokenizer_facts(self.vocab))
    }
    fn gptneox_bytes_with_facts(&self, extra: &[wire::Fact]) -> Vec<u8> {
        let mut tensors = self.wire.clone();
        for layer in 0..2 {
            for suffix in ["weight", "bias"] {
                let source = |kind: &str| format!("blk.{layer}.attn_{kind}.{suffix}");
                let values = ["q", "k", "v"]
                    .into_iter()
                    .flat_map(|kind| self.weights[&source(kind)].iter().copied())
                    .collect::<Vec<_>>();
                tensors.retain(|t| !["q", "k", "v"].iter().any(|kind| t.0 == source(kind)));
                let rows = 16 + 2 * self.kv_heads * 8;
                let shape = if suffix == "weight" {
                    vec![rows as u64, 16]
                } else {
                    vec![rows as u64]
                };
                tensors.push((
                    format!("blk.{layer}.attn_qkv.{suffix}"),
                    0,
                    shape,
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ));
            }
        }
        let mut facts = vec![
            ("general.architecture".into(), 8, wire::string("gptneox")),
            ("general.type".into(), 8, wire::string("model")),
            (
                "gptneox.embedding_length".into(),
                4,
                16u32.to_le_bytes().to_vec(),
            ),
            ("gptneox.block_count".into(), 4, 2u32.to_le_bytes().to_vec()),
            (
                "gptneox.context_length".into(),
                4,
                19u32.to_le_bytes().to_vec(),
            ),
            (
                "gptneox.vocab_size".into(),
                4,
                (self.vocab as u32).to_le_bytes().to_vec(),
            ),
            (
                "gptneox.feed_forward_length".into(),
                4,
                (self.feed_forward_width.unwrap() as u32)
                    .to_le_bytes()
                    .to_vec(),
            ),
            (
                "gptneox.attention.head_count".into(),
                4,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "gptneox.attention.head_count_kv".into(),
                4,
                (self.kv_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "gptneox.attention.layer_norm_epsilon".into(),
                6,
                1e-5f32.to_le_bytes().to_vec(),
            ),
            (
                "gptneox.use_parallel_residual".into(),
                7,
                vec![u8::from(
                    self.residual_layout == ResidualLayout::ParallelDualNorm,
                )],
            ),
            (
                "gptneox.rope.freq_base".into(),
                6,
                10000f32.to_le_bytes().to_vec(),
            ),
        ];
        if let Some(width) = self.rotary_width {
            facts.push((
                "gptneox.rope.dimension_count".into(),
                4,
                (width as u32).to_le_bytes().to_vec(),
            ));
        }
        facts.extend_from_slice(extra);
        wire::container(&facts, &tensors)
    }
    pub fn neox_wrong_interleaved_rows(&mut self) {
        assert_eq!(self.kv_heads, 2, "HF NeoX interleaved wrong control is MHA");
        for layer in 0..2 {
            for suffix in ["weight", "bias"] {
                let columns = if suffix == "weight" { 16 } else { 1 };
                let source = |kind: &str| format!("blk.{layer}.attn_{kind}.{suffix}");
                let original = ["q", "k", "v"]
                    .into_iter()
                    .flat_map(|kind| self.weights[&source(kind)].iter().copied())
                    .collect::<Vec<_>>();
                for (field, kind) in ["q", "k", "v"].into_iter().enumerate() {
                    let mut wrong = Vec::new();
                    for head in 0..2 {
                        let start = (head * 3 * 8 + field * 8) * columns;
                        wrong.extend_from_slice(&original[start..start + 8 * columns]);
                    }
                    self.weights.insert(source(kind), wrong);
                }
            }
        }
    }
}
