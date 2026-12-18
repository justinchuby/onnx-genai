// Independent source arrays and original full-projection/post-norm OLMo2 wire.
impl Fixture {
    fn olmo2_replace(&mut self, name: String, shape: &[usize], norm: bool) {
        self.weights.remove(&name);
        self.wire.retain(|t| t.0 != name);
        self.add(name, shape, norm);
    }
    pub fn olmo2() -> Self {
        let mut f = Self::new(24, vec![6, 6]);
        f.kv_heads = 2;
        f.feed_forward_width = Some(40);
        f.rotary_split_half = true;
        f.identity_pre_norm = true;
        f.full_qk_norm = true;
        f.post_attention_norm = true;
        f.post_ffn_norm = true;
        for l in 0..f.head_dims.len() {
            for kind in ["attn_norm", "ffn_norm"] {
                let n = format!("blk.{l}.{kind}.weight");
                f.weights.remove(&n);
                f.wire.retain(|t| t.0 != n);
            }
            for kind in ["attn_k", "attn_v"] {
                f.olmo2_replace(format!("blk.{l}.{kind}.weight"), &[12, 24], false);
            }
            for kind in ["ffn_gate", "ffn_up"] {
                f.olmo2_replace(format!("blk.{l}.{kind}.weight"), &[40, 24], false);
            }
            f.olmo2_replace(format!("blk.{l}.ffn_down.weight"), &[24, 40], false);
            for (kind, n) in [
                ("attn_q_norm", 24),
                ("attn_k_norm", 12),
                ("post_attention_norm", 24),
                ("post_ffw_norm", 24),
            ] {
                let name = format!("blk.{l}.{kind}.weight");
                f.add(name.clone(), &[n], true);
                let values = f.weights.get_mut(&name).unwrap();
                for (i, v) in values.iter_mut().enumerate() {
                    *v = 0.65 + ((i * 7 + l * 3) % 23) as f32 * 0.035;
                }
                f.wire.iter_mut().find(|t| t.0 == name).unwrap().3 =
                    values.iter().flat_map(|v| v.to_le_bytes()).collect();
            }
        }
        f
    }
    pub fn olmo2_bytes(&self, fused: bool) -> Vec<u8> {
        self.olmo2_bytes_with_facts(fused, &[])
    }
    /// Opt-in authored tokenizer only; the default writer remains unchanged.
    #[allow(dead_code)] // Numerical-only consumers keep their original tokenizer-free bytes.
    pub fn olmo2_bytes_with_tokenizer(&self, fused: bool) -> Vec<u8> {
        self.olmo2_bytes_with_facts(fused, &wire::engine_tokenizer_facts(self.vocab))
    }
    fn olmo2_bytes_with_facts(&self, fused: bool, extra: &[wire::Fact]) -> Vec<u8> {
        let mut tensors = self.wire.clone();
        if fused {
            for l in 0..self.head_dims.len() {
                let mut values = vec![];
                let mut rows = 0;
                for kind in ["q", "k", "v"] {
                    let name = format!("blk.{l}.attn_{kind}.weight");
                    let matrix = &self.weights[&name];
                    rows += matrix.len() / self.hidden;
                    values.extend_from_slice(matrix);
                    tensors.retain(|t| t.0 != name);
                }
                tensors.push((
                    format!("blk.{l}.attn_qkv.weight"),
                    0,
                    vec![rows as u64, self.hidden as u64],
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ));
            }
        }
        let mut facts = vec![("general.architecture".into(), 8, wire::string("olmo2"))];
        for (name, value) in [
            ("block_count", self.head_dims.len()),
            ("embedding_length", self.hidden),
            ("context_length", 64),
            ("feed_forward_length", self.feed_forward_width.unwrap()),
            ("vocab_size", self.vocab),
            ("attention.head_count", self.hidden / self.head_dims[0]),
            ("attention.head_count_kv", self.kv_heads),
        ] {
            facts.push((
                format!("olmo2.{name}"),
                4,
                (value as u32).to_le_bytes().to_vec(),
            ));
        }
        // Match canonical TextModel: full n_rot is implicit from head width.
        facts.push((
            "olmo2.attention.layer_norm_rms_epsilon".into(),
            6,
            0.00001f32.to_le_bytes().to_vec(),
        ));
        facts.push((
            "olmo2.rope.freq_base".into(),
            6,
            10000f32.to_le_bytes().to_vec(),
        ));
        facts.extend_from_slice(extra);
        wire::container(&facts, &tensors)
    }
}
