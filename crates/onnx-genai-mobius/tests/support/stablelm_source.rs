// Original authored StableLM profiles; scalar weights remain independent arrays.
impl Fixture {
    pub fn stablelm(parallel: bool, qk_norm: bool) -> Self {
        let mut f = Self::new(16, vec![8, 8]);
        f.layer_norm = true;
        f.rotary_split_half = true;
        f.rotary_width = Some(4);
        f.residual_layout = if parallel {
            ResidualLayout::ParallelSharedNorm
        } else {
            ResidualLayout::Sequential
        };
        f.qk_layer_norm = qk_norm.then_some(QkLayerNorm::PerHead);
        for l in 0..f.head_dims.len() {
            f.add(format!("blk.{l}.attn_norm.bias"), &[f.hidden], false);
            if parallel {
                let name = format!("blk.{l}.ffn_norm.weight");
                f.weights.remove(&name);
                f.wire.retain(|t| t.0 != name);
            } else {
                f.add(format!("blk.{l}.ffn_norm.bias"), &[f.hidden], false);
            }
            if qk_norm {
                f.add(
                    format!("blk.{l}.attn_q_norm.weight"),
                    &[f.hidden / f.head_dims[l], f.head_dims[l]],
                    true,
                );
                f.add(
                    format!("blk.{l}.attn_k_norm.weight"),
                    &[f.kv_heads, f.head_dims[l]],
                    true,
                );
            }
            if qk_norm {
                for kind in ["q", "k"] {
                    let name = format!("blk.{l}.attn_{kind}_norm.weight");
                    let values = f.weights.get_mut(&name).unwrap();
                    for (i, v) in values.iter_mut().enumerate() {
                        *v = 0.7 + ((i * 7 + l * 3) % 19) as f32 * 0.035;
                    }
                    f.wire.iter_mut().find(|t| t.0 == name).unwrap().3 =
                        values.iter().flat_map(|v| v.to_le_bytes()).collect();
                }
            }
            for kind in ["q", "k", "v"] {
                let n = if kind == "q" {
                    f.hidden
                } else {
                    f.kv_heads * f.head_dims[l]
                };
                f.add(format!("blk.{l}.attn_{kind}.bias"), &[n], false);
            }
        }
        f.add("output_norm.bias".into(), &[f.hidden], false);
        f
    }
    pub fn stablelm_bytes(&self, fused: bool) -> Vec<u8> {
        self.stablelm_bytes_with_facts(fused, &[])
    }
    /// Opt-in authored tokenizer only; the default writer remains unchanged.
    #[allow(dead_code)] // Numerical-only consumers keep their original tokenizer-free bytes.
    pub fn stablelm_bytes_with_tokenizer(&self, fused: bool) -> Vec<u8> {
        self.stablelm_bytes_with_facts(fused, &wire::engine_tokenizer_facts(self.vocab))
    }
    fn stablelm_bytes_with_facts(&self, fused: bool, extra: &[wire::Fact]) -> Vec<u8> {
        let mut tensors = self.wire.clone();
        if fused {
            for l in 0..self.head_dims.len() {
                let mut weights = vec![];
                let mut biases = vec![];
                let mut rows = 0;
                for kind in ["q", "k", "v"] {
                    let stem = format!("blk.{l}.attn_{kind}");
                    weights.extend_from_slice(&self.weights[&format!("{stem}.weight")]);
                    biases.extend_from_slice(&self.weights[&format!("{stem}.bias")]);
                    rows += self.weights[&format!("{stem}.bias")].len();
                    tensors.retain(|t| {
                        t.0 != format!("{stem}.weight") && t.0 != format!("{stem}.bias")
                    });
                }
                tensors.push((
                    format!("blk.{l}.attn_qkv.weight"),
                    0,
                    vec![rows as u64, self.hidden as u64],
                    weights.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ));
                tensors.push((
                    format!("blk.{l}.attn_qkv.bias"),
                    0,
                    vec![rows as u64],
                    biases.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ));
            }
        }
        let mut facts = vec![("general.architecture".into(), 8, wire::string("stablelm"))];
        for (name, value) in [
            ("block_count", self.head_dims.len()),
            ("embedding_length", self.hidden),
            ("context_length", 64),
            ("feed_forward_length", self.hidden * 2),
            ("vocab_size", self.vocab),
            ("attention.head_count", self.hidden / self.head_dims[0]),
            ("attention.head_count_kv", self.kv_heads),
            ("rope.dimension_count", self.rotary_width.unwrap()),
        ] {
            facts.push((
                format!("stablelm.{name}"),
                4,
                (value as u32).to_le_bytes().to_vec(),
            ));
        }
        facts.push((
            "stablelm.use_parallel_residual".into(),
            7,
            vec![u8::from(matches!(
                self.residual_layout,
                ResidualLayout::ParallelSharedNorm | ResidualLayout::SequentialSharedNorm
            ))],
        ));
        facts.push((
            "stablelm.attention.layer_norm_epsilon".into(),
            6,
            0.00001f32.to_le_bytes().to_vec(),
        ));
        facts.push((
            "stablelm.rope.freq_base".into(),
            6,
            10000f32.to_le_bytes().to_vec(),
        ));
        facts.extend_from_slice(extra);
        wire::container(&facts, &tensors)
    }
}
