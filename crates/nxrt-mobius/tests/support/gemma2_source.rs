// Shared authored original tiny Gemma2 source and declared companion facts.
#[allow(dead_code)] // Shared authored fixture helpers have different consumers per test cohort.
impl Fixture {
    fn replace_source(&mut self, name: String, shape: &[usize], norm: bool) {
        self.weights.remove(&name);
        self.wire.retain(|tensor| tensor.0 != name);
        self.add(name, shape, norm);
    }
    pub fn gemma2(hidden: usize) -> Self {
        let mut fixture = Self::new(hidden, vec![8; 3]);
        fixture.query_heads = Some(4);
        fixture.kv_heads = 2;
        fixture.feed_forward_width = Some(40);
        fixture.rotary_split_half = true;
        fixture.embedding_gain = (hidden as f64).sqrt() as f32;
        fixture.gelu_tanh = true;
        fixture.layer_windows = Some(vec![Some(2), None, Some(2)]);
        fixture.attention_scale = Some(6.0f32.sqrt().recip());
        fixture.attention_softcap = Some(0.12);
        fixture.final_softcap = Some(0.75);
        fixture.post_attention_norm = true;
        fixture.post_ffn_norm = true;
        fixture.weights.remove("output.weight");
        fixture.wire.retain(|tensor| tensor.0 != "output.weight");
        for layer in 0..3 {
            let stem = format!("blk.{layer}");
            for (kind, rows, columns) in [
                ("attn_q", 32, hidden),
                ("attn_k", 16, hidden),
                ("attn_v", 16, hidden),
                ("attn_output", hidden, 32),
                ("ffn_gate", 40, hidden),
                ("ffn_up", 40, hidden),
                ("ffn_down", hidden, 40),
            ] {
                fixture.replace_source(format!("{stem}.{kind}.weight"), &[rows, columns], false);
            }
            for kind in ["post_attention_norm", "post_ffw_norm"] {
                fixture.add(format!("{stem}.{kind}.weight"), &[hidden], true);
            }
        }
        // Binary fractions make actual GGUF effective scales round-trip
        // through HF's reference-only offset subtraction without invented bits.
        for (name, values) in &mut fixture.weights {
            if name.ends_with("norm.weight") {
                for (index, value) in values.iter_mut().enumerate() {
                    *value = 0.75 + (index % 7) as f32 / 16.0;
                }
                fixture
                    .wire
                    .iter_mut()
                    .find(|tensor| tensor.0 == *name)
                    .unwrap()
                    .3 = values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
            }
        }
        fixture
    }
    pub fn gemma2_missing_scale_bytes(&self) -> Vec<u8> {
        let facts = self
            .gemma2_facts(false)
            .into_iter()
            .filter(|fact| {
                !matches!(
                    fact.0.as_str(),
                    "gemma2.attention.scale" | "gemma2.attention.query_pre_attn_scalar"
                )
            })
            .collect::<Vec<_>>();
        wire::container(&facts, &self.wire)
    }
    pub fn gguf_bytes(&self) -> Vec<u8> {
        self.gguf_bytes_with_multiplier(false)
    }
    pub fn gguf_bytes_with_multiplier(&self, multiplier: bool) -> Vec<u8> {
        wire::container(&self.gemma2_facts(multiplier), &self.wire)
    }
    pub fn gemma2_facts(&self, multiplier: bool) -> Vec<wire::Fact> {
        let mut facts = vec![("general.architecture".into(), 8, wire::string("gemma2"))];
        for (name, value) in [
            ("vocab_size", self.vocab),
            ("block_count", self.head_dims.len()),
            ("embedding_length", self.hidden),
            ("feed_forward_length", self.feed_forward_width.unwrap()),
            ("context_length", 64),
            ("attention.head_count", self.query_heads.unwrap()),
            ("attention.head_count_kv", self.kv_heads),
            ("attention.key_length", 8),
            ("attention.value_length", 8),
            ("rope.dimension_count", 8),
            ("attention.sliding_window", 2),
        ] {
            facts.push((
                format!("gemma2.{name}"),
                4,
                (value as u32).to_le_bytes().to_vec(),
            ));
        }
        for (name, value) in [
            ("attention.layer_norm_rms_epsilon", 0.00001f32),
            ("rope.freq_base", 10000.0),
            (
                "attn_logit_softcapping",
                self.attention_softcap.unwrap_or(0.0),
            ),
            ("final_logit_softcapping", self.final_softcap.unwrap_or(0.0)),
        ] {
            facts.push((format!("gemma2.{name}"), 6, value.to_le_bytes().to_vec()));
        }
        if let Some(scale) = self.attention_scale {
            facts.push((
                if multiplier {
                    "gemma2.attention.scale"
                } else {
                    "gemma2.attention.query_pre_attn_scalar"
                }
                .into(),
                6,
                if multiplier { scale } else { 6.0f32 }
                    .to_le_bytes()
                    .to_vec(),
            ));
        }
        if let Some(windows) = &self.layer_windows {
            let mut data = 7u32.to_le_bytes().to_vec();
            data.extend((windows.len() as u64).to_le_bytes());
            data.extend(windows.iter().map(|window| u8::from(window.is_some())));
            facts.push(("gemma2.attention.sliding_window_pattern".into(), 9, data));
        }
        facts
    }
    /// Authored tiny source facts for explicit companion tests; not a fetched HF artifact.
    pub fn gemma2_derived_config(&self) -> serde_json::Value {
        serde_json::json!({"model_type":"gemma2","architectures":["Gemma2ForCausalLM"],"hidden_size":self.hidden,"num_hidden_layers":self.head_dims.len(),"num_attention_heads":self.query_heads.unwrap(),"num_key_value_heads":self.kv_heads,"head_dim":8,"intermediate_size":self.feed_forward_width.unwrap(),"vocab_size":self.vocab,"max_position_embeddings":64,"rms_norm_eps":0.00001,"sliding_window":2,"attn_logit_softcapping":self.attention_softcap,"final_logit_softcapping":self.final_softcap,"rope_theta":10000.,"hidden_act":"gelu_pytorch_tanh","attention_bias":false,"tie_word_embeddings":true,"query_pre_attn_scalar":6.})
    }
}
