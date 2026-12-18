// Authored canonical EXAONE: only the wire concatenates full original QKV banks.
pub struct ExaoneSource {
    pub canonical: Fixture,
    pub defaults: bool,
    pub bias: bool,
    pub tied: bool,
}
impl Fixture {
    fn exaone_set(&mut self, name: String, shape: &[usize], values: Vec<f32>) {
        assert_eq!(values.len(), shape.iter().product::<usize>());
        self.weights.insert(name.clone(), values.clone());
        self.wire.retain(|tensor| tensor.0 != name);
        self.wire.push((
            name,
            0,
            shape.iter().map(|&v| v as u64).collect(),
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
    }
}
impl ExaoneSource {
    pub fn new(
        hidden: usize,
        kv: usize,
        ff: usize,
        bias: bool,
        tied: bool,
        factors: Option<Vec<f32>>,
        defaults: bool,
    ) -> Self {
        let heads = 4;
        let width = hidden / heads;
        assert_eq!(hidden % heads, 0);
        assert!(heads.is_multiple_of(kv));
        let mut f = Fixture::new(hidden, vec![width, width]);
        f.query_heads = Some(heads);
        f.kv_heads = kv;
        f.feed_forward_width = Some(ff);
        f.rotary_split_half = true;
        f.rotary_width = Some(width);
        f.rotary_frequency_factors = factors.clone();
        for layer in 0..2 {
            let stem = format!("blk.{layer}");
            for (role, (kind, rows, columns)) in [
                ("attn_k", kv * width, hidden),
                ("attn_v", kv * width, hidden),
                ("ffn_gate", ff, hidden),
                ("ffn_up", ff, hidden),
                ("ffn_down", hidden, ff),
            ]
            .into_iter()
            .enumerate()
            {
                let name = format!("{stem}.{kind}.weight");
                // Role/layer seeds are explicit: remove/re-add map length would
                // otherwise accidentally give gate/up identical coefficients.
                let values = (0..rows * columns)
                    .map(|i| (((i * 17 + role * 13 + layer * 19) % 67) as f32 - 33.) * 0.005)
                    .collect();
                f.exaone_set(name, &[rows, columns], values);
            }
            assert_ne!(
                f.weights[&format!("{stem}.ffn_gate.weight")],
                f.weights[&format!("{stem}.ffn_up.weight")]
            );
            for kind in ["attn_norm", "ffn_norm"] {
                f.exaone_set(
                    format!("{stem}.{kind}.weight"),
                    &[hidden],
                    (0..hidden)
                        .map(|i| 0.75 + ((i * 7 + layer * 3) % 19) as f32 * 0.03)
                        .collect(),
                );
            }
            if bias {
                for (kind, rows) in [("q", hidden), ("k", kv * width), ("v", kv * width)] {
                    f.exaone_set(
                        format!("{stem}.attn_{kind}.bias"),
                        &[rows],
                        (0..rows)
                            .map(|i| ((i * 5 + layer * 11) % 17) as f32 * 0.012 - 0.08)
                            .collect(),
                    );
                }
            }
        }
        f.exaone_set(
            "output_norm.weight".into(),
            &[hidden],
            (0..hidden).map(|i| 0.8 + (i % 11) as f32 * 0.027).collect(),
        );
        if let Some(values) = factors {
            f.exaone_set("rope_freqs.weight".into(), &[width / 2], values);
        }
        if tied {
            f.wire.retain(|tensor| tensor.0 != "output.weight");
            // Host-only scalar alias, never a fabricated production binding.
            f.weights.insert(
                "output.weight".into(),
                f.weights["token_embd.weight"].clone(),
            );
        }
        Self {
            canonical: f,
            defaults,
            bias,
            tied,
        }
    }
    pub fn bytes(&self, fused: bool, factor: f32) -> Vec<u8> {
        self.bytes_extra(fused, factor, &[])
    }
    pub fn bytes_with_tokenizer(&self, fused: bool, factor: f32) -> Vec<u8> {
        self.bytes_extra(
            fused,
            factor,
            &wire::engine_tokenizer_facts(self.canonical.vocab),
        )
    }
    pub fn bytes_extra(&self, fused: bool, factor: f32, extra: &[wire::Fact]) -> Vec<u8> {
        let f = &self.canonical;
        let mut tensors = f.wire.clone();
        if fused {
            for layer in 0..f.head_dims.len() {
                for suffix in ["weight", "bias"] {
                    if suffix == "bias" && !self.bias {
                        continue;
                    }
                    let mut values = vec![];
                    for kind in ["q", "k", "v"] {
                        let name = format!("blk.{layer}.attn_{kind}.{suffix}");
                        values.extend_from_slice(&f.weights[&name]);
                        tensors.retain(|t| t.0 != name);
                    }
                    let shape = if suffix == "weight" {
                        vec![
                            ((f.query_heads.unwrap() + 2 * f.kv_heads) * f.head_dims[layer]) as u64,
                            f.hidden as u64,
                        ]
                    } else {
                        vec![
                            ((f.query_heads.unwrap() + 2 * f.kv_heads) * f.head_dims[layer]) as u64,
                        ]
                    };
                    tensors.push((
                        format!("blk.{layer}.attn_qkv.{suffix}"),
                        0,
                        shape,
                        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    ));
                }
            }
        }
        let mut facts = vec![("general.architecture".into(), 8, wire::string("exaone"))];
        for (name, value) in [
            ("block_count", f.head_dims.len()),
            ("embedding_length", f.hidden),
            ("context_length", 19),
            ("vocab_size", f.vocab),
            ("feed_forward_length", f.feed_forward_width.unwrap()),
            ("attention.head_count", f.query_heads.unwrap()),
            ("attention.head_count_kv", f.kv_heads),
        ] {
            facts.push((
                format!("exaone.{name}"),
                4,
                (value as u32).to_le_bytes().to_vec(),
            ));
        }
        if !self.defaults {
            for (name, value) in [
                ("attention.key_length", f.head_dims[0]),
                ("attention.value_length", f.head_dims[0]),
                ("rope.dimension_count", f.rotary_width.unwrap()),
            ] {
                facts.push((
                    format!("exaone.{name}"),
                    4,
                    (value as u32).to_le_bytes().to_vec(),
                ));
            }
            facts.push((
                "exaone.rope.freq_base".into(),
                6,
                10000f32.to_le_bytes().to_vec(),
            ));
        }
        facts.push((
            format!(
                "exaone.attention.{}",
                if self.defaults {
                    "layer_norm_epsilon"
                } else {
                    "layer_norm_rms_epsilon"
                }
            ),
            6,
            0.00001f32.to_le_bytes().to_vec(),
        ));
        if factor != 1. {
            facts.push(("exaone.rope.scaling.type".into(), 8, wire::string("linear")));
            facts.push((
                "exaone.rope.scaling.factor".into(),
                6,
                factor.to_le_bytes().to_vec(),
            ));
        }
        facts.extend_from_slice(extra);
        wire::container(&facts, &tensors)
    }
    pub fn ignore_factors(&self) -> Fixture {
        let mut wrong = self.canonical.clone();
        wrong.rotary_frequency_factors = None;
        wrong
    }
    pub fn swap_gate_up(&self) -> Fixture {
        let mut wrong = self.canonical.clone();
        for layer in 0..wrong.head_dims.len() {
            let gate = format!("blk.{layer}.ffn_gate.weight");
            let up = format!("blk.{layer}.ffn_up.weight");
            let a = wrong.weights[&gate].clone();
            let b = wrong.weights[&up].clone();
            wrong.weights.insert(gate, b);
            wrong.weights.insert(up, a);
        }
        wrong
    }
    pub fn wrong_adjacent(&self) -> Fixture {
        let mut wrong = self.canonical.clone();
        wrong.rotary_split_half = false;
        wrong
    }
    pub fn layer_not_rms(&self) -> Fixture {
        let mut wrong = self.canonical.clone();
        wrong.layer_norm = true;
        wrong
    }
}
