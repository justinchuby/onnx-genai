// Authored canonical Arcee coefficients; only the original wire fuses Q/K/V.
pub struct ArceeSource {
    pub canonical: Fixture,
    pub defaults: bool,
    pub bias: bool,
    pub tied: bool,
}
impl Fixture {
    fn arcee_set(&mut self, name: String, shape: &[usize], values: Vec<f32>) {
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
impl ArceeSource {
    pub fn new(
        hidden: usize,
        kv: usize,
        width: usize,
        ff: usize,
        bias: bool,
        tied: bool,
        factors: Option<Vec<f32>>,
    ) -> Self {
        let heads: usize = 4;
        assert!(heads.is_multiple_of(kv));
        let mut f = Fixture::new(hidden, vec![width, width]);
        f.query_heads = Some(heads);
        f.kv_heads = kv;
        f.feed_forward_width = Some(ff);
        f.plain_mlp = true;
        f.plain_activation = Some(PlainActivation::ReluSquared);
        f.rotary_width = Some(width);
        f.rotary_frequency_factors = factors.clone();
        for layer in 0..2 {
            let stem = format!("blk.{layer}");
            let gate = format!("{stem}.ffn_gate.weight");
            f.weights.remove(&gate);
            f.wire.retain(|tensor| tensor.0 != gate);
            for (role, (kind, rows, columns)) in [
                ("attn_q", heads * width, hidden),
                ("attn_k", kv * width, hidden),
                ("attn_v", kv * width, hidden),
                ("attn_output", hidden, heads * width),
                ("ffn_up", ff, hidden),
                ("ffn_down", hidden, ff),
            ]
            .into_iter()
            .enumerate()
            {
                f.arcee_set(
                    format!("{stem}.{kind}.weight"),
                    &[rows, columns],
                    (0..rows * columns)
                        .map(|i| (((i * 17 + role * 13 + layer * 19) % 67) as f32 - 33.) * 0.007)
                        .collect(),
                );
            }
            for kind in ["attn_norm", "ffn_norm"] {
                f.arcee_set(
                    format!("{stem}.{kind}.weight"),
                    &[hidden],
                    (0..hidden)
                        .map(|i| 0.75 + ((i * 7 + layer * 3) % 19) as f32 * 0.03)
                        .collect(),
                );
            }
            if bias {
                for (kind, rows) in [("q", heads * width), ("k", kv * width), ("v", kv * width)] {
                    f.arcee_set(
                        format!("{stem}.attn_{kind}.bias"),
                        &[rows],
                        (0..rows)
                            .map(|i| ((i * 5 + layer * 11) % 17) as f32 * 0.012 - 0.08)
                            .collect(),
                    );
                }
            }
        }
        f.arcee_set(
            "output_norm.weight".into(),
            &[hidden],
            (0..hidden).map(|i| 0.8 + (i % 11) as f32 * 0.027).collect(),
        );
        if let Some(values) = factors {
            f.arcee_set("rope_freqs.weight".into(), &[width / 2], values);
        }
        if tied {
            f.wire.retain(|tensor| tensor.0 != "output.weight");
            // Host-only scalar alias; production uses the original table source key.
            f.weights.insert(
                "output.weight".into(),
                f.weights["token_embd.weight"].clone(),
            );
        }
        Self {
            canonical: f,
            defaults: false,
            bias,
            tied,
        }
    }
    pub fn cohorts() -> Vec<(Self, bool, f32, &'static str)> {
        let mut a = Self::new(24, 4, 6, 41, false, false, None);
        a.defaults = true;
        let b = Self::new(32, 2, 8, 43, false, true, None);
        let mut c = Self::new(25, 2, 6, 41, true, false, None);
        c.defaults = true;
        let d = Self::new(24, 2, 8, 43, false, false, Some(vec![1.1, 1.5, 2.2, 2.8]));
        vec![
            (a, false, 1., "arcee-mha-separate-untied-default"),
            (b, true, 2., "arcee-gqa-fused-tied-linear2"),
            (
                c,
                true,
                1.,
                "arcee-gqa-fused-separate-bias-nondivisible-hidden",
            ),
            (d, false, 1., "arcee-gqa-explicit-headwidth-static-factors"),
        ]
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
                let mut values = vec![];
                for kind in ["q", "k", "v"] {
                    let name = format!("blk.{layer}.attn_{kind}.weight");
                    values.extend_from_slice(&f.weights[&name]);
                    tensors.retain(|t| t.0 != name);
                }
                // Original optional Q/K/V biases stay separate after the original fused affine.
                tensors.push((
                    format!("blk.{layer}.attn_qkv.weight"),
                    0,
                    vec![
                        ((f.query_heads.unwrap() + 2 * f.kv_heads) * f.head_dims[layer]) as u64,
                        f.hidden as u64,
                    ],
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ));
            }
        }
        let mut facts = vec![("general.architecture".into(), 8, wire::string("arcee"))];
        for (name, value) in [
            ("block_count", f.head_dims.len()),
            ("embedding_length", f.hidden),
            ("context_length", 19),
            ("vocab_size", f.vocab),
            ("feed_forward_length", f.feed_forward_width.unwrap()),
            ("attention.head_count", f.query_heads.unwrap()),
        ] {
            facts.push((
                format!("arcee.{name}"),
                4,
                (value as u32).to_le_bytes().to_vec(),
            ));
        }
        if !self.defaults || f.kv_heads != f.query_heads.unwrap() {
            facts.push((
                "arcee.attention.head_count_kv".into(),
                4,
                (f.kv_heads as u32).to_le_bytes().to_vec(),
            ));
        }
        if !self.defaults {
            for (name, value) in [
                ("attention.key_length", f.head_dims[0]),
                ("attention.value_length", f.head_dims[0]),
                ("rope.dimension_count", f.rotary_width.unwrap()),
            ] {
                facts.push((
                    format!("arcee.{name}"),
                    4,
                    (value as u32).to_le_bytes().to_vec(),
                ));
            }
            facts.push((
                "arcee.rope.freq_base".into(),
                6,
                10000f32.to_le_bytes().to_vec(),
            ));
        }
        facts.push((
            "arcee.attention.layer_norm_rms_epsilon".into(),
            6,
            0.00001f32.to_le_bytes().to_vec(),
        ));
        if factor != 1. {
            facts.push(("arcee.rope.scaling.type".into(), 8, wire::string("linear")));
            facts.push((
                "arcee.rope.scaling.factor".into(),
                6,
                factor.to_le_bytes().to_vec(),
            ));
        }
        facts.extend_from_slice(extra);
        wire::container(&facts, &tensors)
    }
    pub fn wrong_activation(&self, activation: PlainActivation) -> Fixture {
        let mut f = self.canonical.clone();
        f.plain_activation = Some(activation);
        f
    }
    pub fn wrong_split_halves(&self) -> Fixture {
        let mut f = self.canonical.clone();
        f.rotary_split_half = true;
        f
    }
    pub fn layer_not_rms(&self) -> Fixture {
        let mut f = self.canonical.clone();
        f.layer_norm = true;
        f
    }
    pub fn ignore_factors(&self) -> Fixture {
        let mut f = self.canonical.clone();
        f.rotary_frequency_factors = None;
        f
    }
}
