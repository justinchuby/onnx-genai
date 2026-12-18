// Authored canonical JAIS-2 coefficients; only the original wire fuses Q/K/V.
pub struct Jais2Source {
    pub canonical: Fixture,
    pub defaults: bool,
    pub bias: bool,
    pub tied: bool,
}
impl Fixture {
    fn jais2_set(&mut self, name: String, shape: &[usize], values: Vec<f32>) {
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
impl Jais2Source {
    pub fn new(hidden: usize, kv: usize, width: usize, ff: usize, bias: bool, tied: bool) -> Self {
        let heads: usize = 4;
        assert!(heads.is_multiple_of(kv));
        let mut f = Fixture::new(hidden, vec![width, width]);
        f.query_heads = Some(heads);
        f.kv_heads = kv;
        f.feed_forward_width = Some(ff);
        f.plain_mlp = true;
        f.plain_activation = Some(PlainActivation::ReluSquared);
        f.rotary_width = Some(width);
        f.layer_norm = true;
        f.rotary_split_half = true;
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
                f.jais2_set(
                    format!("{stem}.{kind}.weight"),
                    &[rows, columns],
                    (0..rows * columns)
                        .map(|i| (((i * 17 + role * 13 + layer * 19) % 67) as f32 - 33.) * 0.007)
                        .collect(),
                );
            }
            for kind in ["attn_norm", "ffn_norm"] {
                f.jais2_set(
                    format!("{stem}.{kind}.weight"),
                    &[hidden],
                    (0..hidden)
                        .map(|i| 0.75 + ((i * 7 + layer * 3) % 19) as f32 * 0.03)
                        .collect(),
                );
            }
            for (role, rows) in [
                ("attn_norm", hidden),
                ("ffn_norm", hidden),
                ("attn_output", hidden),
                ("ffn_up", ff),
                ("ffn_down", hidden),
            ] {
                let seed = if role == "attn_norm" {
                    3
                } else if role == "ffn_norm" {
                    5
                } else {
                    7
                };
                f.jais2_set(
                    format!("{stem}.{role}.bias"),
                    &[rows],
                    (0..rows)
                        .map(|i| ((i * 5 + layer * 11 + seed) % 17) as f32 * 0.012 - 0.08)
                        .collect(),
                );
            }
            if bias {
                for (kind, rows) in [("q", heads * width), ("k", kv * width), ("v", kv * width)] {
                    f.jais2_set(
                        format!("{stem}.attn_{kind}.bias"),
                        &[rows],
                        (0..rows)
                            .map(|i| ((i * 5 + layer * 11) % 17) as f32 * 0.012 - 0.08)
                            .collect(),
                    );
                }
            }
        }
        f.jais2_set(
            "output_norm.weight".into(),
            &[hidden],
            (0..hidden).map(|i| 0.8 + (i % 11) as f32 * 0.027).collect(),
        );
        f.jais2_set(
            "output_norm.bias".into(),
            &[hidden],
            (0..hidden)
                .map(|i| ((i * 3) % 13) as f32 * 0.017 - 0.09)
                .collect(),
        );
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
        let mut a = Self::new(24, 4, 6, 41, true, false);
        a.defaults = true;
        let b = Self::new(32, 2, 8, 43, true, false);
        let c = Self::new(24, 2, 6, 37, false, true);
        vec![
            (a, false, 1., "jais2-mha-separate-affine-defaults"),
            (b, true, 2., "jais2-gqa-fused-affine-linear2"),
            (c, false, 1., "jais2-gqa-separate-tied-no-qkv-bias"),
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
                if self.bias {
                    let mut bias = Vec::new();
                    for kind in ["q", "k", "v"] {
                        let name = format!("blk.{layer}.attn_{kind}.bias");
                        bias.extend_from_slice(&f.weights[&name]);
                        tensors.retain(|t| t.0 != name);
                    }
                    tensors.push((
                        format!("blk.{layer}.attn_qkv.bias"),
                        0,
                        vec![bias.len() as u64],
                        bias.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    ));
                }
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
        let mut facts = vec![("general.architecture".into(), 8, wire::string("jais2"))];
        for (name, value) in [
            ("block_count", f.head_dims.len()),
            ("embedding_length", f.hidden),
            ("context_length", 19),
            ("vocab_size", f.vocab),
            ("feed_forward_length", f.feed_forward_width.unwrap()),
            ("attention.head_count", f.query_heads.unwrap()),
        ] {
            facts.push((
                format!("jais2.{name}"),
                4,
                (value as u32).to_le_bytes().to_vec(),
            ));
        }
        if !self.defaults || f.kv_heads != f.query_heads.unwrap() {
            facts.push((
                "jais2.attention.head_count_kv".into(),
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
                    format!("jais2.{name}"),
                    4,
                    (value as u32).to_le_bytes().to_vec(),
                ));
            }
            facts.push((
                "jais2.rope.freq_base".into(),
                6,
                10000f32.to_le_bytes().to_vec(),
            ));
        }
        facts.push((
            "jais2.attention.layer_norm_epsilon".into(),
            6,
            0.00001f32.to_le_bytes().to_vec(),
        ));
        if factor != 1. {
            facts.push(("jais2.rope.scaling.type".into(), 8, wire::string("linear")));
            facts.push((
                "jais2.rope.scaling.factor".into(),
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
    pub fn wrong_adjacent(&self) -> Fixture {
        let mut f = self.canonical.clone();
        f.rotary_split_half = false;
        f
    }
    pub fn rms_not_layer(&self) -> Fixture {
        let mut f = self.canonical.clone();
        f.layer_norm = false;
        f
    }
    pub fn drop_norm_bias(&self) -> Fixture {
        let mut f = self.canonical.clone();
        f.weights.retain(|name, _| !name.ends_with("norm.bias"));
        f
    }
}
