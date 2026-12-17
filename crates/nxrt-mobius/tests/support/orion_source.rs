// Authored original Orion coefficients. No converter permutation or parameter copies in production.
pub struct OrionSource {
    pub canonical: Fixture,
    pub query_heads: usize,
    pub bias: bool,
    pub defaults: bool,
}
impl Fixture {
    fn orion_set(&mut self, name: String, shape: &[usize], values: Vec<f32>) {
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
impl OrionSource {
    pub fn new(kv: usize, ff: usize, bias: bool, defaults: bool) -> Self {
        let (hidden, heads, width) = (24, 4, 6);
        let mut f = Fixture::new(hidden, vec![width, width]);
        f.query_heads = Some(heads);
        f.kv_heads = kv;
        f.feed_forward_width = Some(ff);
        f.layer_norm = true;
        f.rotary_split_half = true;
        for layer in 0..2 {
            let stem = format!("blk.{layer}");
            for (kind, rows, columns) in [
                ("attn_k", kv * width, hidden),
                ("attn_v", kv * width, hidden),
                ("ffn_gate", ff, hidden),
                ("ffn_up", ff, hidden),
                ("ffn_down", hidden, ff),
            ] {
                let name = format!("{stem}.{kind}.weight");
                f.weights.remove(&name);
                f.wire.retain(|tensor| tensor.0 != name);
                f.add(name, &[rows, columns], false);
            }
            for kind in ["attn_norm", "ffn_norm"] {
                let name = format!("{stem}.{kind}.weight");
                let values = (0..hidden)
                    .map(|i| 0.75 + ((i * 7 + layer * 3) % 19) as f32 * 0.03)
                    .collect();
                f.orion_set(name, &[hidden], values);
            }
            for role in ["attn_norm", "ffn_norm"] {
                let values = (0..hidden)
                    .map(|i| ((i * 5 + layer * 7) % 23) as f32 * 0.009 - 0.08)
                    .collect();
                f.orion_set(format!("{stem}.{role}.bias"), &[hidden], values);
            }
            if bias {
                for (kind, nh) in [("q", heads), ("k", kv), ("v", kv)] {
                    let values = (0..nh * width)
                        .map(|i| ((i * 5 + layer * 11) % 17) as f32 * 0.012 - 0.08)
                        .collect();
                    f.orion_set(format!("{stem}.attn_{kind}.bias"), &[nh * width], values);
                }
            }
        }
        f.orion_set(
            "output_norm.weight".into(),
            &[hidden],
            (0..hidden).map(|i| 0.8 + (i % 11) as f32 * 0.027).collect(),
        );
        f.orion_set(
            "output_norm.bias".into(),
            &[hidden],
            (0..hidden)
                .map(|i| (i % 13) as f32 * 0.013 - 0.07)
                .collect(),
        );
        Self {
            canonical: f,
            query_heads: heads,
            bias,
            defaults,
        }
    }
    pub fn bytes(&self, fused: bool, factor: f32) -> Vec<u8> {
        self.bytes_extra(fused, factor, &[])
    }
    /// Explicit authored seven-token Engine fixture; default source bytes are unchanged.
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
                        tensors.retain(|tensor| tensor.0 != name);
                    }
                    let rows = (self.query_heads + 2 * f.kv_heads) * f.head_dims[layer];
                    let shape = if suffix == "weight" {
                        vec![rows as u64, f.hidden as u64]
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
        }
        let mut facts = vec![("general.architecture".into(), 8, wire::string("orion"))];
        for (name, value) in [
            ("block_count", f.head_dims.len()),
            ("embedding_length", f.hidden),
            ("context_length", 19),
            ("vocab_size", f.vocab),
            ("feed_forward_length", f.feed_forward_width.unwrap()),
            ("attention.head_count", self.query_heads),
        ] {
            facts.push((
                format!("orion.{name}"),
                4,
                (value as u32).to_le_bytes().to_vec(),
            ));
        }
        facts.push((
            "orion.tensor_data_layout".into(),
            8,
            wire::string("Meta AI original pth"),
        ));
        if !self.defaults {
            for (name, value) in [
                ("attention.head_count_kv", f.kv_heads),
                ("attention.key_length", f.head_dims[0]),
                ("attention.value_length", f.head_dims[0]),
                ("rope.dimension_count", f.head_dims[0]),
            ] {
                facts.push((
                    format!("orion.{name}"),
                    4,
                    (value as u32).to_le_bytes().to_vec(),
                ));
            }
        }
        facts.push((
            "orion.attention.layer_norm_epsilon".into(),
            6,
            0.00001f32.to_le_bytes().to_vec(),
        ));
        if !self.defaults {
            facts.push((
                "orion.rope.freq_base".into(),
                6,
                10000f32.to_le_bytes().to_vec(),
            ));
        }
        if factor != 1. {
            facts.push(("orion.rope.scaling.type".into(), 8, wire::string("linear")));
            facts.push((
                "orion.rope.scaling.factor".into(),
                6,
                factor.to_le_bytes().to_vec(),
            ));
        }
        facts.extend_from_slice(extra);
        wire::container(&facts, &tensors)
    }
    pub fn rms_not_layer(&self) -> Fixture {
        let mut wrong = self.canonical.clone();
        wrong.layer_norm = false;
        wrong
    }
    pub fn drop_norm_bias(&self) -> Fixture {
        let mut wrong = self.canonical.clone();
        wrong
            .weights
            .retain(|name, _| !(name.ends_with("norm.bias")));
        wrong
    }
    pub fn wrong_adjacent(&self) -> Fixture {
        let mut wrong = self.canonical.clone();
        wrong.rotary_split_half = false;
        wrong
    }
}
