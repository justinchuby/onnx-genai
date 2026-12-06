// Authored canonical Phi3 source. Host scalar ingredients never become fake
// source bindings: the wire has only full original QKV and gate|up matrices.
pub type Phi3Fact = (String, u32, Vec<u8>);
pub type Phi3Tensor = (String, u32, Vec<u64>, Vec<u8>);
pub fn phi3_string(value: &str) -> Vec<u8> {
    wire::string(value)
}
pub fn phi3_container(facts: &[Phi3Fact], tensors: &[Phi3Tensor]) -> Vec<u8> {
    wire::container(facts, tensors)
}
#[derive(Clone, Copy, Default)]
pub enum Phi3Wrong {
    #[default]
    None,
    OtherBank,
    PositionClock,
    OmitAmplitude,
    SwapGateUp,
    AdjacentPairs,
}
pub struct Phi3Source {
    pub scalar: Fixture,
    pub rotary: usize,
    pub kv: usize,
    pub factors: Option<(Vec<f32>, Vec<f32>)>,
    pub amplitude: f32,
    pub tied: bool,
    pub explicit_longrope: bool,
}
impl Phi3Source {
    pub fn partial() -> Self {
        Self::new(4, 2, false, true, false)
    }
    pub fn full() -> Self {
        Self::new(6, 4, false, true, true)
    }
    pub fn ordinary() -> Self {
        Self::new(4, 2, true, false, false)
    }
    fn new(rotary: usize, kv: usize, tied: bool, banks: bool, explicit_longrope: bool) -> Self {
        let mut f = Fixture::new(24, vec![6, 6]);
        f.query_heads = Some(4);
        f.kv_heads = kv;
        f.rotary_width = Some(rotary);
        f.rotary_split_half = true;
        f.feed_forward_width = Some(40);
        for layer in 0..2 {
            for (role, rows, columns) in [
                ("attn_k", kv * 6, 24),
                ("attn_v", kv * 6, 24),
                ("ffn_gate", 40, 24),
                ("ffn_up", 40, 24),
                ("ffn_down", 24, 40),
            ] {
                let name = format!("blk.{layer}.{role}.weight");
                let seed = name
                    .bytes()
                    .enumerate()
                    .map(|(i, b)| (i + 1) * usize::from(b))
                    .sum::<usize>();
                let values = (0..rows * columns)
                    .map(|i| ((i * 17 + seed * 7) % 61) as f32 / 90. - 1. / 3.)
                    .collect::<Vec<_>>();
                f.weights.insert(name.clone(), values.clone());
                f.wire.retain(|tensor| tensor.0 != name);
                f.wire.push((
                    name,
                    0,
                    vec![rows as u64, columns as u64],
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ));
            }
            for role in ["attn_norm", "ffn_norm"] {
                let name = format!("blk.{layer}.{role}.weight");
                let values = (0..24)
                    .map(|i| 0.65 + ((i * 7 + layer * 3) % 13) as f32 * 0.07)
                    .collect::<Vec<_>>();
                f.weights.insert(name.clone(), values.clone());
                let tensor = f.wire.iter_mut().find(|tensor| tensor.0 == name).unwrap();
                tensor.3 = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            }
        }
        if tied {
            // Reference-only host projection; no output.weight is serialized.
            let embedding = f.weights["token_embd.weight"].clone();
            f.weights.insert("output.weight".into(), embedding);
        }
        let factors = banks.then(|| {
            (
                [1.25, 2.5, 4.25][..rotary / 2].to_vec(),
                [3.25, 6.5, 9.25][..rotary / 2].to_vec(),
            )
        });
        Self {
            scalar: f,
            rotary,
            kv,
            factors,
            amplitude: if banks {
                (1. + (19f64 / 8.).ln() / 8f64.ln()).sqrt() as f32
            } else {
                1.
            },
            tied,
            explicit_longrope,
        }
    }
    pub fn selected_bank(&self, cap: usize) -> Option<&'static str> {
        self.factors
            .as_ref()
            .map(|_| if cap.min(19) > 8 { "long" } else { "short" })
    }
    pub fn inactive_sources(&self, cap: usize, embeds: bool) -> Vec<String> {
        let mut names = Vec::new();
        if let Some(selected) = self.selected_bank(cap) {
            names.push(format!(
                "rope_factors_{}.weight",
                if selected == "short" { "long" } else { "short" }
            ));
        }
        if embeds && !self.tied {
            names.push("token_embd.weight".into());
        }
        names
    }
    pub fn facts(&self) -> Vec<Phi3Fact> {
        let mut facts = vec![("general.architecture".into(), 8, wire::string("phi3"))];
        for (name, value) in [
            ("block_count", 2),
            ("embedding_length", 24),
            ("context_length", 19),
            ("vocab_size", 7),
            ("feed_forward_length", 40),
            ("attention.head_count", 4),
            ("attention.head_count_kv", self.kv),
            ("rope.dimension_count", self.rotary),
            ("rope.scaling.original_context_length", 8),
        ] {
            facts.push((
                format!("phi3.{name}"),
                4,
                (value as u32).to_le_bytes().to_vec(),
            ));
        }
        for (name, value) in [
            ("attention.layer_norm_rms_epsilon", 0.00001f32),
            ("rope.freq_base", 10000.),
            ("rope.scaling.attn_factor", self.amplitude),
        ] {
            facts.push((format!("phi3.{name}"), 6, value.to_le_bytes().to_vec()));
        }
        if self.explicit_longrope {
            facts.push(("phi3.rope.scaling.type".into(), 8, wire::string("longrope")));
        }
        facts
    }
    pub fn tensors(&self) -> Vec<Phi3Tensor> {
        let mut tensors = self.scalar.wire.clone();
        if self.tied {
            tensors.retain(|tensor| tensor.0 != "output.weight");
        }
        for layer in 0..2 {
            for (target, roles) in [
                ("attn_qkv", ["attn_q", "attn_k", "attn_v"].as_slice()),
                ("ffn_up", ["ffn_gate", "ffn_up"].as_slice()),
            ] {
                let mut values = Vec::new();
                for role in roles {
                    let name = format!("blk.{layer}.{role}.weight");
                    values.extend_from_slice(&self.scalar.weights[&name]);
                    tensors.retain(|tensor| tensor.0 != name);
                }
                let rows = values.len() / 24;
                tensors.push((
                    format!("blk.{layer}.{target}.weight"),
                    0,
                    vec![rows as u64, 24],
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ));
            }
        }
        if let Some((short, long)) = &self.factors {
            for (name, values) in [("short", short), ("long", long)] {
                tensors.push((
                    format!("rope_factors_{name}.weight"),
                    0,
                    vec![values.len() as u64],
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ));
            }
        }
        tensors
    }
    pub fn bytes(&self) -> Vec<u8> {
        wire::container(&self.facts(), &self.tensors())
    }
    pub fn bytes_with_tokenizer(&self) -> Vec<u8> {
        let mut facts = self.facts();
        facts.extend(wire::engine_tokenizer_facts(7));
        wire::container(&facts, &self.tensors())
    }
    pub fn expected(
        &self,
        ids: &[usize],
        positions: &[i64],
        cap: usize,
        wrong: Phi3Wrong,
    ) -> BTreeMap<String, Vec<f32>> {
        let mut f = self.scalar.clone();
        f.rotary_cos_sin_scale = self.amplitude;
        if let Some((short, long)) = &self.factors {
            let mut use_long = cap.min(19) > 8;
            if matches!(wrong, Phi3Wrong::OtherBank) {
                use_long = !use_long;
            }
            if matches!(wrong, Phi3Wrong::PositionClock) {
                use_long = positions.iter().copied().max().unwrap_or(0) + 1 > 8;
            }
            f.rotary_frequency_factors = Some(if use_long {
                long.clone()
            } else {
                short.clone()
            });
        }
        if matches!(wrong, Phi3Wrong::OmitAmplitude) {
            f.rotary_cos_sin_scale = 1.;
        }
        if matches!(wrong, Phi3Wrong::AdjacentPairs) {
            f.rotary_split_half = false;
        }
        if matches!(wrong, Phi3Wrong::SwapGateUp) {
            for layer in 0..2 {
                let gate = format!("blk.{layer}.ffn_gate.weight");
                let up = format!("blk.{layer}.ffn_up.weight");
                let g = f.weights[&gate].clone();
                let u = f.weights[&up].clone();
                f.weights.insert(gate, u);
                f.weights.insert(up, g);
            }
        }
        f.reference_positions(ids, positions, 1., 1)
    }
}
