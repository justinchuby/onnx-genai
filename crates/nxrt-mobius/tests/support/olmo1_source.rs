// Authored canonical OLMo1: only the wire concatenates full original QKV banks.
pub struct Olmo1Source {
    pub canonical: Fixture,
    pub defaults: bool,
    pub bias: bool,
    pub tied: bool,
    pub clamp: Option<f32>,
}
impl Fixture {
    fn olmo1_set(&mut self, name: String, shape: &[usize], values: Vec<f32>) {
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
impl Olmo1Source {
    pub fn new(
        hidden: usize,
        kv: usize,
        ff: usize,
        bias: bool,
        tied: bool,
        clamp: Option<f32>,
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
        f.rotary_split_half = false;
        f.layer_norm = true;
        f.non_affine_norm = true;
        f.qkv_clip = clamp.filter(|v| *v > 0.);
        f.rotary_width = Some(width);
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
                f.olmo1_set(name, &[rows, columns], values);
            }
            assert_ne!(
                f.weights[&format!("{stem}.ffn_gate.weight")],
                f.weights[&format!("{stem}.ffn_up.weight")]
            );
            if bias {
                for (kind, rows) in [("q", hidden), ("k", kv * width), ("v", kv * width)] {
                    f.olmo1_set(
                        format!("{stem}.attn_{kind}.bias"),
                        &[rows],
                        (0..rows)
                            .map(|i| ((i * 5 + layer * 11) % 17) as f32 * 0.012 - 0.08)
                            .collect(),
                    );
                }
            }
        }
        // Original non-affine normalization has no source gamma or beta.
        f.wire.retain(|t| !t.0.contains("norm"));
        f.weights.retain(|name, _| !name.contains("norm"));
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
            clamp,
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
        let mut facts = vec![("general.architecture".into(), 8, wire::string("olmo"))];
        for (name, value) in [
            ("block_count", f.head_dims.len()),
            ("embedding_length", f.hidden),
            ("context_length", 19),
            ("vocab_size", f.vocab),
            ("feed_forward_length", f.feed_forward_width.unwrap()),
            ("attention.head_count", f.query_heads.unwrap()),
            ("attention.head_count_kv", f.kv_heads),
        ] {
            if self.defaults && matches!(name, "attention.head_count_kv" | "vocab_size") {
                continue;
            }
            facts.push((
                format!("olmo.{name}"),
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
                    format!("olmo.{name}"),
                    4,
                    (value as u32).to_le_bytes().to_vec(),
                ));
            }
            facts.push((
                "olmo.rope.freq_base".into(),
                6,
                10000f32.to_le_bytes().to_vec(),
            ));
        }
        facts.push((
            "olmo.attention.layer_norm_epsilon".into(),
            6,
            0.00001f32.to_le_bytes().to_vec(),
        ));
        if let Some(bound) = self.clamp {
            facts.push((
                "olmo.attention.clamp_kqv".into(),
                6,
                bound.to_le_bytes().to_vec(),
            ));
        }
        if factor != 1. {
            facts.push(("olmo.rope.scaling.type".into(), 8, wire::string("linear")));
            facts.push((
                "olmo.rope.scaling.factor".into(),
                6,
                factor.to_le_bytes().to_vec(),
            ));
        }
        facts.extend_from_slice(extra);
        wire::container(&facts, &tensors)
    }
    pub fn controls(&self) -> Vec<(&'static str, Fixture)> {
        let mut skip = self.canonical.clone();
        skip.skip_normalization_control = true;
        let mut rms = self.canonical.clone();
        rms.layer_norm = false;
        for layer in 0..rms.head_dims.len() {
            for kind in ["attn_norm", "ffn_norm"] {
                rms.weights
                    .insert(format!("blk.{layer}.{kind}.weight"), vec![1.; rms.hidden]);
            }
        }
        rms.weights
            .insert("output_norm.weight".into(), vec![1.; rms.hidden]);
        rms.non_affine_norm = false;
        let mut pairing = self.canonical.clone();
        pairing.rotary_split_half = true;
        let mut residual = self.canonical.clone();
        residual.missing_ffn_residual_control = true;
        let mut result = vec![
            ("skip_norm", skip),
            ("rms_not_layer", rms),
            ("wrong_split_half", pairing),
            ("missing_ffn_residual", residual),
        ];
        if self.canonical.qkv_clip.is_some() {
            let mut ignored = self.canonical.clone();
            ignored.qkv_clip = None;
            result.push(("ignore_clip", ignored));
            let mut late = self.canonical.clone();
            late.qkv_clip_after_rotary_control = true;
            result.push(("clip_after_rope", late));
        }
        if self.clamp == Some(0.) {
            let mut zero = self.canonical.clone();
            zero.qkv_clip = Some(0.);
            result.push(("zero_clip_not_disabled", zero));
        }
        result
    }
    pub fn cohorts() -> Vec<(Self, bool, f32, &'static str)> {
        vec![
            (
                Self::new(24, 4, 37, false, false, None, true),
                false,
                1.,
                "olmo1-mha-separate-defaults",
            ),
            (
                Self::new(32, 2, 43, true, false, Some(0.25), false),
                true,
                2.,
                "olmo1-gqa-fused-biased-clipped-linear2",
            ),
            (
                Self::new(24, 2, 41, true, true, Some(0.), false),
                false,
                1.,
                "olmo1-gqa-separate-tied-zero-clamp",
            ),
        ]
    }
}
