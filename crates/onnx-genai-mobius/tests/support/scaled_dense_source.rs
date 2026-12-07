// Authored original dense coefficients and source scalars; no production frontend is called.
pub struct ScaledDenseSource {
    pub canonical: Fixture,
    pub architecture: &'static str,
    pub label: &'static str,
    pub fused: bool,
    pub tied: bool,
    pub scalars: Vec<(&'static str, f32)>,
    pub raw_logit_divisor: f32,
}
struct ScaledDenseSpec {
    architecture: &'static str,
    label: &'static str,
    hidden: usize,
    kv: usize,
    width: usize,
    ff: usize,
    fused: bool,
    bias: bool,
    tied: bool,
    scalars: Vec<(&'static str, f32)>,
    gains: [f32; 3],
    raw_logit_divisor: f32,
}
impl Fixture {
    fn scaled_set(&mut self, name: String, shape: &[usize], values: Vec<f32>) {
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
impl ScaledDenseSource {
    fn new(spec: ScaledDenseSpec) -> Self {
        let ScaledDenseSpec {
            architecture,
            label,
            hidden,
            kv,
            width,
            ff,
            fused,
            bias,
            tied,
            scalars,
            gains,
            raw_logit_divisor,
        } = spec;
        let heads: usize = 4;
        assert!(heads.is_multiple_of(kv));
        let mut f = Fixture::new(hidden, vec![width, width]);
        f.query_heads = Some(heads);
        f.kv_heads = kv;
        f.feed_forward_width = Some(ff);
        f.rotary_width = Some(width);
        f.embedding_gain = gains[0];
        f.residual_gain = gains[1];
        f.logits_gain = gains[2];
        f.attention_scale = scalars
            .iter()
            .find(|(name, _)| *name == "attention.scale")
            .and_then(|(_, v)| if *v == 0. { None } else { Some(*v) });
        for layer in 0..2 {
            let stem = format!("blk.{layer}");
            for (role, (kind, rows, columns)) in [
                ("attn_q", heads * width, hidden),
                ("attn_k", kv * width, hidden),
                ("attn_v", kv * width, hidden),
                ("attn_output", hidden, heads * width),
                ("ffn_gate", ff, hidden),
                ("ffn_up", ff, hidden),
                ("ffn_down", hidden, ff),
            ]
            .into_iter()
            .enumerate()
            {
                f.scaled_set(
                    format!("{stem}.{kind}.weight"),
                    &[rows, columns],
                    (0..rows * columns)
                        .map(|i| (((i * 17 + role * 13 + layer * 19) % 67) as f32 - 33.) * 0.007)
                        .collect(),
                );
                if bias {
                    f.scaled_set(
                        format!("{stem}.{kind}.bias"),
                        &[rows],
                        (0..rows)
                            .map(|i| ((i * 5 + role * 7 + layer * 11) % 17) as f32 * 0.012 - 0.08)
                            .collect(),
                    );
                }
            }
            assert_ne!(
                f.weights[&format!("{stem}.ffn_gate.weight")],
                f.weights[&format!("{stem}.ffn_up.weight")]
            );
            for kind in ["attn_norm", "ffn_norm"] {
                f.scaled_set(
                    format!("{stem}.{kind}.weight"),
                    &[hidden],
                    (0..hidden)
                        .map(|i| 0.75 + ((i * 7 + layer * 3) % 19) as f32 * 0.03)
                        .collect(),
                );
            }
        }
        f.scaled_set(
            "output_norm.weight".into(),
            &[hidden],
            (0..hidden).map(|i| 6.4 + (i % 11) as f32 * 0.216).collect(),
        );
        if tied {
            f.wire.retain(|tensor| tensor.0 != "output.weight");
            f.weights.insert(
                "output.weight".into(),
                f.weights["token_embd.weight"].clone(),
            );
        }
        Self {
            canonical: f,
            architecture,
            label,
            fused,
            tied,
            scalars,
            raw_logit_divisor,
        }
    }
    pub fn cohorts() -> Vec<Self> {
        vec![
            Self::new(ScaledDenseSpec {
                architecture: "granite",
                label: "granite-default-sentinels",
                hidden: 24,
                kv: 2,
                width: 6,
                ff: 40,
                fused: false,
                bias: false,
                tied: false,
                scalars: vec![("logit_scale", 2.)],
                gains: [1., 1., 0.5],
                raw_logit_divisor: 2.,
            }),
            Self::new(ScaledDenseSpec {
                architecture: "granite",
                label: "granite-explicit-zero-sentinels",
                hidden: 24,
                kv: 2,
                width: 6,
                ff: 40,
                fused: false,
                bias: false,
                tied: false,
                scalars: vec![
                    ("embedding_scale", -0.),
                    ("residual_scale", 0.),
                    ("attention.scale", -0.),
                    ("logit_scale", 2.),
                ],
                gains: [1., 1., 0.5],
                raw_logit_divisor: 2.,
            }),
            Self::new(ScaledDenseSpec {
                architecture: "granite",
                label: "granite-signed-affine-branches",
                hidden: 32,
                kv: 4,
                width: 8,
                ff: 43,
                fused: true,
                bias: true,
                tied: false,
                scalars: vec![
                    ("embedding_scale", -1.25),
                    ("residual_scale", -0.75),
                    ("attention.scale", -0.2),
                    ("logit_scale", -2.),
                ],
                gains: [-1.25, -0.75, -0.5],
                raw_logit_divisor: -2.,
            }),
            Self::new(ScaledDenseSpec {
                architecture: "minicpm",
                label: "minicpm-absent-legacy-defaults",
                hidden: 24,
                kv: 2,
                width: 6,
                ff: 40,
                fused: false,
                bias: false,
                tied: true,
                scalars: vec![],
                gains: [
                    12.,
                    1.4_f32 / 2.0_f32.sqrt(),
                    1.0_f32 / (256.0_f32 / 24.0_f32),
                ],
                raw_logit_divisor: 256.0_f32 / 24.0_f32,
            }),
            Self::new(ScaledDenseSpec {
                architecture: "minicpm",
                label: "minicpm-explicit-modern-divisor",
                hidden: 24,
                kv: 2,
                width: 6,
                ff: 40,
                fused: true,
                bias: false,
                tied: false,
                scalars: vec![
                    ("embedding_scale", 1.5),
                    ("residual_scale", 0.625),
                    ("logit_scale", 1.5),
                ],
                gains: [1.5, 0.625, 1.0_f32 / 1.5_f32],
                raw_logit_divisor: 1.5,
            }),
        ]
    }
    pub fn bytes(&self) -> Vec<u8> {
        self.bytes_extra(&[])
    }
    pub fn bytes_with_tokenizer(&self) -> Vec<u8> {
        self.bytes_extra(&wire::engine_tokenizer_facts(self.canonical.vocab))
    }
    pub fn bytes_extra(&self, extra: &[wire::Fact]) -> Vec<u8> {
        let f = &self.canonical;
        let mut tensors = f.wire.clone();
        if self.fused {
            for layer in 0..f.head_dims.len() {
                let mut values = vec![];
                for kind in ["q", "k", "v"] {
                    let name = format!("blk.{layer}.attn_{kind}.weight");
                    values.extend_from_slice(&f.weights[&name]);
                    tensors.retain(|tensor| tensor.0 != name);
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
        let a = self.architecture;
        let mut facts = vec![("general.architecture".into(), 8, wire::string(a))];
        for (name, value) in [
            ("block_count", f.head_dims.len()),
            ("embedding_length", f.hidden),
            ("context_length", 19),
            ("vocab_size", f.vocab),
            ("feed_forward_length", f.feed_forward_width.unwrap()),
            ("attention.head_count", f.query_heads.unwrap()),
            ("attention.head_count_kv", f.kv_heads),
            ("attention.key_length", f.head_dims[0]),
            ("attention.value_length", f.head_dims[0]),
            ("rope.dimension_count", f.rotary_width.unwrap()),
        ] {
            facts.push((
                format!("{a}.{name}"),
                4,
                (value as u32).to_le_bytes().to_vec(),
            ));
        }
        for (name, value) in [
            ("attention.layer_norm_rms_epsilon", 1e-5_f32),
            ("rope.freq_base", 10000.),
        ] {
            facts.push((format!("{a}.{name}"), 6, value.to_le_bytes().to_vec()));
        }
        for (name, value) in &self.scalars {
            facts.push((format!("{a}.{name}"), 6, value.to_le_bytes().to_vec()));
        }
        facts.extend_from_slice(extra);
        wire::container(&facts, &tensors)
    }
}
