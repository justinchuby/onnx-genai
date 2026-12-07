// Authored canonical command-r: only the wire concatenates full original QKV banks.
pub struct CommandRSpec {
    pub hidden: usize,
    pub kv: usize,
    pub ff: usize,
    pub layers: usize,
    pub rotary: usize,
    pub bias: bool,
    pub qk_norm: bool,
    pub defaults: bool,
    pub logit_scale: Option<f32>,
}
pub struct CommandRSource {
    pub canonical: Fixture,
    pub defaults: bool,
    pub bias: bool,
    pub logit_scale: Option<f32>,
}
impl Fixture {
    fn command_r_set(&mut self, name: String, shape: &[usize], values: Vec<f32>) {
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
impl CommandRSource {
    pub fn new(spec: CommandRSpec) -> Self {
        let CommandRSpec {
            hidden,
            kv,
            ff,
            layers,
            rotary,
            bias,
            qk_norm,
            defaults,
            logit_scale,
        } = spec;
        let heads = 4;
        let width = hidden / heads;
        assert_eq!(hidden % heads, 0);
        assert!(heads.is_multiple_of(kv));
        let mut f = Fixture::new(hidden, vec![width; layers]);
        f.query_heads = Some(heads);
        f.kv_heads = kv;
        f.feed_forward_width = Some(ff);
        f.rotary_split_half = false;
        f.layer_norm = true;
        f.non_affine_norm = false;
        f.residual_layout = ResidualLayout::ParallelSharedNorm;
        f.qk_layer_norm = qk_norm.then_some(QkLayerNorm::PerHead);
        f.logits_gain = logit_scale.filter(|v| *v != 0.).unwrap_or(1.);
        f.rotary_width = Some(rotary);
        for layer in 0..layers {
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
                f.command_r_set(name, &[rows, columns], values);
            }
            assert_ne!(
                f.weights[&format!("{stem}.ffn_gate.weight")],
                f.weights[&format!("{stem}.ffn_up.weight")]
            );
            if bias {
                for (kind, rows) in [("q", hidden), ("k", kv * width), ("v", kv * width)] {
                    f.command_r_set(
                        format!("{stem}.attn_{kind}.bias"),
                        &[rows],
                        (0..rows)
                            .map(|i| ((i * 5 + layer * 11) % 17) as f32 * 0.012 - 0.08)
                            .collect(),
                    );
                }
            }
        }
        f.wire.retain(|t| !t.0.contains("ffn_norm"));
        f.weights.retain(|name, _| !name.contains("ffn_norm"));
        for layer in 0..layers {
            f.command_r_set(
                format!("blk.{layer}.attn_norm.weight"),
                &[hidden],
                (0..hidden)
                    .map(|i| 0.65 + ((i * 7 + layer * 3) % 23) as f32 * 0.027)
                    .collect(),
            );
            if qk_norm {
                for (kind, heads) in [("q", 4), ("k", kv)] {
                    f.command_r_set(
                        format!("blk.{layer}.attn_{kind}_norm.weight"),
                        &[heads, width],
                        (0..heads * width)
                            .map(|i| 0.45 + ((i * 11 + layer * 7) % 29) as f32 * 0.047)
                            .collect(),
                    );
                }
            }
        }
        f.command_r_set(
            "output_norm.weight".into(),
            &[hidden],
            (0..hidden).map(|i| 0.8 + (i % 11) as f32 * 0.061).collect(),
        );
        f.wire.retain(|tensor| tensor.0 != "output.weight");
        // Scalar-only alias, never an emitted fabricated source parameter.
        f.weights.insert(
            "output.weight".into(),
            f.weights["token_embd.weight"].clone(),
        );
        Self {
            canonical: f,
            defaults,
            bias,
            logit_scale,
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
        self.encode(fused, factor, extra, &[])
    }
    pub fn bytes_with_extra_tensor_for_refusal(
        &self,
        fused: bool,
        factor: f32,
        tensor: wire::Tensor,
    ) -> Vec<u8> {
        self.encode(fused, factor, &[], &[tensor])
    }
    fn encode(
        &self,
        fused: bool,
        factor: f32,
        extra: &[wire::Fact],
        extra_tensors: &[wire::Tensor],
    ) -> Vec<u8> {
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
        let mut facts = vec![("general.architecture".into(), 8, wire::string("command-r"))];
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
                format!("command-r.{name}"),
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
                    format!("command-r.{name}"),
                    4,
                    (value as u32).to_le_bytes().to_vec(),
                ));
            }
            facts.push((
                "command-r.rope.freq_base".into(),
                6,
                10000f32.to_le_bytes().to_vec(),
            ));
        }
        facts.push((
            "command-r.attention.layer_norm_epsilon".into(),
            6,
            0.00001f32.to_le_bytes().to_vec(),
        ));
        if let Some(value) = self.logit_scale {
            facts.push((
                "command-r.logit_scale".into(),
                6,
                value.to_le_bytes().to_vec(),
            ));
        }
        if factor == 1. {
            facts.push((
                "command-r.rope.scaling.type".into(),
                8,
                wire::string("none"),
            ));
        }
        if factor != 1. {
            facts.push((
                "command-r.rope.scaling.type".into(),
                8,
                wire::string("linear"),
            ));
            facts.push((
                "command-r.rope.scaling.factor".into(),
                6,
                factor.to_le_bytes().to_vec(),
            ));
        }
        facts.extend_from_slice(extra);
        tensors.extend_from_slice(extra_tensors);
        wire::container(&facts, &tensors)
    }
    pub fn controls(&self, factor: f32) -> Vec<(&'static str, Fixture, f32)> {
        let mut sequential = self.canonical.clone();
        sequential.residual_layout = ResidualLayout::SequentialSharedNorm;
        let mut rms = self.canonical.clone();
        rms.layer_norm = false;
        let mut gamma = self.canonical.clone();
        for layer in 0..gamma.head_dims.len() {
            gamma.weights.insert(
                format!("blk.{layer}.attn_norm.weight"),
                vec![1.; gamma.hidden],
            );
        }
        gamma
            .weights
            .insert("output_norm.weight".into(), vec![1.; gamma.hidden]);
        let mut out = vec![
            ("sequential_ffn_input", sequential),
            ("rms_not_layer", rms),
            ("drop_hidden_gamma", gamma),
        ];
        if self.canonical.head_dims[0] > 2 {
            let mut wrong = self.canonical.clone();
            wrong.rotary_split_half = true;
            out.push(("wrong_split_half", wrong));
        }
        if self.canonical.rotary_width != Some(self.canonical.head_dims[0]) {
            let mut full = self.canonical.clone();
            full.rotary_width = Some(full.head_dims[0]);
            out.push(("full_rotary", full));
            let mut bias = self.canonical.clone();
            bias.weights.retain(|name, _| !name.ends_with(".bias"));
            out.push(("dropped_qkv_bias", bias));
        }
        if self.canonical.qk_layer_norm.is_some() {
            let mut flat = self.canonical.clone();
            flat.qk_layer_norm = Some(QkLayerNorm::Flattened);
            out.push(("flattened_qk_norm", flat));
            let mut shared = self.canonical.clone();
            shared.qk_layer_norm = Some(QkLayerNorm::SharedHeadScale);
            out.push(("shared_head_gamma", shared));
            let mut dropped = self.canonical.clone();
            for layer in 0..dropped.head_dims.len() {
                for kind in ["q", "k"] {
                    let name = format!("blk.{layer}.attn_{kind}_norm.weight");
                    dropped.weights.get_mut(&name).unwrap().fill(1.);
                }
            }
            out.push(("drop_qk_gamma", dropped));
        }
        let mut gain = self.canonical.clone();
        if self.logit_scale == Some(0.) {
            gain.logits_gain = 0.;
            out.push(("zero_scale_not_identity", gain));
        } else {
            gain.logits_gain = 1.;
            out.push(("ignore_logit_scale", gain));
        }
        let mut out = out
            .into_iter()
            .map(|(name, f)| (name, f, factor))
            .collect::<Vec<_>>();
        if factor != 1. {
            out.push(("ignore_frequency", self.canonical.clone(), 1.));
        }
        out
    }
    pub fn original_cohorts() -> Vec<(Self, bool, f32, &'static str)> {
        vec![
            (
                Self::new(CommandRSpec {
                    hidden: 24,
                    kv: 4,
                    ff: 37,
                    layers: 2,
                    rotary: 6,
                    bias: false,
                    qk_norm: false,
                    defaults: true,
                    logit_scale: Some(0.),
                }),
                false,
                1.,
                "command-r-mha-shared-zero-scale",
            ),
            (
                Self::new(CommandRSpec {
                    hidden: 32,
                    kv: 2,
                    ff: 43,
                    layers: 2,
                    rotary: 4,
                    bias: true,
                    qk_norm: false,
                    defaults: false,
                    logit_scale: Some(-0.625),
                }),
                true,
                2.,
                "command-r-gqa-fused-biased-signed-scale",
            ),
            (
                Self::new(CommandRSpec {
                    hidden: 8,
                    kv: 2,
                    ff: 17,
                    layers: 64,
                    rotary: 2,
                    bias: true,
                    qk_norm: true,
                    defaults: false,
                    logit_scale: Some(1.5),
                }),
                false,
                1.,
                "command-r-qknorm64-tied-positive-scale",
            ),
        ]
    }
    pub fn cohorts() -> Vec<(Self, bool, f32, &'static str)> {
        Self::original_cohorts()
            .into_iter()
            .map(|(mut source, fused, factor, label)| {
                if source.canonical.qk_layer_norm.is_some() {
                    condition_two_feature_qk_biases(&mut source.canonical).unwrap_or_else(
                        |error| panic!("author conditioned command-r source {label}: {error}"),
                    );
                    (
                        source,
                        fused,
                        factor,
                        "command-r-qknorm64-conditioned-tied-positive-scale",
                    )
                } else {
                    (source, fused, factor, label)
                }
            })
            .collect()
    }
}
