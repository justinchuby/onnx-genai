// Authored original MPT; independent scalar owns actual positions and I32 history.
#[derive(Clone, Copy)]
pub struct MptSpec {
    pub hidden: usize,
    pub heads: usize,
    pub kv: usize,
    pub ff: usize,
    pub tied: bool,
    pub learned: bool,
    pub qkv_bias: bool,
    pub other_bias: bool,
    pub norm_bias: bool,
    pub max_bias: Option<f32>,
    pub clamp: Option<f32>,
    pub defaults: bool,
}
#[derive(Clone)]
pub struct MptSource {
    pub spec: MptSpec,
    pub label: &'static str,
    pub weights: std::collections::BTreeMap<String, Vec<f32>>,
    pub wire: Vec<wire::Tensor>,
}
pub struct MptExpected {
    pub floats: std::collections::BTreeMap<String, Vec<f32>>,
    pub history: Vec<i32>,
}
impl MptSource {
    fn set(&mut self, name: String, shape: &[usize], values: Vec<f32>) {
        assert_eq!(values.len(), shape.iter().product::<usize>());
        self.weights.insert(name.clone(), values.clone());
        self.wire.retain(|t| t.0 != name);
        self.wire.push((
            name,
            0,
            shape.iter().map(|n| *n as u64).collect(),
            values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ));
    }
    pub fn new(spec: MptSpec, label: &'static str) -> Self {
        let h = spec.hidden;
        let d = h / spec.heads;
        assert_eq!(h % spec.heads, 0);
        assert!(spec.heads.is_multiple_of(spec.kv));
        let mut s = Self {
            spec,
            label,
            weights: std::collections::BTreeMap::new(),
            wire: Vec::new(),
        };
        s.set(
            "token_embd.weight".into(),
            &[7, h],
            (0..7 * h)
                .map(|i| ((i * 13 + 7) % 61) as f32 * 0.012 - 0.36)
                .collect(),
        );
        if !spec.tied {
            s.set(
                "output.weight".into(),
                &[7, h],
                (0..7 * h)
                    .map(|i| ((i * 19 + 11) % 67) as f32 * 0.011 - 0.35)
                    .collect(),
            );
        }
        if spec.learned {
            s.set(
                "position_embd.weight".into(),
                &[19, h],
                (0..19 * h)
                    .map(|i| ((i * 11 + i / h * 17) % 71) as f32 * 0.019 - 0.65)
                    .collect(),
            );
        }
        for layer in 0..2 {
            for (seed, (role, rows, cols)) in [
                ("attn_qkv", h + 2 * spec.kv * d, h),
                ("attn_output", h, h),
                ("ffn_up", spec.ff, h),
                ("ffn_down", h, spec.ff),
            ]
            .into_iter()
            .enumerate()
            {
                s.set(
                    format!("blk.{layer}.{role}.weight"),
                    &[rows, cols],
                    (0..rows * cols)
                        .map(|i| (((i * 17 + seed * 13 + layer * 19) % 67) as f32 - 33.) * 0.007)
                        .collect(),
                );
                if (role == "attn_qkv" && spec.qkv_bias) || (role != "attn_qkv" && spec.other_bias)
                {
                    s.set(
                        format!("blk.{layer}.{role}.bias"),
                        &[rows],
                        (0..rows)
                            .map(|i| ((i * 5 + seed * 7 + layer * 11) % 17) as f32 * 0.017 - 0.11)
                            .collect(),
                    );
                }
            }
            for (seed, role) in ["attn_norm", "ffn_norm"].into_iter().enumerate() {
                s.set(
                    format!("blk.{layer}.{role}.weight"),
                    &[h],
                    (0..h)
                        .map(|i| 0.75 + ((i * 7 + seed * 3 + layer * 11) % 19) as f32 * 0.03)
                        .collect(),
                );
                if spec.norm_bias {
                    s.set(
                        format!("blk.{layer}.{role}.bias"),
                        &[h],
                        (0..h)
                            .map(|i| ((i * 5 + seed * 7 + layer * 11) % 17) as f32 * 0.021 - 0.13)
                            .collect(),
                    );
                }
            }
        }
        s.set(
            "output_norm.weight".into(),
            &[h],
            (0..h).map(|i| 0.8 + (i % 11) as f32 * 0.027).collect(),
        );
        if spec.norm_bias {
            s.set(
                "output_norm.bias".into(),
                &[h],
                (0..h)
                    .map(|i| ((i * 3) % 13) as f32 * 0.017 - 0.09)
                    .collect(),
            );
        }
        s
    }
    pub fn cohorts() -> Vec<Self> {
        vec![
            Self::new(
                MptSpec {
                    hidden: 24,
                    heads: 4,
                    kv: 4,
                    ff: 37,
                    tied: true,
                    learned: false,
                    qkv_bias: false,
                    other_bias: false,
                    norm_bias: false,
                    max_bias: Some(0.),
                    clamp: None,
                    defaults: true,
                },
                "mpt-mha-position-order-no-alibi-tied",
            ),
            Self::new(
                MptSpec {
                    hidden: 24,
                    heads: 3,
                    kv: 1,
                    ff: 43,
                    tied: false,
                    learned: false,
                    qkv_bias: true,
                    other_bias: true,
                    norm_bias: true,
                    max_bias: Some(8.),
                    clamp: Some(0.25),
                    defaults: false,
                },
                "mpt-gqa-three-head-alibi-biased-clipped",
            ),
            Self::new(
                MptSpec {
                    hidden: 32,
                    heads: 4,
                    kv: 2,
                    ff: 41,
                    tied: true,
                    learned: true,
                    qkv_bias: true,
                    other_bias: false,
                    norm_bias: false,
                    max_bias: Some(4.),
                    clamp: Some(0.),
                    defaults: false,
                },
                "mpt-gqa-learned-alibi-tied-zero-clip",
            ),
        ]
    }
    pub fn bytes(&self) -> Vec<u8> {
        self.bytes_extra(&[])
    }
    pub fn bytes_with_tokenizer(&self) -> Vec<u8> {
        self.bytes_extra(&wire::engine_tokenizer_facts(7))
    }
    pub fn bytes_extra(&self, extra: &[wire::Fact]) -> Vec<u8> {
        let s = self.spec;
        let mut facts = vec![("general.architecture".into(), 8, wire::string("mpt"))];
        for (key, value) in [
            ("block_count", 2),
            ("embedding_length", s.hidden),
            ("context_length", 19),
            ("feed_forward_length", s.ff),
            ("attention.head_count", s.heads),
        ] {
            facts.push((
                format!("mpt.{key}"),
                4,
                (value as u32).to_le_bytes().to_vec(),
            ));
        }
        if !s.defaults {
            for (key, value) in [
                ("vocab_size", 7),
                ("attention.head_count_kv", s.kv),
                ("attention.key_length", s.hidden / s.heads),
                ("attention.value_length", s.hidden / s.heads),
            ] {
                facts.push((
                    format!("mpt.{key}"),
                    4,
                    (value as u32).to_le_bytes().to_vec(),
                ));
            }
        }
        facts.push((
            "mpt.attention.layer_norm_epsilon".into(),
            6,
            0.00001f32.to_le_bytes().to_vec(),
        ));
        for (key, value) in [
            ("attention.max_alibi_bias", s.max_bias),
            ("attention.clamp_kqv", s.clamp),
        ] {
            if let Some(value) = value {
                facts.push((format!("mpt.{key}"), 6, value.to_le_bytes().to_vec()));
            }
        }
        for fact in extra {
            facts.retain(|f| f.0 != fact.0);
            facts.push(fact.clone());
        }
        wire::container(&facts, &self.wire)
    }
    pub fn controls(&self) -> Vec<&'static str> {
        let mut out = vec!["rms_not_layer"];
        if self.spec.norm_bias {
            out.push("drop_norm_bias");
        }
        if self.spec.qkv_bias || self.spec.other_bias {
            out.push("drop_projection_bias");
        }
        if self.spec.max_bias.is_some_and(|b| b > 0.) {
            out.extend(["drop_alibi", "shared_slope", "reverse_slopes"]);
        }
        if self.spec.clamp.is_some_and(|c| c > 0.) {
            out.push("drop_clip");
        }
        if self.spec.learned {
            out.push("drop_learned_positions");
        }
        out
    }
    fn norm(&self, x: &[f32], stem: &str, control: Option<&str>) -> Vec<f32> {
        let mean = if control == Some("rms_not_layer") {
            0.
        } else {
            x.iter().sum::<f32>() / x.len() as f32
        };
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / x.len() as f32;
        let gamma = &self.weights[&format!("{stem}.weight")];
        let beta = self.weights.get(&format!("{stem}.bias"));
        x.iter()
            .enumerate()
            .map(|(i, v)| {
                let y = (v - mean) / (var + 0.00001).sqrt() * gamma[i];
                if control != Some("drop_norm_bias") {
                    y + beta.map_or(0., |b| b[i])
                } else {
                    y
                }
            })
            .collect()
    }
    fn linear(&self, x: &[f32], stem: &str, rows: usize, control: Option<&str>) -> Vec<f32> {
        let w = &self.weights[&format!("{stem}.weight")];
        let bias = self.weights.get(&format!("{stem}.bias"));
        (0..rows)
            .map(|row| {
                x.iter()
                    .enumerate()
                    .map(|(col, v)| v * w[row * x.len() + col])
                    .sum::<f32>()
                    + if control == Some("drop_projection_bias") {
                        0.
                    } else {
                        bias.map_or(0., |b| b[row])
                    }
            })
            .collect()
    }
    pub fn reference_positions(
        &self,
        ids: &[i64],
        positions: &[i32],
        control: Option<&str>,
    ) -> MptExpected {
        assert_eq!(ids.len(), positions.len());
        assert!(!ids.is_empty());
        assert!(control.is_none_or(|c| self.controls().contains(&c)));
        let s = self.spec;
        let h = s.hidden;
        let d = h / s.heads;
        let n = ids.len();
        let kw = s.kv * d;
        let mut xs = ids
            .iter()
            .zip(positions)
            .map(|(&id, &position)| {
                let mut x = self.weights["token_embd.weight"]
                    [id as usize * h..(id as usize + 1) * h]
                    .to_vec();
                if s.learned && control != Some("drop_learned_positions") {
                    assert!((0..19).contains(&position));
                    for (i, v) in x.iter_mut().enumerate() {
                        *v += self.weights["position_embd.weight"][position as usize * h + i];
                    }
                }
                x
            })
            .collect::<Vec<_>>();
        let mut slopes = vec![0.; s.heads];
        if let Some(max) = s.max_bias.filter(|b| *b > 0.)
            && control != Some("drop_alibi")
        {
            let p = 1usize << s.heads.ilog2();
            for (head, slope) in slopes.iter_mut().enumerate() {
                let exponent = if head < p {
                    (head + 1) as f32 / p as f32
                } else {
                    (2 * (head - p) + 1) as f32 / (2 * p) as f32
                };
                *slope = 2f32.powf(-max * exponent);
            }
        }
        if control == Some("shared_slope") {
            let first = slopes[0];
            slopes.fill(first);
        }
        if control == Some("reverse_slopes") {
            slopes.reverse();
        }
        let mut outputs = std::collections::BTreeMap::new();
        for layer in 0..2 {
            let stem = format!("blk.{layer}");
            let mut queries = Vec::new();
            let mut keys = Vec::new();
            let mut values = Vec::new();
            for x in &xs {
                let norm = self.norm(x, &format!("{stem}.attn_norm"), control);
                let mut qkv = self.linear(&norm, &format!("{stem}.attn_qkv"), h + 2 * kw, control);
                if let Some(clip) = s.clamp.filter(|c| *c > 0.)
                    && control != Some("drop_clip")
                {
                    for v in &mut qkv {
                        *v = v.clamp(-clip, clip);
                    }
                }
                queries.push(qkv[..h].to_vec());
                keys.push(qkv[h..h + kw].to_vec());
                values.push(qkv[h + kw..].to_vec());
            }
            for (kind, bank) in [("key", &keys), ("value", &values)] {
                outputs.insert(
                    format!("present.{layer}.{kind}"),
                    (0..s.kv)
                        .flat_map(|head| {
                            (0..n).flat_map(move |t| {
                                bank[t][head * d..(head + 1) * d].iter().copied()
                            })
                        })
                        .collect(),
                );
            }
            let mut next = Vec::new();
            for t in 0..n {
                let mut attended = vec![0.; h];
                for (head, &slope) in slopes.iter().enumerate() {
                    let kh = head / (s.heads / s.kv);
                    let mut scores = (0..n)
                        .map(|k| {
                            if positions[k] > positions[t] {
                                f32::NEG_INFINITY
                            } else {
                                let dot = (0..d)
                                    .map(|i| queries[t][head * d + i] * keys[k][kh * d + i])
                                    .sum::<f32>();
                                let distance = (i64::from(positions[k]) - i64::from(positions[t]))
                                    .abs() as f32;
                                dot / (d as f32).sqrt() - slope * distance
                            }
                        })
                        .collect::<Vec<_>>();
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    for v in &mut scores {
                        *v = (*v - max).exp();
                    }
                    let sum = scores.iter().sum::<f32>();
                    for v in &mut scores {
                        *v /= sum;
                    }
                    for k in 0..n {
                        for i in 0..d {
                            attended[head * d + i] += scores[k] * values[k][kh * d + i];
                        }
                    }
                }
                let attention = self.linear(&attended, &format!("{stem}.attn_output"), h, control);
                let residual = xs[t]
                    .iter()
                    .zip(attention)
                    .map(|(x, a)| x + a)
                    .collect::<Vec<_>>();
                let up = self.linear(
                    &self.norm(&residual, &format!("{stem}.ffn_norm"), control),
                    &format!("{stem}.ffn_up"),
                    s.ff,
                    control,
                );
                let gelu = up
                    .into_iter()
                    .map(|v| {
                        0.5 * v
                            * (1.
                                + (std::f32::consts::FRAC_2_PI.sqrt()
                                    * v
                                    * (1. + 0.044715 * v * v))
                                    .tanh())
                    })
                    .collect::<Vec<_>>();
                let down = self.linear(&gelu, &format!("{stem}.ffn_down"), h, control);
                next.push(residual.into_iter().zip(down).map(|(r, f)| r + f).collect());
            }
            xs = next;
        }
        let hidden = xs
            .iter()
            .map(|x| self.norm(x, "output_norm", control))
            .collect::<Vec<_>>();
        let head = if s.tied { "token_embd" } else { "output" };
        outputs.insert(
            "logits".into(),
            hidden
                .iter()
                .flat_map(|x| self.linear(x, head, 7, control))
                .collect(),
        );
        outputs.insert(
            "last_hidden_state".into(),
            hidden.into_iter().flatten().collect(),
        );
        MptExpected {
            floats: outputs,
            history: positions.to_vec(),
        }
    }
}
