// Authored original learned-position StarCoder source; independent scalar uses
// the actual fused rows, not a split/repacked production coefficient source.
pub struct StarcoderSource {
    pub canonical: Fixture,
    pub tied: bool,
    pub explicit: bool,
    pub label: &'static str,
}
impl Fixture {
    fn starcoder_set(&mut self, name: String, shape: &[usize], values: Vec<f32>) {
        assert_eq!(values.len(), shape.iter().product::<usize>());
        self.weights.insert(name.clone(), values.clone());
        self.wire.retain(|t| t.0 != name);
        self.wire.push((
            name,
            0,
            shape.iter().map(|v| *v as u64).collect(),
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
    }
}
impl StarcoderSource {
    pub fn new(
        hidden: usize,
        heads: usize,
        ff: usize,
        tied: bool,
        explicit: bool,
        label: &'static str,
    ) -> Self {
        assert!(hidden.is_multiple_of(heads));
        let d = hidden / heads;
        let mut f = Fixture::new(hidden, vec![d, d]);
        f.query_heads = Some(heads);
        f.kv_heads = 1;
        f.layer_norm = true;
        f.feed_forward_width = Some(ff);
        f.plain_mlp = true;
        for layer in 0..2 {
            let stem = format!("blk.{layer}");
            for role in ["ffn_gate", "attn_q", "attn_k", "attn_v"] {
                let key = format!("{stem}.{role}.weight");
                f.weights.remove(&key);
                f.wire.retain(|t| t.0 != key);
            }
            for (seed, (role, rows, cols)) in [
                ("attn_qkv", hidden + 2 * d, hidden),
                ("attn_output", hidden, hidden),
                ("ffn_up", ff, hidden),
                ("ffn_down", hidden, ff),
            ]
            .into_iter()
            .enumerate()
            {
                f.starcoder_set(
                    format!("{stem}.{role}.weight"),
                    &[rows, cols],
                    (0..rows * cols)
                        .map(|i| (((i * 17 + seed * 13 + layer * 19) % 67) as f32 - 33.) * 0.007)
                        .collect(),
                );
                f.starcoder_set(
                    format!("{stem}.{role}.bias"),
                    &[rows],
                    (0..rows)
                        .map(|i| ((i * 5 + seed * 7 + layer * 11) % 17) as f32 * 0.017 - 0.11)
                        .collect(),
                );
            }
            for (seed, role) in ["attn_norm", "ffn_norm"].into_iter().enumerate() {
                f.starcoder_set(
                    format!("{stem}.{role}.weight"),
                    &[hidden],
                    (0..hidden)
                        .map(|i| 0.75 + ((i * 7 + seed * 3 + layer * 11) % 19) as f32 * 0.03)
                        .collect(),
                );
                f.starcoder_set(
                    format!("{stem}.{role}.bias"),
                    &[hidden],
                    (0..hidden)
                        .map(|i| ((i * 5 + seed * 7 + layer * 11) % 17) as f32 * 0.021 - 0.13)
                        .collect(),
                );
            }
        }
        f.starcoder_set(
            "output_norm.weight".into(),
            &[hidden],
            (0..hidden).map(|i| 0.8 + (i % 11) as f32 * 0.027).collect(),
        );
        f.starcoder_set(
            "output_norm.bias".into(),
            &[hidden],
            (0..hidden)
                .map(|i| ((i * 3) % 13) as f32 * 0.017 - 0.09)
                .collect(),
        );
        f.starcoder_set(
            "position_embd.weight".into(),
            &[19, hidden],
            (0..19 * hidden)
                .map(|i| (((i * 11 + i / hidden * 17) % 71) as f32 - 35.) * 0.019)
                .collect(),
        );
        if tied {
            f.weights.remove("output.weight");
            f.wire.retain(|t| t.0 != "output.weight");
        }
        Self {
            canonical: f,
            tied,
            explicit,
            label,
        }
    }
    pub fn cohorts() -> Vec<Self> {
        vec![
            Self::new(24, 4, 37, false, false, "starcoder-mqa-learned-untied"),
            Self::new(32, 4, 43, true, false, "starcoder-mqa-learned-tied"),
            Self::new(24, 3, 41, false, true, "starcoder-mqa-learned-explicit"),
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
        let mut facts = vec![("general.architecture".into(), 8, wire::string("starcoder"))];
        for (key, v) in [
            ("block_count", 2),
            ("embedding_length", f.hidden),
            ("context_length", 19),
            ("feed_forward_length", f.feed_forward_width.unwrap()),
            ("attention.head_count", f.query_heads.unwrap()),
            ("attention.head_count_kv", f.kv_heads),
        ] {
            facts.push((
                format!("starcoder.{key}"),
                4,
                (v as u32).to_le_bytes().to_vec(),
            ));
        }
        facts.push((
            "starcoder.attention.layer_norm_epsilon".into(),
            6,
            1e-5f32.to_le_bytes().to_vec(),
        ));
        if self.explicit {
            for (key, v) in [
                ("attention.key_length", f.head_dims[0]),
                ("attention.value_length", f.head_dims[0]),
                ("vocab_size", f.vocab),
            ] {
                facts.push((
                    format!("starcoder.{key}"),
                    4,
                    (v as u32).to_le_bytes().to_vec(),
                ));
            }
            facts.push(("starcoder.attention.causal".into(), 7, vec![1]));
        }
        facts.extend_from_slice(extra);
        wire::container(&facts, &f.wire)
    }
    pub fn expected(
        &self,
        ids: &[usize],
        positions: &[i64],
        wrong: &str,
    ) -> BTreeMap<String, Vec<f32>> {
        assert_eq!(ids.len(), positions.len());
        let mut f = self.canonical.clone();
        if wrong == "rms_not_layer" {
            f.layer_norm = false;
        }
        if wrong == "drop_bias" {
            f.weights.retain(|name, _| !name.ends_with(".bias"));
        }
        let h = f.hidden;
        let nh = f.query_heads.unwrap();
        let kh = f.kv_heads;
        let d = f.head_dims[0];
        let ff = f.feed_forward_width.unwrap();
        let mut keys = vec![Vec::<Vec<f32>>::new(); 2];
        let mut vals = keys.clone();
        let mut hidden = vec![];
        let mut logits = vec![];
        for (t, &id) in ids.iter().enumerate() {
            let position = if wrong == "wrong_position_clock" {
                t
            } else {
                positions[t] as usize
            };
            let mut x = (0..h)
                .map(|j| {
                    f.weights["token_embd.weight"][id * h + j]
                        + if wrong == "missing_position" {
                            0.
                        } else {
                            f.weights["position_embd.weight"][position * h + j]
                        }
                })
                .collect::<Vec<_>>();
            for layer in 0..2 {
                let stem = format!("blk.{layer}");
                let n = f.weighted_norm(&x, &format!("{stem}.attn_norm.weight"));
                let projected = f.linear(&n, &format!("{stem}.attn_qkv.weight"), h + 2 * kh * d);
                let q = &projected[..h];
                keys[layer].push(projected[h..h + kh * d].to_vec());
                vals[layer].push(projected[h + kh * d..].to_vec());
                let mut attended = vec![0.; h];
                for head in 0..nh {
                    let kv = head / (nh / kh);
                    let scores = (0..=t)
                        .map(|p| {
                            (0..d)
                                .map(|j| q[head * d + j] * keys[layer][p][kv * d + j])
                                .sum::<f32>()
                                / (d as f32).sqrt()
                        })
                        .collect::<Vec<_>>();
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let weights = scores.iter().map(|s| (s - max).exp()).collect::<Vec<_>>();
                    let sum = weights.iter().sum::<f32>();
                    for p in 0..=t {
                        for j in 0..d {
                            attended[head * d + j] += weights[p] / sum * vals[layer][p][kv * d + j];
                        }
                    }
                }
                let branch = f.linear(&attended, &format!("{stem}.attn_output.weight"), h);
                for j in 0..h {
                    x[j] += branch[j];
                }
                let n = f.weighted_norm(&x, &format!("{stem}.ffn_norm.weight"));
                let mut up = f.linear(&n, &format!("{stem}.ffn_up.weight"), ff);
                for v in &mut up {
                    *v = if wrong == "silu_not_gelu" {
                        *v / (1. + (-*v).exp())
                    } else {
                        0.5 * *v
                            * (1.
                                + (std::f32::consts::FRAC_2_PI.sqrt()
                                    * (*v + 0.044715 * *v * *v * *v))
                                    .tanh())
                    };
                }
                let down = f.linear(&up, &format!("{stem}.ffn_down.weight"), h);
                for j in 0..h {
                    x[j] += down[j];
                }
            }
            let n = f.weighted_norm(&x, "output_norm.weight");
            hidden.extend(&n);
            let head = if self.tied {
                "token_embd.weight"
            } else {
                "output.weight"
            };
            for r in 0..f.vocab {
                logits.push(
                    (0..h)
                        .map(|j| f.weights[head][r * h + j] * n[j])
                        .sum::<f32>(),
                );
            }
        }
        let mut out = BTreeMap::from([
            ("last_hidden_state".into(), hidden),
            ("logits".into(), logits),
        ]);
        for layer in 0..2 {
            for (kind, bank) in [("key", &keys), ("value", &vals)] {
                let mut flat = vec![];
                for head in 0..kh {
                    for token in &bank[layer] {
                        flat.extend_from_slice(&token[head * d..(head + 1) * d]);
                    }
                }
                out.insert(format!("present.{layer}.{kind}"), flat);
            }
        }
        out
    }
}
