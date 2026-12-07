// Authored original canonical DECI; fixture geometry is not production policy.
pub struct DeciSource {
    pub label: &'static str,
    pub hidden: usize,
    pub width: usize,
    pub vocab: usize,
    pub heads: Vec<usize>,
    pub kv: Vec<usize>,
    pub ff: Vec<usize>,
    pub fused: bool,
    pub tied: bool,
    pub bias: bool,
    pub factor: f32,
    pub weights: std::collections::BTreeMap<String, Vec<f32>>,
    pub wire: Vec<wire::Tensor>,
}
struct DeciSpec {
    label: &'static str,
    heads: Vec<usize>,
    kv: Vec<usize>,
    ff: Vec<usize>,
    fused: bool,
    tied: bool,
    bias: bool,
    factor: f32,
}
impl DeciSource {
    pub fn cohorts() -> Vec<Self> {
        vec![
            Self::new(DeciSpec {
                label: "deci-heterogeneous-causal",
                heads: vec![4, 2, 4],
                kv: vec![2, 1, 4],
                ff: vec![37, 41, 43],
                fused: false,
                tied: false,
                bias: true,
                factor: 1.,
            }),
            Self::new(DeciSpec {
                label: "deci-mixed-sparse-cache",
                heads: vec![4, 0, 4, 4],
                kv: vec![2, 0, 0, 1],
                ff: vec![37, 41, 43, 0],
                fused: true,
                tied: true,
                bias: true,
                factor: 1.,
            }),
            Self::new(DeciSpec {
                label: "deci-dummy-projection-preserve",
                heads: vec![4, 0, 4],
                kv: vec![2, 0, 0],
                ff: vec![37, 0, 0],
                fused: false,
                tied: false,
                bias: false,
                factor: 2.,
            }),
        ]
    }
    fn new(spec: DeciSpec) -> Self {
        let DeciSpec {
            label,
            heads,
            kv,
            ff,
            fused,
            tied,
            bias,
            factor,
        } = spec;
        let mut s = Self {
            label,
            hidden: 24,
            width: 6,
            vocab: 7,
            heads,
            kv,
            ff,
            fused,
            tied,
            bias,
            factor,
            weights: Default::default(),
            wire: vec![],
        };
        s.add("token_embd.weight", &[s.vocab, s.hidden], 1, false);
        s.add("output_norm.weight", &[s.hidden], 2, true);
        // Authored nonuniform final scale strengthens fixed-tolerance wrong-basis controls.
        s.set(
            "output_norm.weight".into(),
            &[s.hidden],
            (0..s.hidden)
                .map(|i| 3.2 + (i % 11) as f32 * 0.108)
                .collect(),
        );
        if !tied {
            s.add("output.weight", &[s.vocab, s.hidden], 3, false);
        }
        for l in 0..s.heads.len() {
            let stem = format!("blk.{l}");
            let h = s.hidden;
            let q = s.heads[l];
            let k = s.kv[l];
            let d = s.width;
            let ff = s.ff[l];
            if q > 0 {
                s.add(&format!("{stem}.attn_norm.weight"), &[h], 7 + l, true);
                if k > 0 {
                    for (r, (kind, n)) in [("q", q * d), ("k", k * d), ("v", k * d)]
                        .into_iter()
                        .enumerate()
                    {
                        s.add(
                            &format!("{stem}.attn_{kind}.weight"),
                            &[n, h],
                            11 + l * 17 + r * 7,
                            false,
                        );
                        if bias {
                            s.add(
                                &format!("{stem}.attn_{kind}.bias"),
                                &[n],
                                21 + l * 19 + r * 11,
                                false,
                            );
                        }
                    }
                    s.add(
                        &format!("{stem}.attn_output.weight"),
                        &[h, q * d],
                        31 + l * 13,
                        false,
                    );
                    if bias {
                        s.add(&format!("{stem}.attn_output.bias"), &[h], 37 + l * 7, false);
                    }
                } else {
                    s.add(
                        &format!("{stem}.attn_output.weight"),
                        &[h, h],
                        41 + l * 11,
                        false,
                    );
                }
            }
            if ff > 0 {
                s.add(&format!("{stem}.ffn_norm.weight"), &[h], 47 + l, true);
                for (r, (kind, shape)) in [
                    ("gate", vec![ff, h]),
                    ("up", vec![ff, h]),
                    ("down", vec![h, ff]),
                ]
                .into_iter()
                .enumerate()
                {
                    s.add(
                        &format!("{stem}.ffn_{kind}.weight"),
                        &shape,
                        53 + l * 17 + r * 13,
                        false,
                    );
                    if bias {
                        s.add(
                            &format!("{stem}.ffn_{kind}.bias"),
                            &[shape[0]],
                            61 + l * 11 + r * 7,
                            false,
                        );
                    }
                }
                assert_ne!(
                    s.weights[&format!("{stem}.ffn_gate.weight")],
                    s.weights[&format!("{stem}.ffn_up.weight")]
                );
            }
        }
        s
    }
    fn add(&mut self, name: &str, shape: &[usize], seed: usize, norm: bool) {
        let values = (0..shape.iter().product::<usize>())
            .map(|i| {
                if norm {
                    0.75 + ((i * 7 + seed) % 19) as f32 * 0.027
                } else {
                    (((i * 17 + seed * 13) % 67) as f32 - 33.) * 0.006
                }
            })
            .collect::<Vec<_>>();
        self.set(name.into(), shape, values);
    }
    pub fn set(&mut self, name: String, shape: &[usize], values: Vec<f32>) {
        assert_eq!(values.len(), shape.iter().product::<usize>());
        self.weights.insert(name.clone(), values.clone());
        self.wire.retain(|t| t.0 != name);
        self.wire.push((
            name,
            0,
            shape.iter().map(|&v| v as u64).collect(),
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
    }
    pub fn inactive_sources(&self) -> Vec<String> {
        let mut out = vec![];
        for l in 0..self.heads.len() {
            if self.ff[l] != 0 {
                continue;
            }
            if self.heads[l] > 0 && self.kv[l] > 0 {
                for suffix in ["weight", "bias"] {
                    let name = format!("blk.{l}.attn_output.{suffix}");
                    if self.weights.contains_key(&name) {
                        out.push(name);
                    }
                }
            } else if self.heads[l] > 0 {
                out.extend([
                    format!("blk.{l}.attn_norm.weight"),
                    format!("blk.{l}.attn_output.weight"),
                ]);
            }
        }
        out
    }
    pub fn cache_ordinals(&self) -> Vec<usize> {
        (0..self.heads.len())
            .filter(|&l| self.heads[l] > 0 && self.kv[l] > 0)
            .collect()
    }
    pub fn bytes(&self) -> Vec<u8> {
        self.bytes_extra(&[])
    }
    pub fn bytes_with_tokenizer(&self) -> Vec<u8> {
        self.bytes_extra(&wire::engine_tokenizer_facts(self.vocab))
    }
    pub fn bytes_extra(&self, extra: &[wire::Fact]) -> Vec<u8> {
        let mut tensors = self.wire.clone();
        if self.fused {
            for l in self.cache_ordinals() {
                for suffix in ["weight", "bias"] {
                    if suffix == "bias" && !self.bias {
                        continue;
                    }
                    let mut values = vec![];
                    for kind in ["q", "k", "v"] {
                        let name = format!("blk.{l}.attn_{kind}.{suffix}");
                        values.extend_from_slice(&self.weights[&name]);
                        tensors.retain(|t| t.0 != name);
                    }
                    let n = (self.heads[l] + 2 * self.kv[l]) * self.width;
                    let shape = if suffix == "weight" {
                        vec![n as u64, self.hidden as u64]
                    } else {
                        vec![n as u64]
                    };
                    tensors.push((
                        format!("blk.{l}.attn_qkv.{suffix}"),
                        0,
                        shape,
                        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    ));
                }
            }
        }
        let mut facts = vec![("general.architecture".into(), 8, wire::string("deci"))];
        for (name, v) in [
            ("block_count", self.heads.len()),
            ("embedding_length", self.hidden),
            ("vocab_size", self.vocab),
            ("context_length", 19),
            ("attention.key_length", self.width),
            ("attention.value_length", self.width),
            ("rope.dimension_count", self.width),
        ] {
            facts.push((format!("deci.{name}"), 4, (v as u32).to_le_bytes().to_vec()));
        }
        for (name, values) in [
            ("attention.head_count", &self.heads),
            ("attention.head_count_kv", &self.kv),
            ("feed_forward_length", &self.ff),
        ] {
            let mut raw = 4u32.to_le_bytes().to_vec();
            raw.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for v in values {
                raw.extend_from_slice(&(*v as u32).to_le_bytes());
            }
            facts.push((format!("deci.{name}"), 9, raw));
        }
        for (name, v) in [
            ("attention.layer_norm_rms_epsilon", 1e-5f32),
            ("rope.freq_base", 10000.),
        ] {
            facts.push((format!("deci.{name}"), 6, v.to_le_bytes().to_vec()));
        }
        if self.factor != 1. {
            facts.push(("deci.rope.scaling.type".into(), 8, wire::string("linear")));
            facts.push((
                "deci.rope.scaling.factor".into(),
                6,
                self.factor.to_le_bytes().to_vec(),
            ));
        }
        facts.extend_from_slice(extra);
        wire::container(&facts, &tensors)
    }
    fn norm(&self, x: &[f32], name: &str) -> Vec<f32> {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-5).sqrt();
        x.iter()
            .zip(&self.weights[name])
            .map(|(x, g)| x / rms * g)
            .collect()
    }
    fn linear(&self, x: &[f32], stem: &str, rows: usize) -> Vec<f32> {
        let w = &self.weights[&format!("{stem}.weight")];
        let bias = self.weights.get(&format!("{stem}.bias"));
        (0..rows)
            .map(|r| {
                x.iter()
                    .enumerate()
                    .map(|(c, v)| v * w[r * x.len() + c])
                    .sum::<f32>()
                    + bias.map_or(0., |b| b[r])
            })
            .collect()
    }
    pub fn reference_positions(
        &self,
        ids: &[usize],
        positions: &[i64],
        cache_dtype: i32,
    ) -> std::collections::BTreeMap<String, Vec<f32>> {
        self.reference_control(ids, positions, cache_dtype, None)
    }
    pub fn reference_control(
        &self,
        ids: &[usize],
        positions: &[i64],
        cache_dtype: i32,
        control: Option<&str>,
    ) -> std::collections::BTreeMap<String, Vec<f32>> {
        self.reference_with_cache_trace(ids, positions, cache_dtype, control, false)
    }
    /// Observe independently computed K/V immediately before storage conversion.
    /// Attention below still consumes the original rounded K/V path.
    pub fn reference_precast_cache(
        &self,
        ids: &[usize],
        positions: &[i64],
        cache_dtype: i32,
    ) -> std::collections::BTreeMap<String, Vec<f32>> {
        self.reference_with_cache_trace(ids, positions, cache_dtype, None, true)
    }
    fn reference_with_cache_trace(
        &self,
        ids: &[usize],
        positions: &[i64],
        cache_dtype: i32,
        control: Option<&str>,
        precast_observations: bool,
    ) -> std::collections::BTreeMap<String, Vec<f32>> {
        assert_eq!(ids.len(), positions.len());
        let h = self.hidden;
        let d = self.width;
        let mut xs = ids
            .iter()
            .map(|&id| self.weights["token_embd.weight"][id * h..(id + 1) * h].to_vec())
            .collect::<Vec<_>>();
        let mut result = std::collections::BTreeMap::new();
        for l in 0..self.heads.len() {
            let stem = format!("blk.{l}");
            let qh = self.heads[l];
            let kh = self.kv[l];
            let ff = self.ff[l];
            let original = xs.clone();
            let mut branch = vec![vec![0.; h]; ids.len()];
            if qh > 0 && kh > 0 {
                let mut qs = vec![];
                let mut ks = vec![];
                let mut vs = vec![];
                let mut precast_keys = vec![];
                let mut precast_values = vec![];
                for (t, x) in original.iter().enumerate() {
                    let n = self.norm(x, &format!("{stem}.attn_norm.weight"));
                    let mut q = self.linear(&n, &format!("{stem}.attn_q"), qh * d);
                    let mut k = self.linear(&n, &format!("{stem}.attn_k"), kh * d);
                    let v = self.linear(&n, &format!("{stem}.attn_v"), kh * d);
                    for a in [&mut q, &mut k] {
                        for head in a.chunks_exact_mut(d) {
                            for pair in 0..d / 2 {
                                let angle = positions[t] as f32
                                    * 10000f32.powf(-2. * pair as f32 / d as f32)
                                    / self.factor;
                                let (s, c) = angle.sin_cos();
                                let (left, right) = if control == Some("wrong_split_half") {
                                    (pair, pair + d / 2)
                                } else {
                                    (2 * pair, 2 * pair + 1)
                                };
                                let a = head[left];
                                let b = head[right];
                                head[left] = a * c - b * s;
                                head[right] = a * s + b * c;
                            }
                        }
                    }
                    let round = |v| match cache_dtype {
                        1 => v,
                        10 => half::f16::from_f32(v).to_f32(),
                        16 => half::bf16::from_f32(v).to_f32(),
                        _ => panic!("authored unsupported cache dtype {cache_dtype}"),
                    };
                    if precast_observations {
                        precast_keys.push(k.clone());
                        precast_values.push(v.clone());
                    }
                    qs.push(q);
                    ks.push(k.into_iter().map(round).collect::<Vec<_>>());
                    vs.push(v.into_iter().map(round).collect::<Vec<_>>());
                }
                let observed_keys = if precast_observations {
                    &precast_keys
                } else {
                    &ks
                };
                let observed_values = if precast_observations {
                    &precast_values
                } else {
                    &vs
                };
                for (kind, rows) in [("key", observed_keys), ("value", observed_values)] {
                    let mut a = (0..kh)
                        .flat_map(|head| {
                            rows.iter()
                                .flat_map(move |row| row[head * d..(head + 1) * d].iter().copied())
                        })
                        .collect::<Vec<_>>();
                    if ff == 0 && control == Some("wrong_cache_only_values") {
                        a.fill(0.);
                    }
                    result.insert(format!("present.{l}.{kind}"), a);
                }
                for t in 0..ids.len() {
                    let mut attended = vec![0.; qh * d];
                    for head in 0..qh {
                        let khead = head / (qh / kh);
                        let mut scores = (0..=t)
                            .map(|j| {
                                (0..d)
                                    .map(|c| qs[t][head * d + c] * ks[j][khead * d + c])
                                    .sum::<f32>()
                                    / (d as f32).sqrt()
                            })
                            .collect::<Vec<_>>();
                        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        for v in &mut scores {
                            *v = (*v - max).exp();
                        }
                        let sum = scores.iter().sum::<f32>();
                        for c in 0..d {
                            attended[head * d + c] = (0..=t)
                                .map(|j| scores[j] / sum * vs[j][khead * d + c])
                                .sum();
                        }
                    }
                    branch[t] = self.linear(&attended, &format!("{stem}.attn_output"), h);
                }
            } else if qh > 0 {
                for (t, x) in original.iter().enumerate() {
                    let n = self.norm(x, &format!("{stem}.attn_norm.weight"));
                    branch[t] = self.linear(&n, &format!("{stem}.attn_output"), h);
                }
            }
            if ff == 0 {
                if qh > 0 && kh > 0 && control == Some("wrong_ff0_attention_residual") {
                    xs = original
                        .iter()
                        .zip(&branch)
                        .map(|(x, a)| x.iter().zip(a).map(|(x, a)| x + a).collect())
                        .collect();
                }
                continue;
            }
            for t in 0..ids.len() {
                let residual = if qh > 0 {
                    original[t]
                        .iter()
                        .zip(&branch[t])
                        .map(|(x, a)| x + a)
                        .collect::<Vec<_>>()
                } else {
                    original[t].clone()
                };
                let n = self.norm(&residual, &format!("{stem}.ffn_norm.weight"));
                let gate = self.linear(&n, &format!("{stem}.ffn_gate"), ff);
                let up = self.linear(&n, &format!("{stem}.ffn_up"), ff);
                let product = gate
                    .iter()
                    .zip(up)
                    .map(|(g, u)| g / (1. + (-g).exp()) * u)
                    .collect::<Vec<_>>();
                let down = self.linear(&product, &format!("{stem}.ffn_down"), h);
                xs[t] = if qh == 0 && control == Some("wrong_missing_ffn_residual") {
                    down
                } else {
                    residual.iter().zip(down).map(|(x, f)| x + f).collect()
                };
            }
        }
        let hidden = xs
            .iter()
            .flat_map(|x| self.norm(x, "output_norm.weight"))
            .collect::<Vec<_>>();
        let output = if self.tied { "token_embd" } else { "output" };
        let logits = hidden
            .chunks_exact(h)
            .flat_map(|x| self.linear(x, output, self.vocab))
            .collect();
        result.insert("last_hidden_state".into(), hidden);
        result.insert("logits".into(), logits);
        result
    }
}
