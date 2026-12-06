// Authored original Qwen2MoE GGUF and scalar original-row arithmetic.
use std::collections::BTreeMap;
mod wire {
    include!("build_gguf_lora.rs");
}
pub const H: usize = 16;
pub const Q: usize = 4;
pub const KV: usize = 2;
pub const D: usize = 4;
pub const L: usize = 3;
pub const V: usize = 7;
pub const E: usize = 3;
pub const TOP: usize = 2;
pub const I: usize = 6;
pub const S: usize = 10;
#[derive(Clone, Copy, Default)]
pub struct Wrong {
    pub renormalize: bool,
    pub ungated_shared: bool,
    pub qk_norm: bool,
}
pub struct Fixture {
    pub fused_qkv: bool,
    pub fused_experts: bool,
    pub weights: BTreeMap<String, Vec<f32>>,
    pub wire: Vec<wire::Tensor>,
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
impl Fixture {
    fn put(&mut self, name: String, shape: &[usize], values: Vec<f32>) {
        assert_eq!(values.len(), shape.iter().product::<usize>());
        self.wire.push((
            name.clone(),
            0,
            shape.iter().map(|&n| n as u64).collect(),
            values.iter().flat_map(|n| n.to_le_bytes()).collect(),
        ));
        self.weights.insert(name, values);
    }
    fn add(&mut self, name: String, shape: &[usize], norm: bool) {
        let salt = name.bytes().map(usize::from).sum::<usize>() + self.weights.len() * 19;
        let values = (0..shape.iter().product())
            .map(|i| {
                if norm {
                    0.8 + ((i * 7 + salt) % 17) as f32 / 40.
                } else {
                    ((i * 13 + salt) % 43) as f32 / 100. - 0.21
                }
            })
            .collect();
        self.put(name, shape, values);
    }
    fn combine(&mut self, target: String, names: &[String], shape: &[usize]) {
        let values = names
            .iter()
            .flat_map(|name| self.weights[name].clone())
            .collect();
        for name in names {
            self.weights.remove(name);
            self.wire.retain(|t| &t.0 != name);
        }
        self.put(target, shape, values);
    }
    pub fn new(fused_qkv: bool, fused_experts: bool, bias: bool, zero_shared_gate: bool) -> Self {
        let mut f = Self {
            fused_qkv,
            fused_experts,
            weights: BTreeMap::new(),
            wire: vec![],
        };
        f.add("token_embd.weight".into(), &[V, H], false);
        f.add("output.weight".into(), &[V, H], false);
        f.add("output_norm.weight".into(), &[H], true);
        for layer in 0..L {
            let stem = format!("blk.{layer}");
            for role in ["attn_norm", "ffn_norm"] {
                f.add(format!("{stem}.{role}.weight"), &[H], true);
            }
            for (role, rows) in [("attn_q", Q * D), ("attn_k", KV * D), ("attn_v", KV * D)] {
                f.add(format!("{stem}.{role}.weight"), &[rows, H], false);
                if bias {
                    f.add(format!("{stem}.{role}.bias"), &[rows], false);
                }
            }
            f.add(format!("{stem}.attn_output.weight"), &[H, Q * D], false);
            if fused_qkv {
                for (suffix, shape) in [
                    ("weight", vec![Q * D + 2 * KV * D, H]),
                    ("bias", vec![Q * D + 2 * KV * D]),
                ] {
                    if suffix == "bias" && !bias {
                        continue;
                    }
                    f.combine(
                        format!("{stem}.attn_qkv.{suffix}"),
                        &[
                            format!("{stem}.attn_q.{suffix}"),
                            format!("{stem}.attn_k.{suffix}"),
                            format!("{stem}.attn_v.{suffix}"),
                        ],
                        &shape,
                    );
                }
            }
            for (role, shape) in [
                ("ffn_gate_inp", vec![E, H]),
                ("ffn_gate_exps", vec![E, I, H]),
                ("ffn_up_exps", vec![E, I, H]),
                ("ffn_down_exps", vec![E, H, I]),
                ("ffn_gate_shexp", vec![S, H]),
                ("ffn_up_shexp", vec![S, H]),
                ("ffn_down_shexp", vec![H, S]),
                ("ffn_gate_inp_shexp", vec![H]),
            ] {
                f.add(format!("{stem}.{role}.weight"), &shape, false);
            }
            if zero_shared_gate {
                let name = format!("{stem}.ffn_gate_inp_shexp.weight");
                f.weights.get_mut(&name).unwrap().fill(0.);
                f.wire.iter_mut().find(|t| t.0 == name).unwrap().3 = vec![0; H * 4];
            }
            if fused_experts {
                let gate = format!("{stem}.ffn_gate_exps.weight");
                let up = format!("{stem}.ffn_up_exps.weight");
                let mut values = vec![];
                for e in 0..E {
                    values.extend_from_slice(&f.weights[&gate][e * I * H..(e + 1) * I * H]);
                    values.extend_from_slice(&f.weights[&up][e * I * H..(e + 1) * I * H]);
                }
                for name in [&gate, &up] {
                    f.weights.remove(name);
                    f.wire.retain(|t| &t.0 != name);
                }
                f.put(
                    format!("{stem}.ffn_gate_up_exps.weight"),
                    &[E, 2 * I, H],
                    values,
                );
            }
        }
        f
    }
    pub fn bytes(&self) -> Vec<u8> {
        self.bytes_with_facts(&[])
    }
    /// Opt-in authored tokenizer only; the default writer remains unchanged.
    #[allow(dead_code)] // Numerical-only consumers keep their original tokenizer-free bytes.
    pub fn bytes_with_tokenizer(&self) -> Vec<u8> {
        self.bytes_with_facts(&wire::engine_tokenizer_facts(V))
    }
    fn bytes_with_facts(&self, extra: &[wire::Fact]) -> Vec<u8> {
        let mut facts = vec![("general.architecture".into(), 8, wire::string("qwen2moe"))];
        for (name, value) in [
            ("vocab_size", V),
            ("block_count", L),
            ("embedding_length", H),
            ("context_length", 19),
            ("feed_forward_length", I * TOP),
            ("attention.head_count", Q),
            ("attention.head_count_kv", KV),
            ("attention.key_length", D),
            ("attention.value_length", D),
            ("rope.dimension_count", D),
            ("expert_count", E),
            ("expert_used_count", TOP),
            ("expert_feed_forward_length", I),
            ("expert_shared_feed_forward_length", S),
        ] {
            facts.push((
                format!("qwen2moe.{name}"),
                4,
                (value as u32).to_le_bytes().to_vec(),
            ));
        }
        for (name, value) in [
            ("attention.layer_norm_rms_epsilon", 1e-6f32),
            ("rope.freq_base", 10000f32),
        ] {
            facts.push((format!("qwen2moe.{name}"), 6, value.to_le_bytes().to_vec()));
        }
        facts.extend_from_slice(extra);
        wire::container(&facts, &self.wire)
    }
    fn linear(&self, x: &[f32], stem: &str, rows: usize) -> Vec<f32> {
        let w = &self.weights[&format!("{stem}.weight")];
        let bias = self.weights.get(&format!("{stem}.bias"));
        (0..rows)
            .map(|r| {
                x.iter()
                    .zip(&w[r * x.len()..(r + 1) * x.len()])
                    .map(|(x, w)| x * w)
                    .sum::<f32>()
                    + bias.map_or(0., |b| b[r])
            })
            .collect()
    }
    fn norm(&self, x: &[f32], name: &str) -> Vec<f32> {
        let inverse = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-6)
            .sqrt()
            .recip();
        x.iter()
            .zip(&self.weights[name])
            .map(|(x, w)| x * inverse * w)
            .collect()
    }
    fn expert(&self, x: &[f32], stem: &str, expert: usize) -> Vec<f32> {
        let (gate, up) = if self.fused_experts {
            let bank = &self.weights[&format!("{stem}.ffn_gate_up_exps.weight")];
            (
                &bank[expert * 2 * I * H..(expert * 2 * I + I) * H],
                &bank[(expert * 2 * I + I) * H..(expert + 1) * 2 * I * H],
            )
        } else {
            (
                &self.weights[&format!("{stem}.ffn_gate_exps.weight")]
                    [expert * I * H..(expert + 1) * I * H],
                &self.weights[&format!("{stem}.ffn_up_exps.weight")]
                    [expert * I * H..(expert + 1) * I * H],
            )
        };
        let hidden = (0..I)
            .map(|r| {
                let g = x
                    .iter()
                    .zip(&gate[r * H..(r + 1) * H])
                    .map(|(x, w)| x * w)
                    .sum::<f32>();
                let u = x
                    .iter()
                    .zip(&up[r * H..(r + 1) * H])
                    .map(|(x, w)| x * w)
                    .sum::<f32>();
                silu(g) * u
            })
            .collect::<Vec<_>>();
        let down = &self.weights[&format!("{stem}.ffn_down_exps.weight")];
        (0..H)
            .map(|r| {
                hidden
                    .iter()
                    .zip(&down[(expert * H + r) * I..(expert * H + r + 1) * I])
                    .map(|(x, w)| x * w)
                    .sum()
            })
            .collect()
    }
    pub fn expected(
        &self,
        ids: &[i64],
        positions: &[i64],
        wrong: Wrong,
    ) -> BTreeMap<String, Vec<f32>> {
        let mut keys = vec![Vec::<Vec<f32>>::new(); L];
        let mut values = keys.clone();
        let mut hidden = vec![];
        let mut logits = vec![];
        for (time, &id) in ids.iter().enumerate() {
            let mut x =
                self.weights["token_embd.weight"][id as usize * H..(id as usize + 1) * H].to_vec();
            for layer in 0..L {
                let stem = format!("blk.{layer}");
                let n = self.norm(&x, &format!("{stem}.attn_norm.weight"));
                let (mut q, mut k, v) = if self.fused_qkv {
                    let all = self.linear(&n, &format!("{stem}.attn_qkv"), Q * D + 2 * KV * D);
                    (
                        all[..Q * D].to_vec(),
                        all[Q * D..Q * D + KV * D].to_vec(),
                        all[Q * D + KV * D..].to_vec(),
                    )
                } else {
                    (
                        self.linear(&n, &format!("{stem}.attn_q"), Q * D),
                        self.linear(&n, &format!("{stem}.attn_k"), KV * D),
                        self.linear(&n, &format!("{stem}.attn_v"), KV * D),
                    )
                };
                if wrong.qk_norm {
                    for vector in [&mut q, &mut k] {
                        for head in vector.chunks_exact_mut(D) {
                            let inv = (head.iter().map(|x| x * x).sum::<f32>() / D as f32 + 1e-6)
                                .sqrt()
                                .recip();
                            for x in head {
                                *x *= inv;
                            }
                        }
                    }
                }
                for vector in [&mut q, &mut k] {
                    for head in vector.chunks_exact_mut(D) {
                        for pair in 0..D / 2 {
                            let theta = positions[time] as f64
                                * 10000f64.powf(-2. * pair as f64 / D as f64);
                            let (s, c) = theta.sin_cos();
                            let (a, b) = (head[pair], head[D / 2 + pair]);
                            head[pair] = a * c as f32 - b * s as f32;
                            head[D / 2 + pair] = b * c as f32 + a * s as f32;
                        }
                    }
                }
                keys[layer].push(k);
                values[layer].push(v);
                let mut context = vec![0.; Q * D];
                for head in 0..Q {
                    let kh = head / (Q / KV);
                    let scores = keys[layer]
                        .iter()
                        .map(|k| {
                            (0..D).map(|d| q[head * D + d] * k[kh * D + d]).sum::<f32>()
                                / (D as f32).sqrt()
                        })
                        .collect::<Vec<_>>();
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let probs = scores.iter().map(|s| (s - max).exp()).collect::<Vec<_>>();
                    let total = probs.iter().sum::<f32>();
                    for t in 0..=time {
                        for d in 0..D {
                            context[head * D + d] +=
                                probs[t] / total * values[layer][t][kh * D + d];
                        }
                    }
                }
                let branch = self.linear(&context, &format!("{stem}.attn_output"), H);
                for h in 0..H {
                    x[h] += branch[h];
                }
                let n = self.norm(&x, &format!("{stem}.ffn_norm.weight"));
                let scores = self.linear(&n, &format!("{stem}.ffn_gate_inp"), E);
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut probs = scores.iter().map(|s| (s - max).exp()).collect::<Vec<_>>();
                let total = probs.iter().sum::<f32>();
                for p in &mut probs {
                    *p /= total;
                }
                let mut chosen = (0..E).collect::<Vec<_>>();
                chosen.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
                chosen.truncate(TOP);
                let divisor = if wrong.renormalize {
                    chosen.iter().map(|&e| probs[e]).sum::<f32>()
                } else {
                    1.
                };
                let mut moe = [0.; H];
                for &expert in &chosen {
                    let branch = self.expert(&n, &stem, expert);
                    for h in 0..H {
                        moe[h] += branch[h] * probs[expert] / divisor;
                    }
                }
                let gate = self.linear(&n, &format!("{stem}.ffn_gate_shexp"), S);
                let up = self.linear(&n, &format!("{stem}.ffn_up_shexp"), S);
                let expanded = gate
                    .into_iter()
                    .zip(up)
                    .map(|(g, u)| silu(g) * u)
                    .collect::<Vec<_>>();
                let shared = self.linear(&expanded, &format!("{stem}.ffn_down_shexp"), H);
                let gate = n
                    .iter()
                    .zip(&self.weights[&format!("{stem}.ffn_gate_inp_shexp.weight")])
                    .map(|(x, w)| x * w)
                    .sum::<f32>();
                let gate = if wrong.ungated_shared {
                    1.
                } else {
                    sigmoid(gate)
                };
                for h in 0..H {
                    x[h] += moe[h] + shared[h] * gate;
                }
            }
            let h = self.norm(&x, "output_norm.weight");
            logits.extend(self.linear(&h, "output", V));
            hidden.extend(h);
        }
        let mut result = BTreeMap::from([
            ("logits".into(), logits),
            ("last_hidden_state".into(), hidden),
        ]);
        for layer in 0..L {
            for (kind, state) in [("key", &keys[layer]), ("value", &values[layer])] {
                let mut flat = vec![];
                for head in 0..KV {
                    for row in state {
                        flat.extend_from_slice(&row[head * D..(head + 1) * D]);
                    }
                }
                result.insert(format!("present.{layer}.{kind}"), flat);
            }
        }
        result
    }
}
