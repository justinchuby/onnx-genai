// Authored original GGUF and independent token-step scalar arithmetic.
use std::collections::BTreeMap;
mod wire {
    include!("build_gguf_lora.rs");
}
pub const SCHEDULE: [bool; 5] = [true, true, false, true, false];
const H: usize = 16;
const HK: usize = 2;
const HV: usize = 6;
const D: usize = 4;
const C: usize = 40;
pub struct Fixture {
    pub grouped: bool,
    pub wrong_grouped_halves: bool,
    pub kernel: usize,
    pub moe: bool,
    pub merged: bool,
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
    fn add(&mut self, name: String, shape: &[usize], norm: bool) {
        let salt = self.weights.len() * 17 + name.bytes().map(usize::from).sum::<usize>();
        let values = (0..shape.iter().product())
            .map(|i| {
                if norm {
                    0.9 + ((i * 7 + salt) % 19) as f32 / 100.
                } else if name.ends_with("ssm_a") {
                    -0.6 - ((i + salt) % 7) as f32 / 20.
                } else {
                    ((i * 13 + salt) % 37) as f32 / 100. - 0.18
                }
            })
            .collect::<Vec<_>>();
        self.put(name, shape, values);
    }
    fn put(&mut self, name: String, shape: &[usize], values: Vec<f32>) {
        self.wire.push((
            name.clone(),
            0,
            shape.iter().map(|&v| v as u64).collect(),
            values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ));
        self.weights.insert(name, values);
    }
    fn combine(&mut self, target: &str, parts: &[String], shape: &[usize]) {
        let values = parts.iter().flat_map(|p| self.weights[p].clone()).collect();
        for p in parts {
            self.weights.remove(p);
            self.wire.retain(|w| &w.0 != p);
        }
        self.put(target.into(), shape, values);
    }
    pub fn with_kernel(moe: bool, merged: bool, fused_experts: bool, kernel: usize) -> Self {
        assert!(matches!(kernel, 1 | 3), "authored fixture kernel cohort");
        let mut f = Self {
            grouped: false,
            wrong_grouped_halves: false,
            kernel,
            moe,
            merged,
            fused_experts,
            weights: BTreeMap::new(),
            wire: vec![],
        };
        f.add("token_embd.weight".into(), &[7, H], false);
        f.add("output.weight".into(), &[7, H], false);
        f.add("output_norm.weight".into(), &[H], true);
        for (i, &delta) in SCHEDULE.iter().enumerate() {
            let stem = format!("blk.{i}");
            for role in ["attn_norm", "post_attention_norm"] {
                f.add(format!("{stem}.{role}.weight"), &[H], true);
            }
            if delta {
                for (role, shape, norm) in [
                    ("attn_qkv.weight", vec![C, H], false),
                    ("attn_gate.weight", vec![HV * D, H], false),
                    ("ssm_beta.weight", vec![HV, H], false),
                    ("ssm_alpha.weight", vec![HV, H], false),
                    ("ssm_conv1d.weight", vec![C, kernel], false),
                    ("ssm_a", vec![HV], false),
                    ("ssm_dt.bias", vec![HV], false),
                    ("ssm_norm.weight", vec![D], true),
                    ("ssm_out.weight", vec![H, HV * D], false),
                ] {
                    f.add(format!("{stem}.{role}"), &shape, norm);
                }
                if i == 1 {
                    // Real original near-zero Q/K rows exercise positive L2
                    // epsilon independently of the residual RMS epsilon.
                    let name = format!("{stem}.attn_qkv.weight");
                    for value in &mut f.weights.get_mut(&name).unwrap()[..2 * HK * D * H] {
                        *value *= 0.001;
                    }
                    let values = &f.weights[&name];
                    f.wire.iter_mut().find(|w| w.0 == name).unwrap().3 =
                        values.iter().flat_map(|v| v.to_le_bytes()).collect();
                }
                if merged {
                    f.combine(
                        &format!("{stem}.attn_qkv_gate.weight"),
                        &[
                            format!("{stem}.attn_qkv.weight"),
                            format!("{stem}.attn_gate.weight"),
                        ],
                        &[C + HV * D, H],
                    );
                    f.combine(
                        &format!("{stem}.ssm_beta_alpha.weight"),
                        &[
                            format!("{stem}.ssm_beta.weight"),
                            format!("{stem}.ssm_alpha.weight"),
                        ],
                        &[2 * HV, H],
                    );
                }
            } else {
                for (role, shape, norm) in [
                    ("attn_q.weight", vec![2 * 2 * D, H], false),
                    ("attn_k.weight", vec![D, H], false),
                    ("attn_v.weight", vec![D, H], false),
                    ("attn_output.weight", vec![H, 2 * D], false),
                    ("attn_q_norm.weight", vec![D], true),
                    ("attn_k_norm.weight", vec![D], true),
                ] {
                    f.add(format!("{stem}.{role}"), &shape, norm);
                }
            }
            if moe {
                for (role, shape) in [
                    ("ffn_gate_inp.weight", vec![3, H]),
                    ("ffn_gate_exps.weight", vec![3, 12, H]),
                    ("ffn_up_exps.weight", vec![3, 12, H]),
                    ("ffn_down_exps.weight", vec![3, H, 12]),
                    ("ffn_gate_shexp.weight", vec![10, H]),
                    ("ffn_up_shexp.weight", vec![10, H]),
                    ("ffn_down_shexp.weight", vec![H, 10]),
                    ("ffn_gate_inp_shexp.weight", vec![H]),
                ] {
                    f.add(format!("{stem}.{role}"), &shape, false);
                }
                if fused_experts {
                    let gate = format!("{stem}.ffn_gate_exps.weight");
                    let up = format!("{stem}.ffn_up_exps.weight");
                    let mut values = vec![];
                    for e in 0..3 {
                        values.extend_from_slice(&f.weights[&gate][e * 12 * H..(e + 1) * 12 * H]);
                        values.extend_from_slice(&f.weights[&up][e * 12 * H..(e + 1) * 12 * H]);
                    }
                    for name in [&gate, &up] {
                        f.weights.remove(name);
                        f.wire.retain(|w| &w.0 != name);
                    }
                    f.put(
                        format!("{stem}.ffn_gate_up_exps.weight"),
                        &[3, 24, H],
                        values,
                    );
                }
            } else {
                for (role, shape) in [
                    ("ffn_gate.weight", vec![20, H]),
                    ("ffn_up.weight", vec![20, H]),
                    ("ffn_down.weight", vec![H, 20]),
                ] {
                    f.add(format!("{stem}.{role}"), &shape, false);
                }
            }
        }
        f
    }
    pub fn bytes(&self) -> Vec<u8> {
        self.bytes_with_heads(None)
    }
    /// Explicit authored tokenizer for real Engine loading; default bytes stay unchanged.
    pub fn bytes_with_tokenizer(&self) -> Vec<u8> {
        // Same seven-token WordLevel contract as gguf_decoder_bare_source.rs.
        let tokenizer = serde_json::json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":6,"content":"[EOS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3,"d":4,"e":5,"[EOS]":6},"unk_token":"[UNK]"}}).to_string();
        let facts = vec![
            (
                "tokenizer.huggingface.json".into(),
                8,
                wire::string(&tokenizer),
            ),
            (
                "tokenizer.ggml.eos_token_id".into(),
                4,
                6u32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.ggml.bos_token_id".into(),
                4,
                0u32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.ggml.seperator_token_id".into(),
                4,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.chat_template".into(),
                8,
                wire::string("{% for message in messages %}{{ message.content }}{% endfor %}"),
            ),
        ];
        self.bytes_with_extra_facts(None, &facts)
    }
    pub fn bytes_with_heads(&self, heads: Option<&[u32]>) -> Vec<u8> {
        self.bytes_with_extra_facts(heads, &[])
    }
    fn bytes_with_extra_facts(&self, heads: Option<&[u32]>, extra: &[wire::Fact]) -> Vec<u8> {
        let arch = if self.grouped {
            "qwen3next"
        } else if self.moe {
            "qwen35moe"
        } else {
            "qwen35"
        };
        let mut facts = vec![("general.architecture".into(), 8, wire::string(arch))];
        for (name, value) in [
            ("block_count", 5),
            ("embedding_length", H),
            ("context_length", 19),
            ("vocab_size", 7),
            ("feed_forward_length", if self.moe { 0 } else { 20 }),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", D),
            ("attention.value_length", D),
            ("rope.dimension_count", 2),
            ("ssm.group_count", HK),
            ("ssm.time_step_rank", HV),
            ("ssm.state_size", D),
            ("ssm.inner_size", HV * D),
            ("ssm.conv_kernel", self.kernel),
            ("full_attention_interval", 4),
        ] {
            facts.push((
                format!("{arch}.{name}"),
                4,
                (value as u32).to_le_bytes().to_vec(),
            ));
        }
        for (name, value) in [
            ("attention.layer_norm_rms_epsilon", 1e-6f32),
            ("rope.freq_base", 12345f32),
        ] {
            facts.push((format!("{arch}.{name}"), 6, value.to_le_bytes().to_vec()));
        }
        let mut a = 7u32.to_le_bytes().to_vec();
        a.extend(5u64.to_le_bytes());
        a.extend(SCHEDULE.map(u8::from));
        facts.push((format!("{arch}.attention.recurrent_layers"), 9, a));
        let mut a = 4u32.to_le_bytes().to_vec();
        a.extend(4u64.to_le_bytes());
        for v in [1u32, 0, 0, 0] {
            a.extend(v.to_le_bytes());
        }
        if !self.grouped {
            facts.push((format!("{arch}.rope.dimension_sections"), 9, a));
        }
        if self.moe {
            for (name, value) in [
                ("expert_count", 3u32),
                ("expert_used_count", 2),
                ("expert_feed_forward_length", 12),
                ("expert_shared_feed_forward_length", 10),
            ] {
                facts.push((format!("{arch}.{name}"), 4, value.to_le_bytes().to_vec()));
            }
        }
        if let Some(heads) = heads {
            assert_eq!(heads.len(), SCHEDULE.len());
            let mut array = 4u32.to_le_bytes().to_vec();
            array.extend((heads.len() as u64).to_le_bytes());
            for &head in heads {
                array.extend(head.to_le_bytes());
            }
            let field = format!("{arch}.attention.head_count");
            let fact = facts.iter_mut().find(|f| f.0 == field).unwrap();
            fact.1 = 9;
            fact.2 = array;
        }
        facts.extend_from_slice(extra);
        wire::container(&facts, &self.wire)
    }
    fn linear(&self, x: &[f32], name: &str, rows: usize) -> Vec<f32> {
        let w = &self.weights[name];
        (0..rows)
            .map(|r| {
                x.iter()
                    .enumerate()
                    .map(|(c, &v)| v * w[r * x.len() + c])
                    .sum()
            })
            .collect()
    }
    fn norm(&self, x: &[f32], name: &str) -> Vec<f32> {
        let inv = 1. / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-6).sqrt();
        x.iter()
            .zip(&self.weights[name])
            .map(|(&v, &w)| v * inv * w)
            .collect()
    }
    fn pair(
        &self,
        x: &[f32],
        stem: &str,
        a: &str,
        b: &str,
        merged: &str,
        widths: [usize; 2],
    ) -> (Vec<f32>, Vec<f32>) {
        let [na, nb] = widths;
        if self.grouped && self.wrong_grouped_halves && (a == "ssm_beta" || self.merged) {
            let name = if a == "ssm_beta" { "ssm_ba" } else { "ssm_in" };
            let v = self.linear(x, &format!("{stem}.{name}.weight"), na + nb);
            (v[..na].into(), v[na..].into())
        } else if self.grouped && a == "ssm_beta" {
            let v = self.linear(x, &format!("{stem}.ssm_ba.weight"), na + nb);
            let mut beta = vec![];
            let mut alpha = vec![];
            for group in 0..HK {
                let start = group * 2 * (HV / HK);
                beta.extend_from_slice(&v[start..start + HV / HK]);
                alpha.extend_from_slice(&v[start + HV / HK..start + 2 * (HV / HK)]);
            }
            (beta, alpha)
        } else if self.grouped && self.merged {
            let v = self.linear(x, &format!("{stem}.ssm_in.weight"), na + nb);
            let mut q = vec![];
            let mut k = vec![];
            let mut value = vec![];
            let mut gate = vec![];
            for group in 0..HK {
                let start = group * (2 * D + 2 * (HV / HK) * D);
                q.extend_from_slice(&v[start..start + D]);
                k.extend_from_slice(&v[start + D..start + 2 * D]);
                value.extend_from_slice(&v[start + 2 * D..start + 2 * D + (HV / HK) * D]);
                gate.extend_from_slice(
                    &v[start + 2 * D + (HV / HK) * D..start + 2 * D + 2 * (HV / HK) * D],
                );
            }
            q.extend(k);
            q.extend(value);
            (q, gate)
        } else if self.merged {
            let v = self.linear(x, &format!("{stem}.{merged}.weight"), na + nb);
            (v[..na].into(), v[na..].into())
        } else {
            (
                self.linear(x, &format!("{stem}.{a}.weight"), na),
                self.linear(x, &format!("{stem}.{b}.weight"), nb),
            )
        }
    }
    pub fn expected(
        &self,
        ids: &[i64],
        positions: &[i64],
        wrong_sigmoid: bool,
    ) -> BTreeMap<String, Vec<f32>> {
        let mut conv = vec![vec![0.; C * (self.kernel - 1)]; 5];
        let mut recurrence = vec![vec![0.; HV * D * D]; 5];
        let mut keys = vec![Vec::<Vec<f32>>::new(); 5];
        let mut values = keys.clone();
        let mut hidden = vec![];
        let mut logits = vec![];
        for (t, &id) in ids.iter().enumerate() {
            let mut x =
                self.weights["token_embd.weight"][id as usize * H..(id as usize + 1) * H].to_vec();
            for (i, &delta) in SCHEDULE.iter().enumerate() {
                let stem = format!("blk.{i}");
                let n = self.norm(&x, &format!("{stem}.attn_norm.weight"));
                let branch = if delta {
                    let (raw, z) = self.pair(
                        &n,
                        &stem,
                        "attn_qkv",
                        "attn_gate",
                        "attn_qkv_gate",
                        [C, HV * D],
                    );
                    let (b, a) = self.pair(
                        &n,
                        &stem,
                        "ssm_beta",
                        "ssm_alpha",
                        "ssm_beta_alpha",
                        [HV, HV],
                    );
                    let mut filtered = [0.; C];
                    for c in 0..C {
                        let kernel = self.kernel;
                        let history = kernel - 1;
                        let w = &self.weights[&format!("{stem}.ssm_conv1d.weight")]
                            [c * kernel..(c + 1) * kernel];
                        let mut sum = 0.;
                        for tap in 0..kernel {
                            sum += if tap < history {
                                conv[i][c * history + tap]
                            } else {
                                raw[c]
                            } * w[tap];
                        }
                        filtered[c] = silu(sum);
                        if history > 0 {
                            for j in 0..history - 1 {
                                conv[i][c * history + j] = conv[i][c * history + j + 1];
                            }
                            conv[i][c * history + history - 1] = raw[c];
                        }
                    }
                    let mut output = vec![0.; HV * D];
                    for head in 0..HV {
                        let stored = if self.grouped {
                            head
                        } else {
                            (head % (HV / HK)) * HK + head / (HV / HK)
                        };
                        let key_head = head / (HV / HK);
                        let qs = &filtered[key_head * D..(key_head + 1) * D];
                        let ks = &filtered[HK * D + key_head * D..HK * D + (key_head + 1) * D];
                        let qi = 1.
                            / (qs.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt()
                            / (D as f32).sqrt();
                        let ki = 1. / (ks.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                        let alpha =
                            a[stored] + self.weights[&format!("{stem}.ssm_dt.bias")][stored];
                        let softplus = alpha.max(0.) + (-alpha.abs()).exp().ln_1p();
                        let decay =
                            (self.weights[&format!("{stem}.ssm_a")][stored] * softplus).exp();
                        let beta = sigmoid(b[stored]);
                        for state in &mut recurrence[i][head * D * D..(head + 1) * D * D] {
                            *state *= decay;
                        }
                        for v in 0..D {
                            let predicted = (0..D)
                                .map(|k| recurrence[i][head * D * D + k * D + v] * ks[k] * ki)
                                .sum::<f32>();
                            let residual =
                                (filtered[2 * HK * D + stored * D + v] - predicted) * beta;
                            for k in 0..D {
                                recurrence[i][head * D * D + k * D + v] += ks[k] * ki * residual;
                            }
                        }
                        let core = (0..D)
                            .map(|v| {
                                (0..D)
                                    .map(|k| recurrence[i][head * D * D + k * D + v] * qs[k] * qi)
                                    .sum::<f32>()
                            })
                            .collect::<Vec<_>>();
                        let normalized = self.norm(&core, &format!("{stem}.ssm_norm.weight"));
                        for d in 0..D {
                            output[stored * D + d] = normalized[d]
                                * if wrong_sigmoid {
                                    sigmoid(z[stored * D + d])
                                } else {
                                    silu(z[stored * D + d])
                                };
                        }
                    }
                    self.linear(&output, &format!("{stem}.ssm_out.weight"), H)
                } else {
                    let qg = self.linear(&n, &format!("{stem}.attn_q.weight"), 2 * 2 * D);
                    let mut q = [0.; 2 * D];
                    let mut gate = [0.; 2 * D];
                    for h in 0..2 {
                        let norm = self.norm(
                            &qg[h * 2 * D..h * 2 * D + D],
                            &format!("{stem}.attn_q_norm.weight"),
                        );
                        q[h * D..(h + 1) * D].copy_from_slice(&norm);
                        gate[h * D..(h + 1) * D]
                            .copy_from_slice(&qg[h * 2 * D + D..(h + 1) * 2 * D]);
                    }
                    let k = self.linear(&n, &format!("{stem}.attn_k.weight"), D);
                    let mut k = self.norm(&k, &format!("{stem}.attn_k_norm.weight"));
                    let v = self.linear(&n, &format!("{stem}.attn_v.weight"), D);
                    // Actual prefix2 rotates first two features only; text axes coincide.
                    let (sin, cos) = (positions[t] as f32).sin_cos();
                    for h in 0..2 {
                        let (a, b) = (q[h * D], q[h * D + 1]);
                        q[h * D] = a * cos - b * sin;
                        q[h * D + 1] = b * cos + a * sin;
                    }
                    let (a, b) = (k[0], k[1]);
                    k[0] = a * cos - b * sin;
                    k[1] = b * cos + a * sin;
                    keys[i].push(k);
                    values[i].push(v);
                    let mut context = vec![0.; 2 * D];
                    for h in 0..2 {
                        let score = keys[i]
                            .iter()
                            .map(|k| {
                                (0..D).map(|d| q[h * D + d] * k[d]).sum::<f32>() / (D as f32).sqrt()
                            })
                            .collect::<Vec<_>>();
                        let max = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let prob = score.iter().map(|s| (s - max).exp()).collect::<Vec<_>>();
                        let sum = prob.iter().sum::<f32>();
                        for p in 0..=t {
                            for d in 0..D {
                                context[h * D + d] += prob[p] / sum * values[i][p][d];
                            }
                        }
                        for d in 0..D {
                            context[h * D + d] *= sigmoid(gate[h * D + d]);
                        }
                    }
                    self.linear(&context, &format!("{stem}.attn_output.weight"), H)
                };
                for j in 0..H {
                    x[j] += branch[j];
                }
                let n = self.norm(&x, &format!("{stem}.post_attention_norm.weight"));
                let ffn = if self.moe {
                    let router = self.linear(&n, &format!("{stem}.ffn_gate_inp.weight"), 3);
                    let max = router.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut prob = router.iter().map(|v| (v - max).exp()).collect::<Vec<_>>();
                    let sum = prob.iter().sum::<f32>();
                    for p in &mut prob {
                        *p /= sum;
                    }
                    let mut selected = [0usize, 1, 2];
                    selected.sort_by(|&a, &b| prob[b].total_cmp(&prob[a]).then(a.cmp(&b)));
                    let denominator = prob[selected[0]] + prob[selected[1]];
                    let mut out = vec![0.; H];
                    for &expert in &selected[..2] {
                        let mut activated = [0.; 12];
                        for row in 0..12 {
                            let (g, u) = if self.fused_experts {
                                let w = &self.weights[&format!("{stem}.ffn_gate_up_exps.weight")];
                                (
                                    (0..H)
                                        .map(|c| w[(expert * 24 + row) * H + c] * n[c])
                                        .sum::<f32>(),
                                    (0..H)
                                        .map(|c| w[(expert * 24 + 12 + row) * H + c] * n[c])
                                        .sum::<f32>(),
                                )
                            } else {
                                (
                                    (0..H)
                                        .map(|c| {
                                            self.weights[&format!("{stem}.ffn_gate_exps.weight")]
                                                [(expert * 12 + row) * H + c]
                                                * n[c]
                                        })
                                        .sum(),
                                    (0..H)
                                        .map(|c| {
                                            self.weights[&format!("{stem}.ffn_up_exps.weight")]
                                                [(expert * 12 + row) * H + c]
                                                * n[c]
                                        })
                                        .sum(),
                                )
                            };
                            activated[row] = silu(g) * u;
                        }
                        for (row, target) in out.iter_mut().enumerate() {
                            *target += (0..12)
                                .map(|c| {
                                    self.weights[&format!("{stem}.ffn_down_exps.weight")]
                                        [(expert * H + row) * 12 + c]
                                        * activated[c]
                                })
                                .sum::<f32>()
                                * prob[expert]
                                / denominator;
                        }
                    }
                    let g = self.linear(&n, &format!("{stem}.ffn_gate_shexp.weight"), 10);
                    let u = self.linear(&n, &format!("{stem}.ffn_up_shexp.weight"), 10);
                    let a = g
                        .iter()
                        .zip(u)
                        .map(|(&g, u)| silu(g) * u)
                        .collect::<Vec<_>>();
                    let shared = self.linear(&a, &format!("{stem}.ffn_down_shexp.weight"), H);
                    let gate = sigmoid(
                        n.iter()
                            .zip(&self.weights[&format!("{stem}.ffn_gate_inp_shexp.weight")])
                            .map(|(&a, &b)| a * b)
                            .sum(),
                    );
                    for j in 0..H {
                        out[j] += shared[j] * gate;
                    }
                    out
                } else {
                    let g = self.linear(&n, &format!("{stem}.ffn_gate.weight"), 20);
                    let u = self.linear(&n, &format!("{stem}.ffn_up.weight"), 20);
                    self.linear(
                        &g.iter()
                            .zip(u)
                            .map(|(&g, u)| silu(g) * u)
                            .collect::<Vec<_>>(),
                        &format!("{stem}.ffn_down.weight"),
                        H,
                    )
                };
                for j in 0..H {
                    x[j] += ffn[j];
                }
            }
            let n = self.norm(&x, "output_norm.weight");
            hidden.extend(&n);
            logits.extend(self.linear(&n, "output.weight", 7));
        }
        let mut out = BTreeMap::from([
            ("logits".into(), logits),
            ("last_hidden_state".into(), hidden),
        ]);
        for (i, &delta) in SCHEDULE.iter().enumerate() {
            if delta {
                out.insert(format!("present_state.{i}.gdn_conv"), conv[i].clone());
                out.insert(
                    format!("present_state.{i}.gdn_recurrent"),
                    recurrence[i].clone(),
                );
            } else {
                out.insert(
                    format!("present.{i}.key"),
                    keys[i].iter().flatten().copied().collect(),
                );
                out.insert(
                    format!("present.{i}.value"),
                    values[i].iter().flatten().copied().collect(),
                );
            }
        }
        out
    }
}
