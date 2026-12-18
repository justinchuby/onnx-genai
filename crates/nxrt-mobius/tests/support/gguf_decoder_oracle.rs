// Independent authored scalar GGUF decoder oracle shared by production-route tests.
use std::collections::BTreeMap;
mod wire {
    include!("build_gguf_lora.rs");
}
#[derive(Clone, Copy)]
#[allow(
    dead_code,
    reason = "Shared oracle activation cases are selected by individual integration fixtures."
)]
pub enum PlainActivation {
    ReluSquared,
    Relu,
    Silu,
}
/// Explicit scalar residual topology; counterfactuals select another complete topology.
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(
    dead_code,
    reason = "Shared scalar topologies are selected by individual integration fixtures."
)]
pub enum ResidualLayout {
    Sequential,
    ParallelDualNorm,
    ParallelSharedNorm,
    SequentialSharedNorm,
}
/// Centered Q/K normalization and its source-sensitive counterfactuals.
#[derive(Clone, Copy)]
#[allow(
    dead_code,
    reason = "Shared scalar Q/K controls are selected by individual integration fixtures."
)]
pub enum QkLayerNorm {
    PerHead,
    QueryOnly,
    KeyOnly,
    Flattened,
    SharedHeadScale,
}
#[derive(Clone)]
pub struct Fixture {
    pub query_heads: Option<usize>,
    pub layer_windows: Option<Vec<Option<usize>>>,
    pub attention_scale: Option<f32>,
    pub attention_softcap: Option<f32>,
    pub final_softcap: Option<f32>,
    pub post_attention_norm: bool,
    pub post_ffn_norm: bool,
    pub kv_heads: usize,
    pub rotary_width: Option<usize>,
    pub feed_forward_width: Option<usize>,
    pub residual_layout: ResidualLayout,
    pub layer_norm: bool,
    /// Actual normalization without original affine source roles.
    pub non_affine_norm: bool,
    pub qkv_clip: Option<f32>,
    /// Mathematical wrong-order control only; original callers keep false.
    pub qkv_clip_after_rotary_control: bool,
    pub skip_normalization_control: bool,
    pub missing_ffn_residual_control: bool,
    pub plain_mlp: bool,
    /// None preserves the existing independent tanh-GELU plain-MLP oracle.
    pub plain_activation: Option<PlainActivation>,
    pub attention_window: Option<usize>,
    pub hidden: usize,
    pub vocab: usize,
    pub head_dims: Vec<usize>,
    /// Independent scalar pairing; existing callers retain adjacent pairs.
    pub rotary_split_half: bool,
    /// Independent scalar frequency divisors and rotating-prefix magnitude.
    /// Existing callers retain no factors and exact unit sine/cosine scale.
    pub rotary_frequency_factors: Option<Vec<f32>>,
    pub rotary_cos_sin_scale: f32,
    pub embedding_gain: f32,
    pub residual_gain: f32,
    pub logits_gain: f32,
    pub gelu_tanh: bool,
    /// Independent structural oracle switch. Existing callers have no Q/K norms.
    pub per_head_qk_norm: bool,
    pub qk_layer_norm: Option<QkLayerNorm>,
    pub identity_pre_norm: bool,
    pub full_qk_norm: bool,
    pub full_qk_per_head_control: bool,
    /// Independent routed FFN oracle: (declared experts, selected experts).
    pub routed_experts: Option<(usize, usize)>,
    pub weights: BTreeMap<String, Vec<f32>>,
    pub wire: Vec<wire::Tensor>,
}
impl Fixture {
    pub fn new(hidden: usize, head_dims: Vec<usize>) -> Self {
        Self::with_vocab(hidden, head_dims, 7)
    }
    pub fn with_vocab(hidden: usize, head_dims: Vec<usize>, vocab: usize) -> Self {
        let mut f = Self {
            query_heads: None,
            layer_windows: None,
            attention_scale: None,
            attention_softcap: None,
            final_softcap: None,
            post_attention_norm: false,
            post_ffn_norm: false,
            kv_heads: 1,
            rotary_width: None,
            feed_forward_width: None,
            residual_layout: ResidualLayout::Sequential,
            layer_norm: false,
            non_affine_norm: false,
            qkv_clip: None,
            qkv_clip_after_rotary_control: false,
            skip_normalization_control: false,
            missing_ffn_residual_control: false,
            plain_mlp: false,
            plain_activation: None,
            attention_window: None,
            hidden,
            vocab,
            head_dims,
            rotary_split_half: false,
            rotary_frequency_factors: None,
            rotary_cos_sin_scale: 1.,
            embedding_gain: 1.,
            residual_gain: 1.,
            logits_gain: 1.,
            gelu_tanh: false,
            per_head_qk_norm: false,
            qk_layer_norm: None,
            identity_pre_norm: false,
            full_qk_norm: false,
            full_qk_per_head_control: false,
            routed_experts: None,
            weights: BTreeMap::new(),
            wire: vec![],
        };
        f.add("token_embd.weight".into(), &[f.vocab, f.hidden], false);
        f.add("output.weight".into(), &[f.vocab, f.hidden], false);
        f.add("output_norm.weight".into(), &[f.hidden], true);
        for i in 0..f.head_dims.len() {
            let d = f.head_dims[i];
            for role in ["attn_norm", "ffn_norm"] {
                f.add(format!("blk.{i}.{role}.weight"), &[f.hidden], true);
            }
            for (role, rows, cols) in [
                ("attn_q", f.hidden, f.hidden),
                ("attn_k", d, f.hidden),
                ("attn_v", d, f.hidden),
                ("attn_output", f.hidden, f.hidden),
                ("ffn_gate", 2 * f.hidden, f.hidden),
                ("ffn_up", 2 * f.hidden, f.hidden),
                ("ffn_down", f.hidden, 2 * f.hidden),
            ] {
                f.add(format!("blk.{i}.{role}.weight"), &[rows, cols], false);
            }
        }
        f
    }
    fn add(&mut self, name: String, shape: &[usize], norm: bool) {
        let seed = self.weights.len();
        let values = (0..shape.iter().product())
            .map(|i| {
                if norm {
                    1.0
                } else {
                    ((i * 13 + seed * 7) % 31) as f32 / 50.0 - 0.3
                }
            })
            .collect::<Vec<_>>();
        self.wire.push((
            name.clone(),
            0,
            shape.iter().map(|&d| d as u64).collect(),
            values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ));
        self.weights.insert(name, values);
    }
    fn linear(&self, x: &[f32], name: &str, rows: usize) -> Vec<f32> {
        let w = &self.weights[name];
        let cols = x.len();
        let bias = name
            .strip_suffix(".weight")
            .and_then(|stem| self.weights.get(&format!("{stem}.bias")));
        (0..rows)
            .map(|r| {
                let value = (0..cols).map(|c| w[r * cols + c] * x[c]).sum::<f32>();
                if let Some(bias) = bias {
                    value + bias[r]
                } else {
                    value
                }
            })
            .collect()
    }
    fn routed_ffn(&self, x: &[f32], stem: &str, experts: usize, selected: usize) -> Vec<f32> {
        let router = self.linear(x, &format!("{stem}.ffn_gate_inp.weight"), experts);
        let max = router.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probabilities = router.iter().map(|v| (v - max).exp()).collect::<Vec<_>>();
        let sum = probabilities.iter().sum::<f32>();
        for p in &mut probabilities {
            *p /= sum;
        }
        let mut ids = (0..experts).collect::<Vec<_>>();
        ids.sort_by(|&a, &b| {
            probabilities[b]
                .total_cmp(&probabilities[a])
                .then(a.cmp(&b))
        });
        ids.truncate(selected);
        let divisor = ids
            .iter()
            .map(|&i| probabilities[i])
            .sum::<f32>()
            .max(6.103_515_6e-5);
        let gates = &self.weights[&format!("{stem}.ffn_gate_exps.weight")];
        let ups = &self.weights[&format!("{stem}.ffn_up_exps.weight")];
        let downs = &self.weights[&format!("{stem}.ffn_down_exps.weight")];
        let width = gates.len() / experts / x.len();
        let mut output = vec![0.; x.len()];
        for id in ids {
            let mut activation = vec![0.; width];
            for i in 0..width {
                let gate = (0..x.len())
                    .map(|j| gates[(id * width + i) * x.len() + j] * x[j])
                    .sum::<f32>();
                let up = (0..x.len())
                    .map(|j| ups[(id * width + i) * x.len() + j] * x[j])
                    .sum::<f32>();
                activation[i] = gate / (1. + (-gate).exp()) * up;
            }
            for (j, out) in output.iter_mut().enumerate() {
                let expert = (0..width)
                    .map(|i| downs[(id * x.len() + j) * width + i] * activation[i])
                    .sum::<f32>();
                *out += expert * (probabilities[id] / divisor);
            }
        }
        output
    }
    fn norm(x: &[f32]) -> Vec<f32> {
        let scale = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 0.00001).sqrt();
        x.iter().map(|v| v / scale).collect()
    }
    fn weighted_norm(&self, values: &[f32], scale: &str) -> Vec<f32> {
        if self.skip_normalization_control {
            return values.to_vec();
        }
        let units = if self.layer_norm {
            let mean = values.iter().sum::<f32>() / values.len() as f32;
            let variance =
                values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / values.len() as f32;
            values
                .iter()
                .map(|v| (v - mean) / (variance + 0.00001).sqrt())
                .collect::<Vec<_>>()
        } else {
            Self::norm(values)
        };
        if self.non_affine_norm {
            return units;
        }
        let bias = scale
            .strip_suffix(".weight")
            .and_then(|stem| self.weights.get(&format!("{stem}.bias")));
        units
            .into_iter()
            .zip(&self.weights[scale])
            .enumerate()
            .map(|(i, (value, scale))| bias.map_or(value * scale, |v| value * scale + v[i]))
            .collect()
    }
    pub fn reference(
        &self,
        ids: &[usize],
        factor: f32,
        cache_dtype: i32,
    ) -> BTreeMap<String, Vec<f32>> {
        let positions = (0..ids.len())
            .map(|position| position as i64)
            .collect::<Vec<_>>();
        self.reference_positions(ids, &positions, factor, cache_dtype)
    }
    /// RoPE positions are independent of physical cache append/local-mask indices.
    pub fn reference_positions(
        &self,
        ids: &[usize],
        positions: &[i64],
        factor: f32,
        cache_dtype: i32,
    ) -> BTreeMap<String, Vec<f32>> {
        assert_eq!(ids.len(), positions.len());
        self.reference_with_coordinates(ids, factor, cache_dtype, |row, _| positions[row])
    }

    pub fn reference_with_coordinates(
        &self,
        ids: &[usize],
        factor: f32,
        cache_dtype: i32,
        coordinate: impl Fn(usize, usize) -> i64,
    ) -> BTreeMap<String, Vec<f32>> {
        let h = self.hidden;
        let mut xs = ids
            .iter()
            .map(|&id| {
                self.weights["token_embd.weight"][id * h..(id + 1) * h]
                    .iter()
                    .map(|v| v * self.embedding_gain)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut outputs = BTreeMap::new();
        for (layer, &d) in self.head_dims.iter().enumerate() {
            let stem = format!("blk.{layer}");
            let nh = self.query_heads.unwrap_or(h / d);
            let query_width = nh * d;
            let kh = self.kv_heads;
            assert!(kh > 0 && nh.is_multiple_of(kh));
            let rotary = self.rotary_width.unwrap_or(d);
            let mut normalized_inputs = Vec::new();
            let mut qs = vec![];
            let mut ks = vec![];
            let mut vs = vec![];
            for (position, x) in xs.iter().enumerate() {
                let normalized = if self.identity_pre_norm {
                    x.clone()
                } else {
                    self.weighted_norm(x, &format!("{stem}.attn_norm.weight"))
                };
                normalized_inputs.push(normalized.clone());
                let mut q = self.linear(&normalized, &format!("{stem}.attn_q.weight"), query_width);
                let mut k = self.linear(&normalized, &format!("{stem}.attn_k.weight"), kh * d);
                let mut v = self.linear(&normalized, &format!("{stem}.attn_v.weight"), kh * d);
                if let Some(limit) = self
                    .qkv_clip
                    .filter(|_| !self.qkv_clip_after_rotary_control)
                {
                    for values in [&mut q, &mut k, &mut v] {
                        for value in values {
                            *value = value.clamp(-limit, limit);
                        }
                    }
                }
                if self.full_qk_norm && !self.skip_normalization_control {
                    for (values, kind) in [(&mut q, "q"), (&mut k, "k")] {
                        let scales = &self.weights[&format!("{stem}.attn_{kind}_norm.weight")];
                        assert_eq!(scales.len(), values.len());
                        let units = if self.full_qk_per_head_control {
                            values
                                .chunks_exact(d)
                                .flat_map(Self::norm)
                                .collect::<Vec<_>>()
                        } else {
                            Self::norm(values)
                        };
                        for ((value, unit), scale) in values.iter_mut().zip(units).zip(scales) {
                            *value = unit * scale;
                        }
                    }
                }
                if self.per_head_qk_norm && !self.skip_normalization_control {
                    for (values, kind) in [(&mut q, "q"), (&mut k, "k")] {
                        let scales = &self.weights[&format!("{stem}.attn_{kind}_norm.weight")];
                        assert_eq!(scales.len(), d);
                        for head in values.chunks_exact_mut(d) {
                            let normalized = Self::norm(head);
                            for ((value, unit), scale) in
                                head.iter_mut().zip(normalized).zip(scales)
                            {
                                *value = unit * scale;
                            }
                        }
                    }
                }
                if let Some(layout) = self
                    .qk_layer_norm
                    .filter(|_| !self.skip_normalization_control)
                {
                    for (values, kind) in [(&mut q, "q"), (&mut k, "k")] {
                        if matches!(
                            (layout, kind),
                            (QkLayerNorm::QueryOnly, "k") | (QkLayerNorm::KeyOnly, "q")
                        ) {
                            continue;
                        }
                        let scales = &self.weights[&format!("{stem}.attn_{kind}_norm.weight")];
                        assert_eq!(scales.len(), values.len());
                        let width = match layout {
                            QkLayerNorm::Flattened => values.len(),
                            _ => d,
                        };
                        for (head, scale) in values
                            .chunks_exact_mut(width)
                            .zip(scales.chunks_exact(width))
                        {
                            let scale = match layout {
                                QkLayerNorm::SharedHeadScale => &scales[..d],
                                _ => scale,
                            };
                            let mean = head.iter().sum::<f32>() / width as f32;
                            let variance =
                                head.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>()
                                    / width as f32;
                            for (x, scale) in head.iter_mut().zip(scale) {
                                *x = (*x - mean) / (variance + 0.00001).sqrt() * scale;
                            }
                        }
                    }
                }
                for values in [&mut q, &mut k] {
                    for head in values.chunks_exact_mut(d) {
                        for pair in 0..rotary / 2 {
                            let mut angle = coordinate(position, pair) as f32
                                * 10000f32.powf(-2.0 * pair as f32 / rotary as f32)
                                / factor;
                            if let Some(factors) = &self.rotary_frequency_factors {
                                assert_eq!(factors.len(), rotary / 2);
                                angle /= factors[pair];
                            }
                            let (sin, cos) = angle.sin_cos();
                            let (sin, cos) = if self.rotary_cos_sin_scale == 1. {
                                (sin, cos)
                            } else {
                                (
                                    sin * self.rotary_cos_sin_scale,
                                    cos * self.rotary_cos_sin_scale,
                                )
                            };
                            let (left, right) = if self.rotary_split_half {
                                (pair, pair + rotary / 2)
                            } else {
                                (2 * pair, 2 * pair + 1)
                            };
                            let a = head[left];
                            let b = head[right];
                            head[left] = a * cos - b * sin;
                            head[right] = a * sin + b * cos;
                        }
                    }
                }
                if let Some(limit) = self.qkv_clip.filter(|_| self.qkv_clip_after_rotary_control) {
                    for values in [&mut q, &mut k, &mut v] {
                        for value in values {
                            *value = value.clamp(-limit, limit);
                        }
                    }
                }
                // Match the declared storage boundary before attention, including
                // newly produced K/V. Rounding only the returned cache would make
                // prefill and incremental decode use different attention operands.
                let round = |value| match cache_dtype {
                    1 => value,
                    10 => half::f16::from_f32(value).to_f32(),
                    16 => half::bf16::from_f32(value).to_f32(),
                    _ => panic!("unsupported fixture cache dtype: {cache_dtype:?}"),
                };
                qs.push(q);
                ks.push(k.into_iter().map(round).collect::<Vec<_>>());
                vs.push(v.into_iter().map(round).collect::<Vec<_>>());
            }
            let cache = |rows: &[Vec<f32>]| {
                (0..kh)
                    .flat_map(|head| {
                        rows.iter()
                            .flat_map(move |row| row[head * d..(head + 1) * d].iter().copied())
                    })
                    .collect::<Vec<_>>()
            };
            outputs.insert(format!("present.{layer}.key"), cache(&ks));
            outputs.insert(format!("present.{layer}.value"), cache(&vs));
            for t in 0..ids.len() {
                let mut attended = vec![0f32; query_width];
                for head in 0..nh {
                    let kv_head = head / (nh / kh);
                    let window = self
                        .layer_windows
                        .as_ref()
                        .map_or(self.attention_window, |windows| windows[layer]);
                    let start = window.map_or(0, |width| (t + 1).saturating_sub(width));
                    let mut scores = (start..=t)
                        .map(|j| {
                            let dot = (0..d)
                                .map(|c| qs[t][head * d + c] * ks[j][kv_head * d + c])
                                .sum::<f32>();
                            let score = self
                                .attention_scale
                                .map_or_else(|| dot / (d as f32).sqrt(), |scale| dot * scale);
                            self.attention_softcap
                                .map_or(score, |cap| cap * (score / cap).tanh())
                        })
                        .collect::<Vec<_>>();
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    for x in &mut scores {
                        *x = (*x - max).exp();
                    }
                    let sum = scores.iter().sum::<f32>();
                    for c in 0..d {
                        attended[head * d + c] = (start..=t)
                            .map(|j| scores[j - start] / sum * vs[j][kv_head * d + c])
                            .sum();
                    }
                }
                let attn = self.linear(&attended, &format!("{stem}.attn_output.weight"), h);
                let attn = if self.post_attention_norm {
                    self.weighted_norm(&attn, &format!("{stem}.post_attention_norm.weight"))
                } else {
                    attn
                };
                let residual = xs[t]
                    .iter()
                    .zip(&attn)
                    .map(|(&a, &b)| a + b * self.residual_gain)
                    .collect::<Vec<_>>();
                let n = if self.identity_pre_norm {
                    residual.clone()
                } else {
                    match self.residual_layout {
                        ResidualLayout::ParallelDualNorm => {
                            self.weighted_norm(&xs[t], &format!("{stem}.ffn_norm.weight"))
                        }
                        ResidualLayout::ParallelSharedNorm => normalized_inputs[t].clone(),
                        ResidualLayout::SequentialSharedNorm => {
                            self.weighted_norm(&residual, &format!("{stem}.attn_norm.weight"))
                        }
                        ResidualLayout::Sequential => {
                            self.weighted_norm(&residual, &format!("{stem}.ffn_norm.weight"))
                        }
                    }
                };
                let down = if let Some((experts, selected)) = self.routed_experts {
                    self.routed_ffn(&n, &stem, experts, selected)
                } else if self.plain_mlp {
                    let up = self.linear(
                        &n,
                        &format!("{stem}.ffn_up.weight"),
                        self.feed_forward_width.unwrap_or(2 * h),
                    );
                    let activated = up
                        .into_iter()
                        .map(|x| match self.plain_activation {
                            Some(PlainActivation::ReluSquared) => x.max(0.).powi(2),
                            Some(PlainActivation::Relu) => x.max(0.),
                            Some(PlainActivation::Silu) => x / (1. + (-x).exp()),
                            None => {
                                0.5 * x
                                    * (1.
                                        + (std::f32::consts::FRAC_2_PI.sqrt()
                                            * x
                                            * (1. + 0.044715 * x * x))
                                            .tanh())
                            }
                        })
                        .collect::<Vec<_>>();
                    self.linear(&activated, &format!("{stem}.ffn_down.weight"), h)
                } else {
                    let gate = self.linear(
                        &n,
                        &format!("{stem}.ffn_gate.weight"),
                        self.feed_forward_width.unwrap_or(2 * h),
                    );
                    let up = self.linear(
                        &n,
                        &format!("{stem}.ffn_up.weight"),
                        self.feed_forward_width.unwrap_or(2 * h),
                    );
                    let product = gate
                        .iter()
                        .zip(up)
                        .map(|(&g, u)| {
                            let activated = if self.gelu_tanh {
                                0.5 * g
                                    * (1.
                                        + (std::f32::consts::FRAC_2_PI.sqrt()
                                            * g
                                            * (1. + 0.044715 * g * g))
                                            .tanh())
                            } else {
                                g / (1.0 + (-g).exp())
                            };
                            activated * u
                        })
                        .collect::<Vec<_>>();
                    self.linear(&product, &format!("{stem}.ffn_down.weight"), h)
                };
                let down = if self.post_ffn_norm {
                    self.weighted_norm(&down, &format!("{stem}.post_ffw_norm.weight"))
                } else {
                    down
                };
                xs[t] = if self.missing_ffn_residual_control {
                    down.iter().map(|v| v * self.residual_gain).collect()
                } else if matches!(
                    self.residual_layout,
                    ResidualLayout::ParallelDualNorm | ResidualLayout::ParallelSharedNorm
                ) {
                    xs[t]
                        .iter()
                        .zip(attn)
                        .zip(down)
                        .map(|((&x, a), f)| x + (a + f))
                        .collect()
                } else {
                    residual
                        .iter()
                        .zip(down)
                        .map(|(&a, b)| a + b * self.residual_gain)
                        .collect()
                };
            }
        }
        let hidden = xs
            .iter()
            .map(|x| self.weighted_norm(x, "output_norm.weight"))
            .collect::<Vec<_>>();
        let output_name = if self.weights.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        outputs.insert(
            "logits".into(),
            hidden
                .iter()
                .flat_map(|x| {
                    self.linear(
                        x,
                        output_name,
                        self.weights[output_name].len() / self.hidden,
                    )
                    .into_iter()
                    .map(|value| {
                        let value = value * self.logits_gain;
                        self.final_softcap
                            .map_or(value, |cap| cap * (value / cap).tanh())
                    })
                    .collect::<Vec<_>>()
                })
                .collect(),
        );
        outputs.insert(
            "last_hidden_state".into(),
            hidden.into_iter().flatten().collect(),
        );
        outputs
    }
}
