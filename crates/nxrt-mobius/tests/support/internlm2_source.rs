// Authored raw HF-grouped arrays are converted once into original canonical GGUF.
// This is independent fixture/reference code, never a production weight rewrite.
pub struct Internlm2Source {
    pub canonical: Fixture,
    pub raw_grouped: BTreeMap<String, Vec<f32>>,
    pub query_heads: usize,
    pub bias: bool,
}
fn permute_rows(raw: &[f32], heads: usize, width: usize, columns: usize) -> Vec<f32> {
    assert_eq!(raw.len(), heads * width * columns);
    assert!(width.is_multiple_of(2));
    let mut converted = vec![0.; raw.len()];
    for head in 0..heads {
        for pair in 0..width / 2 {
            for half in 0..2 {
                let src = (head * width + half * (width / 2) + pair) * columns;
                let dst = (head * width + 2 * pair + half) * columns;
                converted[dst..dst + columns].copy_from_slice(&raw[src..src + columns]);
            }
        }
    }
    converted
}
fn inverse_rows(converted: &[f32], heads: usize, width: usize, columns: usize) -> Vec<f32> {
    let mut raw = vec![0.; converted.len()];
    for head in 0..heads {
        for pair in 0..width / 2 {
            for half in 0..2 {
                let dst = (head * width + half * (width / 2) + pair) * columns;
                let src = (head * width + 2 * pair + half) * columns;
                raw[dst..dst + columns].copy_from_slice(&converted[src..src + columns]);
            }
        }
    }
    raw
}
impl Fixture {
    fn internlm2_set(&mut self, name: String, shape: &[usize], values: Vec<f32>) {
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
impl Internlm2Source {
    pub fn new(
        hidden: usize,
        heads: usize,
        kv: usize,
        width: usize,
        ff: usize,
        bias: bool,
    ) -> Self {
        assert_eq!(hidden, heads * width);
        assert!(heads.is_multiple_of(kv));
        let mut f = Fixture::new(hidden, vec![width, width]);
        f.query_heads = Some(heads);
        f.kv_heads = kv;
        f.feed_forward_width = Some(ff);
        f.rotary_split_half = false;
        let mut raw_grouped = BTreeMap::new();
        for layer in 0..2 {
            let stem = format!("blk.{layer}");
            for (kind, rows, columns) in [
                ("attn_k", kv * width, hidden),
                ("attn_v", kv * width, hidden),
                ("ffn_gate", ff, hidden),
                ("ffn_up", ff, hidden),
                ("ffn_down", hidden, ff),
            ] {
                let name = format!("{stem}.{kind}.weight");
                f.weights.remove(&name);
                f.wire.retain(|tensor| tensor.0 != name);
                f.add(name, &[rows, columns], false);
            }
            for kind in ["attn_norm", "ffn_norm"] {
                let name = format!("{stem}.{kind}.weight");
                let values = (0..hidden)
                    .map(|i| 0.75 + ((i * 7 + layer * 3) % 19) as f32 * 0.03)
                    .collect();
                f.internlm2_set(name, &[hidden], values);
            }
            // Construct actual raw per-KV-group [Q-per-KV+2,D,H] source order.
            let q = f.weights[&format!("{stem}.attn_q.weight")].clone();
            let k = f.weights[&format!("{stem}.attn_k.weight")].clone();
            let v = f.weights[&format!("{stem}.attn_v.weight")].clone();
            let mut grouped = vec![];
            for group in 0..kv {
                let qstart = group * (heads / kv) * width * hidden;
                grouped.extend_from_slice(&q[qstart..qstart + (heads / kv) * width * hidden]);
                grouped.extend_from_slice(&k[group * width * hidden..(group + 1) * width * hidden]);
                grouped.extend_from_slice(&v[group * width * hidden..(group + 1) * width * hidden]);
            }
            raw_grouped.insert(stem.clone(), grouped);
            // Canonical GGUF is separate and already Q/K-permuted by converter.
            f.internlm2_set(
                format!("{stem}.attn_q.weight"),
                &[heads * width, hidden],
                permute_rows(&q, heads, width, hidden),
            );
            f.internlm2_set(
                format!("{stem}.attn_k.weight"),
                &[kv * width, hidden],
                permute_rows(&k, kv, width, hidden),
            );
            if bias {
                for (kind, nh) in [("q", heads), ("k", kv), ("v", kv)] {
                    let values = (0..nh * width)
                        .map(|i| ((i * 5 + layer * 11) % 17) as f32 * 0.012 - 0.08)
                        .collect::<Vec<_>>();
                    let values = if kind == "v" {
                        values
                    } else {
                        permute_rows(&values, nh, width, 1)
                    };
                    f.internlm2_set(format!("{stem}.attn_{kind}.bias"), &[nh * width], values);
                }
            }
        }
        Self {
            canonical: f,
            raw_grouped,
            query_heads: heads,
            bias,
        }
    }
    pub fn bytes(&self, fused: bool, factor: f32) -> Vec<u8> {
        self.bytes_extra(fused, factor, &[])
    }
    /// Explicit authored seven-token Engine fixture; default source bytes are unchanged.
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
                        tensors.retain(|tensor| tensor.0 != name);
                    }
                    let rows = (self.query_heads + 2 * f.kv_heads) * f.head_dims[layer];
                    let shape = if suffix == "weight" {
                        vec![rows as u64, f.hidden as u64]
                    } else {
                        vec![rows as u64]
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
        let mut facts = vec![("general.architecture".into(), 8, wire::string("internlm2"))];
        for (name, value) in [
            ("block_count", f.head_dims.len()),
            ("embedding_length", f.hidden),
            ("context_length", 19),
            ("vocab_size", f.vocab),
            ("feed_forward_length", f.feed_forward_width.unwrap()),
            ("attention.head_count", self.query_heads),
            ("attention.head_count_kv", f.kv_heads),
        ] {
            facts.push((
                format!("internlm2.{name}"),
                4,
                (value as u32).to_le_bytes().to_vec(),
            ));
        }
        facts.push((
            "internlm2.attention.layer_norm_rms_epsilon".into(),
            6,
            0.00001f32.to_le_bytes().to_vec(),
        ));
        facts.push((
            "internlm2.rope.freq_base".into(),
            6,
            10000f32.to_le_bytes().to_vec(),
        ));
        if factor != 1. {
            facts.push((
                "internlm2.rope.scaling.type".into(),
                8,
                wire::string("linear"),
            ));
            facts.push((
                "internlm2.rope.scaling.factor".into(),
                6,
                factor.to_le_bytes().to_vec(),
            ));
        }
        facts.extend_from_slice(extra);
        wire::container(&facts, &tensors)
    }
    pub fn without_qk_permutation(&self) -> Fixture {
        let mut wrong = self.canonical.clone();
        for layer in 0..wrong.head_dims.len() {
            let width = wrong.head_dims[layer];
            for (kind, heads) in [("q", self.query_heads), ("k", wrong.kv_heads)] {
                let name = format!("blk.{layer}.attn_{kind}.weight");
                let values = inverse_rows(&wrong.weights[&name], heads, width, wrong.hidden);
                wrong.internlm2_set(name, &[heads * width, wrong.hidden], values);
            }
        }
        wrong
    }
    pub fn grouped_as_contiguous(&self) -> Fixture {
        let mut wrong = self.canonical.clone();
        for layer in 0..wrong.head_dims.len() {
            let raw = &self.raw_grouped[&format!("blk.{layer}")];
            let width = wrong.head_dims[layer];
            let mut offset = 0;
            for (kind, heads) in [
                ("q", self.query_heads),
                ("k", wrong.kv_heads),
                ("v", wrong.kv_heads),
            ] {
                let count = heads * width * wrong.hidden;
                let values = raw[offset..offset + count].to_vec();
                offset += count;
                wrong.internlm2_set(
                    format!("blk.{layer}.attn_{kind}.weight"),
                    &[heads * width, wrong.hidden],
                    values,
                );
            }
        }
        wrong
    }
}
