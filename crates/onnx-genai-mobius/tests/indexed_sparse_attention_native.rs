//! Native complete indexer->causal ranks->physical mask->Attention equations.
use onnx_genai_mobius::{
    builder::{GraphBuilder, Limits, Module, Parameter},
    component::TensorBinding,
    nn::{
        CompressionCountLayout, IndexProjectionWeights, IndexedSparseAttention,
        IndexedSparseAttentionConfig, IndexedSparseAttentionInputs, PooledKeyIndexer,
        PooledKeyIndexerConfig, PooledKeyIndexerInputs, PooledKeyIndexerWeights,
    },
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::KeyedWeightFile;
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::collections::BTreeMap;
const T: usize = 8;
const H: usize = 2;
const HEADS: usize = 2;
const D: usize = 2;
const R: usize = 2;
const G: usize = 2;
const EPS: f32 = 0.003;
struct Fixture {
    batch: usize,
    packed: bool,
    weights: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    hidden: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    boundaries: Vec<Vec<i64>>,
}
struct Expected {
    context: Vec<f32>,
    keys: Vec<f32>,
    tail: Vec<f32>,
    physical: Vec<i64>,
    visible: Vec<u8>,
    counts: Vec<i64>,
    starts: Vec<i64>,
    pools: usize,
}
impl Fixture {
    fn new(packed: bool) -> Self {
        let batch = if packed { 1 } else { 2 };
        let weights = BTreeMap::from([
            (
                "qk".into(),
                (
                    vec![(HEADS + 1) * D, H],
                    vec![
                        0.8, -0.3, -0.2, 0.7, -0.6, 0.5, 0.9, 0.1, 0.4, 0.8, -0.7, 0.3,
                    ],
                ),
            ),
            ("qn".into(), (vec![D], vec![0.7, 1.3])),
            ("kn".into(), (vec![D], vec![1.2, 0.9])),
        ]);
        let hidden = (0..batch * T * H)
            .map(|i| ((i * 7 % 23) as f32 - 11.) * 0.19 + 0.07)
            .collect();
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        for b in 0..batch {
            for t in 0..T {
                let angle = (t * t + 3 * b + 1) as f32 * 0.37;
                cos.extend([angle.cos(); R]);
                sin.extend([angle.sin(); R]);
            }
        }
        let q = (0..batch * T * HEADS * D)
            .map(|i| ((i * 3 % 17) as f32 - 8.) * 0.13)
            .collect();
        let k = (0..batch * T * D)
            .map(|i| ((i * 5 % 19) as f32 - 9.) * 0.17)
            .collect();
        let v = (0..batch * T * D)
            .map(|i| ((i * 11 % 31) as f32 - 15.) * 0.23)
            .collect();
        let boundaries = if packed {
            vec![vec![0, 1, 2, 3, 4, 7, 8, 9, 10]]
        } else {
            vec![(0..=T as i64).collect(), vec![0, 0, 0, 1, 2, 2, 3, 4, 5]]
        };
        Self {
            batch,
            packed,
            weights,
            hidden,
            cos,
            sin,
            q,
            k,
            v,
            boundaries,
        }
    }
    fn p(&self, name: &str) -> Parameter {
        let shape = self.weights[name].0.clone();
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: DataType::Float32,
            storage_shape: shape.clone(),
            logical_shape: shape,
            packed_format: None,
        })
    }
    fn module(&self) -> IndexedSparseAttention {
        let indexer = PooledKeyIndexer::new(
            PooledKeyIndexerConfig {
                hidden: H,
                query_heads: HEADS,
                head_width: D,
                rotary_width: R,
                group_size: G,
                dtype: DataType::Float32,
                norm_epsilon: EPS,
                count_layout: if self.packed {
                    CompressionCountLayout::Packed
                } else {
                    CompressionCountLayout::Batched
                },
            },
            PooledKeyIndexerWeights {
                projection: IndexProjectionWeights::Concatenated(self.p("qk")),
                query_norm: self.p("qn"),
                key_norm: self.p("kn"),
            },
        )
        .unwrap();
        IndexedSparseAttention::new(
            indexer,
            IndexedSparseAttentionConfig {
                query_heads: HEADS,
                kv_heads: 1,
                head_width: D,
                token_budget: 2,
                attention_scale: 1. / (D as f32).sqrt(),
            },
        )
        .unwrap()
    }
    fn source(&self, path: &std::path::Path) -> Vec<u8> {
        let mut data = Vec::new();
        let mut header = serde_json::Map::new();
        for (name, (shape, values)) in &self.weights {
            let start = data.len();
            data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
            header.insert(
                name.clone(),
                serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,data.len()]}),
            );
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(data);
        std::fs::write(path, &bytes).unwrap();
        bytes
    }
    fn chunk(&self, x: &[f32], width: usize, start: usize, end: usize) -> Vec<f32> {
        (0..self.batch)
            .flat_map(|b| {
                x[(b * T + start) * width..(b * T + end) * width]
                    .iter()
                    .copied()
            })
            .collect()
    }
    fn mask(&self, end: usize) -> Vec<i64> {
        (0..self.batch)
            .flat_map(|b| {
                let mut row = if self.packed { vec![-2, -1] } else { vec![] };
                row.extend_from_slice(&self.boundaries[b][..=end]);
                row
            })
            .collect()
    }
    fn projected(&self, b: usize, t: usize) -> Vec<f32> {
        let x = &self.hidden[(b * T + t) * H..(b * T + t + 1) * H];
        (0..(HEADS + 1) * D)
            .map(|o| (0..H).map(|i| x[i] * self.weights["qk"].1[o * H + i]).sum())
            .collect()
    }
    fn norm(&self, x: &[f32], name: &str) -> Vec<f32> {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / D as f32 + EPS).sqrt();
        x.iter()
            .zip(&self.weights[name].1)
            .map(|(x, s)| x / rms * s)
            .collect()
    }
    fn rotate(&self, x: &[f32], cos: &[f32], sin: &[f32]) -> Vec<f32> {
        vec![x[0] * cos[0] - x[1] * sin[0], x[1] * cos[1] + x[0] * sin[1]]
    }
    // Expected cache and selection are independent scalar structures. Native
    // output is NEVER used to derive wanted state or attention values.
    fn expected(
        &self,
        start: usize,
        end: usize,
        previous: Option<&Expected>,
        ignore_segment: bool,
        no_mask: bool,
    ) -> Expected {
        let n = end - start;
        let pools = (end + if self.packed { G } else { 0 }).div_ceil(G);
        let mut keys = vec![0.; self.batch * pools * D];
        if let Some(old) = previous {
            for b in 0..self.batch {
                keys[b * pools * D..b * pools * D + old.pools * D]
                    .copy_from_slice(&old.keys[b * old.pools * D..(b + 1) * old.pools * D]);
            }
        }
        let mut tail = Vec::new();
        let mut all_physical = Vec::new();
        let mut visible = Vec::new();
        let mut context = Vec::new();
        let mut counts = Vec::new();
        let mut starts = Vec::new();
        for b in 0..self.batch {
            let mut raw = vec![vec![0.; D + 2 * R]; pools * G + G];
            for t in 0..end {
                if self.boundaries[b][t + 1] > self.boundaries[b][t] {
                    let rank = (self.boundaries[b][t + 1] - 1) as usize;
                    raw[rank][..D].copy_from_slice(&self.projected(b, t)[HEADS * D..]);
                    raw[rank][D..D + R]
                        .copy_from_slice(&self.cos[(b * T + t) * R..(b * T + t + 1) * R]);
                    raw[rank][D + R..]
                        .copy_from_slice(&self.sin[(b * T + t) * R..(b * T + t + 1) * R]);
                }
            }
            let candidates = (if self.packed { end + G } else { n }).div_ceil(G);
            let first = self.boundaries[b][start] as usize / G;
            for g in first..(first + candidates).min(pools) {
                let mean = (0..D)
                    .map(|d| (0..G).map(|i| raw[g * G + i][d]).sum::<f32>() / G as f32)
                    .collect::<Vec<_>>();
                let normalized = self.norm(&mean, "kn");
                let pos = &raw[g * G];
                let rotated = self.rotate(&normalized, &pos[D..D + R], &pos[D + R..]);
                keys[(b * pools + g) * D..(b * pools + g + 1) * D].copy_from_slice(&rotated);
            }
            let tail_start = self.boundaries[b][end] as usize / G * G;
            for row in &raw[tail_start..tail_start + G] {
                tail.extend_from_slice(row);
            }
            let prefix = if self.packed { vec![-2, -1] } else { vec![] };
            let mut full = prefix.clone();
            full.extend_from_slice(&self.boundaries[b][..=end]);
            let mut segment = 0;
            for t in 0..end {
                let delta = self.boundaries[b][t + 1] - self.boundaries[b][t];
                if delta > 1 {
                    segment = self.boundaries[b][t + 1] - 1;
                }
                if t < start {
                    continue;
                }
                let count = if delta > 0 {
                    self.boundaries[b][t + 1]
                } else {
                    0
                };
                let segment = if ignore_segment { 0 } else { segment };
                counts.push(count);
                starts.push(segment);
                let projected = self.projected(b, t);
                let mut queries = Vec::new();
                for h in 0..HEADS {
                    queries.extend(self.rotate(
                        &self.norm(&projected[h * D..(h + 1) * D], "qn"),
                        &self.cos[(b * T + t) * R..(b * T + t + 1) * R],
                        &self.sin[(b * T + t) * R..(b * T + t + 1) * R],
                    ));
                }
                let complete = count as usize / G;
                let mut scores = (segment as usize / G..complete)
                    .filter(|&g| g < pools)
                    .map(|g| {
                        let score = (0..HEADS)
                            .map(|h| {
                                (0..D)
                                    .map(|d| queries[h * D + d] * keys[(b * pools + g) * D + d])
                                    .sum::<f32>()
                                    .max(0.)
                            })
                            .sum::<f32>()
                            / (D as f32).sqrt();
                        (g, score)
                    })
                    .collect::<Vec<_>>();
                scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                if scores.len() > 1 {
                    assert!(
                        (scores[0].1 - scores[1].1).abs() > 1e-5,
                        "actual ranking cut must not depend on tie semantics"
                    );
                }
                let mut ranks = [-1, -1, -1];
                if let Some((g, _)) = scores.first() {
                    ranks[0] = (g * G) as i64;
                    ranks[1] = (g * G + 1) as i64;
                }
                let last = (complete * G) as i64;
                if last < count {
                    ranks[2] = last;
                }
                let physical = ranks
                    .iter()
                    .map(|rank| {
                        full.partition_point(|x| x <= rank) as i64 - 1
                            + prefix.first().copied().unwrap_or(0)
                    })
                    .collect::<Vec<_>>();
                let mut mask = vec![0u8; end];
                for &id in &physical {
                    if id >= 0 && (id as usize) < end {
                        mask[id as usize] = 1;
                    }
                }
                all_physical.extend(physical);
                visible.extend_from_slice(&mask);
                for h in 0..HEADS {
                    let selected = (0..end)
                        .filter(|&p| no_mask || mask[p] != 0)
                        .collect::<Vec<_>>();
                    let dots = selected
                        .iter()
                        .map(|&p| {
                            (0..D)
                                .map(|d| {
                                    self.q[((b * T + t) * HEADS + h) * D + d]
                                        * self.k[(b * T + p) * D + d]
                                })
                                .sum::<f32>()
                                / (D as f32).sqrt()
                        })
                        .collect::<Vec<_>>();
                    let max = dots.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exp = dots.iter().map(|x| (x - max).exp()).collect::<Vec<_>>();
                    let denominator = exp.iter().sum::<f32>();
                    for d in 0..D {
                        context.push(if selected.is_empty() {
                            0.
                        } else {
                            selected
                                .iter()
                                .zip(&exp)
                                .map(|(&p, &w)| w * self.v[(b * T + p) * D + d] / denominator)
                                .sum()
                        });
                    }
                }
            }
        }
        Expected {
            context,
            keys,
            tail,
            physical: all_physical,
            visible,
            counts,
            starts,
            pools,
        }
    }
}
fn near(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 3e-5 * (1. + b.abs()), "{a} != {b}");
    }
}
fn case(packed: bool) {
    let fixture = Fixture::new(packed);
    let module = fixture.module();
    let b = fixture.batch;
    let correct = fixture.expected(0, T, None, false, false);
    let wrong = fixture.expected(0, T, None, false, true);
    assert!(
        correct
            .context
            .iter()
            .zip(wrong.context)
            .any(|(a, b)| (a - b).abs() > 3e-5 * (1. + a.abs())),
        "unmasked/future-leaking attention must fail SAME actual criterion"
    );
    if packed {
        let wrong = fixture.expected(0, T, None, true, false);
        assert!(
            correct
                .context
                .iter()
                .zip(wrong.context)
                .any(|(a, b)| (a - b).abs() > 3e-5 * (1. + a.abs())),
            "ignoring packed segment start must change actual attention"
        );
    }
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 600,
        max_inline_bytes: 16384,
    });
    let s = graph.symbol("query").unwrap();
    let l = graph.symbol("full_boundary_len").unwrap();
    let p = graph.symbol("old_pool_capacity").unwrap();
    let past = graph.symbol("past_positions").unwrap();
    let hidden = graph
        .input("hidden", DataType::Float32, vec![b.into(), s, H.into()])
        .unwrap();
    let cos = graph
        .input("cos", DataType::Float32, vec![b.into(), s, R.into()])
        .unwrap();
    let sin = graph
        .input("sin", DataType::Float32, vec![b.into(), s, R.into()])
        .unwrap();
    let counts = graph
        .input(
            "counts",
            DataType::Int64,
            if packed { vec![l] } else { vec![b.into(), l] },
        )
        .unwrap();
    let tail = graph
        .input(
            "tail",
            DataType::Float32,
            vec![b.into(), G.into(), (D + 2 * R).into()],
        )
        .unwrap();
    let keys = graph
        .input("keys", DataType::Float32, vec![b.into(), p, D.into()])
        .unwrap();
    let q = graph
        .input(
            "q",
            DataType::Float32,
            vec![b.into(), s, (HEADS * D).into()],
        )
        .unwrap();
    let k = graph
        .input("k", DataType::Float32, vec![b.into(), s, D.into()])
        .unwrap();
    let v = graph
        .input("v", DataType::Float32, vec![b.into(), s, D.into()])
        .unwrap();
    let pk = graph
        .input(
            "pk",
            DataType::Float32,
            vec![b.into(), 1.into(), past, D.into()],
        )
        .unwrap();
    let pv = graph
        .input(
            "pv",
            DataType::Float32,
            vec![b.into(), 1.into(), past, D.into()],
        )
        .unwrap();
    let make = |past_value| IndexedSparseAttentionInputs {
        indexer: PooledKeyIndexerInputs {
            hidden: hidden.clone(),
            cos: cos.clone(),
            sin: sin.clone(),
            boundary_counts: counts.clone(),
            tail: tail.clone(),
            pooled_keys: keys.clone(),
        },
        query: q.clone(),
        key: k.clone(),
        value: v.clone(),
        past_key: pk.clone(),
        past_value,
    };
    let mut other = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let bad = other
        .input(
            "foreign",
            DataType::Float32,
            vec![b.into(), 1.into(), 0.into(), D.into()],
        )
        .unwrap();
    assert!(module.forward(&mut graph.ops(), make(bad)).is_err());
    let result = module.forward(&mut graph.ops(), make(pv)).unwrap();
    for (name, value) in [
        ("context", result.context),
        ("present_k", result.present_key),
        ("present_v", result.present_value),
        ("physical", result.physical_indices),
        ("visible", result.visibility),
        ("indexer_keys", result.indexer_keys),
        ("indexer_tail", result.indexer_tail),
        ("query_counts", result.query_counts),
        ("sequence_starts", result.sequence_starts),
    ] {
        graph.output(name, &value).unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.safetensors");
    let original = fixture.source(&path);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            graph.finish().unwrap(),
            vec![KeyedWeightFile::safetensors(&path)],
        )
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    for chunks in [vec![8], vec![3, 2, 1, 2]] {
        let mut offset = 0;
        let mut whole_context = vec![0.; b * T * HEADS * D];
        let mut previous = None;
        let mut keys = Tensor::from_f32(&[b, 0, D], &[]).unwrap();
        let mut tail =
            Tensor::from_f32(&[b, G, D + 2 * R], &vec![0.; b * G * (D + 2 * R)]).unwrap();
        let mut pk = Tensor::from_f32(&[b, 1, 0, D], &[]).unwrap();
        let mut pv = Tensor::from_f32(&[b, 1, 0, D], &[]).unwrap();
        for n in chunks {
            let end = offset + n;
            let hidden =
                Tensor::from_f32(&[b, n, H], &fixture.chunk(&fixture.hidden, H, offset, end))
                    .unwrap();
            let cos =
                Tensor::from_f32(&[b, n, R], &fixture.chunk(&fixture.cos, R, offset, end)).unwrap();
            let sin =
                Tensor::from_f32(&[b, n, R], &fixture.chunk(&fixture.sin, R, offset, end)).unwrap();
            let counts = fixture.mask(end);
            let counts = Tensor::from_i64(
                if packed {
                    vec![counts.len()]
                } else {
                    vec![b, counts.len() / b]
                }
                .as_slice(),
                &counts,
            )
            .unwrap();
            let q = Tensor::from_f32(
                &[b, n, HEADS * D],
                &fixture.chunk(&fixture.q, HEADS * D, offset, end),
            )
            .unwrap();
            let k =
                Tensor::from_f32(&[b, n, D], &fixture.chunk(&fixture.k, D, offset, end)).unwrap();
            let v =
                Tensor::from_f32(&[b, n, D], &fixture.chunk(&fixture.v, D, offset, end)).unwrap();
            let expected = fixture.expected(offset, end, previous.as_ref(), false, false);
            let out = session
                .run(&[
                    ("hidden", &hidden),
                    ("cos", &cos),
                    ("sin", &sin),
                    ("counts", &counts),
                    ("tail", &tail),
                    ("keys", &keys),
                    ("q", &q),
                    ("k", &k),
                    ("v", &v),
                    ("pk", &pk),
                    ("pv", &pv),
                ])
                .unwrap();
            near(&out[0].to_vec_f32(), &expected.context);
            let observed = out[0].to_vec_f32();
            for batch in 0..b {
                whole_context[(batch * T + offset) * HEADS * D..(batch * T + end) * HEADS * D]
                    .copy_from_slice(&observed[batch * n * HEADS * D..(batch + 1) * n * HEADS * D]);
            }

            near(&out[1].to_vec_f32(), &fixture.chunk(&fixture.k, D, 0, end));
            near(&out[2].to_vec_f32(), &fixture.chunk(&fixture.v, D, 0, end));
            assert_eq!(out[3].to_vec_i64(), expected.physical);
            assert_eq!(out[4].as_bytes(), expected.visible);
            near(&out[5].to_vec_f32(), &expected.keys);
            near(&out[6].to_vec_f32(), &expected.tail);
            assert_eq!(out[7].to_vec_i64(), expected.counts);
            assert_eq!(out[8].to_vec_i64(), expected.starts);
            if !packed && offset == 0 {
                assert_eq!(
                    &out[0].to_vec_f32()[n * HEADS * D..n * HEADS * D + 2 * HEADS * D],
                    &[0.; 2 * HEADS * D],
                    "all-padding rows must be finite zero, never a fabricated token"
                );
            }
            let mut out = out.into_iter();
            drop(out.next());
            pk = out.next().unwrap();
            pv = out.next().unwrap();
            drop(out.next());
            drop(out.next());
            keys = out.next().unwrap();
            tail = out.next().unwrap();
            previous = Some(expected);
            offset = end;
        }
        near(&whole_context, &correct.context);
    }
    assert_eq!(std::fs::read(path).unwrap(), original);
}
#[test]
fn indexed_attention_batched_padding_real_context_full_kv_and_chunks_match_scalar() {
    case(false);
}
#[test]
fn indexed_attention_packed_full_history_segment_boundary_survives_later_decode_chunks() {
    case(true);
}
