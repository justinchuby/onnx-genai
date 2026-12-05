//! Native indexer vs independent scalar pooling/rotary/cache/score equations.
use onnx_genai_mobius::{
    builder::{GraphBuilder, Limits, Module, Parameter},
    component::TensorBinding,
    nn::{
        CompressionCountLayout, IndexProjectionWeights, PooledKeyIndexer, PooledKeyIndexerConfig,
        PooledKeyIndexerInputs, PooledKeyIndexerWeights,
    },
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::KeyedWeightFile;
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::collections::BTreeMap;
const H: usize = 3;
const HEADS: usize = 2;
const D: usize = 4;
const R: usize = 2;
const G: usize = 3;
const T: usize = 6;
const EPS: f32 = 0.002;
struct Fixture {
    weights: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    batch: usize,
    packed: bool,
    input: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    counts: Vec<Vec<i64>>,
}
impl Fixture {
    fn new(packed: bool) -> Self {
        let batch = if packed { 1 } else { 2 };
        let mut weights = BTreeMap::new();
        for (name, shape, salt) in [
            ("qk", vec![(HEADS + 1) * D, H], 1),
            ("qnorm", vec![D], 5),
            ("knorm", vec![D], 9),
        ] {
            let values = (0..shape.iter().product())
                .map(|i| {
                    if name.ends_with("norm") {
                        0.7 + i as f32 * 0.19
                    } else {
                        (((i * 11 + salt) % 29) as f32 - 14.) * 0.071
                    }
                })
                .collect();
            weights.insert(name.into(), (shape, values));
        }
        let input = (0..batch * T * H)
            .map(|i| ((i * 7 % 19) as f32 - 9.) * 0.17)
            .collect();
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        for b in 0..batch {
            for t in 0..T {
                let angle = (1 + b * 3 + t * t) as f32 * 0.31;
                cos.extend([angle.cos(); R]);
                sin.extend([angle.sin(); R]);
            }
        }
        let counts = if packed {
            vec![vec![0, 1, 2, 3, 7, 8, 9]]
        } else {
            vec![vec![0, 1, 1, 2, 3, 4, 5], vec![0, 0, 1, 2, 2, 3, 4]]
        };
        Self {
            weights,
            batch,
            packed,
            input,
            cos,
            sin,
            counts,
        }
    }
    fn parameter(&self, name: &str) -> Parameter {
        let shape = self.weights[name].0.clone();
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: DataType::Float32,
            storage_shape: shape.clone(),
            logical_shape: shape,
            packed_format: None,
        })
    }
    fn source(&self, path: &std::path::Path) -> Vec<u8> {
        let mut payload = Vec::new();
        let mut header = serde_json::Map::new();
        for (name, (shape, values)) in &self.weights {
            let start = payload.len();
            payload.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            header.insert(name.clone(),serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,payload.len()]}));
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(payload);
        std::fs::write(path, &bytes).unwrap();
        bytes
    }
    fn qk(&self, b: usize, t: usize) -> Vec<f32> {
        let x = &self.input[(b * T + t) * H..(b * T + t + 1) * H];
        let w = &self.weights["qk"].1;
        (0..(HEADS + 1) * D)
            .map(|o| x.iter().enumerate().map(|(i, v)| v * w[o * H + i]).sum())
            .collect()
    }
    fn norm(&self, x: &[f32], name: &str) -> Vec<f32> {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / D as f32 + EPS).sqrt();
        x.iter()
            .zip(&self.weights[name].1)
            .map(|(v, s)| v / rms * s)
            .collect()
    }
    fn rotate(&self, x: &[f32], cos: &[f32], sin: &[f32]) -> Vec<f32> {
        let mut out = x.to_vec();
        for i in 0..R {
            let rotated = if i < R / 2 {
                -x[i + R / 2]
            } else {
                x[i - R / 2]
            };
            out[i] = x[i] * cos[i] + rotated * sin[i];
        }
        out
    }
    fn full_counts(&self, end: usize) -> Vec<i64> {
        let prefix = if self.packed {
            vec![-3, -2, -1]
        } else {
            vec![]
        };
        (0..self.batch)
            .flat_map(|b| {
                let mut row = prefix.clone();
                row.extend_from_slice(&self.counts[b][..=end]);
                row
            })
            .collect()
    }
    // Independent scalar cache: raw full-prefix slots from actual token ranks,
    // update ONLY this chunk's allocated candidate interval; retain prior
    // expected completed rows, not any Native output. Unfinished groups may be
    // absent from pool candidates and live exclusively in raw tail.
    fn scalar(
        &self,
        start: usize,
        end: usize,
        wrong_end_rope: bool,
        wrong_relu_sum: bool,
        previous: Option<(&[f32], usize)>,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let capacity = (end + if self.packed { G } else { 0 }).div_ceil(G);
        let n = end - start;
        let mut keys = vec![0.; self.batch * capacity * D];
        if let Some((previous, old_capacity)) = previous {
            for batch in 0..self.batch {
                keys[batch * capacity * D..batch * capacity * D + old_capacity * D]
                    .copy_from_slice(
                        &previous[batch * old_capacity * D..(batch + 1) * old_capacity * D],
                    );
            }
        }
        let mut tails = Vec::new();
        let mut scores = Vec::new();
        for b in 0..self.batch {
            let mut slots = vec![vec![0.; D + 2 * R]; capacity * G + G];
            for t in 0..end {
                if self.counts[b][t + 1] > self.counts[b][t] {
                    let rank = (self.counts[b][t + 1] - 1) as usize;
                    slots[rank][..D].copy_from_slice(&self.qk(b, t)[HEADS * D..]);
                    slots[rank][D..D + R]
                        .copy_from_slice(&self.cos[(b * T + t) * R..(b * T + t + 1) * R]);
                    slots[rank][D + R..]
                        .copy_from_slice(&self.sin[(b * T + t) * R..(b * T + t + 1) * R]);
                }
            }
            let candidate_length = if self.packed { end + G } else { end - start };
            let candidate_count = candidate_length.div_ceil(G);
            let past_group = self.counts[b][start] as usize / G;
            for g in past_group..(past_group + candidate_count).min(capacity) {
                let mean = (0..D)
                    .map(|d| (0..G).map(|j| slots[g * G + j][d]).sum::<f32>() / G as f32)
                    .collect::<Vec<_>>();
                let mean = self.norm(&mean, "knorm");
                let position = if wrong_end_rope { G - 1 } else { 0 };
                let slot = &slots[g * G + position];
                let key = self.rotate(&mean, &slot[D..D + R], &slot[D + R..]);
                keys[(b * capacity + g) * D..(b * capacity + g + 1) * D].copy_from_slice(&key);
            }
            let tail = (self.counts[b][end] as usize / G) * G;
            for slot in &slots[tail..tail + G] {
                tails.extend_from_slice(slot);
            }
            for t in start..end {
                let qk = self.qk(b, t);
                let mut query = Vec::new();
                for h in 0..HEADS {
                    let q = self.norm(&qk[h * D..(h + 1) * D], "qnorm");
                    query.extend(self.rotate(
                        &q,
                        &self.cos[(b * T + t) * R..(b * T + t + 1) * R],
                        &self.sin[(b * T + t) * R..(b * T + t + 1) * R],
                    ));
                }
                for g in 0..capacity {
                    let dots = (0..HEADS)
                        .map(|h| {
                            (0..D)
                                .map(|d| query[h * D + d] * keys[(b * capacity + g) * D + d])
                                .sum::<f32>()
                        })
                        .collect::<Vec<_>>();
                    let score = if wrong_relu_sum {
                        dots.iter().sum::<f32>().max(0.)
                    } else {
                        dots.iter().map(|v| v.max(0.)).sum::<f32>()
                    };
                    scores.push(score / (D as f32).sqrt());
                }
            }
        }
        assert_eq!(scores.len(), self.batch * n * capacity);
        (scores, keys, tails)
    }
    fn chunk(&self, values: &[f32], width: usize, start: usize, end: usize) -> Vec<f32> {
        (0..self.batch)
            .flat_map(|b| {
                values[(b * T + start) * width..(b * T + end) * width]
                    .iter()
                    .copied()
            })
            .collect()
    }
}
fn near(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (&a, &b) in a.iter().zip(b) {
        assert!((a - b).abs() <= 2e-5 * (1. + b.abs()), "{a} != {b}");
    }
}
fn case(packed: bool) {
    let fixture = Fixture::new(packed);
    let b = fixture.batch;
    let correct = fixture.scalar(0, T, false, false, None);
    for wrong in [
        fixture.scalar(0, T, true, false, None),
        fixture.scalar(0, T, false, true, None),
    ] {
        assert!(
            correct
                .0
                .iter()
                .zip(&wrong.0)
                .any(|(a, b)| (a - b).abs() > 2e-5 * (1. + a.abs())),
            "wrong group-end position or relu-after-headsum must violate actual acceptance tolerance"
        );
    }
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 240,
        max_inline_bytes: 8192,
    });
    let s = graph.symbol("query").unwrap();
    let l = graph.symbol("boundaries").unwrap();
    let p = graph.symbol("old_pools").unwrap();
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
    let module = PooledKeyIndexer::new(
        PooledKeyIndexerConfig {
            hidden: H,
            query_heads: HEADS,
            head_width: D,
            rotary_width: R,
            group_size: G,
            dtype: DataType::Float32,
            norm_epsilon: EPS,
            count_layout: if packed {
                CompressionCountLayout::Packed
            } else {
                CompressionCountLayout::Batched
            },
        },
        PooledKeyIndexerWeights {
            projection: IndexProjectionWeights::Concatenated(fixture.parameter("qk")),
            query_norm: fixture.parameter("qnorm"),
            key_norm: fixture.parameter("knorm"),
        },
    )
    .unwrap();
    let mut other = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let bad = other
        .input(
            "foreign",
            DataType::Float32,
            vec![b.into(), 1.into(), D.into()],
        )
        .unwrap();
    assert!(
        module
            .forward(
                &mut graph.ops(),
                PooledKeyIndexerInputs {
                    hidden: hidden.clone(),
                    cos: cos.clone(),
                    sin: sin.clone(),
                    boundary_counts: counts.clone(),
                    tail: tail.clone(),
                    pooled_keys: bad
                }
            )
            .is_err()
    );
    let result = module
        .forward(
            &mut graph.ops(),
            PooledKeyIndexerInputs {
                hidden,
                cos,
                sin,
                boundary_counts: counts,
                tail,
                pooled_keys: keys,
            },
        )
        .unwrap();
    graph.output("scores", &result.scores).unwrap();
    graph.output("present_keys", &result.pooled_keys).unwrap();
    graph.output("present_tail", &result.tail).unwrap();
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
    for chunks in [vec![6], vec![2, 1, 3]] {
        let mut keys = Tensor::from_f32(&[b, 0, D], &[]).unwrap();
        let mut tail =
            Tensor::from_f32(&[b, G, D + 2 * R], &vec![0.; b * G * (D + 2 * R)]).unwrap();
        let mut offset = 0;
        let mut reference_keys = Vec::new();
        let mut reference_capacity = 0;
        for n in chunks {
            let end = offset + n;
            let hidden =
                Tensor::from_f32(&[b, n, H], &fixture.chunk(&fixture.input, H, offset, end))
                    .unwrap();
            let cos =
                Tensor::from_f32(&[b, n, R], &fixture.chunk(&fixture.cos, R, offset, end)).unwrap();
            let sin =
                Tensor::from_f32(&[b, n, R], &fixture.chunk(&fixture.sin, R, offset, end)).unwrap();
            let full_counts = fixture.full_counts(end);
            let counts = Tensor::from_i64(
                if packed {
                    vec![full_counts.len()]
                } else {
                    vec![b, full_counts.len() / b]
                }
                .as_slice(),
                &full_counts,
            )
            .unwrap();
            let result = session
                .run(&[
                    ("hidden", &hidden),
                    ("cos", &cos),
                    ("sin", &sin),
                    ("counts", &counts),
                    ("tail", &tail),
                    ("keys", &keys),
                ])
                .unwrap();
            let expected = fixture.scalar(
                offset,
                end,
                false,
                false,
                Some((&reference_keys, reference_capacity)),
            );
            near(&result[0].to_vec_f32(), &expected.0);
            near(&result[1].to_vec_f32(), &expected.1);
            near(&result[2].to_vec_f32(), &expected.2);
            reference_capacity = expected.1.len() / (b * D);
            reference_keys = expected.1.clone();
            let mut result = result.into_iter();
            drop(result.next());
            keys = result.next().unwrap();
            tail = result.next().unwrap();
            offset = end;
        }
    }
    assert_eq!(std::fs::read(path).unwrap(), original);
}
#[test]
fn pooled_indexer_batched_partial_rotary_groupstart_cache_overwrite_scores_match_scalar() {
    case(false);
}
#[test]
fn pooled_indexer_packed_boundary_negative_capacity_cross_chunk_matches_scalar() {
    case(true);
}
