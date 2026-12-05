//! Original keyed PLE composition vs independent whole-sequence scalar.
use onnx_genai_mobius::{
    builder::{GraphBuilder, Limits, Module, Parameter},
    component::TensorBinding,
    nn::{
        ConditionedNGram, ConditionedNGramInputs, ConditionedNGramWeights, NGramConfig, NGramLookup,
    },
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::KeyedWeightFile;
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::collections::BTreeMap;
const H: usize = 2;
const STREAMS: usize = 3;
const WIDTH: usize = H * STREAMS;
const EPS: f32 = 0.003;
const EOS: i64 = 2;
const TOKENS: [i64; 8] = [5, 7, 11, EOS, 13, 17, 19, 23];
const MULT: [i64; 3] = [i64::MAX - 2, (1 << 45) + 17, (1 << 47) + 39];
const MODULI: [i64; 4] = [5, 7, 11, 13];
const OFFSETS: [i64; 4] = [0, 5, 12, 23];
fn weights() -> BTreeMap<&'static str, (Vec<usize>, Vec<f32>)> {
    let mut weights = BTreeMap::new();
    for (name, shape, salt) in [
        ("table", vec![40, 2], 3),
        ("key", vec![WIDTH, 8], 7),
        ("value", vec![H, 8], 11),
        ("norm_key", vec![WIDTH], 13),
        ("norm_query", vec![WIDTH], 17),
        ("norm_conv", vec![WIDTH], 19),
        ("conv", vec![WIDTH, 3], 23),
    ] {
        let count = shape.iter().product();
        let values = (0..count)
            .map(|i| {
                if name.starts_with("norm") {
                    0.65 + (i as f32 + salt as f32) / 31.
                } else {
                    (((i * 17 + salt) % 31) as f32 - 15.) / 29.
                }
            })
            .collect();
        weights.insert(name, (shape, values));
    }
    weights
}
fn parameter(weights: &BTreeMap<&str, (Vec<usize>, Vec<f32>)>, name: &str) -> Parameter {
    let shape = weights[name].0.clone();
    Parameter::new(TensorBinding {
        name: name.into(),
        storage_dtype: DataType::Float32,
        storage_shape: shape.clone(),
        logical_shape: shape,
        packed_format: None,
    })
}
fn module(weights: &BTreeMap<&str, (Vec<usize>, Vec<f32>)>) -> ConditionedNGram {
    module_with_lookup_dtype(weights, DataType::Float32).unwrap()
}
fn module_with_lookup_dtype(
    weights: &BTreeMap<&str, (Vec<usize>, Vec<f32>)>,
    dtype: DataType,
) -> onnx_genai_mobius::Result<ConditionedNGram> {
    let lookup = NGramLookup::new(
        parameter(weights, "table"),
        NGramConfig {
            size: 3,
            heads_per_order: 2,
            eos_token: EOS,
            multipliers: MULT.to_vec(),
            head_vocab_sizes: MODULI.to_vec(),
            head_offsets: OFFSETS.to_vec(),
        },
        dtype,
    )?;
    ConditionedNGram::new(
        lookup,
        ConditionedNGramWeights {
            key: parameter(weights, "key"),
            value: parameter(weights, "value"),
            norm_key: parameter(weights, "norm_key"),
            norm_query: parameter(weights, "norm_query"),
            norm_conv: parameter(weights, "norm_conv"),
            convolution: parameter(weights, "conv"),
        },
        STREAMS,
        H,
        EPS,
    )
}
fn linear(x: &[f32], weight: &[f32], rows: usize) -> Vec<f32> {
    (0..rows)
        .map(|row| {
            x.iter()
                .enumerate()
                .map(|(i, &value)| value * weight[row * x.len() + i])
                .sum()
        })
        .collect()
}
fn norm(x: &[f32], scale: &[f32], group: usize) -> Vec<f32> {
    x.chunks(group)
        .enumerate()
        .flat_map(|(g, values)| {
            let rms = (values.iter().map(|v| v * v).sum::<f32>() / (group as f32) + EPS).sqrt();
            values
                .iter()
                .enumerate()
                .map(move |(i, &v)| v / rms * scale[g * group + i])
        })
        .collect()
}
fn hyper() -> Vec<f32> {
    (0..TOKENS.len() * WIDTH)
        .map(|i| ((i * 11 % 23) as f32 - 11.) / 9.)
        .collect()
}
fn scalar(
    weights: &BTreeMap<&str, (Vec<usize>, Vec<f32>)>,
    dilation: usize,
    group: usize,
) -> (Vec<f32>, Vec<f32>) {
    let hyper = hyper();
    let mut raw = Vec::new();
    let mut normalized = Vec::new();
    for t in 0..TOKENS.len() {
        let segment = TOKENS[..t]
            .iter()
            .rposition(|&id| id == EOS)
            .map_or(0, |p| p + 1);
        let mut lexical = Vec::new();
        for order in 2..=3 {
            let hash = (0..order).fold(0u64, |acc, back| {
                let id = t
                    .checked_sub(back)
                    .filter(|&p| p >= segment)
                    .map_or(EOS, |p| TOKENS[p]);
                acc ^ ((id as u64 as u128) * (MULT[back] as u64 as u128)) as u64
            });
            for head in 0..2 {
                let i = (order - 2) * 2 + head;
                let id = (hash as i64).rem_euclid(MODULI[i]) + OFFSETS[i];
                lexical.extend_from_slice(
                    &weights["table"].1[(id as usize) * 2..(id as usize + 1) * 2],
                );
            }
        }
        let key = norm(
            &linear(&lexical, &weights["key"].1, WIDTH),
            &weights["norm_key"].1,
            group,
        );
        let query = norm(
            &hyper[t * WIDTH..(t + 1) * WIDTH],
            &weights["norm_query"].1,
            group,
        );
        let value = linear(&lexical, &weights["value"].1, H);
        let mut gated = Vec::new();
        for stream in 0..STREAMS {
            let dot = (0..H)
                .map(|h| key[stream * H + h] * query[stream * H + h])
                .sum::<f32>()
                / (H as f32).sqrt();
            let signed = if dot == 0. {
                0.
            } else {
                dot.signum() * dot.abs().max(1e-6).sqrt()
            };
            let gate = 1. / (1. + (-signed).exp());
            gated.extend(value.iter().map(|v| gate * v));
        }
        normalized.extend(norm(&gated, &weights["norm_conv"].1, group));
        raw.extend(gated);
    }
    let additive = (0..TOKENS.len())
        .flat_map(|t| {
            let raw = &raw;
            let normalized = &normalized;
            (0..WIDTH).map(move |c| {
                let sum = (0..3)
                    .map(|k| {
                        let pos = t as isize - 2 * dilation as isize + (k * dilation) as isize;
                        if pos < 0 {
                            0.
                        } else {
                            normalized[(pos as usize) * WIDTH + c] * weights["conv"].1[c * 3 + k]
                        }
                    })
                    .sum::<f32>();
                raw[t * WIDTH + c] + sum / (1. + (-sum).exp())
            })
        })
        .collect();
    (additive, normalized)
}
fn write(weights: &BTreeMap<&str, (Vec<usize>, Vec<f32>)>, path: &std::path::Path) {
    let mut payload = Vec::new();
    let mut header = serde_json::Map::new();
    for (&name, (shape, values)) in weights {
        let start = payload.len();
        payload.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            name.into(),
            serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,payload.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(payload);
    std::fs::write(path, bytes).unwrap();
}
fn near(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 3e-5 * (1. + b.abs()), "{a} != {b}");
    }
}
fn case(foreign: bool, grouped: bool) {
    let mut weights = weights();
    if grouped {
        for name in ["norm_key", "norm_query", "norm_conv"] {
            weights.get_mut(name).unwrap().0 = vec![STREAMS, H];
        }
    }
    let module = module(&weights);
    assert_eq!(module.token_history_width(), 2);
    assert_eq!(module.convolution_history_width(), 6);
    let (expected, conv_input) = scalar(&weights, 3, H);
    let wrong_dilation = scalar(&weights, 1, H).0;
    let wrong_norm = scalar(&weights, 3, WIDTH).0;
    assert!(
        expected
            .iter()
            .zip(wrong_dilation)
            .any(|(&a, b)| (a - b).abs() > 0.0003),
        "dilated history control must be nondegenerate"
    );
    assert!(
        expected
            .iter()
            .zip(wrong_norm)
            .any(|(&a, b)| (a - b).abs() > 0.0003),
        "per-stream norm control must be nondegenerate"
    );
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 250,
        max_inline_bytes: 8192,
    });
    let time = graph.symbol("chunk").unwrap();
    let hyper = graph
        .input(
            "hyper",
            DataType::Float32,
            vec![1.into(), time, WIDTH.into()],
        )
        .unwrap();
    let ids = graph
        .input("ids", DataType::Int64, vec![1.into(), time])
        .unwrap();
    let token_history = graph
        .input("token_history", DataType::Int64, vec![1.into(), 2.into()])
        .unwrap();
    let conv_history = graph
        .input(
            "conv_history",
            DataType::Float32,
            vec![1.into(), WIDTH.into(), 6.into()],
        )
        .unwrap();
    if foreign {
        let mut other = GraphBuilder::new(Limits {
            max_nodes: 1,
            max_inline_bytes: 0,
        });
        let bad = other
            .input(
                "bad",
                DataType::Float32,
                vec![1.into(), WIDTH.into(), 6.into()],
            )
            .unwrap();
        let error = match module.forward(
            &mut graph.ops(),
            ConditionedNGramInputs {
                hyper: hyper.clone(),
                token_ids: ids.clone(),
                token_history: token_history.clone(),
                convolution_history: bad,
            },
        ) {
            Ok(_) => panic!("foreign conv history accepted"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("different graph"), "{error}");
    }
    let outputs = module
        .forward(
            &mut graph.ops(),
            ConditionedNGramInputs {
                hyper,
                token_ids: ids,
                token_history,
                convolution_history: conv_history,
            },
        )
        .unwrap();
    graph.output("additive", &outputs.additive).unwrap();
    graph
        .output("present_tokens", &outputs.token_history)
        .unwrap();
    graph
        .output("present_conv", &outputs.convolution_history)
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.safetensors");
    write(&weights, &path);
    let original = std::fs::read(&path).unwrap();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            graph.finish().unwrap(),
            vec![KeyedWeightFile::safetensors(&path)],
        )
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    for chunks in [vec![8], vec![2, 1, 2, 3]] {
        let mut tokens = Tensor::from_i64(&[1, 2], &[EOS; 2]).unwrap();
        let mut conv = Tensor::zeros(DataType::Float32, vec![1, WIDTH, 6]).unwrap();
        let mut offset = 0;
        for n in chunks {
            let h = Tensor::from_f32(
                &[1, n, WIDTH],
                &self::hyper()[offset * WIDTH..(offset + n) * WIDTH],
            )
            .unwrap();
            let ids = Tensor::from_i64(&[1, n], &TOKENS[offset..offset + n]).unwrap();
            let outputs = session
                .run(&[
                    ("hyper", &h),
                    ("ids", &ids),
                    ("token_history", &tokens),
                    ("conv_history", &conv),
                ])
                .unwrap();
            near(
                &outputs[0].to_vec_f32(),
                &expected[offset * WIDTH..(offset + n) * WIDTH],
            );
            offset += n;
            let wanted_tokens = (0..2)
                .map(|i| {
                    let p = offset as isize - 2 + i as isize;
                    if p < 0 { EOS } else { TOKENS[p as usize] }
                })
                .collect::<Vec<_>>();
            assert_eq!(outputs[1].to_vec_i64(), wanted_tokens);
            let wanted_conv = (0..WIDTH)
                .flat_map(|c| {
                    let conv_input = &conv_input;
                    (0..6).map(move |i| {
                        let p = offset as isize - 6 + i as isize;
                        if p < 0 {
                            0.
                        } else {
                            conv_input[p as usize * WIDTH + c]
                        }
                    })
                })
                .collect::<Vec<_>>();
            near(&outputs[2].to_vec_f32(), &wanted_conv);
            let mut outputs = outputs.into_iter();
            drop(outputs.next());
            tokens = outputs.next().unwrap();
            conv = outputs.next().unwrap();
        }
        assert_eq!(offset, 8);
    }
    assert_eq!(std::fs::read(path).unwrap(), original);
}
#[test]
fn conditioned_ngram_native_all_outputs_and_two_raw_histories_match_scalar_whole_and_chunks() {
    case(false, false);
}
#[test]
fn conditioned_ngram_late_foreign_history_refuses_then_same_builder_native_retry() {
    case(true, false);
}

#[test]
fn conditioned_ngram_half_lookup_compute_refuses_before_forward_then_f32_native_retry() {
    let weights = weights();
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let error = match module_with_lookup_dtype(&weights, dtype) {
            Ok(_) => panic!("non-F32 lookup compute must refuse before forward"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("F32 lookup computation"),
            "{error:#}"
        );
        assert!(module_with_lookup_dtype(&weights, DataType::Float32).is_ok());
    }
    // Reuse the complete independent scalar, Native whole/chunk and state oracle.
    case(false, false);
}

#[test]
fn conditioned_ngram_original_grouped_scales_reject_wrong_axes_then_match_native_scalar() {
    for name in ["norm_key", "norm_query", "norm_conv"] {
        let mut wrong = weights();
        // Same element count is insufficient: the source axes are semantic.
        wrong.get_mut(name).unwrap().0 = vec![H, STREAMS];
        let error = match module_with_lookup_dtype(&wrong, DataType::Float32) {
            Ok(_) => panic!("transposed grouped norm source geometry accepted"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("[streams,hidden]"), "{error:#}");
        wrong.get_mut(name).unwrap().0 = vec![STREAMS, H];
        assert!(module_with_lookup_dtype(&wrong, DataType::Float32).is_ok());
    }
    // Actual original 2D SafeTensors scales, unchanged values, all independent
    // scalar outputs and both histories through whole and chunked execution.
    case(false, true);
}
