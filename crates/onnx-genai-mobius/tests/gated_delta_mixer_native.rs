//! Whole/chunk Native mixer vs independent scalar, original keyed source bytes.
use onnx_genai_mobius::{
    builder::{GraphBuilder, Limits, Module, Parameter},
    component::TensorBinding,
    nn::{
        GatedDeltaConfig, GatedDeltaMixer, GatedDeltaMixerConfig, GatedDeltaMixerInputs,
        GatedDeltaMixerWeights, GatedDeltaOutputGate, ProjectionPairWeights, RmsNormGated,
        RmsNormGatedInputs, ValueHeadLayout,
    },
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::KeyedWeightFile;
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::collections::BTreeMap;
const H: usize = 5;
const HK: usize = 2;
const HV: usize = 4;
const DK: usize = 2;
const DV: usize = 3;
const K: usize = 3;
const T: usize = 4;
const Q: usize = HK * DK;
const V: usize = HV * DV;
const C: usize = Q * 2 + V;
const EPS: f32 = 0.003;
fn round(x: f32, d: DataType) -> f32 {
    match d {
        DataType::Float16 => half::f16::from_f32(x).to_f32(),
        DataType::BFloat16 => half::bf16::from_f32(x).to_f32(),
        _ => x,
    }
}
fn tensor(shape: Vec<usize>, x: &[f32], d: DataType) -> Tensor {
    let bytes = x
        .iter()
        .flat_map(|&v| match d {
            DataType::Float16 => half::f16::from_f32(v).to_le_bytes().to_vec(),
            DataType::BFloat16 => half::bf16::from_f32(v).to_le_bytes().to_vec(),
            _ => v.to_le_bytes().to_vec(),
        })
        .collect::<Vec<_>>();
    Tensor::from_raw(d, shape, &bytes).unwrap()
}
fn observed(tensor: &Tensor) -> Vec<f32> {
    match tensor.dtype {
        DataType::Float32 => tensor.to_vec_f32(),
        DataType::Float16 => tensor
            .as_bytes()
            .chunks_exact(2)
            .map(|bytes| half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32())
            .collect(),
        DataType::BFloat16 => tensor
            .as_bytes()
            .chunks_exact(2)
            .map(|bytes| half::bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32())
            .collect(),
        other => panic!("unexpected observation dtype {other:?}"),
    }
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
// grouped head index → actual original stored tiled head index
fn stored(h: usize) -> usize {
    (h % (HV / HK)) * HK + h / (HV / HK)
}
struct Fixture {
    weights: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    input: Vec<f32>,
    dtype: DataType,
    output_gate: GatedDeltaOutputGate,
}
impl Fixture {
    fn new(dtype: DataType) -> Self {
        let mut weights = BTreeMap::new();
        for (name, shape, salt) in [
            ("qkvz", vec![C + V, H], 1),
            ("ba", vec![2 * HV, H], 5),
            ("conv", vec![C, K], 7),
            ("decay", vec![HV], 11),
            ("dt", vec![HV], 13),
            ("norm", vec![DV], 17),
            ("out", vec![H, V], 19),
        ] {
            let values = (0..shape.iter().product())
                .map(|i| {
                    round(
                        match name {
                            "decay" => -0.25 - (i as f32) * 0.17,
                            "dt" => (i as f32 - 1.5) * 0.31,
                            "norm" => 0.7 + (i as f32) * 0.23,
                            _ => (((i * 13 + salt) % 29) as f32 - 14.) * 0.061,
                        },
                        dtype,
                    )
                })
                .collect();
            weights.insert(name.into(), (shape, values));
        }
        let input = (0..T * H)
            .map(|i| round(((i * 7 % 23) as f32 - 11.) * 0.13, dtype))
            .collect();
        Self {
            weights,
            input,
            dtype,
            output_gate: GatedDeltaOutputGate::Sigmoid,
        }
    }
    fn parameter(&self, name: &str) -> Parameter {
        let shape = self.weights[name].0.clone();
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: self.dtype,
            storage_shape: shape.clone(),
            logical_shape: shape,
            packed_format: None,
        })
    }
    fn linear(&self, input: &[f32], name: &str) -> Vec<f32> {
        let (shape, w) = &self.weights[name];
        (0..shape[0])
            .map(|o| {
                round(
                    input
                        .iter()
                        .enumerate()
                        .map(|(i, x)| x * w[o * input.len() + i])
                        .sum(),
                    self.dtype,
                )
            })
            .collect()
    }
    fn write(&self, path: &std::path::Path) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut header = serde_json::Map::new();
        for (name, (shape, values)) in &self.weights {
            let start = bytes.len();
            for &v in values {
                bytes.extend(match self.dtype {
                    DataType::Float16 => half::f16::from_f32(v).to_le_bytes().to_vec(),
                    DataType::BFloat16 => half::bf16::from_f32(v).to_le_bytes().to_vec(),
                    _ => v.to_le_bytes().to_vec(),
                });
            }
            let dtype = match self.dtype {
                DataType::Float16 => "F16",
                DataType::BFloat16 => "BF16",
                _ => "F32",
            };
            header.insert(
                name.clone(),
                serde_json::json!({"dtype":dtype,"shape":shape,"data_offsets":[start,bytes.len()]}),
            );
        }
        let mut json = serde_json::to_vec(&header).unwrap();
        json.resize(json.len().next_multiple_of(8), b' ');
        let mut file = (json.len() as u64).to_le_bytes().to_vec();
        file.extend(json);
        file.extend(bytes);
        std::fs::write(path, &file).unwrap();
        file
    }
    // Independent literal equations over the complete sequence. No production
    // module helper, graph evaluator or stored output is used as expected data.
    fn scalar(
        &self,
        wrong_order: bool,
        wrong_decay: bool,
        wrong_norm_stage: bool,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let d = self.dtype;
        let mut raws = Vec::new();
        let mut state = vec![0.; HV * DK * DV];
        let mut outputs = Vec::new();
        let mut trajectory = Vec::new();
        for t in 0..T {
            let x = &self.input[t * H..(t + 1) * H];
            let qkvz = self.linear(x, "qkvz");
            let ba = self.linear(x, "ba");
            raws.extend_from_slice(&qkvz[..C]);
            let conv = (0..C)
                .map(|c| {
                    let sum = (0..K)
                        .map(|tap| {
                            let position = t as isize - (K - 1) as isize + tap as isize;
                            if position < 0 {
                                0.
                            } else {
                                raws[position as usize * C + c]
                                    * self.weights["conv"].1[c * K + tap]
                            }
                        })
                        .sum();
                    round(silu(round(sum, d)), d)
                })
                .collect::<Vec<_>>();
            let mut q = conv[..Q].to_vec();
            let mut key = conv[Q..2 * Q].to_vec();
            for values in [&mut q, &mut key] {
                for head in values.chunks_mut(DK) {
                    let norm = (head.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                    for v in head {
                        *v /= norm;
                    }
                }
            }
            let mut out = [0.; V];
            for h in 0..HV {
                let source = if wrong_order { h } else { stored(h) };
                let kh = h / (HV / HK);
                let beta = round(sigmoid(ba[source]), d);
                let dt = self.weights["dt"].1[source];
                let a = ba[HV + source] + dt;
                let effective = self.weights["decay"].1[source];
                let coefficient = if wrong_decay {
                    -effective.exp()
                } else {
                    effective
                };
                let decay = (coefficient * (1. + a.exp()).ln()).exp();
                for i in 0..DK {
                    for j in 0..DV {
                        state[(h * DK + i) * DV + j] *= decay;
                    }
                }
                for j in 0..DV {
                    let old = (0..DK)
                        .map(|i| state[(h * DK + i) * DV + j] * key[kh * DK + i])
                        .sum::<f32>();
                    let delta = (conv[2 * Q + source * DV + j] - old) * beta;
                    for i in 0..DK {
                        state[(h * DK + i) * DV + j] += key[kh * DK + i] * delta;
                    }
                    out[h * DV + j] = round(
                        (0..DK)
                            .map(|i| q[kh * DK + i] * state[(h * DK + i) * DV + j])
                            .sum::<f32>()
                            / (DK as f32).sqrt(),
                        d,
                    );
                }
                let mean = out[h * DV..(h + 1) * DV].iter().map(|v| v * v).sum::<f32>() / DV as f32;
                for j in 0..DV {
                    let normalized = out[h * DV + j] / (mean + EPS).sqrt();
                    let scale = self.weights["norm"].1[j];
                    let weighted = if wrong_norm_stage {
                        round(normalized * scale, d)
                    } else {
                        round(round(normalized, d) * scale, d)
                    };
                    let z = qkvz[C + source * DV + j];
                    out[h * DV + j] = round(
                        weighted
                            * match self.output_gate {
                                GatedDeltaOutputGate::Silu => silu(z),
                                GatedDeltaOutputGate::Sigmoid => sigmoid(z),
                            },
                        d,
                    );
                }
            }
            // The source output matrix is tiled, independently of recurrence state.
            let mut tiled = vec![0.; V];
            for h in 0..HV {
                tiled[stored(h) * DV..(stored(h) + 1) * DV]
                    .copy_from_slice(&out[h * DV..(h + 1) * DV]);
            }
            outputs.extend(self.linear(&tiled, "out"));
            trajectory.extend_from_slice(&state);
        }
        let history = (0..C)
            .flat_map(|c| {
                let raws = &raws;
                (0..K - 1).map(move |i| raws[(T - (K - 1) + i) * C + c])
            })
            .collect();
        (outputs, state, history, trajectory)
    }
}
fn near(actual: &[f32], wanted: &[f32], dtype: DataType) {
    assert_eq!(actual.len(), wanted.len());
    let tol = if dtype == DataType::Float32 {
        1e-5
    } else {
        0.003
    };
    for (&a, &b) in actual.iter().zip(wanted) {
        assert!((a - b).abs() <= tol * (1. + b.abs()), "{a} != {b}");
    }
}
fn run(dtype: DataType) {
    run_gate(dtype, GatedDeltaOutputGate::Sigmoid);
}
fn run_gate(dtype: DataType, output_gate: GatedDeltaOutputGate) {
    let mut fixture = Fixture::new(dtype);
    fixture.output_gate = output_gate;
    let expected = fixture.scalar(false, false, false);
    let mut wrong_gate = Fixture::new(dtype);
    wrong_gate.output_gate = match output_gate {
        GatedDeltaOutputGate::Silu => GatedDeltaOutputGate::Sigmoid,
        GatedDeltaOutputGate::Sigmoid => GatedDeltaOutputGate::Silu,
    };
    let wrong_gate = wrong_gate.scalar(false, false, false);
    assert!(
        expected
            .0
            .iter()
            .zip(&wrong_gate.0)
            .any(|(a, b)| (a - b).abs() > 0.003 * (1. + a.abs())),
        "actual output-gate choice must be distinguished under end-to-end acceptance tolerance"
    );
    for wrong in [
        fixture.scalar(true, false, false),
        fixture.scalar(false, true, false),
    ] {
        assert!(
            expected
                .0
                .iter()
                .zip(&wrong.0)
                .any(|(a, b)| (a - b).abs() > 0.0001)
        );
    }
    if dtype != DataType::Float32 {
        let wrong = fixture.scalar(false, false, true);
        assert!(
            expected
                .0
                .iter()
                .zip(&wrong.0)
                .any(|(a, b)| a.to_bits() != b.to_bits()),
            "half norm-stage counterexample must differ before tolerance"
        );
    }
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 160,
        max_inline_bytes: 4096,
    });
    let time = graph.symbol("time").unwrap();
    let input = graph
        .input("input", dtype, vec![1.into(), time, H.into()])
        .unwrap();
    let conv = graph
        .input("past_conv", dtype, vec![1.into(), C.into(), (K - 1).into()])
        .unwrap();
    let state = graph
        .input(
            "state",
            DataType::Float32,
            vec![1.into(), HV.into(), DK.into(), DV.into()],
        )
        .unwrap();
    let module = GatedDeltaMixer::new(
        GatedDeltaMixerConfig {
            hidden: H,
            core: GatedDeltaConfig {
                key_heads: HK,
                value_heads: HV,
                key_width: DK,
                value_width: DV,
                l2_epsilon: 1e-6,
                query_scale: 1. / (DK as f32).sqrt(),
                trajectory: true,
            },
            dtype,
            norm_epsilon: EPS,
            output_gate,
            stored_value_layout: ValueHeadLayout::Tiled,
            output_value_layout: ValueHeadLayout::Tiled,
        },
        GatedDeltaMixerWeights {
            qkv_gate: ProjectionPairWeights::Concatenated(fixture.parameter("qkvz")),
            beta_alpha: ProjectionPairWeights::Concatenated(fixture.parameter("ba")),
            convolution: fixture.parameter("conv"),
            decay: fixture.parameter("decay"),
            dt_bias: fixture.parameter("dt"),
            norm: fixture.parameter("norm"),
            output: fixture.parameter("out"),
        },
    )
    .unwrap();
    // Late foreign state cannot leave projections/parameters registered.
    let mut other = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let bad = other
        .input(
            "bad",
            DataType::Float32,
            vec![1.into(), HV.into(), DK.into(), DV.into()],
        )
        .unwrap();
    assert!(
        module
            .forward(
                &mut graph.ops(),
                GatedDeltaMixerInputs {
                    hidden: input.clone(),
                    convolution_history: Some(conv.clone()),
                    recurrent_state: Some(bad)
                }
            )
            .is_err()
    );
    let result = module
        .forward(
            &mut graph.ops(),
            GatedDeltaMixerInputs {
                hidden: input,
                convolution_history: Some(conv),
                recurrent_state: Some(state),
            },
        )
        .unwrap();
    graph.output("output", &result.output).unwrap();
    graph
        .output("present_conv", &result.convolution_history)
        .unwrap();
    graph
        .output("present_state", &result.recurrent_state)
        .unwrap();
    graph
        .output("trajectory", &result.trajectory.unwrap())
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.safetensors");
    let original = fixture.write(&path);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            graph.finish().unwrap(),
            vec![KeyedWeightFile::safetensors(&path)],
        )
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    for chunks in [vec![4], vec![1, 2, 1]] {
        let mut offset = 0;
        let mut conv = tensor(vec![1, C, K - 1], &[0.; C * (K - 1)], dtype);
        let mut state = Tensor::from_f32(&[1, HV, DK, DV], &[0.; HV * DK * DV]).unwrap();
        for n in chunks {
            let input = tensor(
                vec![1, n, H],
                &fixture.input[offset * H..(offset + n) * H],
                dtype,
            );
            let out = session
                .run(&[("input", &input), ("past_conv", &conv), ("state", &state)])
                .unwrap();
            near(
                &observed(&out[0]),
                &expected.0[offset * H..(offset + n) * H],
                dtype,
            );
            near(
                &out[3].to_vec_f32(),
                &expected.3[offset * HV * DK * DV..(offset + n) * HV * DK * DV],
                dtype,
            );
            let mut out = out.into_iter();
            drop(out.next());
            conv = out.next().unwrap();
            state = out.next().unwrap();
            offset += n;
        }
        near(&observed(&conv), &expected.2, dtype);
        near(&state.to_vec_f32(), &expected.1, dtype);
    }
    assert_eq!(std::fs::read(path).unwrap(), original);
}
#[test]
fn gated_delta_mixer_f32_tiled_source_whole_and_chunks_match_all_scalar_state() {
    run(DataType::Float32);
}
#[test]
fn gated_delta_mixer_f16_stage_rounding_and_original_source_match_scalar() {
    run(DataType::Float16);
}
#[test]
fn gated_delta_mixer_bf16_stage_rounding_and_original_source_match_scalar() {
    run(DataType::BFloat16);
}

#[test]
fn gated_rms_f32_uses_canonical_normalization() {
    let dtype = DataType::Float32;
    let fixture = Fixture::new(dtype);
    let mut builder = GraphBuilder::new(Limits {
        max_nodes: 30,
        max_inline_bytes: 1024,
    });
    let x = builder
        .input("x", dtype, vec![32.into(), DV.into()])
        .unwrap();
    let z = builder
        .input("z", dtype, vec![32.into(), DV.into()])
        .unwrap();
    let outputs = RmsNormGated::new(
        fixture.parameter("norm"),
        EPS,
        dtype,
        GatedDeltaOutputGate::Silu,
    )
    .unwrap()
    .forward(
        &mut builder.ops(),
        RmsNormGatedInputs { hidden: x, gate: z },
    )
    .unwrap();
    builder.output("gated", &outputs.output).unwrap();
    builder.output("weighted", &outputs.weighted).unwrap();
    let graph = builder.finish().unwrap();
    let weighted = graph.node(graph.value(graph.outputs()[1]).producer().unwrap());
    assert_eq!(weighted.op_type, "RMSNormalization");
    assert_eq!(weighted.inputs()[0], Some(graph.inputs()[0]));
}

// Observe the actual reusable semantic stage; end-to-end projection tolerance
// must not hide a misplaced half cast. Exact weighted half bytes are expected
// before any transcendental gate or later reduction can smear the difference.
#[test]
fn gated_rms_half_cast_before_scale_is_observed_at_actual_native_stage() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let fixture = Fixture::new(dtype);
        let input = (0..32 * DV)
            .map(|i| round(((i * 17 % 37) as f32 - 18.) * 0.071, dtype))
            .collect::<Vec<_>>();
        let gate = (0..32 * DV)
            .map(|i| round((i % 7) as f32 * 0.13 + 0.7, dtype))
            .collect::<Vec<_>>();
        let scale = &fixture.weights["norm"].1;
        let mut expected = Vec::new();
        let mut wrong = Vec::new();
        let mut gated = Vec::new();
        for (values, gates) in input.chunks(DV).zip(gate.chunks(DV)) {
            let rms = (values.iter().map(|v| v * v).sum::<f32>() / DV as f32 + EPS).sqrt();
            for (i, (&v, &g)) in values.iter().zip(gates).enumerate() {
                let weighted = round(round(v / rms, dtype) * scale[i], dtype);
                expected.push(weighted);
                wrong.push(round(v / rms * scale[i], dtype));
                gated.push(round(weighted * sigmoid(g), dtype));
            }
        }
        let wanted = tensor(vec![32, DV], &expected, dtype);
        let mutant = tensor(vec![32, DV], &wrong, dtype);
        assert_ne!(
            wanted.as_bytes(),
            mutant.as_bytes(),
            "wrong cast placement must fail the SAME exact stage criterion"
        );
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 30,
            max_inline_bytes: 1024,
        });
        let x = graph.input("x", dtype, vec![32.into(), DV.into()]).unwrap();
        let z = graph.input("z", dtype, vec![32.into(), DV.into()]).unwrap();
        let outputs = RmsNormGated::new(
            fixture.parameter("norm"),
            EPS,
            dtype,
            GatedDeltaOutputGate::Sigmoid,
        )
        .unwrap()
        .forward(&mut graph.ops(), RmsNormGatedInputs { hidden: x, gate: z })
        .unwrap();
        graph.output("gated", &outputs.output).unwrap();
        graph.output("weighted", &outputs.weighted).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("norm.safetensors");
        // Only this source parameter is used by the stage graph.
        let mut one = Fixture::new(dtype);
        one.weights.retain(|name, _| name == "norm");
        one.write(&path);
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                graph.finish().unwrap(),
                vec![KeyedWeightFile::safetensors(&path)],
            )
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let x = tensor(vec![32, DV], &input, dtype);
        let z = tensor(vec![32, DV], &gate, dtype);
        let outputs = session.run(&[("x", &x), ("z", &z)]).unwrap();
        assert_eq!(
            outputs[1].as_bytes(),
            wanted.as_bytes(),
            "actual Native normalized-then-compute-cast-then-scale bytes"
        );
        near(&observed(&outputs[0]), &gated, dtype);
    }
}

#[test]
fn gated_delta_mixer_silu_is_explicit_independent_output_gate_control() {
    run_gate(DataType::Float32, GatedDeltaOutputGate::Silu);
}
