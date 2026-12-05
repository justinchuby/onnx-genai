//! Literal gated-delta equations vs real Native standard-op execution.
use onnx_genai_mobius::{
    builder::{GraphBuilder, Limits, Module},
    nn::{GatedDeltaConfig, GatedDeltaCore, GatedDeltaInputs},
};
use onnx_runtime_ir::DataType;
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
const HK: usize = 2;
const HV: usize = 4;
const DK: usize = 3;
const DV: usize = 2;
const T: usize = 3;
const EPS: f32 = 1e-6;
fn config() -> GatedDeltaConfig {
    GatedDeltaConfig {
        key_heads: HK,
        value_heads: HV,
        key_width: DK,
        value_width: DV,
        l2_epsilon: EPS,
        query_scale: (DK as f32).sqrt().recip(),
        trajectory: true,
    }
}
struct Data {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
    initial: Vec<f32>,
}
impl Data {
    fn new() -> Self {
        let mut q = (0..T * HK * DK)
            .map(|i| (i as f32 - 5.) * 0.09)
            .collect::<Vec<_>>();
        let mut k = (0..T * HK * DK)
            .map(|i| (8. - i as f32) * 0.07)
            .collect::<Vec<_>>();
        q[HK * DK..HK * DK + DK].fill(0.);
        k[..DK].fill(0.);
        q[2 * HK * DK..2 * HK * DK + DK].fill(1e-9);
        k[2 * HK * DK..2 * HK * DK + DK].fill(-2e-9);
        Self {
            q,
            k,
            v: (0..T * HV * DV).map(|i| (i as f32 - 7.) * 0.13).collect(),
            g: (0..T * HV).map(|i| -0.03 * (1. + i as f32)).collect(),
            beta: (0..T * HV).map(|i| 0.2 + 0.035 * i as f32).collect(),
            initial: (0..HV * DK * DV).map(|i| (i as f32 - 9.) * 0.017).collect(),
        }
    }
    fn scalar(&self, wrong_clamp: bool, extra_scale: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let normalize = |values: &[f32]| {
            let sum = values.iter().map(|v| v * v).sum::<f32>();
            let norm = if wrong_clamp {
                sum.sqrt().max(EPS)
            } else {
                (sum + EPS).sqrt()
            };
            values.iter().map(|v| v / norm).collect::<Vec<_>>()
        };
        let mut state = self.initial.clone();
        let mut output = Vec::new();
        let mut trajectory = Vec::new();
        for t in 0..T {
            for h in 0..HV {
                let hk = h / (HV / HK);
                let start = (t * HK + hk) * DK;
                let q = normalize(&self.q[start..start + DK]);
                let k = normalize(&self.k[start..start + DK]);
                let base = h * DK * DV;
                let decay = self.g[t * HV + h].exp();
                for value in &mut state[base..base + DK * DV] {
                    *value *= decay;
                }
                for j in 0..DV {
                    let retrieved = (0..DK)
                        .map(|i| state[base + i * DV + j] * k[i])
                        .sum::<f32>();
                    let delta = (self.v[(t * HV + h) * DV + j] - retrieved) * self.beta[t * HV + h];
                    for (i, &key) in k.iter().enumerate() {
                        state[base + i * DV + j] += key * delta;
                    }
                    let scale = config().query_scale
                        * if extra_scale {
                            config().query_scale
                        } else {
                            1.
                        };
                    output.push(
                        (0..DK)
                            .map(|i| q[i] * state[base + i * DV + j])
                            .sum::<f32>()
                            * scale,
                    );
                }
            }
            trajectory.extend_from_slice(&state);
        }
        (output, state, trajectory)
    }
}
fn near(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() < 4e-6 * (1. + e.abs()),
            "[{i}] actual={a} scalar={e}"
        );
    }
}
#[test]
fn grouped_gated_delta_full_chunked_state_trajectory_zero_nearzero_match_scalar() {
    let data = Data::new();
    let (expected, final_state, trajectory) = data.scalar(false, false);
    let (wrong, _, _) = data.scalar(true, false);
    assert!(
        wrong
            .iter()
            .zip(&expected)
            .any(|(a, b)| (a - b).abs() > 1e-5),
        "near-zero vectors must distinguish sum+epsilon from max(norm,epsilon)"
    );
    let (wrong, _, _) = data.scalar(false, true);
    assert!(
        wrong
            .iter()
            .zip(&expected)
            .any(|(a, b)| (a - b).abs() > 0.001),
        "readout scale must not be applied twice"
    );
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 40,
        max_inline_bytes: 1024,
    });
    let time = graph.symbol("time").unwrap();
    let q = graph
        .input(
            "q",
            DataType::Float32,
            vec![1.into(), time, (HK * DK).into()],
        )
        .unwrap();
    let k = graph
        .input(
            "k",
            DataType::Float32,
            vec![1.into(), time, (HK * DK).into()],
        )
        .unwrap();
    let v = graph
        .input(
            "v",
            DataType::Float32,
            vec![1.into(), time, (HV * DV).into()],
        )
        .unwrap();
    let g = graph
        .input("g", DataType::Float32, vec![1.into(), time, HV.into()])
        .unwrap();
    let beta = graph
        .input("beta", DataType::Float32, vec![1.into(), time, HV.into()])
        .unwrap();
    let past = graph
        .input(
            "past",
            DataType::Float32,
            vec![1.into(), HV.into(), DK.into(), DV.into()],
        )
        .unwrap();
    let module = GatedDeltaCore::new(config()).unwrap();
    let result = module
        .forward(
            &mut graph.ops(),
            GatedDeltaInputs {
                query: q,
                key: k,
                value: v,
                log_decay: g,
                beta,
                past: Some(past),
            },
        )
        .unwrap();
    graph.output("out", &result.output).unwrap();
    graph.output("state", &result.present).unwrap();
    graph
        .output("trajectory", &result.trajectory.unwrap())
        .unwrap();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph.finish().unwrap(), vec![])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    for chunks in [vec![3], vec![1, 2], vec![2, 1]] {
        let mut offset = 0;
        let mut state = data.initial.clone();
        for length in chunks {
            let specifications = [
                ("q", &data.q, HK * DK),
                ("k", &data.k, HK * DK),
                ("v", &data.v, HV * DV),
                ("g", &data.g, HV),
                ("beta", &data.beta, HV),
            ];
            let tensors = specifications
                .into_iter()
                .map(|(name, values, width)| {
                    (
                        name,
                        Tensor::from_f32(
                            &[1, length, width],
                            &values[offset * width..(offset + length) * width],
                        )
                        .unwrap(),
                    )
                })
                .collect::<Vec<_>>();
            let past = Tensor::from_f32(&[1, HV, DK, DV], &state).unwrap();
            let mut inputs = tensors
                .iter()
                .map(|(name, tensor)| (*name, tensor))
                .collect::<Vec<_>>();
            inputs.push(("past", &past));
            let outputs = session.run(&inputs).unwrap();
            assert_eq!(outputs[0].shape, vec![1, length, HV * DV]);
            assert_eq!(outputs[1].shape, vec![1, HV, DK, DV]);
            assert_eq!(outputs[2].shape, vec![1, length, HV, DK, DV]);
            near(
                &outputs[0].to_vec_f32(),
                &expected[offset * HV * DV..(offset + length) * HV * DV],
            );
            near(
                &outputs[2].to_vec_f32(),
                &trajectory[offset * HV * DK * DV..(offset + length) * HV * DK * DV],
            );
            state = outputs[1].to_vec_f32();
            offset += length;
        }
        near(&state, &final_state);
        assert_eq!(offset, T);
    }
}
