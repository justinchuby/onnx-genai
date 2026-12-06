//! Original keyed source, independent routed + sigmoid-gated shared scalar.
use onnx_genai_mobius::{
    builder::{GraphBuilder, Limits, Module, Parameter},
    component::TensorBinding,
    nn::{
        Activation, ExpertGateUp, ExpertLinear, GatedMlp, Linear, RoutedMlp, RoutedWithShared,
        Routing, SelectedNormalization,
    },
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::KeyedWeightFile;
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::collections::BTreeMap;
const H: usize = 3;
const E: usize = 3;
const M: usize = 4;
const SHARED: usize = 5;
struct Fixture {
    weights: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    storage: DataType,
}
impl Fixture {
    fn new(storage: DataType) -> Self {
        let mut weights = BTreeMap::new();
        for (name, shape, salt) in [
            ("router", vec![E, H], 1),
            ("eg", vec![E, M, H], 3),
            ("eu", vec![E, M, H], 7),
            ("ed", vec![E, H, M], 11),
            ("sg", vec![SHARED, H], 13),
            ("su", vec![SHARED, H], 17),
            ("sd", vec![H, SHARED], 19),
            ("scalar", vec![1, H], 23),
        ] {
            let values: Vec<f32> = (0..shape.iter().product::<usize>())
                .map(|i| {
                    let v = (((i * 7 + salt) % 23) as f32 - 11.) * 0.11;
                    if storage == DataType::Float16 {
                        half::f16::from_f32(v).to_f32()
                    } else {
                        v
                    }
                })
                .collect();
            weights.insert(name.into(), (shape, values));
        }
        let scalar = weights["scalar"].1.clone();
        weights.insert("scalar_vector".into(), (vec![H], scalar));
        Self { weights, storage }
    }
    fn p(&self, name: &str) -> Parameter {
        let shape = self.weights[name].0.clone();
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: self.storage,
            storage_shape: shape.clone(),
            logical_shape: shape,
            packed_format: None,
        })
    }
    fn linear(&self, name: &str) -> Linear {
        Linear::new(self.p(name), None, DataType::Float32).unwrap()
    }
    fn routed(&self) -> RoutedMlp {
        RoutedMlp::new(
            self.linear("router"),
            ExpertGateUp::separate(
                ExpertLinear::new(self.p("eg")).unwrap(),
                ExpertLinear::new(self.p("eu")).unwrap(),
            )
            .unwrap(),
            ExpertLinear::new(self.p("ed")).unwrap(),
            Activation::Silu,
            Routing {
                selected: 2,
                normalization: SelectedNormalization::Sum { floor: 1e-8 },
                output_scale: 1.,
            },
        )
        .unwrap()
    }
    fn shared(&self) -> GatedMlp {
        GatedMlp::new(
            onnx_genai_mobius::nn::ProjectionPair::separate(self.linear("sg"), self.linear("su"))
                .unwrap(),
            self.linear("sd"),
            Activation::Silu,
        )
        .unwrap()
    }
    fn module(&self) -> RoutedWithShared {
        RoutedWithShared::new(
            self.routed(),
            self.shared(),
            self.linear("scalar"),
            DataType::Float32,
        )
        .unwrap()
    }
    fn write(&self, path: &std::path::Path) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, (shape, values)) in &self.weights {
            let start = payload.len();
            for &v in values {
                payload.extend(if self.storage == DataType::Float16 {
                    half::f16::from_f32(v).to_le_bytes().to_vec()
                } else {
                    v.to_le_bytes().to_vec()
                });
            }
            header.insert(name.clone(),serde_json::json!({"dtype":if self.storage==DataType::Float16{"F16"}else{"F32"},"shape":shape,"data_offsets":[start,payload.len()]}));
        }
        let mut json = serde_json::to_vec(&header).unwrap();
        json.resize(json.len().next_multiple_of(8), b' ');
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend(json);
        bytes.extend(payload);
        std::fs::write(path, &bytes).unwrap();
        bytes
    }
    // Literal independent scalar: full softmax -> top2 renorm, each original
    // expert gate/up/down; shared MLP has distinct intermediate dimension5.
    fn scalar(&self, input: &[f32], no_gate: bool, omit_shared: bool) -> Vec<f32> {
        input
            .chunks_exact(H)
            .flat_map(|x| {
                let matrix = |name: &str,
                              expert: usize,
                              out: usize,
                              width: usize,
                              input: &[f32]|
                 -> Vec<f32> {
                    let w = &self.weights[name].1;
                    (0..out)
                        .map(|o| {
                            (0..width)
                                .map(|i| input[i] * w[(expert * out + o) * width + i])
                                .sum()
                        })
                        .collect()
                };
                let logits = matrix("router", 0, E, H, x);
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp = logits.iter().map(|v| (v - max).exp()).collect::<Vec<_>>();
                let denom = exp.iter().sum::<f32>();
                let probabilities = exp.iter().map(|v| v / denom).collect::<Vec<_>>();
                let mut ids = (0..E).collect::<Vec<_>>();
                ids.sort_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]));
                assert!(
                    (probabilities[ids[1]] - probabilities[ids[2]]).abs() > 1e-6,
                    "fixture routing boundary is not a tie"
                );
                let selected_sum = probabilities[ids[0]] + probabilities[ids[1]];
                let mut output = vec![0.; H];
                for &expert in &ids[..2] {
                    let gate = matrix("eg", expert, M, H, x);
                    let up = matrix("eu", expert, M, H, x);
                    let product = gate
                        .iter()
                        .zip(up)
                        .map(|(&g, u)| g / (1. + (-g).exp()) * u)
                        .collect::<Vec<_>>();
                    let down = matrix("ed", expert, H, M, &product);
                    for (o, v) in output.iter_mut().zip(down) {
                        *o += probabilities[expert] / selected_sum * v;
                    }
                }
                if !omit_shared {
                    let gate = matrix("sg", 0, SHARED, H, x);
                    let up = matrix("su", 0, SHARED, H, x);
                    let product = gate
                        .iter()
                        .zip(up)
                        .map(|(&g, u)| g / (1. + (-g).exp()) * u)
                        .collect::<Vec<_>>();
                    let shared = matrix("sd", 0, H, SHARED, &product);
                    let scalar = matrix("scalar", 0, 1, H, x)[0];
                    let scalar = if no_gate {
                        1.
                    } else {
                        1. / (1. + (-scalar).exp())
                    };
                    for (o, v) in output.iter_mut().zip(shared) {
                        *o += scalar * v;
                    }
                }
                output
            })
            .collect()
    }
}
fn near(actual: &[f32], wanted: &[f32]) {
    assert_eq!(actual.len(), wanted.len());
    for (&a, &b) in actual.iter().zip(wanted) {
        assert!((a - b).abs() <= 2e-5 * (1. + b.abs()), "{a} != {b}");
    }
}
fn case(storage: DataType) {
    case_with_vector(storage, false);
}
fn case_with_vector(storage: DataType, vector: bool) {
    let fixture = Fixture::new(storage);
    let module = if vector {
        RoutedWithShared::from_vector_gate(
            fixture.routed(),
            fixture.shared(),
            fixture.p("scalar_vector"),
            DataType::Float32,
        )
        .unwrap()
    } else {
        fixture.module()
    };
    assert!(
        RoutedWithShared::from_vector_gate(
            fixture.routed(),
            fixture.shared(),
            fixture.p("scalar"),
            DataType::Float32
        )
        .is_err()
    );
    // Pure constructor refusal before any graph/source exists.
    assert!(
        RoutedWithShared::new(
            fixture.routed(),
            fixture.shared(),
            fixture.linear("router"),
            DataType::Float32
        )
        .is_err()
    );
    assert!(
        RoutedWithShared::new(
            fixture.routed(),
            fixture.shared(),
            fixture.linear("scalar"),
            DataType::Float16
        )
        .is_err()
    );
    // Constructor must inspect both real affine compute dtypes, even when
    // one branch differs from its F32 sibling. No graph/initializer was emitted.
    let mixed_pair = onnx_genai_mobius::nn::ProjectionPair::separate(
        fixture.linear("sg"),
        Linear::new(fixture.p("su"), None, DataType::Float16).unwrap(),
    )
    .unwrap();
    assert_eq!(
        mixed_pair.output_dtypes(),
        [DataType::Float32, DataType::Float16]
    );
    let mixed_shared = GatedMlp::new(mixed_pair, fixture.linear("sd"), Activation::Silu).unwrap();
    let error = RoutedWithShared::new(
        fixture.routed(),
        mixed_shared,
        fixture.linear("scalar"),
        DataType::Float32,
    )
    .err()
    .unwrap()
    .to_string();
    assert!(
        error.contains("routed-with-shared requires explicitly F32")
            && error.contains("shared pair output dtypes [Float32, Float16]"),
        "{error}"
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.safetensors");
    let original = fixture.write(&path);
    // SAME Module/Parameters across graphs, then twice within each graph; no
    // generated naming collision and no shared mutable execution object.
    for (b, s) in [(2usize, 3usize), (1, 2)] {
        let input = (0..b * s * H)
            .map(|i| ((i * 11 % 31) as f32 - 15.) * 0.083 + 0.017)
            .collect::<Vec<_>>();
        let expected = fixture.scalar(&input, false, false);
        for wrong in [
            fixture.scalar(&input, true, false),
            fixture.scalar(&input, false, true),
        ] {
            assert!(
                expected
                    .iter()
                    .zip(wrong)
                    .any(|(&a, b)| (a - b).abs() > 2e-5 * (1. + a.abs())),
                "wrong ungated/omitted shared branch must violate SAME actual acceptance tolerance"
            );
        }
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 100,
            max_inline_bytes: 4096,
        });
        let x = graph
            .input("x", DataType::Float32, vec![b.into(), s.into(), H.into()])
            .unwrap();
        let mut foreign = GraphBuilder::new(Limits {
            max_nodes: 1,
            max_inline_bytes: 0,
        });
        let bad = foreign
            .input("bad", DataType::Float32, vec![b.into(), s.into(), H.into()])
            .unwrap();
        let error = match module.forward(&mut graph.ops(), bad) {
            Ok(_) => panic!("foreign input accepted"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("different graph"));
        let a = module.forward(&mut graph.ops(), x.clone()).unwrap();
        let z = module.forward(&mut graph.ops(), x).unwrap();
        graph.output("a", &a).unwrap();
        graph.output("z", &z).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                graph.finish().unwrap(),
                vec![KeyedWeightFile::safetensors(&path)],
            )
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let input = Tensor::from_f32(&[b, s, H], &input).unwrap();
        for _ in 0..2 {
            let actual = session.run(&[("x", &input)]).unwrap();
            assert_eq!(actual[0].shape, vec![b, s, H]);
            near(&actual[0].to_vec_f32(), &expected);
            near(&actual[1].to_vec_f32(), &expected);
        }
    }
    assert_eq!(std::fs::read(path).unwrap(), original);
}
#[test]
fn routed_with_shared_f32_original_sources_scalar_all_values_reuse_and_foreign_retry() {
    case(DataType::Float32);
}
#[test]
fn routed_with_shared_f16_original_storage_explicit_f32_compute_matches_scalar() {
    case(DataType::Float16);
}

#[test]
fn routed_with_shared_original_vector_gate_f32_and_half_storage_full_scalar_retry() {
    case_with_vector(DataType::Float32, true);
    case_with_vector(DataType::Float16, true);
}
