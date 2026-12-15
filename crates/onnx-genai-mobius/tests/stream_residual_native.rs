//! Original SafeTensors parameters and independently evaluated scalar equations.
//! This validates reusable modules, not a Qwen4 decoder/frontend or full model.
use onnx_genai_mobius::{
    builder::{GraphBuilder, Limits, Module, Parameter},
    component::TensorBinding,
    nn::{GatedResidual, GroupedRmsNorm, Linear, ScaleConvention, StreamGeometry, StreamMixer},
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{KeyedWeightFile, safetensors_index};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::collections::BTreeMap;

struct Weights {
    values: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}
impl Weights {
    fn new(c: usize, h: usize, l: usize) -> Self {
        let n = c * h;
        let delta = (0..n).map(|i| (i as f32 - 2.) * 0.027).collect::<Vec<_>>();
        let mut values = BTreeMap::from([
            ("delta".into(), (vec![n], delta.clone())),
            (
                "effective".into(),
                (vec![n], delta.iter().map(|v| 1. + v).collect()),
            ),
            (
                "down".into(),
                (
                    vec![l, n],
                    (0..l * n)
                        .map(|i| ((i * 7 % 23) as f32 - 11.) * 0.035)
                        .collect(),
                ),
            ),
            (
                "up".into(),
                (
                    vec![n, l],
                    (0..n * l)
                        .map(|i| ((i * 5 % 19) as f32 - 9.) * 0.045)
                        .collect(),
                ),
            ),
            (
                "inject".into(),
                (
                    vec![c, n],
                    (0..c * n)
                        .map(|i| ((i * 3 % 17) as f32 - 8.) * 0.07)
                        .collect(),
                ),
            ),
        ]);
        let combined = values["down"]
            .1
            .iter()
            .chain(&values["inject"].1)
            .copied()
            .collect();
        values.insert("combined".into(), (vec![l + c, n], combined));
        Self { values }
    }
    fn write(&self, path: &std::path::Path) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut payload = vec![];
        for (name, (shape, values)) in &self.values {
            let start = payload.len();
            for value in values {
                payload.extend(value.to_le_bytes());
            }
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
}
fn round(v: f32, d: DataType) -> f32 {
    match d {
        DataType::Float16 => half::f16::from_f32(v).to_f32(),
        DataType::BFloat16 => half::bf16::from_f32(v).to_f32(),
        _ => v,
    }
}
fn tensor(shape: Vec<usize>, values: &[f32], dtype: DataType) -> Tensor {
    let bytes = values
        .iter()
        .flat_map(|&v| match dtype {
            DataType::Float16 => half::f16::from_f32(v).to_le_bytes().to_vec(),
            DataType::BFloat16 => half::bf16::from_f32(v).to_le_bytes().to_vec(),
            _ => v.to_le_bytes().to_vec(),
        })
        .collect::<Vec<_>>();
    Tensor::from_raw(dtype, shape, &bytes).unwrap()
}
fn matrix(x: &[f32], w: &[f32], out: usize, d: DataType) -> Vec<f32> {
    (0..out)
        .map(|o| {
            round(
                x.iter()
                    .enumerate()
                    .map(|(i, v)| v * round(w[o * x.len() + i], d))
                    .sum(),
                d,
            )
        })
        .collect()
}
fn scalar_row(
    x: &[f32],
    block: &[f32],
    w: &Weights,
    c: usize,
    h: usize,
    l: usize,
    d: DataType,
) -> [Vec<f32>; 4] {
    let r = |v| round(v, d);
    let n = c * h;
    let mut norm = vec![0.; n];
    for g in 0..c {
        let row = &x[g * h..(g + 1) * h];
        let inv = (row.iter().map(|x| x * x).sum::<f32>() / h as f32 + 1e-6)
            .sqrt()
            .recip();
        for j in 0..h {
            norm[g * h + j] = r(row[j] * inv * w.values["effective"].1[g * h + j]);
        }
    }
    let low = matrix(&norm, &w.values["down"].1, l, d)
        .into_iter()
        .map(|v| {
            let v = r(v / c as f32);
            r(v / (1. + (-v).exp()))
        })
        .collect::<Vec<_>>();
    let gates = matrix(&low, &w.values["up"].1, n, d)
        .into_iter()
        .map(|v| r(1. / (1. + (-v).exp())))
        .collect::<Vec<_>>();
    let mixed = (0..h)
        .map(|j| {
            r((0..c)
                .map(|g| r(gates[g * h + j] * norm[g * h + j]))
                .sum::<f32>()
                / c as f32)
        })
        .collect::<Vec<_>>();
    let inject = matrix(&norm, &w.values["inject"].1, c, d)
        .into_iter()
        .map(|v| {
            let v = r(v / c as f32);
            r(2. * r(1. / (1. + (-v).exp())))
        })
        .collect::<Vec<_>>();
    let combined = (0..n)
        .map(|i| r(x[i] + r(block[i % h] * inject[i / h])))
        .collect();
    [norm, mixed, inject, combined]
}
fn graph() -> GraphBuilder {
    GraphBuilder::new(Limits {
        max_nodes: 1024,
        max_inline_bytes: 1 << 18,
    })
}
fn modules(
    bytes: &[u8],
    c: usize,
    h: usize,
    l: usize,
    dtype: DataType,
    effective: bool,
) -> (StreamMixer, GatedResidual) {
    modules_with_combined(bytes, c, h, l, dtype, effective, false)
}
fn modules_with_combined(
    bytes: &[u8],
    c: usize,
    h: usize,
    l: usize,
    dtype: DataType,
    effective: bool,
    combined: bool,
) -> (StreamMixer, GatedResidual) {
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let index = safetensors_index(&bytes[..8 + len], bytes.len() as u64).unwrap();
    let param = |name: &str| {
        let t = &index[name];
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: t.dtype,
            storage_shape: t.shape.clone(),
            logical_shape: t.shape.clone(),
            packed_format: None,
        })
    };
    let linear = |name| Linear::new(param(name), None, dtype).unwrap();
    let norm = GroupedRmsNorm::new(
        param(if effective { "effective" } else { "delta" }),
        h,
        1e-6,
        if effective {
            ScaleConvention::Effective
        } else {
            ScaleConvention::OffsetOne
        },
    )
    .unwrap();
    let mixer = StreamMixer::new(
        StreamGeometry::new(c, h, l).unwrap(),
        norm.clone(),
        linear("down"),
        linear("up"),
    )
    .unwrap();
    let residual = if combined {
        GatedResidual::from_combined(
            StreamGeometry::new(c, h, l).unwrap(),
            norm,
            linear("combined"),
            linear("up"),
        )
        .unwrap()
    } else {
        GatedResidual::new(mixer.clone(), linear("inject")).unwrap()
    };
    (mixer, residual)
}
fn run_case(b: usize, s: usize, c: usize, h: usize, l: usize, dtype: DataType) {
    run_projection_case(b, s, c, h, l, dtype, false);
}
fn run_projection_case(
    b: usize,
    s: usize,
    c: usize,
    h: usize,
    l: usize,
    dtype: DataType,
    combined: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.safetensors");
    let w = Weights::new(c, h, l);
    let bytes = w.write(&path);
    let n = c * h;
    let x = (0..b * s * n)
        .map(|i| round(((i * 13 % 41) as f32 - 20.) * 0.071, dtype))
        .collect::<Vec<_>>();
    let block = (0..b * s * h)
        .map(|i| round(((i * 11 % 29) as f32 - 14.) * 0.11, dtype))
        .collect::<Vec<_>>();
    let mut expected: [Vec<f32>; 4] = std::array::from_fn(|_| vec![]);
    for row in 0..b * s {
        let result = scalar_row(
            &x[row * n..(row + 1) * n],
            &block[row * h..(row + 1) * h],
            &w,
            c,
            h,
            l,
            dtype,
        );
        for (dst, src) in expected.iter_mut().zip(result) {
            dst.extend(src);
        }
    }
    // Same graph-independent modules are lowered into independent actual graphs.
    for effective in [false, true] {
        let (mixer, residual) = modules_with_combined(&bytes, c, h, l, dtype, effective, combined);
        let mut g = graph();
        let input = g
            .input("hyper", dtype, vec![b.into(), s.into(), n.into()])
            .unwrap();
        let block_value = g
            .input("block", dtype, vec![b.into(), s.into(), h.into()])
            .unwrap();
        let readout = mixer.forward(&mut g.ops(), input.clone()).unwrap();
        let state = residual.forward(&mut g.ops(), input).unwrap();
        let normalized = g
            .ops()
            .cast(state.context.normalized(), DataType::Float32)
            .unwrap();
        g.output("normalized", &normalized).unwrap();
        let mixed = g.ops().cast(&state.mixed, DataType::Float32).unwrap();
        g.output("mixed", &mixed).unwrap();
        let weights = g
            .ops()
            .cast(state.context.injection_weights(), DataType::Float32)
            .unwrap();
        g.output("injection", &weights).unwrap();
        let combined_value = state.context.combine(&mut g.ops(), block_value).unwrap();
        let combined_value = g.ops().cast(&combined_value, DataType::Float32).unwrap();
        g.output("combined_output", &combined_value).unwrap();
        let readout = g.ops().cast(&readout, DataType::Float32).unwrap();
        g.output("readout", &readout).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                g.finish().unwrap(),
                vec![KeyedWeightFile::safetensors(&path)],
            )
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let hyper = tensor(vec![b, s, n], &x, dtype);
        let block = tensor(vec![b, s, h], &block, dtype);
        let outputs = session
            .run(&[("hyper", &hyper), ("block", &block)])
            .unwrap();
        assert_eq!(outputs.len(), 5);
        let tolerance = match dtype {
            DataType::Float16 => 0.008,
            DataType::BFloat16 => 0.06,
            _ => 3e-5,
        };
        for (i, output) in outputs.iter().enumerate() {
            let reference = &expected[if i == 4 { 1 } else { i }];
            let actual = output.to_vec_f32();
            assert_eq!(actual.len(), reference.len());
            for (j, (&a, &e)) in actual.iter().zip(reference).enumerate() {
                assert!(
                    (a - e).abs() <= tolerance,
                    "{dtype:?} ({b},{s},{c},{h},{l}) output{i}[{j}] actual {a} expected {e}"
                );
            }
        }
        // Actual source-backed parameters, not initializer constants manufactured by a task.
        for name in [
            if effective { "effective" } else { "delta" },
            "down",
            "up",
            if combined { "combined" } else { "inject" },
        ] {
            let initializer = session.initializer_store().named_initializer(name).unwrap();
            assert!(
                session
                    .initializer_store()
                    .external_mmap_provenance(initializer.weight())
                    .is_some()
            );
        }
    }
    assert_eq!(std::fs::read(path).unwrap(), bytes);
}
#[test]
fn grouped_stream_residual_native_f32_all_values() {
    for (b, s, c, h, l) in [
        (1, 1, 1, 3, 2),
        (2, 3, 2, 4, 3),
        (1, 2, 3, 3, 5),
        (2, 1, 5, 2, 4),
    ] {
        run_case(b, s, c, h, l, DataType::Float32);
    }
}
#[test]
fn grouped_stream_residual_native_half_stage_rounding() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        for (b, s, c, h, l) in [(2, 3, 2, 4, 3), (1, 2, 3, 3, 5)] {
            run_case(b, s, c, h, l, dtype);
        }
    }
}

#[test]
fn grouped_stream_modules_reject_foreign_context_and_invalid_geometry_then_retry() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = Weights::new(2, 3, 4).write(&dir.path().join("weights.safetensors"));
    let (mixer, residual) = modules(&bytes, 2, 3, 4, DataType::Float32, false);
    assert!(StreamGeometry::new(0, 3, 4).is_err());
    assert!(StreamGeometry::new(usize::MAX, 2, 4).is_err());
    let mut a = graph();
    let mut b = graph();
    let xa = a
        .input("x", DataType::Float32, vec![2.into(), 3.into(), 6.into()])
        .unwrap();
    let xb = b
        .input("x", DataType::Float32, vec![2.into(), 3.into(), 6.into()])
        .unwrap();
    assert!(mixer.forward(&mut a.ops(), xb.clone()).is_err());
    let scalar = b.input("scalar", DataType::Float32, vec![]).unwrap();
    assert!(mixer.forward(&mut b.ops(), scalar).is_err());
    let state = residual.forward(&mut a.ops(), xa.clone()).unwrap();
    let foreign = b
        .input(
            "block",
            DataType::Float32,
            vec![2.into(), 3.into(), 3.into()],
        )
        .unwrap();
    assert!(state.context.combine(&mut b.ops(), foreign).is_err());
    // Failed cross-graph and rank checks have not registered source parameters
    // or submitted arithmetic in the destination graph.
    let retry = mixer.forward(&mut b.ops(), xb).unwrap();
    b.output("healthy_readout", &retry).unwrap();
    let second = b.finish().unwrap();
    let sources = second
        .initializers()
        .iter()
        .filter(|(_, weight)| matches!(weight, onnx_runtime_ir::WeightRef::Unresolved { .. }))
        .map(|(id, _)| second.value(*id).name.as_deref().unwrap())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        sources,
        std::collections::BTreeSet::from(["delta", "down", "up"]),
        "only the healthy mixer's original source parameters may be registered; inline shape/scalar literals are separate"
    );
    let bad = a
        .input("bad", DataType::Float32, vec![1.into(), 3.into(), 3.into()])
        .unwrap();
    let state = residual.forward(&mut a.ops(), xa.clone()).unwrap();
    assert!(state.context.combine(&mut a.ops(), bad).is_err());
    let block = a
        .input(
            "block",
            DataType::Float32,
            vec![2.into(), 3.into(), 3.into()],
        )
        .unwrap();
    let state = residual.forward(&mut a.ops(), xa).unwrap();
    let output = state.context.combine(&mut a.ops(), block).unwrap();
    a.output("healthy", &output).unwrap();
    a.finish().unwrap();
}

#[test]
fn grouped_stream_combined_original_projection_matches_separate_scalar_all_outputs() {
    let weights = Weights::new(2, 4, 3);
    let param = |name: &str| {
        let shape = weights.values[name].0.clone();
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: DataType::Float32,
            storage_shape: shape.clone(),
            logical_shape: shape,
            packed_format: None,
        })
    };
    let norm =
        GroupedRmsNorm::new(param("effective"), 4, 1e-6, ScaleConvention::Effective).unwrap();
    // This real original separate source has only lowrank rows: it is not a
    // combined lowrank+inject projection and must not become an altered binding.
    assert!(
        GatedResidual::from_combined(
            StreamGeometry::new(2, 4, 3).unwrap(),
            norm,
            Linear::new(param("down"), None, DataType::Float32).unwrap(),
            Linear::new(param("up"), None, DataType::Float32).unwrap()
        )
        .is_err()
    );
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        run_projection_case(2, 3, 2, 4, 3, dtype, true);
    }
}
