//! Generic original [group, fields...] affine rows; no model-specific geometry.
use onnx_genai_mobius::{
    builder::{GraphBuilder, Limits, Module, Parameter},
    component::TensorBinding,
    nn::{GroupedProjection, Linear},
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::KeyedWeightFile;
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
fn parameter(name: &str, shape: Vec<usize>) -> Parameter {
    Parameter::new(TensorBinding {
        name: name.into(),
        storage_dtype: DataType::Float32,
        storage_shape: shape.clone(),
        logical_shape: shape,
        packed_format: None,
    })
}
fn affine() -> Linear {
    Linear::new(
        parameter("original.weight", vec![18, 4]),
        Some(parameter("original.bias", vec![18])),
        DataType::Float32,
    )
    .unwrap()
}
fn builder() -> GraphBuilder {
    GraphBuilder::new(Limits {
        max_nodes: 200,
        max_inline_bytes: 8192,
    })
}
#[test]
fn grouped_original_affine_unequal_fields_multiple_prefixes_and_bias() {
    let module = GroupedProjection::new(affine(), 3, vec![1, 3, 2]).unwrap();
    let mut graph = builder();
    let input = graph
        .input("x", DataType::Float32, vec![2.into(), 3.into(), 4.into()])
        .unwrap();
    for repeat in 0..2 {
        for (field, value) in module
            .forward(&mut graph.ops(), input.clone())
            .unwrap()
            .iter()
            .enumerate()
        {
            graph
                .output(&format!("out{repeat}.{field}"), value)
                .unwrap();
        }
    }
    let graph = graph.finish().unwrap();
    for name in ["original.weight", "original.bias"] {
        assert_eq!(
            graph
                .initializers()
                .keys()
                .filter(|&&id| graph.value(id).name.as_deref() == Some(name))
                .count(),
            1,
            "repeat calls share one original descriptor"
        );
    }
    let weights = (0..72)
        .map(|i| ((i * 7 % 29) as f32 - 14.) / 37.)
        .collect::<Vec<_>>();
    let bias = (0..18).map(|i| i as f32 / 71. - 0.1).collect::<Vec<_>>();
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, values) in [
        ("original.weight", vec![18, 4], &weights),
        ("original.bias", vec![18], &bias),
    ] {
        let start = data.len();
        data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
        header.insert(
            name.into(),
            serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,data.len()]}),
        );
    }
    let mut encoded = serde_json::to_vec(&header).unwrap();
    encoded.resize(encoded.len().next_multiple_of(8), b' ');
    let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
    bytes.extend(encoded);
    bytes.extend(data);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.safetensors");
    std::fs::write(&path, bytes).unwrap();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph, vec![KeyedWeightFile::safetensors(&path)])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let x = (0..24).map(|i| (i as f32 - 11.) / 13.).collect::<Vec<_>>();
    let input = Tensor::from_f32(&[2, 3, 4], &x).unwrap();
    let outputs = session.run(&[("x", &input)]).unwrap();
    for repeat in 0..2 {
        for (field, (start, width)) in [(0, 1), (1, 3), (4, 2)].into_iter().enumerate() {
            let output = &outputs[repeat * 3 + field];
            assert_eq!(output.shape, vec![2, 3, 3 * width]);
            assert_eq!(output.dtype, DataType::Float32);
            let mut expected = vec![];
            for row in x.chunks_exact(4) {
                for group in 0..3 {
                    for lane in start..start + width {
                        let original = group * 6 + lane;
                        expected.push(
                            row.iter()
                                .zip(&weights[original * 4..(original + 1) * 4])
                                .map(|(x, w)| x * w)
                                .sum::<f32>()
                                + bias[original],
                        );
                    }
                }
            }
            for (actual, expected) in output.to_vec_f32().iter().zip(expected) {
                assert!(actual.is_finite() && (actual - expected).abs() < 3e-5);
            }
        }
    }
}
#[test]
fn grouped_projection_rejects_invalid_geometry_and_foreign_input_before_parameters() {
    for (groups, widths) in [
        (0, vec![6]),
        (3, vec![]),
        (3, vec![0, 6]),
        (3, vec![1, 4]),
        (usize::MAX, vec![2]),
    ] {
        assert!(GroupedProjection::new(affine(), groups, widths).is_err());
    }
    let impossible = Linear::new(
        parameter("too-wide", vec![18, usize::MAX]),
        None,
        DataType::Float32,
    )
    .unwrap();
    assert!(GroupedProjection::new(impossible, 3, vec![1, 3, 2]).is_err());
    let module = GroupedProjection::new(affine(), 3, vec![1, 3, 2]).unwrap();
    let mut foreign_graph = builder();
    let foreign = foreign_graph
        .input("foreign", DataType::Float32, vec![1.into(), 4.into()])
        .unwrap();
    let mut graph = builder();
    let x = graph
        .input("x", DataType::Float32, vec![1.into(), 5.into()])
        .unwrap();
    assert!(module.forward(&mut graph.ops(), foreign).is_err());
    assert!(module.forward(&mut graph.ops(), x.clone()).is_err());
    graph.output("preflight_probe", &x).unwrap();
    assert!(
        graph.finish().unwrap().initializers().is_empty(),
        "rejected inputs must not register original parameters"
    );
}
