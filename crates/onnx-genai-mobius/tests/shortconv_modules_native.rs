//! Explicit raw short-convolution history: actual keyed Native computation.
use onnx_genai_mobius::{
    builder::{GraphBuilder, Limits, Module, Parameter},
    component::TensorBinding,
    nn::{CausalDepthwiseConv, ShortConvActivation, ShortConvInputs},
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::KeyedWeightFile;
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
fn parameter(name: &str, shape: Vec<usize>, storage: DataType) -> Parameter {
    Parameter::new(TensorBinding {
        name: name.into(),
        storage_dtype: storage,
        storage_shape: shape.clone(),
        logical_shape: shape,
        packed_format: None,
    })
}
fn test(storage: DataType, dilation: usize) {
    let raw = [0.3f32, -0.7, 0.2, -0.4, 0.8, 0.6];
    let raw_bias = [0.13f32, -0.21];
    let rounded = |values: &[f32]| {
        values
            .iter()
            .map(|&x| {
                if storage == DataType::Float16 {
                    half::f16::from_f32(x).to_f32()
                } else {
                    x
                }
            })
            .collect::<Vec<_>>()
    };
    let weight = rounded(&raw);
    let bias = rounded(&raw_bias);
    let bytes = |values: &[f32]| {
        values
            .iter()
            .flat_map(|&x| {
                if storage == DataType::Float16 {
                    half::f16::from_f32(x).to_bits().to_le_bytes().to_vec()
                } else {
                    x.to_le_bytes().to_vec()
                }
            })
            .collect::<Vec<_>>()
    };
    let wb = bytes(&raw);
    let bb = bytes(&raw_bias);
    let dtype = if storage == DataType::Float16 {
        "F16"
    } else {
        "F32"
    };
    let header = serde_json::json!({"conv":{"dtype":dtype,"shape":[2,3],"data_offsets":[0,wb.len()]},"bias":{"dtype":dtype,"shape":[2],"data_offsets":[wb.len(),wb.len()+bb.len()]}});
    let mut h = serde_json::to_vec(&header).unwrap();
    h.resize(h.len().next_multiple_of(8), b' ');
    let mut data = (h.len() as u64).to_le_bytes().to_vec();
    data.extend(h);
    data.extend(wb);
    data.extend(bb);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.safetensors");
    std::fs::write(&path, data).unwrap();
    let module = CausalDepthwiseConv::new(
        parameter("conv", vec![2, 3], storage),
        Some(parameter("bias", vec![2], storage)),
        DataType::Float32,
        ShortConvActivation::Silu,
        dilation,
    )
    .unwrap();
    let history = module.history_width();
    assert_eq!(history, 2 * dilation);
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 16,
        max_inline_bytes: 128,
    });
    let length = graph.symbol("chunk").unwrap();
    let x = graph
        .input("x", DataType::Float32, vec![1.into(), 2.into(), length])
        .unwrap();
    let past = graph
        .input(
            "past",
            DataType::Float32,
            vec![1.into(), 2.into(), history.into()],
        )
        .unwrap();
    let output = module
        .forward(
            &mut graph.ops(),
            ShortConvInputs {
                input: x,
                past: Some(past),
            },
        )
        .unwrap();
    graph.output("y", &output.output).unwrap();
    graph.output("present", &output.present).unwrap();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            graph.finish().unwrap(),
            vec![KeyedWeightFile::safetensors(path)],
        )
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let input = [[1., 2., -0.5, 4., 0.75], [-1., 0.3, 2., -0.2, 1.5]];
    let expected = (0..2)
        .map(|c| {
            (0..5)
                .map(|t| {
                    let sum = bias[c]
                        + (0..3)
                            .map(|j| {
                                let pos = t as isize - history as isize + (j * dilation) as isize;
                                if pos < 0 {
                                    0.
                                } else {
                                    input[c][pos as usize] * weight[c * 3 + j]
                                }
                            })
                            .sum::<f32>();
                    sum / (1. + (-sum).exp())
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    // Whole prefill and arbitrary chunk boundaries use the same stateless
    // module/executor; ONLY the caller-supplied raw history carries forward.
    for chunks in [vec![5], vec![2, 1, 2]] {
        let mut past = Tensor::zeros(DataType::Float32, vec![1, 2, history]).unwrap();
        let mut offset = 0;
        for chunk in chunks {
            let data = input
                .iter()
                .flat_map(|row| row[offset..offset + chunk].iter().copied())
                .collect::<Vec<_>>();
            let x = Tensor::from_f32(&[1, 2, chunk], &data).unwrap();
            let outputs = session.run(&[("x", &x), ("past", &past)]).unwrap();
            assert_eq!(outputs[0].shape, vec![1, 2, chunk]);
            assert_eq!(outputs[1].shape, vec![1, 2, history]);
            for (i, &actual) in outputs[0].to_vec_f32().iter().enumerate() {
                let c = i / chunk;
                let wanted = expected[c][offset + i % chunk];
                assert!(
                    (actual - wanted).abs() < 3e-6,
                    "channel{c} token{} actual={actual} scalar={wanted}",
                    offset + i % chunk
                );
            }
            offset += chunk;
            for (i, &actual) in outputs[1].to_vec_f32().iter().enumerate() {
                let c = i / history;
                let pos = offset as isize - history as isize + (i % history) as isize;
                let wanted = if pos < 0 { 0. } else { input[c][pos as usize] };
                assert_eq!(
                    actual.to_bits(),
                    wanted.to_bits(),
                    "history must retain raw oldest-to-newest input, not activated convolution output"
                );
            }
            past = outputs.into_iter().nth(1).unwrap();
        }
        assert_eq!(offset, 5);
    }
}
#[test]
fn shortconv_f32_whole_and_chunked_raw_history_matches_independent_scalar() {
    test(DataType::Float32, 1);
}
#[test]
fn shortconv_f16_original_storage_explicit_f32_compute_and_dilated_history() {
    test(DataType::Float16, 2);
}
