//! Actual encoded PNG -> generic program -> every independent Pillow pixel.
use onnx_genai_metadata::VisionPreprocessingProgram;
use onnx_genai_preprocess::image::ImagePreprocessor;

fn program(edge: u64) -> VisionPreprocessingProgram {
    serde_json::from_value(serde_json::json!({"transforms":[
  {"op":"decode_rgb","outputs":["decoded"]},
  {"op":"resize","outputs":["resized"],"size":edge,"mode":"longest_edge_pad_ceil","interpolation":"pillow_bicubic","resize_pad_rgb":[122,116,104]},
  {"op":"rescale","outputs":["scaled"],"scale":1.0/255.0},
  {"op":"normalize","outputs":["pixels"],"mean":[0.48145466,0.4578275,0.40821073],"std":[0.26862954,0.2613026,0.2757771]}
 ],"outputs":[{"source":"pixels","name":"pixel_values","content":"pixels","dtype":"float32"}]})).unwrap()
}
#[test]
fn encoded_odd_nonsquare_png_matches_every_actual_pillow_rgb_normalized_pixel() {
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/clip_pillow/golden.json")).unwrap();
    for (case, png) in reference["cases"].as_array().unwrap().iter().zip([
        include_bytes!("fixtures/clip_pillow/wide_odd.png").as_slice(),
        include_bytes!("fixtures/clip_pillow/tall_odd.png").as_slice(),
        include_bytes!("fixtures/clip_pillow/downsample.png").as_slice(),
        include_bytes!("fixtures/clip_pillow/narrow.png").as_slice(),
    ]) {
        let edge = case["edge"].as_u64().unwrap();
        let edge_i64 = i64::try_from(edge).unwrap();
        let processor =
            ImagePreprocessor::from_input_and_program(&[1, 3, edge_i64, edge_i64], &program(edge))
                .unwrap();
        let bundle = processor.preprocess_encoded([png]).unwrap();
        let output = bundle.tensor("pixel_values").unwrap();
        assert_eq!(output.shape, [1, 3, edge_i64, edge_i64]);
        let actual = output.data.as_f32_slice().unwrap();
        let rgb = case["rgb"].as_array().unwrap();
        assert_eq!(actual.len(), rgb.len());
        let area = (edge * edge) as usize;
        for channel in 0..3 {
            let mean = reference["mean"][channel].as_f64().unwrap() as f32;
            let std = reference["std"][channel].as_f64().unwrap() as f32;
            for pixel in 0..area {
                let byte = rgb[pixel * 3 + channel].as_u64().unwrap() as f32;
                let expected = (byte * (1f32 / 255.) - mean) / std;
                let value = actual[channel * area + pixel];
                assert!(
                    value.is_finite() && (value - expected).abs() < 1e-6,
                    "{} channel{channel} pixel{pixel}: generic={value}, actualPillow={expected}",
                    case["name"]
                );
            }
        }
    }
}
#[test]
fn rgb_padding_parameter_rejects_unrelated_transform_and_healthy_retry() {
    let mut bad = program(8);
    bad.transforms[1].op = "normalize".into();
    assert!(ImagePreprocessor::from_input_and_program(&[1, 3, 8, 8], &bad).is_err());
    assert!(ImagePreprocessor::from_input_and_program(&[1, 3, 8, 8], &program(8)).is_ok());
}
