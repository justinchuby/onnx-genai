//! Executable lag-one filtering, explicit boundaries and timeline preservation.
use onnx_genai_preprocess::audio::{
    AudioDecodeLimits, AudioProgram, AudioTensorData, NamedAudioTensor, encode_wav_pcm16,
};
use serde_json::{Value, json};

fn program(transforms: Value, outputs: Value) -> AudioProgram {
    let declared =
        serde_json::from_value(json!({"transforms": transforms, "outputs": outputs})).unwrap();
    AudioProgram::from_program(&declared).unwrap()
}
fn output(name: &str, source: &str, content: &str, dtype: &str) -> Value {
    json!({"name": name, "source": source, "content": content, "dtype": dtype})
}
fn floats(tensor: &NamedAudioTensor) -> &[f32] {
    let AudioTensorData::Fp32(data) = &tensor.data else {
        panic!("expected float32 output")
    };
    data
}
fn integers(tensor: &NamedAudioTensor) -> &[i64] {
    let AudioTensorData::Int64(data) = &tensor.data else {
        panic!("expected int64 output")
    };
    data
}
fn wav(samples: &[f32]) -> Vec<u8> {
    encode_wav_pcm16(samples, 8000, 1).unwrap()
}

// The independent vectors are exactly representable as signed 16-bit PCM.
// Encode their exact codes rather than applying a full-scale 32767 multiplier,
// which would quantize values such as 0.75 before the filter sees them.
fn reference_wav(samples: &[f32]) -> Vec<u8> {
    let mut bytes = std::io::Cursor::new(Vec::new());
    {
        let mut writer = hound::WavWriter::new(
            &mut bytes,
            hound::WavSpec {
                channels: 1,
                sample_rate: 8000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )
        .unwrap();
        for &sample in samples {
            let code = sample * 32768.0;
            assert_eq!(code.fract(), 0.0);
            assert!(code >= f32::from(i16::MIN) && code <= f32::from(i16::MAX));
            writer.write_sample(code as i16).unwrap();
        }
        writer.finalize().unwrap();
    }
    bytes.into_inner()
}

#[test]
fn preemphasis_matches_independent_numpy_float32_reference_bits() {
    let reference: Value =
        serde_json::from_str(include_str!("fixtures/audio_preemphasis_float32.json")).unwrap();
    let cases = reference["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 24);
    for case in cases {
        let samples: Vec<f32> = case["samples"]
            .as_array()
            .unwrap()
            .iter()
            .map(|sample| sample.as_f64().unwrap() as f32)
            .collect();
        let p = program(
            json!([
                {"op":"decode"},
                {"op":"preemphasis", "coefficient":case["coefficient"], "mode":case["mode"], "outputs":["filtered"]}
            ]),
            json!([output("result", "filtered", "waveform", "float32")]),
        );
        let result = p
            .run(
                &[&reference_wav(&samples)],
                AudioDecodeLimits::APPLICATION_POLICY,
            )
            .unwrap();
        let bits: Vec<u32> = floats(&result[0])
            .iter()
            .map(|sample| sample.to_bits())
            .collect();
        let expected: Vec<u32> = case["expected_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|bits| u32::try_from(bits.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(bits, expected, "NumPy float32 case {case}");
    }
}

#[test]
fn preemphasis_executes_declared_coefficients_and_both_first_sample_boundaries() {
    let encoded = wav(&[0.5, 0.25, -0.5, 0.125]);
    for (coefficient, zero, replicated) in [
        (0.0, [0.5, 0.25, -0.5, 0.125], [0.5, 0.25, -0.5, 0.125]),
        (0.5, [0.5, 0.0, -0.625, 0.375], [0.25, 0.0, -0.625, 0.375]),
        (1.0, [0.5, -0.25, -0.75, 0.625], [0.0, -0.25, -0.75, 0.625]),
        (
            -0.5,
            [0.5, 0.5, -0.375, -0.125],
            [0.75, 0.5, -0.375, -0.125],
        ),
        (2.0, [0.5, -0.75, -1.0, 1.125], [-0.5, -0.75, -1.0, 1.125]),
    ] {
        for (mode, expected) in [("zero_history", zero), ("replicate_first", replicated)] {
            let p = program(
                json!([
                    {"op":"decode", "outputs":["raw"]},
                    {"op":"preemphasis", "coefficient":coefficient, "mode":mode, "outputs":["filtered"]}
                ]),
                json!([
                    output("filtered", "filtered", "waveform", "float32"),
                    output("raw", "raw", "waveform", "float32")
                ]),
            );
            let result = p
                .run(&[&encoded], AudioDecodeLimits::APPLICATION_POLICY)
                .unwrap();
            assert_eq!(result[0].shape, [1, 4]);
            assert_eq!(
                floats(&result[0]),
                expected,
                "coefficient={coefficient}, mode={mode}"
            );
            assert_eq!(
                floats(&result[1]),
                [0.5, 0.25, -0.5, 0.125],
                "a sibling retains original PCM"
            );
        }
    }
}

#[test]
fn preemphasis_preserves_padding_validity_and_independent_batch_histories() {
    let p = program(
        json!([
            {"op":"decode", "outputs":["raw"]},
            {"op":"pad", "mode":"left", "target_length":6, "pad_value":0.125, "outputs":["padded"]},
            {"op":"preemphasis", "coefficient":0.5, "mode":"replicate_first", "outputs":["filtered"]},
            {"op":"emit_valid_samples", "outputs":["lengths"]},
            {"op":"emit_validity_mask", "inputs":["filtered"], "outputs":["mask"]},
            {"op":"trim", "inputs":["padded"], "target_length":2, "outputs":["only_padding"]},
            {"op":"preemphasis", "coefficient":2.0, "outputs":["empty_real_interval"]},
            {"op":"emit_valid_samples", "outputs":["zero_lengths"]}
        ]),
        json!([
            output("filtered", "filtered", "waveform", "float32"),
            output("padded", "padded", "waveform", "float32"),
            output("lengths", "lengths", "valid_samples", "int64"),
            output("mask", "mask", "validity_mask", "int64"),
            output("padding", "empty_real_interval", "waveform", "float32"),
            output("zeros", "zero_lengths", "valid_samples", "int64")
        ]),
    );
    let a = wav(&[0.5, 0.25]);
    let b = wav(&[-0.5, 0.125, 0.5]);
    let result = p
        .run(&[&a, &b], AudioDecodeLimits::APPLICATION_POLICY)
        .unwrap();
    assert_eq!(result[0].shape, [2, 6]);
    assert_eq!(
        floats(&result[0]),
        [
            0.125, 0.125, 0.125, 0.125, 0.25, 0.0, 0.125, 0.125, 0.125, -0.25, 0.375, 0.4375
        ]
    );
    assert_eq!(
        floats(&result[1]),
        [
            0.125, 0.125, 0.125, 0.125, 0.5, 0.25, 0.125, 0.125, 0.125, -0.5, 0.125, 0.5
        ]
    );
    assert_eq!(integers(&result[2]), [2, 3]);
    assert_eq!(integers(&result[3]), [0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1]);
    assert_eq!(
        floats(&result[4]),
        [0.125; 4],
        "no real samples means no filter history, even with nonzero padding"
    );
    assert_eq!(integers(&result[5]), [0, 0]);
}

#[test]
fn preemphasis_rejects_invalid_contracts_before_decoding_audio() {
    for (parameters, diagnostic) in [
        ("", "requires coefficient"),
        ("coefficient: .nan", "coefficient NaN"),
        ("coefficient: .inf", "coefficient inf"),
        ("coefficient: 1.0e300", "not finite float32"),
        (
            "coefficient: 0.5\n    mode: unknown",
            "select zero_history or replicate_first",
        ),
    ] {
        let source = format!(
            "transforms:\n  - op: decode\n  - op: preemphasis\n    {parameters}\n    outputs: [filtered]\noutputs:\n  - {{name: result, source: filtered, content: waveform, dtype: float32}}\n"
        );
        let declared = serde_yaml::from_str(&source).unwrap();
        let error = AudioProgram::from_program(&declared)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("audio transform[1] 'preemphasis'") && error.contains(diagnostic),
            "{error}"
        );
    }
    let declared = serde_json::from_value(json!({"transforms":[
        {"op":"decode"},
        {"op":"spectrogram", "mode":"power", "sample_rate":8000, "n_fft":4, "hop_length":2, "win_length":4, "window":"hann", "outputs":["spectrum"]},
        {"op":"preemphasis", "coefficient":0.5, "outputs":["filtered"]}
    ],"outputs":[output("result","filtered","waveform","float32")]})).unwrap();
    let error = AudioProgram::from_program(&declared)
        .unwrap_err()
        .to_string();
    assert!(error.contains("requires waveform input"), "{error}");
}

#[test]
fn preemphasis_defines_singletons_and_refuses_overflow_without_poisoning_retry() {
    let p = program(
        json!([
            {"op":"decode"},
            {"op":"preemphasis", "coefficient":0.5, "outputs":["filtered"]}
        ]),
        json!([output("result", "filtered", "waveform", "float32")]),
    );
    let result = p
        .run(&[&wav(&[0.5])], AudioDecodeLimits::APPLICATION_POLICY)
        .unwrap();
    assert_eq!(result[0].shape, [1, 1]);
    assert_eq!(
        floats(&result[0]),
        [0.5],
        "default boundary preserves the first sample"
    );
    let p = program(
        json!([
            {"op":"decode"},
            {"op":"rescale", "scale":2.0e38},
            {"op":"preemphasis", "coefficient":4.0, "outputs":["filtered"]}
        ]),
        json!([output("result", "filtered", "waveform", "float32")]),
    );
    let error = p
        .run(&[&wav(&[0.5, 0.5])], AudioDecodeLimits::APPLICATION_POLICY)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("audio transform[2] 'preemphasis'") && error.contains("reduce coefficient"),
        "{error}"
    );
    let result = p
        .run(
            &[&wav(&[0.125, 0.125])],
            AudioDecodeLimits::APPLICATION_POLICY,
        )
        .unwrap();
    assert!(floats(&result[0]).iter().all(|sample| sample.is_finite()));
    assert!((floats(&result[0])[1] / -7.5e37 - 1.0).abs() < 1e-6);
}
