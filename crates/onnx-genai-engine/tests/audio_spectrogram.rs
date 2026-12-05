//! Authored linear-power spectra execute through the Native workflow and head.
#![cfg(feature = "native-backend")]
use onnx_genai_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GenerateOptions, GeneratePrompt, GenerateRequest,
    NativeDecodeDevice, PipelineGenerateRequest,
};
use onnx_genai_model_io::DataType;
use onnx_genai_model_io::Value;
use onnx_genai_ort::OrtValueExt as _;
use serde_json::json;
use std::path::PathBuf;

fn spectrum_package(mode: &str, window: &str) -> tempfile::TempDir {
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_waveform");
    let package = tempfile::tempdir().unwrap();
    std::fs::copy(
        source.join("tokenizer.json"),
        package.path().join("tokenizer.json"),
    )
    .unwrap();
    let head = std::fs::read_to_string(source.join("model.onnx.textproto"))
        .unwrap()
        .replace(
            "dim { dim_value: 8 }",
            "dim { dim_value: 3 } dim { dim_param: \"power_frames\" }",
        );
    std::fs::write(package.path().join("model.onnx.textproto"), head).unwrap();
    let mut metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(source.join("inference_metadata.yaml")).unwrap())
            .unwrap();
    let program = &mut metadata["preprocessing"]["audio"];
    program["transforms"].as_array_mut().unwrap().extend([
        json!({"op":"spectrogram","inputs":["raw"],"outputs":["power"],"mode":mode,"window":window,"sample_rate":16000,"n_fft":4,"hop_length":1,"win_length":4}),
        json!({"op":"emit_valid_frames","inputs":["power"],"outputs":["power_length"]}),
        json!({"op":"emit_validity_mask","inputs":["power"],"outputs":["power_mask"]}),
    ]);
    let contracts = [
        (
            "spectrum",
            "power",
            "audio_features",
            json!({"dtype":"float32","shape":["audio_batch",3,"power_frames"]}),
        ),
        (
            "power_frames",
            "power_length",
            "valid_frames",
            json!({"dtype":"int64","shape":["audio_batch"]}),
        ),
        (
            "power_mask",
            "power_mask",
            "validity_mask",
            json!({"dtype":"int64","shape":["audio_batch","power_frames"]}),
        ),
    ];
    for (name, source, content, contract) in &contracts {
        program["outputs"].as_array_mut().unwrap().push(json!({"name":name,"source":source,"content":content,"dtype":contract["dtype"],"contract":contract}));
    }
    let workflow = &mut metadata["pipeline"]["workflow"];
    for (name, _, _, contract) in &contracts {
        let value = format!("audio.{name}");
        workflow["components"]["audio"]["ports"]["outputs"][name] = contract.clone();
        workflow["steps"][0]["outputs"][name] = json!(value);
        workflow["outputs"][&value] = json!({"contract":contract,"family":{"kind":"materialized"},"role":"tensor","stage":"pre_adapter"});
        workflow["steps"]
            .as_array_mut()
            .unwrap()
            .push(json!({"kind":"emit","value":value,"output":value,"mode":"replace"}));
    }
    workflow["steps"][1]["inputs"]["features"] = json!("audio.spectrum");
    std::fs::write(
        package.path().join("inference_metadata.yaml"),
        serde_json::to_vec_pretty(&metadata).unwrap(),
    )
    .unwrap();
    package
}

#[test]
fn native_spectrogram_features_validity_and_waveform_energy_reach_the_head() {
    native_window_golden(&["hann", "hamming", "rectangular"]);
}
#[test]
fn native_symmetric_windows_features_masks_and_analytical_head_are_distinct() {
    native_window_golden(&["hann_symmetric", "hamming_symmetric"]);
}
fn native_window_golden(windows: &[&str]) {
    for mode in ["power", "magnitude"] {
        for &window in windows {
            let package = spectrum_package(mode, window);
            let mut engine = Engine::from_dir(
                package.path(),
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..EngineConfig::default()
                },
            )
            .unwrap();
            for (amplitude, samples) in [(0.25, 5), (0.5, 3)] {
                let bytes = onnx_genai_preprocess::audio::encode_wav_pcm16(
                    &vec![amplitude; samples],
                    16000,
                    1,
                )
                .unwrap();
                let len = bytes.len() as i64;
                let request = PipelineGenerateRequest::new(GenerateRequest {
                    prompt: GeneratePrompt::TokenIds(vec![]),
                    options: GenerateOptions {
                        max_new_tokens: 0,
                        ..Default::default()
                    },
                })
                .with_input(
                    "encoded",
                    Value::from_raw_bytes(bytes, &[len], DataType::Uint8).unwrap(),
                );
                let outputs = engine.run_pipeline_outputs(request).unwrap();
                let spectrum = outputs.aggregate("audio.spectrum").unwrap();
                assert_eq!(spectrum.shape(), [1, 3, samples as i64]);
                // Analytical DFT magnitudes for a constant A under each explicit
                // chosen analysis window, independent of reflection and frame index.
                let coefficients = match window {
                    "hann" => [2.0, 1.0, 0.0],
                    "hamming" => [2.16, 0.92, 0.0],
                    "hann_symmetric" => [1.5, 1.125_f32.sqrt(), 0.0],
                    "hamming_symmetric" => [1.7, 2.0_f32.sqrt() * 0.69, 0.0],
                    "rectangular" => [4.0, 0.0, 0.0],
                    _ => unreachable!("test windows are explicit"),
                };
                let expected: Vec<f32> = coefficients
                    .into_iter()
                    .map(|coefficient| {
                        let magnitude = coefficient * amplitude;
                        if mode == "power" {
                            magnitude * magnitude
                        } else {
                            magnitude
                        }
                    })
                    .collect();
                for (bin, row) in spectrum
                    .to_vec_f32()
                    .unwrap()
                    .chunks_exact(samples)
                    .enumerate()
                {
                    let expected = expected[bin];
                    assert!(
                        row.iter().all(|value| (value - expected).abs() < 1e-6),
                        "bin {bin}: {row:?} != {expected}"
                    );
                }
                assert_eq!(
                    outputs
                        .aggregate("audio.power_frames")
                        .unwrap()
                        .to_vec_i64()
                        .unwrap(),
                    [samples as i64]
                );
                assert_eq!(
                    outputs
                        .aggregate("audio.power_mask")
                        .unwrap()
                        .to_vec_i64()
                        .unwrap(),
                    vec![1; samples]
                );
                let score = outputs.aggregate("score").unwrap().to_vec_f32().unwrap()[0];
                assert!(
                    (score - expected.iter().sum::<f32>() / 3.0).abs() < 1e-6,
                    "{score}"
                );
            }
        }
    }
}

fn audio_request(samples: &[f32], rate: u32) -> PipelineGenerateRequest {
    let bytes = onnx_genai_preprocess::audio::encode_wav_pcm16(samples, rate, 1).unwrap();
    audio_request_bytes(bytes)
}

fn float_audio_request(samples: &[f32], rate: u32) -> PipelineGenerateRequest {
    let bytes = onnx_genai_preprocess::audio::encode_wav_f32(samples, rate, 1).unwrap();
    audio_request_bytes(bytes)
}

fn audio_request_bytes(bytes: Vec<u8>) -> PipelineGenerateRequest {
    let length = bytes.len() as i64;
    PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![]),
        options: GenerateOptions {
            max_new_tokens: 0,
            ..Default::default()
        },
    })
    .with_input(
        "encoded",
        Value::from_raw_bytes(bytes, &[length], DataType::Uint8).unwrap(),
    )
}
#[test]
fn native_symmetric_window_pcm_limit_and_rate_refusal_preserve_same_engine_retry() {
    let package = spectrum_package("power", "hann_symmetric");
    let mut engine = Engine::from_dir(
        package.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            audio_decode_limits: onnx_genai_preprocess::audio::AudioDecodeLimits {
                max_decoded_bytes: std::num::NonZeroUsize::new(8192).unwrap(),
                ..onnx_genai_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY
            },
            ..Default::default()
        },
    )
    .unwrap();
    let before = engine.native_component_run_count().unwrap();
    let error = engine
        .run_pipeline_outputs(audio_request(&[0.25; 4096], 16000))
        .err()
        .expect("4096 decoded F32 samples exceed the explicit 8192-byte PCM policy");
    let text = format!("{error:#}");
    assert!(
        text.contains("max_decoded_bytes=8192") && text.contains("component 'audio'"),
        "{text}"
    );
    assert_eq!(engine.native_component_run_count().unwrap(), before);
    let error = engine
        .run_pipeline_outputs(audio_request(&[0.25; 3], 8000))
        .err()
        .expect("a sibling resample does not change the spectrogram's explicitly bound raw source");
    let text = format!("{error:#}");
    assert!(
        text.contains("16000")
            && text.contains("8000")
            && text.contains("spectrogram analysis rate")
            && text.contains("declare resample"),
        "{text}"
    );
    assert_eq!(engine.native_component_run_count().unwrap(), before);
    let outputs = engine
        .run_pipeline_outputs(audio_request(&[0.25; 3], 16000))
        .unwrap();
    assert_eq!(engine.native_component_run_count().unwrap(), before + 1);
    let expected = (2.25 + 1.125) * 0.25_f32.powi(2) / 3.0;
    assert!((outputs.aggregate("score").unwrap().to_vec_f32().unwrap()[0] - expected).abs() < 1e-6);
    assert_eq!(
        outputs
            .aggregate("audio.power_frames")
            .unwrap()
            .to_vec_i64()
            .unwrap(),
        [3]
    );
    assert_eq!(
        outputs
            .aggregate("audio.power_mask")
            .unwrap()
            .to_vec_i64()
            .unwrap(),
        [1, 1, 1]
    );
}

#[test]
fn native_symmetric_hann_log_mel_reaches_the_authored_head_without_implicit_normalization() {
    let package = spectrum_package("power", "hann_symmetric");
    let path = package.path().join("inference_metadata.yaml");
    let mut metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let transform = metadata["preprocessing"]["audio"]["transforms"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|t| t["op"] == "spectrogram")
        .unwrap();
    transform["op"] = json!("log_mel");
    transform["num_mel_bins"] = json!(3);
    transform.as_object_mut().unwrap().remove("mode");
    std::fs::write(path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
    let mut engine = Engine::from_dir(
        package.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
    .unwrap();
    // Independent Slaney inverse scale / triangular filters. With a constant
    // waveform and symmetric Hann[4]=[0,.75,.75,0], powers are [2.25,1.125,0]*A².
    let mel_max = 15.0_f64 + (8000.0_f64 / 1000.0).ln() / (6.4_f64.ln() / 27.0);
    let edges: Vec<f64> = (0..5)
        .map(|i| {
            let mel = mel_max * i as f64 / 4.0;
            if mel < 15.0 {
                mel * (200.0 / 3.0)
            } else {
                1000.0 * ((mel - 15.0) * (6.4_f64.ln() / 27.0)).exp()
            }
        })
        .collect();
    for amplitude in [0.25_f32, 0.5] {
        let output = engine
            .run_pipeline_outputs(audio_request(&[amplitude; 5], 16000))
            .unwrap();
        let features = output.aggregate("audio.spectrum").unwrap();
        assert_eq!(features.shape(), [1, 3, 5]);
        let mut expected = Vec::new();
        for band in 0..3 {
            let mut sum = 0.0_f64;
            for (bin, power) in [2.25, 1.125, 0.0].into_iter().enumerate() {
                let frequency = bin as f64 * 4000.0;
                let triangle = ((frequency - edges[band]) / (edges[band + 1] - edges[band]))
                    .min((edges[band + 2] - frequency) / (edges[band + 2] - edges[band + 1]))
                    .max(0.0);
                sum += power * f64::from(amplitude).powi(2) * triangle * 2.0
                    / (edges[band + 2] - edges[band]);
            }
            expected.push(sum.max(1e-10).log10());
        }
        for (actual, expected) in features
            .to_vec_f32()
            .unwrap()
            .chunks_exact(5)
            .zip(&expected)
        {
            assert!(
                actual
                    .iter()
                    .all(|v| (f64::from(*v) - expected).abs() < 2e-5),
                "{actual:?} != {expected}"
            );
        }
        assert!(
            (f64::from(output.aggregate("score").unwrap().to_vec_f32().unwrap()[0])
                - expected.iter().sum::<f64>() / 3.0)
                .abs()
                < 2e-5
        );
        assert_eq!(
            output
                .aggregate("audio.power_frames")
                .unwrap()
                .to_vec_i64()
                .unwrap(),
            [5]
        );
        assert_eq!(
            output
                .aggregate("audio.power_mask")
                .unwrap()
                .to_vec_i64()
                .unwrap(),
            [1, 1, 1, 1, 1]
        );
    }
}

#[test]
fn native_centered_padding_and_extra_frame_reach_the_actual_head() {
    for padding in ["zero", "reflect"] {
        let package = spectrum_package("power", "rectangular");
        let path = package.path().join("inference_metadata.yaml");
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let analysis = metadata["preprocessing"]["audio"]["transforms"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|t| t["op"] == "spectrogram")
            .unwrap();
        analysis["center_padding"] = json!(padding);
        analysis["frame_count"] = json!("complete_windows");
        std::fs::write(&path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
        let mut engine = Engine::from_dir(
            package.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..EngineConfig::default()
            },
        )
        .unwrap();
        for (amplitude, length) in [(0.25, 5), (0.5, 3), (0.25, 5)] {
            let before = engine.native_component_run_count().unwrap();
            let outputs = engine
                .run_pipeline_outputs(audio_request(&vec![amplitude; length], 16000))
                .unwrap();
            assert_eq!(engine.native_component_run_count().unwrap(), before + 1);
            let frames = length + 1;
            let mut expected = vec![0.0f32; 3 * frames];
            for frame in 0..frames {
                let x: [f32; 4] = std::array::from_fn(|offset| {
                    let position = frame as isize + offset as isize - 2;
                    if padding == "reflect" || (0..length as isize).contains(&position) {
                        amplitude
                    } else {
                        0.0
                    }
                });
                // Closed-form four-point DFT; no runtime FFT/reference helper.
                expected[frame] = x.iter().sum::<f32>().powi(2);
                expected[frames + frame] = (x[0] - x[2]).powi(2) + (x[3] - x[1]).powi(2);
                expected[2 * frames + frame] = (x[0] - x[1] + x[2] - x[3]).powi(2);
            }
            let actual = outputs.aggregate("audio.spectrum").unwrap();
            assert_eq!(actual.shape(), [1, 3, frames as i64]);
            assert_eq!(actual.to_vec_f32().unwrap(), expected);
            assert_eq!(
                outputs
                    .aggregate("audio.power_frames")
                    .unwrap()
                    .to_vec_i64()
                    .unwrap(),
                [length as i64]
            );
            let mut mask = vec![1; length];
            mask.push(0);
            assert_eq!(
                outputs
                    .aggregate("audio.power_mask")
                    .unwrap()
                    .to_vec_i64()
                    .unwrap(),
                mask
            );
            let score = outputs.aggregate("score").unwrap().to_vec_f32().unwrap()[0];
            assert!((score - expected.iter().sum::<f32>() / expected.len() as f32).abs() < 1e-6);
        }
    }
}

#[test]
fn native_raw_logarithm_and_floor_metadata_reach_the_actual_head() {
    fn filters() -> Vec<[f64; 3]> {
        let step = 6.4f64.ln() / 27.0;
        let max = 15.0 + 8.0f64.ln() / step;
        let hz: Vec<f64> = (0..5)
            .map(|i| {
                let m = max * i as f64 / 4.0;
                if m < 15.0 {
                    m * (200.0 / 3.0)
                } else {
                    1000.0 * ((m - 15.0) * step).exp()
                }
            })
            .collect();
        (0..3)
            .map(|m| {
                std::array::from_fn(|bin| {
                    let frequency = 4000.0 * bin as f64;
                    ((frequency - hz[m]) / (hz[m + 1] - hz[m]))
                        .min((hz[m + 2] - frequency) / (hz[m + 2] - hz[m + 1]))
                        .max(0.0)
                        * 2.0
                        / (hz[m + 2] - hz[m])
                })
            })
            .collect()
    }
    let weights = filters();
    for projection in ["power", "magnitude"] {
        for base in ["natural", "base10"] {
            for mode in ["add", "clamp"] {
                let package = spectrum_package("power", "rectangular");
                let path = package.path().join("inference_metadata.yaml");
                let mut metadata: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                let analysis = metadata["preprocessing"]["audio"]["transforms"]
                    .as_array_mut()
                    .unwrap()
                    .iter_mut()
                    .find(|t| t["op"] == "spectrogram")
                    .unwrap();
                analysis["op"] = json!("log_mel");
                analysis.as_object_mut().unwrap().remove("mode");
                analysis["num_mel_bins"] = json!(3);
                analysis["log_base"] = json!(base);
                analysis["projection"] = json!(projection);
                analysis["mel_floor_mode"] = json!(mode);
                analysis["mel_floor"] = json!(0.25);
                analysis["center_padding"] = json!("zero");
                analysis["frame_count"] = json!("complete_windows");
                std::fs::write(&path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
                let mut engine = Engine::from_dir(
                    package.path(),
                    EngineConfig {
                        decode_backend: EngineDecodeBackend::Native,
                        native_device: Some(NativeDecodeDevice::Cpu),
                        ..EngineConfig::default()
                    },
                )
                .unwrap();
                for (amplitude, length) in [(0.0f32, 3), (0.5, 5), (0.5, 3)] {
                    let before = engine.native_component_run_count().unwrap();
                    let outputs = engine
                        .run_pipeline_outputs(float_audio_request(&vec![amplitude; length], 16000))
                        .unwrap();
                    assert_eq!(engine.native_component_run_count().unwrap(), before + 1);
                    let frames = length + 1;
                    let mut expected = vec![0.0f64; 3 * frames];
                    for frame in 0..frames {
                        let x: [f64; 4] = std::array::from_fn(|i| {
                            let sample = frame as isize + i as isize - 2;
                            if (0..length as isize).contains(&sample) {
                                f64::from(amplitude)
                            } else {
                                0.0
                            }
                        });
                        let power = [
                            x.iter().sum::<f64>().powi(2),
                            (x[0] - x[2]).powi(2) + (x[3] - x[1]).powi(2),
                            (x[0] - x[1] + x[2] - x[3]).powi(2),
                        ];
                        for mel in 0..3 {
                            let energy: f64 = power
                                .iter()
                                .zip(weights[mel])
                                .map(|(p, w)| {
                                    w * if projection == "magnitude" {
                                        p.sqrt()
                                    } else {
                                        *p
                                    }
                                })
                                .sum();
                            let value = if mode == "add" {
                                energy + 0.25
                            } else {
                                energy.max(0.25)
                            };
                            expected[mel * frames + frame] = if base == "natural" {
                                value.ln()
                            } else {
                                value.log10()
                            };
                        }
                    }
                    let spectrum = outputs.aggregate("audio.spectrum").unwrap();
                    assert_eq!(spectrum.shape(), [1, 3, frames as i64]);
                    for (actual, expected) in spectrum.to_vec_f32().unwrap().iter().zip(&expected) {
                        assert!(
                            (f64::from(*actual) - expected).abs() < 1e-6,
                            "{projection}/{base}/{mode}: {actual} != {expected}"
                        );
                    }
                    let score = outputs.aggregate("score").unwrap().to_vec_f32().unwrap()[0];
                    let mean = expected.iter().sum::<f64>() / expected.len() as f64;
                    assert!(
                        (f64::from(score) - mean).abs() < 1e-6,
                        "{projection}/{base}/{mode}: {score} != {mean}"
                    );
                }
            }
        }
    }
}

#[test]
fn native_per_feature_statistics_and_validity_reach_a_squared_feature_head() {
    for correction in [0, 1] {
        for placement in ["inside_sqrt", "after_sqrt"] {
            let package = spectrum_package("power", "rectangular");
            let model_path = package.path().join("model.onnx.textproto");
            let model = std::fs::read_to_string(&model_path).unwrap();
            let original = "node { input: \"features\" output: \"score\" op_type: \"ReduceMean\"";
            assert!(model.contains(original));
            std::fs::write(&model_path,model.replace(original,
                "node { input: \"features\" input: \"features\" output: \"squared\" op_type: \"Mul\" }\nnode { input: \"squared\" output: \"score\" op_type: \"ReduceMean\""
            )).unwrap();
            let path = package.path().join("inference_metadata.yaml");
            let mut metadata: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            let program = &mut metadata["preprocessing"]["audio"];
            let transforms = program["transforms"].as_array_mut().unwrap();
            let index = transforms
                .iter()
                .position(|t| t["op"] == "spectrogram")
                .unwrap();
            transforms[index]["center_padding"] = json!("zero");
            transforms[index]["frame_count"] = json!("complete_windows");
            transforms.insert(index+1,json!({"op":"normalize","mode":"per_feature","inputs":["power"],"outputs":["normalized_spectrum"],"epsilon":0.125,"variance_correction":correction,"epsilon_placement":placement,"frame_selection":"complete_hop_bins"}));
            for transform in transforms {
                if matches!(
                    transform["op"].as_str(),
                    Some("emit_valid_frames" | "emit_validity_mask")
                ) && transform["inputs"] == json!(["power"])
                {
                    transform["inputs"] = json!(["normalized_spectrum"]);
                }
            }
            for output in program["outputs"].as_array_mut().unwrap() {
                if output["name"] == "spectrum" {
                    output["source"] = json!("normalized_spectrum");
                }
            }
            std::fs::write(&path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
            let mut engine = Engine::from_dir(
                package.path(),
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..EngineConfig::default()
                },
            )
            .unwrap();
            for (amplitude, length) in [(0.5f32, 3), (0.25, 5)] {
                let frames = length + 1;
                let mut expected = vec![0.0f64; 3 * frames];
                for frame in 0..length {
                    let x: [f64; 4] = std::array::from_fn(|i| {
                        let position = frame as isize + i as isize - 2;
                        if (0..length as isize).contains(&position) {
                            f64::from(amplitude)
                        } else {
                            0.0
                        }
                    });
                    expected[frame] = x.iter().sum::<f64>().powi(2);
                    expected[frames + frame] = (x[0] - x[2]).powi(2) + (x[3] - x[1]).powi(2);
                    expected[2 * frames + frame] = (x[0] - x[1] + x[2] - x[3]).powi(2);
                }
                for bin in 0..3 {
                    let row = &mut expected[bin * frames..(bin + 1) * frames];
                    let (mut mean, mut m2) = (0.0f64, 0.0f64);
                    for (n, &value) in row[..length].iter().enumerate() {
                        let delta = value - mean;
                        mean += delta / (n + 1) as f64;
                        m2 += delta * (value - mean);
                    }
                    let variance = m2 / (length - correction) as f64;
                    let denominator = if placement == "after_sqrt" {
                        variance.sqrt() + 0.125
                    } else {
                        (variance + 0.125).sqrt()
                    };
                    for value in &mut row[..length] {
                        *value = (*value - mean) / denominator;
                    }
                }
                let before = engine.native_component_run_count().unwrap();
                let outputs = engine
                    .run_pipeline_outputs(float_audio_request(&vec![amplitude; length], 16000))
                    .unwrap();
                assert_eq!(engine.native_component_run_count().unwrap(), before + 1);
                let actual = outputs.aggregate("audio.spectrum").unwrap();
                assert_eq!(actual.shape(), [1, 3, frames as i64]);
                for (&actual, &reference) in actual.to_vec_f32().unwrap().iter().zip(&expected) {
                    assert!(
                        (f64::from(actual) - reference).abs() < 2e-5,
                        "{correction}/{placement}: {actual} != {reference}"
                    );
                }
                assert_eq!(
                    outputs
                        .aggregate("audio.power_frames")
                        .unwrap()
                        .to_vec_i64()
                        .unwrap(),
                    [length as i64]
                );
                let mut mask = vec![1; length];
                mask.push(0);
                assert_eq!(
                    outputs
                        .aggregate("audio.power_mask")
                        .unwrap()
                        .to_vec_i64()
                        .unwrap(),
                    mask
                );
                let score = outputs.aggregate("score").unwrap().to_vec_f32().unwrap()[0];
                let expected_score =
                    expected.iter().map(|v| v * v).sum::<f64>() / expected.len() as f64;
                assert!(
                    (f64::from(score) - expected_score).abs() < 2e-5,
                    "squared head: {score} != {expected_score}"
                );
            }
        }
    }
}
