//! Actual Native pure-waveform preprocessing and named branch publication.
use onnx_genai_engine::{
    Engine, EngineConfig, GenerateOptions, GeneratePrompt, GenerateRequest, PipelineGenerateRequest,
};
use onnx_genai_ort::{DataType, Value};
use std::path::PathBuf;

#[cfg(feature = "native-backend")]
#[test]
fn native_preemphasis_waveform_and_validity_reach_the_authored_head() {
    fn package(mode: &str) -> tempfile::TempDir {
        let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/audio_waveform");
        let package = tempfile::tempdir().unwrap();
        for name in ["tokenizer.json", "model.onnx.textproto"] {
            std::fs::copy(source.join(name), package.path().join(name)).unwrap();
        }
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(source.join("inference_metadata.yaml")).unwrap())
                .unwrap();
        let audio = &mut metadata["preprocessing"]["audio"];
        for transform in audio["transforms"].as_array_mut().unwrap() {
            if transform["op"] == "zero_mean_unit_variance" {
                *transform = serde_json::json!({"op":"preemphasis", "coefficient":0.5, "mode":mode, "inputs":["mono"], "outputs":["emphasized"]});
            } else if transform["op"] == "pad" {
                transform["inputs"] = serde_json::json!(["emphasized"]);
            }
        }
        for output in audio["outputs"].as_array_mut().unwrap() {
            if output["name"] == "normalized" {
                output["name"] = serde_json::json!("emphasized");
                output["source"] = serde_json::json!("emphasized");
            }
        }
        let workflow = &mut metadata["pipeline"]["workflow"];
        let ports = workflow["components"]["audio"]["ports"]["outputs"]
            .as_object_mut()
            .unwrap();
        let contract = ports.remove("normalized").unwrap();
        ports.insert("emphasized".into(), contract);
        let bindings = workflow["steps"][0]["outputs"].as_object_mut().unwrap();
        bindings.remove("normalized").unwrap();
        bindings.insert("emphasized".into(), serde_json::json!("audio.emphasized"));
        let outputs = workflow["outputs"].as_object_mut().unwrap();
        let declaration = outputs.remove("audio.normalized").unwrap();
        outputs.insert("audio.emphasized".into(), declaration);
        for step in workflow["steps"].as_array_mut().unwrap() {
            if step["kind"] == "emit" && step["value"] == "audio.normalized" {
                step["value"] = serde_json::json!("audio.emphasized");
                step["output"] = serde_json::json!("audio.emphasized");
            }
        }
        std::fs::write(
            package.path().join("inference_metadata.yaml"),
            serde_json::to_vec_pretty(&metadata).unwrap(),
        )
        .unwrap();
        package
    }

    for mode in ["zero_history", "replicate_first"] {
        let package = package(mode);
        let mut engine = Engine::from_dir(
            package.path(),
            EngineConfig {
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..EngineConfig::default()
            },
        )
        .unwrap();
        for (samples, mut expected) in [
            (vec![0.5, 0.25, -0.5, 0.125], vec![0.5, 0.0, -0.625, 0.375]),
            (vec![-0.5, 0.125], vec![-0.5, 0.375]),
            (vec![0.5, 0.25, -0.5, 0.125], vec![0.5, 0.0, -0.625, 0.375]),
        ] {
            if mode == "replicate_first" {
                expected[0] *= 0.5;
            }
            let encoded =
                onnx_genai_preprocess::audio::encode_wav_pcm16(&samples, 16000, 1).unwrap();
            let length = encoded.len() as i64;
            let request = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: GenerateOptions {
                    max_new_tokens: 0,
                    ..Default::default()
                },
            })
            .with_input(
                "encoded",
                Value::from_raw_bytes(encoded, &[length], DataType::Uint8).unwrap(),
            );
            let before = engine.native_component_run_count().unwrap();
            let output = engine.run_pipeline_outputs(request).unwrap();
            assert_eq!(
                engine.native_component_run_count().unwrap(),
                before + 1,
                "the actual Native head executes"
            );
            assert_eq!(
                output.aggregate("audio.raw").unwrap().to_vec_f32().unwrap(),
                samples
            );
            assert_eq!(
                output
                    .aggregate("audio.emphasized")
                    .unwrap()
                    .to_vec_f32()
                    .unwrap(),
                expected
            );
            let mut padded = expected.clone();
            padded.resize(8, 0.75);
            assert_eq!(
                output
                    .aggregate("audio.features")
                    .unwrap()
                    .to_vec_f32()
                    .unwrap(),
                padded
            );
            assert_eq!(
                output
                    .aggregate("audio.valid_samples")
                    .unwrap()
                    .to_vec_i64()
                    .unwrap(),
                [samples.len() as i64]
            );
            assert_eq!(
                output
                    .aggregate("audio.mask")
                    .unwrap()
                    .to_vec_i64()
                    .unwrap(),
                (0..8)
                    .map(|index| i64::from(index < samples.len()))
                    .collect::<Vec<_>>()
            );
            let score = output.aggregate("score").unwrap().to_vec_f32().unwrap()[0];
            assert!((score - padded.iter().sum::<f32>() / 8.0).abs() < 1e-6);
        }
    }
}

#[test]
fn native_waveform_branches_normalization_padding_and_masks_reach_the_head() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_waveform");
    let mut engine = Engine::from_dir(&root, EngineConfig::default()).unwrap();
    for samples in [vec![-0.5, -0.25, 0.0, 0.25, 0.5], vec![0.0, 0.25, 0.5]] {
        let bytes = onnx_genai_preprocess::audio::encode_wav_pcm16(&samples, 16000, 1).unwrap();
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
        let raw = outputs
            .aggregate("audio.raw")
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(raw, samples);
        assert_eq!(
            outputs
                .aggregate("audio.scaled")
                .unwrap()
                .to_vec_f32()
                .unwrap(),
            samples.iter().map(|v| 2.0 * v).collect::<Vec<_>>()
        );
        let mean = samples.iter().sum::<f32>() / samples.len() as f32;
        let variance =
            samples.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / samples.len() as f32;
        let normalized = outputs
            .aggregate("audio.normalized")
            .unwrap()
            .to_vec_f32()
            .unwrap();
        for (actual, value) in normalized.iter().zip(&samples) {
            assert!((actual - (value - mean) / (variance + 1e-7).sqrt()).abs() < 1e-6);
        }
        let features = outputs.aggregate("audio.features").unwrap();
        assert_eq!(features.shape(), [1, 8]);
        let values = features.to_vec_f32().unwrap();
        assert_eq!(&values[..samples.len()], normalized);
        assert!(values[samples.len()..].iter().all(|v| *v == 0.75));
        assert_eq!(
            outputs
                .aggregate("audio.mask")
                .unwrap()
                .to_vec_i64()
                .unwrap(),
            (0..8)
                .map(|i| i64::from(i < samples.len()))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            outputs
                .aggregate("audio.valid_samples")
                .unwrap()
                .to_vec_i64()
                .unwrap(),
            [samples.len() as i64]
        );
        let score = outputs.aggregate("score").unwrap().to_vec_f32().unwrap()[0];
        assert!((score - values.iter().sum::<f32>() / 8.0).abs() < 1e-6);
    }
}

fn opus_waveform_package(root: &std::path::Path) -> tempfile::TempDir {
    let source = root.join("onnx_genai_workflows/audio_waveform");
    let package = tempfile::tempdir().unwrap();
    for name in ["tokenizer.json", "model.onnx.textproto"] {
        std::fs::copy(source.join(name), package.path().join(name)).unwrap();
    }
    let mut metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(source.join("inference_metadata.yaml")).unwrap())
            .unwrap();
    // The existing tiny head consumes eight values. This authored window trims
    // only the feature branch; the published raw waveform retains the full clip.
    for transform in metadata["preprocessing"]["audio"]["transforms"]
        .as_array_mut()
        .unwrap()
    {
        if transform["op"] == "pad" {
            transform["mode"] = serde_json::json!("fixed_window");
        }
    }
    for output in metadata["preprocessing"]["audio"]["outputs"]
        .as_array_mut()
        .unwrap()
    {
        if output["name"] == "normalized" {
            output["contract"]["shape"][1] = serde_json::json!("resampled_samples");
        }
    }
    metadata["pipeline"]["workflow"]["components"]["audio"]["ports"]["outputs"]["normalized"]["shape"]
        [1] = serde_json::json!("resampled_samples");
    metadata["pipeline"]["workflow"]["outputs"]["audio.normalized"]["contract"]["shape"][1] =
        serde_json::json!("resampled_samples");
    std::fs::write(
        package.path().join("inference_metadata.yaml"),
        serde_json::to_vec_pretty(&metadata).unwrap(),
    )
    .unwrap();
    package
}

#[test]
fn native_opus_presentation_survives_authored_decode_resample_and_head() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let package = opus_waveform_package(&root);
    let mut engine = Engine::from_dir(package.path(), EngineConfig::default()).unwrap();
    for (name, channels) in [
        ("silk-1", 1),
        ("hybrid-2", 2),
        ("celt-2", 2),
        ("mapping1-6", 6),
    ] {
        for suffix in ["ogg", "webm", "mp4"] {
            let bytes = std::fs::read(root.join(format!("audio/opus/{name}.{suffix}"))).unwrap();
            let reference = std::fs::read(root.join(format!("audio/opus/{name}.reference.f32")))
                .unwrap()
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                .collect::<Vec<_>>();
            let request = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: GenerateOptions {
                    max_new_tokens: 0,
                    ..Default::default()
                },
            })
            .with_input(
                "encoded",
                Value::from_raw_bytes(bytes.clone(), &[bytes.len() as i64], DataType::Uint8)
                    .unwrap(),
            );
            let outputs = engine
                .run_pipeline_outputs(request)
                .unwrap_or_else(|error| panic!("{name}: {error:#}"));
            let raw = outputs.aggregate("audio.raw").unwrap();
            assert_eq!(
                raw.shape(),
                [1, 11520],
                "{name}: presented source frame count"
            );
            let raw = raw.to_vec_f32().unwrap();
            for (actual, frame) in raw.iter().zip(reference.chunks_exact(channels)) {
                let expected = (frame.iter().map(|sample| f64::from(*sample)).sum::<f64>()
                    / channels as f64) as f32;
                assert!(
                    (actual - expected).abs() <= 1.0 / 32768.0,
                    "{name}: independent source PCM reference"
                );
            }
            let scaled = outputs
                .aggregate("audio.scaled")
                .unwrap()
                .to_vec_f32()
                .unwrap();
            assert_eq!(
                scaled,
                raw.iter().map(|sample| 2.0 * sample).collect::<Vec<_>>()
            );
            let features = outputs.aggregate("audio.features").unwrap();
            assert_eq!(features.shape(), [1, 8]);
            let features = features.to_vec_f32().unwrap();
            assert!(features.iter().all(|value| value.is_finite()));
            assert_eq!(
                outputs
                    .aggregate("audio.valid_samples")
                    .unwrap()
                    .to_vec_i64()
                    .unwrap(),
                [8]
            );
            let score = outputs.aggregate("score").unwrap().to_vec_f32().unwrap()[0];
            assert!(
                (score - features.iter().sum::<f32>() / 8.0).abs() < 1e-6,
                "{name}: native head value"
            );
        }
    }
    let mut bounded = Engine::from_dir(
        package.path(),
        EngineConfig {
            audio_decode_limits: onnx_genai_preprocess::audio::AudioDecodeLimits {
                mp4_packet_staging:
                    onnx_genai_preprocess::audio::Mp4PacketStagingLimit::APPLICATION_POLICY,
                max_decoded_bytes: std::num::NonZeroUsize::new(1024).unwrap(),
            },
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let bytes = std::fs::read(root.join("audio/opus/celt-2.ogg")).unwrap();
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
    let error = bounded
        .run_pipeline_outputs(request)
        .err()
        .expect("native workflow must enforce explicit decoder budget");
    let text = format!("{error:#}");
    assert!(
        text.contains("max_decoded_bytes=1024") && text.contains("component 'audio'"),
        "{text}"
    );
}

#[cfg(feature = "native-backend")]
#[test]
fn native_ogg_long_packets_and_cropped_origin_reach_the_authored_waveform_head() {
    use onnx_genai_engine::{EngineDecodeBackend, NativeDecodeDevice};
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let package = opus_waveform_package(&root);
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../onnx-genai-symphonia-ogg/tests/fixtures");
    let mut engine = Engine::from_dir(
        package.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
    .unwrap();
    for (name, frames) in [
        ("code3-32", 3840),
        ("code3-40", 4800),
        ("code3-48", 5760),
        ("nonzero-origin", 7083),
        ("nonzero-single-eos", 1340),
        ("cropped", 3243),
    ] {
        let bytes = std::fs::read(fixtures.join(format!("{name}.ogg"))).unwrap();
        let reference = std::fs::read(fixtures.join(format!("{name}.reference.f32")))
            .unwrap()
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(reference.len(), frames);
        let count = bytes.len() as i64;
        let request = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: GenerateOptions {
                max_new_tokens: 0,
                ..Default::default()
            },
        })
        .with_input(
            "encoded",
            Value::from_raw_bytes(bytes, &[count], DataType::Uint8).unwrap(),
        );
        let output = engine
            .run_pipeline_outputs(request)
            .unwrap_or_else(|error| panic!("{name}: {error:#}"));
        let raw = output.aggregate("audio.raw").unwrap();
        assert_eq!(
            raw.shape(),
            [1, i64::try_from(frames).unwrap()],
            "{name}: exact presented sample count"
        );
        let raw = raw.to_vec_f32().unwrap();
        for (actual, expected) in raw.iter().zip(&reference) {
            assert!(
                (actual - expected).abs() <= 1.0 / 32768.0,
                "{name}: independent coded Opus PCM"
            );
        }
        let scaled = output
            .aggregate("audio.scaled")
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(
            scaled,
            raw.iter().map(|value| 2.0 * value).collect::<Vec<_>>()
        );
        let features = output.aggregate("audio.features").unwrap();
        assert_eq!(features.shape(), [1, 8]);
        let features = features.to_vec_f32().unwrap();
        assert!(features.iter().all(|value| value.is_finite()));
        let score = output.aggregate("score").unwrap().to_vec_f32().unwrap()[0];
        assert!(
            (score - features.iter().sum::<f32>() / 8.0).abs() < 1e-6,
            "{name}: actual Native waveform head"
        );
    }
}

#[path = "../../onnx-genai-symphonia-isomp4/tests/support.rs"]
mod mp4_support;

#[cfg(feature = "native-backend")]
#[test]
fn native_mp4_edit_crop_and_rejected_timeline_recover_through_authored_audio_head() {
    use onnx_genai_engine::{EngineDecodeBackend, NativeDecodeDevice};
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let package = opus_waveform_package(&root);
    let mut engine = Engine::from_dir(
        package.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
    .unwrap();
    let source = std::fs::read(root.join("audio/opus/celt-2.mp4")).unwrap();
    let reference = std::fs::read(root.join("audio/opus/celt-2.reference.f32"))
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    let request = |bytes: Vec<u8>| {
        let count = bytes.len() as i64;
        PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: GenerateOptions {
                max_new_tokens: 0,
                ..Default::default()
            },
        })
        .with_input(
            "encoded",
            Value::from_raw_bytes(bytes, &[count], DataType::Uint8).unwrap(),
        )
    };
    let rejected = mp4_support::edit(&source, -2, 11520);
    let error = engine
        .run_pipeline_outputs(request(rejected))
        .err()
        .expect("unsupported edit must fail");
    let text = format!("{error:#}");
    assert!(
        text.contains("MP4 Opus") && text.contains("component 'audio'"),
        "{text}"
    );
    let mono = reference
        .chunks_exact(2)
        .map(|f| ((f64::from(f[0]) + f64::from(f[1])) / 2.0) as f32)
        .collect::<Vec<_>>();
    let mut edited = vec![0.0; 480];
    edited.extend_from_slice(&mono[2400..4320]);
    edited.extend_from_slice(&mono[..960]);
    edited.resize(edited.len() + 240, 0.0);
    edited.extend_from_slice(&mono[2400..4320]);
    for (source, expected) in [
        (
            mp4_support::edit(&source, 2520, 9120),
            mono[2400..].to_vec(),
        ),
        (
            mp4_support::double_media_clock(&mp4_support::edit(&source, 2520, 9120)),
            mono[2400..].to_vec(),
        ),
        (
            mp4_support::edits(
                &source,
                &[(-1, 480), (2520, 1920), (120, 960), (-1, 240), (2520, 1920)],
            ),
            edited,
        ),
        (mp4_support::edits(&source, &[(-1, 960)]), vec![0.0; 960]),
    ] {
        let output = engine.run_pipeline_outputs(request(source)).unwrap();
        let raw = output.aggregate("audio.raw").unwrap();
        assert_eq!(raw.shape(), [1, expected.len() as i64]);
        let raw = raw.to_vec_f32().unwrap();
        for (a, expected) in raw.iter().zip(&expected) {
            assert!((a - expected).abs() <= 1.0 / 32768.0);
        }
        let scaled = output
            .aggregate("audio.scaled")
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(scaled, raw.iter().map(|n| n * 2.0).collect::<Vec<_>>());
        let features = output
            .aggregate("audio.features")
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let score = output.aggregate("score").unwrap().to_vec_f32().unwrap()[0];
        assert!((score - features.iter().sum::<f32>() / 8.0).abs() < 1e-6);
    }
}
