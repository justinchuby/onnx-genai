//! Authored logarithm and energy-floor arithmetic before normalization.
use onnx_genai_preprocess::audio::{
    AudioDecodeLimits, AudioProgram, AudioTensorData, MelFloorMode, MelLogBase, MelLogarithm,
    encode_wav_f32,
};
use serde_json::{Value, json};

fn program(
    options: Value,
    scale: Option<f64>,
) -> Result<AudioProgram, onnx_genai_preprocess::audio::AudioPreprocessError> {
    let mut analysis = json!({"op":"log_mel","window":"rectangular","sample_rate":8000,
        "n_fft":8,"hop_length":4,"win_length":8,"num_mel_bins":2,
        "center_padding":"zero","frame_count":"complete_windows","outputs":["mel"]});
    analysis
        .as_object_mut()
        .unwrap()
        .extend(options.as_object().unwrap().clone());
    let mut transforms = vec![json!({"op":"decode"})];
    if let Some(scale) = scale {
        transforms.push(json!({"op":"rescale","scale":scale}));
    }
    transforms.push(analysis);
    AudioProgram::from_program(&serde_json::from_value(json!({"transforms":transforms,
        "outputs":[{"name":"features","source":"mel","content":"audio_features","dtype":"float32"}]
    })).unwrap())
}
fn values(program: &AudioProgram, samples: &[f32]) -> Vec<f32> {
    let bytes = encode_wav_f32(samples, 8000, 1).unwrap();
    let output = program
        .run(&[&bytes], AudioDecodeLimits::APPLICATION_POLICY)
        .unwrap();
    assert_eq!(output[0].shape, [1, 2, 3]);
    let AudioTensorData::Fp32(data) = &output[0].data else {
        panic!("float features")
    };
    data.clone()
}
// Independent f64 Slaney triangular-filter integral sampled at FFT bin
// frequencies. The analytical impulse spectrum has power0.25 in every bin.
fn impulse_mel_energy(mel: usize) -> f64 {
    let log_step = 6.4f64.ln() / 27.0;
    let max_mel = 15.0 + 4.0f64.ln() / log_step;
    let points: Vec<f64> = (0..4)
        .map(|k| {
            let m = max_mel * k as f64 / 3.0;
            if m < 15.0 {
                m * (200.0 / 3.0)
            } else {
                1000.0 * ((m - 15.0) * log_step).exp()
            }
        })
        .collect();
    (0..5)
        .map(|bin| {
            let hz = 1000.0 * bin as f64;
            let rising = (hz - points[mel]) / (points[mel + 1] - points[mel]);
            let falling = (points[mel + 2] - hz) / (points[mel + 2] - points[mel + 1]);
            0.25 * rising.min(falling).max(0.0) * 2.0 / (points[mel + 2] - points[mel])
        })
        .sum()
}

#[test]
fn authored_logarithms_and_floor_arithmetic_match_independent_impulse_reference() {
    let samples = [0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0];
    for projection in ["power", "magnitude"] {
        for base in ["natural", "base10"] {
            for mode in ["add", "clamp"] {
                for floor in [1e-10, 1e-3, 1.0] {
                    let p = program(
                    json!({"log_base":base,"mel_floor_mode":mode,"mel_floor":floor,"projection":projection}),
                    None,
                )
                .unwrap();
                    let actual = values(&p, &samples);
                    use onnx_genai_preprocess::audio::{
                        AnalysisFrameCount, AnalysisWindow, CenterPadding, LogMelConfig,
                        LogMelExtractor, SpectrumProjection, WindowFunction, WindowSampling,
                    };
                    let extractor = LogMelExtractor::from_config(LogMelConfig {
                        window: AnalysisWindow {
                            function: WindowFunction::Rectangular,
                            sampling: WindowSampling::Periodic,
                        },
                        center_padding: CenterPadding::Zero,
                        frame_count: AnalysisFrameCount::CompleteWindows,
                        logarithm: MelLogarithm::new(
                            if base == "natural" {
                                MelLogBase::Natural
                            } else {
                                MelLogBase::Base10
                            },
                            if mode == "add" {
                                MelFloorMode::Add
                            } else {
                                MelFloorMode::Clamp
                            },
                            floor as f32,
                        )
                        .unwrap(),
                        projection: if projection == "power" {
                            SpectrumProjection::Power
                        } else {
                            SpectrumProjection::Magnitude
                        },
                        n_mels: 2,
                        sample_rate: 8000,
                        n_fft: 8,
                        hop_length: 4,
                        win_length: 8,
                    })
                    .unwrap();
                    assert_eq!(
                        extractor.extract_log(&samples, 8000).unwrap().data,
                        actual,
                        "raw public API keeps normalization separate"
                    );
                    for mel in 0..2 {
                        for frame in 0..3 {
                            let energy = if frame == 0 {
                                0.0
                            } else {
                                impulse_mel_energy(mel)
                                    * if projection == "power" { 1.0 } else { 2.0 }
                            };
                            let floored = if mode == "add" {
                                energy + floor
                            } else {
                                energy.max(floor)
                            };
                            let expected = if base == "natural" {
                                floored.ln()
                            } else {
                                floored.log10()
                            };
                            let got = f64::from(actual[mel * 3 + frame]);
                            assert!(
                                (got - expected).abs() < 3e-5,
                                "base={base} mode={mode} floor={floor} mel={mel} frame={frame}: {got} != {expected}"
                            );
                        }
                    }
                }
            }
        }
    }
    let implicit = values(&program(json!({}), None).unwrap(), &samples);
    let explicit = values(
        &program(
            json!({"log_base":"base10","mel_floor_mode":"clamp","mel_floor":1e-10}),
            None,
        )
        .unwrap(),
        &samples,
    );
    assert_eq!(
        implicit, explicit,
        "default arithmetic remains bit-identical"
    );
}

#[test]
fn invalid_logarithm_contracts_are_rejected_before_decoding() {
    for (options, field) in [
        (json!({"log_base":"binary"}), "log_base"),
        (json!({"projection":"phase"}), "projection"),
        (json!({"mel_floor_mode":"guess"}), "mel_floor_mode"),
        (json!({"mel_floor":0.0}), "mel_floor"),
        (json!({"mel_floor":-1.0}), "mel_floor"),
        (json!({"mel_floor":1e-300}), "mel_floor"),
        (json!({"mel_floor":1e300}), "mel_floor"),
    ] {
        let error = program(options, None).unwrap_err().to_string();
        assert!(
            error.contains("audio transform[1] 'log_mel'") && error.contains(field),
            "{error}"
        );
    }
    for floor in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            MelLogarithm::new(MelLogBase::Natural, MelFloorMode::Add, floor)
                .unwrap_err()
                .to_string()
                .contains("positive and finite")
        );
    }
}

#[test]
fn additive_floor_overflow_is_actionable_and_same_program_retry_succeeds() {
    let p = program(
        json!({"log_base":"natural","mel_floor_mode":"add","mel_floor":f32::MAX}),
        Some(1e19),
    )
    .unwrap();
    let bytes = encode_wav_f32(&[0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0], 8000, 1).unwrap();
    let error = p
        .run(&[&bytes], AudioDecodeLimits::APPLICATION_POLICY)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("audio transform[2] 'log_mel'") && error.contains("mel_floor"),
        "{error}"
    );
    assert!(values(&p, &[0.0; 8]).iter().all(|v| v.is_finite()));
}
