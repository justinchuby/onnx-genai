//! Centered boundary and frame selection are separate authored contracts.
use onnx_genai_preprocess::audio::{
    AudioDecodeLimits, AudioProgram, AudioTensorData, encode_wav_f32,
};
use serde_json::{Value, json};

fn compile(
    analysis: Value,
) -> Result<AudioProgram, onnx_genai_preprocess::audio::AudioPreprocessError> {
    AudioProgram::from_program(&serde_json::from_value(json!({
        "transforms":[{"op":"decode"}, analysis,
            {"op":"emit_valid_frames","inputs":["features"],"outputs":["length"]},
            {"op":"emit_validity_mask","inputs":["features"],"outputs":["mask"]}],
        "outputs":[
            {"name":"features","source":"features","content":"audio_features","dtype":"float32"},
            {"name":"length","source":"length","content":"valid_frames","dtype":"int64"},
            {"name":"mask","source":"mask","content":"validity_mask","dtype":"int64"}]
    })).unwrap())
}
fn analysis(fft: usize, hop: usize, padding: &str, frames: &str) -> Value {
    json!({"op":"spectrogram","mode":"power","window":"rectangular", "sample_rate":8000,
        "n_fft":fft,"hop_length":hop,"win_length":fft,
        "center_padding":padding,"frame_count":frames,"outputs":["features"]})
}

#[test]
fn centered_boundaries_and_odd_even_frame_counts_match_independent_dft() {
    for samples in [
        vec![0.5],
        vec![0.5, -0.25, 0.125],
        vec![0.5, -0.25, 0.125, 0.75, -0.5, 0.25],
    ] {
        for fft in [4, 5] {
            for hop in [1, 2, 3] {
                for padding in ["reflect", "zero"] {
                    for policy in ["hop_floor", "complete_windows"] {
                        let encoded = encode_wav_f32(&samples, 8000, 1).unwrap();
                        let result = compile(analysis(fft, hop, padding, policy))
                            .unwrap()
                            .run(&[&encoded], AudioDecodeLimits::APPLICATION_POLICY)
                            .unwrap();
                        // Compute complete-window count from actual padded length,
                        // independently of the implementation's parity reduction.
                        let padded = samples.len() + 2 * (fft / 2);
                        let frames = if policy == "hop_floor" {
                            samples.len() / hop
                        } else if padded < fft {
                            0
                        } else {
                            (padded - fft) / hop + 1
                        };
                        assert_eq!(result[0].shape, [1, (fft / 2 + 1) as i64, frames as i64]);
                        let AudioTensorData::Fp32(actual) = &result[0].data else {
                            panic!("float features")
                        };
                        for bin in 0..=fft / 2 {
                            for frame in 0..frames {
                                let (mut re, mut im) = (0.0f64, 0.0f64);
                                for offset in 0..fft {
                                    let mut index =
                                        (frame * hop + offset) as i64 - (fft / 2) as i64;
                                    let sample = if padding == "zero"
                                        && (index < 0 || index >= samples.len() as i64)
                                    {
                                        0.0
                                    } else {
                                        if samples.len() == 1 {
                                            index = 0;
                                        }
                                        while index < 0 || index >= samples.len() as i64 {
                                            if index < 0 {
                                                index = -index;
                                            }
                                            if index >= samples.len() as i64 {
                                                index = 2 * samples.len() as i64 - 2 - index;
                                            }
                                        }
                                        f64::from(samples[index as usize])
                                    };
                                    let angle =
                                        std::f64::consts::TAU * (bin * offset) as f64 / fft as f64;
                                    re += sample * angle.cos();
                                    im -= sample * angle.sin();
                                }
                                let expected = re * re + im * im;
                                let got = f64::from(actual[bin * frames + frame]);
                                assert!(
                                    (got - expected).abs() < 2e-5 * (1.0 + expected),
                                    "fft={fft}, hop={hop}, padding={padding}, policy={policy}, frame={frame}, bin={bin}: {got} != {expected}"
                                );
                            }
                        }
                        let valid = samples.len().div_ceil(hop).min(frames);
                        let AudioTensorData::Int64(length) = &result[1].data else {
                            panic!("integer length")
                        };
                        assert_eq!(length, &[valid as i64]);
                        let AudioTensorData::Int64(mask) = &result[2].data else {
                            panic!("integer mask")
                        };
                        assert_eq!(
                            mask,
                            &(0..frames)
                                .map(|f| i64::from(f < valid))
                                .collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn unknown_centered_geometry_is_rejected_before_audio_decode() {
    for (field, value) in [("center_padding", "edge"), ("frame_count", "guess")] {
        let mut declared = analysis(4, 2, "zero", "complete_windows");
        declared[field] = json!(value);
        let error = compile(declared).unwrap_err().to_string();
        assert!(error.contains(field) && error.contains(value), "{error}");
    }
}

#[test]
fn log_mel_uses_the_same_explicit_centered_frame_contract() {
    for fft in [4, 5] {
        let mut declared = analysis(fft, 2, "zero", "complete_windows");
        declared["op"] = json!("log_mel");
        declared["num_mel_bins"] = json!(2);
        let p = compile(declared).unwrap();
        let encoded = encode_wav_f32(&[0.5, -0.25, 0.125, 0.75], 8000, 1).unwrap();
        let result = p
            .run(&[&encoded], AudioDecodeLimits::APPLICATION_POLICY)
            .unwrap();
        let frames = if fft == 4 { 3 } else { 2 };
        assert_eq!(result[0].shape, [1, 2, frames]);
        let AudioTensorData::Fp32(data) = &result[0].data else {
            panic!("float mel")
        };
        assert!(data.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn fixed_frames_and_source_clip_bound_follow_the_selected_frame_geometry() {
    use onnx_genai_preprocess::audio::{
        AnalysisFrameCount, AnalysisWindow, CenterPadding, LogMelConfig, LogMelExtractor,
        WindowFunction, WindowSampling,
    };
    use std::num::NonZeroUsize;
    for fft in [4, 5] {
        for hop in [1, 2, 3] {
            for count in [1, 2, 4] {
                let extractor = LogMelExtractor::from_config(LogMelConfig {
                    projection: onnx_genai_preprocess::audio::SpectrumProjection::Power,
                    logarithm: onnx_genai_preprocess::audio::MelLogarithm::default(),
                    window: AnalysisWindow {
                        function: WindowFunction::Rectangular,
                        sampling: WindowSampling::Periodic,
                    },
                    center_padding: CenterPadding::Zero,
                    frame_count: AnalysisFrameCount::CompleteWindows,
                    n_mels: 2,
                    sample_rate: 8000,
                    n_fft: fft,
                    hop_length: hop,
                    win_length: fft,
                })
                .unwrap();
                let count = NonZeroUsize::new(count).unwrap();
                let expected_window = count.get() * hop + fft % 2 - 1;
                let features = extractor.extract_fixed_frames(&[0.25; 16], 8000, count);
                let bound = extractor.maximum_input_samples_for_frames(8000, count);
                assert_eq!(features.unwrap().n_frames, count.get());
                assert_eq!(bound.unwrap(), expected_window);
                assert!(
                    extractor
                        .maximum_input_samples_for_frames(0, count)
                        .unwrap_err()
                        .to_string()
                        .contains("source_rate=0")
                );
            }
        }
    }
}
