//! Statistics operate on explicit frame provenance, not padded feature shape.
use onnx_genai_preprocess::audio::{
    AudioDecodeLimits, AudioProgram, AudioTensorData, NamedAudioTensor, encode_wav_f32,
};
use serde_json::json;

fn program(
    selection: &str,
    correction: usize,
    placement: &str,
    padding: Option<&str>,
) -> AudioProgram {
    let mut transforms = vec![json!({"op":"decode"})];
    if let Some(mode) = padding {
        transforms.push(json!({"op":"pad","mode":mode,"target_length":10,"pad_value":0.125}));
    }
    transforms.extend([
        json!({"op":"spectrogram","mode":"power","window":"rectangular","sample_rate":8000,"n_fft":4,"win_length":4,"hop_length":2,"center_padding":"zero","frame_count":"complete_windows","outputs":["raw"]}),
        json!({"op":"normalize","mode":"per_feature","epsilon":0.125,"variance_correction":correction,"epsilon_placement":placement,"frame_selection":selection,"outputs":["normalized"]}),
        json!({"op":"emit_valid_frames","inputs":["raw"],"outputs":["raw_length"]}),
        json!({"op":"emit_valid_frames","inputs":["normalized"],"outputs":["norm_length"]}),
        json!({"op":"emit_validity_mask","inputs":["normalized"],"outputs":["mask"]}),
    ]);
    AudioProgram::from_program(&serde_json::from_value(json!({"transforms":transforms,"outputs":[
        {"name":"raw","source":"raw","content":"audio_features","dtype":"float32"},
        {"name":"normalized","source":"normalized","content":"audio_features","dtype":"float32"},
        {"name":"raw_length","source":"raw_length","content":"valid_frames","dtype":"int64"},
        {"name":"norm_length","source":"norm_length","content":"valid_frames","dtype":"int64"},
        {"name":"mask","source":"mask","content":"validity_mask","dtype":"int64"}
    ]})).unwrap()).unwrap()
}
fn floats(t: &NamedAudioTensor) -> &[f32] {
    let AudioTensorData::Fp32(v) = &t.data else {
        panic!("float data")
    };
    v
}
fn ints(t: &NamedAudioTensor) -> &[i64] {
    let AudioTensorData::Int64(v) = &t.data else {
        panic!("integer data")
    };
    v
}
fn run(p: &AudioProgram, samples: &[f32]) -> Vec<NamedAudioTensor> {
    let bytes = encode_wav_f32(samples, 8000, 1).unwrap();
    p.run(&[&bytes], AudioDecodeLimits::APPLICATION_POLICY)
        .unwrap()
}
// Online Welford reference independent of the runtime's two-pass reduction.
fn reference(
    raw: &[f32],
    range: std::ops::Range<usize>,
    correction: usize,
    placement: &str,
) -> Vec<f64> {
    let (mut mean, mut m2) = (0.0f64, 0.0f64);
    for (i, &value) in raw[range.clone()].iter().enumerate() {
        let delta = f64::from(value) - mean;
        mean += delta / (i + 1) as f64;
        m2 += delta * (f64::from(value) - mean);
    }
    let variance = m2 / (range.len() - correction) as f64;
    let denominator = if placement == "after_sqrt" {
        variance.sqrt() + 0.125
    } else {
        (variance + 0.125).sqrt()
    };
    (0..raw.len())
        .map(|i| {
            if range.contains(&i) {
                (f64::from(raw[i]) - mean) / denominator
            } else {
                0.0
            }
        })
        .collect()
}

#[test]
fn feature_statistics_match_online_reference_and_keep_frame_provenance() {
    let samples = [0.25, -0.5, 0.125, 0.5, -0.25, 0.375, 0.0];
    let mut original = None;
    for padding in [None, Some("left"), Some("right")] {
        for selection in ["intersecting_hop_bins", "complete_hop_bins"] {
            for correction in [0, 1] {
                for placement in ["inside_sqrt", "after_sqrt"] {
                    let result = run(
                        &program(selection, correction, placement, padding),
                        &samples,
                    );
                    let frames = if padding.is_some() { 6 } else { 4 };
                    let raw_range = if padding == Some("left") { 1..5 } else { 0..4 };
                    let selected = if selection == "complete_hop_bins" {
                        if padding == Some("left") { 2..5 } else { 0..3 }
                    } else {
                        raw_range.clone()
                    };
                    assert_eq!(result[1].shape, [1, 3, frames as i64]);
                    for bin in 0..3 {
                        let expected = reference(
                            &floats(&result[0])[bin * frames..(bin + 1) * frames],
                            selected.clone(),
                            correction,
                            placement,
                        );
                        for (&actual, expected) in floats(&result[1])
                            [bin * frames..(bin + 1) * frames]
                            .iter()
                            .zip(expected)
                        {
                            assert!(
                                (f64::from(actual) - expected).abs() < 2e-5,
                                "{padding:?}/{selection}/{correction}/{placement}: {actual} != {expected}"
                            );
                        }
                    }
                    assert_eq!(ints(&result[2]), &[raw_range.len() as i64]);
                    assert_eq!(ints(&result[3]), &[selected.len() as i64]);
                    assert_eq!(
                        ints(&result[4]),
                        &(0..frames)
                            .map(|i| i64::from(selected.contains(&i)))
                            .collect::<Vec<_>>()
                    );
                    if padding.is_none() {
                        if let Some(previous) = &original {
                            assert_eq!(
                                floats(&result[0]),
                                previous,
                                "normalizing never mutates the prior raw branch"
                            );
                        } else {
                            original = Some(floats(&result[0]).to_vec());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn feature_normalization_is_per_clip_and_insufficient_statistics_do_not_poison_retry() {
    let p = program("complete_hop_bins", 1, "after_sqrt", Some("right"));
    let a = [0.25, -0.5, 0.125, 0.5, -0.25, 0.375, 0.0];
    let b = [0.5, 0.25, -0.5, 0.125, 0.0, -0.25, 0.375];
    let ea = encode_wav_f32(&a, 8000, 1).unwrap();
    let eb = encode_wav_f32(&b, 8000, 1).unwrap();
    let batch = p
        .run(&[&ea, &eb], AudioDecodeLimits::APPLICATION_POLICY)
        .unwrap();
    let single_a = run(&p, &a);
    let single_b = run(&p, &b);
    let row = floats(&single_a[1]).len();
    assert_eq!(&floats(&batch[1])[..row], floats(&single_a[1]));
    assert_eq!(&floats(&batch[1])[row..], floats(&single_b[1]));
    let p = program("complete_hop_bins", 4, "after_sqrt", None);
    let error = p
        .run(&[&ea], AudioDecodeLimits::APPLICATION_POLICY)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("variance_correction 4") && error.contains("3 selected frames"),
        "{error}"
    );
    assert!(
        floats(&run(&p, &[0.25; 12])[1])
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn invalid_feature_normalization_parameters_fail_before_decode() {
    for (extra, field) in [
        (json!({"frame_selection":"guess"}), "frame_selection"),
        (json!({"epsilon_placement":"guess"}), "epsilon_placement"),
        (json!({"epsilon":0.0}), "epsilon"),
    ] {
        let mut normalize =
            json!({"op":"normalize","mode":"per_feature","inputs":["raw"],"outputs":["norm"]});
        normalize
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let declared=serde_json::from_value(json!({"transforms":[{"op":"decode"},{"op":"spectrogram","mode":"power","window":"rectangular","sample_rate":8000,"n_fft":4,"hop_length":2,"win_length":4,"outputs":["raw"]},normalize],"outputs":[{"name":"result","source":"norm","content":"audio_features","dtype":"float32"}]})).unwrap();
        let error = AudioProgram::from_program(&declared)
            .unwrap_err()
            .to_string();
        assert!(error.contains(field), "{error}");
    }
    let declared=serde_json::from_value(json!({"transforms":[{"op":"decode"},{"op":"normalize","mode":"per_feature","outputs":["norm"]}],"outputs":[{"name":"result","source":"norm","content":"audio_features","dtype":"float32"}]})).unwrap();
    assert!(
        AudioProgram::from_program(&declared)
            .unwrap_err()
            .to_string()
            .contains("requires spectrogram or log_mel")
    );
}

#[test]
fn composed_preemphasis_log_mel_sample_statistics_match_independent_references() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/audio_preemphasis_float32.json")).unwrap();
    let case = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| {
            c["samples"].as_array().unwrap().len() == 8
                && c["coefficient"].as_f64() == Some(0.97)
                && c["mode"] == "zero_history"
        })
        .unwrap();
    let pcm: Vec<f32> = case["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let emphasized: Vec<f32> = case["expected_bits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| f32::from_bits(v.as_u64().unwrap() as u32))
        .collect();
    let floor = f64::from(5.960_464_5e-8f32);
    for (fft, window, hop) in [(4usize, 4usize, 1usize), (7, 5, 2), (8, 6, 3)] {
        let declared = serde_json::from_value(json!({"transforms":[
            {"op":"decode","outputs":["pcm"]},
            {"op":"preemphasis","coefficient":0.97,"mode":"zero_history","outputs":["emphasized"]},
            {"op":"log_mel","sample_rate":16000,"n_fft":fft,"win_length":window,"hop_length":hop,"num_mel_bins":3,
             "window":"hann_symmetric","center_padding":"zero","frame_count":"complete_windows",
             "projection":"power","log_base":"natural","mel_floor_mode":"add","mel_floor":floor,"outputs":["raw_mel"]},
            {"op":"normalize","mode":"per_feature","epsilon":1e-5,"variance_correction":1,
             "epsilon_placement":"after_sqrt","frame_selection":"complete_hop_bins","outputs":["normalized"]},
            {"op":"emit_validity_mask","inputs":["normalized"],"outputs":["mask"]},
            {"op":"emit_valid_frames","inputs":["normalized"],"outputs":["count"]}
        ],"outputs":[
            {"name":"pcm","source":"pcm","content":"waveform","dtype":"float32"},
            {"name":"emphasized","source":"emphasized","content":"waveform","dtype":"float32"},
            {"name":"raw_mel","source":"raw_mel","content":"audio_features","dtype":"float32"},
            {"name":"normalized","source":"normalized","content":"audio_features","dtype":"float32"},
            {"name":"mask","source":"mask","content":"validity_mask","dtype":"int64"},
            {"name":"count","source":"count","content":"valid_frames","dtype":"int64"}
        ]})).unwrap();
        let p = AudioProgram::from_program(&declared).unwrap();
        for length in [6usize, 8] {
            let bytes = encode_wav_f32(&pcm[..length], 16000, 1).unwrap();
            let actual = p
                .run(&[&bytes], AudioDecodeLimits::APPLICATION_POLICY)
                .unwrap();
            assert_eq!(floats(&actual[0]), &pcm[..length]);
            assert_eq!(
                floats(&actual[1])
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                emphasized[..length]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            let frames = (length + 2 * (fft / 2) - fft) / hop + 1;
            let selected = length / hop;
            assert!(selected > 1);
            let step = 6.4f64.ln() / 27.0;
            let max_mel = 15.0 + 8.0f64.ln() / step;
            let points: Vec<f64> = (0..5)
                .map(|i| {
                    let mel = max_mel * i as f64 / 4.0;
                    if mel < 15.0 {
                        mel * (200.0 / 3.0)
                    } else {
                        1000.0 * ((mel - 15.0) * step).exp()
                    }
                })
                .collect();
            let mut expected = vec![0.0f64; 3 * frames];
            for frame in 0..frames {
                let power: Vec<f64> = (0..=fft / 2)
                    .map(|bin| {
                        let (mut re, mut im) = (0.0f64, 0.0f64);
                        for k in 0..window {
                            let i = k + (fft - window) / 2;
                            let sample =
                                frame as isize * hop as isize + i as isize - (fft / 2) as isize;
                            let value = if (0..length as isize).contains(&sample) {
                                f64::from(emphasized[sample as usize])
                            } else {
                                0.0
                            };
                            let coefficient = 0.5
                                - 0.5
                                    * (std::f64::consts::TAU * k as f64 / (window - 1) as f64)
                                        .cos();
                            let phase = std::f64::consts::TAU * bin as f64 * i as f64 / fft as f64;
                            re += value * coefficient * phase.cos();
                            im -= value * coefficient * phase.sin();
                        }
                        re * re + im * im
                    })
                    .collect();
                for mel in 0..3 {
                    let energy: f64 = power
                        .iter()
                        .enumerate()
                        .map(|(bin, value)| {
                            let hz = 16000.0 * bin as f64 / fft as f64;
                            let triangle = ((hz - points[mel]) / (points[mel + 1] - points[mel]))
                                .min((points[mel + 2] - hz) / (points[mel + 2] - points[mel + 1]))
                                .max(0.0);
                            value * triangle * 2.0 / (points[mel + 2] - points[mel])
                        })
                        .sum();
                    expected[mel * frames + frame] = (energy + floor).ln();
                }
            }
            assert_eq!(actual[2].shape, [1, 3, frames as i64]);
            for (&value, &reference) in floats(&actual[2]).iter().zip(&expected) {
                assert!(
                    (f64::from(value) - reference).abs() < 2e-4,
                    "raw {fft}/{window}/{hop}/{length}: {value} != {reference}"
                );
            }
            let mut normalized = expected.clone();
            for mel in 0..3 {
                let row = &mut normalized[mel * frames..(mel + 1) * frames];
                let (mut mean, mut m2) = (0.0f64, 0.0f64);
                for (i, &value) in row[..selected].iter().enumerate() {
                    let delta = value - mean;
                    mean += delta / (i + 1) as f64;
                    m2 += delta * (value - mean);
                }
                let denominator = (m2 / (selected - 1) as f64).sqrt() + 1e-5;
                for (i, value) in row.iter_mut().enumerate() {
                    *value = if i < selected {
                        (*value - mean) / denominator
                    } else {
                        0.0
                    };
                }
            }
            for (&value, &reference) in floats(&actual[3]).iter().zip(&normalized) {
                assert!(
                    (f64::from(value) - reference).abs() < 3e-4,
                    "normalized {fft}/{window}/{hop}/{length}: {value} != {reference}"
                );
            }
            assert_eq!(
                ints(&actual[4]),
                &(0..frames)
                    .map(|i| i64::from(i < selected))
                    .collect::<Vec<_>>()
            );
            assert_eq!(ints(&actual[5]), &[selected as i64]);
        }
    }
}
