//! Actual MP4 Opus packets with independent libopus PCM; no runtime tool dependency.
#[path = "../../onnx-genai-symphonia-isomp4/tests/support.rs"]
mod support;
use onnx_genai_preprocess::audio::{
    AudioDecodeLimits, AudioProgram, AudioTensorData, decode_audio,
};
use std::{num::NonZeroUsize, path::PathBuf};
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/audio/opus")
}
fn bytes(name: &str) -> Vec<u8> {
    std::fs::read(root().join(name)).unwrap()
}
fn pcm(name: &str) -> Vec<f32> {
    bytes(name)
        .chunks_exact(4)
        .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
        .collect()
}
fn limit(n: usize) -> AudioDecodeLimits {
    AudioDecodeLimits {
        mp4_packet_staging: onnx_genai_preprocess::audio::Mp4PacketStagingLimit::APPLICATION_POLICY,
        max_decoded_bytes: NonZeroUsize::new(n).unwrap(),
    }
}
fn expected(name: &str, channels: usize) -> Vec<f32> {
    pcm(&format!("{name}.reference.f32"))
        .chunks_exact(channels)
        .map(|f| (f.iter().map(|n| f64::from(*n)).sum::<f64>() / channels as f64) as f32)
        .collect()
}
fn check(bytes: &[u8], expected: &[f32]) {
    let output = decode_audio(bytes, limit(1024 * 1024)).unwrap();
    assert_eq!(output.sample_rate, 48000);
    assert_eq!(output.samples.len(), expected.len());
    for (index, (a, e)) in output.samples.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= 1.0 / 32768.0, "sample{index}: {a} != {e}");
    }
}
#[test]
fn actual_mp4_opus_modes_and_surround_have_exact_independent_presented_pcm() {
    for (name, channels) in [
        ("silk-1", 1),
        ("silk-2", 2),
        ("hybrid-1", 1),
        ("hybrid-2", 2),
        ("celt-1", 1),
        ("celt-2", 2),
        ("mapping1-3", 3),
        ("mapping1-6", 6),
    ] {
        let reference = expected(name, channels);
        assert_eq!(reference.len(), 11520);
        check(&bytes(&format!("{name}.mp4")), &reference);
    }
    check(&bytes("unsupported-opus.mp4"), &expected("celt-2", 2));
}
#[test]
fn actual_mp4_edit_not_preskip_owns_crop_and_exact_clock_conversion() {
    let source = bytes("celt-2.mp4");
    let reference = expected("celt-2", 2);
    check(&support::edit(&source, 2520, 9120), &reference[2400..]);
    check(&support::edit_v1(&source), &reference);
    check(&support::double_media_clock(&source), &reference);
    check(&support::movie_milliseconds(&source), &reference);
    let original_rate = support::rewrite(&source, b"dOps", |p| {
        p[4..8].copy_from_slice(&44100_u32.to_be_bytes())
    });
    check(&original_rate, &reference); // Original recording rate is not the 48k decode clock.
}
#[test]
fn actual_mp4_dops_signed_output_gain_uses_correct_endianness_once() {
    let source = bytes("celt-2.mp4");
    let reference = expected("celt-2", 2);
    for db in [6_i16, -6] {
        let changed = support::rewrite(&source, b"dOps", |p| {
            p[8..10].copy_from_slice(&(db * 256).to_be_bytes())
        });
        let factor = 10_f32.powf(f32::from(db) / 20.0);
        check(
            &changed,
            &reference.iter().map(|n| n * factor).collect::<Vec<_>>(),
        );
    }
}
#[test]
fn actual_mp4_invalid_headers_edits_and_packet_clocks_fail_then_valid_retry_works() {
    let source = bytes("celt-2.mp4");
    let bad = [
        (
            support::rewrite(&source, b"elst", |p| p[0] = 2),
            "isomp4 (elst): invalid elst version",
        ),
        (support::rewrite(&source, b"dOps", |p| p[0] = 1), "version"),
        (
            support::rewrite(&source, b"dOps", |p| {
                p.pop();
            }),
            "short",
        ),
        (support::rewrite(&source, b"dOps", |p| p[1] = 0), "channel"),
        (support::rewrite(&source, b"dOps", |p| p[10] = 2), "header"),
        (support::edit(&source, -2, 240), "unsupported"),
        (support::edits(&source, &[]), "no explicit edit"),
        (support::edit(&source, 120, 0), "unsupported"),
        (support::edit(&source, 120, 1000000), "exceeds"),
        (
            support::rewrite(&source, b"elst", |p| {
                p[16..18].copy_from_slice(&2_i16.to_be_bytes())
            }),
            "unit-rate",
        ),
        (
            support::rewrite(&source, b"mvhd", |p| {
                p[12..16].copy_from_slice(&1001_u32.to_be_bytes())
            }),
            "sample-exact",
        ),
        (
            support::rewrite(&source, b"stts", |p| {
                p[12..16].copy_from_slice(&961_u32.to_be_bytes())
            }),
            "TOC",
        ),
        (
            support::rewrite(&source, b"elst", |p| {
                p[4..8].copy_from_slice(&u32::MAX.to_be_bytes())
            }),
            "entry count",
        ),
    ];
    let reference = expected("celt-2", 2);
    for (changed, why) in bad {
        let error = decode_audio(&changed, limit(1024 * 1024))
            .unwrap_err()
            .to_string();
        assert!(error.contains(why), "expected {why}: {error}");
        check(&source, &reference);
    }
    let truncated = &source[..source.len() - 10];
    assert!(decode_audio(truncated, limit(1024 * 1024)).is_err());
    check(&source, &reference);
}
#[test]
fn actual_mp4_raw_pcm_budget_counts_discarded_frames_and_program_retries() {
    let source = bytes("celt-2.mp4");
    let cropped = support::edit(&source, 2520, 9120);
    // Presented mono=36480 bytes, but raw stereo work=99840 bytes. Cropping
    // cannot hide work from the existing finite PCM admission policy.
    let error = decode_audio(&cropped, limit(90_000))
        .unwrap_err()
        .to_string();
    assert!(error.contains("max_decoded_bytes=90000"), "{error}");
    let error = decode_audio(&source, limit(1024)).unwrap_err().to_string();
    assert!(error.contains("max_decoded_bytes=1024"), "{error}");
    let declaration = serde_json::from_value(serde_json::json!({"transforms":[
        {"op":"decode","outputs":["wave"]},{"op":"emit_valid_samples","outputs":["count"]}],
        "outputs":[{"name":"wave","source":"wave","content":"waveform","dtype":"float32"},
        {"name":"count","source":"count","content":"valid_samples","dtype":"int64"}]}))
    .unwrap();
    let program = AudioProgram::from_program(&declaration).unwrap();
    assert!(program.run(&[cropped.as_slice()], limit(90_000)).is_err());
    let result = program
        .run(&[cropped.as_slice()], limit(1024 * 1024))
        .unwrap();
    let AudioTensorData::Fp32(actual) = &result[0].data else {
        panic!("waveform dtype")
    };
    assert_eq!(actual.len(), 9120);
    let reference = expected("celt-2", 2);
    for (a, e) in actual.iter().zip(&reference[2400..]) {
        assert!((a - e).abs() <= 1.0 / 32768.0);
    }
    let AudioTensorData::Int64(count) = &result[1].data else {
        panic!("count dtype")
    };
    assert_eq!(count, &[9120]);
}

#[test]
fn actual_mp4_selected_legacy_aac_ignores_unused_opus_presentation_restrictions() {
    let baseline = decode_audio(&bytes("legacy-aac-only.m4a"), limit(1024 * 1024)).unwrap();
    let mixed = bytes("legacy-aac-first.mp4");
    let unsupported_edits = support::rewrite(&mixed, b"elst", |p| {
        p[16..18].copy_from_slice(&2_i16.to_be_bytes())
    });
    for source in [mixed, unsupported_edits] {
        let actual = decode_audio(&source, limit(1024 * 1024)).unwrap();
        assert_eq!(actual.sample_rate, baseline.sample_rate);
        assert_eq!(
            actual.samples, baseline.samples,
            "unused Opus timeline cannot select/poison the AAC default"
        );
    }
}

#[test]
fn actual_mp4_independent_encoded_quota_rejects_before_read_and_valid_policy_recovers() {
    let source = bytes("celt-2.mp4");
    let limits = AudioDecodeLimits {
        max_decoded_bytes: NonZeroUsize::new(1024 * 1024).unwrap(),
        mp4_packet_staging: onnx_genai_preprocess::audio::Mp4PacketStagingLimit::new(
            NonZeroUsize::new(1).unwrap(),
        ),
    };
    let error = decode_audio(&source, limits).unwrap_err().to_string();
    assert!(
        error.contains("packet_staging_bytes=1") && error.contains("allocation has not started"),
        "{error}"
    );
    check(&source, &expected("celt-2", 2));
}

#[test]
fn actual_mp4_finite_edits_order_repeat_and_silence_have_independent_pcm() {
    for (name, channels) in [("celt-2", 2), ("mapping1-6", 6), ("silk-1", 1)] {
        let source = bytes(&format!("{name}.mp4"));
        let reference = expected(name, channels);
        // Both clocks are 48000 Hz in these independent authored fixtures.
        // SILK's original media cut is 312; CELT/surround use 120.
        let origin = if name == "silk-1" { 312 } else { 120 };
        let changed = support::edits(
            &source,
            &[
                (-1, 480),
                (origin + 2400, 1920),
                (origin, 960),
                (-1, 240),
                (origin + 2400, 1920),
            ],
        );
        let mut oracle = vec![0.0; 480];
        oracle.extend_from_slice(&reference[2400..4320]);
        oracle.extend_from_slice(&reference[..960]);
        oracle.resize(oracle.len() + 240, 0.0);
        oracle.extend_from_slice(&reference[2400..4320]);
        check(&changed, &oracle);
        check(&support::edit_v1(&changed), &oracle);
        check(&support::double_media_clock(&changed), &oracle);
        check(&support::finite_movie_milliseconds(&changed), &oracle);
        check(
            &support::finite_movie_milliseconds(&support::double_media_clock(&changed)),
            &oracle,
        );
        check(&support::edits(&source, &[(-1, 1200)]), &vec![0.0; 1200]);
        // Adjacent source cuts within the same packet cannot be reduced to
        // one contiguous trim, and the output order is intentionally reversed.
        let changed = support::edits(&source, &[(origin + 480, 240), (origin, 240)]);
        let mut oracle = reference[480..720].to_vec();
        oracle.extend_from_slice(&reference[..240]);
        check(&changed, &oracle);
    }
}

#[test]
fn actual_mp4_finite_edit_output_expansion_is_admitted_and_retryable() {
    let source = bytes("celt-2.mp4");
    // Raw media passes this limit, but repeated output cannot fit alongside
    // the owned raw-media backing. Refusal must precede output allocation.
    let rows = vec![(120, 11520); 16];
    let changed = support::edits(&source, &rows);
    let error = decode_audio(&changed, limit(150_000))
        .unwrap_err()
        .to_string();
    assert!(error.contains("timeline PCM peak"), "{error}");
    let reference = expected("celt-2", 2).repeat(16);
    check(&changed, &reference);
    let over = support::edits(&source, &vec![(-1, 1); 4097]);
    let error = decode_audio(&over, limit(1024 * 1024))
        .unwrap_err()
        .to_string();
    assert!(error.contains("4096-entry"), "{error}");
    check(&source, &expected("celt-2", 2));
}

#[test]
fn actual_mp4_finite_edit_metadata_boundary_and_late_entry_errors_are_exact() {
    let source = bytes("celt-2.mp4");
    let boundary = support::edits(&source, &[(-1, 1); 4096]);
    check(&boundary, &[0.0; 4096]);
    let valid = support::edits(&source, &[(120, 960), (-1, 480)]);
    for (changed, why) in [
        (support::edits(&source, &[(120, 960), (-2, 480)]), "edit 1"),
        (
            support::edits(&source, &[(120, 960), (20000, 480)]),
            "edit 1 exceeds",
        ),
        (support::edits(&source, &[(120, 960), (-1, 0)]), "edit 1"),
        (
            support::rewrite(&valid, b"elst", |p| {
                p[30..32].copy_from_slice(&1_i16.to_be_bytes())
            }),
            "edit 1",
        ),
        (
            support::rewrite(&support::edit_v1(&valid), b"elst", |p| {
                p[28..36].copy_from_slice(&u64::MAX.to_be_bytes())
            }),
            "duration overflows",
        ),
    ] {
        let error = decode_audio(&changed, limit(1024 * 1024))
            .unwrap_err()
            .to_string();
        assert!(error.contains(why), "expected {why}: {error}");
        let mut oracle = expected("celt-2", 2)[..960].to_vec();
        oracle.resize(1440, 0.0);
        check(&valid, &oracle);
    }
}
