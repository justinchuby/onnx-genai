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
        (support::edit(&source, -2, 240), "invalid media_time"),
        (support::edit(&source, 120, 1000000), "exceeds"),
        (
            support::rewrite(&source, b"elst", |p| {
                p[16..18].copy_from_slice(&2_i16.to_be_bytes())
            }),
            "exceeds complete media",
        ),
        (
            support::rewrite(&source, b"mvhd", |p| {
                p[12..16].copy_from_slice(&1001_u32.to_be_bytes())
            }),
            "exceeds complete media",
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
        (
            support::edits(&source, &[(-1, 0), (-1, 0)]),
            "multiple implicit",
        ),
        (
            support::rewrite(&valid, b"elst", |p| {
                p[24..28].copy_from_slice(&20000_i32.to_be_bytes())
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

// Oracle addresses the archived independent libopus PCM, not candidate output.
fn interpolate(reference: &[f32], numerator: i64, denominator: i64) -> f32 {
    assert!(numerator >= 0 && denominator > 0);
    let i = (numerator / denominator) as usize;
    let fraction = (numerator % denominator) as f32 / denominator as f32;
    let a = reference[i];
    if fraction == 0.0 {
        a
    } else {
        a + (reference[i + 1] - a) * fraction
    }
}
fn independent_timeline_oracle(name: &str, reference: &[f32]) -> Vec<f32> {
    let data: serde_json::Value =
        serde_json::from_slice(&bytes("edit-timeline-oracles.json")).unwrap();
    data["cases"][name]["positions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|point| {
            if point.is_null() {
                0.0
            } else {
                interpolate(
                    reference,
                    point[0].as_i64().unwrap(),
                    point[1].as_i64().unwrap(),
                )
            }
        })
        .collect()
}
#[test]
fn actual_mp4_affine_rates_dwell_reverse_and_fractional_media_have_independent_pcm() {
    for (name, channels, origin) in [
        ("celt-2", 2, 120),
        ("mapping1-6", 6, 120),
        ("silk-1", 1, 312),
    ] {
        let source = bytes(&format!("{name}.mp4"));
        let reference = expected(name, channels);
        for (rate, count) in [
            (2 * 65536, 960),
            (32768, 1920),
            (98304, 640),
            (65537, 1280),
            (0, 97),
            (-65536, 240),
            (-32768, 240),
        ] {
            let start = if rate < 0 { 479 } else { 0 };
            let changed =
                support::affine_edits(&source, &[(origin + start, count, rate)], 48000, count);
            let oracle: Vec<_> = (0..count)
                .map(|n| {
                    interpolate(
                        &reference,
                        i64::from(start) * 65536 + i64::from(n) * i64::from(rate),
                        65536,
                    )
                })
                .collect();
            check(&changed, &oracle);
        }
        // Half a decoded sample source phase comes from actual media timescale.
        let doubled = support::double_media_clock(&source);
        let changed = support::affine_edits(&doubled, &[(2 * origin + 1, 240, 0)], 48000, 240);
        check(&changed, &vec![interpolate(&reference, 1, 2); 240]);
    }
}
#[test]
fn actual_mp4_fractional_movie_grid_keeps_global_phase_across_many_edits() {
    let source = bytes("celt-2.mp4");
    let reference = expected("celt-2", 2);
    // One movie tick is 48000/1001 samples. Independently generated Python
    // Fraction positions pin the global grid before candidate Rust execution.
    let rows: Vec<_> = (0..30)
        .map(|i| (120 + i * 240, 1, if i % 2 == 0 { 98304 } else { 32768 }))
        .collect();
    let changed = support::affine_edits(&source, &rows, 1001, 30);
    let oracle = independent_timeline_oracle("fractional_movie_grid", &reference);
    check(&changed, &oracle);
}
#[test]
fn actual_mp4_implicit_duration_dwell_and_trailing_empty_are_rendered_and_retryable() {
    let source = bytes("celt-2.mp4");
    let reference = expected("celt-2", 2);
    // The independent reference excludes codec priming and final raw padding.
    // Implicit duration follows stts valid media, never raw packet TOC totals.
    for rate in [65536, 131072] {
        let changed = support::affine_edits(&source, &[(120, 0, rate)], 48000, 0);
        let oracle: Vec<_> = (0..reference.len() * 65536 / rate as usize)
            .map(|n| interpolate(&reference, n as i64 * i64::from(rate), 65536))
            .collect();
        check(&changed, &oracle);
    }
    let dwell = support::affine_edits(&source, &[(243, 0, 0)], 48000, 321);
    check(&dwell, &vec![reference[123]; 321]);
    let trailing = support::affine_edits(&source, &[(120, 240, 65536)], 48000, 480);
    let mut oracle = reference[..240].to_vec();
    oracle.resize(480, 0.0);
    check(&trailing, &oracle);
    let expand = support::affine_edits(&source, &[(120, 100000, 0)], 48000, 100000);
    assert!(
        decode_audio(&expand, limit(150000))
            .unwrap_err()
            .to_string()
            .contains("timeline PCM peak")
    );
    check(&dwell, &vec![reference[123]; 321]);
}

#[test]
fn actual_mp4_backward_physical_chunks_preserve_logical_decoder_history_and_retry() {
    for (name, channels) in [("celt-2", 2), ("mapping1-6", 6), ("silk-1", 1)] {
        let original = bytes(&format!("{name}.mp4"));
        let changed = support::reverse_physical_chunks(&original);
        check(&changed, &expected(name, channels));
        let mut limits = limit(1024 * 1024);
        limits.mp4_packet_staging =
            onnx_genai_preprocess::audio::Mp4PacketStagingLimit::new(NonZeroUsize::new(1).unwrap());
        assert!(
            decode_audio(&changed, limits)
                .unwrap_err()
                .to_string()
                .contains("allocation has not started")
        );
        check(&changed, &expected(name, channels));
    }
}
#[test]
fn actual_mp4_missing_and_empty_edit_lists_imply_complete_media_including_priming() {
    let source = bytes("celt-2.mp4");
    let reference = expected("celt-2", 2);
    let raw = pcm("celt-2.raw-reference.f32")
        .chunks_exact(2)
        .map(|frame| ((f64::from(frame[0]) + f64::from(frame[1])) / 2.0) as f32)
        .collect::<Vec<_>>();
    for changed in [
        support::rewrite(&source, b"edts", Vec::clear),
        support::edits(&source, &[]),
    ] {
        check(&changed, &raw[..120 + reference.len()]);
    }
}
#[test]
fn actual_mp4_zero_composition_offsets_are_equivalent_and_inconsistent_tables_retry() {
    let source = bytes("celt-2.mp4");
    let with_ctts = |version: u8, offset: u32, count: u32| {
        support::rewrite(&source, b"stbl", |p| {
            p.extend(24_u32.to_be_bytes());
            p.extend(b"ctts");
            p.extend([version, 0, 0, 0]);
            p.extend(1_u32.to_be_bytes());
            p.extend(count.to_be_bytes());
            p.extend(offset.to_be_bytes());
        })
    };
    for version in [0, 1] {
        check(&with_ctts(version, 0, 13), &expected("celt-2", 2));
    }
    assert!(
        decode_audio(&with_ctts(0, 0, 12), limit(1024 * 1024))
            .unwrap_err()
            .to_string()
            .contains("sample count")
    );
    check(&source, &expected("celt-2", 2));
}
#[test]
fn actual_mp4_fractional_final_valid_clock_keeps_exact_global_sample_grid() {
    let source = support::double_media_clock(&bytes("celt-2.mp4"));
    // Extend the final valid duration by half a decoded frame while keeping
    // all preceding packet timestamps and raw TOC durations unchanged.
    let changed = support::rewrite(&source, b"stts", |p| {
        let n = u32::from_be_bytes(p[4..8].try_into().unwrap()) as usize;
        let offset = 12 + (n - 1) * 8;
        let duration = u32::from_be_bytes(p[offset..offset + 4].try_into().unwrap());
        p[offset..offset + 4].copy_from_slice(&(duration + 1).to_be_bytes());
    });
    let changed = support::affine_edits(&changed, &[(240, 0, 65536)], 48000, 0);
    let reference = expected("celt-2", 2);
    let raw = pcm("celt-2.raw-reference.f32")
        .chunks_exact(2)
        .map(|frame| ((f64::from(frame[0]) + f64::from(frame[1])) / 2.0) as f32)
        .collect::<Vec<_>>();
    check(&changed, &raw[120..120 + reference.len() + 1]);
}

#[test]
fn actual_mp4_finite_repeated_edit_list_preserves_fractional_phase_without_rounding() {
    let source = bytes("celt-2.mp4");
    let reference = expected("celt-2", 2);
    let repeated = support::affine_edits(&source, &[(120, 42, 98304), (-1, 1, 65536)], 1001, 139);
    let repeated = support::rewrite(&repeated, b"elst", |p| p[3] = 1);
    let oracle = independent_timeline_oracle("finite_repeat", &reference);
    check(&repeated, &oracle);
    let bad = support::rewrite(&repeated, b"elst", |p| p[3] = 2);
    assert!(
        decode_audio(&bad, limit(1024 * 1024))
            .unwrap_err()
            .to_string()
            .contains("reserved edit-list flags")
    );
    check(&repeated, &oracle);
}

#[test]
fn actual_mp4_sampling_endpoints_touch_zero_and_exclude_only_real_out_of_range_points() {
    let source = support::first_packet_media(&bytes("celt-2.mp4"), 480);
    let raw = pcm("celt-2.raw-reference.f32")
        .chunks_exact(2)
        .map(|v| ((f64::from(v[0]) + f64::from(v[1])) / 2.0) as f32)
        .collect::<Vec<_>>();
    let valid = support::affine_edits(&source, &[(479, 480, -65536)], 48000, 480);
    check(&valid, &independent_timeline_oracle("reverse_zero", &raw));
    let implicit = support::affine_edits(&source, &[(479, 0, -65536)], 48000, 0);
    check(
        &implicit,
        &independent_timeline_oracle("reverse_zero", &raw),
    );
    let slower = support::affine_edits(&source, &[(479, 0, -32768)], 48000, 0);
    let expected: Vec<_> = (0..959).map(|n| interpolate(&raw, 958 - n, 2)).collect();
    check(&slower, &expected);
    let bad = support::affine_edits(&source, &[(479, 481, -65536)], 48000, 481);
    assert!(
        decode_audio(&bad, limit(1024 * 1024))
            .unwrap_err()
            .to_string()
            .contains("actual global-grid sample")
    );
    check(&valid, &independent_timeline_oracle("reverse_zero", &raw));
    // The same point rule applies forward: the unsampled endpoint may exceed
    // media, but every returned sample must remain strictly inside valid time.
    let source = support::first_packet_media(&source, 479);
    let valid = support::affine_edits(&source, &[(0, 639, 196608)], 192000, 639);
    check(
        &valid,
        &independent_timeline_oracle("forward_unsampled_endpoint", &raw),
    );
    let bad = support::affine_edits(&source, &[(0, 641, 196608)], 192000, 641);
    assert!(
        decode_audio(&bad, limit(1024 * 1024))
            .unwrap_err()
            .to_string()
            .contains("actual global-grid sample")
    );
}
#[test]
fn actual_mp4_repeated_fractional_phases_validate_later_cycles_and_retry() {
    let source = support::first_packet_media(&bytes("celt-2.mp4"), 2);
    let raw = pcm("celt-2.raw-reference.f32")
        .chunks_exact(2)
        .map(|v| ((f64::from(v[0]) + f64::from(v[1])) / 2.0) as f32)
        .collect::<Vec<_>>();
    let repeated = |end| {
        support::rewrite(
            &support::affine_edits(&source, &[(1, 7, -65536)], 240000, end),
            b"elst",
            |p| p[3] = 1,
        )
    };
    // Python Fraction oracle: phases0,1,3/5,1/5 then6/5; source=1-phase.
    let expected = independent_timeline_oracle("repeat_phase_prefix", &raw);
    check(&repeated(20), &expected);
    let error = decode_audio(&repeated(35), limit(1024 * 1024))
        .unwrap_err()
        .to_string();
    assert!(error.contains("actual global-grid sample"), "{error}");
    check(&repeated(20), &expected);
}

fn composition_oracle(name: &str) -> Vec<f32> {
    let raw: Vec<_> = pcm("celt-2.raw-reference.f32")
        .chunks_exact(2)
        .map(|f| ((f64::from(f[0]) + f64::from(f[1])) / 2.0) as f32)
        .collect();
    let json: serde_json::Value =
        serde_json::from_slice(&bytes("composition-oracles.json")).unwrap();
    json["cases"][name]["positions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            if p.is_null() {
                return 0.0;
            }
            let n = p[0].as_i64().unwrap();
            let d = p[1].as_i64().unwrap();
            let last = p[2].as_u64().unwrap() as usize;
            let index = (n / d) as usize;
            let fraction = (n % d) as f32 / d as f32;
            raw[index] + (raw[(index + 1).min(last)] - raw[index]) * fraction
        })
        .collect()
}
#[test]
fn actual_mp4_signed_composition_reorders_presentation_without_reordering_opus_decode() {
    let original = bytes("celt-2.mp4");
    let cases = [
        ("positive_gap", 0, vec![(13, 120)], 11760),
        ("negative_clip", 1, vec![(13, -120)], 11520),
        ("reordered", 1, vec![(1, 960), (1, -960), (11, 0)], 11640),
    ];
    for (name, version, runs, horizon) in cases {
        let edited = support::edit(&original, 0, horizon);
        let source = support::composition(&edited, version, &runs);
        let oracle = composition_oracle(name);
        check(&source, &oracle);
        // Physical storage order is independent of decode/composition order.
        check(&support::reverse_physical_chunks(&source), &oracle);
    }
    let edited = support::affine_edits(&original, &[(0, 1280, 98304)], 48000, 1280);
    let source = support::composition(&edited, 1, &[(1, 960), (1, -960), (11, 0)]);
    check(&source, &composition_oracle("reordered_rate"));
}
#[test]
fn actual_mp4_fractional_composition_gap_keeps_exact_clock_and_valid_tail() {
    let doubled = support::double_media_clock(&bytes("celt-2.mp4"));
    let edited = support::edit(&doubled, 0, 11641);
    let source = support::composition(&edited, 0, &[(13, 1)]);
    check(&source, &composition_oracle("fractional_gap"));
    let expanded = support::affine_edits(&source, &[(1, 100000, 0)], 48000, 100000);
    let error = decode_audio(&expanded, limit(150_000))
        .unwrap_err()
        .to_string();
    assert!(error.contains("timeline PCM peak"), "{error}");
    check(&source, &composition_oracle("fractional_gap"));
}
#[test]
fn actual_mp4_ambiguous_composition_and_metadata_mismatch_reject_before_retry() {
    let original = support::edit(&bytes("celt-2.mp4"), 0, 11640);
    let valid = support::composition(&original, 1, &[(1, 960), (1, -960), (11, 0)]);
    let excessive: Vec<_> = std::iter::once((13, 0))
        .chain(std::iter::repeat_n((0, 0), 4096))
        .collect();
    for (source, diagnostic) in [
        (
            support::composition(&valid, 1, &[(13, 0)]),
            "duplicate ctts",
        ),
        (
            support::composition(&original, 1, &[(1, 0), (1, -480), (11, 0)]),
            "overlap",
        ),
        (
            support::rewrite(
                &support::composition(&original, 0, &[(13, 120)]),
                b"mdhd",
                |p| p[16..20].copy_from_slice(&u32::MAX.to_be_bytes()),
            ),
            "mdhd duration is unknown",
        ),
        (
            support::composition(&original, 1, &[(12, 0)]),
            "sample count",
        ),
        (support::composition(&original, 0, &excessive), "4096-run"),
    ] {
        let error = decode_audio(&source, limit(1024 * 1024))
            .unwrap_err()
            .to_string();
        assert!(error.contains(diagnostic), "{diagnostic}: {error}");
        check(&valid, &composition_oracle("reordered"));
    }
}

#[test]
fn actual_mp4_composition_duration_is_not_absolute_end_default_and_explicit_edits_differ() {
    let original = bytes("celt-2.mp4");
    let empty = support::rewrite(&support::edit(&original, 0, 11640), b"elst", |p| {
        p.clear();
        p.extend([0u8; 8]);
    });
    check(
        &support::composition(&empty, 0, &[(13, 120)]),
        &composition_oracle("positive_default"),
    );
    check(
        &support::composition(&empty, 1, &[(13, -120)]),
        &composition_oracle("negative_default"),
    );
    // Nonzero composition origin + explicit edit removes actual priming once;
    // neither mdhd nor decoder delay is shifted to manufacture this result.
    let explicit = support::composition(&support::edit(&original, 240, 11520), 0, &[(13, 120)]);
    check(&explicit, &expected("celt-2", 2));
    // Version0 high-bit offsets are unsigned, not version1 negative offsets.
    let short = support::first_packet_media(&original, 480);
    let explicit = support::edit_v1(&support::edit(&short, 0, 480));
    let explicit = support::rewrite(&explicit, b"elst", |p| {
        p[16..24].copy_from_slice(&i64::from(u32::MAX).to_be_bytes())
    });
    let unsigned = support::composition(&explicit, 0, &[(1, i64::from(u32::MAX))]);
    let raw: Vec<_> = pcm("celt-2.raw-reference.f32")
        .chunks_exact(2)
        .take(480)
        .map(|f| ((f64::from(f[0]) + f64::from(f[1])) / 2.0) as f32)
        .collect();
    check(&unsigned, &raw);
}

#[test]
fn actual_mp4_reference_only_composition_packets_still_prime_the_opus_decoder() {
    let original = bytes("celt-2.mp4");
    let source = support::composition(
        &support::edit(&original, 960, 10680),
        1,
        &[(1, i64::from(i32::MIN)), (12, 0)],
    );
    let raw: Vec<_> = pcm("celt-2.raw-reference.f32")
        .chunks_exact(2)
        .skip(960)
        .take(10680)
        .map(|f| ((f64::from(f[0]) + f64::from(f[1])) / 2.0) as f32)
        .collect();
    check(&source, &raw);
}

#[test]
fn actual_mp4_fractional_composition_boundary_holds_non_equal_span_tail_and_gap() {
    let raw: Vec<_> = pcm("celt-2.raw-reference.f32")
        .chunks_exact(2)
        .map(|f| ((f64::from(f[0]) + f64::from(f[1])) / 2.0) as f32)
        .collect();
    assert!(
        (raw[1919] - raw[0]).abs() > 0.05,
        "independent decoded endpoints must discriminate cross-span interpolation"
    );
    assert!(
        raw[959].abs() > 0.05,
        "independent tail must discriminate interpolation into gap silence"
    );
    let original = bytes("celt-2.mp4");
    let doubled = support::double_media_clock(&original);
    let reordered = support::composition(
        &support::edit(&doubled, 0, 11641),
        1,
        &[(1, 1921), (1, -1919), (11, 1)],
    );
    let oracle = composition_oracle("fractional_reordered_boundary");
    // At CTS960, raw position1919.5 precedes a disconnected next span.
    // Hold1919; do not blend its nonzero value with next span raw0.
    assert_eq!(oracle[960], raw[1919]);
    check(&reordered, &oracle);
    let gap = support::composition(
        &support::affine_edits(&original, &[(0, 2048, 32768)], 48000, 2048),
        0,
        &[(1, 0), (12, 1)],
    );
    let oracle = composition_oracle("fractional_gap_boundary");
    assert_eq!(oracle[1919], raw[959]);
    assert_eq!(&oracle[1920..1922], &[0.0, 0.0]);
    check(&gap, &oracle);
}

#[test]
fn actual_mp4_negative_only_composition_overlap_keeps_complete_opus_decoder_history() {
    let original = support::edit(&bytes("celt-2.mp4"), 0, 11640);
    // Packet 0 and packet 1 overlap only on [-1920,-960). Their coded bytes
    // are still decoded in order before the visible packet at decode tick1920.
    let source = support::composition(&original, 1, &[(1, -1920), (1, -2880), (11, 0)]);
    let mut expected: Vec<f32> = pcm("celt-2.raw-reference.f32")
        .chunks_exact(2)
        .take(11640)
        .map(|f| ((f64::from(f[0]) + f64::from(f[1])) / 2.0) as f32)
        .collect();
    expected[..1920].fill(0.0);
    check(&source, &expected);
    check(&support::reverse_physical_chunks(&source), &expected);
    for runs in [
        [(1, -480), (1, -960), (11, 0)],
        [(1, 0), (1, -480), (11, 0)],
    ] {
        let invalid = support::composition(&original, 1, &runs);
        let error = decode_audio(&invalid, limit(1024 * 1024))
            .unwrap_err()
            .to_string();
        assert!(error.contains("overlap"), "{error}");
        check(&source, &expected);
    }
}
