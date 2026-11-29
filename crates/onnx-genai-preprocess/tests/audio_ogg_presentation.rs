//! Independent libopus PCM verifies both reader timing and the actual Opus decoder.
use onnx_genai_preprocess::audio::{AudioDecodeLimits, decode_audio};
use std::{num::NonZeroUsize, path::PathBuf};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../onnx-genai-symphonia-ogg/tests/fixtures")
}
fn limit(bytes: usize) -> AudioDecodeLimits {
    AudioDecodeLimits {
        mp4_packet_staging: onnx_genai_preprocess::audio::Mp4PacketStagingLimit::APPLICATION_POLICY,
        max_decoded_bytes: NonZeroUsize::new(bytes).unwrap(),
    }
}

#[test]
fn actual_coded_code3_32_through_48_frames_decode_to_independent_pcm() {
    for (name, frames) in [("code3-32", 3840), ("code3-40", 4800), ("code3-48", 5760)] {
        check_pcm(name, frames);
    }
}

#[test]
fn nonzero_and_cropped_ogg_origins_skip_and_trim_pcm_once_without_silence() {
    // Nonzero clocks do not prepend 48000/51840 silent samples. The cropped
    // stream's 2500-frame pre-skip crosses its first 1920-frame packet.
    for (name, frames) in [
        ("nonzero-origin", 7083),
        ("nonzero-single-eos", 1340),
        ("cropped", 3243),
    ] {
        check_pcm(name, frames);
    }
}

fn check_pcm(name: &str, frames: usize) {
    let bytes = std::fs::read(fixtures().join(format!("{name}.ogg"))).unwrap();
    let expected = std::fs::read(fixtures().join(format!("{name}.reference.f32")))
        .unwrap()
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect::<Vec<_>>();
    let actual = decode_audio(&bytes, limit(1024 * 1024)).unwrap();
    assert_eq!(actual.sample_rate, 48000);
    assert_eq!(actual.samples.len(), frames, "{name}");
    assert_eq!(expected.len(), frames);
    let max_error = actual
        .samples
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_error <= 1.0 / 32768.0,
        "{name}: max independent libopus error {max_error}"
    );
    assert!(
        actual.samples.iter().any(|sample| sample.abs() > 0.01),
        "real encoded tone must not be silently dropped"
    );
}

#[test]
fn long_code3_packets_still_admit_the_real_maximum_codec_pcm_buffer_before_decode() {
    let bytes = std::fs::read(fixtures().join("code3-48.ogg")).unwrap();
    let error = decode_audio(&bytes, limit(5760 * 4 - 1))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("requires 23040 bytes") && error.contains("max_decoded_bytes=23039"),
        "{error}"
    );
    check_pcm("code3-48", 5760);
}
