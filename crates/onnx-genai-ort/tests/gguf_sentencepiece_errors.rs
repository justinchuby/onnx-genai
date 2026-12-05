use onnx_genai_metadata::TokenizerArtifactFormat;
use onnx_genai_model_io::TokenizerAsset;

const FIXTURE: &[u8] = include_bytes!("fixtures/spm-edge-true-first-false.gguf");

fn value_offset(bytes: &[u8], key: &str) -> usize {
    let positions: Vec<_> = bytes
        .windows(key.len())
        .enumerate()
        .filter_map(|(offset, value)| (value == key.as_bytes()).then_some(offset))
        .collect();
    assert_eq!(positions.len(), 1, "fixture must have one {key} entry");
    // GGUF metadata stores a u32 value type immediately after the key.
    positions[0] + key.len() + size_of::<u32>()
}

fn load_error(bytes: &[u8]) -> String {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("vocabulary.gguf");
    std::fs::write(&path, bytes).unwrap();
    let error = TokenizerAsset {
        path,
        format: TokenizerArtifactFormat::GgufVocabulary,
    }
    .load()
    .err()
    .expect("invalid declared metadata must fail");
    format!("{error:#}")
}

#[test]
fn sentencepiece_rejects_nonfinite_scores_with_the_metadata_key_and_repair() {
    for score in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bytes = FIXTURE.to_vec();
        let data = value_offset(&bytes, "tokenizer.ggml.scores") + 4 + 8;
        bytes[data..data + 4].copy_from_slice(&score.to_le_bytes());
        let error = load_error(&bytes);
        assert!(error.contains("tokenizer.ggml.scores"), "{error}");
        assert!(error.contains("nonfinite"), "{error}");
        assert!(error.contains("restore finite"), "{error}");
    }
}

#[test]
fn sentencepiece_rejects_invalid_token_kinds_and_noncanonical_byte_tokens() {
    for (kind, expected) in [(-1i32, "nonnegative integer codes"), (6, "canonical")] {
        let mut bytes = FIXTURE.to_vec();
        let data = value_offset(&bytes, "tokenizer.ggml.token_type") + 4 + 8;
        bytes[data..data + 4].copy_from_slice(&kind.to_le_bytes());
        let error = load_error(&bytes);
        assert!(error.contains(expected), "{error}");
        assert!(error.contains("restore"), "{error}");
        if kind == 6 {
            assert!(
                error.contains("BYTE") && error.contains("<0xNN>"),
                "{error}"
            );
        }
    }
}

#[test]
fn sentencepiece_rejects_out_of_range_boundary_ids_and_unknown_prefix_policy() {
    let mut bytes = FIXTURE.to_vec();
    let data = value_offset(&bytes, "tokenizer.ggml.bos_token_id");
    bytes[data..data + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    let error = load_error(&bytes);
    assert!(error.contains("tokenizer.ggml.bos_token_id"), "{error}");

    let mut bytes = FIXTURE.to_vec();
    let data = value_offset(&bytes, "tokenizer.ggml.metaspace.prepend_scheme");
    assert_eq!(&bytes[data..data + 8], &5u64.to_le_bytes());
    bytes[data + 8..data + 13].copy_from_slice(b"other");
    let error = load_error(&bytes);
    assert!(
        error.contains("tokenizer.ggml.metaspace.prepend_scheme"),
        "{error}"
    );
    assert!(error.contains("always/first/never"), "{error}");
}
