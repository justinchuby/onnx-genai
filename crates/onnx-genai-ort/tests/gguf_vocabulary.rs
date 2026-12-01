use onnx_genai_metadata::TokenizerArtifactFormat;
use onnx_genai_ort::{TokenizationOptions, TokenizerAsset};

const FIXTURE: &[u8] = include_bytes!("fixtures/byte-bpe.gguf");
fn asset(bytes: &[u8]) -> (tempfile::TempDir, TokenizerAsset) {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("declared-vocabulary.data");
    std::fs::write(&path, bytes).unwrap();
    (
        root,
        TokenizerAsset {
            path,
            format: TokenizerArtifactFormat::GgufVocabulary,
        },
    )
}

/// IDs were produced by the official b12887 llama-tokenize binary, with
/// --no-bos --no-escape --ids on the exact checked-in synthetic GGUF bytes.
#[test]
fn gguf_byte_bpe_matches_actual_llama_ids_and_complete_text() {
    let (_root, source) = asset(FIXTURE);
    let tokenizer = source.load().unwrap();
    for (text, expected) in [
        ("hello world", vec![259, 32, 119, 111, 114, 108, 100]),
        (
            "hé🙂\n  12345",
            vec![
                104, 195, 169, 240, 159, 153, 130, 10, 32, 32, 49, 50, 51, 52, 53,
            ],
        ),
        ("<bos>hello<eos>", vec![260, 259, 261]),
    ] {
        let ids = tokenizer
            .encode_with_options(
                text,
                TokenizationOptions {
                    add_special: false,
                    parse_special: true,
                },
            )
            .unwrap();
        assert_eq!(ids, expected, "{text:?}");
        assert_eq!(tokenizer.decode_with_special_tokens(&ids).unwrap(), text);
    }
    assert_eq!(tokenizer.decode(&[260, 259, 261]).unwrap(), "hello");
}

#[test]
fn gguf_raw_vocabulary_outlives_container_and_respects_special_policy() {
    let (root, source) = asset(FIXTURE);
    let tokenizer = source.load().unwrap();
    let clone = tokenizer.clone();
    drop(root);
    let ids = clone
        .encode_with_options(
            "<bos>hello<eos>",
            TokenizationOptions {
                add_special: false,
                parse_special: false,
            },
        )
        .unwrap();
    assert_eq!(ids, [60, 98, 111, 115, 62, 259, 60, 101, 111, 115, 62]);
    assert_eq!(
        clone.decode_with_special_tokens(&ids).unwrap(),
        "<bos>hello<eos>"
    );
    assert!(clone.canonical_serialized_bytes() > 0);
    assert_eq!(
        clone.contiguous_token_id_prefix_len(),
        tokenizer.contiguous_token_id_prefix_len()
    );
}

#[test]
fn gguf_raw_vocabulary_unknown_algorithm_and_missing_merges_are_actionable() {
    for (from, to, expected) in [
        ("gpt2", "bert", "tokenizer.ggml.model"),
        (
            "tokenizer.ggml.merges",
            "tokenizer.ggml.Merges",
            "tokenizer.ggml.merges",
        ),
        ("gpt-2", "other", "tokenizer.ggml.pre"),
    ] {
        let mut bytes = FIXTURE.to_vec();
        let at = bytes
            .windows(from.len())
            .position(|w| w == from.as_bytes())
            .unwrap();
        assert_eq!(from.len(), to.len());
        bytes[at..at + from.len()].copy_from_slice(to.as_bytes());
        let (_root, source) = asset(&bytes);
        let error = source
            .load()
            .err()
            .expect("invalid raw vocabulary must fail")
            .to_string();
        // The outer asset context retains the underlying actionable cause.
        assert!(
            error.contains("tokenizer") && error.contains(expected),
            "{error}"
        );
    }
}

#[test]
fn gguf_byte_bpe_profile_default_cleanup_is_not_a_model_name_guess() {
    for (profile, expected) in [
        ("gpt-2", "hello?"),
        ("llama3", "hello?"),
        ("qwen2", "hello ?"),
    ] {
        let mut bytes = FIXTURE.to_vec();
        let key = b"tokenizer.ggml.clean_spaces";
        let at = bytes.windows(key.len()).position(|w| w == key).unwrap();
        bytes[at + "tokenizer.ggml.".len()] = b'C';
        let at = bytes.windows(5).position(|w| w == b"gpt-2").unwrap();
        assert_eq!(&bytes[at - 8..at], &5u64.to_le_bytes());
        bytes.splice(
            at - 8..at + 5,
            (profile.len() as u64)
                .to_le_bytes()
                .into_iter()
                .chain(profile.bytes()),
        );
        let (_root, source) = asset(&bytes);
        let tokenizer = source.load().unwrap();
        assert_eq!(
            tokenizer.decode(&[259, 32, 63]).unwrap(),
            expected,
            "{profile}"
        );
    }
}

#[test]
fn gguf_profiles_match_all_twenty_four_actual_llama_reference_cases() {
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/byte-bpe-profiles.json")).unwrap();
    let cases = cases.as_array().unwrap();
    assert_eq!(cases.len(), 24);
    for (profile, fixture) in [
        (
            "gpt-2",
            include_bytes!("fixtures/byte-bpe-gpt-2.gguf").as_slice(),
        ),
        (
            "default",
            include_bytes!("fixtures/byte-bpe-default.gguf").as_slice(),
        ),
        (
            "llama3",
            include_bytes!("fixtures/byte-bpe-llama3.gguf").as_slice(),
        ),
        (
            "qwen2",
            include_bytes!("fixtures/byte-bpe-qwen2.gguf").as_slice(),
        ),
    ] {
        let (_root, source) = asset(fixture);
        let tokenizer = source.load().unwrap();
        let mut count = 0;
        for case in cases.iter().filter(|case| case["profile"] == profile) {
            count += 1;
            let text = case["text"].as_str().unwrap();
            let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let ids = tokenizer
                .encode_with_options(
                    text,
                    TokenizationOptions {
                        add_special: false,
                        parse_special: true,
                    },
                )
                .unwrap();
            assert_eq!(ids, expected, "{profile}: {text:?}");
            assert_eq!(tokenizer.decode_with_special_tokens(&ids).unwrap(), text);
        }
        assert_eq!(count, 6);
    }
}
