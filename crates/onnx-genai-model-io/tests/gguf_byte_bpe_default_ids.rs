use onnx_genai_model_io::{
    SpecialTokenVisibility, TokenEventPiece, TokenizationOptions, Tokenizer, TokenizerAsset,
};

#[test]
fn declared_byte_bpe_missing_boundary_ids_follow_actual_algorithm_defaults() {
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/byte-bpe-default-ids-reference.json")).unwrap();
    assert_eq!(reference["fixtures"].as_array().unwrap().len(), 24);
    let (mut attrs, mut encodes, mut decodes) = (0, 0, 0);
    for fixture in reference["fixtures"].as_array().unwrap() {
        let name = fixture["name"].as_str().unwrap();
        let bytes = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(name),
        )
        .unwrap();
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("declared.data");
        std::fs::write(&path, bytes).unwrap();
        let mut tokenizer = TokenizerAsset {
            path,
            format: onnx_genai_metadata::TokenizerArtifactFormat::GgufVocabulary,
        }
        .load()
        .unwrap();
        drop(root);
        // Name-derived upstream reference groups must be supplied explicitly;
        // the loader never branches on a model name to manufacture rules.
        if fixture["explicit_whitespace_rules"] == true {
            let mut program = serde_json::to_value(tokenizer.inner()).unwrap();
            for token in program["added_tokens"].as_array_mut().unwrap() {
                let actual = reference["attributes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|v| v["fixture"] == name && v["id"] == token["id"])
                    .unwrap();
                let flags = actual["attrs"].as_u64().unwrap();
                token["lstrip"] = (flags & 128 != 0).into();
                token["rstrip"] = (flags & 256 != 0).into();
                token["strip_whitespace"] = "ascii".into();
            }
            tokenizer = Tokenizer::from_json_bytes(
                &serde_json::to_vec(&program).unwrap(),
                "explicit byte-BPE whitespace rules",
            )
            .unwrap();
        }
        let restored = Tokenizer::from_json_bytes(
            &serde_json::to_vec(tokenizer.inner()).unwrap(),
            "byte-BPE event/encoder roundtrip",
        )
        .unwrap();
        let codec = tokenizer
            .inner()
            .token_event_decode_contract()
            .expect("GGUF byte-BPE must retain its explicit event metadata");
        assert_eq!(
            codec.bos_token_id(),
            Some(fixture["expected_bos"].as_u64().unwrap() as u32)
        );
        assert_eq!(
            codec.eos_token_id(),
            Some(fixture["expected_eos"].as_u64().unwrap() as u32)
        );
        for expected in reference["attributes"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v["fixture"] == name)
        {
            let id = expected["id"].as_u64().unwrap() as u32;
            assert_eq!(
                codec.is_special(id).unwrap(),
                expected["attrs"].as_u64().unwrap() & 9 != 0,
                "{name} token {id}"
            );
            let TokenEventPiece::Visible(raw) =
                codec.piece(id, SpecialTokenVisibility::Preserve).unwrap()
            else {
                panic!("preserved event disappeared")
            };
            let hex: String = raw.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(
                hex,
                expected["preserve_piece_hex"].as_str().unwrap(),
                "{name} lexical {id}"
            );
            assert!(raw.len() <= codec.maximum_piece_bytes());
            attrs += 1;
        }
        for (index, case) in reference["encode"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v["fixture"] == name)
            .enumerate()
        {
            let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let options = TokenizationOptions {
                add_special: case["add_special"].as_bool().unwrap(),
                parse_special: case["parse_special"].as_bool().unwrap(),
            };
            assert_eq!(
                tokenizer
                    .encode_with_options(case["text"].as_str().unwrap(), options)
                    .unwrap(),
                expected,
                "{name}: {case}"
            );
            if index == 0 {
                assert_eq!(
                    restored
                        .encode_with_options(case["text"].as_str().unwrap(), options)
                        .unwrap(),
                    expected
                );
            }
            encodes += 1;
        }
        for (index, case) in reference["decode"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v["fixture"] == name)
            .enumerate()
        {
            let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let text = if case["preserve"] == true {
                tokenizer.decode_with_special_tokens(&ids)
            } else {
                tokenizer.decode(&ids)
            }
            .unwrap();
            assert_eq!(text, case["text"].as_str().unwrap(), "{name}: {case}");
            assert_eq!(
                tokenizer
                    .inner()
                    .decode(&ids, case["preserve"] != true)
                    .unwrap(),
                text
            );
            let visibility = if case["preserve"] == true {
                SpecialTokenVisibility::Preserve
            } else {
                SpecialTokenVisibility::Skip
            };
            let raw = codec.decode_bytes(&ids, visibility).unwrap();
            let hex: String = raw.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(
                hex,
                case["bytes_hex"].as_str().unwrap(),
                "raw {name}: {case}"
            );
            if index == 0 {
                assert_eq!(
                    restored
                        .inner()
                        .decode(&ids, case["preserve"] != true)
                        .unwrap(),
                    text
                );
            }
            decodes += 1;
        }
    }
    assert_eq!((attrs, encodes, decodes), (216, 2304, 384));
}

#[test]
fn explicit_invalid_byte_bpe_boundary_ids_do_not_use_algorithm_defaults() {
    for (key, fixture) in [
        (
            "tokenizer.ggml.bos_token_id",
            "default-ids-gpt-2-omit-eos-bos-True-eos-True.gguf",
        ),
        (
            "tokenizer.ggml.eos_token_id",
            "default-ids-gpt-2-omit-bos-bos-True-eos-True.gguf",
        ),
    ] {
        let mut bytes = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(fixture),
        )
        .unwrap();
        let mut pattern = key.as_bytes().to_vec();
        pattern.extend_from_slice(&4u32.to_le_bytes()); // GGUF UINT32 metadata.
        let offsets: Vec<_> = bytes
            .windows(pattern.len())
            .enumerate()
            .filter_map(|(offset, value)| (value == pattern).then_some(offset + pattern.len()))
            .collect();
        assert_eq!(offsets.len(), 1);
        bytes[offsets[0]..offsets[0] + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("invalid-boundary.gguf");
        std::fs::write(&path, bytes).unwrap();
        let error = TokenizerAsset {
            path,
            format: onnx_genai_metadata::TokenizerArtifactFormat::GgufVocabulary,
        }
        .load()
        .err()
        .expect("explicit invalid boundary must be rejected");
        let message = error.to_string();
        assert!(
            message.contains(key) && message.contains("in-range"),
            "{message}"
        );
    }
}
