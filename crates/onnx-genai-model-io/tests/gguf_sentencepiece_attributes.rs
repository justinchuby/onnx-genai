use onnx_genai_model_io::{
    RuntimeModel, SpecialTokenVisibility, TokenizationOptions, TokenizerAsset,
};

#[test]
fn resolved_sentencepiece_attributes_match_all_actual_alias_references() {
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "fixtures/sentencepiece-attributes-reference.json"
    ))
    .unwrap();
    let (mut loaded, mut refused, mut attrs, mut encoded, mut decoded) = (0, 0, 0, 0, 0);
    for fixture in reference["fixtures"].as_array().unwrap() {
        let name = fixture["name"].as_str().unwrap();
        let bytes = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(name),
        )
        .unwrap();
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("attributes.data");
        std::fs::write(&path, bytes).unwrap();
        let result = TokenizerAsset {
            path,
            format: onnx_genai_metadata::TokenizerArtifactFormat::GgufVocabulary,
        }
        .load();
        drop(root);
        if fixture["supported"] == false {
            let error = result
                .err()
                .expect("an ambiguous selection must require its explicit GGUF key");
            let message = format!("{error:#}");
            assert!(
                message.contains(fixture["error_key"].as_str().unwrap()),
                "{name}: {message}"
            );
            assert!(
                message.contains("<PRE>") && message.contains("<fim-prefix>"),
                "candidate inventory: {message}"
            );
            refused += 1;
            continue;
        }
        let tokenizer = result.unwrap_or_else(|error| panic!("{name}: {error:#}"));
        let RuntimeModel::SentencePiece(model) = tokenizer.inner().get_model() else {
            panic!("wrong model");
        };
        let policy = model.decoding_policy().unwrap();
        for expected in reference["attributes"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v["fixture"] == name)
        {
            let id = expected["id"].as_u64().unwrap() as usize;
            assert_eq!(
                serde_json::to_value(policy.token_types[id]).unwrap(),
                expected["semantic_kind"],
                "{name} id {id}, official bits {}",
                expected["attrs"]
            );
            attrs += 1;
        }
        for case in reference["encode"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v["fixture"] == name)
        {
            let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(
                tokenizer
                    .encode_with_options(
                        case["text"].as_str().unwrap(),
                        TokenizationOptions {
                            add_special: case["add_special"].as_bool().unwrap(),
                            parse_special: case["parse_special"].as_bool().unwrap()
                        }
                    )
                    .unwrap(),
                expected,
                "{name}: {case}"
            );
            encoded += 1;
        }
        for case in reference["decode"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v["fixture"] == name)
        {
            let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let preserve = case["preserve"].as_bool().unwrap();
            let raw = model
                .decode_bytes(
                    &ids,
                    if preserve {
                        SpecialTokenVisibility::Preserve
                    } else {
                        SpecialTokenVisibility::Skip
                    },
                )
                .unwrap();
            let hex: String = raw.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(
                hex,
                case["bytes_hex"].as_str().unwrap(),
                "raw {name}: {case}"
            );
            let text = if preserve {
                tokenizer.decode_with_special_tokens(&ids)
            } else {
                tokenizer.decode(&ids)
            }
            .unwrap();
            assert_eq!(text, case["text"].as_str().unwrap(), "UTF8 {name}: {case}");
            decoded += 1;
        }
        loaded += 1;
    }
    assert_eq!(
        (loaded, refused, attrs, encoded, decoded),
        (186, 4, 358, 1432, 1432)
    );
}
