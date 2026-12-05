use onnx_genai_metadata::TokenizerArtifactFormat;
use onnx_genai_model_io::{SpecialTokenVisibility, TokenizerAsset};

#[test]
fn sentencepiece_normal_and_user_defined_boundaries_match_144_official_results() {
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "fixtures/sentencepiece-boundary-reference.json"
    ))
    .unwrap();
    let cases = reference["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 144);
    assert_eq!(reference["fixtures"].as_array().unwrap().len(), 8);
    for case in cases {
        let tokenizer = TokenizerAsset {
            path: std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(case["fixture"].as_str().unwrap()),
            format: TokenizerArtifactFormat::GgufVocabulary,
        }
        .load()
        .unwrap();
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        let preserve = case["preserve"].as_bool().unwrap();
        let model = match tokenizer.inner().get_model() {
            onnx_genai_model_io::RuntimeModel::SentencePiece(model) => model,
            _ => panic!("declared SentencePiece fixture resolved to another algorithm"),
        };
        let bytes = model
            .decode_bytes(
                &ids,
                if preserve {
                    SpecialTokenVisibility::Preserve
                } else {
                    SpecialTokenVisibility::Skip
                },
            )
            .unwrap();
        let actual_hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(actual_hex, case["bytes_hex"].as_str().unwrap(), "{case}");
        let actual = if preserve {
            tokenizer.decode_with_special_tokens(&ids)
        } else {
            tokenizer.decode(&ids)
        }
        .unwrap();
        assert_eq!(actual, case["text"].as_str().unwrap(), "{case}");
    }
}
