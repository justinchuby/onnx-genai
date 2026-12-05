use super::*;

#[path = "../../onnx-genai-model-io/tests/common/byte_bpe_reference.rs"]
mod byte_bpe_reference;
fn reference() -> serde_json::Value {
    byte_bpe_reference::load()
}
fn fixture(name: &str) -> Tokenizer {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("declared.data");
    std::fs::write(
        &path,
        std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../onnx-genai-model-io/tests/fixtures")
                .join(name),
        )
        .unwrap(),
    )
    .unwrap();
    let tokenizer = onnx_genai_model_io::TokenizerAsset {
        path,
        format: onnx_genai_metadata::TokenizerArtifactFormat::GgufVocabulary,
    }
    .load()
    .unwrap();
    drop(root);
    assert!(
        tokenizer.inner().token_event_decode_contract().is_some(),
        "declared byte-BPE lexical capability must be retained"
    );
    tokenizer
}

#[test]
fn declared_byte_bpe_publication_and_forks_match_recorded_prefix_boundary_decodes() {
    let reference = reference();
    let cases = reference["decode"].as_array().unwrap();
    assert_eq!(cases.len(), 7046);
    let mut checked = 0;
    for info in reference["fixtures"].as_array().unwrap() {
        let name = info["name"].as_str().unwrap();
        let tokenizer = fixture(name);
        // Whitespace strip rules affect encoding only, not decode/publication.
        for case in cases.iter().filter(|v| v["fixture"] == name) {
            let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let options = crate::GenerateOptions {
                max_new_tokens: ids.len().max(1),
                max_constraint_bytes: 4096,
                preserved_tokens: if case["preserve"] == true {
                    tokenizer
                        .inner()
                        .get_vocab(true)
                        .values()
                        .copied()
                        .collect()
                } else {
                    Default::default()
                },
                ..Default::default()
            };
            let bytes = crate::byte_stream::workspace_bytes(&tokenizer, &options)
                .unwrap()
                .unwrap();
            let scope = crate::ProcessorAllocationScope::standalone(bytes.checked_mul(3).unwrap());
            let mut live = TokenTextDecoder::prepared(&tokenizer, &options, &scope).unwrap();
            let mut output = String::new();
            for &id in &ids {
                let mut candidate = live.try_clone().unwrap();
                let mut expected = output.clone();
                expected.push_str(&candidate.step(&tokenizer, id).unwrap());
                expected.push_str(&candidate.finish(&tokenizer).unwrap());
                output.push_str(&live.step(&tokenizer, id).unwrap());
                let mut eof = live.try_clone().unwrap();
                let mut actual = output.clone();
                actual.push_str(&eof.finish(&tokenizer).unwrap());
                assert_eq!(actual, expected, "candidate token {id}: {case}");
            }
            output.push_str(&live.finish(&tokenizer).unwrap());
            assert_eq!(output, case["text"].as_str().unwrap(), "{case}");
            drop(live);
            assert_eq!(
                scope
                    .memory_governor()
                    .used(onnx_runtime_memory_api::Tier::Host),
                0
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 7046);
}

#[test]
fn declared_byte_bpe_raw_piece_queries_preserve_user_glyphs_and_unused_emptiness() {
    let reference = reference();
    let mut checked = 0;
    for info in reference["fixtures"].as_array().unwrap() {
        let name = info["name"].as_str().unwrap();
        let tokenizer = fixture(name);
        for expected in reference["attributes"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v["fixture"] == name)
        {
            let id = expected["id"].as_u64().unwrap() as u32;
            let pieces = token_pieces(&tokenizer, &[id]).unwrap();
            let hex: String = pieces[0].iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(
                hex,
                expected["preserve_piece_hex"].as_str().unwrap(),
                "{expected}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 2452);
}

#[test]
fn declared_byte_bpe_terminal_grammar_masks_use_the_same_lexical_event_bytes() {
    use crate::response_constraint::{ConstraintTokens, ContentConstraint};
    use crate::token_candidate::ConstraintMaskTestExt;
    for (kind, target, preserved, expected) in [
        (1, " ", false, true),
        (4, "Ġ", false, true),
        (5, "Ġ", false, false),
        (3, "Ġ", true, true),
    ] {
        let tokenizer = fixture(&format!(
            "byte-bpe-events-gpt-2-kind-{kind}-boundaries-False-prefix-False-never.gguf"
        ));
        let preserved = if preserved {
            [32].into_iter().collect()
        } else {
            Default::default()
        };
        let candidates = [32, 0, 195, 262, 263, 264].map(|token_id| crate::TokenCandidate {
            token_id,
            text: "",
            is_eos: true,
        });
        let constraint = ContentConstraint::text(
            &tokenizer,
            &crate::config::TextGrammar::Regex(regex_syntax::escape(target)),
            crate::text_projection::ProjectionKind::Plain,
            "",
            256,
            ConstraintTokens::decoded(
                candidates.iter().map(|c| c.token_id).collect(),
                &preserved,
                None,
                8,
            ),
        )
        .unwrap();
        let mask = constraint
            .mask_owned_for_test(&crate::ProcessorContext::default(), &candidates)
            .unwrap();
        assert_eq!(mask[0], expected, "kind {kind}");
        assert!(
            mask[1..].iter().all(|value| !value),
            "wrong glyph/unused event accepted for kind {kind}"
        );
    }
}

#[test]
fn declared_byte_bpe_expansion_is_exact_and_requires_admitted_workspace() {
    let tokenizer =
        fixture("byte-bpe-events-gpt-2-kind-1-boundaries-False-prefix-False-never.gguf");
    let mut program = serde_json::to_value(tokenizer.inner()).unwrap();
    let word = "🙂".repeat(128);
    let id = program["model"]["tokens"].as_array().unwrap().len() as u32;
    program["model"]["tokens"]
        .as_array_mut()
        .unwrap()
        .push(word.clone().into());
    program["model"]["encoder"]["vocab"]
        .as_object_mut()
        .unwrap()
        .insert(word.clone(), id.into());
    program["model"]["decode_policy"]["token_types"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::to_value(onnx_genai_model_io::TokenEventKind::Normal).unwrap());
    let tokenizer = Tokenizer::from_json_bytes(
        &serde_json::to_vec(&program).unwrap(),
        "quadratic byte-BPE lexical expansion",
    )
    .unwrap();
    let expected = format!("[UNK_BYTE_0xf09f9982{word}]").repeat(128);
    let codec = tokenizer.inner().token_event_decode_contract().unwrap();
    let onnx_genai_model_io::TokenEventPiece::Visible(piece) = codec
        .piece(id, onnx_genai_model_io::SpecialTokenVisibility::Preserve)
        .unwrap()
    else {
        panic!("normal lexical event was skipped")
    };
    assert_eq!(piece, expected.as_bytes());
    assert_eq!(codec.maximum_piece_bytes(), expected.len());
    let options = crate::GenerateOptions {
        max_new_tokens: 1,
        max_constraint_bytes: expected.len() + 1,
        ..Default::default()
    };
    let required = crate::byte_stream::workspace_bytes(&tokenizer, &options)
        .unwrap()
        .unwrap();
    let denied = crate::ProcessorAllocationScope::standalone(required - 1);
    let error = match TokenTextDecoder::prepared(&tokenizer, &options, &denied) {
        Ok(_) => panic!("insufficient workspace was admitted"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains(&format!(
            "reserve {required} host bytes for bounded contextual literal decoder"
        )),
        "{error:#}"
    );
    assert_eq!(
        denied
            .memory_governor()
            .used(onnx_runtime_memory_api::Tier::Host),
        0
    );
    let scope = crate::ProcessorAllocationScope::standalone(required);
    let mut decoder = TokenTextDecoder::prepared(&tokenizer, &options, &scope).unwrap();
    let mut output = decoder.step(&tokenizer, id).unwrap();
    output.push_str(&decoder.finish(&tokenizer).unwrap());
    assert_eq!(output, expected);
    drop(decoder);
    assert_eq!(
        scope
            .memory_governor()
            .used(onnx_runtime_memory_api::Tier::Host),
        0
    );
}
