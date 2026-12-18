use nxrt_metadata::TokenizerArtifactFormat;
use nxrt_model_io::{TokenizationOptions, TokenizerAsset};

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
        // "bert" is a supported WordPiece algorithm.
        ("gpt2", "zzzz", "tokenizer.ggml.model"),
        ("gpt2", "bert", "tokenizer.ggml.unknown_token_id"),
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

fn profile_fixture(prefix: &str, profile: &str) -> Vec<u8> {
    std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(format!("{prefix}-{profile}.gguf")),
    )
    .unwrap()
}

#[test]
fn gguf_all_registered_profiles_match_322_actual_official_encodings() {
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("fixtures/expanded-profile-cases.json")).unwrap();
    assert_eq!(cases.len(), 322);
    let profiles: std::collections::BTreeSet<_> = cases
        .iter()
        .map(|c| c["profile"].as_str().unwrap())
        .collect();
    assert_eq!(profiles.len(), 46);
    for profile in profiles {
        let (_root, source) = asset(&profile_fixture("expanded", profile));
        let tokenizer = source.load().unwrap();
        let mut count = 0;
        for case in cases.iter().filter(|c| c["profile"] == profile) {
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
            assert_eq!(
                tokenizer.decode_with_special_tokens(&ids).unwrap(),
                text,
                "{profile}"
            );
        }
        assert_eq!(count, 7);
    }
}

#[test]
fn gguf_default_decoding_matches_70_actual_official_c_api_results() {
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("fixtures/decode-profile-cases.json")).unwrap();
    assert_eq!(cases.len(), 70);
    let profiles: std::collections::BTreeSet<_> = cases
        .iter()
        .map(|c| c["profile"].as_str().unwrap())
        .collect();
    assert_eq!(profiles.len(), 7);
    for profile in profiles {
        let (_root, source) = asset(&profile_fixture("decode", profile));
        let tokenizer = source.load().unwrap();
        for case in cases.iter().filter(|c| c["profile"] == profile) {
            let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let text = if case["unparse_special"] == true {
                tokenizer.decode_with_special_tokens(&ids)
            } else {
                tokenizer.decode(&ids)
            }
            .unwrap();
            assert_eq!(text, case["text"].as_str().unwrap(), "{profile}: {ids:?}");
        }
    }
}

#[test]
fn gguf_combining_marks_and_prefix_spaces_follow_official_merge_boundaries() {
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("fixtures/mark-merge-cases.json")).unwrap();
    assert_eq!(cases.len(), 8);
    for case in cases {
        let profile = case["profile"].as_str().unwrap();
        let (_root, source) = asset(&profile_fixture("mark-merge", profile));
        let tokenizer = source.load().unwrap();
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
}

#[test]
fn gguf_sentencepiece_score_core_matches_twelve_actual_llama_references() {
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/sentencepiece-score-reference.json")).unwrap();
    let tokens: Vec<String> = serde_json::from_value(reference["tokens"].clone()).unwrap();
    let scores: Vec<f32> = serde_json::from_value(reference["scores"].clone()).unwrap();
    let model = nxrt_model_io::ScoredSentencePiece::new(tokens, scores).unwrap();
    let cases = reference["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 12);
    for case in cases {
        let mut normalized = case["text"].as_str().unwrap().replace(' ', "▁");
        if case["prefix"] == true && !normalized.is_empty() {
            normalized.insert(0, '▁');
        }
        let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        assert_eq!(
            model.encode_normalized(&normalized),
            expected,
            "{:?}",
            case["text"]
        );
    }
    assert!(model.encode_normalized("").is_empty());
}

#[test]
fn scored_sentencepiece_model_uses_the_standard_tokenizer_pipeline_and_identity() {
    use tokenizers::{Model, Trainer};
    type Program = tokenizers::TokenizerImpl<
        nxrt_model_io::RuntimeModel,
        tokenizers::NormalizerWrapper,
        tokenizers::PreTokenizerWrapper,
        tokenizers::PostProcessorWrapper,
        tokenizers::DecoderWrapper,
    >;
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/sentencepiece-score-reference.json")).unwrap();
    let model:nxrt_model_io::RuntimeModel=serde_json::from_value(serde_json::json!({"type":"SentencePieceBPE","tokens":reference["tokens"],"scores":reference["scores"]})).unwrap();
    assert_eq!(
        model.get_vocab_size(),
        reference["tokens"].as_array().unwrap().len()
    );
    assert_eq!(model.token_to_id("<bos>"), Some(1));
    assert!(
        !nxrt_model_io::ScoredSentencePiece::new(
            serde_json::from_value(reference["tokens"].clone()).unwrap(),
            serde_json::from_value(reference["scores"].clone()).unwrap()
        )
        .unwrap()
        .is_empty()
    );
    let program = Program::new(model.clone());
    let bytes = serde_json::to_vec(&program).unwrap();
    let restored = Program::from_bytes(&bytes).unwrap();
    assert_eq!(serde_json::to_vec(&restored).unwrap(), bytes);
    for case in reference["cases"].as_array().unwrap() {
        let mut normalized = case["text"].as_str().unwrap().replace(' ', "▁");
        if case["prefix"] == true && !normalized.is_empty() {
            normalized.insert(0, '▁');
        }
        let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        assert_eq!(
            restored.encode(normalized, false).unwrap().get_ids(),
            expected
        );
    }
    assert!(
        model
            .get_trainer()
            .feed(std::iter::empty::<String>(), |s| Ok(vec![s.to_owned()]))
            .unwrap_err()
            .to_string()
            .contains("inference-only")
    );
    let hf: nxrt_model_io::RuntimeModel = serde_json::from_value(
        serde_json::json!({"type":"WordLevel","vocab":{"a":0,"<unk>":1},"unk_token":"<unk>"}),
    )
    .unwrap();
    let hf_program = Program::new(hf);
    let hf_bytes = serde_json::to_vec(&hf_program).unwrap();
    let original_hf = tokenizers::Tokenizer::from_bytes(&hf_bytes).unwrap();
    assert_eq!(original_hf.encode("a", false).unwrap().get_ids(), [0]);
    assert_eq!(hf_program.encode("a", false).unwrap().get_ids(), [0]);
}

#[test]
fn sentencepiece_token_event_decode_matches_72_actual_official_c_api_results() {
    use nxrt_model_io::{
        SpecialTokenVisibility, TokenEventDecodePolicy, TokenEventKind, TokenEventPrependScheme,
    };
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/sentencepiece-score-reference.json")).unwrap();
    let tokens: Vec<String> = serde_json::from_value(reference["tokens"].clone()).unwrap();
    let scores: Vec<f32> = serde_json::from_value(reference["scores"].clone()).unwrap();
    let base = nxrt_model_io::ScoredSentencePiece::new(tokens, scores).unwrap();
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("fixtures/sentencepiece-decode-reference.json")).unwrap();
    assert_eq!(cases.len(), 72);
    let types: Vec<_> = (0..base.len())
        .map(|i| {
            TokenEventKind::from_gguf(if i == 0 {
                2
            } else if i < 3 {
                3
            } else if i < 259 {
                6
            } else {
                1
            })
            .unwrap()
        })
        .collect();
    for case in cases {
        let model = base
            .clone()
            .with_decoding_policy(TokenEventDecodePolicy {
                token_types: types.clone(),
                add_space_prefix: case["prefix"] == true,
                prepend_scheme: TokenEventPrependScheme::Always,
                add_bos: case["bos_policy"] != "disabled",
                add_eos: false,
                bos_token_id: Some(1),
                eos_token_id: Some(2),
                clean_spaces: false,
            })
            .unwrap();
        let model = nxrt_model_io::RuntimeModel::SentencePiece(model);
        let serialized = serde_json::to_vec(&model).unwrap();
        let model: nxrt_model_io::RuntimeModel = serde_json::from_slice(&serialized).unwrap();
        let nxrt_model_io::RuntimeModel::SentencePiece(model) = model else {
            panic!("model kind changed")
        };
        assert_eq!(
            serde_json::to_vec(&nxrt_model_io::RuntimeModel::SentencePiece(model.clone())).unwrap(),
            serialized
        );
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        let visibility = if case["unparse_special"] == true {
            SpecialTokenVisibility::Preserve
        } else {
            SpecialTokenVisibility::Skip
        };
        let bytes = model.decode_bytes(&ids, visibility).unwrap();
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            case["text"].as_str().unwrap(),
            "{case:?}"
        );
        let selected = if case["unparse_special"] == true {
            [0, 1, 2].into_iter().collect()
        } else {
            std::collections::BTreeSet::new()
        };
        assert_eq!(
            model
                .decode_bytes(&ids, SpecialTokenVisibility::Selected(&selected))
                .unwrap(),
            model.decode_bytes(&ids, visibility).unwrap()
        );
    }
}

#[test]
fn declared_sentencepiece_gguf_assets_match_actual_reference_encoding_and_decoding() {
    let enc: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("fixtures/sentencepiece-encoding-cases.json")).unwrap();
    assert_eq!(enc.len(), 14);
    for case in enc {
        let prefix = case["prefix"].as_bool().unwrap();
        let (_root, source) = asset(&profile_fixture(
            "spm-encode",
            if prefix { "true" } else { "false" },
        ));
        let tokenizer = source.load().unwrap();
        let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        assert_eq!(
            tokenizer
                .encode_with_options(
                    case["text"].as_str().unwrap(),
                    TokenizationOptions {
                        add_special: false,
                        parse_special: true
                    }
                )
                .unwrap(),
            expected,
            "{case:?}"
        );
    }
    let dec: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("fixtures/sentencepiece-decode-reference.json")).unwrap();
    assert_eq!(dec.len(), 72);
    for case in dec {
        let name = format!(
            "{}-{}",
            case["prefix"].as_bool().unwrap(),
            case["bos_policy"].as_str().unwrap()
        );
        let (root, source) = asset(&profile_fixture("spm-decode", &name));
        let tokenizer = source.load().unwrap();
        drop(root);
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        let skip = case["unparse_special"] != true;
        let actual = if skip {
            tokenizer.decode(&ids)
        } else {
            tokenizer.decode_with_special_tokens(&ids)
        }
        .unwrap();
        assert_eq!(actual, case["text"].as_str().unwrap(), "{case:?}");
        assert_eq!(tokenizer.inner().decode(&ids, skip).unwrap(), actual);
    }
}

#[test]
fn sentencepiece_assets_match_168_encoding_and_216_edge_decode_references() {
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/sentencepiece-edge-cases.json")).unwrap();
    let enc = cases["encode"].as_array().unwrap();
    let dec = cases["decode"].as_array().unwrap();
    assert_eq!(enc.len(), 168);
    assert_eq!(dec.len(), 216);
    let names: std::collections::BTreeSet<_> =
        dec.iter().map(|c| c["name"].as_str().unwrap()).collect();
    assert_eq!(names.len(), 12);
    for name in names {
        let (root, source) = asset(&profile_fixture("spm-edge", name));
        let tokenizer = source.load().unwrap();
        drop(root);
        assert_eq!(
            tokenizer.inner().id_to_token(274).as_deref(),
            Some("[EMPTY_274]")
        );
        for c in enc.iter().filter(|c| c["name"] == name) {
            let expected: Vec<u32> = serde_json::from_value(c["ids"].clone()).unwrap();
            let options = TokenizationOptions {
                add_special: c["add_special"].as_bool().unwrap(),
                parse_special: c["parse_special"].as_bool().unwrap(),
            };
            assert_eq!(
                tokenizer
                    .encode_with_options(c["text"].as_str().unwrap(), options)
                    .unwrap(),
                expected,
                "{c:?}"
            );
        }
        let nxrt_model_io::RuntimeModel::SentencePiece(model) =
            tokenizer.inner().extended_model().unwrap()
        else {
            panic!("wrong model kind")
        };
        for c in dec.iter().filter(|c| c["name"] == name) {
            let ids: Vec<u32> = serde_json::from_value(c["ids"].clone()).unwrap();
            let visibility = if c["unparse_special"] == true {
                nxrt_model_io::SpecialTokenVisibility::Preserve
            } else {
                nxrt_model_io::SpecialTokenVisibility::Skip
            };
            let raw = model.decode_bytes(&ids, visibility).unwrap();
            let hex: String = raw.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(hex, c["bytes_hex"].as_str().unwrap(), "raw {c:?}");
            let text = if c["unparse_special"] == true {
                tokenizer.decode_with_special_tokens(&ids)
            } else {
                tokenizer.decode(&ids)
            }
            .unwrap();
            assert_eq!(text, c["text"].as_str().unwrap(), "UTF8 {c:?}");
        }
    }
}

/// Exact synthetic GGUF bytes and expectations come from the pinned b12887
/// official C API. See the JSON provenance for library/header/receipt hashes.
#[test]
fn sentencepiece_metadata_matches_20_encodings_30_decodes_and_1644_scores() {
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "fixtures/sentencepiece-metadata-reference.json"
    ))
    .unwrap();
    let models = reference["models"].as_array().unwrap();
    assert_eq!(models.len(), 10);
    let (mut encodings, mut decodes, mut score_reads) = (0, 0, 0);
    for expected in models {
        let name = expected["name"].as_str().unwrap();
        let (root, source) = asset(&profile_fixture("spm-metadata", name));
        let tokenizer = source.load().unwrap();
        drop(root);
        let nxrt_model_io::RuntimeModel::SentencePiece(model) =
            tokenizer.inner().extended_model().unwrap()
        else {
            panic!("{name}: expected declared SentencePiece model")
        };
        if let Some(scores) = expected["scores"].as_array() {
            let (_, actual) = model.facts();
            assert_eq!(actual.len(), scores.len(), "{name}");
            for (id, (actual, score)) in actual.iter().zip(scores).enumerate() {
                assert_eq!(*actual, score.as_f64().unwrap() as f32, "{name} score {id}");
                score_reads += 1;
            }
        }
        if expected["variant"] == "empty_normal" {
            assert_eq!(
                tokenizer.inner().id_to_token(274).as_deref(),
                Some("[EMPTY_274]"),
                "{name}"
            );
        }
        for case in expected["cases"].as_array().unwrap() {
            let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            if let Some(text) = case["text"].as_str() {
                assert_eq!(
                    tokenizer
                        .encode_with_options(
                            text,
                            TokenizationOptions {
                                add_special: false,
                                parse_special: false,
                            },
                        )
                        .unwrap(),
                    ids,
                    "{name}: {case:?}"
                );
                encodings += 1;
            }
            let raw = model
                .decode_bytes(&ids, nxrt_model_io::SpecialTokenVisibility::Skip)
                .unwrap();
            let hex: String = raw.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(
                hex,
                case["bytes_hex"].as_str().unwrap(),
                "raw {name}: {case:?}"
            );
            let text = tokenizer.decode(&ids).unwrap();
            assert_eq!(
                text,
                case["text_projection"].as_str().unwrap(),
                "UTF8 {name}: {case:?}"
            );
            assert_eq!(tokenizer.inner().decode(&ids, true).unwrap(), text);
            decodes += 1;
        }
    }
    assert_eq!((encodings, decodes, score_reads), (20, 30, 1644));
}
