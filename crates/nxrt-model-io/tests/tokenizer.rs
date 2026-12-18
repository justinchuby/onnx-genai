use nxrt_model_io::Tokenizer;

#[test]
fn tiny_tokenizer_round_trip() {
    let tokenizer =
        Tokenizer::from_file("../nxrt-model-io/tests/fixtures/tiny-tokenizer.json").unwrap();

    let ids = tokenizer.encode("hello world").unwrap();
    assert_eq!(ids, vec![2, 3]);
    assert_eq!(tokenizer.decode(&ids).unwrap(), "hello world");
    assert_eq!(tokenizer.legacy_eos_token_ids(), [1]);
    assert_eq!(tokenizer.encode_i64("hello world").unwrap(), vec![2_i64, 3]);
    assert_eq!(tokenizer.decode_i64(&[2, 3]).unwrap(), "hello world");
}

#[test]
fn chat_template_bos_is_not_duplicated_by_the_post_processor() {
    let tokenizer =
        Tokenizer::from_file("../nxrt-model-io/tests/fixtures/tiny-tokenizer-bos.json").unwrap();

    // A chat template that already emits `bos_token` must not be given a second one.
    assert_eq!(
        tokenizer.encode("[BOS] hello world").unwrap(),
        vec![4, 2, 3]
    );
    // Prompts without a leading BOS still get the post-processor's copy.
    assert_eq!(tokenizer.encode("hello world").unwrap(), vec![4, 2, 3]);
}

#[test]
fn upstream_pair_features_preserve_segment_ids_and_left_padding() {
    let mut doc: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/tiny-llm/tokenizer.json"
    ))
    .unwrap();
    doc["padding"] = serde_json::json!({"strategy":{"Fixed":7},"direction":"Left","pad_to_multiple_of":null,"pad_id":0,"pad_type_id":0,"pad_token":"<pad>"});
    let bytes = serde_json::to_vec(&doc).unwrap();
    let tokenizer = Tokenizer::from_json_bytes(&bytes, "pair features").unwrap();
    assert!(tokenizer.inner().uses_upstream_encoder());
    let encoded = tokenizer
        .inner()
        .encode_pair("hello", "world", true)
        .unwrap();
    assert_eq!(encoded.get_ids(), [0, 0, 2, 4, 3, 5, 3]);
    assert_eq!(encoded.type_ids(), [0, 0, 0, 0, 0, 1, 1]);
    assert_eq!(encoded.attention_mask(), [0, 0, 1, 1, 1, 1, 1]);
}

#[test]
fn upstream_encoder_keeps_the_published_decoder_across_serialization() {
    let mut doc: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/tiny-tokenizer.json")).unwrap();
    doc["decoder"] = serde_json::json!({"type":"Sequence","decoders":[
        {"type":"Fuse"}, {"type":"Replace","pattern":{"String":""},"content":"|"}
    ]});
    let tokenizer =
        Tokenizer::from_json_bytes(&serde_json::to_vec(&doc).unwrap(), "literal decoder").unwrap();
    let restored = Tokenizer::from_json_bytes(
        &serde_json::to_vec(tokenizer.inner()).unwrap(),
        "round trip",
    )
    .unwrap();
    for model in [tokenizer, restored] {
        assert!(model.inner().uses_upstream_encoder());
        assert_eq!(model.decode(&[2, 1, 3]).unwrap(), "|h|e|l|l|o|w|o|r|l|d|");
        assert_eq!(
            model.decode_with_special_tokens(&[1]).unwrap(),
            "|[|E|O|S|]|"
        );
    }
}

#[test]
fn sparse_and_incomplete_fallback_programs_retain_their_declared_ids() {
    for model in [
        serde_json::json!({"type":"WordLevel","unk_token":"[UNK]","vocab":{"[UNK]":0,"z":4294967295u32}}),
        serde_json::json!({"type":"BPE","vocab":{"z":0,"<0xFF>":1},"merges":[],"byte_fallback":true}),
    ] {
        let z = model["vocab"]["z"].as_u64().unwrap() as u32;
        let doc = serde_json::json!({"version":"1.0","model":model});
        let tokenizer = Tokenizer::from_json_bytes(
            &serde_json::to_vec(&doc).unwrap(),
            "non-dense or partial byte table",
        )
        .unwrap();
        assert!(!tokenizer.inner().uses_upstream_encoder());
        assert_eq!(tokenizer.token_id_inventory().len(), 2);
        assert_eq!(tokenizer.token_id("z"), Some(z));
        assert_eq!(tokenizer.decode(&[z]).unwrap(), "z");
    }
}

#[test]
fn legacy_byte_level_wordlevel_retains_pre_tokenization() {
    let doc = serde_json::json!({
        "version":"1.0",
        "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
        "model":{"type":"WordLevel","unk_token":"[UNK]","vocab":{"[UNK]":0,"Ġword":1}}
    });
    let tokenizer = Tokenizer::from_json_bytes(
        &serde_json::to_vec(&doc).unwrap(),
        "legacy ByteLevel WordLevel",
    )
    .unwrap();
    assert!(!tokenizer.inner().uses_upstream_encoder());
    assert_eq!(tokenizer.encode("word").unwrap(), [1]);
}

#[test]
fn canonical_decoder_sequence_round_trips_without_legacy_fields() {
    let mut doc: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/tiny-llm/tokenizer.json"
    ))
    .unwrap();
    tokenizers::canonicalize_value(&mut doc).unwrap();
    doc["decoder"] = serde_json::json!({"type":"Sequence","decoders":[
        {"type":"ByteLevel"},
        {"type":"Replace","pattern":{"Regex":{"pattern":"h+","syntax":"fancy_regex"}},"content":"H"}
    ]});
    let model = Tokenizer::from_json_bytes(&serde_json::to_vec(&doc).unwrap(), "canonical decoder")
        .unwrap();
    assert!(model.inner().uses_upstream_encoder());
    let hello = model.token_id("hello").unwrap();
    assert_eq!(model.decode(&[hello]).unwrap(), "Hello");
    let exported = serde_json::to_value(model.inner()).unwrap();
    assert_eq!(exported["decoder"], doc["decoder"]);
}

#[test]
fn canonical_regex_stages_share_bounded_matching_and_preserve_the_wire_format() {
    use serde_json::{Value, json};
    let mut doc: Value =
        serde_json::from_str(include_str!("fixtures/tiny-tokenizer.json")).unwrap();
    tokenizers::canonicalize_value(&mut doc).unwrap();
    doc["normalizer"] = json!({"type":"Sequence","normalizers":[
        {"type":"Replace","pattern":{"Regex":{"pattern":"H+","syntax":"fancy_regex"}},"content":"h"}
    ]});
    doc["pre_tokenizer"] = json!({"type":"Split","behavior":"Removed","invert":false,
        "pattern":{"Regex":{"pattern":"-+","syntax":"fancy_regex"}}});
    let load = |doc: &Value| {
        Tokenizer::from_json_bytes(&serde_json::to_vec(doc).unwrap(), "canonical regex")
    };
    let tokenizer = load(&doc).unwrap();
    assert_eq!(tokenizer.encode("HHello---world").unwrap(), [2, 3]);
    let exported = serde_json::to_value(tokenizer.inner()).unwrap();
    assert_eq!(exported, doc);
    assert_eq!(
        load(&exported).unwrap().encode("HHello---world").unwrap(),
        [2, 3]
    );

    doc["decoder"] = json!({"type":"Replace","pattern":{"Regex":{"pattern":"x","syntax":"fancy_regex"}},"content":"y"});
    for pointer in ["/normalizer/normalizers/0", "/pre_tokenizer", "/decoder"] {
        let mut unsupported = doc.clone();
        unsupported.pointer_mut(pointer).unwrap()["pattern"]["Regex"]["syntax"] =
            "oniguruma".into();
        let error = load(&unsupported).err().expect("unsupported regex dialect");
        assert!(error.to_string().contains("fancy_regex"), "{error}");
    }
    doc["decoder"]["pattern"]["Regex"] = json!({"syntax":"fancy_regex"});
    let error = load(&doc).err().expect("missing regex pattern");
    assert!(error.to_string().contains("pattern and syntax"), "{error}");
}

#[test]
fn raw_grammar_clears_canonical_prefixes_only_for_its_own_encoder() {
    use serde_json::json;
    for (stage, space) in [
        (json!({"type":"PrefixSpace"}), "Ġ"),
        (
            json!({"type":"Metaspace", "replacement":"▁", "prepend":"always", "whitespace_match":"only_space"}),
            "▁",
        ),
    ] {
        let mut doc = json!({
            "version":"1.0", "model":{"type":"BPE","vocab":{(space):0,"a":1},"merges":[]},
            "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false}
        });
        tokenizers::canonicalize_value(&mut doc).unwrap();
        doc["model"]["byte_level"] = json!(space == "Ġ");
        doc["piece_normalizer"] = stage;
        let program =
            nxrt_model_io::TokenizerProgram::from_bytes(serde_json::to_vec(&doc).unwrap()).unwrap();
        assert!(program.uses_upstream_encoder());
        assert_eq!(program.encode("a", false).unwrap().get_ids(), [0, 1]);
        let raw = program.clone().into_raw_encoder().unwrap();
        assert_eq!(raw.encode("a", false).unwrap().get_ids(), [1], "{space}");
        assert_eq!(raw.encode(" a", false).unwrap().get_ids(), [0, 1]);
        assert_eq!(program.encode("a", false).unwrap().get_ids(), [0, 1]);
        assert_eq!(
            program.byte_decoder_info().byte_level,
            raw.byte_decoder_info().byte_level
        );
    }
}

#[test]
fn pair_template_never_wraps_wide_segment_ids() {
    let mut doc: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/tiny-llm/tokenizer.json"
    ))
    .unwrap();
    doc["post_processor"]["pair"][3]["Sequence"]["type_id"] = 257.into();
    let load = |doc: &serde_json::Value| {
        Tokenizer::from_json_bytes(&serde_json::to_vec(doc).unwrap(), "wide type_id")
    };
    let model = load(&doc).unwrap();
    let pair = model.inner().encode_pair("hello", "world", true).unwrap();
    assert_eq!(pair.type_ids(), [0, 0, 0, 257, 1]);
    tokenizers::canonicalize_value(&mut doc).unwrap();
    let error = load(&doc).err().expect("reject lossy canonical type_id");
    assert!(error.to_string().contains("type_id"), "{error}");
}

#[test]
fn legacy_empty_patterns_and_nested_splits_preserve_token_ids() {
    use serde_json::json;
    let mut doc = json!({"version":"1.0", "model":{"type":"WordLevel","unk_token":"[UNK]",
        "vocab":{"[UNK]":0,"a":1,"|a|":2,"b":3}}});
    let encode = |doc: &serde_json::Value, text: &str| {
        Tokenizer::from_json_bytes(&serde_json::to_vec(doc).unwrap(), "legacy pattern")
            .unwrap()
            .encode(text)
            .unwrap()
    };
    doc["normalizer"] = json!({"type":"Replace","pattern":{"String":""},"content":"|"});
    assert_eq!(encode(&doc, "a"), [2]);
    doc["normalizer"] = json!(null);
    doc["pre_tokenizer"] =
        json!({"type":"Split","pattern":{"String":""},"behavior":"Isolated","invert":false});
    assert_eq!(encode(&doc, "ab"), [1, 3]);
    doc["pre_tokenizer"] = json!({"type":"Sequence","pretokenizers":[{"type":"Sequence","pretokenizers":[{"type":"WhitespaceSplit"}]}]});
    assert_eq!(encode(&doc, "a b"), [1, 3]);
}

#[test]
fn partial_bpe_byte_rows_apply_to_whole_scalars_only() {
    let doc = serde_json::json!({"version":"1.0","model":{"type":"BPE","unk_token":"<unk>","byte_fallback":true,
        "vocab":{"a":0,"aa":1,"<unk>":2,"<0xC3>":7,"<0xA9>":9},"merges":[["a","a"]]}});
    let tok = Tokenizer::from_json_bytes(&serde_json::to_vec(&doc).unwrap(), "partial byte rows")
        .unwrap();
    assert_eq!(tok.encode("aaéèaa").unwrap(), [1, 7, 9, 2, 1]);
    assert_eq!(tok.token_id_inventory().len(), 5);
}

#[test]
fn partial_bpe_fallback_participates_in_word_merges_and_affixes() {
    let load = |model| {
        let doc = serde_json::json!({"version":"1.0","model":model});
        Tokenizer::from_json_bytes(&serde_json::to_vec(&doc).unwrap(), "partial BPE").unwrap()
    };
    let tok = load(serde_json::json!({"type":"BPE","byte_fallback":true,
        "vocab":{"<0xC3>":0,"<0xA9>":1,"<0xC3><0xA9>":2,"a":3,"a<0xC3><0xA9>":4},
        "merges":[["<0xC3>","<0xA9>"],["a","<0xC3><0xA9>"]]}));
    assert_eq!(tok.encode("é").unwrap(), [2]);
    assert_eq!(tok.encode("aé").unwrap(), [4]);
    assert_eq!(tok.token_id_inventory().len(), 5);
    assert_eq!(tok.token_id("<0x00>"), None);
    let tok = load(
        serde_json::json!({"type":"BPE","byte_fallback":true,"end_of_word_suffix":"!",
        "vocab":{"a":0,"a!":1,"<0xC3>":2,"<0xA9>":3,"é!":4},"merges":[]}),
    );
    assert_eq!(tok.encode("aé").unwrap(), [0, 4]);
    assert_eq!(tok.encode("éa").unwrap(), [2, 3, 1]);
    assert!(
        tok.encode("èa")
            .unwrap_err()
            .to_string()
            .contains("affixed word")
    );
}

#[test]
fn sparse_added_tokens_preserve_declared_ids_and_unicode_word_boundaries() {
    let mut doc = serde_json::json!({"version":"1.0","model":{"type":"WordLevel","unk_token":"?","vocab":{"?":0,"x":2}},
        "added_tokens":[{"id":2,"content":"x","single_word":true,"normalized":false},
            {"id":3,"content":"<s>","special":true}]});
    let tok =
        Tokenizer::from_json_bytes(&serde_json::to_vec(&doc).unwrap(), "sparse additions").unwrap();
    assert_eq!(tok.token_id("<s>"), Some(3));
    assert_eq!(tok.decode(&[2]).unwrap(), "x");
    assert_eq!(tok.encode("x\u{301}").unwrap(), [0]);
    doc["added_tokens"][1]["id"] = 2.into();
    let error = Tokenizer::from_json_bytes(&serde_json::to_vec(&doc).unwrap(), "collision")
        .err()
        .unwrap();
    assert!(error.to_string().contains("reuses id 2"));
}

#[test]
fn sparse_canonical_piece_normalization_precedes_splitting() {
    let mut doc = serde_json::json!({"version":"2.0","piece_normalizer":{"type":"Metaspace",
        "replacement":"▁","prepend":"always","whitespace_match":"only_space"},
        "model":{"type":"BPE","vocab":{"▁":0,"a":3},"merges":[]}});
    let load = |doc: &serde_json::Value| {
        Tokenizer::from_json_bytes(&serde_json::to_vec(doc).unwrap(), "canonical sparse")
    };
    assert_eq!(load(&doc).unwrap().encode("a").unwrap(), [0, 3]);
    doc["piece_normalizer"]["type"] = "Unknown".into();
    assert!(
        load(&doc)
            .err()
            .unwrap()
            .to_string()
            .contains("piece_normalizer")
    );
    doc["version"] = "3.0".into();
    assert!(load(&doc).err().unwrap().to_string().contains("version"));
}

#[test]
fn legacy_segment_ids_survive_padding_and_pair_truncation() {
    let mut doc: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/tiny-llm/tokenizer.json"
    ))
    .unwrap();
    doc["post_processor"]["pair"][3]["Sequence"]["type_id"] = 257.into();
    doc["padding"] = serde_json::json!({"strategy":{"Fixed":7},"direction":"Left","pad_to_multiple_of":null,"pad_id":0,"pad_type_id":513,"pad_token":"<pad>"});
    doc["truncation"] = serde_json::json!({"max_length":5,"strategy":"LongestFirst","stride":0,"direction":"Right"});
    let tok =
        Tokenizer::from_json_bytes(&serde_json::to_vec(&doc).unwrap(), "legacy segments").unwrap();
    let pair = tok
        .inner()
        .encode_pair("hello hello", "world", true)
        .unwrap();
    assert_eq!(pair.type_ids(), [513, 513, 0, 0, 0, 257, 1]);
    assert_eq!(pair.attention_mask(), [0, 0, 1, 1, 1, 1, 1]);
}

#[test]
fn gguf_added_token_strip_preserves_work_errors_cancellation_and_unicode_boundaries() {
    use fancy_regex::budget::ExecutionBudget;
    use std::sync::{Arc, atomic::AtomicBool};
    let doc = serde_json::json!({"version":"1.0","model":{"type":"WordLevel","unk_token":"?","vocab":{"?":0,"<mask>":1,"\u{00a0}":2}},
        "added_tokens":[{"id":1,"content":"<mask>","lstrip":true,"rstrip":true,"normalized":false,"special":true,"strip_whitespace":"ascii"}]});
    let tok = Tokenizer::from_json_bytes(&serde_json::to_vec(&doc).unwrap(), "GGUF strip policy")
        .unwrap();
    for (text, side) in [
        (format!("{}<mask>", " ".repeat(129)), "lstrip"),
        (format!("<mask>{}", " ".repeat(129)), "rstrip"),
    ] {
        for cancelled in [false, true] {
            let budget =
                ExecutionBudget::accounting(64, 1024 * 1024, Arc::new(AtomicBool::new(cancelled)));
            let _guard = budget.enter();
            let error = tok
                .inner()
                .encode(&text, false)
                .err()
                .expect("the strip must debit the entered budget");
            assert!(
                error
                    .to_string()
                    .contains(&format!("added token ID 1 ASCII {side}")),
                "{error}"
            );
            assert!(error.source().is_some());
            assert_eq!(
                budget.snapshot().charged_work,
                if cancelled { 0 } else { 64 }
            );
        }
        assert_eq!(tok.encode(&text).unwrap(), [1]);
    }
    assert_eq!(
        tok.encode("\u{00a0} \x0b<mask>\x0c \u{00a0}").unwrap(),
        [2, 1, 2]
    );
}

#[test]
fn malformed_tokenizer_shapes_return_load_errors() {
    for source in [
        r#"[]"#,
        r#""tokenizer""#,
        r#"{"model":42}"#,
        r#"{"model":[]}"#,
    ] {
        let result = Tokenizer::from_json_bytes(source.as_bytes(), "malformed tokenizer");
        let error = result
            .err()
            .expect("reject invalid document or model shape");
        assert!(
            error.to_string().contains("model object"),
            "{source}: {error}"
        );
    }
}

#[test]
fn partial_byte_fallback_only_folds_declared_whole_words() {
    let doc = serde_json::json!({"version":"1.0","model":{
        "type":"BPE","byte_fallback":true,"ignore_merges":true,
        "vocab":{"<":0,"0":1,"x":2,">":3,"<0xA9>":4,"00":5,"?":6},"unk_token":"?","merges":[]}});
    let tok = Tokenizer::from_json_bytes(&serde_json::to_vec(&doc).unwrap(), "partial byte rows")
        .unwrap();
    assert_eq!(tok.encode("<0x00>").unwrap(), [0, 1, 2, 1, 1, 3]);
    assert_eq!(tok.encode("<0xA9>").unwrap(), [4]);
    assert_eq!(tok.encode("00").unwrap(), [5]);
    assert_eq!(tok.encode("00è").unwrap(), [1, 1, 6]);
}

#[test]
fn sparse_pair_truncation_matches_upstream() -> tokenizers::Result<()> {
    use nxrt_model_io::{TokenizerProgram, tokenizer::Encoding};

    let mut doc: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/tiny-llm/tokenizer.json"
    ))?;
    let words = [
        "",
        "hello",
        "hello world",
        "the quick brown",
        "the quick brown fox",
        "hello world the quick brown",
    ];
    let features = |e: Encoding| (e.get_ids().to_vec(), e.type_ids(), e.attention_mask());
    for strategy in ["LongestFirst", "OnlyFirst", "OnlySecond"] {
        for direction in ["Left", "Right"] {
            for limit in 0..=8 {
                doc["truncation"] = serde_json::json!({
                    "max_length":limit, "strategy":strategy, "stride":0, "direction":direction
                });
                doc["padding"] = serde_json::json!({
                    "strategy":{"Fixed":9}, "direction":direction, "pad_to_multiple_of":null,
                    "pad_id":0, "pad_type_id":0, "pad_token":"<pad>"
                });
                let reference = TokenizerProgram::from_bytes(serde_json::to_vec(&doc)?)?;
                assert!(reference.uses_upstream_encoder());
                // Move an unused token to select the sparse adapter without
                // changing any input word or post-processor token.
                let mut sparse = doc.clone();
                sparse["model"]["vocab"]["tok31"] = 99.into();
                let tok = TokenizerProgram::from_bytes(serde_json::to_vec(&sparse)?)?;
                assert!(!tok.uses_upstream_encoder());
                for special in [false, true] {
                    for a in words {
                        for b in words {
                            let expected = reference.encode_pair(a, b, special);
                            let actual = tok.encode_pair(a, b, special);
                            if let Err(error) = &actual {
                                assert!(error.to_string().contains(strategy), "{error}");
                            }
                            assert_eq!(
                                actual.ok().map(features),
                                expected.ok().map(features),
                                "{strategy} {direction} limit={limit} special={special} {a:?} {b:?}"
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn canonical_regex_budget_failures_leave_the_program_reusable() -> tokenizers::Result<()> {
    use fancy_regex::budget::{BudgetError, ExecutionBudget};
    use std::sync::{Arc, atomic::AtomicBool};
    for (stage, pattern, content) in [
        ("normalizer", "H+", "h"),
        ("pre_tokenizer", "-+", ""),
        ("decoder", "h+", "H"),
    ] {
        let mut doc: serde_json::Value =
            serde_json::from_str(include_str!("fixtures/tiny-tokenizer.json"))?;
        tokenizers::canonicalize_value(&mut doc)?;
        let regex = serde_json::json!({"Regex":{"pattern":pattern,"syntax":"fancy_regex"}});
        doc[stage] = if stage == "pre_tokenizer" {
            serde_json::json!({"type":"Split","behavior":"Removed","invert":false,"pattern":regex})
        } else {
            serde_json::json!({"type":"Replace","pattern":regex,"content":content})
        };
        let tok = nxrt_model_io::TokenizerProgram::from_bytes(serde_json::to_vec(&doc)?)?;
        let run = || -> tokenizers::Result<()> {
            if stage == "decoder" {
                assert_eq!(tok.decode(&[2], false)?, "Hello");
            } else {
                let input = if stage == "normalizer" {
                    "HHello world"
                } else {
                    "hello---world"
                };
                assert_eq!(tok.encode(input, false)?.get_ids(), [2, 3]);
            }
            Ok(())
        };
        run()?;
        for (cancelled, work, allocation) in [
            (true, 1 << 20, 1 << 20),
            (false, 0, 1 << 20),
            (false, 1 << 20, 0),
        ] {
            let budget =
                ExecutionBudget::accounting(work, allocation, Arc::new(AtomicBool::new(cancelled)));
            let error = {
                let _guard = budget.enter();
                run().expect_err("bounded matcher must refuse")
            };
            let Some(fancy_regex::Error::Budget(reason)) =
                error.downcast_ref::<fancy_regex::Error>()
            else {
                panic!("{stage}: lost budget cause: {error:?}")
            };
            assert!(
                matches!(
                    (cancelled, work, reason),
                    (true, _, BudgetError::Cancelled)
                        | (false, 0, BudgetError::WorkExceeded { .. })
                        | (false, _, BudgetError::AllocationExceeded { .. })
                ),
                "{stage} {work} {allocation}: {reason:?}"
            );
            run()?;
        }
    }
    Ok(())
}

#[test]
fn sparse_fixed_padding_rounds_the_target_before_comparing_input_length() -> tokenizers::Result<()>
{
    let mut doc: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/tiny-tokenizer.json"))?;
    doc["model"]["vocab"]["[UNK]"] = 9.into();
    for (multiple, expected) in [(0, 3), (1, 3), (2, 4)] {
        doc["padding"] = serde_json::json!({"strategy":{"Fixed":3},"direction":"Left",
            "pad_to_multiple_of":multiple,"pad_id":0,"pad_type_id":4,"pad_token":"[PAD]"});
        let tok = nxrt_model_io::TokenizerProgram::from_bytes(serde_json::to_vec(&doc)?)?;
        assert_eq!(tok.encode("hello", false)?.get_ids().len(), expected);
        assert_eq!(
            tok.encode("hello world hello world hello", false)?
                .get_ids(),
            [2, 3, 2, 3, 2]
        );
    }
    Ok(())
}
