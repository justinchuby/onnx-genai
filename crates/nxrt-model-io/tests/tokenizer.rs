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
    hf_tokenizers::canonicalize_value(&mut doc).unwrap();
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
