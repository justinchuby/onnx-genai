use nxrt_bench::encode_prompt;
use nxrt_model_io::TokenIdInventory;
use std::path::Path;

#[test]
#[ignore = "prepare pinned fixtures with python3 .github/scripts/prepare_tokenizer_test_fixtures.py"]
fn upstream_matches_runtime_on_pinned_hugging_face_tokenizers() -> anyhow::Result<()> {
    for file in [
        "llama-3-tokenizer.json",
        "roberta.json",
        "albert-base-v1-tokenizer.json",
        "bert-wiki.json",
        "tokenizer-wiki.json",
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../nxrt-tokenizers/data")
            .join(file);
        let runtime = nxrt_model_io::Tokenizer::from_file(&path)?;
        let upstream = tokenizers::from_file(&path).map_err(|e| anyhow::anyhow!("{e}"))?;
        let inventory = TokenIdInventory::from_ids(upstream.get_vocab(true).map(|(_, id)| id));
        assert_eq!(&inventory, runtime.token_id_inventory(), "{file}");
        for text in [
            "",
            "hello world",
            "the quick brown fox.",
            "hello, 世界!",
            "a🦀b café e\u{301} 中文 ١٢٣",
            "  Hello\tfoo\nbar  ",
            "<|begin_of_text|>hello</s>[MASK]",
        ] {
            let ids = runtime.encode_with_options(text, Default::default())?;
            assert_eq!(
                encode_prompt(&upstream, text)?.ids(),
                ids,
                "{file} {text:?}"
            );
            assert_eq!(
                upstream
                    .decode(&ids, &tokenizers::DecodeOptions::keep_specials())
                    .unwrap(),
                runtime.decode_with_special_tokens(&ids)?,
                "{file} {text:?}"
            );
            assert_eq!(
                upstream
                    .decode(&ids, &tokenizers::DecodeOptions::default())
                    .unwrap(),
                runtime.decode(&ids)?,
                "{file} {text:?}"
            );
        }
    }
    Ok(())
}
