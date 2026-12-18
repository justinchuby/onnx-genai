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
            .join("../../.cache/tokenizer-test-fixtures")
            .join(file);
        let runtime = nxrt_model_io::Tokenizer::from_file(&path)?;
        let reference =
            upstream_tokenizers::Tokenizer::from_file(&path).map_err(anyhow::Error::from_boxed)?;
        assert!(runtime.inner().uses_upstream_encoder(), "{file}");
        let serialized = serde_json::to_vec(runtime.inner())?;
        let restored = nxrt_model_io::Tokenizer::from_json_bytes(&serialized, file)?;
        assert_eq!(
            restored.token_id_inventory(),
            runtime.token_id_inventory(),
            "{file}"
        );
        let upstream = tokenizers::from_file(&path).map_err(|e| anyhow::anyhow!("{e}"))?;
        let canonical = tokenizers::to_json(&upstream).map_err(|e| anyhow::anyhow!("{e}"))?;
        let current = nxrt_model_io::Tokenizer::from_json_bytes(canonical.as_bytes(), file)?;
        assert!(current.inner().uses_upstream_encoder(), "{file} canonical");
        let inventory = TokenIdInventory::from_ids(upstream.get_vocab(true).map(|(_, id)| id));
        assert_eq!(&inventory, runtime.token_id_inventory(), "{file}");
        for text in [
            "",
            "hello world",
            "\r\n\t\u{a0}A\u{2003} \n\nB  ",
            "👩🏽‍💻 e\u{301} ＡＢＣ العربية १२३ ภาษาไทย",
            "[CLS][MASK] [SEP] <s></s><mask><|end_of_text|>",
            "don't I'LL we'd … 3.14!?\n\n中日한글",
            "the quick brown fox.",
            "hello, 世界!",
            "a🦀b café e\u{301} 中文 ١٢٣",
            "  Hello\tfoo\nbar  ",
            "<|begin_of_text|>hello</s>[MASK]",
        ] {
            let ids = runtime.encode_with_options(text, Default::default())?;
            assert_eq!(
                restored.encode_with_options(text, Default::default())?,
                ids,
                "{file} {text:?}"
            );
            assert_eq!(
                current.encode_with_options(text, Default::default())?,
                ids,
                "{file} {text:?} canonical"
            );
            assert_eq!(
                current.decode_with_special_tokens(&ids)?,
                runtime.decode_with_special_tokens(&ids)?,
                "{file} {text:?} canonical decode"
            );
            let added = runtime.encode_with_options(
                text,
                nxrt_model_io::TokenizationOptions {
                    add_special: true,
                    parse_special: true,
                },
            )?;
            assert_eq!(
                reference
                    .encode(text, true)
                    .map_err(anyhow::Error::from_boxed)?
                    .get_ids(),
                added,
                "{file} {text:?} with special tokens"
            );
            assert_eq!(
                reference
                    .encode(text, false)
                    .map_err(anyhow::Error::from_boxed)?
                    .get_ids(),
                ids,
                "{file} {text:?}"
            );
            assert_eq!(
                reference
                    .decode(&ids, false)
                    .map_err(anyhow::Error::from_boxed)?,
                runtime.decode_with_special_tokens(&ids)?,
                "{file} {text:?}"
            );
            assert_eq!(
                reference
                    .decode(&ids, true)
                    .map_err(anyhow::Error::from_boxed)?,
                runtime.decode(&ids)?,
                "{file} {text:?}"
            );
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
