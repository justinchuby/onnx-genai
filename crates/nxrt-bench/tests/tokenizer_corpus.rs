#[path = "tokenizer_corpus/differential.rs"]
mod differential;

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
        differential::compare_vocabulary(file, &path, &upstream, &runtime, &restored)?;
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

#[test]
#[ignore = "prepare pinned fixtures with python3 .github/scripts/prepare_tokenizer_test_fixtures.py"]
fn gguf_matches_llama_cpp_vocabulary_vectors() -> anyhow::Result<()> {
    use nxrt_metadata::TokenizerArtifactFormat;
    use nxrt_model_io::{Tokenizer, TokenizerAsset};
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.cache/tokenizer-test-fixtures");
    for (name, count) in [
        ("gpt-2", 46),
        ("llama-spm", 46),
        ("bert-bge", 46),
        ("qwen35", 50),
    ] {
        let file = format!("ggml-vocab-{name}.gguf");
        let source = TokenizerAsset {
            path: root.join(&file),
            format: TokenizerArtifactFormat::GgufVocabulary,
        };
        let runtime = source.load()?;
        let restored = Tokenizer::from_json_bytes(&serde_json::to_vec(runtime.inner())?, &file)?;
        assert_eq!(
            restored.token_id_inventory(),
            runtime.token_id_inventory(),
            "{name}"
        );
        let mut rng = fastrand::Rng::with_seed(0x9ef3_ba78);
        for case in 0..1024 {
            let text = differential::random_text(
                &mut rng,
                &["<s>", "</s>", "<|endoftext|>", "[MASK]", "[UNK]"],
            );
            let opts = nxrt_model_io::TokenizationOptions {
                add_special: case & 1 != 0,
                parse_special: case & 2 != 0,
            };
            let ids = runtime.encode_with_options(&text, opts)?;
            assert_eq!(
                restored.encode_with_options(&text, opts)?,
                ids,
                "{name} {case} {text:?}"
            );
            assert_eq!(
                restored.decode(&ids)?,
                runtime.decode(&ids)?,
                "{name} {case} {text:?}"
            );
        }
        let cases = std::fs::read_to_string(root.join(format!("{file}.inp")))?;
        let ids = std::fs::read_to_string(root.join(format!("{file}.out")))?;
        let texts = cases.split_terminator("\n__ggml_vocab_test__\n");
        assert_eq!(texts.clone().count(), count, "{file} input count");
        assert_eq!(ids.lines().count(), count, "{file} expected ID count");
        for (text, line) in texts.zip(ids.lines()) {
            let expected = line
                .split_whitespace()
                .map(str::parse::<u32>)
                .collect::<Result<Vec<_>, _>>()?;
            for t in [&runtime, &restored] {
                assert_eq!(
                    t.encode_with_options(text, Default::default())?,
                    expected,
                    "{file} {text:?}"
                );
            }
            assert_eq!(
                runtime.decode_with_special_tokens(&expected)?,
                restored.decode_with_special_tokens(&expected)?,
                "{file} {text:?}"
            );
        }
    }
    Ok(())
}
