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
    // Generated independently with the fixture manifest's llama.cpp revision.
    // Load vocab_only and call llama_tokenize on each UTF-8 byte slice with
    // the two flags below. SHA-256 covers the u32 LE length followed by u32
    // LE IDs for each case in order, including empty encodings.
    use sha2::{Digest, Sha256};
    for (name, count, reference, decode_reference) in [
        (
            "gpt-2",
            46,
            "879a58a8e161843893e6a93340935800564ef3048694d4012502fbd09d44aedf",
            "56af1f5ca415b58ae20bb73835fc5dca6a5700a797ab9c8bbb4280094f954154",
        ),
        (
            "llama-spm",
            46,
            "4588de7fe9b76e4ce715590261f724a31301ac9c09e2eccb674ae88336269105",
            "6fad71e90b8007575a9f88506022039b338e14ada703dda86c66dad7afddc400",
        ),
        (
            "bert-bge",
            46,
            "3fa677bb59d5be677bd027a98c5029a3b9fa85d4c123c1dc4b93925d2e0ea914",
            "c061acdd42986b2057b4d902a3319e6de1e313dc13ff9ad4dfde9ecfcd00a837",
        ),
        (
            "qwen35",
            50,
            "456a71b889471fa900f80ba6b655e2196b657b48eae901b6ef48626ebfe2c355",
            "7eda63fc1cab19de2e596c8a8eff35b9ca408b498a46cccae264ff825c015a7d",
        ),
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
        // llama_detokenize, length-prefixed UTF-8 bytes (u32 LE).
        // Single IDs keep specials. For random sequences, skip then keep.
        let add_text = |hash: &mut Sha256, text: &str| {
            hash.update(u32::try_from(text.len()).unwrap().to_le_bytes());
            hash.update(text.as_bytes());
        };
        if name == "bert-bge" {
            for tokenizer in [&runtime, &restored] {
                let raw = tokenizer
                    .inner()
                    .clone()
                    .into_raw_encoder()
                    .map_err(anyhow::Error::from_boxed)?;
                for text in [
                    "a",
                    " a",
                    "a a",
                    "hello world",
                    " hello world",
                    "[MASK] a",
                    "[MASK]a",
                    "a.b",
                    "a, b",
                    "一",
                    " 一",
                    "一二",
                    "a中b",
                ] {
                    let ids = raw.encode(text, false).map_err(anyhow::Error::from_boxed)?;
                    assert_eq!(
                        tokenizer.decode_with_special_tokens(ids.get_ids())?,
                        text,
                        "raw WordPiece {text:?}"
                    );
                }
                assert_eq!(
                    tokenizer
                        .inner()
                        .encode("a", false)
                        .map_err(anyhow::Error::from_boxed)?
                        .get_ids(),
                    [1037]
                );
            }
            let mut pieces = Sha256::new();
            for id in 0..30_522 {
                let text = runtime.decode_with_special_tokens(&[id])?;
                assert_eq!(
                    restored.decode_with_special_tokens(&[id])?,
                    text,
                    "{name} id={id}"
                );
                add_text(&mut pieces, &text);
            }
            assert_eq!(
                format!("{:x}", pieces.finalize()),
                "8ad0660f6ac0d1a44c226e611105fe3ee117ed72747f4d419fbf7aca67d45886",
                "single-token BERT pieces differ from llama_detokenize"
            );
        }
        let mut decoded = Sha256::new();
        let mut digest = Sha256::new();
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
            digest.update(u32::try_from(ids.len())?.to_le_bytes());
            for id in &ids {
                digest.update(id.to_le_bytes());
            }
            assert_eq!(
                restored.encode_with_options(&text, opts)?,
                ids,
                "{name} {case} {text:?}"
            );
            let skipped = runtime.decode(&ids)?;
            let kept = runtime.decode_with_special_tokens(&ids)?;
            assert_eq!(restored.decode(&ids)?, skipped, "{name} {case} {text:?}");
            assert_eq!(
                restored.decode_with_special_tokens(&ids)?,
                kept,
                "{name} {case} {text:?}"
            );
            add_text(&mut decoded, &skipped);
            add_text(&mut decoded, &kept);
        }
        assert_eq!(
            format!("{:x}", decoded.finalize()),
            decode_reference,
            "{file} sequence decodes differ from llama_detokenize for seed 0x9ef3_ba78"
        );
        assert_eq!(
            format!("{:x}", digest.finalize()),
            reference,
            "{file} differs from llama_tokenize for seed 0x9ef3_ba78; compare IDs with the pinned reference before updating the digest"
        );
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
