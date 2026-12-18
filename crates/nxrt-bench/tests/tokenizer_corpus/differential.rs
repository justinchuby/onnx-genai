//! Fixed seeds make failures reproducible on CI and locally.
use fastrand::Rng;
use nxrt_model_io::{TokenizationOptions, Tokenizer, TokenizerProgram, tokenizer::Encoding};
use serde_json::{Value, json};

pub(super) fn random_text(rng: &mut Rng, specials: &[&str]) -> String {
    const PIECES: &[&str] = &[
        "hello",
        " world",
        " the",
        "quick ",
        "狐狸",
        " 한글",
        "العربية",
        "क्",
        " ไทย",
        "שָ",
        "123.۴",
        "'re",
        ",",
        "\n",
        "\t",
        "  ",
        "\r\n",
        "\u{a0}",
        "e\u{301}",
        "\u{301}",
        "\u{feff}",
        "\u{200d}",
        "👩🏽‍💻",
        "𠀀",
        "\0",
        "\u{fffd}",
        "Ａ",
        "ß",
        "İ",
        "\u{b}",
        "\u{c}",
        "\u{85}",
    ];
    let mut text = String::new();
    for _ in 0..rng.u32(0..=16) {
        match rng.u8(0..10) {
            0 => text.push(rng.char(..)),
            1 | 2 => text.push_str(specials[rng.u32(0..specials.len() as u32) as usize]),
            _ => text.push_str(PIECES[rng.u32(0..PIECES.len() as u32) as usize]),
        }
    }
    text
}

pub(super) fn compare_vocabulary(
    file: &str,
    path: &std::path::Path,
    reference: &tokenizers::Tokenizer,
    runtime: &Tokenizer,
    restored: &Tokenizer,
) -> anyhow::Result<()> {
    let mut doc: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    // Explicit Unicode stripping selects the extended path with the same
    // whitespace semantics as the ordinary encoder.
    doc["added_tokens"][0]["strip_whitespace"] = "unicode".into();
    let extended = Tokenizer::from_json_bytes(&serde_json::to_vec(&doc)?, file)?;
    assert!(!extended.inner().uses_upstream_encoder());
    let specials: Vec<_> = doc["added_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["content"].as_str().unwrap())
        .collect();
    let mut rng = Rng::with_seed(0x19d3_0c81);
    for case in 0..4096 {
        let text = random_text(&mut rng, &specials);
        let options = TokenizationOptions {
            add_special: case & 1 != 0,
            parse_special: case & 2 != 0,
        };
        let opts = tokenizers::EncodeOptions::default()
            .with_add_special_tokens(options.add_special)
            .with_encode_special_tokens(!options.parse_special);
        let rows = reference
            .encode(text.as_str(), &opts)
            .wait()
            .map_err(|e| anyhow::anyhow!("{file} case {case}: {e}"))?;
        assert_eq!(rows.len(), 1);
        let expected = rows[0].ids();
        for (name, t) in [
            ("runtime", runtime),
            ("restored", restored),
            ("extended", &extended),
        ] {
            let ids = t.encode_with_options(&text, options)?;
            assert_eq!(
                ids, expected,
                "{file} {name} case={case} {options:?} {text:?}"
            );
        }
        for (skip, opts) in [
            (false, tokenizers::DecodeOptions::keep_specials()),
            (true, tokenizers::DecodeOptions::default()),
        ] {
            let decoded = reference.decode(expected, &opts).unwrap();
            for (name, t) in [
                ("runtime", runtime),
                ("restored", restored),
                ("extended", &extended),
            ] {
                let actual = if skip {
                    t.decode(expected)?
                } else {
                    t.decode_with_special_tokens(expected)?
                };
                assert_eq!(
                    actual, decoded,
                    "{file} {name} case={case} skip={skip} {text:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "run with the pinned tokenizer corpus"]
fn randomized_pairs_match_packed_features_and_errors() -> tokenizers::Result<()> {
    let mut rng = Rng::with_seed(0x5e98_0a76);
    let mut doc: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/tiny-llm/tokenizer.json"
    ))?;
    let features = |e: Encoding| (e.get_ids().to_vec(), e.type_ids(), e.attention_mask());
    let direction = |rng: &mut Rng| if rng.bool() { "Left" } else { "Right" };
    for config in 0..1024 {
        let strategy = ["LongestFirst", "OnlyFirst", "OnlySecond"][config % 3];
        doc["truncation"] = json!({"max_length":rng.usize(0..48),"strategy":strategy,
            "stride":0,"direction":direction(&mut rng)});
        let padding = if rng.bool() {
            json!({"Fixed":rng.usize(0..32)})
        } else {
            json!("BatchLongest")
        };
        doc["padding"] = json!({"strategy":padding,"direction":direction(&mut rng),
            "pad_to_multiple_of":([None,Some(0),Some(2),Some(5),Some(8)][config%5]),
            "pad_id":0,"pad_type_id":rng.u8(..),"pad_token":"<pad>"});
        let reference = TokenizerProgram::from_bytes(serde_json::to_vec(&doc)?)?;
        assert!(reference.uses_upstream_encoder());
        let mut sparse = doc.clone();
        sparse["model"]["vocab"]["tok31"] = 99.into();
        let extended = TokenizerProgram::from_bytes(serde_json::to_vec(&sparse)?)?;
        assert!(!extended.uses_upstream_encoder());
        for case in 0..96 {
            let a = random_text(&mut rng, &["<bos>", "<eos>"]);
            let b = random_text(&mut rng, &["<bos>", "<eos>"]);
            let run = |t: &TokenizerProgram| {
                if case % 4 < 2 {
                    t.encode(&a, case % 2 == 0)
                } else {
                    t.encode_pair(&a, &b, case % 2 == 0)
                }
            };
            let expected = run(&reference);
            let actual = run(&extended);
            if let Err(e) = &actual {
                assert!(e.to_string().contains(strategy), "{config} {case} {e}");
            }
            assert_eq!(
                actual.ok().map(features),
                expected.ok().map(features),
                "config={config} case={case} {a:?} {b:?} {} {}",
                doc["truncation"],
                doc["padding"]
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "run with the pinned tokenizer corpus"]
fn malformed_inputs_fail_without_unwinding() {
    let mut rng = Rng::with_seed(0x74d7_16fc);
    let valid = include_bytes!("../../../../tests/fixtures/tiny-llm/tokenizer.json");
    let template: Value = serde_json::from_slice(valid).unwrap();
    for case in 0..4096 {
        let mut bytes = valid.to_vec();
        match case % 4 {
            0 => bytes.truncate(rng.usize(0..valid.len() - 2)),
            1 => {
                bytes[rng.usize(0..valid.len())] = 0xff;
            }
            _ => {
                let mut doc = template.clone();
                let field =
                    ["model", "model/vocab", "pre_tokenizer", "post_processor"][rng.usize(0..4)];
                *doc.pointer_mut(&format!("/{field}")).unwrap() =
                    json!(random_text(&mut rng, &["[MASK]"]));
                bytes = serde_json::to_vec(&doc).unwrap();
            }
        }
        assert!(
            tokenizers::from_bytes(&bytes).is_err(),
            "upstream case {case}"
        );
        let error = Tokenizer::from_json_bytes(&bytes, "invalid corpus input")
            .err()
            .unwrap_or_else(|| panic!("accepted malformed case {case}"));
        assert!(
            error.to_string().contains("invalid corpus input"),
            "case {case}: {error}"
        );
    }
}
