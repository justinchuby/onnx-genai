//! Unicode Lu/Ll behavior through the actual tokenizer Split and model IDs.
//! Expected segments are independent Python Unicode 17.0 category observations,
//! not output copied from this runtime's regex. These stable characters do not
//! establish complete Unicode-17 coverage or arbitrary llama.cpp tokenizer parity.
use serde_json::json;
use tokenizers::{
    EncodeOptions,
    pipeline::{PreTokenize, PreTokenizerScratch},
};

const PATTERN: &str = r"\p{Lu}+|\p{Ll}+|[^\p{Lu}\p{Ll}]+";

fn check(input: &str, segments: &[&str], offsets: &[(usize, usize)]) {
    let expected_ids: Vec<u32> = (1..=segments.len() as u32).collect();
    for invert in [false, true] {
        let mut vocab = json!({"[UNK]":0});
        for (i, text) in segments.iter().enumerate() {
            vocab[*text] = (i + 1).into();
        }
        vocab[input] = (segments.len() + 1).into();
        let mut doc = json!({"version":"1.0","model":{"type":"WordLevel","vocab":vocab,"unk_token":"[UNK]"},
            "pre_tokenizer":{"type":"Split","pattern":{"Regex":PATTERN},"behavior":"Isolated","invert":invert}});
        let direct = tokenizers::from_str(&doc.to_string()).unwrap();
        let loaded = tokenizers::from_json(&tokenizers::to_json(&direct).unwrap()).unwrap();
        for tokenizer in [&direct, &loaded] {
            let rows = tokenizer
                .encode(input, &EncodeOptions::no_specials())
                .wait()
                .unwrap();
            assert_eq!(rows[0].ids(), expected_ids);
            let mut spans = Vec::new();
            tokenizer
                .get_pre_tokenizer()
                .pre_tokenize(input, &mut PreTokenizerScratch::default(), &mut spans)
                .unwrap();
            let actual: Vec<_> = spans
                .iter()
                .map(|s| (s.start as usize, s.end as usize))
                .collect();
            assert_eq!(actual, offsets);
            assert_eq!(
                actual
                    .iter()
                    .map(|&(a, b)| &input[a..b])
                    .collect::<Vec<_>>(),
                segments
            );
        }
        doc["pre_tokenizer"] = json!(null);
        let unsplit = tokenizers::from_str(&doc.to_string()).unwrap();
        assert_eq!(
            unsplit
                .encode(input, &EncodeOptions::no_specials())
                .wait()
                .unwrap()[0]
                .ids(),
            [segments.len() as u32 + 1]
        );
    }
}

#[test]
fn unicode_lu_ll_split_produces_actual_token_ids_and_utf8_offsets() {
    check(
        "ABéωЖжǅßKø汉🙂\u{0345}",
        &["AB", "éω", "Ж", "ж", "ǅ", "ß", "K", "ø", "汉🙂\u{0345}"],
        &[
            (0, 2),
            (2, 6),
            (6, 8),
            (8, 10),
            (10, 12),
            (12, 14),
            (14, 17),
            (17, 19),
            (19, 28),
        ],
    );
}

#[test]
fn unicode_titlecase_and_other_lowercase_mark_remain_outside_lu_ll() {
    // U+01C5 is Lt: an uppercase mapping does not make its category Lu.
    // U+0345 is Mn with Other_Lowercase, although char::is_lowercase is true.
    // General categories Lu/Ll must not be approximated with those properties.
    check(
        "ABǅ\u{0345}cd",
        &["AB", "ǅ\u{0345}", "cd"],
        &[(0, 2), (2, 6), (6, 8)],
    );
}
