//! Unicode Lu/Ll behavior through the actual tokenizer Split and model IDs.
//! Expected segments are independent Python Unicode 17.0 category observations,
//! not output copied from this runtime's regex. These stable characters do not
//! establish complete Unicode-17 coverage or arbitrary llama.cpp tokenizer parity.
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{SplitDelimiterBehavior, Tokenizer};

const PATTERN: &str = r"\p{Lu}+|\p{Ll}+|[^\p{Lu}\p{Ll}]+";

fn tokenizer(segments: &[&str], input: &str, invert: bool) -> Tokenizer {
    let mut vocab = segments
        .iter()
        .enumerate()
        .map(|(index, text)| ((*text).to_owned(), index as u32 + 1))
        .collect::<ahash::AHashMap<_, _>>();
    vocab.insert("[UNK]".into(), 0);
    // A tokenizer which bypasses Split returns this real token, not expected IDs.
    vocab.insert(input.to_owned(), 100);
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(
        Split::new(
            SplitPattern::Regex(PATTERN.into()),
            SplitDelimiterBehavior::Isolated,
            invert,
        )
        .unwrap(),
    ));
    tokenizer
}

fn check(input: &str, segments: &[&str], offsets: &[(usize, usize)]) {
    let expected_ids: Vec<u32> = (1..=segments.len() as u32).collect();
    for invert in [false, true] {
        let direct = tokenizer(segments, input, invert);
        let json = direct.to_string(false).unwrap();
        // Public tokenizer.json loading must exercise the same compiled Pattern.
        let loaded = Tokenizer::from_bytes(json.as_bytes()).unwrap();
        for tokenizer in [&direct, &loaded] {
            let encoded = tokenizer.encode(input, false).unwrap();
            assert_eq!(encoded.get_ids(), expected_ids, "invert={invert}");
            assert_eq!(encoded.get_tokens(), segments, "invert={invert}");
            assert_eq!(encoded.get_offsets(), offsets, "invert={invert}");
        }
        let mut unsplit = direct.clone();
        unsplit.with_pre_tokenizer(None::<Split>);
        assert_eq!(unsplit.encode(input, false).unwrap().get_ids(), [100]);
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
