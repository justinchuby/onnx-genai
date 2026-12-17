//! Allocation-free bound from the exact canonical tokenizer JSON source.
//! Each decoded JSON string is no longer in UTF-8 than its encoded source
//! spelling: escapes and UTF-16 surrogate pairs only shorten that spelling.
//! Canonical tokenizer parsing validates the JSON; this is a byte-length scan,
//! not an alternate tokenizer parser or a semantic model-family classifier.
pub(super) fn maximum(source: &[u8]) -> usize {
    let (mut inside, mut escaped, mut current, mut maximum) = (false, false, 0usize, 0usize);
    for &byte in source {
        if !inside {
            if byte == b'"' {
                inside = true;
                current = 0;
            }
            continue;
        }
        if !escaped && byte == b'"' {
            maximum = maximum.max(current);
            inside = false;
            continue;
        }
        current += 1;
        if escaped {
            escaped = false;
        } else if byte == b'\\' {
            escaped = true;
        }
    }
    maximum
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn json_string_bound_includes_escaped_quotes_surrogates_and_utf8_without_allocation() {
        let source = br#"{"x":"a\\\"b","long":"\uD83D\uDE42"}"#;
        let value: serde_json::Value = serde_json::from_slice(source).unwrap();
        let bound = maximum(source);
        assert_eq!(bound, 12);
        assert!(
            value
                .as_object()
                .unwrap()
                .values()
                .all(|value| value.as_str().unwrap().len() <= bound)
        );
    }
}
