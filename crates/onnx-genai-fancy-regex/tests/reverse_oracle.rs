//! Offset/capture differential against unmodified crates.io fancy-regex0.17.0,
//! not another execution of this fork or a constructed expected capture vector.
use fancy_regex::{budget::ExecutionBudget, Regex};
use std::sync::{atomic::AtomicBool, Arc};
fn strings(alphabet: &[char], length: usize, items: &mut Vec<String>, current: &mut String) {
    items.push(current.clone());
    if length == 0 {
        return;
    }
    for &value in alphabet {
        current.push(value);
        strings(alphabet, length - 1, items, current);
        current.pop();
    }
}
#[test]
fn reverse_ordered_nfa_offsets_and_every_capture_match_unmodified_fancy_regex() {
    let mut texts = Vec::new();
    strings(
        &['a', 'b', 'é', '猫', '\n'],
        4,
        &mut texts,
        &mut String::new(),
    );
    let authority = ExecutionBudget::accounting(
        10_000_000_000_000,
        8 * 1024 * 1024 * 1024,
        Arc::new(AtomicBool::new(false)),
    );
    let _guard = authority.enter();
    let mut accepted = 0;
    let mut rejected = 0;
    for pattern in [
        r"(?<=a+)b",
        r"(?<!a+)b",
        r"(?<=(a+))b",
        r"(?<=(a+?))b",
        r"(?<=(a|aa)+)b",
        r"(?<=(aa|a)+)b",
        r"(?<=a*?)b",
        r"(?<=(a+))b\1",
        r"(?<=(a+?))b\1",
        r"(?<=\ba+)b",
        r"(?<=\Ba+)b",
        r"(?<=\bé+)a",
        r"(?<=猫+)a",
        r"(?m)(?<=^a+)b",
        r"(?m)(?<=a+$)\n",
        r"(?<=\Aa+)b",
        r"(?<=a+\z)b",
        r"(?<=a+\b)b",
        r"(?<=a+\B)b",
        r"(?<!(a+))b",
        r"(?<=(a+))(b)(a*)",
        r"(?<=(a+|b+))猫",
    ] {
        let expected = upstream_fancy_regex::Regex::new(pattern);
        let actual = Regex::new(pattern);
        let (expected, actual) = match (expected, actual) {
            (Ok(expected), Ok(actual)) => {
                accepted += 1;
                (expected, actual)
            }
            (
                Err(upstream_fancy_regex::Error::CompileError(_)),
                Err(fancy_regex::Error::CompileError(_)),
            ) => {
                rejected += 1;
                continue;
            }
            (expected, actual) => panic!(
                "compile parity changed for {:?}: upstream={:?}, maintained={:?}",
                pattern, expected, actual
            ),
        };
        for text in &texts {
            let expected = expected
                .captures_iter(text)
                .map(|item| {
                    item.unwrap()
                        .iter()
                        .map(|part| part.map(|m| (m.start(), m.end())))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let actual = actual
                .captures_iter(text)
                .map(|item| {
                    item.unwrap()
                        .iter()
                        .map(|part| part.map(|m| (m.start(), m.end())))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            assert_eq!(actual, expected, "pattern={pattern:?} text={text:?}");
        }
    }
    assert_eq!(
        (accepted, rejected),
        (15, 7),
        "independent accepted and rejected pattern inventory changed"
    );
}
