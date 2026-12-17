//! Model-load-only projection of the actual accepted AST into ordered regular
//! instructions. VM representation is not a proof of nonregular semantics.
//! Capture erasure is valid only after the whole tree excludes every construct
//! which can inspect captures, control backtracking or change match boundaries.
use crate::{budget, Assertion, Expr, Result};
use regex_automata::nfa::thompson::NFA;

pub(crate) fn prepare(expr: &Expr, size_limit: Option<usize>) -> Result<Option<NFA>> {
    budget::assert_compilation_allowed()?;
    let mut cooked = String::new();
    if !render(expr, &mut cooked) {
        return Ok(None);
    }
    let mut compiler = NFA::compiler();
    if let Some(limit) = size_limit {
        compiler.configure(NFA::config().nfa_size_limit(Some(limit)));
    }
    compiler
        .build(&cooked)
        .map(Some)
        .map_err(budget::thompson_error)
}
fn render(expr: &Expr, out: &mut String) -> bool {
    match expr {
        Expr::Empty => {}
        Expr::Any { newline } => out.push_str(if *newline { "(?s:.)" } else { "(?-s:.)" }),
        Expr::Literal { val, casei } => {
            if *casei {
                out.push_str("(?i:");
            }
            crate::push_quoted(out, val);
            if *casei {
                out.push(')');
            }
        }
        Expr::Delegate { inner, casei, .. } => {
            out.push_str(if *casei { "(?i:" } else { "(?:" });
            out.push_str(inner);
            out.push(')');
        }
        Expr::Assertion(assertion) => out.push_str(match assertion {
            Assertion::StartText => r"\A",
            Assertion::EndText => r"\z",
            Assertion::StartLine { crlf: false } => r"(?m:^)",
            Assertion::StartLine { crlf: true } => r"(?mR:^)",
            Assertion::EndLine { crlf: false } => r"(?m:$)",
            Assertion::EndLine { crlf: true } => r"(?mR:$)",
            Assertion::WordBoundary => r"\b",
            Assertion::NotWordBoundary => r"\B",
            Assertion::LeftWordBoundary => r"\b{start}",
            Assertion::LeftWordHalfBoundary => r"\b{start-half}",
            Assertion::RightWordBoundary => r"\b{end}",
            Assertion::RightWordHalfBoundary => r"\b{end-half}",
        }),
        Expr::Concat(children) | Expr::Alt(children) => {
            out.push_str("(?:");
            for (index, child) in children.iter().enumerate() {
                if index > 0 && matches!(expr, Expr::Alt(_)) {
                    out.push('|');
                }
                if !render(child, out) {
                    return false;
                }
            }
            out.push(')');
        }
        Expr::Group(child) => {
            out.push_str("(?:");
            if !render(child, out) {
                return false;
            }
            out.push(')');
        }
        Expr::Repeat {
            child,
            lo,
            hi,
            greedy,
        } => {
            out.push_str("(?:");
            if !render(child, out) {
                return false;
            }
            out.push_str("){");
            crate::push_usize(out, *lo);
            if lo != hi {
                out.push(',');
                if *hi != usize::MAX {
                    crate::push_usize(out, *hi);
                }
            }
            out.push('}');
            if !*greedy {
                out.push('?');
            }
        }
        // These nodes require the unchanged authoritative VM. In particular,
        // atomic/possessive choices cannot be erased merely because their
        // accepted language happens to be regular.
        _ => return false,
    }
    true
}
