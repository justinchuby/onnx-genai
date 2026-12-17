//! Bounded common subset of Python PEFT suffix expressions, not model discovery.
use super::{MemoryGovernor, MemoryLease};
use anyhow::{Context, ensure};
use regex_syntax::ast::{self, Ast};
use serde_json::Value;

const PROGRAM_BYTES: usize = 64 * 1024;
const KEY_BYTES: usize = 4096;

pub(super) struct Patterns<'a, T> {
    entries: Vec<Entry<'a, T>>,
    _lease: Option<MemoryLease>,
}

struct Entry<'a, T> {
    key: &'a str,
    expression: regex::bytes::Regex,
    value: T,
    // Drop compiled storage before releasing its opaque bounded allocation grant.
    _lease: MemoryLease,
}

impl<'a, T: Copy> Patterns<'a, T> {
    pub(super) fn parse(
        value: Option<&'a Value>,
        field: &str,
        authority: &dyn MemoryGovernor,
        parse_value: impl Fn(&Value) -> Option<T>,
    ) -> anyhow::Result<Self> {
        let Some(value) = value else {
            return Ok(Self {
                entries: Vec::new(),
                _lease: None,
            });
        };
        let map = value.as_object().with_context(|| {
            format!("PEFT {field} must be an ordered JSON object; use {{}} for global defaults")
        })?;
        let bytes = map
            .len()
            .checked_mul(std::mem::size_of::<Entry<'a, T>>())
            .context("PEFT pattern descriptor budget overflow")?;
        let lease = if map.is_empty() {
            None
        } else {
            Some(reserve(authority, bytes)?)
        };
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(map.len())
            .context("allocate admitted PEFT pattern descriptors")?;
        for (key, value) in map {
            let context = || {
                format!(
                    "PEFT {field} key {key:?} is outside the bounded Python-compatible ASCII regex subset; use a supported suffix expression (no lookaround/backreferences, flags, named groups or class set operations), or export resolved binding values with empty pattern maps"
                )
            };
            let value = parse_value(value).with_context(|| format!(
                "PEFT {field}[{key:?}]={value} must be {}; correct this source configuration and its authoritative binding",
                if field == "rank_pattern" { "a positive supported integer" } else { "a finite nonzero number" }
            ))?;
            ensure!(
                key.is_ascii() && key.len() <= KEY_BYTES && !key.contains("{,"),
                "{}; keys must be ASCII and at most {KEY_BYTES} bytes; write {{0,n}} instead of {{,n}}",
                context()
            );
            // Reserve before parsing/compiling. Bounds include AST, program, lazy DFA
            // and compilation scratch; no backtracking engine or unbounded cache.
            let budget = PROGRAM_BYTES
                .checked_mul(8)
                .and_then(|n| key.len().checked_mul(256).and_then(|k| n.checked_add(k)))
                .context("PEFT regex compilation budget overflow")?;
            let grant = reserve(authority, budget).with_context(|| format!(
                "admit PEFT {field} key {key:?}; simplify the rule set or increase host capacity"
            ))?;
            let ast = ast::parse::ParserBuilder::new()
                .nest_limit(64)
                .build()
                .parse(key)
                .with_context(context)?;
            ensure!(compatible(&ast), "{}", context());
            // PEFT re.match uses this wrapper, including its optional dotted
            // prefix and final anchor. Explicit start is needed for Rust is_match.
            // Byte regex prevents implicit Unicode tables; resolve admits only
            // ASCII names, so this retains Python's character-match semantics.
            let expression = regex::bytes::RegexBuilder::new(&format!("^(.*\\.)?({key})$"))
                .unicode(false)
                .nest_limit(68)
                .size_limit(PROGRAM_BYTES)
                .dfa_size_limit(PROGRAM_BYTES)
                .build()
                .with_context(context)?;
            entries.push(Entry {
                key,
                expression,
                value,
                _lease: grant,
            });
        }
        Ok(Self {
            entries,
            _lease: lease,
        })
    }

    pub(super) fn resolve(&self, module: &str, field: &str, default: T) -> anyhow::Result<T> {
        if self.entries.is_empty() {
            return Ok(default);
        }
        ensure!(
            !module.is_empty()
                && module.is_ascii()
                && !module.bytes().any(|b| b.is_ascii_control()),
            "PEFT {field} cannot match key {:?} against target module {module:?}: nonempty patterns require nonempty ASCII names without control characters for Python-equivalent matching; export resolved explicit binding values with empty pattern maps",
            self.entries[0].key
        );
        // get_pattern_key returns the current module when no regex matches;
        // dict.get then still performs an exact-key lookup before the default.
        Ok(self
            .entries
            .iter()
            .find(|e| e.expression.is_match(module.as_bytes()))
            .or_else(|| self.entries.iter().find(|e| e.key == module))
            .map_or(default, |e| e.value))
    }
}

fn reserve(authority: &dyn MemoryGovernor, bytes: usize) -> anyhow::Result<MemoryLease> {
    authority
        .reserve(
            onnx_runtime_memory_api::Tier::Host,
            u64::try_from(bytes)?,
            super::super::Holder::CpuDerivedWeights.role(),
            super::super::Holder::CpuDerivedWeights.id(),
        )
        .context("reserve bounded PEFT pattern memory; simplify patterns or increase host capacity")
}

fn literal(literal: &ast::Literal) -> bool {
    literal.c.is_ascii()
        && !matches!(
            literal.kind,
            ast::LiteralKind::Octal | ast::LiteralKind::HexBrace(_)
        )
}

fn class(item: &ast::ClassSetItem) -> bool {
    match item {
        ast::ClassSetItem::Literal(l) => literal(l),
        ast::ClassSetItem::Range(r) => literal(&r.start) && literal(&r.end),
        ast::ClassSetItem::Perl(_) => true,
        ast::ClassSetItem::Union(u) => u.items.iter().all(class),
        _ => false,
    }
}

fn compatible(ast: &Ast) -> bool {
    match ast {
        Ast::Empty(_) | Ast::Dot(_) | Ast::ClassPerl(_) => true,
        Ast::Literal(l) => literal(l),
        Ast::Assertion(a) => matches!(
            a.kind,
            ast::AssertionKind::StartLine
                | ast::AssertionKind::EndLine
                | ast::AssertionKind::StartText
                | ast::AssertionKind::WordBoundary
                | ast::AssertionKind::NotWordBoundary
        ),
        Ast::ClassBracketed(c) => match &c.kind {
            ast::ClassSet::Item(i) => class(i),
            _ => false,
        },
        Ast::Repetition(r) => !matches!(&*r.ast, Ast::Repetition(_)) && compatible(&r.ast),
        Ast::Group(g) => {
            (match &g.kind {
                ast::GroupKind::CaptureIndex(_) => true,
                ast::GroupKind::NonCapturing(flags) => flags.items.is_empty(),
                _ => false,
            }) && compatible(&g.ast)
        }
        Ast::Alternation(a) => a.asts.iter().all(compatible),
        Ast::Concat(c) => c.asts.iter().all(compatible),
        _ => false,
    }
}
