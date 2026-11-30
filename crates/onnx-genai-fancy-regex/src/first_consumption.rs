//! Conservative first-consumption summary of the actual accepted compiler AST.
use crate::Expr;
use regex_syntax::hir::{Class, Hir, HirKind};
#[derive(Clone, Copy, Debug)]
pub(crate) struct FirstConsumption {
    bits: [u64; 4],
    nullable: bool,
}
impl FirstConsumption {
    fn empty() -> Self {
        Self {
            bits: [0; 4],
            nullable: true,
        }
    }
    fn unknown() -> Self {
        Self {
            bits: [u64::MAX; 4],
            nullable: true,
        }
    }
    fn any() -> Self {
        Self {
            bits: [u64::MAX; 4],
            nullable: false,
        }
    }
    fn insert(&mut self, b: u8) {
        self.bits[usize::from(b) / 64] |= 1u64 << (usize::from(b) % 64);
    }
    fn union(&mut self, other: Self) {
        for (a, b) in self.bits.iter_mut().zip(other.bits) {
            *a |= b;
        }
    }
    pub(crate) fn can_start(&self, b: u8) -> bool {
        self.bits[usize::from(b) / 64] & (1u64 << (usize::from(b) % 64)) != 0
    }
    pub(crate) fn nonnullable(&self) -> bool {
        !self.nullable
    }
}
pub(crate) fn prepare(expr: &Expr) -> Option<FirstConsumption> {
    if !origin_independent(expr) {
        return None;
    }
    Some(first(expr))
}
fn origin_independent(expr: &Expr) -> bool {
    match expr {
        Expr::KeepOut
        | Expr::ContinueFromPreviousMatchEnd
        | Expr::SubroutineCall(_)
        | Expr::UnresolvedNamedSubroutineCall { .. }
        | Expr::BackrefWithRelativeRecursionLevel { .. } => false,
        Expr::Concat(xs) | Expr::Alt(xs) => xs.iter().all(origin_independent),
        Expr::Group(x)
        | Expr::AtomicGroup(x)
        | Expr::LookAround(x, _)
        | Expr::Repeat { child: x, .. } => origin_independent(x),
        Expr::Conditional {
            condition,
            true_branch,
            false_branch,
        } => {
            origin_independent(condition)
                && origin_independent(true_branch)
                && origin_independent(false_branch)
        }
        Expr::Empty
        | Expr::Any { .. }
        | Expr::Assertion(_)
        | Expr::Literal { .. }
        | Expr::Delegate { .. }
        | Expr::Backref { .. }
        | Expr::BackrefExistsCondition(_) => true,
    }
}
fn first(expr: &Expr) -> FirstConsumption {
    match expr {
        Expr::Empty
        | Expr::Assertion(_)
        | Expr::LookAround(_, _)
        | Expr::BackrefExistsCondition(_) => FirstConsumption::empty(),
        Expr::Any { .. } => FirstConsumption::any(),
        Expr::Literal { val, casei: false } => {
            let mut r = FirstConsumption::empty();
            if let Some(&b) = val.as_bytes().first() {
                r.insert(b);
                r.nullable = false;
            }
            r
        }
        Expr::Literal { val, casei: true } => regex_syntax::ParserBuilder::new()
            .case_insensitive(true)
            .build()
            .parse(&crate::escape(val))
            .map_or(FirstConsumption::unknown(), |h| hir_first(&h)),
        Expr::Delegate { inner, casei, .. } => regex_syntax::ParserBuilder::new()
            .case_insensitive(*casei)
            .build()
            .parse(inner)
            .map_or(FirstConsumption::unknown(), |h| hir_first(&h)),
        Expr::Group(x) | Expr::AtomicGroup(x) => first(x),
        Expr::Concat(xs) => {
            let mut r = FirstConsumption::empty();
            for x in xs {
                let child = first(x);
                r.union(child);
                r.nullable &= child.nullable;
                if !r.nullable {
                    break;
                }
            }
            r
        }
        Expr::Alt(xs) => {
            let mut r = FirstConsumption::empty();
            r.nullable = false;
            for x in xs {
                let child = first(x);
                r.union(child);
                r.nullable |= child.nullable;
            }
            r
        }
        Expr::Repeat { child, lo, .. } => {
            let mut r = first(child);
            r.nullable |= *lo == 0;
            r
        }
        _ => FirstConsumption::unknown(),
    }
}
fn hir_first(h: &Hir) -> FirstConsumption {
    match h.kind() {
        HirKind::Empty | HirKind::Look(_) => FirstConsumption::empty(),
        HirKind::Literal(l) => {
            let mut r = FirstConsumption::empty();
            if let Some(&b) = l.0.first() {
                r.insert(b);
                r.nullable = false;
            }
            r
        }
        HirKind::Class(c) => {
            let mut r = FirstConsumption::empty();
            r.nullable = false;
            match c {
                Class::Bytes(c) => {
                    for range in c.iter() {
                        for b in range.start()..=range.end() {
                            r.insert(b);
                        }
                    }
                }
                Class::Unicode(c) => {
                    for range in c.iter() {
                        let low = range.start() as u32;
                        let high = range.end() as u32;
                        for b in 0u8..=255 {
                            let span = match b {
                                0..=127 => Some((u32::from(b), u32::from(b))),
                                0xc2..=0xdf => {
                                    let l = u32::from(b & 31) << 6;
                                    Some((l, l + 63))
                                }
                                0xe0..=0xef => {
                                    let l = u32::from(b & 15) << 12;
                                    Some((l.max(0x800), (l + 4095).min(0xffff)))
                                }
                                0xf0..=0xf4 => {
                                    let l = u32::from(b & 7) << 18;
                                    Some((l.max(0x10000), (l + 0x3ffff).min(0x10ffff)))
                                }
                                _ => None,
                            };
                            if span.is_some_and(|(a, z)| a <= high && z >= low) {
                                r.insert(b);
                            }
                        }
                    }
                }
            }
            r
        }
        HirKind::Capture(c) => hir_first(&c.sub),
        HirKind::Repetition(rep) => {
            let mut r = hir_first(&rep.sub);
            r.nullable |= rep.min == 0;
            r
        }
        HirKind::Concat(xs) => {
            let mut r = FirstConsumption::empty();
            for x in xs {
                let child = hir_first(x);
                r.union(child);
                r.nullable &= child.nullable;
                if !r.nullable {
                    break;
                }
            }
            r
        }
        HirKind::Alternation(xs) => {
            let mut r = FirstConsumption::empty();
            r.nullable = false;
            for x in xs {
                let child = hir_first(x);
                r.union(child);
                r.nullable |= child.nullable;
            }
            r
        }
    }
}
