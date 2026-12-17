//! Ordered, anchored reverse Thompson simulation. There is no opaque DFA
//! cache pool: each operation owns its concrete state/edge-bounded workspace.
use crate::{budget, Result};
use regex_automata::{
    nfa::thompson::{self, State, WhichCaptures, NFA},
    util::primitives::StateID,
};

#[derive(Debug)]
pub(crate) struct ReverseNfa {
    nfa: NFA,
    closure_capacity: usize,
}
impl ReverseNfa {
    pub(crate) fn visit_immutable_allocations(&self, visitor: &mut impl FnMut(*const u8, usize)) {
        self.nfa.visit_retained_allocations(visitor);
    }

    pub(crate) fn compile(pattern: &str) -> Result<Self> {
        let mut config = thompson::Config::new()
            .reverse(true)
            .which_captures(WhichCaptures::None);
        if let Some(cap) = budget::delegate_cap() {
            budget::compile_envelope(pattern.len(), cap)?;
            config = config.nfa_size_limit(Some(cap));
        }
        let nfa = NFA::compiler()
            .configure(config)
            .build(pattern)
            .map_err(budget::thompson_error)?;
        let mut edges = 0usize;
        for state in nfa.states() {
            budget::work(1)?;
            let count = match state {
                State::Union { alternates } => alternates.len(),
                State::BinaryUnion { .. } => 2,
                State::Capture { .. } | State::Look { .. } => 1,
                _ => 0,
            };
            edges = edges.checked_add(count).ok_or_else(budget::overflow)?;
        }
        let closure_capacity = nfa
            .states()
            .len()
            .checked_add(edges)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(budget::overflow)?;
        Ok(Self {
            nfa,
            closure_capacity,
        })
    }
    /// Every assertion sees the original full haystack. Reversal reverses the
    /// Look tags, not the Unicode scalar spelling or the real BOS/EOI context.
    pub(crate) fn search(&self, text: &str, end: usize) -> Result<Option<usize>> {
        let states = self.nfa.states().len();
        let mut owners = [None, None, None, None];
        let mut current = Vec::<StateID>::new();
        let mut next = Vec::<StateID>::new();
        let mut stack = Vec::<StateID>::new();
        let mut seen = Vec::<bool>::new();
        budget::reserve_vec(&mut current, &mut owners[0], states)?;
        budget::reserve_vec(&mut next, &mut owners[1], states)?;
        budget::reserve_vec(&mut stack, &mut owners[2], self.closure_capacity)?;
        budget::reserve_vec(&mut seen, &mut owners[3], states)?;
        seen.resize(states, false);
        current.push(self.nfa.start_anchored());
        let mut cursor = end;
        let mut candidate = None;
        loop {
            budget::work(states)?;
            seen.fill(false);
            stack.clear();
            stack.extend(current.drain(..).rev());
            while let Some(id) = stack.pop() {
                budget::work(1)?;
                if core::mem::replace(&mut seen[id.as_usize()], true) {
                    continue;
                }
                match self.nfa.state(id) {
                    State::Union { alternates } => stack.extend(alternates.iter().rev().copied()),
                    State::BinaryUnion { alt1, alt2 } => {
                        stack.push(*alt2);
                        stack.push(*alt1);
                    }
                    State::Capture { next, .. } => stack.push(*next),
                    State::Look { look, next } => {
                        if self
                            .nfa
                            .look_matcher()
                            .matches(look.reversed(), text.as_bytes(), cursor)
                        {
                            stack.push(*next);
                        }
                    }
                    State::Match { .. } => {
                        candidate = Some(cursor);
                        // Only higher priority live consuming threads may replace
                        // this match; lower priority alternatives are discarded.
                        stack.clear();
                        break;
                    }
                    State::Fail => {}
                    _ => current.push(id),
                }
            }
            if current.is_empty() || cursor == 0 {
                return Ok(candidate);
            }
            let byte = text.as_bytes()[cursor - 1];
            for id in current.drain(..) {
                budget::work(1)?;
                let target = match self.nfa.state(id) {
                    State::ByteRange { trans } if trans.start <= byte && byte <= trans.end => {
                        Some(trans.next)
                    }
                    State::Sparse(trans) => trans.matches_byte(byte),
                    State::Dense(trans) => trans.matches_byte(byte),
                    _ => None,
                };
                if let Some(id) = target {
                    next.push(id);
                }
            }
            core::mem::swap(&mut current, &mut next);
            cursor -= 1;
        }
    }
}
