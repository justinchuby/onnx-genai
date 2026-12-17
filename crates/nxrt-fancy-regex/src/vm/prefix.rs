//! Prefix execution of the canonical capture-aware program. A suspension is
//! explicitly not a proof that a future accepted string exists.
use super::*;
use regex_automata::nfa::thompson::{State as NfaState, NFA};
use regex_automata::util::primitives::StateID;

/// An ordered match is publishable only when no preceding execution is waiting
/// for real input. Resource exhaustion is returned as an error, never Pending.
pub(crate) struct Observation {
    pub(crate) matched: Option<OwnedSaves>,
    pub(crate) pending_start: Option<usize>,
}
struct Buffer<T> {
    values: Vec<T>,
    owner: Option<crate::budget::AllocationOwner>,
}
impl<T> Buffer<T> {
    fn new() -> Self {
        Self {
            values: Vec::new(),
            owner: None,
        }
    }
    fn push(&mut self, value: T) -> Result<()> {
        crate::budget::reserve_vec(&mut self.values, &mut self.owner, 1)?;
        self.values.push(value);
        Ok(())
    }
}
impl<T: Clone> Buffer<T> {
    fn copy(values: &[T]) -> Result<Self> {
        crate::budget::work(values.len())?;
        let mut out = Self::new();
        crate::budget::reserve_vec(&mut out.values, &mut out.owner, values.len())?;
        out.values.extend_from_slice(values);
        Ok(out)
    }
}
struct Thread {
    state: StateID,
    slots: Buffer<usize>,
}
impl Thread {
    fn fork(&self, state: StateID) -> Result<Self> {
        Ok(Self {
            state,
            slots: Buffer::copy(&self.slots.values)?,
        })
    }
}
struct Delegated {
    matched: Option<Buffer<usize>>,
    pending: bool,
}
fn delegated(
    nfa: &NFA,
    text: &str,
    bytes: &[u8],
    start: usize,
    end: usize,
    terminal: bool,
) -> Result<Delegated> {
    let mut slots = Buffer::new();
    crate::budget::reserve_vec(
        &mut slots.values,
        &mut slots.owner,
        nfa.group_info().slot_len(),
    )?;
    slots.values.resize(nfa.group_info().slot_len(), usize::MAX);
    let mut active = Buffer::new();
    active.push(Thread {
        state: nfa.start_anchored(),
        slots,
    })?;
    let mut candidate = None;
    let mut marks = Buffer::new();
    crate::budget::reserve_vec(&mut marks.values, &mut marks.owner, nfa.states().len())?;
    marks.values.resize(nfa.states().len(), 0usize);
    let mut blocked = false;
    for at in start..=end {
        crate::budget::work(1)?;
        let generation = at.checked_add(1).ok_or_else(crate::budget::overflow)?;
        let mut stack = Buffer::new();
        while let Some(thread) = active.values.pop() {
            stack.push(thread)?;
        }
        let mut consuming = Buffer::new();
        while let Some(mut thread) = stack.values.pop() {
            crate::budget::vm_step()?;
            if marks.values[thread.state.as_usize()] == generation {
                continue;
            }
            marks.values[thread.state.as_usize()] = generation;
            match nfa.state(thread.state) {
                NfaState::Union { alternates } => {
                    for &next in alternates.iter().rev() {
                        stack.push(thread.fork(next)?)?;
                    }
                }
                NfaState::BinaryUnion { alt1, alt2 } => {
                    stack.push(thread.fork(*alt2)?)?;
                    thread.state = *alt1;
                    stack.push(thread)?;
                }
                NfaState::Capture { next, slot, .. } => {
                    thread.slots.values[slot.as_usize()] = at;
                    thread.state = *next;
                    stack.push(thread)?;
                }
                NfaState::Look { look, next } => {
                    use regex_automata::util::look::Look;
                    let unknown_right_scalar = at == text.len()
                        && bytes.len() > text.len()
                        && matches!(
                            look,
                            Look::WordUnicode
                                | Look::WordUnicodeNegate
                                | Look::WordStartUnicode
                                | Look::WordEndUnicode
                                | Look::WordEndHalfUnicode
                        );
                    let future_dependent_eof = at == bytes.len()
                        && !terminal
                        && !matches!(
                            look,
                            Look::Start
                                | Look::StartLF
                                | Look::WordStartHalfUnicode
                                | Look::WordStartHalfAscii
                        );
                    if unknown_right_scalar || future_dependent_eof {
                        blocked = true;
                    } else if nfa.look_matcher().matches(*look, bytes, at) {
                        thread.state = *next;
                        stack.push(thread)?;
                    }
                }
                NfaState::Match { .. } => {
                    candidate = Some(thread.slots);
                    break;
                }
                NfaState::Fail => {}
                _ => consuming.push(thread)?,
            }
        }
        if consuming.values.is_empty() {
            return Ok(Delegated {
                matched: candidate,
                pending: blocked,
            });
        }
        if at == end {
            return Ok(Delegated {
                matched: candidate,
                pending: blocked || (!terminal && at == bytes.len()),
            });
        }
        let byte = bytes[at];
        for mut thread in consuming.values.drain(..) {
            crate::budget::vm_step()?;
            let next = match nfa.state(thread.state) {
                NfaState::ByteRange { trans } if trans.start <= byte && byte <= trans.end => {
                    Some(trans.next)
                }
                NfaState::Sparse(trans) => trans.matches_byte(byte),
                NfaState::Dense(trans) => trans.matches_byte(byte),
                _ => None,
            };
            if let Some(next) = next {
                thread.state = next;
                active.push(thread)?;
            }
        }
        if active.values.is_empty() {
            return Ok(Delegated {
                matched: candidate,
                pending: blocked,
            });
        }
    }
    unreachable!("inclusive input cursor always returns at its real end")
}
fn fork(state: &State) -> Result<State> {
    let saves = Buffer::copy(&state.saves)?;
    Ok(State {
        saves: saves.values,
        saves_owner: saves.owner,
        stack: Vec::new(),
        oldsave: Vec::new(),
        stack_owner: None,
        oldsave_owner: None,
        nsave: 0,
        explicit_sp: state.explicit_sp,
        max_stack: state.max_stack,
        options: state.options,
    })
}
struct Evaluation {
    matched: Option<(State, usize)>,
    pending_start: Option<usize>,
}
#[derive(Clone, Copy)]
enum Priority {
    Ordered,
    Existential,
}
fn suspend(pending: &mut Option<usize>, state: &State, ix: usize) {
    let start = state
        .saves
        .first()
        .copied()
        .filter(|n| *n != usize::MAX)
        .unwrap_or(ix);
    *pending = Some(pending.map_or(start, |old| old.min(start)));
}
fn assertion_matches(assertion: Assertion, bytes: &[u8], ix: usize) -> bool {
    let look = regex_automata::util::look::LookMatcher::new();
    match assertion {
        Assertion::StartText => look.is_start(bytes, ix),
        Assertion::EndText => look.is_end(bytes, ix),
        Assertion::StartLine { crlf: false } => look.is_start_lf(bytes, ix),
        Assertion::StartLine { crlf: true } => look.is_start_crlf(bytes, ix),
        Assertion::EndLine { crlf: false } => look.is_end_lf(bytes, ix),
        Assertion::EndLine { crlf: true } => look.is_end_crlf(bytes, ix),
        Assertion::LeftWordBoundary => look.is_word_start_unicode(bytes, ix).unwrap(),
        Assertion::RightWordBoundary => look.is_word_end_unicode(bytes, ix).unwrap(),
        Assertion::LeftWordHalfBoundary => look.is_word_start_half_unicode(bytes, ix).unwrap(),
        Assertion::RightWordHalfBoundary => look.is_word_end_half_unicode(bytes, ix).unwrap(),
        Assertion::WordBoundary => look.is_word_unicode(bytes, ix).unwrap(),
        Assertion::NotWordBoundary => look.is_word_unicode_negate(bytes, ix).unwrap(),
    }
}
#[derive(Clone, Copy)]
struct Machine<'a> {
    prog: &'a Prog,
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
    terminal: bool,
}
impl Machine<'_> {
    fn evaluate(
        &self,
        mut state: State,
        mut pc: usize,
        end: usize,
        mut ix: usize,
        priority: Priority,
        depth: usize,
    ) -> Result<Evaluation> {
        let Self {
            prog,
            text,
            bytes,
            pos,
            terminal,
        } = *self;
        let mut pending_start = None;
        let base_atomic_stack = state
            .saves
            .get(state.explicit_sp)
            .copied()
            .unwrap_or(state.explicit_sp + 1);
        if depth > prog.lookarounds.len() {
            return Err(Error::RuntimeError(RuntimeError::StackOverflow));
        }
        loop {
            'branch: loop {
                crate::budget::vm_step()?;
                if pc == end {
                    return Ok(Evaluation {
                        matched: Some((state, ix)),
                        pending_start,
                    });
                }
                crate::budget::work(prog.lookarounds.len())?;
                if let Some(scope) = prog
                    .lookarounds
                    .iter()
                    .find(|scope| scope.entry == pc && (scope.negative || !scope.writes_saves))
                {
                    let assertion_priority = if scope.negative || !scope.writes_saves {
                        Priority::Existential
                    } else {
                        Priority::Ordered
                    };
                    let result = self.evaluate(
                        fork(&state)?,
                        scope.body,
                        scope.end,
                        ix,
                        assertion_priority,
                        depth + 1,
                    )?;
                    if scope.negative {
                        if result.matched.is_some() {
                            break 'branch;
                        }
                        if result.pending_start.is_some() {
                            suspend(&mut pending_start, &state, ix);
                            break 'branch;
                        }
                    } else if result.matched.is_none() {
                        if result.pending_start.is_some() {
                            suspend(&mut pending_start, &state, ix);
                        }
                        break 'branch;
                    }
                    pc = scope.after;
                    continue;
                }
                match &prog.body[pc] {
                    Insn::End => {
                        if state.get(0) > state.get(1) {
                            state.save(0, state.get(1))?;
                        }
                        return Ok(Evaluation {
                            matched: Some((state, ix)),
                            pending_start,
                        });
                    }
                    Insn::Any | Insn::AnyNoNL => {
                        if ix == text.len() {
                            if !terminal {
                                suspend(&mut pending_start, &state, ix);
                            }
                            break 'branch;
                        }
                        if matches!(prog.body[pc], Insn::AnyNoNL) && text.as_bytes()[ix] == b'\n' {
                            break 'branch;
                        }
                        ix += codepoint_len_at(text, ix);
                    }
                    Insn::Lit(value) => {
                        let end = ix
                            .checked_add(value.len())
                            .ok_or_else(crate::budget::overflow)?;
                        let available = &bytes[ix..bytes.len().min(end)];
                        crate::budget::work(available.len())?;
                        if end > bytes.len() {
                            if !terminal && value.as_bytes().starts_with(available) {
                                suspend(&mut pending_start, &state, ix);
                            }
                            break 'branch;
                        }
                        if available != value.as_bytes() {
                            break 'branch;
                        }
                        ix = end;
                    }
                    Insn::Assertion(assertion) => {
                        if ix == text.len()
                            && !terminal
                            && !matches!(
                                assertion,
                                Assertion::StartText
                                    | Assertion::StartLine { .. }
                                    | Assertion::LeftWordHalfBoundary
                            )
                        {
                            suspend(&mut pending_start, &state, ix);
                            break 'branch;
                        }
                        if ix == text.len()
                            && bytes.len() > text.len()
                            && matches!(
                                assertion,
                                Assertion::WordBoundary
                                    | Assertion::NotWordBoundary
                                    | Assertion::LeftWordBoundary
                                    | Assertion::RightWordBoundary
                                    | Assertion::RightWordHalfBoundary
                            )
                        {
                            suspend(&mut pending_start, &state, ix);
                            break 'branch;
                        }
                        if !assertion_matches(*assertion, bytes, ix) {
                            break 'branch;
                        }
                    }
                    Insn::Split(x, y) => {
                        state.push(*y, ix)?;
                        pc = *x;
                        continue;
                    }
                    Insn::Jmp(target) => {
                        pc = *target;
                        continue;
                    }
                    Insn::Save(slot) => state.save(*slot, ix)?,
                    Insn::Save0(slot) => state.save(*slot, 0)?,
                    Insn::Restore(slot) => ix = state.get(*slot),
                    Insn::RepeatGr {
                        lo,
                        hi,
                        next,
                        repeat,
                    }
                    | Insn::RepeatNg {
                        lo,
                        hi,
                        next,
                        repeat,
                    } => {
                        let count = state.get(*repeat);
                        if count == *hi {
                            pc = *next;
                            continue;
                        }
                        state.save(*repeat, count + 1)?;
                        if count >= *lo {
                            if matches!(prog.body[pc], Insn::RepeatNg { .. }) {
                                state.push(pc + 1, ix)?;
                                pc = *next;
                                continue;
                            }
                            state.push(*next, ix)?;
                        }
                    }
                    Insn::RepeatEpsilonGr {
                        lo,
                        next,
                        repeat,
                        check,
                    }
                    | Insn::RepeatEpsilonNg {
                        lo,
                        next,
                        repeat,
                        check,
                    } => {
                        let count = state.get(*repeat);
                        if count > 0 && state.get(*check) == ix {
                            pc = *next;
                            continue;
                        }
                        state.save(*repeat, count + 1)?;
                        if count >= *lo {
                            state.save(*check, ix)?;
                            if matches!(prog.body[pc], Insn::RepeatEpsilonNg { .. }) {
                                state.push(pc + 1, ix)?;
                                pc = *next;
                                continue;
                            }
                            state.push(*next, ix)?;
                        }
                    }
                    Insn::GoBack(count) => {
                        for _ in 0..*count {
                            crate::budget::work(1)?;
                            if ix == 0 {
                                break 'branch;
                            }
                            ix = prev_codepoint_ix(text, ix);
                        }
                    }
                    Insn::Backref { slot, casei } => {
                        let (lo, hi) = (state.get(*slot), state.get(*slot + 1));
                        if lo == usize::MAX || hi == usize::MAX {
                            break 'branch;
                        }
                        let value = &text[lo..hi];
                        let end = ix
                            .checked_add(value.len())
                            .ok_or_else(crate::budget::overflow)?;
                        if end > bytes.len() {
                            if !terminal {
                                let available = &bytes[ix..];
                                let equal = if *casei {
                                    !value.is_ascii()
                                        || !available.is_ascii()
                                        || value.as_bytes().get(..available.len()).is_some_and(
                                            |part| part.eq_ignore_ascii_case(available),
                                        )
                                } else {
                                    value.as_bytes().starts_with(available)
                                };
                                crate::budget::work(available.len())?;
                                if equal {
                                    suspend(&mut pending_start, &state, ix);
                                }
                            }
                            break 'branch;
                        }
                        if end > text.len() {
                            break 'branch;
                        }
                        if if *casei {
                            !matches_literal_casei(text, ix, end, value)?
                        } else {
                            !matches_literal(text, ix, end, value)?
                        } {
                            break 'branch;
                        }
                        ix = end;
                    }
                    Insn::BackrefExistsCondition(group) => {
                        if state.get(group * 2) == usize::MAX {
                            break 'branch;
                        }
                    }
                    Insn::BeginAtomic => {
                        let count = state.backtrack_count();
                        state.stack_push(count)?;
                    }
                    Insn::EndAtomic => {
                        let count = state.stack_pop()?;
                        state.backtrack_cut(count)?;
                        // A prior unsettled atomic choice can change the cut.
                        // Keep uncertainty instead of inventing a stable witness.
                        if pending_start.is_some() {
                            break 'branch;
                        }
                    }
                    Insn::Delegate(delegate) => {
                        let nfa = delegate
                            .inner
                            .reusable_nfa()
                            .ok_or(Error::Budget(crate::budget::BudgetError::UnfundedProgram))?;
                        let result = delegated(nfa, text, bytes, ix, bytes.len(), terminal)?;
                        let in_atomic = state
                            .saves
                            .get(state.explicit_sp)
                            .copied()
                            .unwrap_or(state.explicit_sp + 1)
                            > base_atomic_stack;
                        if result.pending
                            && (matches!(priority, Priority::Ordered)
                                || in_atomic
                                || delegate.capture_groups.is_some())
                        {
                            suspend(&mut pending_start, &state, ix);
                            break 'branch;
                        }
                        if let Some(slots) = result.matched {
                            if let Some(range) = delegate.capture_groups {
                                for i in 0..(range.end() - range.start()) {
                                    state
                                        .save((range.start() + i) * 2, slots.values[(i + 1) * 2])?;
                                    state.save(
                                        (range.start() + i) * 2 + 1,
                                        slots.values[(i + 1) * 2 + 1],
                                    )?;
                                }
                            }
                            ix = slots.values[1];
                        } else {
                            if result.pending {
                                suspend(&mut pending_start, &state, ix);
                            }
                            break 'branch;
                        }
                    }
                    #[cfg(feature = "variable-lookbehinds")]
                    Insn::BackwardsDelegate(delegate) => {
                        if let Some(start) = delegate.nfa.search(text, ix)? {
                            if let Some(inner) = &delegate.capture_group_extraction_inner {
                                if let Some(range) = delegate.capture_groups {
                                    let nfa = inner.reusable_nfa().ok_or(Error::Budget(
                                        crate::budget::BudgetError::UnfundedProgram,
                                    ))?;
                                    let result = delegated(nfa, text, bytes, start, ix, true)?;
                                    let Some(slots) = result.matched else {
                                        break 'branch;
                                    };
                                    for i in 0..(range.end() - range.start()) {
                                        state.save(
                                            (range.start() + i) * 2,
                                            slots.values[(i + 1) * 2],
                                        )?;
                                        state.save(
                                            (range.start() + i) * 2 + 1,
                                            slots.values[(i + 1) * 2 + 1],
                                        )?;
                                    }
                                }
                            }
                            ix = start;
                        } else {
                            break 'branch;
                        }
                    }
                    Insn::ContinueFromPreviousMatchEnd { .. } => {
                        if ix > pos {
                            break 'branch;
                        }
                    }
                    Insn::FailNegativeLookAround => {
                        unreachable!("compiler scope excludes its negative terminator")
                    }
                }
                pc += 1;
            }
            if state.stack.is_empty() {
                return Ok(Evaluation {
                    matched: None,
                    pending_start,
                });
            }
            (pc, ix) = state.pop()?;
        }
    }
}

pub(crate) fn run(
    prog: &Prog,
    text: &str,
    bytes: &[u8],
    from: usize,
    terminal: bool,
) -> Result<Observation> {
    let machine = Machine {
        prog,
        text,
        bytes,
        pos: from,
        terminal,
    };
    let result = machine.evaluate(
        State::new(prog.n_saves, usize::MAX, 0)?,
        0,
        prog.body.len(),
        from,
        Priority::Ordered,
        0,
    )?;
    Ok(Observation {
        matched: result.matched.map(|(state, _)| state.into_saves()),
        pending_start: result.pending_start,
    })
}
pub(crate) fn wrapped(
    nfa: &NFA,
    text: &str,
    bytes: &[u8],
    from: usize,
    terminal: bool,
) -> Result<Observation> {
    let mut pending_start = None;
    for start in text
        .char_indices()
        .map(|(at, _)| at)
        .chain(core::iter::once(text.len()))
        .filter(|at| *at >= from)
    {
        let result = delegated(nfa, text, bytes, start, bytes.len(), terminal)?;
        if result.pending {
            pending_start.get_or_insert(start);
        }
        if let Some(slots) = result.matched {
            return Ok(Observation {
                matched: Some(OwnedSaves {
                    values: slots.values,
                    _owner: slots.owner,
                }),
                pending_start,
            });
        }
    }
    Ok(Observation {
        matched: None,
        pending_start,
    })
}

#[cfg(test)]
mod tests {
    use crate::{
        budget::{BudgetError, ExecutionBudget},
        Regex,
    };
    use std::sync::{atomic::AtomicBool, Arc};
    fn budget(work: u64) -> Arc<ExecutionBudget> {
        ExecutionBudget::accounting(work, 64 * 1024 * 1024, Arc::new(AtomicBool::new(false)))
    }
    fn program(pattern: &str) -> Arc<Regex> {
        Regex::new_reusable(pattern).unwrap()
    }
    #[test]
    fn regular_byte_frontier_uses_shared_ordered_nfa_and_original_context() {
        let regex = Regex::new_reusable_regular(r"(?-u:\b)(?P<name>X)\z").unwrap();
        assert!(!regex.may_consume_no_input());
        let work = budget(20_000_000);
        let _binding = work.enter();
        assert_eq!(regex.find_prefix(b" X", 1, false).unwrap().matched, None);
        assert_eq!(
            regex.find_prefix(b" X", 1, true).unwrap().matched,
            Some(1..2)
        );
        assert_eq!(
            regex.find_prefix(b" X\xc3", 1, false).unwrap().matched,
            None
        );
        assert_eq!(regex.find_prefix(b"AX", 1, true).unwrap().matched, None);
        let captures = regex.captures(" X").unwrap().unwrap();
        assert_eq!(captures.name("name").unwrap().as_str(), "X");
        assert!(work.snapshot().charged_work > 0);
    }
    #[test]
    fn actual_nonregular_prefix_matches_before_eof_and_preserves_capture_priority() {
        for (pattern, text, expected) in [
            (r"(ab)\1(?=終)", "abab終", 0..4),
            (r"(a+)\1!", "aaaa!", 0..5),
            (r"(?=(a+))\1!", "aaaa!", 0..5),
            (r"(?>a+|a)b", "aab", 0..3),
            (r"a|ab", "a", 0..1),
            (r"(?=(?>a+))a", "a!", 0..1),
            (r"(?=a+\K)a+", "aaa!", 3..3),
        ] {
            let regex = program(pattern);
            let work = budget(10_000_000);
            let _binding = work.enter();
            assert_eq!(
                regex
                    .find_prefix(text.as_bytes(), 0, false)
                    .unwrap()
                    .matched,
                Some(expected.clone()),
                "{pattern:?}"
            );
            for suffix in ["", "x", "終", "aa!", "\n"] {
                let extended = format!("{text}{suffix}");
                assert_eq!(
                    regex.find(&extended).unwrap().unwrap().range(),
                    expected,
                    "independent terminal oracle {pattern:?} suffix {suffix:?}"
                );
            }
        }
    }
    #[test]
    fn negative_lookahead_uses_existing_witness_instead_of_greedy_suspension() {
        for pattern in [r"(?!a+)a|b", r"(?!(a+)\1)a|b"] {
            let regex = program(pattern);
            let work = budget(10_000_000);
            let _binding = work.enter();
            let rejected = regex.find_prefix("aa".as_bytes(), 0, false).unwrap();
            assert_eq!(rejected.matched, None, "{pattern}");
            assert!(
                rejected.pending_start.is_none_or(|at| at > 0),
                "known negative witness incorrectly kept start0 alive: {}: {:?}",
                pattern,
                rejected
            );
            assert_eq!(
                regex.find_prefix("b".as_bytes(), 0, false).unwrap().matched,
                Some(0..1)
            );
        }
        let contradiction = program(r"(?=a+)b");
        let work = budget(10_000_000);
        let _binding = work.enter();
        let impossible = contradiction.find_prefix("a".as_bytes(), 0, false).unwrap();
        assert_eq!(impossible.matched, None);
        assert_eq!(
            impossible.pending_start,
            Some(1),
            "an assertion's pending path is not an outer continuation witness"
        );
    }
    #[test]
    fn pending_unicode_bytes_participate_in_lookahead_priority_without_fake_eof() {
        let ordered = program(r"X(?=終)|X");
        let eof = program(r"X\z|X");
        let word = program(r"(a)\1\b|aa");
        let work = budget(10_000_000);
        let _binding = work.enter();
        assert_eq!(
            ordered
                .find_prefix(&[b'X', 0xe7], 0, false)
                .unwrap()
                .matched,
            None
        );
        assert_eq!(
            ordered
                .find_prefix(&[b'X', 0xc3], 0, false)
                .unwrap()
                .matched,
            Some(0..1)
        );
        assert_eq!(
            ordered
                .find_prefix("X終".as_bytes(), 0, false)
                .unwrap()
                .matched,
            Some(0..1)
        );
        assert_eq!(
            eof.find_prefix(&[b'X', 0xe7], 0, false).unwrap().matched,
            Some(0..1)
        );
        assert_eq!(
            word.find_prefix(&[b'a', b'a', 0xc3], 0, false)
                .unwrap()
                .matched,
            None
        );
        assert!(matches!(
            ordered.find_prefix(&[b'X', 0xe7], 0, true),
            Err(crate::Error::RuntimeError(
                crate::RuntimeError::InvalidPrefixUtf8 {
                    incomplete: true,
                    ..
                }
            ))
        ));
        assert!(matches!(
            ordered.find_prefix(&[b'X', 0xff], 0, false),
            Err(crate::Error::RuntimeError(
                crate::RuntimeError::InvalidPrefixUtf8 {
                    incomplete: false,
                    ..
                }
            ))
        ));
    }
    #[test]
    fn variable_lookbehind_extraction_keeps_original_right_context() {
        let regex = program(r"(?<=(a+))b");
        let context = program(r"a+\B");
        let work = budget(10_000_000);
        let _binding = work.enter();
        let source = "aab!";
        // The exact delegated-NFA operation used by reverse capture extraction
        // must retain the source's right side when its match span ends at2.
        let nfa = context.reusable_nfa().unwrap();
        let full = super::delegated(nfa, source, source.as_bytes(), 0, 2, true)
            .unwrap()
            .matched
            .unwrap();
        let sliced = super::delegated(nfa, "aa", b"aa", 0, 2, true)
            .unwrap()
            .matched
            .unwrap();
        assert_eq!(full.values[0..2], [0, 2]);
        assert_eq!(sliced.values[0..2], [0, 1]);
        assert_eq!(context.find(source).unwrap().unwrap().range(), 0..2);
        assert_eq!(context.find("aa").unwrap().unwrap().range(), 0..1);
        let expected = regex.find(source).unwrap().unwrap().range();
        assert_eq!(
            regex
                .find_prefix(source.as_bytes(), 0, false)
                .unwrap()
                .matched,
            Some(expected)
        );
    }
    #[test]
    fn actual_eof_and_ordered_lookahead_do_not_use_provisional_end() {
        let eof = program(r"(ab)\1\z");
        let ordered = program(r"X(?=終)|X");
        let work = budget(10_000_000);
        let _binding = work.enter();
        assert_eq!(
            eof.find_prefix("abab".as_bytes(), 0, false)
                .unwrap()
                .matched,
            None
        );
        assert_eq!(
            eof.find_prefix("abab".as_bytes(), 0, true).unwrap().matched,
            Some(0..4)
        );
        assert_eq!(
            eof.find_prefix("ababX".as_bytes(), 0, true)
                .unwrap()
                .matched,
            None
        );
        assert_eq!(
            ordered
                .find_prefix("X".as_bytes(), 0, false)
                .unwrap()
                .matched,
            None
        );
        assert_eq!(
            ordered
                .find_prefix("X終".as_bytes(), 0, false)
                .unwrap()
                .matched,
            Some(0..1)
        );
        assert_eq!(
            ordered
                .find_prefix("Xx".as_bytes(), 0, false)
                .unwrap()
                .matched,
            Some(0..1)
        );
        assert_eq!(
            ordered
                .find_prefix("X".as_bytes(), 0, true)
                .unwrap()
                .matched,
            Some(0..1)
        );
    }
    #[test]
    fn prefix_execution_requires_one_explicit_bounded_request_authority() {
        let regex = program(r"(ab)\1");
        assert!(matches!(
            regex.find_prefix(b"abab", 0, false),
            Err(crate::Error::Budget(BudgetError::UnfundedExecution))
        ));
        let work = budget(10_000_000);
        let _binding = work.enter();
        assert_eq!(
            regex.find_prefix(b"abab", 0, false).unwrap().matched,
            Some(0..4)
        );
    }
    #[test]
    fn exhausted_prefix_work_is_typed_unknown_and_same_program_retries() {
        let regex = program(r"(ab)\1(?=終)");
        {
            let work = budget(0);
            let _binding = work.enter();
            let error = regex
                .find_prefix("abab終".as_bytes(), 0, false)
                .unwrap_err();
            assert!(matches!(
                error,
                crate::Error::Budget(BudgetError::WorkExceeded { .. })
            ));
        }
        let work = budget(10_000_000);
        let _binding = work.enter();
        assert_eq!(
            regex
                .find_prefix("abab終".as_bytes(), 0, false)
                .unwrap()
                .matched,
            Some(0..4)
        );
    }
    #[test]
    fn unicode_partial_backref_keeps_canonical_fixed_window_future() {
        for (pattern, partial, complete) in
            [(r"(?i)(éa)\1", "éaÉ", "éaÉa"), (r"(?i)(K)\1", "Ké", "KéK")]
        {
            let regex = program(pattern);
            let work = budget(10_000_000);
            let _binding = work.enter();
            let waiting = regex.find_prefix(partial.as_bytes(), 0, false).unwrap();
            assert_eq!(waiting.matched, None);
            assert_eq!(
                waiting.pending_start,
                Some(0),
                "partial Unicode fold must not decide NoMatch: {pattern:?}"
            );
            let expected = regex.find(complete).unwrap().unwrap().range();
            assert_eq!(
                expected,
                0..complete.len(),
                "canonical fixed byte-window/unanchored fold oracle"
            );
            assert_eq!(
                regex
                    .find_prefix(complete.as_bytes(), 0, false)
                    .unwrap()
                    .matched,
                Some(expected)
            );
        }
    }
    #[test]
    fn canonical_ascii_backref_window_does_not_become_unicode_search() {
        let regex = program(r"(?i)(K)\1");
        let work = budget(10_000_000);
        let _binding = work.enter();
        assert_eq!(regex.find("Kxk!").unwrap(), None);
        assert_eq!(
            regex
                .find_prefix("Kxk!".as_bytes(), 0, true)
                .unwrap()
                .matched,
            None
        );
        assert!(regex
            .find_prefix("Kxk!".as_bytes(), 0, false)
            .unwrap()
            .pending_start
            .is_none_or(|at| at > 0));
    }
    #[test]
    fn prefix_frontier_never_discards_a_concrete_future_witness() {
        let mut texts = vec![String::new()];
        for _ in 0..3 {
            let prior = texts.clone();
            for prefix in prior {
                for next in ['a', 'b', '!'] {
                    texts.push(format!("{prefix}{next}"));
                }
            }
        }
        texts.sort();
        texts.dedup();
        for pattern in [
            r"(a|ab)\1",
            r"(a+)\1!",
            r"(?!(a+)\1)a|b",
            r"(?=(a+))\1!",
            r"(?=a+)b",
            r"a(?=b)|a\z",
            r"(?>a|ab)b",
            r"(?<=a)(b)\1",
            r"foo\Kbar",
            r"(?i)(éa)\1",
        ] {
            let regex = program(pattern);
            for text in &texts {
                let work = budget(100_000_000);
                let _binding = work.enter();
                let current = regex.find_prefix(text.as_bytes(), 0, false).unwrap();
                for suffix in ["", "a", "b", "!", "aa!", "ab", "終"] {
                    let future = format!("{text}{suffix}");
                    if let Some(witness) = regex.find(&future).unwrap() {
                        if let Some(stable) = &current.matched {
                            assert_eq!(
                                *stable,
                                witness.range(),
                                "unstable publication: {pattern:?}, {text:?}, {suffix:?}"
                            );
                        } else {
                            assert!(
                                current
                                    .pending_start
                                    .is_some_and(|at| at <= witness.start()),
                                "discarded concrete future witness {:?}, {:?}, {:?}: {:?}",
                                pattern,
                                text,
                                suffix,
                                current
                            );
                        }
                    } else {
                        assert!(
                            current.matched.is_none(),
                            "published disappearing match: {:?}, {:?}, {:?}",
                            pattern,
                            text,
                            suffix
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn stable_prefix_result_agrees_with_terminal_oracle_over_future_contexts() {
        for pattern in [
            r"(a|ab)\1",
            r"(?!(a+)\1)a|b",
            r"(?=(a+))\1!",
            r"(ab)\1(?=終)",
            r"a(?=b)|a\z",
            r"(?>a|ab)b",
            r"\b(a)\1\b",
        ] {
            let regex = program(pattern);
            for text in [
                "", "a", "aa", "ab", "abab", "abab終", "aaaa!", "aab", " aa!",
            ] {
                let work = budget(10_000_000);
                let _binding = work.enter();
                let result = regex.find_prefix(text.as_bytes(), 0, false).unwrap();
                if let Some(stable) = result.matched {
                    for suffix in ["", "a", "b", "!", "終", "\n"] {
                        let extended = format!("{text}{suffix}");
                        assert_eq!(
                            regex.find(&extended).unwrap().map(|m| m.range()),
                            Some(stable.clone()),
                            "pattern {pattern:?}, prefix {text:?}, suffix {suffix:?}"
                        );
                    }
                }
                assert_eq!(
                    regex.find_prefix(text.as_bytes(), 0, true).unwrap().matched,
                    regex.find(text).unwrap().map(|m| m.range()),
                    "actual EOF oracle {pattern:?}: {text:?}"
                );
            }
        }
    }
    #[test]
    fn captured_positive_lookahead_keeps_inner_choices_when_outer_suffix_backtracks() {
        let regex = program(r"(?=((a+)\2))\1aab");
        let work = budget(100_000_000);
        let _binding = work.enter();
        let source = "aaaab!";
        let expected = regex.find(source).unwrap().map(|matched| matched.range());
        assert_eq!(
            expected,
            Some(0..5),
            "actual canonical VM must re-enter the inner hard backref's choices"
        );
        assert_eq!(regex.find_prefix(source.as_bytes(), 0, false).unwrap().matched, expected,
            "a positive lookaround must not throw away its inner backtrack stack before outer suffix success");
        assert_eq!(
            regex
                .find_prefix(source.as_bytes(), 0, true)
                .unwrap()
                .matched,
            expected
        );
    }
    #[test]
    fn atomic_higher_pending_is_not_a_negative_assertion_witness() {
        for (pattern, future) in [
            (r"(?!(?>a.*\z|a)b)ab", "ab"),
            (r"(?!(?>(.*)\1\z|a)b)ab", "abab"),
        ] {
            let regex = program(pattern);
            let work = budget(100_000_000);
            let _binding = work.enter();
            let witness = regex.find(future).unwrap().map(|matched| matched.range());
            assert_eq!(witness, Some(0..2), "actual canonical future control");
            let prefix = regex.find_prefix(b"ab", 0, false).unwrap();
            if let Some(stable) = prefix.matched {
                for suffix in ["", "ab", "b", "!"] {
                    assert_eq!(
                        regex
                            .find(&format!("ab{suffix}"))
                            .unwrap()
                            .map(|matched| matched.range()),
                        Some(stable.clone())
                    );
                }
            } else {
                assert_eq!(prefix.pending_start, Some(0),
                    "a lower choice inside an unsettled atomic group cannot rule out this concrete future witness");
            }
        }
    }
}
