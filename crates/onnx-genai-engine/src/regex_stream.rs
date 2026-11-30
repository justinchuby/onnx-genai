//! Ordered Thompson simulation for literal-output Replace. Captures are erased
//! only because Replace never expands them. Ordered epsilon traversal retains
//! leftmost/greedy/lazy priority; a lower-priority match cannot be published while
//! an earlier thread can still supersede it. End assertions wait for real EOF.
use anyhow::{Context, ensure};
use fancy_regex::budget::ExecutionBudget;
use regex_automata::{
    nfa::thompson::{NFA, State},
    util::{look::Look, primitives::StateID},
};
use std::sync::Arc;

/// Source retention and emitted bytes have separate authorities. A shrinking
/// replacement may retain a long left context after nearly filling its output.
#[derive(Clone, Copy)]
pub(crate) struct StepLimits {
    pub(crate) retained: usize,
    pub(crate) output: usize,
}
#[cfg(test)]
impl StepLimits {
    fn equal(bytes: usize) -> Self {
        Self {
            retained: bytes,
            output: bytes,
        }
    }
}

/// Sufficient left-context predicates of the public Thompson Look contract.
/// Unknown future Look capabilities prohibit compaction instead of guessing.
struct AssertionContext {
    present: bool,
    ascii_word: bool,
    unicode_word: bool,
    line: bool,
    complete: bool,
}
impl AssertionContext {
    fn from_nfa(nfa: &NFA) -> Self {
        let mut result = Self {
            present: false,
            ascii_word: false,
            unicode_word: false,
            line: false,
            complete: true,
        };
        for state in nfa.states() {
            let State::Look { look, .. } = state else {
                continue;
            };
            result.present = true;
            if matches!(look, Look::Start | Look::End) {
            } else if matches!(
                look,
                Look::StartLF | Look::EndLF | Look::StartCRLF | Look::EndCRLF
            ) {
                result.line = true;
            } else if matches!(
                look,
                Look::WordAscii
                    | Look::WordAsciiNegate
                    | Look::WordStartAscii
                    | Look::WordEndAscii
                    | Look::WordStartHalfAscii
                    | Look::WordEndHalfAscii
            ) {
                result.ascii_word = true;
            } else if matches!(
                look,
                Look::WordUnicode
                    | Look::WordUnicodeNegate
                    | Look::WordStartUnicode
                    | Look::WordEndUnicode
                    | Look::WordStartHalfUnicode
                    | Look::WordEndHalfUnicode
            ) {
                result.unicode_word = true;
            } else {
                result.complete = false;
            }
        }
        result
    }
    fn representative(&self, nfa: &NFA, input: &str, cut: usize) -> Option<&'static str> {
        if !self.complete {
            return None;
        }
        if !self.present {
            return Some("");
        }
        // A nonempty representative keeps all future offsets away from BOS.
        // Half-start assertions inspect only the previous scalar, so querying
        // the actual matcher derives membership without a Unicode guess.
        let matcher = nfa.look_matcher();
        let ascii =
            self.ascii_word && !matcher.matches(Look::WordStartHalfAscii, input.as_bytes(), cut);
        let unicode = self.unicode_word
            && !matcher.matches(Look::WordStartHalfUnicode, input.as_bytes(), cut);
        let previous = input[..cut].chars().next_back()?;
        let text = if self.line && previous == '\n' {
            "\n"
        } else if self.line && previous == '\r' {
            "\r"
        } else if ascii {
            "a"
        } else if unicode {
            "é"
        } else {
            "!"
        };
        if self.ascii_word
            && (!matcher.matches(Look::WordStartHalfAscii, text.as_bytes(), text.len())) != ascii
            || self.unicode_word
                && (!matcher.matches(Look::WordStartHalfUnicode, text.as_bytes(), text.len()))
                    != unicode
        {
            return None;
        }
        (text.len() <= cut).then_some(text)
    }
}

pub(crate) struct RegularReplace {
    nfa: NFA,
    _program: Arc<fancy_regex::Regex>,
    content: String,
    assertions: AssertionContext,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Thread {
    state: StateID,
    start: usize,
}
// A step reuses its admitted closure marks/queues for every source byte.
// Generation marks avoid a vocabulary/pattern-sized clear in the hot loop.
struct Scratch {
    marks: Vec<u32>,
    generation: u32,
    stack: Vec<Thread>,
    next: Vec<Thread>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Found {
    start: usize,
    end: usize,
    // A rebased announced nonempty match can have equal retained offsets.
    // Its canonical empty/nonempty identity must survive spent-byte eviction.
    empty: bool,
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct RegularState {
    // Retain exact unpublished source plus the proved assertion-context
    // representative. Arbitrary tail slicing would incorrectly rebase ^/\A.
    input: String,
    cursor: usize,
    copied: usize,
    active: Vec<Thread>,
    candidate: Option<Found>,
    last_match: Option<usize>,
    announced: Option<usize>,
    skip_scalar: Option<usize>,
    ended: bool,
    seen_input: bool,
}
impl RegularState {
    pub(crate) fn pending_bytes(&self) -> usize {
        self.input.len() - self.copied
    }
    pub(crate) fn storage_bytes(&self) -> usize {
        self.input.capacity() + self.active.capacity() * std::mem::size_of::<Thread>()
    }
}
impl RegularReplace {
    pub(crate) fn from_program(
        program: Arc<fancy_regex::Regex>,
        content: String,
        budget: &Arc<ExecutionBudget>,
    ) -> anyhow::Result<Option<Arc<Self>>> {
        program
            .immutable_profile()
            .context("borrow the actual prepared model Regex profile before stream construction")?;
        let Some(nfa) = program.reusable_nfa().cloned() else {
            return Ok(None);
        };
        budget.charge_work(u64::try_from(nfa.states().len())?)?;
        let assertions = AssertionContext::from_nfa(&nfa);
        Ok(Some(Arc::new(Self {
            nfa,
            _program: program,
            content,
            assertions,
        })))
    }
    pub(crate) fn workspace_bytes(&self) -> anyhow::Result<u64> {
        let states = self.nfa.states().len();
        let edges = self
            .nfa
            .states()
            .iter()
            .try_fold(0usize, |sum, state| {
                sum.checked_add(match state {
                    State::Union { alternates } => alternates.len(),
                    State::BinaryUnion { .. } => 2,
                    _ => 1,
                })
            })
            .context("Regex admitted epsilon edge count overflows")?;
        // Three live stream forks plus the per-step rollback journal own at
        // most four active vectors. Scratch owns one transition queue, one
        // epsilon stack (states+edges+1) and generation marks. Small Vec minima
        // and their headers are admitted explicitly too.
        let threads = states
            .max(4)
            .checked_mul(5)
            .and_then(|n| n.checked_add(states.checked_add(edges)?.checked_add(1)?.max(4)))
            .and_then(|n| n.checked_mul(std::mem::size_of::<Thread>()))
            .context("Regex thread/closure payload bound overflows")?;
        let bytes = threads
            .checked_add(
                states
                    .checked_mul(std::mem::size_of::<u32>())
                    .context("Regex marks payload overflows")?,
            )
            .and_then(|n| n.checked_add(16 * std::mem::size_of::<Vec<Thread>>()))
            .context("Regex admitted mutable payload sum overflows")?;
        Ok(u64::try_from(bytes)?)
    }
    fn scratch(&self, budget: &Arc<ExecutionBudget>) -> anyhow::Result<Scratch> {
        let states = self.nfa.states().len();
        let edges = self
            .nfa
            .states()
            .iter()
            .try_fold(0usize, |sum, state| {
                sum.checked_add(match state {
                    State::Union { alternates } => alternates.len(),
                    State::BinaryUnion { .. } => 2,
                    _ => 1,
                })
            })
            .context("Regex epsilon edge count overflows")?;
        let stack_capacity = states
            .checked_add(edges)
            .and_then(|n| n.checked_add(1))
            .context("Regex closure stack capacity overflows")?;
        let bytes = stack_capacity
            .max(4)
            .checked_add(states.max(4))
            .and_then(|n| n.checked_mul(std::mem::size_of::<Thread>()))
            .and_then(|n| {
                states
                    .checked_mul(std::mem::size_of::<u32>())?
                    .checked_add(n)
            })
            .context("Regex closure scratch payload overflows")?;
        budget.admit_allocation(bytes as u64)?;
        budget.charge_work(states as u64)?;
        let mut marks = Vec::new();
        marks
            .try_reserve_exact(states)
            .context("allocate admitted Regex closure generation marks")?;
        marks.resize(states, 0);
        let mut stack = Vec::new();
        stack
            .try_reserve_exact(stack_capacity)
            .context("allocate admitted Regex closure stack")?;
        let mut next = Vec::new();
        next.try_reserve_exact(states)
            .context("allocate admitted Regex closure transition queue")?;
        Ok(Scratch {
            marks,
            generation: 0,
            stack,
            next,
        })
    }
    fn closure(
        &self,
        state: &mut RegularState,
        terminal: bool,
        scratch: &mut Scratch,
        budget: &Arc<ExecutionBudget>,
    ) -> anyhow::Result<()> {
        if scratch.generation == u32::MAX {
            budget.charge_work(scratch.marks.len() as u64)?;
            scratch.marks.fill(0);
            scratch.generation = 0;
        }
        scratch.generation += 1;
        scratch.stack.clear();
        scratch.next.clear();
        let stack = &mut scratch.stack;
        let consuming = &mut scratch.next;
        // Seeding occurs after existing earlier-start threads. Suppress later
        // search starts while a previously found match is being resolved.
        if state.candidate.is_none() && state.input.is_char_boundary(state.cursor) {
            stack.push(Thread {
                state: self.nfa.start_anchored(),
                start: state.cursor,
            });
        }
        for thread in state.active.drain(..).rev() {
            stack.push(thread);
        }
        while let Some(thread) = stack.pop() {
            budget.charge_work(1)?;
            if scratch.marks[thread.state.as_usize()] == scratch.generation {
                continue;
            }
            scratch.marks[thread.state.as_usize()] = scratch.generation;
            match self.nfa.state(thread.state) {
                State::Union { alternates } => {
                    for &next in alternates.iter().rev() {
                        stack.push(Thread {
                            state: next,
                            ..thread
                        });
                    }
                }
                State::BinaryUnion { alt1, alt2 } => {
                    stack.push(Thread {
                        state: *alt2,
                        ..thread
                    });
                    stack.push(Thread {
                        state: *alt1,
                        ..thread
                    });
                }
                State::Capture { next, .. } => stack.push(Thread {
                    state: *next,
                    ..thread
                }),
                State::Look { look, next } => {
                    // At the provisional end even a word/nonword boundary can
                    // change with the next scalar; preserve the assertion state.
                    if state.cursor == state.input.len() && !terminal {
                        consuming.push(thread);
                    } else if self.nfa.look_matcher().matches(
                        *look,
                        state.input.as_bytes(),
                        state.cursor,
                    ) {
                        stack.push(Thread {
                            state: *next,
                            ..thread
                        });
                    }
                }
                State::Match { .. } => {
                    state.candidate = Some(Found {
                        start: thread.start,
                        end: state.cursor,
                        empty: thread.start == state.cursor,
                    });
                    // Lower-priority alternatives can never beat this match.
                    // Higher-priority consuming threads remain live above it.
                    break;
                }
                State::Fail => {}
                _ => consuming.push(thread),
            }
        }
        std::mem::swap(&mut state.active, consuming);
        consuming.clear();
        Ok(())
    }
    fn emit(&self, output: &mut String, text: &str, limit: usize) -> anyhow::Result<()> {
        let bytes = output
            .len()
            .checked_add(text.len())
            .context("Regex emitted length overflows")?;
        crate::contextual_decoder::check_working_capacity(
            bytes,
            limit,
            "regular Regex replacement",
        )?;
        output
            .try_reserve(text.len())
            .context("grow admitted Regex output before appending")?;
        output.push_str(text);
        Ok(())
    }
    pub(crate) fn step(
        &self,
        state: &mut RegularState,
        piece: &str,
        terminal: bool,
        limits: StepLimits,
        budget: &Arc<ExecutionBudget>,
    ) -> anyhow::Result<String> {
        // The explicit caller owns every reserve operation, even when a
        // direct caller currently has another budget bound on this thread.
        let _binding = budget.enter();
        // Journal only mutable headers/threads. Appending to an already-funded
        // String can be reverted by truncation; a growth keeps the old owner
        // alive until success, so failure also restores its original capacity.
        let old_length = state.input.len();
        let required = old_length
            .checked_add(piece.len())
            .context("Regex input length overflows")?;
        ensure!(
            required <= limits.retained,
            "regular Regex input exceeds its {}-byte retained budget",
            limits.retained
        );
        budget.charge_work(state.active.len() as u64)?;
        budget.admit_allocation((state.active.len() * std::mem::size_of::<Thread>()) as u64)?;
        let checkpoint = (
            state.cursor,
            state.copied,
            state.active.clone(),
            state.candidate,
            state.last_match,
            state.announced,
            state.skip_scalar,
            state.ended,
            state.seen_input,
        );
        let old_input = if required > state.input.capacity() {
            let capacity = required
                .max(state.input.capacity().saturating_mul(2))
                .min(limits.retained);
            budget.admit_allocation(capacity.max(8) as u64)?;
            budget.charge_work(old_length as u64)?;
            let mut next = String::new();
            next.try_reserve_exact(capacity)
                .context("reserve admitted Regex input growth before replacing its source")?;
            next.push_str(&state.input);
            Some(std::mem::replace(&mut state.input, next))
        } else {
            None
        };
        let result = self
            .step_inner(state, piece, terminal, limits, budget)
            .and_then(|output| {
                self.compact(state, budget)?;
                Ok(output)
            });
        if result.is_err() {
            if let Some(old) = old_input {
                state.input = old;
            } else {
                state.input.truncate(old_length);
            }
            (
                state.cursor,
                state.copied,
                state.active,
                state.candidate,
                state.last_match,
                state.announced,
                state.skip_scalar,
                state.ended,
                state.seen_input,
            ) = checkpoint;
        }
        result
    }
    /// Thompson assertions depend only on BOS/EOI, adjacent line terminators
    /// and ASCII/Unicode word predicates. A proved representative preserves
    /// them while evicting spent bytes. A previously announced match has one
    /// live old origin, represented by zero; other unresolved old origins
    /// prohibit eviction. This derives from the NFA, not a pattern list.
    fn compact(
        &self,
        state: &mut RegularState,
        budget: &Arc<ExecutionBudget>,
    ) -> anyhow::Result<()> {
        let cut = state.copied;
        if cut == 0 || cut > state.cursor || !state.input.is_char_boundary(cut) {
            return Ok(());
        }
        let Some(left) = self.assertions.representative(&self.nfa, &state.input, cut) else {
            return Ok(());
        };
        let shift = cut - left.len();
        let announced = state.announced;
        let origin = |start: usize| start >= cut || announced == Some(start);
        if state.active.iter().any(|thread| !origin(thread.start))
            || state
                .candidate
                .is_some_and(|found| !origin(found.start) || found.end < cut)
            || state.skip_scalar.is_some_and(|at| at < cut)
        {
            return Ok(());
        }
        // Charge before the first mutation so the outer journal can restore a
        // cancelled/refused operation without needing to recreate evicted bytes.
        budget.charge_work((state.input.len() + state.active.len()) as u64)?;
        state.input.drain(..cut);
        // left.len() <= cut guarantees this stays in the existing allocation.
        state.input.insert_str(0, left);
        state.cursor -= shift;
        state.copied = left.len();
        for thread in &mut state.active {
            thread.start = if thread.start >= cut {
                thread.start - shift
            } else {
                0
            };
        }
        if let Some(found) = &mut state.candidate {
            found.start = if found.start >= cut {
                found.start - shift
            } else {
                0
            };
            found.end -= shift;
        }
        state.last_match = state
            .last_match
            .filter(|&at| at >= cut)
            .map(|at| at - shift);
        state.announced = state
            .announced
            .map(|at| if at >= cut { at - shift } else { 0 });
        state.skip_scalar = state.skip_scalar.map(|at| at - shift);
        Ok(())
    }
    fn step_inner(
        &self,
        state: &mut RegularState,
        piece: &str,
        terminal: bool,
        limits: StepLimits,
        budget: &Arc<ExecutionBudget>,
    ) -> anyhow::Result<String> {
        ensure!(
            !state.ended,
            "contextual Regex state was already finalized; fork or reset it before another token"
        );
        ensure!(
            state
                .input
                .len()
                .checked_add(piece.len())
                .is_some_and(|n| n <= limits.retained),
            "regular contextual Regex left context exceeds its {}-byte retained stage budget; shorten generation or increase decoder memory",
            limits.retained
        );
        budget.charge_work(piece.len() as u64)?;
        state.input.push_str(piece);
        state.seen_input |= !piece.is_empty();
        let mut output = String::new();
        let states = self.nfa.states().len();
        if state.active.capacity() < states {
            budget.admit_allocation((states.max(4) * std::mem::size_of::<Thread>()) as u64)?;
            state
                .active
                .try_reserve_exact(states.saturating_sub(state.active.len()))
                .context("allocate admitted persistent Regex active queue")?;
        }
        let mut scratch = self.scratch(budget)?;
        // The canonical Pattern adapter does not search an empty whole string.
        if state.input.is_empty() && !state.seen_input {
            state.ended = terminal;
            return Ok(output);
        }
        loop {
            budget.check_cancelled()?;
            if let Some(at) = state.skip_scalar {
                if at == state.input.len() && !terminal {
                    break;
                }
                state.cursor =
                    if let Some(ch) = state.input.get(at..).and_then(|s| s.chars().next()) {
                        at + ch.len_utf8()
                    } else {
                        state.input.len() + 1
                    };
                state.skip_scalar = None;
            }
            if state.cursor > state.input.len() {
                break;
            }
            self.closure(state, terminal, &mut scratch, budget)?;
            // Every unresolved match begins at one of these real origins.
            // A deferred end/word assertion at the current boundary cannot
            // retroactively consume preceding unmatched bytes. Publishing up
            // to the earliest origin is valid for every continuation, even
            // while some later-start thread is still live.
            let first = state
                .active
                .iter()
                .map(|thread| thread.start)
                .chain(state.candidate.iter().map(|found| found.start))
                .min()
                .unwrap_or(state.cursor);
            if first > state.copied && state.input.is_char_boundary(first) {
                self.emit(
                    &mut output,
                    &state.input[state.copied..first],
                    limits.output,
                )?;
                state.copied = first;
            }
            if let Some(found) = state.candidate {
                let suppressed_empty = found.empty && state.last_match == Some(found.end);
                if !suppressed_empty
                    && state
                        .active
                        .iter()
                        .all(|thread| thread.start == found.start)
                {
                    // Winners replace the same leftmost start by the same literal
                    // content, even if their eventual greedy endpoints differ.
                    if state.announced.is_none() {
                        self.emit(
                            &mut output,
                            &state.input[state.copied..found.start],
                            limits.output,
                        )?;
                        self.emit(&mut output, &self.content, limits.output)?;
                        state.announced = Some(found.start);
                    }
                    if state.announced == Some(found.start) {
                        state.copied = found.end;
                    }
                }
            }
            if state.active.is_empty()
                && let Some(found) = state.candidate.take()
            {
                ensure!(
                    state.input.is_char_boundary(found.start)
                        && state.input.is_char_boundary(found.end),
                    "regular Regex compiler returned a non-UTF8 match boundary; use the exact canonical decoder and report the compiler pattern"
                );
                let empty = found.empty;
                if !empty || state.last_match != Some(found.end) {
                    if state.announced != Some(found.start) {
                        self.emit(
                            &mut output,
                            &state.input[state.copied..found.start],
                            limits.output,
                        )?;
                        self.emit(&mut output, &self.content, limits.output)?;
                    }
                    state.copied = found.end;
                    state.last_match = Some(found.end);
                }
                state.announced = None;
                state.active.clear();
                if empty {
                    state.skip_scalar = Some(found.end);
                } else {
                    state.cursor = found.end;
                }
                continue;
            }
            if state.cursor == state.input.len() {
                if !terminal {
                    break;
                }
                // There are no future bytes at real EOF. Consuming/deferred
                // threads now fail, allowing their highest-priority fallback.
                state.active.clear();
                if state.candidate.is_some() {
                    continue;
                }
                break;
            }
            let byte = state.input.as_bytes()[state.cursor];
            scratch.next.clear();
            let next = &mut scratch.next;
            for thread in state.active.drain(..) {
                budget.charge_work(1)?;
                let target = match self.nfa.state(thread.state) {
                    State::ByteRange { trans } if trans.start <= byte && byte <= trans.end => {
                        Some(trans.next)
                    }
                    State::Sparse(trans) => trans.matches_byte(byte),
                    State::Dense(trans) => trans.matches_byte(byte),
                    _ => None,
                };
                if let Some(target) = target {
                    next.push(Thread {
                        state: target,
                        ..thread
                    });
                }
            }
            std::mem::swap(&mut state.active, next);
            next.clear();
            state.cursor += 1;
            // No partial match can consume these bytes in any continuation.
            // Delay a split scalar until slicing on a real UTF8 boundary.
            if state.active.is_empty()
                && state.candidate.is_none()
                && state.input.is_char_boundary(state.cursor)
            {
                self.emit(
                    &mut output,
                    &state.input[state.copied..state.cursor],
                    limits.output,
                )?;
                state.copied = state.cursor;
            }
        }
        if terminal {
            self.emit(&mut output, &state.input[state.copied..], limits.output)?;
            state.copied = state.input.len();
            state.ended = true;
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    fn budget() -> Arc<ExecutionBudget> {
        ExecutionBudget::accounting(
            100_000_000,
            128 * 1024 * 1024,
            Arc::new(AtomicBool::new(false)),
        )
    }
    fn prepare_loaded(
        pattern: &str,
        content: String,
        policy_limit: usize,
        operation: &Arc<ExecutionBudget>,
    ) -> anyhow::Result<Option<Arc<RegularReplace>>> {
        let program = fancy_regex::Regex::new_reusable(pattern)?;
        ensure!(
            program.immutable_profile()?.requested_bytes() <= u64::try_from(policy_limit)?,
            "actual loaded program exceeds this fixture's explicit immutable-program policy"
        );
        RegularReplace::from_program(program, content, operation)
    }
    #[test]
    fn ordered_regular_stream_matches_pinned_fancy_for_all_short_partitions() -> anyhow::Result<()>
    {
        let patterns = [
            "a|ab",
            "ab|a",
            "a+",
            "a*",
            "a*?",
            "(?:a|b)*",
            "^a+$",
            "(?m)^a$",
            r"\b(a+)\b",
            "a.*b",
            "a.*?b",
            "[ab]{1,3}",
            r"\p{L}+",
            "é|éa",
            "",
            r"a$",
            r"\A(?:a|é)\z",
            r"\b(?:a|é)+\b",
            r"\B",
            r"\<a+\>",
            r"(?m)^\w+$",
        ];
        let mut strings = vec![String::new()];
        for _ in 0..4 {
            let previous = strings.clone();
            for prefix in previous {
                for scalar in ['a', 'b', 'é', '\n'] {
                    let mut text = prefix.clone();
                    text.push(scalar);
                    if !strings.contains(&text) {
                        strings.push(text);
                    }
                }
            }
        }
        for pattern in patterns {
            for content in ["", "X", "$1é"] {
                let operation = budget();
                let canonical = upstream_fancy_regex::Regex::new(pattern)?;
                let regular = prepare_loaded(pattern, content.into(), 4 * 1024 * 1024, &operation)?
                    .context("regular AST should compile")?;
                for text in &strings {
                    let expected = if text.is_empty() {
                        String::new()
                    } else {
                        let mut previous = 0;
                        let mut out = String::new();
                        for found in canonical.find_iter(text) {
                            let found = found?;
                            out.push_str(&text[previous..found.start()]);
                            out.push_str(content);
                            previous = found.end();
                        }
                        out.push_str(&text[previous..]);
                        out
                    };
                    let points = text
                        .char_indices()
                        .map(|(at, _)| at)
                        .chain(std::iter::once(text.len()))
                        .collect::<Vec<_>>();
                    for partition in 0..(1usize << points.len().saturating_sub(2)) {
                        let operation = budget();
                        let mut state = RegularState::default();
                        let mut actual = String::new();
                        let mut from = 0;
                        for (index, &to) in points.iter().enumerate().skip(1) {
                            if to != text.len() && (partition & (1 << (index - 1))) == 0 {
                                continue;
                            }
                            actual.push_str(&regular.step(
                                &mut state,
                                &text[from..to],
                                false,
                                StepLimits::equal(4096),
                                &operation,
                            )?);
                            assert!(
                                expected.starts_with(&actual),
                                "pattern={pattern:?} content={content:?} text={text:?} published={actual:?} expected={expected:?}"
                            );
                            from = to;
                        }
                        actual.push_str(&regular.step(
                            &mut state,
                            "",
                            true,
                            StepLimits::equal(4096),
                            &operation,
                        )?);
                        assert_eq!(
                            actual, expected,
                            "pattern={pattern:?} content={content:?} text={text:?} partition={partition}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
    #[test]
    fn greedy_unbounded_regular_match_publishes_proved_literal_before_eof() -> anyhow::Result<()> {
        let operation = budget();
        let regular = prepare_loaded(r"a+", "X".into(), 1024 * 1024, &operation)?.unwrap();
        let mut state = RegularState::default();
        assert_eq!(
            regular.step(&mut state, "a", false, StepLimits::equal(4096), &operation)?,
            "X"
        );
        assert_eq!(
            regular.step(
                &mut state,
                "aaaa",
                false,
                StepLimits::equal(4096),
                &operation
            )?,
            ""
        );
        assert_eq!(
            regular.step(&mut state, "b", false, StepLimits::equal(4096), &operation)?,
            "b"
        );
        assert_eq!(
            regular.step(&mut state, "", true, StepLimits::equal(4096), &operation)?,
            ""
        );
        Ok(())
    }
    #[test]
    fn possessive_and_atomic_fancy_ast_never_enter_a_differently_parsed_nfa() -> anyhow::Result<()>
    {
        for (pattern, input) in [
            ("a++a", "aa"),
            ("a*+a", "aa"),
            ("a?+a", "a"),
            ("a{1,3}+a", "aa"),
            ("(?>a+)a", "aa"),
        ] {
            let operation = budget();
            let canonical = upstream_fancy_regex::Regex::new(pattern)?;
            assert!(
                canonical.find(input)?.is_none(),
                "actual possessive/atomic matching semantics"
            );
            assert!(
                prepare_loaded(pattern, "X".into(), 1024 * 1024, &operation)?.is_none(),
                "classify the actual fancy AST before Thompson translation: {pattern}"
            );
        }
        Ok(())
    }
    #[test]
    fn post_append_quota_failure_restores_exact_source_before_funded_retry() -> anyhow::Result<()> {
        let compilation = budget();
        let regular = prepare_loaded("a", "X".into(), 1024 * 1024, &compilation)?.unwrap();
        let mut state = RegularState::default();
        let before = state.clone();
        let capacity = state.input.capacity();
        let denied = ExecutionBudget::accounting(1, 1024 * 1024, Arc::new(AtomicBool::new(false)));
        assert!(
            regular
                .step(&mut state, "a", false, StepLimits::equal(4096), &denied)
                .is_err()
        );
        assert_eq!(state, before);
        assert_eq!(state.input.capacity(), capacity);
        let funded = budget();
        assert_eq!(
            regular.step(&mut state, "a", false, StepLimits::equal(4096), &funded)?,
            "X"
        );
        assert_eq!(
            regular.step(&mut state, "", true, StepLimits::equal(4096), &funded)?,
            ""
        );
        Ok(())
    }
    #[test]
    fn assertion_context_quotient_preserves_word_line_and_absolute_boundaries_after_spent_bytes()
    -> anyhow::Result<()> {
        for pattern in [
            r"(?m)^a", r"(?m)a$", r"\ba", r"a\b", r"\Ba", r"a\B", r"\<a", r"a\>", r"\Aa", r"a\z",
        ] {
            let compilation = budget();
            let canonical = upstream_fancy_regex::Regex::new(pattern)?;
            let regular = prepare_loaded(pattern, "X".into(), 4 * 1024 * 1024, &compilation)?
                .context("assertion AST must be regular")?;
            for source in [
                "aa",
                "éa",
                "aé",
                " a",
                "a ",
                "a\r\na",
                "a\na",
                "_a",
                "a_",
                "é\u{301}a",
            ] {
                let mut previous = 0;
                let mut expected = String::new();
                for found in canonical.find_iter(source) {
                    let found = found?;
                    expected.push_str(&source[previous..found.start()]);
                    expected.push('X');
                    previous = found.end();
                }
                expected.push_str(&source[previous..]);
                let points = source
                    .char_indices()
                    .map(|(at, _)| at)
                    .chain(std::iter::once(source.len()))
                    .collect::<Vec<_>>();
                for &split in &points {
                    let operation = budget();
                    let mut state = RegularState::default();
                    let mut actual = regular.step(
                        &mut state,
                        &source[..split],
                        false,
                        StepLimits::equal(4096),
                        &operation,
                    )?;
                    assert!(
                        expected.starts_with(&actual),
                        "{pattern:?} {source:?} split={split}"
                    );
                    actual.push_str(&regular.step(
                        &mut state,
                        &source[split..],
                        false,
                        StepLimits::equal(4096),
                        &operation,
                    )?);
                    assert!(expected.starts_with(&actual));
                    actual.push_str(&regular.step(
                        &mut state,
                        "",
                        true,
                        StepLimits::equal(4096),
                        &operation,
                    )?);
                    assert_eq!(actual, expected, "{pattern:?} {source:?} split={split}");
                }
            }
        }
        Ok(())
    }
    #[test]
    fn anchored_greedy_regular_product_state_is_independent_of_spent_word_spelling()
    -> anyhow::Result<()> {
        let compilation = budget();
        let regular = prepare_loaded(r"\A.+", "X".into(), 4 * 1024 * 1024, &compilation)?.unwrap();
        let operation = budget();
        let mut first = RegularState::default();
        let mut second = RegularState::default();
        assert_eq!(
            regular.step(&mut first, "a", false, StepLimits::equal(4096), &operation)?,
            "X"
        );
        assert_eq!(
            regular.step(&mut second, "é", false, StepLimits::equal(4096), &operation)?,
            "X"
        );
        assert_eq!(
            first, second,
            "BOS-only assertions must not retain irrelevant original vocabulary spelling"
        );
        for _ in 0..1000 {
            assert_eq!(
                regular.step(&mut first, "b", false, StepLimits::equal(4096), &operation)?,
                ""
            );
        }
        assert_eq!(
            first, second,
            "a coalesced greedy constant has a finite exact product state"
        );
        assert_eq!(
            regular.step(&mut first, "", true, StepLimits::equal(4096), &operation)?,
            ""
        );
        assert_eq!(
            regular.step(&mut second, "", true, StepLimits::equal(4096), &operation)?,
            ""
        );
        Ok(())
    }
    #[test]
    fn deferred_word_boundary_releases_all_bytes_before_the_earliest_live_start()
    -> anyhow::Result<()> {
        let compilation = budget();
        let regular =
            prepare_loaded(r"\b(?:a|b)+\b", "7".into(), 4 * 1024 * 1024, &compilation)?.unwrap();
        let operation = budget();
        let mut state = RegularState::default();
        assert_eq!(
            regular.step(
                &mut state,
                "noise_50000",
                false,
                StepLimits::equal(4096),
                &operation
            )?,
            "noise_50000"
        );
        assert_eq!(state.pending_bytes(), 0);
        assert_eq!(
            regular.step(&mut state, "a", false, StepLimits::equal(4096), &operation)?,
            "a",
            "the preceding word scalar prevents an invented new boundary"
        );
        assert_eq!(
            regular.step(&mut state, "", true, StepLimits::equal(4096), &operation)?,
            ""
        );
        Ok(())
    }
}
