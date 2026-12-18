//! A bounded delegated program has an explicit PikeVM implementation. It cannot
//! accidentally select an opaque meta strategy or hide mutable cache pools.
//! Unbudgeted upstream callers retain their original meta implementation.
use crate::{budget, CompileError, Error, Result};
use core::mem::{align_of, size_of};
use regex_automata::{
    meta,
    nfa::thompson::{self, pikevm, State},
    util::{captures::Captures as RawCaptures, primitives::NonMaxUsize, syntax},
    HalfMatch, Input, Match, PatternID, Span,
};
use std::sync::Arc;
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(budget::overflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(budget::overflow)
}

#[derive(Clone, Debug)]
pub(crate) struct Regex(Implementation);
#[derive(Clone, Debug)]
enum Implementation {
    Unbounded(meta::Regex),
    Pike(Arc<PikeProgram>),
}
#[derive(Debug)]
struct PikeProgram {
    regex: pikevm::PikeVM,
    shape: CacheShape,
}
#[derive(Clone, Copy, Debug)]
struct CacheShape {
    bytes: usize,
    states: usize,
    edges: usize,
    slots: usize,
}
impl CacheShape {
    fn new(nfa: &thompson::NFA) -> Result<Self> {
        let states = nfa.states().len();
        let mut edges = 0usize;
        for state in nfa.states() {
            budget::work(1)?;
            edges = add(
                edges,
                match state {
                    State::Union { alternates } => alternates.len(),
                    State::BinaryUnion { .. } => 2,
                    State::Capture { .. } | State::Look { .. } => 1,
                    _ => 0,
                },
            )?;
        }
        let slots = nfa.group_info().slot_len();
        let scratch_slots = slots.max(mul(nfa.pattern_len(), 2)?);
        // Four SparseSet vectors, allocated to their exact NFA extent.
        let sets = mul(
            mul(states.max(4), 4)?,
            size_of::<regex_automata::util::primitives::StateID>(),
        )?;
        // Two SlotTables, each with one additional capture scratch row.
        let cells = add(mul(states, slots)?, scratch_slots)?;
        let tables = mul(mul(cells.max(4), 2)?, size_of::<Option<NonMaxUsize>>())?;
        // Every epsilon state is marked before expansion, so at most one
        // restore frame per capture state and one frame per outgoing edge can
        // coexist. A Vec growth retains old+new backing (at most3*extent).
        let frames = add(add(states, edges)?, 1)?.max(4);
        let alignment = align_of::<regex_automata::util::primitives::StateID>()
            .max(align_of::<Option<NonMaxUsize>>());
        let frame_bytes = add(
            add(
                size_of::<regex_automata::util::primitives::StateID>(),
                size_of::<Option<NonMaxUsize>>(),
            )?,
            mul(alignment, 2)?,
        )?;
        let stack_peak = mul(mul(frames, 3)?, frame_bytes)?;
        Ok(Self {
            bytes: add(sets, add(tables, stack_peak)?)?,
            states,
            edges,
            slots,
        })
    }
    fn admit_work(&self, input: &Input<'_>, slots: usize) -> Result<()> {
        // This is a conservative operation bound, not invented fancy VM steps.
        // Capture copying is explicit instead of being hidden in program bytes.
        let per_state = add(slots.min(self.slots), 8)?;
        let per_byte = add(mul(self.states, per_state)?, mul(self.edges, 2)?)?;
        budget::delegated_work(mul(add(input.get_span().len(), 1)?, per_byte)?)
    }
}
struct OwnedCache {
    cache: pikevm::Cache,
    _owner: budget::AllocationOwner,
}
pub(crate) struct Captures {
    raw: RawCaptures,
    _owner: budget::AllocationOwner,
}
impl core::fmt::Debug for Captures {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DelegatedCaptures")
            .field("captures", &self.raw)
            .finish()
    }
}
impl Captures {
    pub(crate) fn is_match(&self) -> bool {
        self.raw.is_match()
    }
    pub(crate) fn get_group(&self, index: usize) -> Option<Span> {
        self.raw.get_group(index)
    }
    pub(crate) fn group_len(&self) -> usize {
        self.raw.group_len()
    }
}
impl Regex {
    pub(crate) fn visit_immutable_allocations(
        &self,
        visitor: &mut impl FnMut(*const u8, usize),
    ) -> Result<()> {
        match &self.0 {
            Implementation::Pike(program) => {
                regex_automata::util::captures::visit_arc_allocation(program, visitor);
                program.regex.get_nfa().visit_retained_allocations(visitor);
                Ok(())
            }
            Implementation::Unbounded(_) => Err(Error::Budget(budget::BudgetError::AdmissionRejected(Arc::new(std::io::Error::other(
                "immutable program has an opaque meta strategy; load it with Regex::new_reusable before adopting a request profile"
            ))))),
        }
    }

    pub(crate) fn compile(
        pattern: &str,
        syntax: syntax::Config,
        nfa_limit: Option<usize>,
        dfa_limit: Option<usize>,
    ) -> Result<Self> {
        if let Some(cap) = budget::delegate_cap() {
            budget::compile_envelope(pattern.len(), cap)?;
            let cap = nfa_limit.map_or(cap, |limit| limit.min(cap));
            let regex = pikevm::PikeVM::builder()
                .syntax(syntax)
                .thompson(thompson::Config::new().nfa_size_limit(Some(cap)))
                .build(pattern)
                .map_err(budget::thompson_error)?;
            Self::from_pike(regex)
        } else if budget::reusable_compile() {
            let regex = pikevm::PikeVM::builder()
                .syntax(syntax)
                .thompson(thompson::Config::new().nfa_size_limit(nfa_limit))
                .build(pattern)
                .map_err(budget::thompson_error)?;
            Self::from_pike(regex)
        } else {
            let regex = meta::Builder::new()
                .configure(
                    meta::Config::new()
                        .nfa_size_limit(nfa_limit)
                        .dfa_size_limit(dfa_limit),
                )
                .syntax(syntax)
                .build(pattern)
                .map_err(CompileError::InnerError)?;
            Ok(Self(Implementation::Unbounded(regex)))
        }
    }
    pub(crate) fn reusable_nfa(&self) -> Option<&thompson::NFA> {
        match &self.0 {
            Implementation::Pike(program) => Some(program.regex.get_nfa()),
            Implementation::Unbounded(_) => None,
        }
    }
    fn from_pike(regex: pikevm::PikeVM) -> Result<Self> {
        let shape = CacheShape::new(regex.get_nfa())?;
        Ok(Self(Implementation::Pike(Arc::new(PikeProgram {
            regex,
            shape,
        }))))
    }
    fn with_cache<T>(
        program: &PikeProgram,
        input: &Input<'_>,
        slots: usize,
        body: impl FnOnce(&mut pikevm::Cache) -> T,
    ) -> Result<T> {
        program.shape.admit_work(input, slots)?;
        let owner = budget::reserve_live(program.shape.bytes)?;
        let mut cache = OwnedCache {
            cache: program.regex.create_cache(),
            _owner: owner,
        };
        let result = body(&mut cache.cache);
        budget::check()?;
        Ok(result)
    }
    fn unbounded_only() -> Result<()> {
        if budget::active() {
            Err(Error::Budget(budget::BudgetError::UnfundedProgram))
        } else {
            Ok(())
        }
    }
    pub(crate) fn captures_len(&self) -> usize {
        match &self.0 {
            Implementation::Unbounded(regex) => regex.captures_len(),
            Implementation::Pike(program) => program.regex.get_nfa().group_info().all_group_len(),
        }
    }
    pub(crate) fn create_captures(&self) -> Result<Captures> {
        if matches!(&self.0, Implementation::Unbounded(_)) {
            Self::unbounded_only()?;
        }
        let bytes = mul(
            mul(self.captures_len(), 2)?.max(4),
            size_of::<Option<NonMaxUsize>>(),
        )?;
        let owner = budget::reserve_live(bytes)?;
        let raw = match &self.0 {
            Implementation::Unbounded(regex) => regex.create_captures(),
            Implementation::Pike(program) => program.regex.create_captures(),
        };
        Ok(Captures { raw, _owner: owner })
    }
    pub(crate) fn is_match(&self, text: &str) -> Result<bool> {
        let input = Input::new(text).earliest(true);
        match &self.0 {
            Implementation::Unbounded(regex) => {
                Self::unbounded_only()?;
                Ok(regex.is_match(text))
            }
            Implementation::Pike(program) => Self::with_cache(program, &input, 0, |cache| {
                program.regex.is_match(cache, input.clone())
            }),
        }
    }
    pub(crate) fn search(&self, input: &Input<'_>) -> Result<Option<Match>> {
        match &self.0 {
            Implementation::Unbounded(regex) => {
                Self::unbounded_only()?;
                Ok(regex.search(input))
            }
            Implementation::Pike(program) => Self::with_cache(program, input, 2, |cache| {
                let mut slots = [None, None];
                let pattern = program.regex.search_slots(cache, input, &mut slots)?;
                Some(Match::new(pattern, slots[0]?.get()..slots[1]?.get()))
            }),
        }
    }
    pub(crate) fn search_half(&self, input: &Input<'_>) -> Result<Option<HalfMatch>> {
        Ok(self
            .search(input)?
            .map(|found| HalfMatch::new(found.pattern(), found.end())))
    }
    pub(crate) fn search_slots(
        &self,
        input: &Input<'_>,
        slots: &mut [Option<NonMaxUsize>],
    ) -> Result<Option<PatternID>> {
        match &self.0 {
            Implementation::Unbounded(regex) => {
                Self::unbounded_only()?;
                Ok(regex.search_slots(input, slots))
            }
            Implementation::Pike(program) => {
                Self::with_cache(program, input, slots.len(), |cache| {
                    program.regex.search_slots(cache, input, slots)
                })
            }
        }
    }
    pub(crate) fn captures(&self, input: Input<'_>, captures: &mut Captures) -> Result<()> {
        match &self.0 {
            Implementation::Unbounded(regex) => {
                Self::unbounded_only()?;
                regex.captures(input, &mut captures.raw);
                Ok(())
            }
            Implementation::Pike(program) => {
                Self::with_cache(program, &input, captures.raw.slots().len(), |cache| {
                    program.regex.search(cache, &input, &mut captures.raw)
                })
            }
        }
    }
}
