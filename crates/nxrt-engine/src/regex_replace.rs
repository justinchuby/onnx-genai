//! One compiled Regex Replace specification, shared by canonical terminal and
//! optimized streaming executors. Priority/capture matching comes from the
//! pinned fancy AST; replacement content is never capture-expanded.
use crate::regex_stream::{RegularReplace, RegularState, StepLimits};
use anyhow::{Context, ensure};
use fancy_regex::{Regex, budget::ExecutionBudget};
use std::{
    hash::{Hash, Hasher},
    sync::Arc,
};

pub(crate) struct RegexReplacement {
    pub(crate) content: String,
    pub(crate) path: String,
    matcher: Option<Arc<Regex>>,
    regular: Option<Arc<RegularReplace>>,
    horizon: Option<usize>,
    retained_limit: usize,
    // A moved specification cannot outlive its real request descriptor/workspace funding.
    _funding: Arc<crate::ProcessorExternalAdmission>,
}
// A cursor key belongs to one immutable prepared catalogue. Its program
// allocation identity is sufficient; do not rehash multi-megabyte authored
// source/content on every candidate. Independent catalogues need not coalesce.
impl PartialEq for RegexReplacement {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}
impl Eq for RegexReplacement {}
impl Hash for RegexReplacement {
    fn hash<H: Hasher>(&self, h: &mut H) {
        std::ptr::hash(self, h);
    }
}
impl RegexReplacement {
    pub(crate) fn prepare(
        program: Arc<Regex>,
        content: String,
        path: String,
        limit: usize,
        funding: Arc<crate::ProcessorExternalAdmission>,
        budget: &Arc<ExecutionBudget>,
    ) -> anyhow::Result<Arc<Self>> {
        let _binding = budget.enter();
        program.immutable_profile().with_context(|| {
            format!("{path} must borrow its actual model-load Regex program/profile")
        })?;
        budget.admit_allocation(content.len() as u64)?;
        let regular = RegularReplace::from_program(program.clone(), content.clone(), budget)?;
        let horizon = program.continuation_horizon();
        let matcher = regular.is_none().then_some(program);
        Ok(Arc::new(Self {
            content,
            path,
            matcher,
            regular,
            horizon,
            retained_limit: limit,
            _funding: funding,
        }))
    }
    /// Hash-key fixture only: matching still requires ordinary prepared model
    /// authority. A real cloned program permits exercising its late profile
    /// OnceLock transition without changing any published semantic state.
    #[cfg(test)]
    pub(crate) fn identity_fixture(
        program: Arc<Regex>,
        funding: Arc<crate::ProcessorExternalAdmission>,
    ) -> Arc<Self> {
        Arc::new(Self {
            content: "X".into(),
            path: "tokenizer.decoder.identity_fixture".into(),
            matcher: Some(program),
            regular: None,
            horizon: None,
            retained_limit: 4096,
            _funding: funding,
        })
    }
    pub(crate) fn bind_retained_limit(&mut self, limit: usize) {
        self.retained_limit = limit;
    }
    pub(crate) fn workspace_bytes_for_limit(&self, limit: usize) -> anyhow::Result<u64> {
        let text = u64::try_from(limit)?
            .checked_mul(8)
            .context("Regex stream retained-source clone bound overflows")?;
        text.checked_add(
            self.regular
                .as_ref()
                .map(|plan| plan.workspace_bytes())
                .transpose()?
                .unwrap_or(0),
        )
        .context("Regex stream text/thread workspace bound overflows")
    }
    pub(crate) fn replace(
        &self,
        input: &str,
        limit: usize,
        budget: &Arc<ExecutionBudget>,
    ) -> anyhow::Result<String> {
        let _binding = budget.enter();
        if input.is_empty() {
            return Ok(String::new());
        }
        if let Some(regular) = &self.regular {
            return regular.step(
                &mut RegularState::default(),
                input,
                true,
                StepLimits {
                    retained: self.retained_limit,
                    output: limit,
                },
                budget,
            );
        }
        let matcher = self
            .matcher
            .as_ref()
            .context("nonregular replacement lost its exact canonical program")?;
        let mut output = String::new();
        let mut previous = 0;
        for found in matcher.find_iter(input) {
            let found=found.with_context(||format!("{} contextual Regex matching exhausted or was cancelled; retain its unchanged source state",self.path))?;
            self.append(&mut output, &input[previous..found.start()], limit)?;
            self.append(&mut output, &self.content, limit)?;
            previous = found.end();
        }
        self.append(&mut output, &input[previous..], limit)?;
        Ok(output)
    }
    fn append(&self, output: &mut String, text: &str, limit: usize) -> anyhow::Result<()> {
        let bytes = output
            .len()
            .checked_add(text.len())
            .context("Regex emitted length overflows")?;
        crate::contextual_decoder::check_working_capacity(
            bytes,
            limit,
            "contextual Regex replacement",
        )?;
        output
            .try_reserve(text.len())
            .context("grow admitted Regex output before appending")?;
        output.push_str(text);
        Ok(())
    }
    pub(crate) fn new_state(&self) -> RegexState {
        RegexState {
            pending_utf8: Vec::new(),
            engine: if self.regular.is_some() {
                Engine::Regular(RegularState::default())
            } else {
                Engine::Canonical(CanonicalState::default())
            },
        }
    }
    pub(crate) fn step(
        &self,
        state: &mut RegexState,
        bytes: &[u8],
        terminal: bool,
        limit: usize,
        budget: &Arc<ExecutionBudget>,
    ) -> anyhow::Result<Vec<u8>> {
        let _binding = budget.enter();
        let length = state
            .pending_utf8
            .len()
            .checked_add(bytes.len())
            .context("contextual Regex UTF8 staging length overflows")?;
        ensure!(
            length <= self.retained_limit,
            "{} Regex UTF8 staging exceeds {} retained bytes",
            self.path,
            self.retained_limit
        );
        budget.charge_work(length as u64)?;
        budget.admit_allocation(length as u64)?;
        let mut joined = Vec::new();
        joined
            .try_reserve_exact(length)
            .context("allocate admitted contextual Regex scalar staging")?;
        joined.extend_from_slice(&state.pending_utf8);
        joined.extend_from_slice(bytes);
        let complete=match std::str::from_utf8(&joined) {
            Ok(_)=>joined.len(),
            Err(error) if error.error_len().is_none()&&!terminal=>error.valid_up_to(),
            Err(error)=>return Err(error).with_context(||format!("{} Regex stage requires canonical valid Unicode; repair the preceding decoder chain",self.path)),
        };
        // Callers use a privately funded ByteStreamState fork; no live state is
        // consumed on a later matcher/grammar failure.
        let text = std::str::from_utf8(&joined[..complete])?;
        let output = match &mut state.engine {
            Engine::Regular(regular) => self
                .regular
                .as_ref()
                .context("Regex state lost its regular AST plan")?
                .step(
                    regular,
                    text,
                    terminal,
                    StepLimits {
                        retained: self.retained_limit,
                        output: limit,
                    },
                    budget,
                )?,
            Engine::Canonical(canonical) => {
                self.canonical_step(canonical, text, terminal, limit, budget)?
            }
        };
        state.pending_utf8.clear();
        state.pending_utf8.extend_from_slice(&joined[complete..]);
        Ok(output.into_bytes())
    }
    fn canonical_step(
        &self,
        state: &mut CanonicalState,
        piece: &str,
        terminal: bool,
        limit: usize,
        budget: &Arc<ExecutionBudget>,
    ) -> anyhow::Result<String> {
        ensure!(
            !state.ended,
            "{} Regex stage is already at true EOF; fork a fresh state",
            self.path
        );
        ensure!(
            state
                .input
                .len()
                .checked_add(piece.len())
                .is_some_and(|n| n <= self.retained_limit),
            "{} Regex retains more than {} source bytes; shorten generation or increase the real decoder budget",
            self.path,
            self.retained_limit
        );
        state.input.push_str(piece);
        if state.input.is_empty() {
            state.ended = terminal;
            return Ok(String::new());
        }
        let Some(horizon) = self.horizon.or(if terminal { Some(0) } else { None }) else {
            let to = self
                .matcher
                .as_ref()
                .context("nonregular stream lost its exact canonical program")?
                .proved_unmatched_prefix(&state.input, state.scan)?;
            let mut output = String::new();
            self.append(&mut output, &state.input[state.copied..to], limit)?;
            state.copied = to;
            state.scan = to;
            return Ok(output);
        };
        let mut safe = if terminal {
            state.input.len() + 1
        } else {
            state.input.len().saturating_sub(horizon)
        };
        while safe < state.input.len() && !state.input.is_char_boundary(safe) {
            safe -= 1;
        }
        let mut output = String::new();
        while state.scan <= state.input.len() {
            budget.check_cancelled()?;
            if let Some(at) = state.skip_scalar {
                if at == state.input.len() && !terminal {
                    break;
                }
                state.scan = state
                    .input
                    .get(at..)
                    .and_then(|s| s.chars().next())
                    .map_or(state.input.len() + 1, |ch| at + ch.len_utf8());
                state.skip_scalar = None;
            }
            if state.scan > state.input.len() {
                break;
            }
            let found = self
                .matcher
                .as_ref()
                .context("nonregular stream lost its exact canonical program")?
                .find_from_pos(&state.input, state.scan)?;
            match found {
                Some(found) if found.start() < safe => {
                    let empty = found.start() == found.end();
                    if !empty || state.last_match != Some(found.end()) {
                        self.append(
                            &mut output,
                            &state.input[state.copied..found.start()],
                            limit,
                        )?;
                        self.append(&mut output, &self.content, limit)?;
                        state.copied = found.end();
                        state.last_match = Some(found.end());
                    }
                    state.scan = found.end();
                    if empty {
                        state.skip_scalar = Some(found.end());
                    }
                }
                _ => {
                    let to = safe.min(state.input.len()).max(state.copied);
                    self.append(&mut output, &state.input[state.copied..to], limit)?;
                    state.copied = to;
                    state.scan = state.scan.max(to);
                    break;
                }
            }
        }
        if terminal {
            // Pattern<&SysRegex> intentionally does not replace an empty input.
            if state.input.is_empty() {
                output.clear();
            }
            self.append(&mut output, &state.input[state.copied..], limit)?;
            state.copied = state.input.len();
            state.ended = true;
        }
        Ok(output)
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct CanonicalState {
    input: String,
    scan: usize,
    copied: usize,
    last_match: Option<usize>,
    skip_scalar: Option<usize>,
    ended: bool,
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Engine {
    Regular(RegularState),
    Canonical(CanonicalState),
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RegexState {
    pending_utf8: Vec<u8>,
    engine: Engine,
}
impl RegexState {
    pub(crate) fn retained_bytes(&self) -> usize {
        self.pending_utf8.len()
            + match &self.engine {
                Engine::Regular(state) => state.pending_bytes(),
                Engine::Canonical(state) => state.input.len() - state.copied,
            }
    }
    pub(crate) fn storage_bytes(&self) -> usize {
        self.pending_utf8.capacity()
            + match &self.engine {
                Engine::Regular(state) => state.storage_bytes(),
                Engine::Canonical(state) => state.input.capacity(),
            }
    }
}
