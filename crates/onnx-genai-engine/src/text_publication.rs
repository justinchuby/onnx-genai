//! Canonical stop/indent gating and request-owned channel publication.
use anyhow::{Context, ensure};
#[derive(Debug, Clone)]
pub struct StopBoundaryBuffer {
    stop_sequences: Vec<String>,
    minimum_indent: usize,
    indent_prefix: Option<usize>,
    indent_holding: bool,
    published: String,
    state: StopBoundaryState,
}

#[derive(Debug, Clone)]
enum StopBoundaryState {
    Holding(String),
    Stopped,
}

impl StopBoundaryBuffer {
    pub fn new(stop_sequences: Vec<String>) -> Self {
        Self {
            stop_sequences: stop_sequences
                .into_iter()
                .filter(|sequence| !sequence.is_empty())
                .collect(),
            minimum_indent: 0,
            indent_prefix: None,
            indent_holding: false,
            published: String::new(),
            state: StopBoundaryState::Holding(String::new()),
        }
    }

    pub fn with_minimum_indent(mut self, minimum: usize) -> Self {
        self.minimum_indent = minimum;
        self
    }

    pub fn push(&mut self, text: &str) -> String {
        let safe = self.push_stops(text);
        let end = if self.minimum_indent == 0 {
            safe.len()
        } else if self.indent_holding {
            0
        } else {
            let mut end = safe.len();
            for (offset, character) in safe.char_indices() {
                if let Some(count) = self.indent_prefix {
                    if matches!(character, ' ' | '\t') {
                        self.indent_prefix = Some(count.saturating_add(1));
                    } else if count < self.minimum_indent {
                        // Future observations may invalidate this line, even
                        // when its first bytes arrived inside an earlier token.
                        self.indent_holding = true;
                        end = offset;
                        break;
                    } else if character == '\n' {
                        self.indent_prefix = Some(0);
                    } else {
                        self.indent_prefix = None;
                    }
                } else if character == '\n' {
                    self.indent_prefix = Some(0);
                }
            }
            end
        };
        let emitted = safe[..end].to_owned();
        self.published.push_str(&emitted);
        emitted
    }

    /// Resolve withheld text against the authoritative committed final output.
    pub fn finish(&mut self, final_text: &str) -> anyhow::Result<String> {
        let final_text = text_before_stop(final_text, &self.stop_sequences);
        let tail = final_text.strip_prefix(&self.published).context(
            "committed final text does not preserve its published stream prefix; repair incremental decoding/output-boundary consistency"
        )?.to_owned();
        self.published.push_str(&tail);
        self.state = StopBoundaryState::Stopped;
        self.indent_holding = true;
        Ok(tail)
    }

    fn push_stops(&mut self, text: &str) -> String {
        let StopBoundaryState::Holding(pending) = &mut self.state else {
            return String::new();
        };
        if self.stop_sequences.is_empty() {
            return text.to_owned();
        }
        pending.push_str(text);
        let boundary = crate::logits::text_stop_boundary(
            pending,
            self.stop_sequences
                .iter()
                .enumerate()
                .map(|(index, stop)| (index, stop.as_str())),
        );
        if boundary.matched_sequence.is_some() {
            let safe = pending[..boundary.visible_bytes].to_owned();
            self.state = StopBoundaryState::Stopped;
            return safe;
        }
        let emit_len = boundary.visible_bytes;
        let safe = pending[..emit_len].to_owned();
        pending.drain(..emit_len);
        safe
    }

    pub fn discard_pending(&mut self) {
        if let StopBoundaryState::Holding(pending) = &mut self.state {
            pending.clear();
        }
    }
}

pub fn text_before_stop<'a>(text: &'a str, stops: &[String]) -> &'a str {
    let cutoff = crate::logits::first_text_stop(
        text,
        stops
            .iter()
            .enumerate()
            .map(|(index, stop)| (index, stop.as_str())),
        0,
    )
    .map_or(text.len(), |(position, _)| position);
    &text[..cutoff]
}

/// Request-local mutable publication state. Native cursor errors consume this
/// owner before the existing physical turn abort; no provisional channel text
/// is handed to a transport. Every parser view borrows the same matcher Arc.
pub(crate) struct ResponsePublication {
    parser: crate::response_template::ResponseParser,
    filter: StopBoundaryBuffer,
    published: crate::ResponseChannels,
    matcher: std::sync::Arc<crate::text_execution::PreparedTextExecution>,
    scope: crate::ProcessorAllocationScope,
    limit: usize,
    ended: bool,
}
impl ResponsePublication {
    pub(crate) fn new(
        options: &crate::GenerateOptions,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<Option<Self>> {
        let Some(projection) = &options.response_projection else {
            return Ok(None);
        };
        let matcher=projection.prepared().context("declared output has no Engine-issued matcher; bind the actual request scope before publication")?.clone();
        matcher.validate_scope(scope)?;
        matcher.validate_resources(options.text_resources()?)?;
        let scope = scope.clone();
        let limit = projection
            .max_bytes()
            .min(matcher.resources().output_bytes.get())
            .min(options.max_constraint_bytes);
        let parser = crate::response_template::ResponseParser::new(
            Some(matcher.clone()),
            projection.template().clone(),
            projection.prefix(),
            projection.prefix_output(),
            limit,
        )?;
        let stops = options
            .stop_sequences
            .iter()
            .filter_map(|stop| match stop {
                crate::StopSequence::Text(text) => Some(text.clone()),
                crate::StopSequence::Tokens(_) => None,
            })
            .collect();
        Ok(Some(Self {
            parser,
            filter: StopBoundaryBuffer::new(stops).with_minimum_indent(options.minimum_indent),
            published: crate::ResponseChannels::default(),
            matcher,
            scope,
            limit,
            ended: false,
        }))
    }
    fn observe(&mut self, safe: &str, terminal: bool) -> anyhow::Result<crate::ResponseChannels> {
        let previous = &self.published;
        let scope = &self.scope;
        let limit = self.limit;
        let (next, delta) = self
            .parser
            .commit_observed(safe.as_bytes(), terminal, |parser| {
                let next = parser.snapshot_owned(terminal, scope, limit)?;
                let one = |now: crate::Utf8Text,
                           old: &crate::Utf8Text,
                           field|
                 -> anyhow::Result<(crate::Utf8Text, crate::Utf8Text)> {
                    match crate::response_template::projection_extension(
                        now.as_str(),
                        old.as_str(),
                        terminal,
                        field,
                    )? {
                        Some(delta) => {
                            let output = crate::Utf8Text::produce(
                                scope,
                                u64::try_from(delta.len())?,
                                crate::ProcessorAllocationRole::Output,
                                || {
                                    let mut output = String::new();
                                    output
                                        .try_reserve_exact(delta.len())
                                        .context("allocate admitted channel delta payload")?;
                                    output.push_str(delta);
                                    Ok(output)
                                },
                            )?;
                            Ok((now, output))
                        }
                        None => Ok((old.clone(), crate::Utf8Text::empty())),
                    }
                };
                let (content, content_delta) = one(next.content, &previous.content, "content")?;
                let (reasoning, reasoning_delta) =
                    one(next.reasoning, &previous.reasoning, "reasoning_content")?;
                Ok((
                    crate::ResponseChannels { content, reasoning },
                    crate::ResponseChannels {
                        content: content_delta,
                        reasoning: reasoning_delta,
                    },
                ))
            })?;
        self.published = next;
        Ok(delta)
    }
    fn advance(
        &mut self,
        raw: Option<&str>,
        final_raw: Option<&str>,
    ) -> anyhow::Result<crate::ResponseChannels> {
        ensure!(
            !self.ended,
            "response channel publication already finalized; start a fresh request instead of appending after EOF"
        );
        let mut filter = self.filter.clone();
        let safe = raw.map_or_else(String::new, |raw| filter.push(raw));
        let terminal = final_raw.is_some();
        let tail = match final_raw {
            Some(raw) => filter.finish(raw)?,
            None => String::new(),
        };
        // One Parser transaction includes both the last token and real EOF.
        // Never publish feed() first and discover a resource failure in finish().
        let delta = if tail.is_empty() {
            self.observe(&safe, terminal)?
        } else if safe.is_empty() {
            self.observe(&tail, terminal)?
        } else {
            let bytes = safe
                .len()
                .checked_add(tail.len())
                .context("terminal response channel input length overflows")?;
            crate::contextual_decoder::check_output_capacity(bytes, self.limit)?;
            let combined = crate::Utf8Text::produce(
                &self.scope,
                u64::try_from(bytes)?,
                crate::ProcessorAllocationRole::Scratch,
                || {
                    let mut text = String::new();
                    text.try_reserve_exact(bytes)?;
                    text.push_str(&safe);
                    text.push_str(&tail);
                    Ok(text)
                },
            )?;
            self.observe(combined.as_str(), terminal)?
        };
        self.filter = filter;
        self.ended = terminal;
        Ok(delta)
    }
    pub(crate) fn feed(&mut self, raw: &str) -> anyhow::Result<crate::ResponseChannels> {
        self.advance(Some(raw), None)
    }
    pub(crate) fn finish(&mut self, raw: &str) -> anyhow::Result<crate::ResponseChannels> {
        self.advance(None, Some(raw))
    }
    pub(crate) fn channels(&self) -> &crate::ResponseChannels {
        &self.published
    }
}

/// Prepare the complete immutable channel result inside the existing semantic
/// precommit materialization. Commit-only callbacks then read these entries and
/// never run another matcher after state has become durable.
pub(crate) fn project_result(
    options: &crate::GenerateOptions,
    token_count: usize,
    raw_fragments: &crate::TokenTextFragments,
    authoritative_raw: &str,
    scope: &crate::ProcessorAllocationScope,
) -> anyhow::Result<(Option<crate::ResponseChannels>, crate::ChannelTextFragments)> {
    let Some(mut publication) = ResponsePublication::new(options, scope)? else {
        return Ok((None, crate::ChannelTextFragments::default()));
    };
    ensure!(
        raw_fragments.len() == token_count,
        "declared response publication needs {token_count} token-aligned raw fragments before semantic commit; prepared {} instead",
        raw_fragments.len()
    );
    let fragments = crate::ChannelTextFragments::produce(scope, token_count, |index| {
        let raw = raw_fragments
            .get(index)
            .context("channel materialization lost its admitted raw fragment")?;
        if index + 1 == token_count {
            publication.advance(Some(raw.as_str()), Some(authoritative_raw))
        } else {
            publication.feed(raw.as_str())
        }
    })?;
    if token_count == 0 {
        publication.finish(authoritative_raw)?;
    }
    Ok((Some(publication.channels().clone()), fragments))
}

pub(crate) struct FundedPublication {
    // Free the actual Box and all mutable parser backing before refunding the
    // checked Box payload reservation. Opaque Vec/Arc bookkeeping remains the
    // separately documented boundary, not an invented allocator/RSS reading.
    state: Box<ResponsePublication>,
    _admission: crate::ProcessorExternalAdmission,
}
#[derive(Default)]
pub(crate) enum PublicationState {
    #[default]
    Unprepared,
    Plain,
    Declared(FundedPublication),
}
impl PublicationState {
    pub(crate) fn observe(
        &mut self,
        options: &crate::GenerateOptions,
        scope: &crate::ProcessorAllocationScope,
        raw: &str,
        final_raw: Option<&str>,
    ) -> anyhow::Result<Option<crate::ResponseChannels>> {
        if matches!(self, Self::Unprepared) {
            let mut candidate = match ResponsePublication::new(options, scope)? {
                None => Self::Plain,
                Some(state) => {
                    let admission = scope
                        .reserve_external(
                            u64::try_from(std::mem::size_of::<ResponsePublication>())?,
                            crate::ProcessorAllocationRole::Scratch,
                        )
                        .context(
                            "admit request channel parser owner before allocating its Box payload",
                        )?;
                    Self::Declared(FundedPublication {
                        state: Box::new(state),
                        _admission: admission,
                    })
                }
            };
            let delta = candidate.observe(options, scope, raw, final_raw)?;
            *self = candidate;
            return Ok(delta);
        }
        match self {
            Self::Plain => {
                ensure!(
                    options.response_projection.is_none(),
                    "plain channel state cannot be reused for a declared response; start a new request publication owner"
                );
                Ok(None)
            }
            Self::Declared(owner) => {
                ensure!(
                    owner.state.scope.same_scope(scope),
                    "channel publication belongs to another processor scope; start a fresh Engine request instead of reusing a foreign output owner"
                );
                let current = options
                    .response_projection
                    .as_ref()
                    .and_then(|projection| projection.prepared())
                    .context(
                        "declared channel state cannot be reused for an unprepared/plain request",
                    )?;
                ensure!(
                    std::sync::Arc::ptr_eq(current, &owner.state.matcher),
                    "channel publication belongs to another request matcher; retain its exact admitted options while advancing this cursor"
                );
                current.validate_resources(options.text_resources()?)?;
                Ok(Some(owner.state.advance(Some(raw), final_raw)?))
            }
            Self::Unprepared => unreachable!("publication state was established above"),
        }
    }
}
