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
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum ChannelDelivery {
    #[default]
    Live,
    CommitOnly,
}

pub(crate) struct ResponsePublication {
    parser: crate::response_template::ResponseParser,
    filter: StopBoundaryBuffer,
    published: crate::ResponseChannels,
    matcher: std::sync::Arc<crate::text_execution::PreparedTextExecution>,
    scope: crate::ProcessorAllocationScope,
    limit: usize,
    ended: bool,
    channel_protocol: bool,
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
            channel_protocol: projection.channel_xml_options().is_some(),
        }))
    }
    // Only complete-result materialization may revise these private snapshots.
    // Live publication continues to check every already delivered prefix.
    fn observe_mode(
        &mut self,
        safe: &str,
        terminal: bool,
        private: bool,
        bounded_channel: bool,
    ) -> anyhow::Result<crate::ResponseChannels> {
        let previous = &self.published;
        let scope = &self.scope;
        let limit = self.limit;
        let (next, delta) = self.parser.commit_observed(
            safe.as_bytes(),
            terminal && !bounded_channel,
            |parser| {
                if terminal && bounded_channel {
                    parser.finish_bounded_channel()?;
                }
                let next = parser.snapshot_owned(terminal, scope, limit)?;
                if private {
                    return Ok((next.clone(), next));
                }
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
                    crate::ResponseChannels {
                        content,
                        reasoning,
                        protocol: next.protocol.clone(),
                    },
                    crate::ResponseChannels {
                        content: content_delta,
                        reasoning: reasoning_delta,
                        protocol: next.protocol,
                    },
                ))
            },
        )?;
        self.published = next;
        Ok(delta)
    }
    fn advance(
        &mut self,
        raw: Option<&str>,
        final_raw: Option<&str>,
        finish_reason: Option<&crate::FinishReason>,
    ) -> anyhow::Result<crate::ResponseChannels> {
        self.advance_mode(raw, final_raw, finish_reason, false)
    }
    fn advance_mode(
        &mut self,
        raw: Option<&str>,
        final_raw: Option<&str>,
        finish_reason: Option<&crate::FinishReason>,
        private: bool,
    ) -> anyhow::Result<crate::ResponseChannels> {
        ensure!(
            !self.ended,
            "response channel publication already finalized; start a fresh request instead of appending after EOF"
        );
        let mut filter = self.filter.clone();
        let safe = raw.map_or_else(String::new, |raw| filter.push(raw));
        let terminal = final_raw.is_some();
        let bounded_channel = terminal
            && self.channel_protocol
            && finish_reason.is_some_and(crate::FinishReason::permits_incomplete_channel);
        let tail = match final_raw {
            Some(raw) => filter.finish(raw)?,
            None => String::new(),
        };
        // One Parser transaction includes both the last token and real EOF.
        // Never publish feed() first and discover a resource failure in finish().
        let delta = if tail.is_empty() {
            self.observe_mode(&safe, terminal, private, bounded_channel)?
        } else if safe.is_empty() {
            self.observe_mode(&tail, terminal, private, bounded_channel)?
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
            self.observe_mode(combined.as_str(), terminal, private, bounded_channel)?
        };
        self.filter = filter;
        self.ended = terminal;
        Ok(delta)
    }
    pub(crate) fn channels(&self) -> &crate::ResponseChannels {
        &self.published
    }
}

/// Validate token-aligned typed output while the actual turn may still abort.
/// Shared by both ordinary Reference delivery and staged Native delivery.
pub(crate) fn validate_channel_fragments(result: &crate::GenerateResult) -> anyhow::Result<()> {
    if let Some(channels) = &result.channels {
        ensure!(
            result.channel_fragments.len() == result.token_ids.len(),
            "declared result has {} channel rows for {} generated tokens; refuse before committing output",
            result.channel_fragments.len(),
            result.token_ids.len()
        );
        // An empty generation can expose an authoritative assistant prefill
        // without inventing a token row or an unearned logprob position.
        if !result.token_ids.is_empty() {
            let mut content = channels.content.as_str();
            let mut reasoning = channels.reasoning.as_str();
            for row in result.channel_fragments.iter() {
                content = content
                    .strip_prefix(row.content.as_str())
                    .context("channel rows do not reproduce final content before commit")?;
                reasoning = reasoning
                    .strip_prefix(row.reasoning.as_str())
                    .context("channel rows do not reproduce final reasoning before commit")?;
            }
            ensure!(
                content.is_empty() && reasoning.is_empty(),
                "channel rows omit final channel text; refuse before committing output"
            );
        }
    } else {
        ensure!(
            result.channel_fragments.is_empty(),
            "plain result unexpectedly contains declared channel rows; refuse before committing output"
        );
    }
    Ok(())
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
    finish_reason: &crate::FinishReason,
) -> anyhow::Result<(Option<crate::ResponseChannels>, crate::ChannelTextFragments)> {
    let Some(mut publication) = ResponsePublication::new(options, scope)? else {
        return Ok((None, crate::ChannelTextFragments::default()));
    };
    ensure!(
        raw_fragments.len() == token_count,
        "declared response publication needs {token_count} token-aligned raw fragments before semantic commit; prepared {} instead",
        raw_fragments.len()
    );
    // These rows are not transport observations. A later scalar field may
    // replace an earlier value, so remove its superseded suffix from private
    // rows before freezing the complete table. Never reuse this for live data.
    let mut content = Vec::new();
    let mut reasoning = Vec::new();
    content.try_reserve_exact(token_count)?;
    reasoning.try_reserve_exact(token_count)?;
    let mut previous = crate::ResponseChannels::default();
    let mut protocol_rows = Vec::new();
    protocol_rows.try_reserve_exact(token_count)?;
    for index in 0..token_count {
        let raw = raw_fragments
            .get(index)
            .context("channel materialization lost its admitted raw fragment")?;
        let snapshot = publication.advance_mode(
            Some(raw.as_str()),
            (index + 1 == token_count).then_some(authoritative_raw),
            Some(finish_reason),
            true,
        )?;
        rebase_private_rows(
            &mut content,
            previous.content.as_str(),
            snapshot.content.as_str(),
        )?;
        rebase_private_rows(
            &mut reasoning,
            previous.reasoning.as_str(),
            snapshot.reasoning.as_str(),
        )?;
        protocol_rows.push(snapshot.protocol.clone());
        previous = snapshot;
    }
    if token_count == 0 {
        publication.advance_mode(None, Some(authoritative_raw), Some(finish_reason), true)?;
    }
    let fragments = crate::ChannelTextFragments::produce(token_count, |index| {
        Ok(crate::ResponseChannels {
            content: crate::Utf8Text::copy_from(
                scope.clone(),
                &content[index],
                crate::ProcessorAllocationRole::Output,
            )?,
            reasoning: crate::Utf8Text::copy_from(
                scope.clone(),
                &reasoning[index],
                crate::ProcessorAllocationRole::Output,
            )?,
            protocol: protocol_rows[index].clone(),
        })
    })?;
    Ok((Some(publication.channels().clone()), fragments))
}

/// Keep attribution for the unchanged prefix and assign replacement text to
/// the token that first resolved it. All indices stay token aligned, including
/// entries emptied by a later scalar replacement.
fn rebase_private_rows(rows: &mut Vec<String>, previous: &str, next: &str) -> anyhow::Result<()> {
    let mut common = previous
        .bytes()
        .zip(next.bytes())
        .take_while(|(a, b)| a == b)
        .count();
    while !next.is_char_boundary(common) {
        common -= 1;
    }
    let mut remove = previous.len() - common;
    for row in rows.iter_mut().rev() {
        let count = remove.min(row.len());
        row.truncate(row.len() - count);
        remove -= count;
        if remove == 0 {
            break;
        }
    }
    ensure!(
        remove == 0,
        "private response channel rows do not reproduce their preceding snapshot"
    );
    let mut tail = String::new();
    tail.try_reserve_exact(next.len() - common)?;
    tail.push_str(&next[common..]);
    rows.push(tail);
    Ok(())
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
        finish_reason: Option<&crate::FinishReason>,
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
            let delta = candidate.observe(options, scope, raw, final_raw, finish_reason)?;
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
                let projection = options
                    .response_projection
                    .as_ref()
                    .context("declared channel state cannot be reused for a plain request")?;
                owner
                    .state
                    .matcher
                    .validate_template(projection.template())?;
                Ok(Some(owner.state.advance(
                    Some(raw),
                    final_raw,
                    finish_reason,
                )?))
            }
            Self::Unprepared => unreachable!("publication state was established above"),
        }
    }
}

#[cfg(test)]
mod private_channel_rebase_tests {
    use super::*;
    fn options(scope: &crate::ProcessorAllocationScope) -> anyhow::Result<crate::GenerateOptions> {
        let template = crate::response_template::ResponseTemplate::compile(
            &serde_json::json!({"start_anchor":"[a]", "fields":{
                "content":{"open_pattern":"<c>\\s*","close":"</c>"}
            }}),
        )?;
        let mut options = crate::GenerateOptions {
            response_projection: Some(crate::response_template::ResponseProjection::resolve(
                template,
                "[a]<c>old".into(),
                1024,
                None,
            )?),
            max_constraint_bytes: 1024,
            ..Default::default()
        };
        options.prepare_text_execution(
            None,
            scope,
            crate::text_execution::TextExecutionDemand::IfProjected,
        )?;
        Ok(options)
    }
    #[test]
    fn private_scalar_replacement_rebases_prior_rows_but_live_retraction_is_rejected()
    -> anyhow::Result<()> {
        let scope = crate::ProcessorAllocationScope::standalone(128 * 1024 * 1024);
        let options = options(&scope)?;
        let mut private = ResponsePublication::new(&options, &scope)?.unwrap();
        let mut rows = Vec::new();
        let first = private.advance_mode(Some("</c>"), None, None, true)?;
        rebase_private_rows(&mut rows, "", first.content.as_str())?;
        let last = private.advance_mode(Some("<c>"), Some("</c><c>"), None, true)?;
        rebase_private_rows(&mut rows, first.content.as_str(), last.content.as_str())?;
        assert_eq!(rows, ["", ""]);
        assert_eq!(private.channels().content.as_str(), "");

        let mut live = ResponsePublication::new(&options, &scope)?.unwrap();
        assert_eq!(
            live.advance(Some("</c>"), None, None)?.content.as_str(),
            "old"
        );
        assert!(live.advance(Some("<c>"), Some("</c><c>"), None).is_err());
        assert_eq!(live.channels().content.as_str(), "old");
        Ok(())
    }
    #[test]
    fn private_rebase_keeps_unicode_prefix_and_empty_token_positions() -> anyhow::Result<()> {
        let mut rows = Vec::new();
        rebase_private_rows(&mut rows, "", "é旧")?;
        rebase_private_rows(&mut rows, "é旧", "é旧")?;
        rebase_private_rows(&mut rows, "é旧", "é新")?;
        assert_eq!(rows, ["é", "", "新"]);
        assert_eq!(rows.concat(), "é新");
        rebase_private_rows(&mut rows, "é新", "")?;
        assert_eq!(rows, ["", "", "", ""]);
        Ok(())
    }
}
