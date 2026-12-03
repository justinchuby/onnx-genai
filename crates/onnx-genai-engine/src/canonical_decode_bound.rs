//! Pre-funded canonical token lookup and decode input/output payloads.
//! Bounds follow tokenizers 0.23.2 DecoderWrapper implementations, not model
//! identities. Third-party regex/alignment/allocator bookkeeping remains an
//! explicit opaque boundary; these are UTF-8, token-ID and String-slot payloads.
//! Canonical replay takes an owned publication preparation: literal catalogue
//! compilation and mutable replay state have separate actual process admission.
//! Metadata-only contract constructors remain a separate ownership boundary.
use crate::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission, TokenId,
};
use anyhow::Context as _;
use onnx_genai_ort::Tokenizer;
use tokenizers::decoders::DecoderWrapper;

fn add(a: usize, b: usize) -> anyhow::Result<usize> {
    a.checked_add(b).context("canonical decoder payload bound overflow; shorten speculative history or decoder replacement content")
}
fn mul(a: usize, b: usize) -> anyhow::Result<usize> {
    a.checked_mul(b).context("canonical decoder payload bound overflow; shorten speculative history or decoder replacement content")
}
fn grant(
    scope: &ProcessorAllocationScope,
    bytes: usize,
    role: ProcessorAllocationRole,
) -> anyhow::Result<ProcessorExternalAdmission> {
    scope.reserve_external(u64::try_from(bytes)?,role).with_context(||format!("admit {bytes} bytes for canonical speculative tokenizer input/output before allocation; release retained state or increase Host/process headroom"))
}

fn stage(
    decoder: &DecoderWrapper,
    bytes: usize,
    count: usize,
    live: &mut usize,
) -> anyhow::Result<usize> {
    // Fuse/ByteLevel emit one string even from an empty token list. Retaining
    // this conservative cardinality also covers a later empty-match Replace.
    let count = count.max(1);
    let output = match decoder {
        DecoderWrapper::Sequence(sequence) => {
            let mut current = bytes;
            for decoder in sequence.get_decoders() {
                current = stage(decoder, current, count, live)?;
            }
            return Ok(current);
        }
        DecoderWrapper::ByteLevel(_) => mul(bytes, 3)?,
        DecoderWrapper::ByteFallback(_) => add(bytes, mul(count, 3)?)?,
        DecoderWrapper::WordPiece(_) => add(bytes, count)?,
        DecoderWrapper::BPE(value) if value.suffix.is_empty() => add(mul(bytes, 2)?, count)?,
        DecoderWrapper::CTC(value) if value.cleanup && value.word_delimiter_token.is_empty() => {
            add(mul(bytes, 2)?, count)?
        }
        DecoderWrapper::Replace(value) => {
            crate::byte_stream::replacement_output_bound(value, bytes, count)?
        }
        DecoderWrapper::BPE(_)
        | DecoderWrapper::CTC(_)
        | DecoderWrapper::Metaspace(_)
        | DecoderWrapper::Fuse(_)
        | DecoderWrapper::Strip(_) => bytes,
    };
    // Strings grown by append can retain up to twice the required bytes, plus
    // the minimum small-string heap capacity per token. Keep every stage's
    // full bound concurrently: this covers old/new collection peaks without
    // relying on iterator drop timing or final output being small.
    *live = add(
        *live,
        add(
            mul(output, 2)?,
            mul(count.max(4), 16 + 2 * std::mem::size_of::<String>())?,
        )?,
    )?;
    Ok(output)
}
#[cfg(test)]
thread_local! {
    static BOUND_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
pub(crate) fn bound_lookup_count() -> usize {
    BOUND_LOOKUPS.with(std::cell::Cell::get)
}
fn record_bound_lookup() {
    #[cfg(test)]
    BOUND_LOOKUPS.with(|count| count.set(count.get() + 1));
}

/// Checked cumulative vocabulary-spelling proof, extended once per accepted
/// ID. Candidate forks substitute one spelling without replaying a token prefix.
#[derive(Clone, Default)]
pub(crate) struct TokenPrefixBudget {
    raw_bytes: usize,
    tokens: usize,
    origin: std::sync::Arc<()>,
    tokenizer: Option<Tokenizer>,
    last_token: Option<TokenId>,
}

#[derive(Debug, thiserror::Error)]
#[error(
    "canonical stream bound does not prove {reason}; use the actual selected token, tokenizer and live prefix authority before decoding"
)]
pub(crate) struct CanonicalStreamBoundMismatch {
    reason: &'static str,
}

/// Only the checked selected-token seam can create this immutable proof. Its
/// full selected history conservatively covers the stream's retained suffix.
#[derive(Clone)]
pub(crate) struct CanonicalStreamBound(TokenPrefixBudget);
impl CanonicalStreamBound {
    pub(crate) fn selected(
        previous: &TokenPrefixBudget,
        accepted: &TokenPrefixBudget,
        tokenizer: &Tokenizer,
        id: TokenId,
    ) -> anyhow::Result<Self> {
        let valid = std::sync::Arc::ptr_eq(&previous.origin, &accepted.origin)
            && previous.tokens.checked_add(1) == Some(accepted.tokens)
            && accepted.last_token == Some(id)
            && accepted
                .tokenizer
                .as_ref()
                .is_some_and(|actual| std::ptr::eq(actual.inner(), tokenizer.inner()))
            && previous
                .tokenizer
                .as_ref()
                .is_none_or(|actual| std::ptr::eq(actual.inner(), tokenizer.inner()));
        if !valid {
            return Err(CanonicalStreamBoundMismatch {
                reason: "the selected token extension of this live decoder",
            }
            .into());
        }
        Ok(Self(accepted.clone()))
    }
    fn bounds(&self, tokenizer: &Tokenizer, retained: usize) -> anyhow::Result<(usize, usize)> {
        if retained > self.0.tokens
            || !self
                .0
                .tokenizer
                .as_ref()
                .is_some_and(|actual| std::ptr::eq(actual.inner(), tokenizer.inner()))
        {
            return Err(CanonicalStreamBoundMismatch {
                reason: "the actual tokenizer and retained history",
            }
            .into());
        }
        totals_bounds(tokenizer, self.0.raw_bytes, self.0.tokens)
    }
}
impl TokenPrefixBudget {
    pub(crate) fn require_tokens(&self, tokens: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.tokens == tokens,
            "probability decoder prefix proof covers {} token IDs but the live response owns {tokens}; restore the decoder and its bound together before candidate preparation",
            self.tokens
        );
        Ok(())
    }
    pub(crate) fn extended(
        &self,
        tokenizer: &Tokenizer,
        id: TokenId,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            self.tokenizer
                .as_ref()
                .is_none_or(|actual| std::ptr::eq(actual.inner(), tokenizer.inner())),
            "probability prefix belongs to another tokenizer; preserve its actual tokenizer owner with the decoder before extending it"
        );
        let _lookup = grant(
            scope,
            tokenizer.maximum_stored_string_bytes(),
            ProcessorAllocationRole::Scratch,
        )?;
        record_bound_lookup();
        let token = tokenizer.inner().id_to_token(id).with_context(|| format!("probability token {id} is absent from the tokenizer; retain vocabulary-valid scored IDs"))?;
        Ok(Self {
            raw_bytes: add(self.raw_bytes, token.len())?,
            tokens: add(self.tokens, 1)?,
            origin: self.origin.clone(),
            tokenizer: Some(tokenizer.clone()),
            last_token: Some(id),
        })
    }
    pub(crate) fn admit_publication(
        &self,
        tokenizer: &Tokenizer,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorExternalAdmission> {
        let (output, live) = totals_bounds(tokenizer, self.raw_bytes, self.tokens)?;
        publication_grant(scope, output, live)
    }
    pub(crate) fn admit_fork(
        &self,
        tokenizer: &Tokenizer,
        scope: &ProcessorAllocationScope,
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<ProcessorExternalAdmission> {
        grant(scope, self.fork_bytes(tokenizer)?, role)
            .context("admit contextual probability decoder fork before allocation or physical commit; reduce probability count or release Host/process headroom")
    }
    pub(crate) fn fork_bytes(&self, tokenizer: &Tokenizer) -> anyhow::Result<usize> {
        let (output, live) = totals_bounds(tokenizer, self.raw_bytes, self.tokens)?;
        // Mandatory opaque payload proof for concurrent source/candidate
        // snapshots and output; distinct from any preferred native workspace.
        add(mul(live, 4)?, mul(output, 4)?)
    }
}

/// Decoder-bound publication proof. Numeric scores remain mutable before
/// finalization; this owner cannot be rebound to another selection or position.
#[derive(Debug, Clone)]
pub(crate) struct PreparedAlternativeText {
    selected: TokenId,
    position: usize,
    origin: std::sync::Arc<()>,
    text: TokenTextFragments,
}
impl PartialEq for PreparedAlternativeText {
    fn eq(&self, other: &Self) -> bool {
        self.selected == other.selected
            && self.position == other.position
            && self.text == other.text
    }
}
impl PreparedAlternativeText {
    pub(crate) fn validate(
        &self,
        record: &crate::TokenLogprob,
        position: usize,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.selected == record.token_id()
                && self.position == position
                && self.text.len() == record.top().len()
                && self
                    .text
                    .token_ids()
                    .iter()
                    .zip(record.top().iter())
                    .all(|(id, (scored, _))| *id == scored),
            "probability alternative proof belongs to selected token {} at position {}, not token {} at position {position}, or has different top IDs; retain its original decoder-bound record",
            self.selected,
            self.position,
            record.token_id()
        );
        Ok(())
    }
    pub(crate) fn validate_record(&self, record: &crate::TokenLogprob) -> anyhow::Result<()> {
        self.validate(record, self.position)
    }
    pub(crate) fn same_origin(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.origin, &other.origin)
    }
    pub(crate) fn text(&self) -> &TokenTextFragments {
        &self.text
    }
}

/// No unleased String can escape this decode/copy scope.
pub(crate) struct CanonicalDecoded {
    text: String,
    _lease: ProcessorExternalAdmission,
}
impl CanonicalDecoded {
    pub(crate) fn as_str(&self) -> &str {
        &self.text
    }
    pub(crate) fn into_text(self) -> anyhow::Result<crate::Utf8Text> {
        crate::Utf8Text::from_admitted_string(self.text, self._lease)
    }
}
/// The actual selected token strings are inspected under a short-lived lookup
/// admission. Bounds are monotone in raw-byte length and token count, so the
/// same pair also bounds every prefix used by canonical replay.
fn payload_bounds(
    tokenizer: &Tokenizer,
    ids: &[TokenId],
    scope: &ProcessorAllocationScope,
) -> anyhow::Result<(usize, usize)> {
    let lookup = if ids.is_empty() {
        None
    } else {
        Some(grant(
            scope,
            tokenizer.maximum_stored_string_bytes(),
            ProcessorAllocationRole::Scratch,
        )?)
    };
    let mut raw_bytes = 0;
    for &id in ids {
        record_bound_lookup();
        let token = tokenizer.inner().id_to_token(id).with_context(|| format!("generated token {id} is absent from the tokenizer; provide vocabulary-valid output IDs and the matching tokenizer before publishing generation"))?;
        raw_bytes = add(raw_bytes, token.len())?;
    }
    drop(lookup);
    totals_bounds(tokenizer, raw_bytes, ids.len())
}
fn totals_bounds(
    tokenizer: &Tokenizer,
    raw_bytes: usize,
    count: usize,
) -> anyhow::Result<(usize, usize)> {
    // Canonical decode clones raw token strings and optionally filters IDs.
    let mut live = add(
        mul(raw_bytes, 2)?,
        mul(
            count.max(4),
            16 + 2 * std::mem::size_of::<String>() + 2 * std::mem::size_of::<TokenId>(),
        )?,
    )?;
    let output = if let Some(decoder) = tokenizer.inner().get_decoder() {
        stage(decoder, raw_bytes, count, &mut live)?
    } else {
        add(raw_bytes, count)?
    };
    // Final join allocates its own String while decoder-stage results live.
    live = add(live, add(mul(output, 2)?, 8)?)?;
    Ok((output, live))
}
pub(crate) fn decode(
    tokenizer: &Tokenizer,
    ids: &[TokenId],
    preserved: &std::collections::BTreeSet<TokenId>,
    scope: &ProcessorAllocationScope,
    role: ProcessorAllocationRole,
) -> anyhow::Result<CanonicalDecoded> {
    let (output, live) = payload_bounds(tokenizer, ids, scope)?;
    let lease = grant(scope, live, role)?;
    let text = if crate::contextual_decoder::ContextualDecoderPlan::required(tokenizer)? {
        let options = crate::GenerateOptions {
            max_new_tokens: ids.len().max(1),
            max_constraint_bytes: output.max(1),
            preserved_tokens: preserved.clone(),
            ..Default::default()
        };
        let prepared = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            tokenizer, &options, scope, None,
        )?
        .context("canonical Regex terminal lost its prepared catalogue")?;
        let plan = prepared
            .contextual()
            .context("canonical Regex terminal lost its actual plan")?;
        let _workspace = plan.reserve_workspace(scope)?;
        plan.decode(
            ids,
            &plan.operation_budget(crate::decoded_text_control::probe(), scope),
        )
        .map_err(crate::decoded_text_control::classify)?
    } else {
        crate::tokenization::decode_output(tokenizer, ids, preserved)?
    };
    anyhow::ensure!(
        text.len() <= output && text.capacity() <= live,
        "canonical tokenizer output exceeded its admitted UTF-8 payload bound (length {}, capacity {}, output bound {output}, grant {live}); report decoder metadata/source mismatch",
        text.len(),
        text.capacity()
    );
    Ok(CanonicalDecoded {
        text,
        _lease: lease,
    })
}

/// Text presented to speculative processors is an immutable decoded prefix,
/// not a speculative end-of-input match. A terminal-only plan yields empty
/// text while its token history still drives the exact content constraint.
pub(crate) fn stable_decode(
    tokenizer: &Tokenizer,
    ids: &[TokenId],
    options: &crate::GenerateOptions,
    context: crate::publication_decoder::PublicationContext<'_>,
    role: ProcessorAllocationRole,
) -> anyhow::Result<CanonicalDecoded> {
    if !crate::contextual_decoder::ContextualDecoderPlan::required(tokenizer)? {
        return decode(
            tokenizer,
            ids,
            &options.effective_preserved_tokens(),
            context.scope,
            role,
        );
    }
    let (output, live) = payload_bounds(tokenizer, ids, context.scope)?;
    let lease = grant(context.scope, live, role)?;
    let prepared = crate::publication_decoder::PreparedPublicationDecoder::replay(
        tokenizer,
        &options.effective_preserved_tokens(),
        crate::publication_decoder::ReplayTokens::selected(ids),
        std::num::NonZeroUsize::new(options.max_constraint_bytes)
            .context("contextual speculative prefix needs a positive response byte budget")?,
        context.scope,
        context.prepared,
    )?
    .context("contextual speculative prefix lost its owned plan")?;
    let mut decoder = crate::tokenization::TokenTextDecoder::with_preserved_tokens(
        &options.effective_preserved_tokens(),
        context.scope,
    );
    decoder.bind_preparation(prepared);
    let mut text = String::new();
    for &id in ids {
        text.push_str(&decoder.step(tokenizer, id)?);
    }
    anyhow::ensure!(
        text.len() <= output && text.capacity() <= live,
        "contextual stable speculative prefix exceeded its admitted canonical payload"
    );
    Ok(CanonicalDecoded {
        text,
        _lease: lease,
    })
}

/// Persistent ordinary canonical stream state keeps its actual String capacity
/// funded. The opaque decoder payload is admitted before entering tokenizers;
/// shrinking the resulting owner refunds only dead temporary workspace.
pub(crate) fn stream_state_text(
    tokenizer: &Tokenizer,
    ids: &[TokenId],
    scope: &ProcessorAllocationScope,
    selected: Option<&CanonicalStreamBound>,
) -> anyhow::Result<crate::Utf8Text> {
    let (output, live) = match selected {
        Some(selected) => selected.bounds(tokenizer, ids.len())?,
        None => payload_bounds(tokenizer, ids, scope)?,
    };
    let bytes = add(live, add(mul(output, 4)?, 64)?)?;
    crate::Utf8Text::produce(
        scope,
        u64::try_from(bytes)?,
        ProcessorAllocationRole::Output,
        || {
            onnx_genai_llguidance::panic_utils::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tokenizer.decode_with_special_tokens(ids).map_err(anyhow::Error::from)
        })).context("decode funded incremental canonical state; repair tokenizer.decoder or its vocabulary if canonical decoding failed")
        },
    )
}

/// Admit the actual next publication String and its canonical decoder staging.
/// This does not replace ownership of the persistent incremental decoder state.
pub(crate) fn publication_admission(
    tokenizer: &Tokenizer,
    ids: &[TokenId],
    scope: &ProcessorAllocationScope,
) -> anyhow::Result<ProcessorExternalAdmission> {
    let (output, live) = payload_bounds(tokenizer, ids, scope)?;
    publication_grant(scope, output, live)
}
fn publication_grant(
    scope: &ProcessorAllocationScope,
    output: usize,
    live: usize,
) -> anyhow::Result<ProcessorExternalAdmission> {
    grant(
        scope,
        add(live, add(mul(output, 4)?, 64)?)?,
        ProcessorAllocationRole::Output,
    )
}

fn prepared_replay(
    tokenizer: &Tokenizer,
    preserved: &std::collections::BTreeSet<TokenId>,
    selected: crate::publication_decoder::ReplayTokens<'_>,
    bound: usize,
    scope: &ProcessorAllocationScope,
    prepared: Option<&std::sync::Arc<crate::publication_decoder::PreparedPublicationDecoder>>,
) -> anyhow::Result<crate::tokenization::TokenTextDecoder> {
    // This is a selected-ID canonical upper bound, not the unrelated constraint
    // byte setting or a default number of authored realtime quanta.
    let limit = std::num::NonZeroUsize::new(bound.max(1))
        .context("canonical replay bound lost its positive addressability proof")?;
    let prepared = crate::publication_decoder::PreparedPublicationDecoder::replay(
        tokenizer, preserved, selected, limit, scope, prepared,
    )?;
    let mut decoder =
        crate::tokenization::TokenTextDecoder::with_preserved_tokens(preserved, scope);
    if let Some(prepared) = prepared {
        decoder.bind_preparation(prepared);
    }
    Ok(decoder)
}

/// Preserve the existing indentation replay semantics while admitting all of
/// its output/prefix storage before the opaque canonical decoder is entered.
/// This is deliberately separate from incremental publication: buffered output
/// continues accepting decoders that revise previously decoded prefixes.
pub(crate) fn generation_text(
    tokenizer: &Tokenizer,
    ids: &[TokenId],
    options: &crate::GenerateOptions,
    context: crate::publication_decoder::PublicationContext<'_>,
) -> anyhow::Result<crate::Utf8Text> {
    let scope = context.scope;
    let owned = if context.prepared.is_none()
        && crate::contextual_decoder::ContextualDecoderPlan::required(tokenizer)?
    {
        crate::publication_decoder::PreparedPublicationDecoder::prepare(
            tokenizer, options, scope, None,
        )?
    } else {
        None
    };
    let prepared = context.prepared.or(owned.as_ref());
    if options.minimum_indent == 0
        && !prepared.is_some_and(|prepared| prepared.contextual().is_some())
    {
        return decode(
            tokenizer,
            ids,
            &options.effective_preserved_tokens(),
            scope,
            ProcessorAllocationRole::Output,
        )?
        .into_text();
    }
    let (output, live) = payload_bounds(tokenizer, ids, scope)?;
    // Successful incremental steps only extend a published prefix; a changed
    // prefix fails instead of accumulating revised text. Consequently the sum
    // of emitted deltas is bounded by the largest full-prefix output, not by
    // token_count * output. Keep old/new String growth and terminal staging.
    let replay_bytes = output;
    let bytes = add(
        live,
        add(
            mul(replay_bytes, 8)?,
            mul(ids.len(), 2 * std::mem::size_of::<TokenId>())?,
        )?,
    )?;
    let decoder = prepared_replay(
        tokenizer,
        &options.effective_preserved_tokens(),
        crate::publication_decoder::ReplayTokens::selected(ids),
        live,
        scope,
        prepared,
    )?;
    crate::Utf8Text::produce(
        scope,
        u64::try_from(bytes)?,
        ProcessorAllocationRole::Output,
        || crate::tokenization::decode_generation_output(tokenizer, ids, options, decoder),
    )
}

/// The actual opaque batch allocation and every moved String retain the same
/// process/authority admission. Borrowing callbacks never detaches funding.
struct FragmentBatch {
    ids: crate::TokenIds,
    values: Vec<crate::Utf8Text>,
    _admission: std::sync::Arc<ProcessorExternalAdmission>,
}
/// Immutable committed per-token text. Clones share the actual String batch and
/// retain its complete process/authority funding; no decoding is needed to read it.
#[derive(Clone, Default)]
pub struct TokenTextFragments(Option<std::sync::Arc<FragmentBatch>>);
impl TokenTextFragments {
    pub fn empty() -> Self {
        Self(None)
    }
    /// Resolve a bounded standalone consumer's token text under its explicit
    /// allocation scope. Engine paths additionally reuse owned preparation.
    pub fn prepare(
        tokenizer: Option<&Tokenizer>,
        ids: &[TokenId],
        preserved: &std::collections::BTreeSet<TokenId>,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        let ids=crate::TokenIds::copy_from(scope.clone(),ids,ProcessorAllocationRole::Output).context("admit exact token text provenance before preparing its fragments; release retained output or increase Host/process headroom")?;
        Self::prepare_owned(tokenizer, ids, preserved, scope)
    }
    /// Transfer an already-admitted immutable ID owner without a numeric copy.
    pub fn prepare_owned(
        tokenizer: Option<&Tokenizer>,
        ids: crate::TokenIds,
        preserved: &std::collections::BTreeSet<TokenId>,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        fragments(
            tokenizer,
            ids,
            preserved,
            crate::publication_decoder::PublicationContext::scoped(scope),
        )
    }
    pub(crate) fn prepare_alternatives(
        tokenizer: &Tokenizer,
        record: &crate::TokenLogprob,
        prefix: &crate::tokenization::TokenTextDecoder,
        budget: &TokenPrefixBudget,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<PreparedAlternativeText> {
        let actual = prefix.probability_budget();
        anyhow::ensure!(
            budget.tokens == actual.tokens
                && budget.raw_bytes == actual.raw_bytes
                && std::sync::Arc::ptr_eq(&budget.origin, &actual.origin),
            "probability fork budget belongs to another decoder prefix; fork state and its exact cumulative proof together"
        );
        if record.top().is_empty() {
            return Ok(PreparedAlternativeText {
                selected: record.token_id(),
                position: budget.tokens,
                origin: budget.origin.clone(),
                text: Self::empty(),
            });
        }
        let bytes = mul(record.top().len(), std::mem::size_of::<crate::Utf8Text>())?;
        let admission = std::sync::Arc::new(grant(scope, bytes, ProcessorAllocationRole::Output)?);
        let mut values = Vec::new();
        values
            .try_reserve_exact(record.top().len())
            .context("allocate admitted contextual probability text descriptors")?;
        anyhow::ensure!(
            mul(values.capacity(), std::mem::size_of::<crate::Utf8Text>())? <= bytes,
            "probability descriptor allocator exceeded its preallocation proof; retain exact bounded capacity"
        );
        let mut ids = crate::TokenIdsBuilder::new(
            scope.clone(),
            record.top().len(),
            ProcessorAllocationRole::Output,
        );
        for (id, _) in record.top().iter() {
            ids.append(&[id])?;
            if id == record.token_id() {
                // The immutable selected result/event fragment is the only
                // selected-text authority; do not manufacture a second EOF.
                values.push(crate::Utf8Text::empty());
                continue;
            }
            let fork_admission = budget.extended(tokenizer, id, scope)?.admit_fork(
                tokenizer,
                scope,
                ProcessorAllocationRole::Output,
            )?;
            let mut fork = prefix
                .try_clone()
                .context("fork the actual probability decoder before candidate publication")?;
            let text = fork.step(tokenizer, id).context("prepare probability alternative in the actual committed-prefix context; this decoder cannot revise already published bytes")?;
            drop(fork);
            values.push(crate::Utf8Text::from_admitted_string(text, fork_admission)?);
        }
        Ok(PreparedAlternativeText {
            selected: record.token_id(),
            position: budget.tokens,
            origin: budget.origin.clone(),
            text: Self(Some(std::sync::Arc::new(FragmentBatch {
                ids: ids.freeze(),
                values,
                _admission: admission,
            }))),
        })
    }
    /// Exact IDs bound to this text batch; the complete physical ID owner is
    /// retained through every batch clone, including subrange provenance views.
    pub fn token_ids(&self) -> &[TokenId] {
        self.0.as_ref().map_or(&[], |batch| batch.ids.as_slice())
    }
    pub fn as_slice(&self) -> &[crate::Utf8Text] {
        self.0.as_ref().map_or(&[], |batch| batch.values.as_slice())
    }
    pub fn iter(&self) -> std::slice::Iter<'_, crate::Utf8Text> {
        self.as_slice().iter()
    }
    pub fn get(&self, index: usize) -> Option<&crate::Utf8Text> {
        self.as_slice().get(index)
    }
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }
}
impl std::fmt::Debug for TokenTextFragments {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}
impl PartialEq for TokenTextFragments {
    fn eq(&self, other: &Self) -> bool {
        self.token_ids() == other.token_ids() && self.as_slice() == other.as_slice()
    }
}
impl Eq for TokenTextFragments {}
pub(crate) fn fragments(
    tokenizer: Option<&Tokenizer>,
    ids: crate::TokenIds,
    preserved: &std::collections::BTreeSet<TokenId>,
    context: crate::publication_decoder::PublicationContext<'_>,
) -> anyhow::Result<TokenTextFragments> {
    let scope = context.scope;
    let prepared = context.prepared;
    // No token event can be delivered. Avoid reserving vocabulary or batch
    // capacity for an actually allocation-free empty publication.
    if ids.is_empty() {
        return Ok(TokenTextFragments::empty());
    }
    let (output, live) = match tokenizer {
        Some(tokenizer) => payload_bounds(tokenizer, &ids, scope)?,
        None => (0, 0),
    };
    // Each accepted piece is checked against final_text[offset..] before offset
    // advances, so retained pieces partition at most one final output. Include
    // a terminal candidate, concat, prefix scratch and String growth; failed
    // nonmonotonic attempts drop before allocating their fallback batch.
    let deltas = output;
    let slots = mul(
        ids.len(),
        2 * std::mem::size_of::<String>() + 2 * std::mem::size_of::<crate::Utf8Text>(),
    )?;
    let bytes = add(live, add(mul(deltas, 8)?, add(slots, 64)?)?)?;
    let admission = std::sync::Arc::new(grant(scope, bytes, ProcessorAllocationRole::Output)?);
    let decoder = match tokenizer {
        Some(tokenizer) => prepared_replay(
            tokenizer,
            preserved,
            crate::publication_decoder::ReplayTokens::selected(&ids),
            live,
            scope,
            prepared,
        )?,
        None => crate::tokenization::TokenTextDecoder::with_preserved_tokens(preserved, scope),
    };
    let strings = crate::tokenization::token_texts(tokenizer, &ids, preserved, decoder)?;
    anyhow::ensure!(
        strings.len() == ids.len(),
        "canonical token replay emitted {} fragments for {} token IDs; preserve the one-fragment-per-token publication contract",
        strings.len(),
        ids.len()
    );
    let string_slots = mul(strings.capacity(), std::mem::size_of::<String>())?;
    let retained_strings = strings
        .iter()
        .try_fold(string_slots, |total, text| add(total, text.capacity()))?;
    let mut values = Vec::new();
    values.try_reserve_exact(strings.len()).context("allocate admitted callback fragment slots; release retained output or increase Host/process headroom")?;
    let retained = add(
        retained_strings,
        mul(values.capacity(), std::mem::size_of::<crate::Utf8Text>())?,
    )?;
    anyhow::ensure!(
        retained <= bytes,
        "canonical callback batch retained {retained} bytes but its preallocation proof admitted only {bytes}; report tokenizer/source allocation-bound mismatch before publishing output"
    );
    for text in strings {
        values.push(crate::Utf8Text::from_shared_admitted_string(
            text,
            admission.clone(),
        )?);
    }
    Ok(TokenTextFragments(Some(std::sync::Arc::new(
        FragmentBatch {
            ids,
            values,
            _admission: admission,
        },
    ))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{
        Decoder,
        decoders::{bpe::BPEDecoder, sequence::Sequence, wordpiece::WordPiece},
        normalizers::replace::{Replace, ReplacePattern},
    };
    #[test]
    fn accumulated_publication_bounds_equal_prefix_scan_and_settle_actual_capacity()
    -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("tokenizer.json");
        for decoder in [
            serde_json::Value::Null,
            serde_json::json!({"type":"WordPiece","prefix":"##","cleanup":true}),
            serde_json::json!({"type":"Sequence","decoders":[{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},{"type":"Fuse"},{"type":"Replace","pattern":{"String":""},"content":"é"}]}),
            serde_json::json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":"a"},"content":"long"},{"type":"Strip","content":"x","start":2,"stop":1}]}),
        ] {
            std::fs::write(
                &path,
                serde_json::to_vec(
                    &serde_json::json!({"version":"1.0","added_tokens":[],"decoder":decoder,"model":{"type":"BPE","vocab":{"a":0,"##é":1,"<0xC3>":2,"<0xA9>":3},"merges":[]}}),
                )?,
            )?;
            let tokenizer = Tokenizer::from_file(&path)?;
            let scope = ProcessorAllocationScope::standalone(1024 * 1024);
            let mut budget = TokenPrefixBudget::default();
            let mut prefix = Vec::new();
            for next in [None, Some(0), Some(2), Some(3), Some(1)] {
                if let Some(id) = next {
                    budget = budget.extended(&tokenizer, id, &scope)?;
                    prefix.push(id);
                }
                let previous = publication_admission(&tokenizer, &prefix, &scope)?;
                let before = bound_lookup_count();
                let accumulated = budget.admit_publication(&tokenizer, &scope)?;
                assert_eq!(
                    bound_lookup_count(),
                    before,
                    "cumulative proof must not inspect any prior token spelling"
                );
                assert_eq!(accumulated.bytes(), previous.bytes(), "prefix {prefix:?}");
                drop(previous);
                let text = String::from("é");
                let pointer = text.as_ptr();
                let text = crate::Utf8Text::from_admitted_string(text, accumulated)?;
                assert_eq!(
                    text.as_str().as_ptr(),
                    pointer,
                    "settlement retains actual backing without copying"
                );
                drop(text);
            }
            let entire = scope.allocate::<u8>(1024 * 1024, ProcessorAllocationRole::Scratch)?;
            assert_eq!(
                entire.len(),
                1024 * 1024,
                "all publication/lookup owners refunded"
            );
        }
        Ok(())
    }
    #[test]
    fn canonical_complex_decoder_bounds_include_empty_regex_unicode_and_intermediate_expansion()
    -> anyhow::Result<()> {
        let variants: Vec<DecoderWrapper> = vec![
            WordPiece::new("##".into(), true).into(),
            BPEDecoder::new("".into()).into(),
            Replace::new(ReplacePattern::Regex("".into()), "$1é")
                .unwrap()
                .into(),
            Sequence::new(vec![
                tokenizers::decoders::fuse::Fuse::new().into(),
                Replace::new("", "x").unwrap().into(),
            ])
            .into(),
            Sequence::new(vec![
                Replace::new("a", "bbbbbbbb").unwrap().into(),
                Replace::new("b", "").unwrap().into(),
            ])
            .into(),
        ];
        for decoder in variants {
            for tokens in [
                vec![],
                vec!["a".to_owned(), "##é".to_owned()],
                vec!["".to_owned()],
                vec![" do not".to_owned()],
            ] {
                if tokens.is_empty() && matches!(decoder, DecoderWrapper::BPE(_)) {
                    continue;
                }
                let bytes = tokens.iter().map(String::len).sum();
                let count = tokens.len();
                let mut live = 0;
                let bound = stage(&decoder, bytes, count, &mut live)?;
                let canonical = decoder
                    .decode_chain(tokens)
                    .map_err(|e| anyhow::anyhow!(e.to_string()))?
                    .join("");
                assert!(
                    canonical.len() <= bound,
                    "{decoder:?}: {canonical:?} exceeds {bound}"
                );
                assert!(live >= canonical.len());
            }
        }
        let mut live = 0;
        assert!(
            stage(
                &Replace::new("a", "bb").unwrap().into(),
                usize::MAX,
                1,
                &mut live
            )
            .is_err()
        );
        Ok(())
    }
    #[test]
    fn canonical_lookup_and_output_denial_release_real_grants_and_retry_without_changing_text()
    -> anyhow::Result<()> {
        let scratch = tempfile::tempdir()?;
        let path = scratch.path().join("tokenizer.json");
        let config = serde_json::json!({"version":"1.0","added_tokens":[],"decoder":{"type":"Sequence","decoders":[{"type":"Fuse"},{"type":"Replace","pattern":{"Regex":""},"content":"$1é"}]},"model":{"type":"BPE","vocab":{"a":0,"é":1},"merges":[]}});
        std::fs::write(&path, serde_json::to_vec(&config)?)?;
        let tokenizer = Tokenizer::from_file(path)?;
        let ids = [0, 1];
        let preserved = std::collections::BTreeSet::new();
        let small = ProcessorAllocationScope::standalone(4096);
        let denied = decode(
            &tokenizer,
            &ids,
            &preserved,
            &small,
            crate::ProcessorAllocationRole::Scratch,
        )
        .err()
        .context("small owner must refuse the actual prepared canonical payload")?;
        assert!(
            denied
                .chain()
                .any(|cause| cause.is::<onnx_runtime_memory_api::MemoryError>()),
            "{denied:#}"
        );
        assert_eq!(
            small
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            0
        );
        let budget = crate::GenerateOptions::default().max_constraint_bytes;
        let scope = ProcessorAllocationScope::standalone(u64::try_from(budget)?);
        let pressure =
            scope.allocate::<u8>(budget - 96, crate::ProcessorAllocationRole::Scratch)?;
        let error = match decode(
            &tokenizer,
            &ids,
            &preserved,
            &scope,
            crate::ProcessorAllocationRole::Scratch,
        ) {
            Ok(_) => anyhow::bail!("expected real Host-headroom refusal before opaque decoding"),
            Err(error) => error,
        };
        assert!(format!("{error:#}").contains("canonical speculative tokenizer"));
        assert!(
            error
                .chain()
                .any(|cause| cause.is::<onnx_runtime_memory_api::MemoryError>()),
            "{error:#}"
        );
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            u64::try_from(budget - 96)?
        );
        assert_eq!(ids, [0, 1]);
        drop(pressure);
        let decoded = decode(
            &tokenizer,
            &ids,
            &preserved,
            &scope,
            crate::ProcessorAllocationRole::Scratch,
        )?;
        assert_eq!(decoded.as_str(), "$1éa$1éé$1é");
        assert_eq!(decoded.as_str(), tokenizer.decode(&ids)?);
        drop(decoded);
        let all = scope.allocate::<u8>(budget, crate::ProcessorAllocationRole::Scratch)?;
        assert_eq!(
            all.len(),
            budget,
            "lookup, denied decode and successful decoded owner must release every grant"
        );
        Ok(())
    }
    #[test]
    fn retained_stream_deltas_release_canonical_decode_peaks_and_keep_exact_backing_funded()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryLimits, ProcessMemoryManager,
        };
        use std::sync::Arc;
        const BUDGET: u64 = 65536;
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "version": "1.0", "added_tokens": [], "decoder": {"type": "Fuse"},
                "model": {"type": "BPE", "vocab": {"word": 0}, "merges": []}
            }))?,
        )?;
        let tokenizer = Tokenizer::from_file(path)?;
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: BUDGET,
            ..ProcessMemoryLimits::UNLIMITED
        })?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            BUDGET,
            0,
        )));
        let scope = ProcessorAllocationScope::external_host(books.clone(), &manager)?;
        let mut decoder = crate::tokenization::TokenTextDecoder::with_preserved_tokens(
            &Default::default(),
            &scope,
        );
        let mut ids = Vec::new();
        let mut retained = Vec::new();
        let mut retained_capacity = 0;
        let mut first_capacity = 0;
        for _ in 0..256 {
            ids.push(0);
            let admission = publication_admission(&tokenizer, &ids, &scope)?;
            let text = decoder.step(&tokenizer, 0)?;
            assert_eq!(text, "word");
            let pointer = text.as_ptr();
            if retained.is_empty() {
                first_capacity = text.capacity() as u64;
            }
            retained_capacity += text.capacity() as u64;
            let published = crate::Utf8Text::from_admitted_string(text, admission)?;
            assert_eq!(
                published.as_str().as_ptr(),
                pointer,
                "settlement must not reallocate"
            );
            retained.push(published);
            assert_eq!(
                books.used(Tier::Host),
                retained_capacity + decoder.retained_canonical_bytes()
            );
            assert_eq!(
                manager.process_used(Tier::Host),
                retained_capacity + decoder.retained_canonical_bytes()
            );
            let snapshot = manager.snapshot()?;
            assert_eq!(
                snapshot
                    .external_capacities
                    .iter()
                    .map(|entry| entry.bytes)
                    .sum::<u64>(),
                retained_capacity + decoder.retained_canonical_bytes()
            );
        }
        assert!(decoder.retained_canonical_bytes() > 0);
        drop(decoder);
        assert_eq!(books.used(Tier::Host), retained_capacity);
        let alias = retained[0].slice(1..2)?;
        drop(retained);
        assert_eq!(alias.as_str(), "o");
        assert_eq!(books.used(Tier::Host), first_capacity);
        assert_eq!(manager.process_used(Tier::Host), first_capacity);
        drop(alias);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot()?.external_capacities.is_empty());
        Ok(())
    }
    #[test]
    fn empty_prefix_skips_vocabulary_clone_admission_but_funds_decoder_created_output()
    -> anyhow::Result<()> {
        let scratch = tempfile::tempdir()?;
        let path = scratch.path().join("tokenizer.json");
        let token = "z".repeat(16384);
        let config = serde_json::json!({"version":"1.0","added_tokens":[],"decoder":{"type":"Sequence","decoders":[{"type":"Fuse"},{"type":"Replace","pattern":{"String":""},"content":"X"}]},"model":{"type":"BPE","vocab":{(token):0},"merges":[]}});
        std::fs::write(&path, serde_json::to_vec(&config)?)?;
        let tokenizer = Tokenizer::from_file(path)?;
        assert!(tokenizer.maximum_stored_string_bytes() >= 16384);
        let scope = ProcessorAllocationScope::standalone(2048);
        let decoded = decode(
            &tokenizer,
            &[],
            &Default::default(),
            &scope,
            crate::ProcessorAllocationRole::Scratch,
        )?;
        // Upstream's regex Pattern deliberately reports no match on empty
        // input: Fuse creates an empty string, but Replace does not insert X.
        let decoder = tokenizer.inner().get_decoder().unwrap();
        assert_eq!(decoder.decode(vec![]).unwrap(), "");
        assert_eq!(decoder.decode(vec![String::new()]).unwrap(), "");
        assert_eq!(tokenizer.inner().decode(&[], true).unwrap(), "");
        assert_eq!(decoded.as_str(), "");
        assert_eq!(decoded.as_str(), tokenizer.decode(&[])?);
        drop(decoded);
        assert_eq!(
            scope
                .allocate::<u8>(2048, ProcessorAllocationRole::Scratch)?
                .len(),
            2048
        );
        Ok(())
    }
    #[test]
    fn nonempty_empty_spelling_ids_fund_decoder_created_output_and_retry_after_denial()
    -> anyhow::Result<()> {
        let scratch = tempfile::tempdir()?;
        let path = scratch.path().join("tokenizer.json");
        // WordPiece inserts a separator before the second empty spelling;
        // the later stages turn that genuinely produced byte into X.
        let config = serde_json::json!({"version":"1.0","added_tokens":[],"decoder":{"type":"Sequence","decoders":[{"type":"WordPiece","prefix":"##","cleanup":false},{"type":"Fuse"},{"type":"Replace","pattern":{"String":" "},"content":"X"}]},"model":{"type":"BPE","vocab":{"":0},"merges":[]}});
        std::fs::write(&path, serde_json::to_vec(&config)?)?;
        let tokenizer = Tokenizer::from_file(path)?;
        assert_eq!(tokenizer.inner().id_to_token(0).as_deref(), Some(""));
        let ids = [0, 0];
        let decoder = tokenizer.inner().get_decoder().unwrap();
        assert_eq!(decoder.decode(vec![String::new()]).unwrap(), "");
        assert_eq!(
            decoder.decode(vec![String::new(), String::new()]).unwrap(),
            "X"
        );
        assert_eq!(tokenizer.inner().decode(&ids, true).unwrap(), "X");
        let scope = ProcessorAllocationScope::standalone(2048);
        let (output_bound, decode_bytes) = payload_bounds(&tokenizer, &ids, &scope)?;
        assert!(output_bound >= 1, "the empty raw spellings still produce X");
        let remaining = decode_bytes.checked_sub(1).unwrap();
        assert!(
            tokenizer.maximum_stored_string_bytes() <= remaining,
            "lookup must fit so the refusal specifically exercises decoder staging"
        );
        let pressure = scope.allocate::<u8>(2048 - remaining, ProcessorAllocationRole::Scratch)?;
        // Under this exact pressure, actual vocabulary lookup and bound
        // preparation still succeed. Only the larger decoder-stage/output
        // admission is one byte short; no earlier lookup refusal can pass.
        assert_eq!(
            payload_bounds(&tokenizer, &ids, &scope)?,
            (output_bound, decode_bytes)
        );
        let error = match decode(
            &tokenizer,
            &ids,
            &Default::default(),
            &scope,
            ProcessorAllocationRole::Scratch,
        ) {
            Ok(_) => anyhow::bail!("decoder-created output must be admitted before decoding"),
            Err(error) => error,
        };
        assert!(
            format!("{error:#}").contains(&format!(
                "admit {decode_bytes} bytes for canonical speculative tokenizer input/output"
            )),
            "{error:#}"
        );
        drop(pressure);
        let decoded = decode(
            &tokenizer,
            &ids,
            &Default::default(),
            &scope,
            ProcessorAllocationRole::Scratch,
        )?;
        assert_eq!(decoded.as_str(), "X");
        assert!(
            scope
                .allocate::<u8>(2048, ProcessorAllocationRole::Scratch)
                .is_err(),
            "the decoded output must retain its admission"
        );
        drop(decoded);
        assert_eq!(
            scope
                .allocate::<u8>(2048, ProcessorAllocationRole::Scratch)?
                .len(),
            2048
        );
        Ok(())
    }

    #[test]
    fn buffered_fragment_owners_preserve_nonmonotonic_canonical_fallback_and_release_whole_batch()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::to_vec(
                &serde_json::json!({"version":"1.0","added_tokens":[],"decoder":{"type":"Sequence","decoders":[{"type":"Fuse"},{"type":"Replace","pattern":{"Regex":"a$"},"content":"X"}]},"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}),
            )?,
        )?;
        let tokenizer = Tokenizer::from_file(path)?;
        assert_eq!(tokenizer.decode(&[0])?, "X");
        assert_eq!(tokenizer.decode(&[0, 1])?, "ab");
        let small = ProcessorAllocationScope::standalone(8192);
        let denied =
            TokenTextFragments::prepare(Some(&tokenizer), &[0, 1], &Default::default(), &small)
                .err()
                .context("small owner must refuse the complete prepared fragment batch")?;
        assert!(
            denied
                .chain()
                .any(|cause| cause.is::<onnx_runtime_memory_api::MemoryError>()),
            "{denied:#}"
        );
        assert_eq!(
            small
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            0
        );
        let budget = crate::GenerateOptions::default().max_constraint_bytes;
        let scope = ProcessorAllocationScope::standalone(u64::try_from(budget)?);
        let pressure = scope.allocate::<u8>(budget, ProcessorAllocationRole::Scratch)?;
        let denied =
            TokenTextFragments::prepare(Some(&tokenizer), &[0, 1], &Default::default(), &scope)
                .err()
                .context("real pressure must deny the complete fragment batch")?;
        assert!(
            denied
                .chain()
                .any(|cause| cause.is::<onnx_runtime_memory_api::MemoryError>()),
            "{denied:#}"
        );
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            u64::try_from(budget)?
        );
        drop(pressure);
        let batch =
            TokenTextFragments::prepare(Some(&tokenizer), &[0, 1], &Default::default(), &scope)?;
        assert_eq!(batch.get(0).unwrap(), "");
        assert_eq!(batch.get(1).unwrap(), "ab");
        let last = batch.get(1).unwrap().clone();
        drop(batch);
        drop(tokenizer);
        assert_eq!(last, "ab");
        assert!(
            scope
                .allocate::<u8>(budget, ProcessorAllocationRole::Scratch)
                .is_err(),
            "shared fragment must retain its actual batch admission after producer drop"
        );
        drop(last);
        assert_eq!(
            scope
                .allocate::<u8>(budget, ProcessorAllocationRole::Scratch)?
                .len(),
            budget
        );
        Ok(())
    }
    #[test]
    fn buffered_indentation_owner_uses_existing_replay_with_unforced_output_budget_independent_of_constraint_limit()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::to_vec(
                &serde_json::json!({"version":"1.0","added_tokens":[],"decoder":{"type":"Fuse"},"model":{"type":"BPE","vocab":{"start\n":0," x":1,"\n":2," y":3},"merges":[]}}),
            )?,
        )?;
        let tokenizer = Tokenizer::from_file(path)?;
        let scope = ProcessorAllocationScope::standalone(16384);
        let options = crate::GenerateOptions {
            minimum_indent: 2,
            max_constraint_bytes: 1,
            ..Default::default()
        };
        let ids = [0, 1, 2, 3];
        let expected = crate::tokenization::decode_generation_output(
            &tokenizer,
            &ids,
            &options,
            crate::tokenization::TokenTextDecoder::with_preserved_tokens(
                &options.effective_preserved_tokens(),
                &scope,
            ),
        )?;
        let text = generation_text(
            &tokenizer,
            &ids,
            &options,
            crate::publication_decoder::PublicationContext::scoped(&scope),
        )?;
        assert_eq!(text, expected);
        assert!(
            text.len() > options.max_constraint_bytes,
            "plain output must not inherit the unrelated constraint byte bound"
        );
        drop(text);
        assert_eq!(
            scope
                .allocate::<u8>(16384, ProcessorAllocationRole::Scratch)?
                .len(),
            16384
        );
        Ok(())
    }
    #[test]
    fn canonical_fragment_reservation_scales_with_partitioned_text_not_token_count_times_output()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::to_vec(
                &serde_json::json!({"version":"1.0","added_tokens":[],"decoder":{"type":"Fuse"},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}),
            )?,
        )?;
        let tokenizer = Tokenizer::from_file(path)?;
        let scope = ProcessorAllocationScope::standalone(96 * 1024);
        let ids = vec![0; 256];
        let batch =
            TokenTextFragments::prepare(Some(&tokenizer), &ids, &Default::default(), &scope)?;
        let text = batch.iter().map(|piece| piece.as_str()).collect::<String>();
        assert_eq!(text, "a".repeat(256));
        assert_eq!(batch.iter().count(), 256);
        drop(batch);
        assert_eq!(
            scope
                .allocate::<u8>(96 * 1024, ProcessorAllocationRole::Scratch)?
                .len(),
            96 * 1024
        );
        Ok(())
    }
    #[test]
    fn standalone_fragment_provenance_copy_is_admitted_before_any_text_allocation_and_refusal_refunds()
    -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(3);
        let error =
            TokenTextFragments::prepare(None, &[7], &Default::default(), &scope).unwrap_err();
        assert!(
            format!("{error:#}").contains("exact token text provenance"),
            "{error:#}"
        );
        assert_eq!(
            scope
                .allocate::<u8>(3, ProcessorAllocationRole::Scratch)?
                .len(),
            3
        );
        Ok(())
    }
    #[test]
    fn probability_alternative_forks_preserve_pending_unicode_and_refund_denied_workspace()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::to_vec(
                &serde_json::json!({"version":"1.0","added_tokens":[{"id":3,"content":"<eos>","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"decoder":{"type":"Sequence","decoders":[{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},{"type":"Replace","pattern":{"String":""},"content":"|"}]},"model":{"type":"BPE","vocab":{"Ã":0,"©":1,"x":2,"<eos>":3},"merges":[]}}),
            )?,
        )?;
        let tokenizer = Tokenizer::from_file(path)?;
        let scope = ProcessorAllocationScope::standalone(32 * 1024 * 1024);
        let retained = {
            let options = crate::GenerateOptions {
                max_constraint_bytes: 64,
                ..Default::default()
            };
            let preparation = crate::publication_decoder::PreparedPublicationDecoder::prepare(
                &tokenizer, &options, &scope, None,
            )?
            .context("fixture requires the actual prepared literal decoder")?;
            let mut decoder = crate::tokenization::TokenTextDecoder::default();
            decoder.bind_preparation(preparation);
            assert_eq!(decoder.step(&tokenizer, 0)?, "");
            let prefix = decoder
                .probability_budget()
                .extended(&tokenizer, 0, &scope)?;
            decoder.commit_probability_budget(prefix.clone());
            let record =
                crate::TokenLogprob::new(&scope, 1, 0.0, &[(1, 0.0), (2, -1.0), (0, -2.0)])?;
            // The full mutable workspace for a fork is real admission, not
            // permission to alias the live pending-UTF8 decoder under pressure.
            let available = scope
                .memory_governor()
                .available(onnx_runtime_memory_api::Tier::Host);
            let pressure = scope.allocate::<u8>(
                usize::try_from(
                    available
                        .checked_sub(256)
                        .context("fixture needs measurable free capacity")?,
                )?,
                ProcessorAllocationRole::Scratch,
            )?;
            let used = scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host);
            assert!(
                TokenTextFragments::prepare_alternatives(
                    &tokenizer, &record, &decoder, &prefix, &scope
                )
                .is_err()
            );
            assert_eq!(
                scope
                    .memory_governor()
                    .used(onnx_runtime_memory_api::Tier::Host),
                used,
                "a refused row must refund descriptors, IDs and scratch"
            );
            drop(pressure);
            let row = TokenTextFragments::prepare_alternatives(
                &tokenizer, &record, &decoder, &prefix, &scope,
            )?;
            assert_eq!(row.text().token_ids(), [1, 2, 0]);
            assert_eq!(row.text().get(1).unwrap().as_str(), "|�|x|");
            assert_eq!(row.text().get(2).unwrap().as_str(), "|�|");
            assert_eq!(
                decoder.step(&tokenizer, 1)?,
                "|é|",
                "alternative forks must not mutate the real pending scalar or consume its insertion boundary"
            );
            assert!(decoder.finish(&tokenizer)?.is_empty());
            row
        };
        assert_eq!(retained.text().get(1).unwrap().as_str(), "|�|x|");
        assert!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host)
                > 0,
            "retained probability UTF8/IDs/descriptors must remain funded after decoder drop"
        );
        drop(retained);
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            0
        );
        Ok(())
    }
    #[test]
    fn probability_prepared_regex_delays_revision_and_preserves_source_after_alternatives()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "version":"1.0", "added_tokens":[],
                "decoder":{"type":"Sequence","decoders":[{"type":"Fuse"},{"type":"Replace","pattern":{"Regex":"a$"},"content":"X"}]},
                "model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}
            }))?,
        )?;
        let oracle =
            upstream_tokenizers::Tokenizer::from_file(&path).map_err(anyhow::Error::from_boxed)?;
        assert_eq!(
            oracle
                .decode(&[0], true)
                .map_err(anyhow::Error::from_boxed)?,
            "X"
        );
        assert_eq!(
            oracle
                .decode(&[0, 1], true)
                .map_err(anyhow::Error::from_boxed)?,
            "ab"
        );
        let tokenizer = Tokenizer::from_file(path)?;
        assert_eq!(tokenizer.decode(&[0])?, "X");
        assert_eq!(tokenizer.decode(&[0, 1])?, "ab");
        let options = crate::GenerateOptions {
            max_new_tokens: 3,
            ..Default::default()
        };
        let scope =
            ProcessorAllocationScope::standalone(u64::try_from(options.max_constraint_bytes)?);
        let mut decoder =
            crate::tokenization::TokenTextDecoder::prepared(&tokenizer, &options, &scope)?;
        assert_eq!(
            decoder.step(&tokenizer, 0)?,
            "",
            "contextual terminal match must not prematurely publish X"
        );
        let prefix = decoder
            .probability_budget()
            .extended(&tokenizer, 0, &scope)?;
        decoder.commit_probability_budget(prefix.clone());
        let record = crate::TokenLogprob::new(&scope, 0, 0.0, &[(0, 0.0), (1, -1.0)])?;
        let used = scope
            .memory_governor()
            .used(onnx_runtime_memory_api::Tier::Host);
        let alternatives = TokenTextFragments::prepare_alternatives(
            &tokenizer, &record, &decoder, &prefix, &scope,
        )?;
        assert_eq!(
            alternatives
                .text()
                .get(0)
                .context("selected token fragment")?,
            ""
        );
        assert_eq!(
            alternatives
                .text()
                .get(1)
                .context("counterfactual b fragment")?,
            "ab"
        );
        drop(alternatives);
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            used
        );
        assert_eq!(
            decoder.finish(&tokenizer)?,
            "X",
            "counterfactual must not append b or replace the source's own terminal match"
        );
        Ok(())
    }

    #[test]
    fn probability_alternative_rejects_prefix_revision_without_mutating_source_decoder()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "version":"1.0", "added_tokens":[],
                "decoder":{"type":"BPEDecoder","suffix":"</w>"},
                "model":{"type":"BPE","vocab":{"a</w>c":0,"b":1},"merges":[]}
            }))?,
        )?;
        let oracle =
            upstream_tokenizers::Tokenizer::from_file(&path).map_err(anyhow::Error::from_boxed)?;
        let first = oracle
            .decode(&[0], true)
            .map_err(anyhow::Error::from_boxed)?;
        let next = oracle
            .decode(&[0, 1], true)
            .map_err(anyhow::Error::from_boxed)?;
        assert_eq!(first, "ac");
        assert_eq!(next, "a cb");
        assert!(
            !next.starts_with(&first),
            "real canonical decoder retracts the prior token's internal suffix"
        );
        let tokenizer = Tokenizer::from_file(path)?;
        assert_eq!(tokenizer.decode(&[0])?, first);
        assert_eq!(tokenizer.decode(&[0, 1])?, next);
        let options = crate::GenerateOptions::default();
        let scope =
            ProcessorAllocationScope::standalone(u64::try_from(options.max_constraint_bytes)?);
        let mut decoder =
            crate::tokenization::TokenTextDecoder::prepared(&tokenizer, &options, &scope)?;
        assert_eq!(decoder.step(&tokenizer, 0)?, first);
        let prefix = decoder
            .probability_budget()
            .extended(&tokenizer, 0, &scope)?;
        decoder.commit_probability_budget(prefix.clone());
        let record = crate::TokenLogprob::new(&scope, 0, 0.0, &[(0, 0.0), (1, -1.0)])?;
        let used = scope
            .memory_governor()
            .used(onnx_runtime_memory_api::Tier::Host);
        let error = TokenTextFragments::prepare_alternatives(
            &tokenizer, &record, &decoder, &prefix, &scope,
        )
        .unwrap_err();
        assert!(
            error.is::<crate::tokenization::NonMonotonicText>(),
            "{error:#}"
        );
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            used
        );
        assert_eq!(
            decoder.finish(&tokenizer)?,
            "",
            "failed counterfactual must not append b or revise already emitted ac"
        );
        Ok(())
    }
}
