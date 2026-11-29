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
        if let Some(token) = tokenizer.inner().id_to_token(id) {
            raw_bytes = add(raw_bytes, token.len())?;
        }
    }
    drop(lookup);
    let count = ids.len();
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
    let text = crate::tokenization::decode_output(tokenizer, ids, preserved)?;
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

/// Admit the actual next publication String and its canonical decoder staging.
/// This does not replace ownership of the persistent incremental decoder state.
pub(crate) fn publication_admission(
    tokenizer: &Tokenizer,
    ids: &[TokenId],
    scope: &ProcessorAllocationScope,
) -> anyhow::Result<ProcessorExternalAdmission> {
    let (output, live) = payload_bounds(tokenizer, ids, scope)?;
    grant(
        scope,
        add(live, add(mul(output, 4)?, 64)?)?,
        ProcessorAllocationRole::Output,
    )
}

fn prepared_replay(
    tokenizer: &Tokenizer,
    preserved: &std::collections::BTreeSet<TokenId>,
    bound: usize,
    scope: &ProcessorAllocationScope,
    prepared: Option<&std::sync::Arc<crate::publication_decoder::PreparedPublicationDecoder>>,
) -> anyhow::Result<crate::tokenization::TokenTextDecoder> {
    // This is a selected-ID canonical upper bound, not the unrelated constraint
    // byte setting or a default number of authored realtime quanta.
    let limit = std::num::NonZeroUsize::new(bound.max(1))
        .context("canonical replay bound lost its positive addressability proof")?;
    let prepared = crate::publication_decoder::PreparedPublicationDecoder::replay(
        tokenizer, preserved, limit, scope, prepared,
    )?;
    let mut decoder = crate::tokenization::TokenTextDecoder::with_preserved_tokens(preserved);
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
    let prepared = context.prepared;
    if options.minimum_indent == 0 {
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
        Some(tokenizer) => prepared_replay(tokenizer, preserved, live, scope, prepared)?,
        None => crate::tokenization::TokenTextDecoder::with_preserved_tokens(preserved),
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
        let scope = ProcessorAllocationScope::standalone(4096);
        let pressure = scope.allocate::<u8>(4000, crate::ProcessorAllocationRole::Scratch)?;
        let ids = [0, 1];
        let preserved = std::collections::BTreeSet::new();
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
        let all = scope.allocate::<u8>(4096, crate::ProcessorAllocationRole::Scratch)?;
        assert_eq!(
            all.len(),
            4096,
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
        let mut decoder =
            crate::tokenization::TokenTextDecoder::with_preserved_tokens(&Default::default());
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
            assert_eq!(books.used(Tier::Host), retained_capacity);
            assert_eq!(manager.process_used(Tier::Host), retained_capacity);
            let snapshot = manager.snapshot()?;
            assert_eq!(
                snapshot
                    .external_capacities
                    .iter()
                    .map(|entry| entry.bytes)
                    .sum::<u64>(),
                retained_capacity
            );
        }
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
        let scope = ProcessorAllocationScope::standalone(8192);
        let pressure = scope.allocate::<u8>(8192, ProcessorAllocationRole::Scratch)?;
        assert!(
            TokenTextFragments::prepare(Some(&tokenizer), &[0, 1], &Default::default(), &scope)
                .is_err()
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
                .allocate::<u8>(8192, ProcessorAllocationRole::Scratch)
                .is_err(),
            "shared fragment must retain its actual batch admission after producer drop"
        );
        drop(last);
        assert_eq!(
            scope
                .allocate::<u8>(8192, ProcessorAllocationRole::Scratch)?
                .len(),
            8192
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
}
