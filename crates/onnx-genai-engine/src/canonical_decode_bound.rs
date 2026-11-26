//! Pre-funded canonical token lookup and decode input/output payloads.
//! Bounds follow tokenizers 0.23.2 DecoderWrapper implementations, not model
//! identities. Third-party regex/alignment/allocator bookkeeping remains an
//! explicit opaque boundary; these are UTF-8, token-ID and String-slot payloads.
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
) -> anyhow::Result<ProcessorExternalAdmission> {
    scope.reserve_external(u64::try_from(bytes)?,ProcessorAllocationRole::Scratch).with_context(||format!("admit {bytes} bytes for canonical speculative tokenizer input/output before allocation; release retained state or increase Host/process headroom"))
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
}
pub(crate) fn decode(
    tokenizer: &Tokenizer,
    ids: &[TokenId],
    preserved: &std::collections::BTreeSet<TokenId>,
    scope: &ProcessorAllocationScope,
) -> anyhow::Result<CanonicalDecoded> {
    let lookup = if ids.is_empty() {
        None
    } else {
        Some(grant(scope, tokenizer.maximum_stored_string_bytes())?)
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
    let lease = grant(scope, live)?;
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
        let error = match decode(&tokenizer, &ids, &preserved, &scope) {
            Ok(_) => anyhow::bail!("expected real Host-headroom refusal before opaque decoding"),
            Err(error) => error,
        };
        assert!(format!("{error:#}").contains("canonical speculative tokenizer"));
        assert_eq!(ids, [0, 1]);
        drop(pressure);
        let decoded = decode(&tokenizer, &ids, &preserved, &scope)?;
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
        let decoded = decode(&tokenizer, &[], &Default::default(), &scope)?;
        assert_eq!(decoded.as_str(), "X");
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
}
