//! A scored result's text capability is prepared together with its records.
//! Numeric records still use the legacy representation pending the required
//! primitive SoA migration; this owner does not claim those bytes as managed.
use crate::{TokenId, TokenLogprob, TokenTextFragments};
use std::sync::Arc;

#[derive(Debug, PartialEq)]
struct PreparedProbabilities {
    entries: Vec<TokenLogprob>,
    text: TokenTextFragments,
}
/// Available token probability reporting, with its already-prepared token text.
/// Cloning retains immutable records and text without allocating numeric payloads.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationLogprobs(Arc<PreparedProbabilities>);
impl GenerationLogprobs {
    pub fn prepare(
        entries: Vec<TokenLogprob>,
        text: TokenTextFragments,
        ids: &[TokenId],
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            entries.len() == ids.len() && text.len() == ids.len(),
            "generation probability records ({}) and prepared text fragments ({}) must match {} committed token IDs before semantic commit; preserve the executor's one-record-per-scored-token contract",
            entries.len(),
            text.len(),
            ids.len()
        );
        anyhow::ensure!(
            entries
                .iter()
                .zip(ids)
                .all(|(entry, id)| entry.token_id == *id),
            "generation probability record identity differs from its committed token stream; align scoring with accepted tokens before semantic commit"
        );
        Ok(Self(Arc::new(PreparedProbabilities { entries, text })))
    }
    pub fn iter(&self) -> std::slice::Iter<'_, TokenLogprob> {
        self.0.entries.iter()
    }
    pub fn first(&self) -> Option<&TokenLogprob> {
        self.get(0)
    }
    pub fn get(&self, index: usize) -> Option<&TokenLogprob> {
        self.0.entries.get(index)
    }
    pub fn len(&self) -> usize {
        self.0.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.entries.is_empty()
    }
    pub fn text_fragments(&self) -> &TokenTextFragments {
        &self.0.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn probability_text_capability_checks_identity_before_publication_and_clones_without_redecoding()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::to_vec(
                &serde_json::json!({"version":"1.0","added_tokens":[],"decoder":{"type":"Fuse"},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}),
            )?,
        )?;
        let tokenizer = onnx_genai_ort::Tokenizer::from_file(path)?;
        let scope = crate::ProcessorAllocationScope::standalone(4096);
        let text =
            TokenTextFragments::prepare(Some(&tokenizer), &[0], &Default::default(), &scope)?;
        let entry = TokenLogprob {
            token_id: 0,
            logprob: -0.5,
            top: vec![(0, -0.5)],
        };
        assert!(GenerationLogprobs::prepare(vec![entry.clone()], text.clone(), &[1]).is_err());
        assert!(GenerationLogprobs::prepare(vec![], text.clone(), &[0]).is_err());
        let reporting = GenerationLogprobs::prepare(vec![entry], text.clone(), &[0])?;
        let retained = reporting.clone();
        assert!(Arc::ptr_eq(&reporting.0, &retained.0));
        assert_eq!(
            reporting.text_fragments().get(0).unwrap().as_str().as_ptr(),
            retained.text_fragments().get(0).unwrap().as_str().as_ptr()
        );
        drop(reporting);
        drop(text);
        drop(tokenizer);
        assert_eq!(retained.first().unwrap().logprob, -0.5);
        assert_eq!(retained.text_fragments().get(0).unwrap(), "a");
        assert!(
            scope
                .allocate::<u8>(4096, crate::ProcessorAllocationRole::Scratch)
                .is_err()
        );
        drop(retained);
        assert_eq!(
            scope
                .allocate::<u8>(4096, crate::ProcessorAllocationRole::Scratch)?
                .len(),
            4096
        );
        Ok(())
    }
}
