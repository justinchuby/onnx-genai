//! Borrowed static candidate metadata. Contextual content constraints continue
//! to preview token IDs through their canonical decoder/projection contract.
use crate::logits::TokenId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenCandidate<'a> {
    pub token_id: TokenId,
    /// Static per-token text, preserving the custom-constraint contract. This
    /// is not a claim about the text a contextual decoder will publish.
    pub text: &'a str,
    pub is_eos: bool,
}
#[derive(Clone, Copy)]
pub struct TokenCandidateSource<'a> {
    source: Source<'a>,
}
#[derive(Clone, Copy)]
enum Source<'a> {
    Explicit(&'a [TokenCandidate<'a>]),
    Vocabulary {
        texts: &'a [Option<String>],
        endings: &'a [TokenId],
        length: usize,
    },
}
impl<'a> TokenCandidateSource<'a> {
    pub fn from_slice(candidates: &'a [TokenCandidate<'a>]) -> Self {
        Self {
            source: Source::Explicit(candidates),
        }
    }
    pub fn empty() -> Self {
        Self::from_slice(&[])
    }
    pub(crate) fn vocabulary(
        texts: &'a [Option<String>],
        endings: &'a [TokenId],
        length: usize,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            length == 0 || TokenId::try_from(length - 1).is_ok(),
            "constraint vocabulary of {length} entries exceeds token-ID capacity; load addressable token IDs"
        );
        Ok(Self {
            source: Source::Vocabulary {
                texts,
                endings,
                length,
            },
        })
    }
    pub fn len(self) -> usize {
        match self.source {
            Source::Explicit(candidates) => candidates.len(),
            Source::Vocabulary { length, .. } => length,
        }
    }
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }
    pub fn get(self, index: usize) -> Option<TokenCandidate<'a>> {
        match self.source {
            Source::Explicit(candidates) => candidates.get(index).copied(),
            Source::Vocabulary {
                texts,
                endings,
                length,
            } => {
                if index >= length {
                    return None;
                }
                let token_id = index as TokenId;
                Some(TokenCandidate {
                    token_id,
                    text: texts.get(index).and_then(Option::as_deref).unwrap_or(""),
                    is_eos: endings.contains(&token_id),
                })
            }
        }
    }
    pub fn iter(self) -> TokenCandidateIter<'a> {
        TokenCandidateIter {
            source: self,
            position: 0,
        }
    }
    pub(crate) fn validate_mask(self, mask: &[bool]) -> anyhow::Result<()> {
        anyhow::ensure!(
            mask.len() == self.len(),
            "constraint mask has {} entries for {} candidate logits; prepare exactly one decision per candidate before updating constraint state",
            mask.len(),
            self.len()
        );
        Ok(())
    }
}
pub struct TokenCandidateIter<'a> {
    source: TokenCandidateSource<'a>,
    position: usize,
}
impl<'a> Iterator for TokenCandidateIter<'a> {
    type Item = TokenCandidate<'a>;
    fn next(&mut self) -> Option<Self::Item> {
        let candidate = self.source.get(self.position)?;
        self.position += 1;
        Some(candidate)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.len();
        (remaining, Some(remaining))
    }
}
impl ExactSizeIterator for TokenCandidateIter<'_> {
    fn len(&self) -> usize {
        self.source.len() - self.position
    }
}
impl<'a> IntoIterator for TokenCandidateSource<'a> {
    type Item = TokenCandidate<'a>;
    type IntoIter = TokenCandidateIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Test harness exercises the canonical caller-owned API with a real finite
/// payload scope; it returns the funded owner, never a compatibility Vec mask.
#[cfg(test)]
pub(crate) trait ConstraintMaskTestExt: crate::logits::Constraint {
    fn mask_owned_for_test(
        &self,
        context: &crate::logits::ProcessorContext,
        candidates: &[TokenCandidate<'_>],
    ) -> anyhow::Result<crate::ProcessorArray<bool>> {
        let scope = crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024);
        let mut mask = scope.allocate(candidates.len(), crate::ProcessorAllocationRole::Scratch)?;
        let mut prepared = self.prepare(context, &scope)?;
        self.allowed_next_tokens(
            context,
            TokenCandidateSource::from_slice(candidates),
            mask.as_mut_slice(),
            &mut prepared,
        )?;
        Ok(mask)
    }
}
#[cfg(test)]
impl<T: crate::logits::Constraint + ?Sized> ConstraintMaskTestExt for T {}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vocabulary_candidates_borrow_static_text_and_preserve_empty_fallback_and_endings() {
        let texts = vec![Some(String::from("cached token")), None];
        let source = TokenCandidateSource::vocabulary(&texts, &[2], 3).unwrap();
        assert_eq!(
            source.get(0).unwrap().text.as_ptr(),
            texts[0].as_ref().unwrap().as_ptr()
        );
        assert_eq!(source.get(1).unwrap().text, "");
        assert_eq!(source.get(2).unwrap().text, "");
        assert!(source.get(2).unwrap().is_eos);
        assert!(source.get(3).is_none());
        assert_eq!(
            source
                .iter()
                .map(|candidate| candidate.token_id)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        let explicit = [
            TokenCandidate {
                token_id: 17,
                text: "literal metadata",
                is_eos: false,
            },
            TokenCandidate {
                token_id: 3,
                text: "end",
                is_eos: true,
            },
        ];
        let source = TokenCandidateSource::from_slice(&explicit);
        assert_eq!(
            source
                .iter()
                .map(|candidate| candidate.token_id)
                .collect::<Vec<_>>(),
            vec![17, 3]
        );
    }
    #[test]
    fn mask_geometry_is_checked_without_materializing_oversized_candidate_tables() {
        let source = TokenCandidateSource::vocabulary(&[], &[], 2).unwrap();
        assert!(source.validate_mask(&[false]).is_err());
        assert!(source.validate_mask(&[false, false]).is_ok());
        if let Some(length) = (u32::MAX as usize).checked_add(2) {
            assert!(TokenCandidateSource::vocabulary(&[], &[], length).is_err());
        }
    }
}
