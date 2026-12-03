//! Typed projected output retains the same original output allocation owners.
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, Utf8Text};
use anyhow::{Context, ensure};
use std::sync::Arc;

/// Declared answer and reasoning channels, independent of transport framing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResponseChannels {
    pub content: Utf8Text,
    pub reasoning: Utf8Text,
}
impl ResponseChannels {
    pub(crate) fn append_delta(
        &self,
        tail: &Self,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        fn append(
            left: &Utf8Text,
            right: &Utf8Text,
            scope: &ProcessorAllocationScope,
        ) -> anyhow::Result<Utf8Text> {
            if right.is_empty() {
                return Ok(left.clone());
            }
            if left.is_empty() {
                return Ok(right.clone());
            }
            let bytes = left
                .len()
                .checked_add(right.len())
                .context("projected channel delta length overflows")?;
            Utf8Text::produce(
                scope,
                u64::try_from(bytes)?,
                ProcessorAllocationRole::Output,
                || {
                    let mut output = String::new();
                    output.try_reserve_exact(bytes)?;
                    output.push_str(left.as_str());
                    output.push_str(right.as_str());
                    Ok(output)
                },
            )
        }
        Ok(Self {
            content: append(&self.content, &tail.content, scope)?,
            reasoning: append(&self.reasoning, &tail.reasoning, scope)?,
        })
    }
}

struct ChannelData {
    entries: Vec<ResponseChannels>,
}
/// Immutable token-aligned channel deltas. Empty entries retain original
/// token/logprob positions, including delayed Unicode and true EOF output.
/// The data Arc (including its complete vector) drops before original funding.
#[derive(Clone, Default)]
pub struct ChannelTextFragments {
    data: Option<Arc<ChannelData>>,
    _admission: Option<Arc<crate::ProcessorExternalAdmission>>,
}
impl ChannelTextFragments {
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }
    pub fn get(&self, index: usize) -> Option<&ResponseChannels> {
        self.as_slice().get(index)
    }
    pub fn first(&self) -> Option<&ResponseChannels> {
        self.as_slice().first()
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &ResponseChannels> {
        self.as_slice().iter()
    }
    fn as_slice(&self) -> &[ResponseChannels] {
        self.data
            .as_ref()
            .map_or(&[], |data| data.entries.as_slice())
    }
    pub(crate) fn produce(
        scope: &ProcessorAllocationScope,
        length: usize,
        mut make: impl FnMut(usize) -> anyhow::Result<ResponseChannels>,
    ) -> anyhow::Result<Self> {
        if length == 0 {
            return Ok(Self::default());
        }
        let slots = length
            .checked_mul(std::mem::size_of::<ResponseChannels>())
            .context("per-token channel entry payload overflows; reduce generated token count")?;
        let bytes = u64::try_from(slots)?
            .checked_add(crate::shared_owner::arc_allocation_bytes::<ChannelData>()?)
            .context("token-aligned channel owner layout overflows")?;
        let admission = scope
            .reserve_external(bytes, ProcessorAllocationRole::Output)
            .context("admit actual token-aligned channel slots and Arc owner before allocation")?;
        // Keep every real backing before funding on all refusal/unwind paths.
        let mut candidate = (
            ChannelData {
                entries: Vec::new(),
            },
            admission,
        );
        candidate
            .0
            .entries
            .try_reserve_exact(length)
            .context("allocate admitted token-aligned channel entries")?;
        ensure!(
            candidate.0.entries.capacity() <= length,
            "channel allocator returned {} entry slots beyond the admitted {length}; report the allocator/source mismatch before publishing output",
            candidate.0.entries.capacity()
        );
        for index in 0..length {
            candidate.0.entries.push(make(index)?);
        }
        Ok(Self {
            data: Some(Arc::new(candidate.0)),
            _admission: Some(Arc::new(candidate.1)),
        })
    }
}
impl std::fmt::Debug for ChannelTextFragments {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}
impl PartialEq for ChannelTextFragments {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}
impl Eq for ChannelTextFragments {}
