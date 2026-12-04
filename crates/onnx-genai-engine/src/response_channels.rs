//! Typed projected output retains the same original output allocation owners.
use crate::Utf8Text;
use anyhow::Context;
use std::sync::Arc;

/// Declared answer and reasoning channels, independent of transport framing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResponseChannels {
    pub content: Utf8Text,
    pub reasoning: Utf8Text,
    /// Canonical cumulative channel protocol observations. Fragments are
    /// provisional; calls are executable only after the generation commits.
    pub protocol: Option<Arc<onnx_genai_metadata::tool_protocol::channel_xml::ChannelXmlSnapshot>>,
}

struct ChannelData {
    entries: Vec<ResponseChannels>,
}
/// Immutable token-aligned channel deltas. Empty entries retain original
/// token/logprob positions, including delayed Unicode and true EOF output.
/// Empty rows retain token positions when a later private field replaces text.
#[derive(Clone, Default)]
pub struct ChannelTextFragments {
    data: Option<Arc<ChannelData>>,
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
        length: usize,
        mut make: impl FnMut(usize) -> anyhow::Result<ResponseChannels>,
    ) -> anyhow::Result<Self> {
        if length == 0 {
            return Ok(Self::default());
        }
        let mut candidate = ChannelData {
            entries: Vec::new(),
        };
        candidate
            .entries
            .try_reserve_exact(length)
            .context("allocate token-aligned channel entries")?;
        for index in 0..length {
            candidate.entries.push(make(index)?);
        }
        Ok(Self {
            data: Some(Arc::new(candidate)),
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
