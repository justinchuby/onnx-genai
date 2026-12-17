//! Resolved, inspectable configuration for the two pinned n-gram map strategies.
use anyhow::Context as _;
use std::num::{NonZeroU16, NonZeroU32};

/// The key width and proposal width are intentionally different Rust types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramKeyWidth(NonZeroU16);
impl NgramKeyWidth {
    pub fn new(value: u16) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (1..=1024).contains(&value),
            "n-gram map key width {value} is outside 1..=1024; set --spec-ngram-map-k-size-n or --spec-ngram-map-k4v-size-n within that range"
        );
        Ok(Self(NonZeroU16::new(value).context(
            "n-gram map key width must be positive; set its size-n to 1..=1024",
        )?))
    }
    pub fn get(self) -> usize {
        usize::from(self.0.get())
    }
}
impl Default for NgramKeyWidth {
    fn default() -> Self {
        Self(NonZeroU16::new(12).expect("constant positive key width"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramDraftWidth(NonZeroU16);
impl NgramDraftWidth {
    pub fn new(value: u16) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (1..=1024).contains(&value),
            "n-gram map draft width {value} is outside 1..=1024; set --spec-ngram-map-k-size-m or --spec-ngram-map-k4v-size-m within that range"
        );
        Ok(Self(NonZeroU16::new(value).context(
            "n-gram map draft width must be positive; set its size-m to 1..=1024",
        )?))
    }
    pub fn get(self) -> usize {
        usize::from(self.0.get())
    }
}
impl Default for NgramDraftWidth {
    fn default() -> Self {
        Self(NonZeroU16::new(48).expect("constant positive draft width"))
    }
}

/// Retain both the authored CLI value and the pinned effective uint16 value.
/// Upstream parses a positive signed int and then stores it in uint16_t.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramMapMinHits(NonZeroU32);
impl NgramMapMinHits {
    pub fn new(value: u32) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (1..=i32::MAX as u32).contains(&value),
            "n-gram map min-hits {value} is outside 1..=2147483647; set --spec-ngram-map-k-min-hits or --spec-ngram-map-k4v-min-hits to a positive signed-int value"
        );
        Ok(Self(NonZeroU32::new(value).context(
            "n-gram map authored min-hits must be positive; set min-hits to at least 1",
        )?))
    }
    pub fn authored(self) -> u32 {
        self.0.get()
    }
    /// Deliberate upstream uint16 storage conversion, exposed in diagnostics.
    pub fn effective(self) -> u16 {
        self.0.get() as u16
    }
}
impl Default for NgramMapMinHits {
    fn default() -> Self {
        Self(NonZeroU32::MIN)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NgramMapKind {
    Key,
    KeyFourValues,
}
impl NgramMapKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Key => "ngram-map-k",
            Self::KeyFourValues => "ngram-map-k4v",
        }
    }
}

/// Only validated typed widths can construct a resolved map configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramMapConfig {
    kind: NgramMapKind,
    key_width: NgramKeyWidth,
    draft_width: NgramDraftWidth,
    min_hits: NgramMapMinHits,
}
impl NgramMapConfig {
    pub fn new(
        kind: NgramMapKind,
        key_width: NgramKeyWidth,
        draft_width: NgramDraftWidth,
        min_hits: NgramMapMinHits,
    ) -> Self {
        Self {
            kind,
            key_width,
            draft_width,
            min_hits,
        }
    }
    pub fn default_for(kind: NgramMapKind) -> Self {
        Self::new(
            kind,
            NgramKeyWidth::default(),
            NgramDraftWidth::default(),
            NgramMapMinHits::default(),
        )
    }
    pub fn kind(self) -> NgramMapKind {
        self.kind
    }
    pub fn key_width(self) -> NgramKeyWidth {
        self.key_width
    }
    pub fn draft_width(self) -> NgramDraftWidth {
        self.draft_width
    }
    pub fn min_hits(self) -> NgramMapMinHits {
        self.min_hits
    }
    pub fn compatibility_diagnostic(self) -> String {
        let mut message = format!(
            "{} resolved: size-n={}, size-m={}, min-hits={}, effective-u16-min-hits={}",
            self.kind.as_str(),
            self.key_width.get(),
            self.draft_width.get(),
            self.min_hits.authored(),
            self.min_hits.effective()
        );
        if self.kind == NgramMapKind::Key {
            message.push_str(
                "; pinned map-k retains min-hits but does not use it in proposal selection",
            );
        }
        message
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn map_width_domains_are_distinct_validated_and_keep_upstream_defaults() {
        for invalid in [0, 1025, u16::MAX] {
            assert!(NgramKeyWidth::new(invalid).is_err());
            assert!(NgramDraftWidth::new(invalid).is_err());
        }
        assert_eq!(NgramKeyWidth::new(1).unwrap().get(), 1);
        assert_eq!(NgramDraftWidth::new(1024).unwrap().get(), 1024);
        for kind in [NgramMapKind::Key, NgramMapKind::KeyFourValues] {
            let c = NgramMapConfig::default_for(kind);
            assert_eq!(c.kind(), kind);
            assert_eq!(c.key_width().get(), 12);
            assert_eq!(c.draft_width().get(), 48);
            assert_eq!(c.min_hits().authored(), 1);
            assert_eq!(c.min_hits().effective(), 1);
        }
    }
    #[test]
    fn map_hits_keep_authored_value_and_explicit_upstream_uint16_conversion() {
        assert!(NgramMapMinHits::new(0).is_err());
        assert!(NgramMapMinHits::new(i32::MAX as u32 + 1).is_err());
        for (authored, effective) in [
            (1, 1),
            (65535, 65535),
            (65536, 0),
            (65537, 1),
            (i32::MAX as u32, 65535),
        ] {
            let h = NgramMapMinHits::new(authored).unwrap();
            assert_eq!(h.authored(), authored);
            assert_eq!(h.effective(), effective);
            for kind in [NgramMapKind::Key, NgramMapKind::KeyFourValues] {
                let c = NgramMapConfig::new(
                    kind,
                    NgramKeyWidth::default(),
                    NgramDraftWidth::default(),
                    h,
                );
                let text = c.compatibility_diagnostic();
                assert!(text.contains(kind.as_str()));
                assert!(text.contains(&format!("min-hits={authored}")));
                assert!(text.contains(&format!("effective-u16-min-hits={effective}")));
                assert_eq!(text.contains("does not use"), kind == NgramMapKind::Key);
            }
        }
    }
}
