//! Distinct validated domains for the pinned modulo n-gram strategy.
use std::num::NonZeroU16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramModMatchWidth(NonZeroU16);
impl NgramModMatchWidth {
    pub fn new(value: u16) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (1..=1024).contains(&value),
            "ngram-mod n-match {value} is outside 1..=1024; set --spec-ngram-mod-n-match within that range"
        );
        Ok(Self(
            NonZeroU16::new(value).expect("validated positive match width"),
        ))
    }
    pub fn get(self) -> usize {
        usize::from(self.0.get())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramModMinimumDraft(u16);
impl NgramModMinimumDraft {
    pub fn new(value: u16) -> anyhow::Result<Self> {
        anyhow::ensure!(
            value <= 1024,
            "ngram-mod n-min {value} exceeds 1024; set --spec-ngram-mod-n-min to 0..=1024"
        );
        Ok(Self(value))
    }
    pub fn get(self) -> usize {
        usize::from(self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramModMaximumDraft(u16);
impl NgramModMaximumDraft {
    pub fn new(value: u16) -> anyhow::Result<Self> {
        anyhow::ensure!(
            value <= 1024,
            "ngram-mod n-max {value} exceeds 1024; set --spec-ngram-mod-n-max to 0..=1024"
        );
        Ok(Self(value))
    }
    pub fn get(self) -> usize {
        usize::from(self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramModConfig {
    key: NgramModMatchWidth,
    minimum: NgramModMinimumDraft,
    maximum: NgramModMaximumDraft,
}
impl NgramModConfig {
    pub const TABLE_ENTRIES: usize = 4 * 1024 * 1024;
    pub const TABLE_PAYLOAD_BYTES: usize = Self::TABLE_ENTRIES * size_of::<i32>();
    pub fn new(
        key: NgramModMatchWidth,
        minimum: NgramModMinimumDraft,
        maximum: NgramModMaximumDraft,
    ) -> Self {
        // Upstream admits zero and minimum > maximum; neither is normalized.
        Self {
            key,
            minimum,
            maximum,
        }
    }
    pub fn compatibility_diagnostic(self) -> String {
        format!(
            "ngram-mod resolved: n-match={}, n-min={}, n-max={}, table-bytes={}; cache scope is the Native logical-session owner",
            self.key_width().get(),
            self.minimum_draft().get(),
            self.maximum_draft().get(),
            Self::TABLE_PAYLOAD_BYTES
        )
    }
    pub fn key_width(self) -> NgramModMatchWidth {
        self.key
    }
    pub fn minimum_draft(self) -> NgramModMinimumDraft {
        self.minimum
    }
    pub fn maximum_draft(self) -> NgramModMaximumDraft {
        self.maximum
    }
}
impl Default for NgramModConfig {
    fn default() -> Self {
        Self::new(
            NgramModMatchWidth(NonZeroU16::new(24).expect("constant positive match width")),
            NgramModMinimumDraft(48),
            NgramModMaximumDraft(64),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn modulo_width_domains_keep_upstream_zero_and_inverted_limits() -> anyhow::Result<()> {
        for invalid in [0, 1025, u16::MAX] {
            assert!(NgramModMatchWidth::new(invalid).is_err());
        }
        for invalid in [1025, u16::MAX] {
            assert!(NgramModMinimumDraft::new(invalid).is_err());
            assert!(NgramModMaximumDraft::new(invalid).is_err());
        }
        let default = NgramModConfig::default();
        assert_eq!(default.key_width().get(), 24);
        assert_eq!(default.minimum_draft().get(), 48);
        assert_eq!(default.maximum_draft().get(), 64);
        let zero = NgramModConfig::new(
            NgramModMatchWidth::new(1024)?,
            NgramModMinimumDraft::new(1024)?,
            NgramModMaximumDraft::new(0)?,
        );
        assert_eq!(zero.minimum_draft().get(), 1024);
        assert_eq!(zero.maximum_draft().get(), 0);
        Ok(())
    }
}
