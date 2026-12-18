//! Constant-space canonical Strip domain proof over one authored fused unit.
//! Upstream Strip indexes past an empty/all-matching string or overlaps cuts.
//! Those inputs have no canonical result; matching prefixes remain provisional
//! until a nonmatching scalar, enough matching scalars, or genuine EOF.
use anyhow::{Context, ensure};
use std::{
    hash::{Hash, Hasher},
    sync::Arc,
};

#[derive(Debug, thiserror::Error)]
#[error(
    "{path} Strip start={start}/stop={stop} has an undefined canonical boundary on {scalars} all-matching Unicode scalar(s); reduce stripping counts or provide a decoder-valid continuation before publication"
)]
pub(crate) struct UndefinedStripBoundary {
    pub(crate) path: Arc<str>,
    pub(crate) start: usize,
    pub(crate) stop: usize,
    pub(crate) scalars: usize,
}
#[derive(Debug)]
pub(crate) struct StripDomainSpec {
    pub(crate) path: Arc<str>,
    pub(crate) character: char,
    pub(crate) start: usize,
    pub(crate) stop: usize,
    pub(crate) _funding: Arc<crate::ProcessorExternalAdmission>,
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Progress {
    Matching {
        scalars: usize,
        utf8: [u8; 4],
        length: u8,
    },
    Defined,
}
#[derive(Clone, Debug)]
pub(crate) struct StripDomainState {
    spec: Arc<StripDomainSpec>,
    progress: Progress,
}
impl PartialEq for StripDomainState {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.spec, &other.spec) && self.progress == other.progress
    }
}
impl Eq for StripDomainState {}
impl Hash for StripDomainState {
    fn hash<H: Hasher>(&self, h: &mut H) {
        std::ptr::hash(Arc::as_ptr(&self.spec), h);
        self.progress.hash(h);
    }
}
impl StripDomainState {
    pub(crate) fn new(spec: Arc<StripDomainSpec>) -> Self {
        let progress = if spec.stop == 0 {
            Progress::Defined
        } else {
            Progress::Matching {
                scalars: 0,
                utf8: [0; 4],
                length: 0,
            }
        };
        Self { spec, progress }
    }
    pub(crate) fn observe(
        &mut self,
        bytes: &[u8],
        work: &mut crate::byte_stream::StreamWork,
    ) -> anyhow::Result<()> {
        let threshold = self.spec.start.saturating_add(self.spec.stop);
        for &byte in bytes {
            let Progress::Matching {
                scalars,
                utf8,
                length,
            } = &mut self.progress
            else {
                return Ok(());
            };
            work.charge(1, "tokenizer.decoder Strip canonical Unicode boundary")?;
            ensure!(
                usize::from(*length) < utf8.len(),
                "{} Strip received an invalid UTF8 scalar from the preceding decoder; repair tokenizer.decoder",
                self.spec.path
            );
            utf8[usize::from(*length)] = byte;
            *length += 1;
            let character=match std::str::from_utf8(&utf8[..usize::from(*length)]) {
                Ok(text)=>text.chars().next().context("Strip domain lost a nonempty UTF8 scalar")?,
                Err(error) if error.error_len().is_none()=>continue,
                Err(error)=>return Err(error).with_context(||format!("{} Strip received invalid UTF8 from its preceding decoder; repair tokenizer.decoder",self.spec.path)),
            };
            if character != self.spec.character {
                self.progress = Progress::Defined;
                return Ok(());
            }
            *scalars = scalars.checked_add(1).context(
                "Strip canonical scalar count overflows; reduce the actual token budget",
            )?;
            if *scalars >= threshold {
                self.progress = Progress::Defined;
                return Ok(());
            }
            *length = 0;
            utf8.fill(0);
        }
        Ok(())
    }
    pub(crate) fn finish(&self) -> anyhow::Result<()> {
        match &self.progress {
            Progress::Defined => Ok(()),
            Progress::Matching {
                scalars, length, ..
            } => {
                ensure!(
                    *length == 0,
                    "{} Strip ended inside an incomplete UTF8 scalar; repair its preceding decoder",
                    self.spec.path
                );
                // If a nonmatching scalar or start+stop matches had arrived,
                // this state would already be Defined. No history is retained.
                Err(UndefinedStripBoundary {
                    path: self.spec.path.clone(),
                    start: self.spec.start,
                    stop: self.spec.stop,
                    scalars: *scalars,
                }
                .into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::decoders::Decode;
    #[test]
    fn every_utf8_partition_matches_original_strip_defined_and_panicking_domains() {
        let scope = crate::ProcessorAllocationScope::standalone(1024 * 1024);
        let mut defined = 0usize;
        let mut undefined = 0usize;
        for character in ['a', 'é', ' '] {
            let mut strings = Vec::new();
            for len in 0..=4 {
                for mask in 0..1usize << len {
                    strings.push(
                        (0..len)
                            .map(|i| if mask & (1 << i) == 0 { character } else { 'x' })
                            .collect::<String>(),
                    );
                }
            }
            strings.push(std::iter::repeat_n(character, 6).collect());
            for start in 0..=3 {
                for stop in 0..=3 {
                    let original = tokenizers::decoders::Strip::new(character, start, stop);
                    let path: Arc<str> = Arc::from("tokenizer.decoder.Strip");
                    let funding = scope
                        .reserve_external(
                            u64::try_from(size_of::<StripDomainSpec>() + path.len()).unwrap(),
                            crate::ProcessorAllocationRole::Program,
                        )
                        .unwrap();
                    let spec = Arc::new(StripDomainSpec {
                        path,
                        character,
                        start,
                        stop,
                        _funding: Arc::new(funding),
                    });
                    for text in &strings {
                        let valid =
                            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                original.decode_chain(vec![text.clone()])
                            })) {
                                Ok(result) => {
                                    assert!(result.is_ok());
                                    defined += 1;
                                    true
                                }
                                Err(_) => {
                                    undefined += 1;
                                    false
                                }
                            };
                        let bytes = text.as_bytes();
                        let partitions = 1usize << bytes.len().saturating_sub(1);
                        for cuts in 0..partitions {
                            let mut state = StripDomainState::new(spec.clone());
                            let mut work = crate::byte_stream::StreamWork::new(1_000_000);
                            let mut from = 0;
                            for end in 1..=bytes.len() {
                                if end == bytes.len() || cuts & (1 << (end - 1)) != 0 {
                                    state.observe(&bytes[from..end], &mut work).unwrap();
                                    from = end;
                                }
                            }
                            let result = state.finish();
                            assert_eq!(
                                result.is_ok(),
                                valid,
                                "character={character:?} start={start} stop={stop} input={text:?} cuts={cuts}"
                            );
                            if let Err(error) = result {
                                assert!(error.is::<UndefinedStripBoundary>(), "{error:#}");
                            }
                        }
                    }
                }
            }
        }
        assert!(defined > 0 && undefined > 0);
    }
}
