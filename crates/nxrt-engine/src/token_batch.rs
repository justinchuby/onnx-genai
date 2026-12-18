//! Atomic committed Native output ownership and precommit queue reservation.
use crate::{GenerateToken, ProcessorExternalAdmission};

/// A complete verified block. The server accepts this owner atomically; SSE
/// framing may subsequently expose its individual token records.
pub struct CommittedTokenBatch {
    pub(crate) events: Vec<GenerateToken>,
    pub(crate) admission: ProcessorExternalAdmission,
}
impl std::fmt::Debug for CommittedTokenBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommittedTokenBatch")
            .field("events", &self.events)
            .finish_non_exhaustive()
    }
}
impl CommittedTokenBatch {
    pub fn len(&self) -> usize {
        self.events.len()
    }
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }
    pub fn events(&self) -> &[GenerateToken] {
        &self.events
    }
}
/// Retains the actual event-vector backing grant until its iterator is dropped.
pub struct CommittedTokenEvents {
    events: std::vec::IntoIter<GenerateToken>,
    _admission: ProcessorExternalAdmission,
}
impl Iterator for CommittedTokenEvents {
    type Item = GenerateToken;
    fn next(&mut self) -> Option<Self::Item> {
        self.events.next()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.events.size_hint()
    }
}
impl ExactSizeIterator for CommittedTokenEvents {}
impl IntoIterator for CommittedTokenBatch {
    type Item = GenerateToken;
    type IntoIter = CommittedTokenEvents;
    fn into_iter(self) -> Self::IntoIter {
        CommittedTokenEvents {
            events: self.events.into_iter(),
            _admission: self.admission,
        }
    }
}

/// A queue position acquired before physical commit. Publishing consumes the
/// permit and moves prepared owners without allocation, waiting, or failure.
pub trait TokenBatchPermit {
    fn publish(self: Box<Self>, batch: CommittedTokenBatch);
}
/// Sink implementations must reserve bounded queue capacity before returning.
/// A reservation failure leaves the current Native quantum rollback-capable.
pub trait TokenBatchSink {
    fn reserve(&mut self) -> anyhow::Result<Box<dyn TokenBatchPermit>>;
}
