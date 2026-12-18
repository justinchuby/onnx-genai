//! Model construction cancellation, independent of request generation stops.
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// A boundary at which construction must revalidate its load ticket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelLoadPhase {
    OpenSource,
    HashSource,
    ResolveModel,
    BuildGraph,
    ParseMetadata,
    LoadSession,
    PublishModel,
    RegistryPublication,
}

/// Shared cancellation capability retained by preparation and worker factories.
/// Existing synchronous constructors explicitly choose `uncancelled()`.
#[derive(Clone, Default)]
pub struct ModelLoadControl {
    cancelled: Arc<AtomicBool>,
    #[cfg(any(test, feature = "test-output-staging"))]
    observer: Option<Arc<dyn Fn(ModelLoadPhase) + Send + Sync>>,
}
impl ModelLoadControl {
    pub fn uncancelled() -> Self {
        Self::default()
    }
    #[cfg(any(test, feature = "test-output-staging"))]
    #[doc(hidden)]
    pub fn with_phase_observer(
        mut self,
        observer: Arc<dyn Fn(ModelLoadPhase) + Send + Sync>,
    ) -> Self {
        self.observer = Some(observer);
        self
    }
    /// Identity proof for registry publication under its exclusive lock.
    pub fn is_same_load(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.cancelled, &other.cancelled)
    }
    /// Cancellation is monotonic. Retrying a failed load requires a fresh control.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
    /// Observe cancellation without running construction phase observers.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
    pub fn check(&self, phase: ModelLoadPhase) -> Result<(), ModelLoadCancelled> {
        #[cfg(any(test, feature = "test-output-staging"))]
        if let Some(observer) = &self.observer {
            observer(phase);
        }
        if self.is_cancelled() {
            Err(ModelLoadCancelled { phase })
        } else {
            Ok(())
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error(
    "model load cancelled during {phase:?}; no ready model may be published from this ticket; retry with a fresh load request"
)]
pub struct ModelLoadCancelled {
    pub phase: ModelLoadPhase,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cancellation_reaches_retained_workers_and_requires_a_fresh_ticket() {
        let ticket = ModelLoadControl::uncancelled();
        let worker = ticket.clone();
        worker.check(ModelLoadPhase::HashSource).unwrap();
        ticket.cancel();
        assert_eq!(
            worker
                .check(ModelLoadPhase::PublishModel)
                .unwrap_err()
                .phase,
            ModelLoadPhase::PublishModel
        );
        assert!(worker.check(ModelLoadPhase::OpenSource).is_err());
        ModelLoadControl::uncancelled()
            .check(ModelLoadPhase::OpenSource)
            .unwrap();
    }
}
