//! Transport-independent health. Sampling never waits for an engine command.
use crate::{Runtime, driver::WorkerRuntimeStatus, registry::RegistryError, worker::WorkerHealth};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeHealth {
    Healthy,
    Degraded,
    Recovering,
    Unhealthy,
}

impl RuntimeHealth {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::Degraded => "degraded",
            Self::Recovering => "recovering",
            Self::Unhealthy => "unhealthy",
        }
    }
}

#[derive(Debug)]
pub struct RuntimeHealthSnapshot {
    pub state: RuntimeHealth,
    /// The default model can accept work, including ordinary lazy loads.
    pub ready: bool,
    pub default_model: Option<String>,
    pub workers: Vec<(String, WorkerRuntimeStatus)>,
    pub quarantined_bytes: u64,
    pub quarantined_allocations: usize,
    pub pending_release_bytes: u64,
    pub oldest_pending_release: std::time::Duration,
    pub device_losses: u64,
    pub completion_unknown: u64,
    pub lost_mechanisms: usize,
}

impl RuntimeHealthSnapshot {
    pub(crate) fn classify(&mut self, stopping: bool, loading_default: bool) {
        let mut default_loaded = false;
        let mut default_available = false;
        let mut failed = false;
        let mut starting = false;
        for (model, status) in &self.workers {
            let default = Some(model) == self.default_model.as_ref();
            default_loaded |= default;
            match status.worker.health {
                WorkerHealth::Healthy => default_available |= default,
                WorkerHealth::Starting => starting |= default,
                _ => failed = true,
            }
        }
        self.state = if stopping || self.lost_mechanisms != 0 {
            RuntimeHealth::Unhealthy
        } else if !default_available && (loading_default || starting) {
            RuntimeHealth::Recovering
        } else if default_loaded && !default_available {
            RuntimeHealth::Unhealthy
        } else if failed || self.quarantined_allocations != 0 {
            RuntimeHealth::Degraded
        } else {
            RuntimeHealth::Healthy
        };
        self.ready = self.default_model.is_some()
            && matches!(self.state, RuntimeHealth::Healthy | RuntimeHealth::Degraded);
    }
}

impl Runtime {
    /// Process memory and worker observations, including the routing default.
    pub fn health(&self) -> Result<RuntimeHealthSnapshot, RegistryError> {
        self.registry.health()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_load_quarantine_and_device_loss_have_distinct_states() {
        let mut report = RuntimeHealthSnapshot {
            state: RuntimeHealth::Healthy,
            ready: false,
            default_model: None,
            workers: vec![],
            quarantined_bytes: 0,
            quarantined_allocations: 0,
            pending_release_bytes: 0,
            oldest_pending_release: Default::default(),
            device_losses: 1,
            completion_unknown: 0,
            lost_mechanisms: 0,
        };
        report.classify(false, false);
        assert!(!report.ready);
        report.default_model = Some("lazy".into());
        report.classify(false, true);
        assert_eq!(report.state, RuntimeHealth::Recovering);
        assert!(!report.ready);
        report.classify(false, false);
        assert_eq!(report.state, RuntimeHealth::Healthy);
        assert!(report.ready);
        report.quarantined_allocations = 1;
        report.classify(false, false);
        assert_eq!(report.state, RuntimeHealth::Degraded);
        assert!(report.ready);
        report.lost_mechanisms = 1;
        report.classify(false, false);
        assert_eq!(report.state, RuntimeHealth::Unhealthy);
        assert!(!report.ready);
    }
}
