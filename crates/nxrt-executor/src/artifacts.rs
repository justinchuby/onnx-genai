//! Provider artifact identity, transactional build cleanup, readiness, and captured use leases.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use nxrt_ep_api::executor_artifacts::{
    ExecutorArtifactGeneration, ExecutorArtifactPending, ExecutorArtifactPolicy,
    ExecutorArtifactProviderId, ExecutorArtifactReadinessEpoch, ExecutorArtifactState,
    ExecutorArtifactUseGuard, ExecutorInstanceId, ExecutorRouteResidencyConfig,
};
use nxrt_ep_api::{EpError, ExecutionProvider, FinalizedExpertBank};
use nxrt_ir::Graph;

use crate::{RuntimeError, RuntimeResult as Result};

static NEXT_EXECUTOR_INSTANCE: AtomicU64 = AtomicU64::new(1);
static NEXT_ARTIFACT_GENERATION: AtomicU64 = AtomicU64::new(1);

fn allocate_non_reusable_identity(counter: &AtomicU64, exhausted: &'static str) -> Result<u64> {
    counter
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
            next.checked_add(1)
        })
        .map_err(|_| EpError::KernelFailed(exhausted.to_string()).into())
}

fn issue_executor_instance_id() -> Result<ExecutorInstanceId> {
    allocate_non_reusable_identity(
        &NEXT_EXECUTOR_INSTANCE,
        "executor instance id space exhausted; refusing to wrap and create an ABA collision",
    )
    .map(ExecutorInstanceId::from_raw)
}

fn issue_artifact_generation() -> Result<ExecutorArtifactGeneration> {
    allocate_non_reusable_identity(
        &NEXT_ARTIFACT_GENERATION,
        "executor artifact generation space exhausted; refusing to wrap and create an ABA collision",
    )
    .map(ExecutorArtifactGeneration::from_raw)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExecutorArtifactConfig {
    policy: ExecutorArtifactPolicy,
    executor: ExecutorInstanceId,
    generation: ExecutorArtifactGeneration,
}

impl ExecutorArtifactConfig {
    fn issue(policy: ExecutorArtifactPolicy, executor: ExecutorInstanceId) -> Result<Self> {
        Ok(Self {
            policy,
            executor,
            generation: issue_artifact_generation()?,
        })
    }

    fn executor(self) -> ExecutorInstanceId {
        self.executor
    }

    fn provider(self) -> nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId {
        self.policy.provider()
    }

    fn generation(self) -> ExecutorArtifactGeneration {
        self.generation
    }

    fn route_residency(self) -> ExecutorRouteResidencyConfig {
        self.policy.route_residency()
    }
}

fn drain_executor_artifacts_panic_safe(
    ep: &dyn ExecutionProvider,
    config: ExecutorArtifactConfig,
) -> nxrt_ep_api::Result<()> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ep.drain_executor_artifacts(config.provider(), config.executor(), config.generation())
    }))
    .unwrap_or_else(|_| {
        Err(EpError::KernelFailed(format!(
            "{} executor {} generation {} provider-artifact rollback panicked; provider cleanup \
             must be panic-free",
            ep.name(),
            config.executor().get(),
            config.generation().get(),
        )))
    })
}

pub fn cleanup_provider_call<T>(
    ep: &dyn ExecutionProvider,
    operation: &'static str,
    call: impl FnOnce() -> nxrt_ep_api::Result<T>,
) -> nxrt_ep_api::Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)).unwrap_or_else(|payload| {
        let reason = payload.downcast_ref::<String>().map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("non-string Rust panic payload");
        Err(EpError::KernelFailed(format!("{} panicked while {operation}: {reason}; keep unresolved ownership quarantined and reload this provider", ep.name())))
    })
}
pub fn record_cleanup_error(first: &mut Option<EpError>, error: EpError) {
    if first.is_some() {
        eprintln!("[nxrt-session] additional executor cleanup failure: {error}");
    } else {
        *first = Some(error);
    }
}

#[derive(Clone)]
struct ProviderArtifactRequirement(
    Arc<dyn nxrt_ep_api::executor_artifacts::ExecutorArtifactRequirementState>,
);

impl std::fmt::Debug for ProviderArtifactRequirement {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ProviderArtifactRequirement")
            .finish_non_exhaustive()
    }
}

/// The exact requirement, including a certified absence of a lease, baked
/// into a capture after its provider artifacts completed finalization.
#[derive(Clone, Debug)]
pub struct CapturedProviderArtifactRequirement {
    config: ExecutorArtifactConfig,
    requirement: Option<ProviderArtifactRequirement>,
}

#[derive(Clone, Debug)]
enum ProviderArtifactOutcome {
    Unfinalized,
    Pending(ExecutorArtifactPending),
    Failed(String),
    Complete {
        route_residency: ExecutorRouteResidency,
        requirement: Option<ProviderArtifactRequirement>,
    },
}

/// Resolved route behavior. This reports, but does not confer, artifact authority.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExecutorRouteResidency {
    #[default]
    Disabled,
    Declined,
    Required {
        owner: ExecutorInstanceId,
    },
}

impl ExecutorRouteResidency {
    pub fn owner(self) -> Option<ExecutorInstanceId> {
        match self {
            Self::Required { owner } => Some(owner),
            Self::Disabled | Self::Declined => None,
        }
    }

    pub fn is_required(self) -> bool {
        self.owner().is_some()
    }
}

/// The executor's sole authority for whether provider-owned artifacts may be
/// used by eager execution, capture, or replay.
#[derive(Clone, Debug)]
struct ProviderArtifactReadiness {
    epoch: ExecutorArtifactReadinessEpoch,
    outcome: ProviderArtifactOutcome,
}

impl Default for ProviderArtifactReadiness {
    fn default() -> Self {
        Self {
            epoch: ExecutorArtifactReadinessEpoch::INITIAL,
            outcome: ProviderArtifactOutcome::Unfinalized,
        }
    }
}

impl ProviderArtifactReadiness {
    /// No execution has acquired an artifact epoch at this initial boundary.
    /// Typed Pending/Failed and every later epoch must keep the normal gate.
    fn is_initial_unfinalized(&self) -> bool {
        self.epoch == ExecutorArtifactReadinessEpoch::INITIAL
            && matches!(self.outcome, ProviderArtifactOutcome::Unfinalized)
    }

    fn checked_next_epoch(&self) -> Result<ExecutorArtifactReadinessEpoch> {
        self.epoch
            .get()
            .checked_add(1)
            .map(ExecutorArtifactReadinessEpoch::new)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "executor artifact readiness epoch space exhausted; refusing to wrap and \
                     authorize an ABA-stale provider artifact"
                        .to_string(),
                )
                .into()
            })
    }

    fn advance_to(&mut self, epoch: ExecutorArtifactReadinessEpoch) {
        if epoch > self.epoch {
            self.epoch = epoch;
            self.outcome = ProviderArtifactOutcome::Unfinalized;
        }
    }

    fn needs_finalization(&self) -> bool {
        matches!(self.outcome, ProviderArtifactOutcome::Unfinalized)
    }

    /// Finalize the current specialization exactly once, then require its
    /// outcome before any eager execution, capture, or replay.
    fn finalize_if_needed(
        &mut self,
        ep: &dyn ExecutionProvider,
        config: ExecutorArtifactConfig,
        graph: &Graph,
        finalized_banks: &[FinalizedExpertBank],
    ) -> Result<()> {
        let executor = config.executor();
        if self.needs_finalization() {
            match ep.inspect_executor_artifacts(
                config.provider(),
                config.executor(),
                config.generation(),
                self.epoch,
                graph,
                finalized_banks,
            ) {
                Ok(report) => {
                    if report.provider() != config.provider()
                        || report.executor() != config.executor()
                        || report.generation() != config.generation()
                        || report.readiness() != self.epoch
                    {
                        self.outcome = ProviderArtifactOutcome::Failed(format!(
                            "provider artifact report mismatch: returned provider {} executor {} \
                             generation {} epoch {}, expected provider {} executor {} generation {} \
                             epoch {}",
                            report.provider().get(),
                            report.executor().get(),
                            report.generation().get(),
                            report.readiness().get(),
                            config.provider().get(),
                            config.executor().get(),
                            config.generation().get(),
                            self.epoch.get(),
                        ));
                    } else {
                        self.outcome = match (config.route_residency(), report.into_state()) {
                            (
                                ExecutorRouteResidencyConfig::Disabled,
                                ExecutorArtifactState::Disabled,
                            ) => ProviderArtifactOutcome::Complete {
                                route_residency: ExecutorRouteResidency::Disabled,
                                requirement: None,
                            },
                            (
                                ExecutorRouteResidencyConfig::Enabled,
                                ExecutorArtifactState::Declined,
                            ) => ProviderArtifactOutcome::Complete {
                                route_residency: ExecutorRouteResidency::Declined,
                                requirement: None,
                            },
                            (
                                ExecutorRouteResidencyConfig::Enabled,
                                ExecutorArtifactState::Required,
                            ) => match ep.executor_artifact_requirement(
                                config.provider(),
                                config.executor(),
                                config.generation(),
                            ) {
                                Ok(Some(state)) => ProviderArtifactOutcome::Complete {
                                    route_residency: ExecutorRouteResidency::Required {
                                        owner: executor,
                                    },
                                    requirement: Some(ProviderArtifactRequirement(state)),
                                },
                                Ok(None) => ProviderArtifactOutcome::Failed(format!(
                                    "{} reported required artifacts for executor {} generation {}, \
                                     but retained no exact use requirement",
                                    ep.name(),
                                    config.executor().get(),
                                    config.generation().get(),
                                )),
                                Err(error) => ProviderArtifactOutcome::Failed(error.to_string()),
                            },
                            (
                                ExecutorRouteResidencyConfig::Enabled,
                                ExecutorArtifactState::Pending(pending),
                            ) => ProviderArtifactOutcome::Pending(pending),
                            (policy, state) => ProviderArtifactOutcome::Failed(format!(
                                "provider artifact state {state:?} is incompatible with immutable \
                                 route-residency policy {policy:?}",
                            )),
                        };
                    }
                }
                Err(error) => {
                    self.outcome = ProviderArtifactOutcome::Failed(error.to_string());
                }
            }
        }
        self.require_complete(ep.name(), executor)
    }

    /// Acquire the exact provider-owned use lease selected by private session
    /// finalization or baked into a captured graph.
    fn acquire_use(
        &self,
        provider: &str,
        config: ExecutorArtifactConfig,
        exact_requirement: Option<&CapturedProviderArtifactRequirement>,
    ) -> Result<Option<Box<dyn nxrt_ep_api::executor_artifacts::ExecutorArtifactUseGuard>>> {
        self.require_complete(provider, config.executor())?;
        let current = self.requirement();
        let requirement = if let Some(captured) = exact_requirement {
            if captured.config != config {
                return Err(RuntimeError::Internal(format!(
                    "baked provider-artifact requirement names provider {} executor {} generation {}, \
                     but the active private session scope is provider {} executor {} generation {}",
                    captured.config.provider().get(),
                    captured.config.executor().get(),
                    captured.config.generation().get(),
                    config.provider().get(),
                    config.executor().get(),
                    config.generation().get(),
                )));
            }
            if captured.requirement.is_none() && current.is_some() {
                return Err(RuntimeError::Internal(
                    "device graph was captured without a provider-artifact lease, but the active scope now requires one; retire and recapture the graph".into(),
                ));
            }
            captured.requirement.as_ref()
        } else {
            current
        };
        requirement
            .map(|requirement| requirement.0.acquire_use())
            .transpose()
            .map_err(Into::into)
    }

    fn requirement(&self) -> Option<&ProviderArtifactRequirement> {
        match &self.outcome {
            ProviderArtifactOutcome::Complete { requirement, .. } => requirement.as_ref(),
            _ => None,
        }
    }

    fn captured_requirement(
        &self,
        provider: &str,
        config: ExecutorArtifactConfig,
    ) -> Result<CapturedProviderArtifactRequirement> {
        self.require_complete(provider, config.executor())?;
        Ok(CapturedProviderArtifactRequirement {
            config,
            requirement: self.requirement().cloned(),
        })
    }

    fn require_complete(&self, provider: &str, executor: ExecutorInstanceId) -> Result<()> {
        match &self.outcome {
            ProviderArtifactOutcome::Complete { .. } => Ok(()),
            ProviderArtifactOutcome::Unfinalized => {
                Err(RuntimeError::ExecutionProviderArtifactsPending {
                    provider: provider.to_string(),
                    executor: executor.get(),
                    readiness_epoch: self.epoch.get(),
                    reason: "provider artifact finalization has not reached a terminal outcome"
                        .to_string(),
                })
            }
            ProviderArtifactOutcome::Pending(pending) => {
                Err(RuntimeError::ExecutionProviderArtifactsPending {
                    provider: provider.to_string(),
                    executor: executor.get(),
                    readiness_epoch: self.epoch.get(),
                    reason: pending.reason(),
                })
            }
            ProviderArtifactOutcome::Failed(reason) => {
                Err(RuntimeError::ExecutionProviderArtifactFinalizationFailed {
                    provider: provider.to_string(),
                    executor: executor.get(),
                    readiness_epoch: self.epoch.get(),
                    reason: reason.clone(),
                })
            }
        }
    }

    fn route_residency(
        &self,
        provider: &str,
        executor: ExecutorInstanceId,
    ) -> Result<ExecutorRouteResidency> {
        self.require_complete(provider, executor)?;
        match self.outcome {
            ProviderArtifactOutcome::Complete {
                route_residency, ..
            } => Ok(route_residency),
            _ => unreachable!("require_complete accepted only a complete outcome"),
        }
    }
}

/// Read-only routing labels minted by the native artifact transaction.
///
/// The lifecycle identity cannot be named or constructed by callers.
///
/// ```compile_fail
/// use nxrt_executor::artifacts::ExecutorArtifactConfig;
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArtifactScope(ExecutorArtifactConfig);

impl ArtifactScope {
    pub fn provider(self) -> ExecutorArtifactProviderId {
        self.0.provider()
    }

    pub fn executor(self) -> ExecutorInstanceId {
        self.0.executor()
    }

    pub fn generation(self) -> ExecutorArtifactGeneration {
        self.0.generation()
    }

    pub fn route_residency(self) -> ExecutorRouteResidencyConfig {
        self.0.route_residency()
    }
}

struct ArtifactAuthority {
    ep: Arc<dyn ExecutionProvider>,
    config: ExecutorArtifactConfig,
    retired: Mutex<bool>,
}

impl ArtifactAuthority {
    fn issue(ep: Arc<dyn ExecutionProvider>, instance_id: ExecutorInstanceId) -> Result<Self> {
        let policy = ep.executor_artifact_policy()?;
        if policy.device() != ep.device_id() {
            return Err(EpError::KernelFailed(format!(
                "{} returned executor artifact configuration for device {:?}, but the provider \
                 is bound to device {:?}; rebuild the provider with one authoritative device",
                ep.name(),
                policy.device(),
                ep.device_id(),
            ))
            .into());
        }
        Ok(Self {
            ep,
            config: ExecutorArtifactConfig::issue(policy, instance_id)?,
            retired: Mutex::new(false),
        })
    }

    fn drain(&self) -> nxrt_ep_api::Result<()> {
        // A provider panic during build use must not prevent exact rollback.
        let mut retired = self
            .retired
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if std::mem::replace(&mut *retired, true) {
            return Ok(());
        }
        drop(retired);
        drain_executor_artifacts_panic_safe(self.ep.as_ref(), self.config)
    }

    fn active_build(&self) -> Result<MutexGuard<'_, bool>> {
        let retired = self.retired.lock().map_err(|_| {
            RuntimeError::Internal(
                "provider artifact transaction panicked during build; discard it and rebuild with a fresh scope".into(),
            )
        })?;
        if *retired {
            return Err(RuntimeError::Internal(
                "provider artifact transaction has already retired this scope; rebuild before finalizing or acquiring artifacts".into(),
            ));
        }
        Ok(retired)
    }
}

/// Both errors are retained when a caller's construction or policy fails and
/// the selected provider cannot roll back that build.
#[derive(Debug)]
pub struct ArtifactBuildFailure<E> {
    pub build: E,
    pub rollback: Option<EpError>,
}

/// Owns the unfinished provider artifact scope. An unfinished build drains
/// that exact scope even if a caller-supplied preparation hook unwinds.
pub struct ArtifactBuildTransaction {
    authority: Arc<ArtifactAuthority>,
    active: bool,
    issued_compiled_owner: bool,
    // The failed drain remains authoritative after its saved error is consumed.
    rollback_failed: bool,
    deferred_buffer_cleanup_error: Option<EpError>,
}

impl ArtifactBuildTransaction {
    pub fn begin(ep: Arc<dyn ExecutionProvider>) -> Result<Self> {
        Ok(Self {
            authority: Arc::new(ArtifactAuthority::issue(ep, issue_executor_instance_id()?)?),
            active: true,
            issued_compiled_owner: false,
            rollback_failed: false,
            deferred_buffer_cleanup_error: None,
        })
    }

    pub fn scope(&self) -> ArtifactScope {
        ArtifactScope(self.authority.config)
    }

    pub(crate) fn active_provider(&self) -> Result<&Arc<dyn ExecutionProvider>> {
        if !self.active {
            return Err(RuntimeError::Internal(
                "initializer staging requires an active executor artifact transaction; restart compilation before allocating graph backing".into(),
            ));
        }
        drop(self.authority.active_build()?);
        Ok(&self.authority.ep)
    }

    pub fn rebind(&mut self, ep: Arc<dyn ExecutionProvider>) -> Result<()> {
        if !self.active || self.issued_compiled_owner {
            return Err(RuntimeError::Internal(
                "provider replacement must occur before selected runtime assembly; start a new build to change this provider".into(),
            ));
        }
        let authority = ArtifactAuthority::issue(ep, self.scope().executor())?;
        self.abort()?;
        self.authority = Arc::new(authority);
        self.active = true;
        Ok(())
    }

    pub fn prepare_runtime(&mut self) -> Result<CompiledProviderArtifacts> {
        if !self.active || self.issued_compiled_owner {
            return Err(RuntimeError::Internal(
                "selected build has no unclaimed artifact scope; assemble only one runtime for each provider transaction".into(),
            ));
        }
        self.issued_compiled_owner = true;
        Ok(CompiledProviderArtifacts {
            authority: Arc::clone(&self.authority),
            readiness: ProviderArtifactReadiness::default(),
            committed: false,
        })
    }

    fn abort(&mut self) -> nxrt_ep_api::Result<()> {
        if let Some(error) = self.deferred_buffer_cleanup_error.take() {
            return Err(error);
        }
        if !std::mem::replace(&mut self.active, false) {
            return Ok(());
        }
        let result = self.authority.drain();
        self.rollback_failed = result.is_err();
        result
    }

    pub fn record_buffer_cleanup_error(&mut self, error: EpError) {
        record_cleanup_error(&mut self.deferred_buffer_cleanup_error, error);
    }

    pub fn abort_for_buffer_cleanup(&mut self) -> bool {
        match self.abort() {
            Ok(()) => true,
            Err(error) => {
                self.record_buffer_cleanup_error(error);
                false
            }
        }
    }

    /// Transfer the exact scope or roll it back. If handoff and rollback both
    /// fail, quarantine the unpublished runtime's buffers before dropping it.
    pub fn finish<T, E: From<RuntimeError>>(
        mut self,
        result: std::result::Result<T, E>,
        artifacts: impl FnOnce(&mut T) -> &mut CompiledProviderArtifacts,
        quarantine: impl FnOnce(&mut T),
    ) -> std::result::Result<T, ArtifactBuildFailure<E>> {
        let build = match result {
            Ok(mut selected) => {
                let build = match self.commit(artifacts(&mut selected)) {
                    Ok(()) => return Ok(selected),
                    Err(error) => error.into(),
                };
                let rollback = self.abort().err();
                if self.rollback_failed || rollback.is_some() {
                    quarantine(&mut selected);
                }
                drop(selected);
                return Err(ArtifactBuildFailure { build, rollback });
            }
            Err(build) => build,
        };
        Err(ArtifactBuildFailure {
            build,
            rollback: self.abort().err(),
        })
    }

    fn commit(&mut self, owner: &mut CompiledProviderArtifacts) -> Result<()> {
        if let Some(source) = self.deferred_buffer_cleanup_error.take() {
            return Err(RuntimeError::ArtifactCommitCleanupFailed { source });
        }
        if !self.active
            || !self.issued_compiled_owner
            || !Arc::ptr_eq(&self.authority, &owner.authority)
        {
            return Err(RuntimeError::Internal(
                "selected runtime does not own this build's active artifact scope; discard it and rebuild with the original provider transaction".into(),
            ));
        }
        let _active_build = self.authority.active_build()?;
        self.active = false;
        owner.committed = true;
        Ok(())
    }
}

impl Drop for ArtifactBuildTransaction {
    fn drop(&mut self) {
        if (self.active || self.deferred_buffer_cleanup_error.is_some())
            && let Err(error) = self.abort()
        {
            eprintln!(
                "[nxrt-session] panic-time provider-artifact rollback failed for executor \
                 {} generation {}: {error}",
                self.scope().executor().get(),
                self.scope().generation().get(),
            );
        }
    }
}

/// The selected executor's sole artifact owner: provider identity, readiness,
/// and exact capture requirements cannot be assembled from separate scopes.
pub struct CompiledProviderArtifacts {
    authority: Arc<ArtifactAuthority>,
    readiness: ProviderArtifactReadiness,
    committed: bool,
}

impl CompiledProviderArtifacts {
    pub(crate) fn execution_provider(&self) -> &dyn ExecutionProvider {
        self.authority.ep.as_ref()
    }

    pub(crate) fn active_build_guard(&self) -> Result<Option<MutexGuard<'_, bool>>> {
        Self::guard_build(&self.authority, self.committed)
    }

    fn guard_build(
        authority: &ArtifactAuthority,
        committed: bool,
    ) -> Result<Option<MutexGuard<'_, bool>>> {
        (!committed).then(|| authority.active_build()).transpose()
    }

    pub fn scope(&self) -> ArtifactScope {
        ArtifactScope(self.authority.config)
    }

    pub fn is_initial_unfinalized(&self) -> bool {
        self.readiness.is_initial_unfinalized()
    }

    pub fn checked_next_epoch(&self) -> Result<ExecutorArtifactReadinessEpoch> {
        self.readiness.checked_next_epoch()
    }

    pub fn advance_to(&mut self, epoch: ExecutorArtifactReadinessEpoch) {
        self.readiness.advance_to(epoch);
    }

    pub fn finalize_if_needed(
        &mut self,
        graph: &Graph,
        finalized_banks: &[FinalizedExpertBank],
    ) -> Result<()> {
        let _active_build = Self::guard_build(&self.authority, self.committed)?;
        self.readiness.finalize_if_needed(
            self.authority.ep.as_ref(),
            self.authority.config,
            graph,
            finalized_banks,
        )
    }

    pub fn acquire_use(
        &self,
        exact_requirement: Option<&CapturedProviderArtifactRequirement>,
    ) -> Result<Option<Box<dyn ExecutorArtifactUseGuard>>> {
        let _active_build = self.active_build_guard()?;
        self.readiness.acquire_use(
            self.authority.ep.name(),
            self.authority.config,
            exact_requirement,
        )
    }

    pub fn captured_requirement(&self) -> Result<CapturedProviderArtifactRequirement> {
        let _active_build = self.active_build_guard()?;
        self.readiness
            .captured_requirement(self.authority.ep.name(), self.authority.config)
    }

    pub fn route_residency(&self) -> Result<ExecutorRouteResidency> {
        let _active_build = self.active_build_guard()?;
        self.readiness
            .route_residency(self.authority.ep.name(), self.scope().executor())
    }

    /// Drain after the executor has retired its graph slots, before releasing
    /// buffers that might still be visible to provider-owned artifacts.
    pub fn drain(&mut self) -> nxrt_ep_api::Result<()> {
        if !std::mem::take(&mut self.committed) {
            return Err(EpError::KernelFailed(
                "cannot drain this runtime's artifact scope before commit or after release; let the unfinished build transaction roll it back".into(),
            ));
        }
        self.authority.drain()
    }
}

#[cfg(test)]
mod initial_artifact_boundary_tests {
    use super::*;
    #[test]
    fn initial_host_storage_boundary_never_accepts_pending_failed_or_later_epochs() {
        assert!(ProviderArtifactReadiness::default().is_initial_unfinalized());
        let mut later = ProviderArtifactReadiness::default();
        later.advance_to(ExecutorArtifactReadinessEpoch::new(1));
        assert!(!later.is_initial_unfinalized());
        for outcome in [
            ProviderArtifactOutcome::Pending(ExecutorArtifactPending::ProviderReadiness {
                reason: "actual provider readiness is pending".into(),
            }),
            ProviderArtifactOutcome::Failed("actual provider finalization failed".into()),
            ProviderArtifactOutcome::Complete {
                route_residency: ExecutorRouteResidency::Disabled,
                requirement: None,
            },
        ] {
            let state = ProviderArtifactReadiness {
                epoch: ExecutorArtifactReadinessEpoch::INITIAL,
                outcome,
            };
            assert!(!state.is_initial_unfinalized());
        }
    }

    struct Guard;
    impl ExecutorArtifactUseGuard for Guard {}

    struct Requirement;
    impl nxrt_ep_api::executor_artifacts::ExecutorArtifactRequirementState for Requirement {
        fn acquire_use(&self) -> nxrt_ep_api::Result<Box<dyn ExecutorArtifactUseGuard>> {
            Ok(Box::new(Guard))
        }
    }

    #[test]
    fn baked_requirement_rejects_another_private_session_generation() {
        let policy = ExecutorArtifactPolicy::new(
            nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId::from_raw(17),
            nxrt_ir::DeviceId::cuda(0),
            ExecutorRouteResidencyConfig::Enabled,
        );
        let executor = issue_executor_instance_id().expect("first executor identity");
        let first =
            ExecutorArtifactConfig::issue(policy, executor).expect("first artifact generation");
        let second =
            ExecutorArtifactConfig::issue(policy, executor).expect("second artifact generation");
        let readiness = ProviderArtifactReadiness {
            outcome: ProviderArtifactOutcome::Complete {
                route_residency: ExecutorRouteResidency::Required { owner: executor },
                requirement: Some(ProviderArtifactRequirement(Arc::new(Requirement))),
            },
            ..Default::default()
        };
        let requirement = readiness.captured_requirement("test", first).unwrap();

        drop(
            readiness
                .acquire_use("test", first, Some(&requirement))
                .expect("exact baked generation acquires")
                .expect("required capture has a lease"),
        );
        let error = match readiness.acquire_use("test", second, Some(&requirement)) {
            Ok(_) => panic!("another generation cannot reuse the baked requirement"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("baked provider-artifact requirement")
        );
        assert!(
            error
                .to_string()
                .contains(&first.generation().get().to_string())
        );
        assert!(
            error
                .to_string()
                .contains(&second.generation().get().to_string())
        );
    }

    #[test]
    fn lease_free_capture_is_minted_only_for_a_ready_scope_and_cannot_bypass_a_lease() {
        let policy = ExecutorArtifactPolicy::new(
            ExecutorArtifactProviderId::from_raw(17),
            nxrt_ir::DeviceId::cuda(0),
            ExecutorRouteResidencyConfig::Enabled,
        );
        let executor = issue_executor_instance_id().unwrap();
        let config = ExecutorArtifactConfig::issue(policy, executor).unwrap();
        let other_generation = ExecutorArtifactConfig::issue(policy, executor).unwrap();
        let mut readiness = ProviderArtifactReadiness::default();
        assert!(matches!(
            readiness.captured_requirement("test", config),
            Err(RuntimeError::ExecutionProviderArtifactsPending { .. })
        ));
        readiness.outcome = ProviderArtifactOutcome::Complete {
            route_residency: ExecutorRouteResidency::Declined,
            requirement: None,
        };
        let captured = readiness.captured_requirement("test", config).unwrap();
        assert!(
            readiness
                .acquire_use("test", config, Some(&captured))
                .unwrap()
                .is_none()
        );
        assert!(
            readiness
                .acquire_use("test", other_generation, Some(&captured))
                .is_err()
        );
        readiness.outcome = ProviderArtifactOutcome::Complete {
            route_residency: ExecutorRouteResidency::Required { owner: executor },
            requirement: Some(ProviderArtifactRequirement(Arc::new(Requirement))),
        };
        assert!(
            readiness
                .acquire_use("test", config, Some(&captured))
                .is_err()
        );
        assert!(
            readiness
                .acquire_use("test", config, None)
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn private_identity_exhaustion_is_checked_sticky_and_non_reusing() {
        let counter = AtomicU64::new(u64::MAX - 1);
        assert_eq!(
            allocate_non_reusable_identity(&counter, "identity exhausted").unwrap(),
            u64::MAX - 1
        );
        assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);

        for _ in 0..2 {
            let error = allocate_non_reusable_identity(&counter, "identity exhausted")
                .expect_err("exhausted identity allocation must fail closed");
            assert!(error.to_string().contains("identity exhausted"));
            assert_eq!(
                counter.load(Ordering::Relaxed),
                u64::MAX,
                "exhaustion must stay sticky and never wrap"
            );
        }
    }
}
