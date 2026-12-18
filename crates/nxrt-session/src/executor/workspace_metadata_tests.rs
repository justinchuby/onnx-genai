//! Metadata memo regressions; registered as a child of kernel_cache.
use super::*;
use nxrt_ep_api::{
    EpError, Result as EpResult, WorkspaceContextKey, WorkspaceExecutionPreparation,
    WorkspacePreparation, WorkspaceRequirement,
};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[derive(Default)]
struct Observations {
    queries: AtomicUsize,
    fail_next: AtomicBool,
    live_bytes: AtomicUsize,
    live_calls: AtomicUsize,
    last_origin: AtomicUsize,
    drops: AtomicUsize,
}
struct Probe {
    answer: WorkspacePreparation,
    observed: Arc<Observations>,
    execution: Cell<Option<usize>>,
}
fn requirement(bytes: usize) -> WorkspaceRequirement {
    WorkspaceRequirement {
        capacity: nxrt_ep_api::CapacityRange::exact(bytes as u64),
        alignment: 4,
        ..WorkspaceRequirement::NONE
    }
}
fn entry(answer: WorkspacePreparation, observed: &Arc<Observations>) -> CachedKernel {
    CachedKernel::new(Box::new(Probe {
        answer,
        observed: observed.clone(),
        execution: Cell::new(None),
    }))
}
impl Drop for Probe {
    fn drop(&mut self) {
        self.observed.drops.fetch_add(1, Ordering::Relaxed);
    }
}
impl Kernel for Probe {
    fn workspace_requirement(
        &self,
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
    ) -> EpResult<WorkspacePreparation> {
        self.observed.queries.fetch_add(1, Ordering::Relaxed);
        if self.observed.fail_next.swap(false, Ordering::Relaxed) {
            return Err(EpError::KernelFailed(
                "metadata probe query rejected; retry preparation".into(),
            ));
        }
        Ok(self.answer)
    }
    fn set_constant_inputs(&mut self, inputs: &[bool]) {
        self.answer = WorkspacePreparation::Ready(requirement(if inputs.first() == Some(&true) {
            128
        } else {
            64
        }));
        self.execution.set(None);
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        _: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
        cached: Option<WorkspacePreparation>,
    ) -> EpResult<WorkspaceExecutionPreparation> {
        self.execution.set(None);
        if inputs.len() != 1 || metadata.len() != 1 || inputs[0].shape != metadata[0].shape {
            return Err(EpError::KernelFailed(
                "live probe requires one input matching canonical metadata".into(),
            ));
        }
        assert_eq!(cached, Some(self.answer));
        self.observed.live_calls.fetch_add(1, Ordering::Relaxed);
        self.observed
            .last_origin
            .store(inputs[0].data_ptr::<u8>() as usize, Ordering::Relaxed);
        let bytes = self.observed.live_bytes.load(Ordering::Relaxed);
        self.execution.set(Some(bytes));
        Ok(WorkspaceExecutionPreparation::Ready(requirement(bytes)))
    }
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> EpResult<()> {
        self.execution.take().ok_or_else(|| {
            EpError::KernelFailed(
                "live probe plan absent or consumed; refine before execution".into(),
            )
        })?;
        Ok(())
    }
}
fn inputs() -> [TensorMetadata<'static>; 1] {
    [TensorMetadata::new(DataType::Float32, &[2], true)]
}
fn outputs() -> [OutputMetadata<'static>; 1] {
    [OutputMetadata::tensor(DataType::Float32, &[2])]
}

#[test]
fn ready_and_deferred_metadata_each_query_only_once_on_exact_hits() {
    for answer in [
        WorkspacePreparation::Ready(requirement(64)),
        WorkspacePreparation::Deferred,
    ] {
        let observed = Arc::new(Observations::default());
        let cached = entry(answer, &observed);
        for _ in 0..8 {
            assert_eq!(
                cached
                    .workspace_preparation(WorkspaceContextKey::STABLE, &inputs(), &outputs())
                    .unwrap(),
                answer
            );
        }
        assert_eq!(observed.queries.load(Ordering::Relaxed), 1);
        assert_eq!(observed.live_calls.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn input_dtype_shape_presence_and_arity_are_distinct_memo_keys() {
    let observed = Arc::new(Observations::default());
    let cached = entry(WorkspacePreparation::Deferred, &observed);
    let cases = [
        vec![TensorMetadata::new(DataType::Float32, &[2], true)],
        vec![TensorMetadata::new(DataType::Float64, &[2], true)],
        vec![TensorMetadata::new(DataType::Float64, &[3], true)],
        vec![TensorMetadata::new(DataType::Float64, &[3], false)],
        vec![],
        vec![TensorMetadata::new(DataType::Float64, &[3], false); 2],
    ];
    for (index, facts) in cases.iter().enumerate() {
        for _ in 0..2 {
            assert_eq!(
                cached
                    .workspace_preparation(WorkspaceContextKey::STABLE, facts, &outputs())
                    .unwrap(),
                WorkspacePreparation::Deferred
            );
        }
        assert_eq!(observed.queries.load(Ordering::Relaxed), index + 1);
    }
}

#[test]
fn output_absent_unresolved_tensor_dtype_shape_arity_and_context_invalidate() {
    let observed = Arc::new(Observations::default());
    let cached = entry(WorkspacePreparation::Ready(requirement(64)), &observed);
    let cases = [
        vec![OutputMetadata::Absent],
        vec![OutputMetadata::Unresolved {
            dtype: DataType::Float32,
        }],
        vec![OutputMetadata::tensor(DataType::Float32, &[2])],
        vec![OutputMetadata::tensor(DataType::Float32, &[3])],
        vec![OutputMetadata::tensor(DataType::Float64, &[3])],
        vec![],
        vec![OutputMetadata::Absent; 2],
    ];
    for (index, facts) in cases.iter().enumerate() {
        for _ in 0..2 {
            cached
                .workspace_preparation(WorkspaceContextKey::STABLE, &inputs(), facts)
                .unwrap();
        }
        assert_eq!(observed.queries.load(Ordering::Relaxed), index + 1);
    }
    for (index, context) in [1, 4, 1].into_iter().enumerate() {
        for _ in 0..2 {
            cached
                .workspace_preparation(WorkspaceContextKey::new(context), &inputs(), &outputs())
                .unwrap();
        }
        assert_eq!(
            observed.queries.load(Ordering::Relaxed),
            cases.len() + index + 1
        );
    }
}

#[test]
fn failed_query_never_publishes_and_preserves_a_previous_successful_key() {
    let observed = Arc::new(Observations::default());
    let cached = entry(WorkspacePreparation::Deferred, &observed);
    let context = WorkspaceContextKey::STABLE;
    observed.fail_next.store(true, Ordering::Relaxed);
    assert!(
        cached
            .workspace_preparation(context, &inputs(), &outputs())
            .is_err()
    );
    assert!(cached.workspace.borrow().is_none());
    cached
        .workspace_preparation(context, &inputs(), &outputs())
        .unwrap();
    assert_eq!(observed.queries.load(Ordering::Relaxed), 2);
    let changed = [TensorMetadata::new(DataType::Float32, &[3], true)];
    observed.fail_next.store(true, Ordering::Relaxed);
    assert!(
        cached
            .workspace_preparation(context, &changed, &outputs())
            .is_err()
    );
    cached
        .workspace_preparation(context, &inputs(), &outputs())
        .unwrap();
    assert_eq!(
        observed.queries.load(Ordering::Relaxed),
        3,
        "failed candidate must not replace the prior memo"
    );
    cached
        .workspace_preparation(context, &changed, &outputs())
        .unwrap();
    cached
        .workspace_preparation(context, &changed, &outputs())
        .unwrap();
    assert_eq!(observed.queries.load(Ordering::Relaxed), 4);
}

#[test]
fn removing_and_recreating_the_same_kernel_key_never_inherits_a_memo() {
    let observed = Arc::new(Observations::default());
    let mut cache = KernelCache::default();
    let key = KernelKey::new(7, vec![vec![2]], KernelShapeFacts::default());
    cache.entries.insert(
        key.clone(),
        entry(WorkspacePreparation::Ready(requirement(64)), &observed),
    );
    cache.entries[&key]
        .workspace_preparation(WorkspaceContextKey::STABLE, &inputs(), &outputs())
        .unwrap();
    drop(cache.entries.remove(&key).unwrap());
    assert_eq!(observed.drops.load(Ordering::Relaxed), 1);
    cache.entries.insert(
        key.clone(),
        entry(WorkspacePreparation::Ready(requirement(128)), &observed),
    );
    assert_eq!(
        cache.entries[&key]
            .workspace_preparation(WorkspaceContextKey::STABLE, &inputs(), &outputs())
            .unwrap(),
        WorkspacePreparation::Ready(requirement(128))
    );
    assert_eq!(observed.queries.load(Ordering::Relaxed), 2);
}

#[test]
fn mutable_kernel_reconfiguration_clears_metadata_before_the_next_query() {
    let observed = Arc::new(Observations::default());
    let mut cached = entry(WorkspacePreparation::Ready(requirement(64)), &observed);
    cached
        .workspace_preparation(WorkspaceContextKey::STABLE, &inputs(), &outputs())
        .unwrap();
    cached.kernel_mut().set_constant_inputs(&[true]);
    assert!(cached.workspace.borrow().is_none());
    for _ in 0..2 {
        assert_eq!(
            cached
                .workspace_preparation(WorkspaceContextKey::STABLE, &inputs(), &outputs())
                .unwrap(),
            WorkspacePreparation::Ready(requirement(128))
        );
    }
    assert_eq!(observed.queries.load(Ordering::Relaxed), 2);
}

#[test]
fn metadata_hit_never_reuses_a_consumed_live_plan_or_storage_origin() {
    use nxrt_ep_api::DevicePtr;
    use nxrt_ir::DeviceId;
    let observed = Arc::new(Observations::default());
    let cached = entry(WorkspacePreparation::Deferred, &observed);
    let a = [1f32, 2.];
    let b = [3f32, 4.];
    for (index, bytes) in [0usize, 64, 128, 32, 0].into_iter().enumerate() {
        let storage = if index % 2 == 0 { &a } else { &b };
        let view = TensorView::new(
            DevicePtr(storage.as_ptr().cast()),
            DataType::Float32,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        observed.live_bytes.store(bytes, Ordering::Relaxed);
        let answer = cached
            .workspace_preparation(WorkspaceContextKey::STABLE, &inputs(), &outputs())
            .unwrap();
        let ready = cached
            .kernel()
            .workspace_requirement_for_execution(&[view], &[], &inputs(), &outputs(), Some(answer))
            .unwrap()
            .require_ready()
            .unwrap();
        assert_eq!(ready.capacity.minimum(), bytes as u64);
        assert_eq!(
            observed.last_origin.load(Ordering::Relaxed),
            storage.as_ptr() as usize
        );
        cached.kernel().execute(&[view], &mut []).unwrap();
        assert!(
            cached
                .kernel()
                .execute(&[view], &mut [])
                .unwrap_err()
                .to_string()
                .contains("absent or consumed")
        );
    }
    assert_eq!(observed.queries.load(Ordering::Relaxed), 1);
    assert_eq!(observed.live_calls.load(Ordering::Relaxed), 5);
}

fn site() -> WorkspaceSiteId {
    WorkspaceDependencyRecorder::default().begin_site(WorkspaceSiteRegistration::Root {
        plan_index: 0,
        node: NodeId(0),
    })
}
fn collection_evidence(cached: &CachedKernel) -> WorkspaceCollectionValidity {
    let mut validity = WorkspaceCollectionBuilder::default();
    cached
        .workspace_preparation_for_collection(
            WorkspaceContextKey::STABLE,
            &inputs(),
            &outputs(),
            site(),
            &mut validity,
        )
        .unwrap();
    validity.finish().unwrap()
}

#[test]
fn scope_evidence_is_lazy_and_survives_metadata_keys_without_retaining_kernels() {
    let observed = Arc::new(Observations::default());
    let cached = entry(WorkspacePreparation::Ready(requirement(64)), &observed);
    cached
        .workspace_preparation(WorkspaceContextKey::STABLE, &inputs(), &outputs())
        .unwrap();
    assert!(
        cached
            .workspace
            .borrow()
            .as_ref()
            .unwrap()
            .subscribers
            .0
            .is_empty()
    );
    let witness = collection_evidence(&cached);
    assert!(witness.is_current());
    let new_inputs = [TensorMetadata::new(DataType::Float32, &[7], true)];
    cached
        .workspace_preparation(WorkspaceContextKey::STABLE, &new_inputs, &outputs())
        .unwrap();
    assert!(
        witness.is_current(),
        "different metadata on the same fixed instance does not retire its witness"
    );
    let second = collection_evidence(&cached);
    assert!(second.is_current());
    drop(cached);
    assert_eq!(
        observed.drops.load(Ordering::Relaxed),
        1,
        "a witness must not retain the kernel or its resources"
    );
    assert!(!witness.is_current());
}

#[test]
fn scope_evidence_expires_on_same_key_rebuild_and_mutable_reconfiguration() {
    let observed = Arc::new(Observations::default());
    let mut cache = KernelCache::default();
    let key = KernelKey::new(7, vec![vec![2]], KernelShapeFacts::default());
    cache.entries.insert(
        key.clone(),
        entry(WorkspacePreparation::Ready(requirement(64)), &observed),
    );
    let old = collection_evidence(&cache.entries[&key]);
    drop(cache.entries.remove(&key).unwrap());
    cache.entries.insert(
        key.clone(),
        entry(WorkspacePreparation::Ready(requirement(128)), &observed),
    );
    let new = collection_evidence(&cache.entries[&key]);
    assert!(
        !old.is_current(),
        "same-key ABA cannot revive instance evidence"
    );
    assert!(new.is_current());
    cache
        .entries
        .get_mut(&key)
        .unwrap()
        .kernel_mut()
        .set_constant_inputs(&[true]);
    assert!(!new.is_current());
    let configured = collection_evidence(&cache.entries[&key]);
    assert!(configured.is_current());
    assert!(!old.is_current());
    assert!(!new.is_current());
}

#[test]
fn scope_subscriptions_prune_abandoned_candidates_and_deduplicate_registration() {
    let observed = Arc::new(Observations::default());
    let cached = entry(WorkspacePreparation::Ready(requirement(64)), &observed);
    let current = collection_evidence(&cached);
    for _ in 0..32 {
        let abandoned = collection_evidence(&cached);
        assert!(current.is_current());
        assert!(abandoned.is_current());
        assert_eq!(
            cached
                .workspace
                .borrow()
                .as_ref()
                .unwrap()
                .subscribers
                .0
                .len(),
            2
        );
    }
    drop(current);
    let mut builder = WorkspaceCollectionBuilder::default();
    for _ in 0..32 {
        cached
            .workspace_preparation_for_collection(
                WorkspaceContextKey::STABLE,
                &inputs(),
                &outputs(),
                site(),
                &mut builder,
            )
            .unwrap();
        assert_eq!(
            cached
                .workspace
                .borrow()
                .as_ref()
                .unwrap()
                .subscribers
                .0
                .len(),
            1
        );
    }
    let current = builder.finish().unwrap();
    drop(cached);
    assert!(!current.is_current());
    assert_eq!(observed.drops.load(Ordering::Relaxed), 1);
}

#[test]
fn replaced_site_membership_ignores_delayed_same_key_instance_drop() {
    let observed = Arc::new(Observations::default());
    let mut cache = KernelCache::default();
    let key = KernelKey::new(7, vec![vec![2]], KernelShapeFacts::default());
    cache.entries.insert(
        key.clone(),
        entry(WorkspacePreparation::Ready(requirement(64)), &observed),
    );
    let mut builder = WorkspaceCollectionBuilder::default();
    cache.entries[&key]
        .workspace_preparation_for_collection(
            WorkspaceContextKey::STABLE,
            &inputs(),
            &outputs(),
            site(),
            &mut builder,
        )
        .unwrap();
    let retired = cache.entries.remove(&key).unwrap();
    cache.entries.insert(
        key.clone(),
        entry(WorkspacePreparation::Ready(requirement(128)), &observed),
    );
    assert_eq!(
        cache.entries[&key]
            .workspace_preparation_for_collection(
                WorkspaceContextKey::STABLE,
                &inputs(),
                &outputs(),
                site(),
                &mut builder,
            )
            .unwrap(),
        WorkspacePreparation::Ready(requirement(128))
    );
    let current = builder.finish().unwrap();
    drop(retired);
    assert_eq!(observed.drops.load(Ordering::Relaxed), 1);
    assert!(
        current.is_current(),
        "the superseded site's old instance no longer owns this scope's invalidation membership"
    );
    drop(cache);
    assert_eq!(observed.drops.load(Ordering::Relaxed), 2);
    assert!(
        !current.is_current(),
        "the current instance still invalidates its membership"
    );
}

#[test]
fn abandoned_membership_candidate_never_revokes_the_published_scope() {
    let observed = Arc::new(Observations::default());
    let published_kernel = entry(WorkspacePreparation::Ready(requirement(64)), &observed);
    let published = collection_evidence(&published_kernel);
    let candidate_kernel = entry(WorkspacePreparation::Ready(requirement(128)), &observed);
    let mut candidate = WorkspaceCollectionBuilder::default();
    candidate_kernel
        .workspace_preparation_for_collection(
            WorkspaceContextKey::STABLE,
            &inputs(),
            &outputs(),
            site(),
            &mut candidate,
        )
        .unwrap();
    drop(candidate);
    drop(candidate_kernel);
    assert!(published.is_current());
    assert_eq!(observed.drops.load(Ordering::Relaxed), 1);
    drop(published_kernel);
    assert!(!published.is_current());
    assert_eq!(observed.drops.load(Ordering::Relaxed), 2);
}

#[test]
fn replacing_one_membership_preserves_other_sites_and_never_revives_invalid_scope() {
    let observed = Arc::new(Observations::default());
    let old = entry(WorkspacePreparation::Ready(requirement(64)), &observed);
    let new = entry(WorkspacePreparation::Ready(requirement(128)), &observed);
    let mut recorder = WorkspaceDependencyRecorder::default();
    let first = recorder.begin_site(WorkspaceSiteRegistration::Root {
        plan_index: 0,
        node: NodeId(0),
    });
    let second = recorder.begin_site(WorkspaceSiteRegistration::Root {
        plan_index: 1,
        node: NodeId(1),
    });
    let mut builder = WorkspaceCollectionBuilder::default();
    for site in [first, second] {
        old.workspace_preparation_for_collection(
            WorkspaceContextKey::STABLE,
            &inputs(),
            &outputs(),
            site,
            &mut builder,
        )
        .unwrap();
    }
    new.workspace_preparation_for_collection(
        WorkspaceContextKey::STABLE,
        &inputs(),
        &outputs(),
        first,
        &mut builder,
    )
    .unwrap();
    drop(old);
    assert!(
        !builder.flag.load(Ordering::Relaxed),
        "the old instance still owns the unchanged second site"
    );
    new.workspace_preparation_for_collection(
        WorkspaceContextKey::STABLE,
        &inputs(),
        &outputs(),
        second,
        &mut builder,
    )
    .unwrap();
    match builder.finish() {
        Err(EpError::KernelFailed(message)) => {
            assert!(message.contains("lost a compiled kernel instance"));
            assert!(message.contains("retry preparation"));
        }
        _ => panic!("replacement alone cannot publish a scope that lost an active proof"),
    }
}

#[test]
fn site_summary_preserves_evidence_minima_preferences_and_borrowed_reasons() {
    let observed = Arc::new(Observations::default());
    let mut exact = requirement(16);
    exact.capacity = nxrt_ep_api::CapacityRange::new(16, 128).unwrap();
    let mut bounded = requirement(128);
    bounded.capacity = nxrt_ep_api::CapacityRange::new(128, 512).unwrap();
    bounded.alignment = 64;
    let mut temporary = requirement(8);
    temporary.capacity = nxrt_ep_api::CapacityRange::new(8, 1024).unwrap();
    temporary.alignment = 32;
    let exact_kernel = entry(WorkspacePreparation::Ready(exact), &observed);
    let bounded_kernel = entry(WorkspacePreparation::Ready(bounded), &observed);
    let mut recorder = WorkspaceDependencyRecorder::default();
    let exact_site = recorder.begin_site(WorkspaceSiteRegistration::Root {
        plan_index: 0,
        node: NodeId(0),
    });
    let bounded_site = recorder.begin_site(WorkspaceSiteRegistration::Root {
        plan_index: 1,
        node: NodeId(1),
    });
    let nested = [(NodeId(0), nxrt_ir::GraphAttribute::from("nested"))];
    recorder.begin_site(WorkspaceSiteRegistration::Nested {
        scope: &nested,
        node: NodeId(0),
    });
    let deferred_site = recorder.begin_site(WorkspaceSiteRegistration::Root {
        plan_index: 2,
        node: NodeId(2),
    });
    let mut builder = WorkspaceCollectionBuilder::default();
    for (kernel, site) in [(&exact_kernel, exact_site), (&bounded_kernel, bounded_site)] {
        kernel
            .workspace_preparation_for_collection(
                WorkspaceContextKey::STABLE,
                &inputs(),
                &outputs(),
                site,
                &mut builder,
            )
            .unwrap();
    }
    let collected = CollectedWorkspaceRequirements::from_sites(
        recorder.finish(),
        builder.finish().unwrap(),
        vec![
            WorkspaceSitePreparation::Ready {
                requirement: exact,
                evidence: WorkspaceBoundEvidence::Exact,
            },
            WorkspaceSitePreparation::Ready {
                requirement: bounded,
                evidence: WorkspaceBoundEvidence::Bounded,
            },
            WorkspaceSitePreparation::Ready {
                requirement: temporary,
                evidence: WorkspaceBoundEvidence::Temporary,
            },
            WorkspaceSitePreparation::Deferred(vec![PendingWorkspaceSite::node(
                &[],
                NodeId(2),
                "requires a live scalar binding".into(),
            )]),
        ],
        WorkspaceCollectionPolicy::ReservationBounds,
    )
    .unwrap();
    assert_eq!(
        collected.step.capacity,
        nxrt_ep_api::CapacityRange::new(128, 1024).unwrap()
    );
    assert_eq!(collected.step.alignment, 64);
    let nxrt_ep_api::WorkspaceTightFloor::Retained(floor) = collected
        .retirement
        .floor_for_root(NodeId(2), WorkspaceLifetime::StepScoped)
    else {
        panic!("a nested temporary estimate cannot authorize retirement")
    };
    assert_eq!(floor.capacity, nxrt_ep_api::CapacityRange::exact(16));
    assert_eq!(
        floor.alignment, 32,
        "bounded geometry cannot become a mandatory floor"
    );
    let WorkspaceSitePreparation::Deferred(reasons) =
        collected.site_preparation(deferred_site).unwrap()
    else {
        panic!("expected retained deferred result")
    };
    assert!(
        std::ptr::eq(collected.pending().next().unwrap(), &reasons[0]),
        "reports borrow the canonical reason rather than cloning it"
    );
    let report = collected.report();
    assert!(
        matches!(report, WorkspacePreparationReport::Deferred { known, pending } if known.step().capacity == collected.step.capacity && pending == ["node #2 requires a live scalar binding"])
    );
}

#[test]
fn site_summary_rejects_missing_results_or_missing_instance_membership() {
    for evidence in [
        None,
        Some(WorkspaceBoundEvidence::Exact),
        Some(WorkspaceBoundEvidence::Bounded),
        Some(WorkspaceBoundEvidence::Temporary),
    ] {
        let mut recorder = WorkspaceDependencyRecorder::default();
        recorder.begin_site(WorkspaceSiteRegistration::Root {
            plan_index: 7,
            node: NodeId(7),
        });
        let results = evidence
            .map(|evidence| {
                vec![WorkspaceSitePreparation::Ready {
                    requirement: requirement(64),
                    evidence,
                }]
            })
            .unwrap_or_default();
        let error = match CollectedWorkspaceRequirements::from_sites(
            recorder.finish(),
            WorkspaceCollectionBuilder::default().finish().unwrap(),
            results,
            WorkspaceCollectionPolicy::ReservationBounds,
        ) {
            Err(error) => error.to_string(),
            Ok(_) => panic!("incomplete or unbound results cannot publish a summary"),
        };
        match evidence {
            None => assert!(error.contains("registered 1 sites but produced 0 results")),
            Some(WorkspaceBoundEvidence::Temporary) => {
                assert!(error.contains("outside a nested scope"))
            }
            Some(_) => assert!(error.contains("no compiled-instance membership")),
        }
    }
}

#[test]
fn membership_patch_unwind_revokes_staged_subscriptions_before_publication() {
    let observed = Arc::new(Observations::default());
    let old = [
        entry(WorkspacePreparation::Ready(requirement(16)), &observed),
        entry(WorkspacePreparation::Ready(requirement(16)), &observed),
    ];
    let mut recorder = WorkspaceDependencyRecorder::default();
    let sites = [
        recorder.begin_site(WorkspaceSiteRegistration::Root {
            plan_index: 0,
            node: NodeId(0),
        }),
        recorder.begin_site(WorkspaceSiteRegistration::Root {
            plan_index: 1,
            node: NodeId(1),
        }),
    ];
    let mut published = WorkspaceCollectionBuilder::default();
    for (kernel, site) in old.iter().zip(sites) {
        kernel
            .workspace_preparation_for_collection(
                WorkspaceContextKey::STABLE,
                &inputs(),
                &outputs(),
                site,
                &mut published,
            )
            .unwrap();
    }
    let published = published.finish().unwrap();
    let mut cache = KernelCache::default();
    let mut candidate = WorkspaceCollectionBuilder::default();
    let mut updates = Vec::new();
    for (index, site) in sites.into_iter().enumerate() {
        let key = KernelKey::new(index as u32, vec![vec![2]], KernelShapeFacts::default());
        cache.entries.insert(
            key.clone(),
            entry(WorkspacePreparation::Ready(requirement(32)), &observed),
        );
        cache.entries[&key]
            .workspace_preparation_for_collection(
                WorkspaceContextKey::STABLE,
                &inputs(),
                &outputs(),
                site,
                &mut candidate,
            )
            .unwrap();
        updates.push(WorkspaceSiteUpdate {
            original: site,
            candidate: site,
            preparation: WorkspaceSitePreparation::Ready {
                requirement: requirement(32),
                evidence: WorkspaceBoundEvidence::Exact,
            },
            key: Some(key),
        });
    }
    let candidate = candidate.finish().unwrap();
    let busy = cache.entries[updates[1].key.as_ref().unwrap()]
        .workspace
        .borrow();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        published.prepare_patch(&updates, &cache, &candidate)
    }));
    assert!(
        result.is_err(),
        "the fixture must interrupt after the first staged subscription"
    );
    drop(busy);
    assert!(published.is_current());
    drop(cache);
    assert!(!candidate.is_current());
    assert!(
        published.is_current(),
        "staged tokens must die on unwind instead of becoming published memberships"
    );
    drop(old);
    assert!(!published.is_current());
    assert_eq!(observed.drops.load(Ordering::Relaxed), 4);
}

#[test]
fn exact_execution_collection_rejects_even_a_live_bounded_instance() {
    for policy in [
        WorkspaceCollectionPolicy::ReservationBounds,
        WorkspaceCollectionPolicy::ExecutionExact,
    ] {
        let observed = Arc::new(Observations::default());
        let kernel = entry(WorkspacePreparation::Ready(requirement(8)), &observed);
        let mut recorder = WorkspaceDependencyRecorder::default();
        let site = recorder.begin_site(WorkspaceSiteRegistration::Root {
            plan_index: 0,
            node: NodeId(17),
        });
        let mut builder = WorkspaceCollectionBuilder::default();
        kernel
            .workspace_preparation_for_collection(
                WorkspaceContextKey::STABLE,
                &inputs(),
                &outputs(),
                site,
                &mut builder,
            )
            .unwrap();
        let result = CollectedWorkspaceRequirements::from_sites(
            recorder.finish(),
            builder.finish().unwrap(),
            vec![WorkspaceSitePreparation::Ready {
                requirement: requirement(8),
                evidence: WorkspaceBoundEvidence::Bounded,
            }],
            policy,
        );
        match policy {
            WorkspaceCollectionPolicy::ReservationBounds => {
                assert!(result.is_ok());
            }
            WorkspaceCollectionPolicy::ExecutionExact => {
                let error = match result {
                    Ok(_) => {
                        panic!("a live instance cannot turn a bound into exact execution evidence")
                    }
                    Err(error) => error,
                };
                assert!(error.to_string().contains("node #17"));
                assert!(error.to_string().contains("bounded estimate"));
            }
        }
    }
}

#[derive(Debug, Default)]
struct RebindObservations {
    compiles: AtomicUsize,
    preparations: AtomicUsize,
    resets: AtomicUsize,
    fail_reset: AtomicBool,
    graph_scope: std::sync::Mutex<Option<nxrt_ep_api::GraphKernelScope>>,
}
#[derive(Debug, Default)]
struct RebindProvider(Arc<RebindObservations>);
struct RebindKernel(Arc<RebindObservations>);
impl Kernel for RebindKernel {
    fn check_input_shape_rebind(
        &self,
        previous: &[Vec<usize>],
        next: &[Vec<usize>],
    ) -> std::result::Result<(), &'static str> {
        if previous.len() == 2
            && next.len() == 2
            && previous[0].len() == 2
            && next[0].len() == 2
            && previous[0][1..] == next[0][1..]
            && previous[1] == next[1]
        {
            Ok(())
        } else {
            Err("rebind probe requires identical fixed contraction/bank axes and input ranks")
        }
    }
    fn workspace_requirement(
        &self,
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
    ) -> EpResult<WorkspacePreparation> {
        Ok(WorkspacePreparation::Ready(requirement(64)))
    }
    fn prepare_constant_inputs(
        &mut self,
        _: &[Option<KernelConstantInput<'_>>],
        _: &dyn ExecutionProvider,
    ) -> EpResult<()> {
        self.0.preparations.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> EpResult<()> {
        Ok(())
    }
}
impl ExecutionProvider for RebindProvider {
    fn name(&self) -> &str {
        "graph-kernel-rebind-probe"
    }
    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }
    fn device_id(&self) -> nxrt_ir::DeviceId {
        nxrt_ir::DeviceId::cpu()
    }
    fn initialize(&mut self, _: &nxrt_ep_api::EpConfig) -> EpResult<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> EpResult<()> {
        Ok(())
    }
    fn supports_op(
        &self,
        _: &Node,
        _: u64,
        _: &[Shape],
        _: &[DataType],
        _: &[TensorLayout],
    ) -> KernelMatch {
        KernelMatch::Supported {
            cost: nxrt_ep_api::Cost::ZERO,
            workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
            required_input_layouts: None,
            output_layouts: vec![],
        }
    }
    fn get_kernel(&self, _: &Node, _: &[Vec<usize>], _: u64) -> EpResult<Box<dyn Kernel>> {
        self.0.compiles.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(RebindKernel(self.0.clone())))
    }
    fn get_graph_kernel(
        &self,
        request: nxrt_ep_api::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> EpResult<Box<dyn Kernel>> {
        *self.0.graph_scope.lock().unwrap() = Some(request.scope);
        self.get_kernel(request.node, shapes, opset)
    }
    fn allocate(&self, _: usize, _: usize) -> EpResult<nxrt_ep_api::DeviceBuffer> {
        Err(EpError::KernelFailed(
            "rebind probe never allocates payload".into(),
        ))
    }
    fn deallocate(&self, _: nxrt_ep_api::DeviceBuffer) -> EpResult<()> {
        Ok(())
    }
    fn copy(
        &self,
        _: &nxrt_ep_api::DeviceBuffer,
        _: &mut nxrt_ep_api::DeviceBuffer,
        _: usize,
    ) -> EpResult<()> {
        Ok(())
    }
    fn copy_async(
        &self,
        _: &nxrt_ep_api::DeviceBuffer,
        _: &mut nxrt_ep_api::DeviceBuffer,
        _: usize,
    ) -> EpResult<nxrt_ep_api::Fence> {
        Err(EpError::KernelFailed(
            "rebind probe never copies payload".into(),
        ))
    }
    fn sync(&self) -> EpResult<()> {
        Ok(())
    }
    fn reset_owned_device_graph(&self, _: DeviceGraphToken) -> EpResult<bool> {
        self.0.resets.fetch_add(1, Ordering::Relaxed);
        if self.0.fail_reset.swap(false, Ordering::Relaxed) {
            return Err(EpError::KernelFailed(
                "injected owned graph reset refusal".into(),
            ));
        }
        Ok(true)
    }
}
struct RebindFixture {
    graph: nxrt_executor::SelectedGraph,
    node: NodeId,
    provider: Arc<RebindProvider>,
    cache: KernelCache,
    _transaction: ArtifactBuildTransaction,
    artifacts: CompiledProviderArtifacts,
    mask: Vec<bool>,
    dtypes: Vec<DataType>,
    facts: KernelShapeFacts,
    resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    graph_request: bool,
    tokens: [Option<DeviceGraphToken>; DeviceGraphSlot::COUNT],
}
impl RebindFixture {
    fn new() -> Self {
        let provider = Arc::new(RebindProvider::default());
        let (transaction, artifacts) = test_artifact_owner(provider.clone());
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let n = graph.intern_symbol("N");
        let x = graph.create_named_value(
            "x",
            DataType::Float32,
            vec![Dim::Symbolic(n), Dim::Static(4)],
        );
        graph.add_input(x);
        let w = graph.create_named_value("w", DataType::Float32, vec![Dim::Static(4)]);
        graph.set_initializer(
            w,
            WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(DataType::Float32, vec![4], vec![0; 16]).into(),
            ),
        );
        let y = graph.create_value(DataType::Float32, vec![Dim::Symbolic(n), Dim::Static(4)]);
        graph.add_output(y);
        let node = graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(w)], vec![y]));
        Self {
            graph: nxrt_executor::SelectedGraph::new(graph, Arc::new(WeightStore::new())),
            node,
            provider,
            cache: KernelCache::default(),
            _transaction: transaction,
            artifacts,
            mask: vec![false, true],
            dtypes: vec![DataType::Float32; 2],
            facts: Default::default(),
            resources: None,
            graph_request: true,
            tokens: [None; DeviceGraphSlot::COUNT],
        }
    }
    fn get(&mut self, rows: usize) -> Result<(usize, KernelKey)> {
        let shapes = vec![vec![rows, 4], vec![4]];
        let node = self.graph.node(self.node);
        let request = self
            .graph_request
            .then_some(nxrt_executor::SelectedGraphRequest {
                source: &self.graph,
                execution_resources: self.resources.as_ref(),
                inputs: node.inputs(),
            });
        let constants = if request.is_none() {
            resolve_kernel_constant_inputs(
                &self.graph,
                self.graph.weights(),
                node.inputs(),
                &shapes,
            )?
        } else {
            Vec::new()
        };
        let (cached, key) = self.cache.get_or_create(
            self.node,
            node,
            &shapes,
            &self.dtypes,
            &self.mask,
            &constants,
            29,
            self.facts,
            &mut self.artifacts,
            self.provider.as_ref(),
            self.tokens,
            request,
        )?;
        Ok((
            cached.kernel() as *const dyn Kernel as *const () as usize,
            key,
        ))
    }
}
#[test]
fn graph_kernel_rekey_moves_one_instance_and_revokes_old_workspace_collection() {
    let mut fixture = RebindFixture::new();
    let (pointer, old) = fixture.get(1).unwrap();
    let scope = fixture.artifacts.scope();
    assert_eq!(
        *fixture.provider.0.graph_scope.lock().unwrap(),
        Some(nxrt_ep_api::GraphKernelScope::Executor {
            provider: scope.provider(),
            executor: scope.executor(),
            generation: scope.generation(),
        })
    );
    let validity = collection_evidence(&fixture.cache.entries[&old]);
    assert!(validity.is_current());
    let epoch = fixture.artifacts.checked_next_epoch().unwrap();
    let (new_pointer, new) = fixture.get(7).unwrap();
    assert_eq!(pointer, new_pointer);
    assert_ne!(old, new);
    assert!(!fixture.cache.entries.contains_key(&old));
    assert_eq!(fixture.cache.entries.len(), 1);
    assert!(!validity.is_current());
    assert!(fixture.cache.entries[&new].workspace.borrow().is_none());
    assert_ne!(fixture.artifacts.checked_next_epoch().unwrap(), epoch);
    assert_eq!(fixture.cache.misses, 2);
    assert_eq!(fixture.provider.0.compiles.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.provider.0.preparations.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.get(1).unwrap().0, pointer);
    assert!(!fixture.cache.entries.contains_key(&new));
}

#[test]
fn native_kernel_preparation_does_not_block_rollback_or_compile_after_it() {
    let provider = Arc::new(RebindProvider::default());
    let (mut transaction, artifacts) = test_artifact_owner(provider.clone());
    let mut graph = Graph::new();
    let node_id = graph.insert_node(Node::new(NodeId(0), "Relu", vec![], vec![]));
    let graph = nxrt_executor::SelectedGraph::new(graph, Arc::new(WeightStore::new()));
    let spec = || nxrt_executor::KernelCompilation {
        node_id,
        node: graph.node(node_id),
        input_shapes: &[],
        input_dtypes: &[],
        constant_inputs: &[],
        constant_values: &[],
        opset: 17,
        shape_facts: KernelShapeFacts::default(),
        graph_request: Some(nxrt_executor::SelectedGraphRequest {
            source: &graph,
            execution_resources: None,
            inputs: &[],
        }),
    };
    let prepared = spec().prepare(&artifacts).unwrap();
    let (done, completion) = std::sync::mpsc::channel();
    let rollback = std::thread::spawn(move || {
        done.send(transaction.abort_for_buffer_cleanup()).unwrap();
    });
    match completion.recv_timeout(std::time::Duration::from_secs(3)) {
        Ok(completed) => assert!(completed),
        Err(error) => {
            drop(prepared);
            rollback.join().unwrap();
            panic!("a live preparation blocked artifact rollback: {error}");
        }
    }
    rollback.join().unwrap();
    let error = match prepared.compile(&NodeRunStateRegistry::default(), None, None, None) {
        Ok(_) => panic!("a preparation cannot compile after its scope has retired"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("already retired this scope"));
    let error = match spec().prepare(&artifacts) {
        Ok(_) => panic!("a retired scope cannot prepare kernels"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("already retired this scope"));
    assert_eq!(provider.0.compiles.load(Ordering::Relaxed), 0);
}
#[test]
fn graph_kernel_rekey_refuses_changed_cold_context_facts_and_constant_mask() {
    for case in 0..9 {
        let mut fixture = RebindFixture::new();
        if case == 8 {
            let manager = nxrt_memory_governor::ProcessMemoryManager::new().unwrap();
            fixture.resources = Some(Arc::new(
                nxrt_ep_api::resources::ExecutionResources::new(
                    nxrt_ep_api::resources::ResourceDomain::new(&manager),
                    vec![],
                )
                .unwrap(),
            ));
        }
        let (_, old) = fixture.get(1).unwrap();
        match case {
            0 => fixture.mask[1] = false,
            1 => fixture.facts.capture_eligible = true,
            2 => {
                fixture.graph = nxrt_executor::SelectedGraph::new(
                    fixture.graph.clone(),
                    Arc::clone(fixture.graph.weights()),
                );
            }
            3 => {
                let (transaction, artifacts) = test_artifact_owner(fixture.provider.clone());
                fixture._transaction = transaction;
                fixture.artifacts = artifacts;
            }
            4 => fixture.graph_request = false,
            5 => {
                let mut graph = fixture.graph.clone();
                let weight = graph.node(fixture.node).inputs()[1].unwrap();
                graph.set_initializer(
                    weight,
                    WeightRef::Inline(
                        nxrt_ir::TensorData::from_raw(DataType::Float32, vec![4], vec![1; 16])
                            .into(),
                    ),
                );
                fixture.graph =
                    nxrt_executor::SelectedGraph::new(graph, Arc::clone(fixture.graph.weights()));
            }
            6 => {
                let manager = nxrt_memory_governor::ProcessMemoryManager::new().unwrap();
                fixture.resources = Some(Arc::new(
                    nxrt_ep_api::resources::ExecutionResources::new(
                        nxrt_ep_api::resources::ResourceDomain::new(&manager),
                        vec![],
                    )
                    .unwrap(),
                ));
            }
            7 => fixture.dtypes[0] = DataType::Float64,
            8 => {
                let previous = fixture.resources.as_ref().unwrap();
                let store = nxrt_loader::WeightStore::new();
                let next = Arc::new(
                    previous
                        .with_initializer_sources(store.retained_external_mappings())
                        .unwrap(),
                );
                assert!(!Arc::ptr_eq(previous, &next));
                fixture.resources = Some(next);
            }
            _ => unreachable!(),
        }
        fixture.get(2).unwrap();
        assert!(fixture.cache.entries.contains_key(&old), "case {case}");
        assert_eq!(
            fixture.provider.0.compiles.load(Ordering::Relaxed),
            2,
            "case {case}"
        );
    }
}
#[test]
fn graph_kernel_rekey_reset_failure_preserves_old_binding_and_readiness() {
    let mut fixture = RebindFixture::new();
    let (pointer, old) = fixture.get(1).unwrap();
    let validity = collection_evidence(&fixture.cache.entries[&old]);
    let epoch = fixture.artifacts.checked_next_epoch().unwrap();
    let misses = fixture.cache.misses;
    fixture.tokens[0] = Some(DeviceGraphToken::new(
        nxrt_ep_api::DeviceGraphOwner::new(),
        DeviceGraphSlot::Primary,
        1,
    ));
    fixture.provider.0.fail_reset.store(true, Ordering::Relaxed);
    assert!(
        fixture
            .get(3)
            .unwrap_err()
            .to_string()
            .contains("injected owned graph reset refusal")
    );
    assert!(fixture.cache.entries.contains_key(&old));
    assert_eq!(fixture.cache.entries.len(), 1);
    assert!(validity.is_current());
    assert_eq!(fixture.cache.misses, misses);
    assert_eq!(fixture.artifacts.checked_next_epoch().unwrap(), epoch);
    assert_eq!(fixture.provider.0.compiles.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.get(3).unwrap().0, pointer);
    assert!(!validity.is_current());
}
