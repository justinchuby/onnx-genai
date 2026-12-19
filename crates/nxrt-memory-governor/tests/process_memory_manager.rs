use std::alloc::Layout;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;

use nxrt_memory_api::{
    AllocationReleaseOutcome, BindingRegistry, DeviceAllocator, DeviceKey, HostAllocator,
    MemoryError, MemoryRole, QuarantineReason, ReleaseAccounting, ResidualOwnership, Tier,
};
use nxrt_memory_governor::{
    AllocationChargeMode, AllocationPublication, AllocationRequest, AllocationStepError,
    AllocationTransactionError, CapacityRange, HolderId, LeaseLedger, LedgerGovernor,
    MemoryGovernor, ProcessMemoryLimits, ProcessMemoryManager, RegisteredMemoryAuthority,
    RegisteredMemoryContext, RegisteredMemoryHolder, RegisteredMemoryMechanism,
};

#[test]
fn exact_manager_identity_distinguishes_independent_instances() {
    let first = ProcessMemoryManager::new().expect("first manager");
    let clone = first.clone();
    let second = ProcessMemoryManager::new().expect("second manager");

    assert!(first.is_same_instance(&clone));
    assert!(!first.is_same_instance(&second));
}

#[derive(Debug, Default)]
struct Pin;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReleaseBehavior {
    Complete,
    Unknown,
    Quarantine,
}

#[derive(Debug)]
struct TestAllocator {
    device: DeviceKey,
    allocations: AtomicU64,
    releases: AtomicU64,
    fail_allocate: AtomicBool,
    refuse_backing: AtomicBool,
    release_behavior: Mutex<ReleaseBehavior>,
    live: Mutex<HashMap<usize, Layout>>,
}

impl TestAllocator {
    fn new(device: DeviceKey) -> Arc<Self> {
        Arc::new(Self {
            device,
            allocations: AtomicU64::new(0),
            releases: AtomicU64::new(0),
            fail_allocate: AtomicBool::new(false),
            refuse_backing: AtomicBool::new(false),
            release_behavior: Mutex::new(ReleaseBehavior::Complete),
            live: Mutex::new(HashMap::new()),
        })
    }

    fn quarantine(&self) {
        *self
            .release_behavior
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = ReleaseBehavior::Quarantine;
    }

    fn cleanup(&self) {
        let mut live = self
            .live
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (address, layout) in live.drain() {
            // SAFETY: every entry was inserted after a successful allocation and
            // is removed exactly once either here or by a complete release.
            unsafe { std::alloc::dealloc(address as *mut u8, layout) };
        }
    }
}

impl Drop for TestAllocator {
    fn drop(&mut self) {
        let live = self
            .live
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (address, layout) in live.drain() {
            // SAFETY: same ownership argument as `cleanup`.
            unsafe { std::alloc::dealloc(address as *mut u8, layout) };
        }
    }
}

impl DeviceAllocator for TestAllocator {
    fn allocate(&self, bytes: usize, align: usize) -> Result<NonNull<u8>, MemoryError> {
        if self.refuse_backing.load(Ordering::Acquire) {
            return Err(MemoryError::BackingAllocationRefused {
                tier: self.device.tier.name(),
                requested: bytes as u64,
                reason: "injected backing capacity refusal".into(),
            });
        }
        if self.fail_allocate.load(Ordering::Acquire) {
            return Err(MemoryError::AllocationFailed {
                tier: self.device.tier.name(),
                requested: bytes as u64,
                reason: "injected allocation failure".into(),
            });
        }
        let layout = Layout::from_size_align(bytes.max(1), align).map_err(|_| {
            MemoryError::InvalidRequest {
                tier: self.device.tier.name(),
                requested: bytes as u64,
                reason: "invalid test layout",
            }
        })?;
        // SAFETY: layout is non-zero and valid.
        let ptr = NonNull::new(unsafe { std::alloc::alloc(layout) }).ok_or_else(|| {
            MemoryError::AllocationFailed {
                tier: self.device.tier.name(),
                requested: bytes as u64,
                reason: "test allocator exhausted".into(),
            }
        })?;
        self.live
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(ptr.as_ptr() as usize, layout);
        self.allocations.fetch_add(1, Ordering::Relaxed);
        Ok(ptr)
    }

    unsafe fn release(
        &self,
        ptr: NonNull<u8>,
        bytes: usize,
        align: usize,
    ) -> AllocationReleaseOutcome {
        match *self
            .release_behavior
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
        {
            ReleaseBehavior::Complete => {
                // SAFETY: delegated to this method's contract.

                let layout = self
                    .live
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .remove(&(ptr.as_ptr() as usize))
                    .expect("test allocation is released once");
                // SAFETY: the pointer/layout pair came from this allocator.
                unsafe { std::alloc::dealloc(ptr.as_ptr(), layout) };
                self.releases.fetch_add(1, Ordering::Relaxed);

                AllocationReleaseOutcome::complete(ReleaseAccounting::eager(bytes as u64))
            }
            ReleaseBehavior::Unknown => {
                AllocationReleaseOutcome::completion_unknown(ptr.as_ptr() as usize, bytes, align)
            }
            ReleaseBehavior::Quarantine => AllocationReleaseOutcome::quarantined(
                ReleaseAccounting::new(bytes as u64, 0),
                ResidualOwnership {
                    state: nxrt_memory_api::AllocationReleaseState::Quarantined,
                    reason: QuarantineReason::PartialRelease,
                    retained_bytes: bytes as u64,
                    address: ptr.as_ptr() as usize,
                    align,
                },
            ),
        }
    }

    fn device(&self) -> DeviceKey {
        self.device
    }
}

struct Fixture {
    manager: ProcessMemoryManager,
    context: RegisteredMemoryContext,
    authority: RegisteredMemoryAuthority,
    mechanism: RegisteredMemoryMechanism,
    holder: RegisteredMemoryHolder,
    governor: Arc<LedgerGovernor>,
    allocator: Arc<TestAllocator>,
}

impl Fixture {
    fn new(device: DeviceKey, authority_limit: u64, process_limits: ProcessMemoryLimits) -> Self {
        let manager = ProcessMemoryManager::with_limits(process_limits).expect("manager");
        let context = manager
            .register_provider_context(device, "test context", Arc::new(Pin))
            .expect("context");
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            device,
            authority_limit,
            authority_limit,
            authority_limit,
        )));
        let authority = manager
            .register_authority(
                device,
                "test authority",
                Arc::new(Pin),
                Arc::clone(&governor) as Arc<dyn MemoryGovernor + Send + Sync>,
            )
            .expect("authority");
        let allocator = TestAllocator::new(device);
        let mechanism = manager
            .register_allocator(
                &context,
                &authority,
                "test mechanism",
                Arc::clone(&allocator) as Arc<dyn DeviceAllocator>,
            )
            .expect("mechanism");
        manager.select(&mechanism).expect("select");
        let holder = manager
            .register_holder(&authority, "session", None)
            .expect("holder");
        Self {
            manager,
            context,
            authority,
            mechanism,
            holder,
            governor,
            allocator,
        }
    }

    fn allocate(&self, bytes: usize) -> nxrt_memory_governor::ManagedAllocation {
        let binding = self
            .manager
            .bind_registered(&self.mechanism)
            .expect("binding");
        binding
            .allocate(
                AllocationRequest::managed(
                    bytes,
                    64,
                    self.mechanism.device().tier,
                    MemoryRole::Workspace { step_scoped: false },
                    self.holder.clone(),
                    bytes as u64,
                ),
                AllocationPublication::exclusive(bytes as u64, bytes as u64, bytes as u64),
            )
            .expect("allocation")
    }
}

fn unlimited() -> ProcessMemoryLimits {
    ProcessMemoryLimits::UNLIMITED
}

#[test]
fn multiple_sessions_share_a_canonical_authority_without_sharing_bindings() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    let duplicate = fixture
        .manager
        .register_authority(
            DeviceKey::HOST,
            "same books",
            Arc::new(Pin),
            Arc::clone(&fixture.governor) as Arc<dyn MemoryGovernor + Send + Sync>,
        )
        .expect("canonical authority");
    assert_eq!(duplicate.identity(), fixture.authority.identity());
    assert_eq!(
        duplicate.binding_identity(),
        fixture.authority.binding_identity()
    );

    let second_holder = fixture
        .manager
        .register_holder(&duplicate, "second session", None)
        .expect("second holder");
    let first_binding = fixture
        .manager
        .bind_registered(&fixture.mechanism)
        .expect("first binding");
    let second_binding = fixture
        .manager
        .bind_registered(&fixture.mechanism)
        .expect("second binding");
    assert_ne!(first_binding.identity(), second_binding.identity());

    let first = first_binding
        .allocate(
            AllocationRequest::managed(
                256,
                64,
                Tier::Host,
                MemoryRole::Weights,
                fixture.holder.clone(),
                256,
            ),
            AllocationPublication::exclusive(256, 256, 256),
        )
        .unwrap();
    let second = second_binding
        .allocate(
            AllocationRequest::managed(
                512,
                64,
                Tier::Host,
                MemoryRole::KvCache,
                second_holder,
                512,
            ),
            AllocationPublication::exclusive(512, 512, 512),
        )
        .unwrap();
    assert_eq!(fixture.governor.used(Tier::Host), 768);
    assert!(first.release_now().unwrap().is_complete());
    assert_eq!(fixture.governor.used(Tier::Host), 512);
    assert_eq!(second.len(), 512);
    assert!(second.release_now().unwrap().is_complete());
    assert_eq!(fixture.governor.used(Tier::Host), 0);
}

#[test]
fn different_devices_and_authorities_are_not_conflated() {
    let manager = ProcessMemoryManager::new().unwrap();
    let mut fixtures = Vec::new();
    for index in 0..2 {
        let device = DeviceKey::device(index);
        let context = manager
            .register_provider_context(device, format!("cuda:{index}"), Arc::new(Pin))
            .unwrap();
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            device, 1024, 0, 0,
        )));
        let authority = manager
            .register_authority(
                device,
                format!("authority:{index}"),
                Arc::new(Pin),
                Arc::clone(&governor) as Arc<dyn MemoryGovernor + Send + Sync>,
            )
            .unwrap();
        let allocator = TestAllocator::new(device);
        let mechanism = manager
            .register_allocator(
                &context,
                &authority,
                format!("allocator:{index}"),
                Arc::clone(&allocator) as Arc<dyn DeviceAllocator>,
            )
            .unwrap();
        let holder = manager
            .register_holder(&authority, format!("session:{index}"), None)
            .unwrap();
        fixtures.push((governor, authority, mechanism, holder, allocator));
    }

    assert_ne!(fixtures[0].1.identity(), fixtures[1].1.identity());
    let mut allocations = Vec::new();
    for (governor, _, mechanism, holder, _) in &fixtures {
        let allocation = manager
            .bind_registered(mechanism)
            .unwrap()
            .allocate(
                AllocationRequest::managed(
                    128,
                    64,
                    Tier::Device,
                    MemoryRole::KvCache,
                    holder.clone(),
                    128,
                ),
                AllocationPublication::exclusive(128, 128, 128),
            )
            .unwrap();
        assert_eq!(governor.used(Tier::Device), 128);
        allocations.push(allocation);
    }
    assert!(allocations.remove(0).release_now().unwrap().is_complete());
    assert_eq!(fixtures[0].0.used(Tier::Device), 0);
    assert_eq!(fixtures[1].0.used(Tier::Device), 128);
    assert!(allocations.remove(0).release_now().unwrap().is_complete());
}

#[test]
fn uma_device_views_reuse_one_canonical_authority_and_physical_identity() {
    let manager = ProcessMemoryManager::new().unwrap();
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        1024,
        1024,
        0,
    )));
    let host_authority = manager
        .register_authority(
            DeviceKey::HOST,
            "uma physical books",
            Arc::new(Pin),
            governor.clone() as Arc<dyn MemoryGovernor + Send + Sync>,
        )
        .unwrap();
    let device_authority = manager
        .register_authority_alias(
            &host_authority,
            DeviceKey::device(0),
            "uma device view",
            Arc::new(Pin),
        )
        .unwrap();
    assert_eq!(host_authority.identity(), device_authority.identity());
    assert_ne!(
        host_authority.binding_identity(),
        device_authority.binding_identity()
    );

    let host_context = manager
        .register_provider_context(DeviceKey::HOST, "host view", Arc::new(Pin))
        .unwrap();
    let device_context = manager
        .register_provider_context(DeviceKey::device(0), "device view", Arc::new(Pin))
        .unwrap();
    let host_mechanism = manager
        .register_allocator(
            &host_context,
            &host_authority,
            "host allocator",
            TestAllocator::new(DeviceKey::HOST) as Arc<dyn DeviceAllocator>,
        )
        .unwrap();
    let device_mechanism = manager
        .register_allocator(
            &device_context,
            &device_authority,
            "device allocator",
            TestAllocator::new(DeviceKey::device(0)) as Arc<dyn DeviceAllocator>,
        )
        .unwrap();
    let holder = manager
        .register_holder(&host_authority, "shared session", None)
        .unwrap();
    let host_binding = manager.bind_registered(&host_mechanism).unwrap();
    let device_binding = manager.bind_registered(&device_mechanism).unwrap();
    let physical = host_binding.new_shared_physical_identity().unwrap();
    let host = host_binding
        .allocate(
            AllocationRequest::managed(
                128,
                64,
                Tier::Host,
                MemoryRole::KvCache,
                holder.clone(),
                128,
            ),
            AllocationPublication::exclusive(128, 128, 128).with_shared_physical(physical),
        )
        .unwrap();
    let device = device_binding
        .allocate(
            AllocationRequest::authority_managed(
                128,
                64,
                Tier::Device,
                MemoryRole::KvCache,
                holder,
                0,
            ),
            AllocationPublication {
                charged_bytes: 0,
                process_reserved_bytes: 0,
                physical_bytes: Some(128),
                mapped_bytes: Some(128),
                unattributed_bytes: 0,
                shared_physical: Some(physical),
            },
        )
        .unwrap();
    let snapshot = manager.snapshot().unwrap();
    assert_eq!(snapshot.authority_count, 1);
    assert_eq!(snapshot.known_physical_bytes, 128);
    assert_eq!(snapshot.mapped_bytes, 256);
    assert!(host.release_now().unwrap().is_complete());
    assert!(device.release_now().unwrap().is_complete());
}

#[test]
fn canonical_authority_view_is_recreated_while_an_alias_remains() {
    let manager = ProcessMemoryManager::new().unwrap();
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        1024,
        1024,
        0,
    )));
    let canonical = manager
        .register_authority(
            DeviceKey::HOST,
            "canonical",
            Arc::new(Pin),
            governor.clone() as Arc<dyn MemoryGovernor + Send + Sync>,
        )
        .unwrap();
    let alias = manager
        .register_authority_alias(&canonical, DeviceKey::device(0), "alias", Arc::new(Pin))
        .unwrap();
    let old_binding_identity = canonical.binding_identity();
    manager.remove_authority(&canonical).unwrap();
    let recreated = manager
        .register_authority(
            DeviceKey::HOST,
            "canonical recreated",
            Arc::new(Pin),
            governor as Arc<dyn MemoryGovernor + Send + Sync>,
        )
        .unwrap();
    assert_eq!(recreated.identity(), alias.identity());
    assert_eq!(recreated.device(), DeviceKey::HOST);
    assert_ne!(recreated.binding_identity(), old_binding_identity);
    assert_eq!(manager.snapshot().unwrap().authority_count, 1);
}

#[test]
fn mechanism_switch_keeps_old_allocation_on_its_original_release_path() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    let old_binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let old = old_binding
        .allocate(
            AllocationRequest::managed(
                128,
                64,
                Tier::Host,
                MemoryRole::Weights,
                fixture.holder.clone(),
                128,
            ),
            AllocationPublication::exclusive(128, 128, 128),
        )
        .unwrap();

    let replacement = TestAllocator::new(DeviceKey::HOST);
    let new_mechanism = fixture
        .manager
        .register_allocator(
            &fixture.context,
            &fixture.authority,
            "replacement",
            Arc::clone(&replacement) as Arc<dyn DeviceAllocator>,
        )
        .unwrap();
    fixture.manager.select(&new_mechanism).unwrap();
    let new = fixture
        .manager
        .bind(DeviceKey::HOST)
        .unwrap()
        .allocate(
            AllocationRequest::managed(
                256,
                64,
                Tier::Host,
                MemoryRole::Weights,
                fixture.holder.clone(),
                256,
            ),
            AllocationPublication::exclusive(256, 256, 256),
        )
        .unwrap();

    assert!(old.release_now().unwrap().is_complete());
    assert_eq!(fixture.allocator.releases.load(Ordering::Relaxed), 1);
    assert_eq!(replacement.releases.load(Ordering::Relaxed), 0);
    assert!(new.release_now().unwrap().is_complete());
    assert_eq!(replacement.releases.load(Ordering::Relaxed), 1);
}

#[test]
fn reserve_allocate_commit_and_publish_failures_roll_back_exactly() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        128,
        ProcessMemoryLimits {
            host_bytes: 128,
            ..unlimited()
        },
    );
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let request = || {
        AllocationRequest::managed(
            256,
            64,
            Tier::Host,
            MemoryRole::Weights,
            fixture.holder.clone(),
            256,
        )
    };
    let reserve_error = binding
        .allocate(request(), AllocationPublication::exclusive(256, 256, 256))
        .unwrap_err();
    assert!(matches!(
        reserve_error,
        AllocationTransactionError::Memory(MemoryError::TierExhausted { .. })
    ));
    assert_eq!(fixture.allocator.allocations.load(Ordering::Relaxed), 0);
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);

    fixture.manager.set_process_limit(Tier::Host, 4096).unwrap();
    fixture.governor.ledger().set_limit(Tier::Host, 4096);
    fixture
        .allocator
        .fail_allocate
        .store(true, Ordering::Release);
    let allocation_error = binding
        .allocate(request(), AllocationPublication::exclusive(256, 256, 256))
        .unwrap_err();
    assert!(matches!(
        allocation_error,
        AllocationTransactionError::AllocationMemory { ref source }
            if matches!(source, MemoryError::AllocationFailed { .. })
    ));
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);

    fixture
        .allocator
        .fail_allocate
        .store(false, Ordering::Release);
    let commit_error = binding
        .allocate_with(
            request(),
            |context| context.allocate_owning(),
            |_| Err(AllocationStepError::new("injected commit failure")),
        )
        .unwrap_err();
    assert!(matches!(
        commit_error,
        AllocationTransactionError::Step {
            stage: "commit",
            ..
        }
    ));
    assert_eq!(fixture.allocator.releases.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);

    let foreign = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    let foreign_shared = foreign
        .manager
        .bind_registered(&foreign.mechanism)
        .unwrap()
        .new_shared_physical_identity()
        .unwrap();
    let publish_error = binding
        .allocate(
            request(),
            AllocationPublication::exclusive(256, 256, 256).with_shared_physical(foreign_shared),
        )
        .unwrap_err();
    assert!(matches!(
        publish_error,
        AllocationTransactionError::Step {
            stage: "publish",
            ..
        }
    ));
    assert_eq!(fixture.allocator.releases.load(Ordering::Relaxed), 2);
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
}

#[test]
fn commit_panic_and_retained_error_quarantine_without_calling_allocator() {
    for panic_commit in [false, true] {
        let fixture = Fixture::new(
            DeviceKey::HOST,
            256,
            ProcessMemoryLimits {
                host_bytes: 256,
                ..unlimited()
            },
        );
        let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
        let request = || {
            AllocationRequest::managed(
                256,
                64,
                Tier::Host,
                MemoryRole::Weights,
                fixture.holder.clone(),
                256,
            )
        };
        let error = binding
            .allocate_with(
                request(),
                |context| context.allocate_owning(),
                |owner| {
                    // Simulate provider work that has acquired the payload but has
                    // not established completion. Physical release is not safe.
                    // SAFETY: this newly allocated owner has exclusive writable Host backing.
                    unsafe { owner.as_ptr().as_ptr().write(7) };
                    if panic_commit {
                        panic!("injected commit unwind after submission");
                    }
                    Err(AllocationStepError::retained(
                        "provider completion is unproven",
                    ))
                },
            )
            .unwrap_err();
        let AllocationTransactionError::RollbackQuarantined {
            stage,
            reason,
            outcome,
        } = error
        else {
            panic!("commit failure must retain a known funded owner")
        };
        assert_eq!(stage, "commit");
        assert!(reason.contains(if panic_commit {
            "commit callback panicked"
        } else {
            "completion is unproven"
        }));
        let residual = outcome.residual().unwrap();
        assert_eq!(residual.reason, QuarantineReason::CompletionUnknown);
        assert_eq!(residual.retained_bytes, 256);
        assert_eq!(fixture.allocator.releases.load(Ordering::Relaxed), 0);
        assert_eq!(fixture.governor.used(Tier::Host), 256);
        assert_eq!(fixture.manager.process_used(Tier::Host), 256);
        let snapshot = fixture.manager.snapshot().unwrap();
        assert_eq!(snapshot.allocations.len(), 1);
        assert_eq!(
            snapshot.allocations[0].state,
            nxrt_memory_governor::ManagedAllocationState::Quarantined
        );
        assert_eq!(snapshot.allocations[0].physical_bytes, None);
        assert!(
            binding
                .allocate(request(), AllocationPublication::exclusive(256, 256, 256))
                .is_err()
        );
        assert_eq!(fixture.allocator.allocations.load(Ordering::Relaxed), 1);
        assert!(
            fixture
                .manager
                .remove_mechanism(&fixture.mechanism)
                .is_err()
        );
        // Only the fake provider's actual backing teardown proves termination.
        assert!(
            fixture
                .manager
                .confirm_context_terminated(&fixture.context)
                .is_err()
        );
        fixture
            .manager
            .invalidate_device(DeviceKey::HOST, "fake provider teardown")
            .unwrap();
        fixture.allocator.cleanup();
        fixture
            .manager
            .confirm_context_terminated(&fixture.context)
            .unwrap();
        fixture
            .manager
            .confirm_context_terminated(&fixture.context)
            .unwrap();
        assert_eq!(fixture.governor.used(Tier::Host), 0);
        assert_eq!(fixture.manager.process_used(Tier::Host), 0);
        assert!(fixture.manager.snapshot().unwrap().allocations.is_empty());
    }
}

#[test]
fn retained_commit_with_an_escaped_view_keeps_funding_after_preparation_refusal() {
    let fixture = Fixture::new(DeviceKey::HOST, 256, unlimited());
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let mut escaped = None;
    let error = binding
        .allocate_with(
            AllocationRequest::managed(
                256,
                64,
                Tier::Host,
                MemoryRole::Activation,
                fixture.holder.clone(),
                256,
            ),
            |context| context.allocate_owning(),
            |owner| {
                escaped = Some(owner.view(0, 16).unwrap());
                Err(AllocationStepError::retained(
                    "submitted view has no completion proof",
                ))
            },
        )
        .unwrap_err();
    assert!(matches!(
        error,
        AllocationTransactionError::RollbackPreparation {
            stage: "commit",
            ..
        }
    ));
    assert_eq!(fixture.allocator.releases.load(Ordering::Relaxed), 0);
    assert_eq!(fixture.governor.used(Tier::Host), 256);
    assert_eq!(fixture.manager.process_used(Tier::Host), 256);
    drop(escaped);
    assert_eq!(fixture.governor.used(Tier::Host), 256);
    fixture
        .manager
        .invalidate_device(DeviceKey::HOST, "fake provider teardown")
        .unwrap();
    fixture.allocator.cleanup();
    fixture
        .manager
        .confirm_context_terminated(&fixture.context)
        .unwrap();
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
}

#[test]
fn transaction_rejects_owner_issued_by_another_binding() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    let foreign_registry = BindingRegistry::new().unwrap();
    let foreign_context = foreign_registry
        .register_provider_context(DeviceKey::HOST, Arc::new(Pin))
        .unwrap();
    let foreign_authority = foreign_registry
        .register_authority(DeviceKey::HOST, Arc::new(Pin))
        .unwrap();
    let foreign_mechanism = foreign_registry
        .register_allocator(foreign_context, foreign_authority, Arc::new(HostAllocator))
        .unwrap();
    let foreign_binding = foreign_registry.bind_registered(foreign_mechanism).unwrap();
    let error = fixture
        .manager
        .bind_registered(&fixture.mechanism)
        .unwrap()
        .allocate_with(
            AllocationRequest::managed(
                128,
                64,
                Tier::Host,
                MemoryRole::Weights,
                fixture.holder.clone(),
                128,
            ),
            |_| foreign_binding.allocate_owning(128, 64).map_err(Into::into),
            |_| Ok(AllocationPublication::exclusive(128, 128, 128)),
        )
        .unwrap_err();
    assert!(matches!(
        error,
        AllocationTransactionError::Step {
            stage: "allocate",
            ..
        }
    ));
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
    assert_eq!(
        foreign_registry
            .snapshot(foreign_mechanism)
            .unwrap()
            .live_allocations,
        0
    );
}

#[test]
fn quarantined_rollback_keeps_charge_and_prevents_reuse() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    fixture.allocator.quarantine();
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let error = binding
        .allocate_with(
            AllocationRequest::managed(
                256,
                64,
                Tier::Host,
                MemoryRole::Weights,
                fixture.holder.clone(),
                256,
            ),
            |context| context.allocate_owning(),
            |_| Err(AllocationStepError::new("publish refused")),
        )
        .unwrap_err();
    let retained_address = match &error {
        AllocationTransactionError::RollbackQuarantined { outcome, .. } => {
            outcome.residual().expect("retained ownership").address
        }
        other => panic!("expected quarantined rollback, got {other:?}"),
    };
    assert!(matches!(
        error,
        AllocationTransactionError::RollbackQuarantined { .. }
    ));
    assert_eq!(fixture.governor.used(Tier::Host), 256);
    assert_eq!(fixture.manager.process_used(Tier::Host), 256);
    assert_eq!(fixture.allocator.releases.load(Ordering::Relaxed), 0);
    let snapshot = fixture.manager.snapshot().unwrap();
    assert_eq!(snapshot.allocations.len(), 1);
    assert_eq!(
        snapshot.allocations[0].state,
        nxrt_memory_governor::ManagedAllocationState::Quarantined
    );
    assert_eq!(snapshot.allocations[0].charged_bytes, 256);

    let idle = fixture
        .manager
        .register_holder(&fixture.authority, "unrelated request", None)
        .unwrap();
    fixture.manager.unregister_holder(&idle).unwrap();
    assert!(matches!(
        fixture.manager.unregister_holder(&fixture.holder),
        Err(AllocationTransactionError::HolderInUse(id)) if id == fixture.holder.id()
    ));

    let second = binding
        .allocate(
            AllocationRequest::managed(
                256,
                64,
                Tier::Host,
                MemoryRole::Weights,
                fixture.holder.clone(),
                256,
            ),
            AllocationPublication::exclusive(256, 256, 256),
        )
        .unwrap();
    assert_ne!(
        second.as_ptr().as_ptr() as usize,
        retained_address,
        "the retained allocation is never returned to a free list"
    );
    drop(second);
    fixture.allocator.cleanup();
}

#[test]
fn release_health_counts_unknown_completion_once() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    *fixture.allocator.release_behavior.lock().unwrap() = ReleaseBehavior::Unknown;
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let allocation = binding
        .allocate(
            AllocationRequest::managed(
                64,
                1,
                Tier::Host,
                MemoryRole::Weights,
                fixture.holder.clone(),
                64,
            ),
            AllocationPublication::exclusive(64, 64, 1),
        )
        .unwrap();
    assert_eq!(
        fixture.manager.release_health().unwrap().completion_unknown,
        0
    );
    assert!(allocation.release_now().unwrap().is_quarantined());
    for _ in 0..2 {
        let health = fixture.manager.release_health().unwrap();
        assert_eq!((health.device_losses, health.completion_unknown), (0, 1));
        assert_eq!(
            health
                .mechanisms
                .iter()
                .map(|m| m.quarantined_bytes)
                .sum::<u64>(),
            64
        );
    }
    fixture.allocator.cleanup();
}

#[test]
fn quarantine_never_uses_allocation_length_to_refund_rounded_charge() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    fixture.allocator.quarantine();
    let allocation = fixture
        .manager
        .bind_registered(&fixture.mechanism)
        .unwrap()
        .allocate(
            AllocationRequest::managed(
                1,
                1,
                Tier::Host,
                MemoryRole::Weights,
                fixture.holder.clone(),
                64,
            ),
            AllocationPublication::exclusive(64, 64, 1),
        )
        .unwrap();
    let outcome = allocation.release_now().unwrap();
    assert!(outcome.is_quarantined());
    let snapshot = fixture.manager.snapshot().unwrap();
    assert_eq!(snapshot.allocations[0].charged_bytes, 64);
    assert_eq!(snapshot.allocations[0].process_reserved_bytes, 64);
    assert_eq!(snapshot.allocations[0].physical_bytes, Some(1));
    assert_eq!(fixture.governor.used(Tier::Host), 64);
    assert_eq!(fixture.manager.process_used(Tier::Host), 64);
    fixture.allocator.cleanup();
}

#[test]
fn unidentified_retained_ownership_never_receives_a_false_refund() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        1024,
        ProcessMemoryLimits {
            host_bytes: 1024,
            ..unlimited()
        },
    );
    let error = fixture
        .manager
        .bind_registered(&fixture.mechanism)
        .unwrap()
        .allocate_with(
            AllocationRequest::managed(
                128,
                64,
                Tier::Host,
                MemoryRole::Weights,
                fixture.holder.clone(),
                128,
            ),
            |_| {
                Err(AllocationStepError::retained(
                    "provider allocated physical memory but identity publication failed",
                ))
            },
            |_| unreachable!("allocation never published"),
        )
        .unwrap_err();
    assert!(matches!(
        error,
        AllocationTransactionError::UnidentifiedOwnershipRetained { .. }
    ));
    assert_eq!(fixture.governor.used(Tier::Host), 128);
    assert_eq!(fixture.manager.process_used(Tier::Host), 128);
    assert_eq!(fixture.allocator.releases.load(Ordering::Relaxed), 0);
}

#[test]
fn shared_aliases_do_not_double_count_physical_or_charged_bytes() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let shared = binding.new_shared_physical_identity().unwrap();
    let canonical = binding
        .allocate(
            AllocationRequest::managed(
                256,
                64,
                Tier::Host,
                MemoryRole::KvCache,
                fixture.holder.clone(),
                256,
            ),
            AllocationPublication::exclusive(256, 256, 256).with_shared_physical(shared),
        )
        .unwrap();
    let alias = binding
        .allocate(
            AllocationRequest::authority_managed(
                256,
                64,
                Tier::Host,
                MemoryRole::KvCache,
                fixture.holder.clone(),
                0,
            ),
            AllocationPublication {
                charged_bytes: 0,
                process_reserved_bytes: 0,
                physical_bytes: Some(256),
                mapped_bytes: Some(256),
                unattributed_bytes: 0,
                shared_physical: Some(shared),
            },
        )
        .unwrap();
    let snapshot = fixture.manager.snapshot().unwrap();
    assert_eq!(snapshot.charged_bytes, 256);
    assert_eq!(snapshot.known_physical_bytes, 256);
    assert_eq!(snapshot.mapped_bytes, 512);
    assert_eq!(snapshot.unattributed_bytes, 0);
    assert!(canonical.release_now().unwrap().is_complete());
    assert!(alias.release_now().unwrap().is_complete());
}

#[test]
fn compatibility_bytes_are_labeled_unattributed() {
    let manager = ProcessMemoryManager::new().unwrap();
    let context = manager
        .register_provider_context(DeviceKey::HOST, "compat context", Arc::new(Pin))
        .unwrap();
    let authority = manager
        .register_compatibility_authority(DeviceKey::HOST, "compat", Arc::new(Pin))
        .unwrap();
    let holder = manager
        .register_holder(&authority, "compat caller", None)
        .unwrap();
    let allocator = TestAllocator::new(DeviceKey::HOST);
    let mechanism = manager
        .register_allocator(
            &context,
            &authority,
            "third party",
            Arc::clone(&allocator) as Arc<dyn DeviceAllocator>,
        )
        .unwrap();
    let allocation = manager
        .bind_registered(&mechanism)
        .unwrap()
        .allocate(
            AllocationRequest::compatibility(320, 64, Tier::Host, MemoryRole::Activation, holder),
            AllocationPublication::compatibility(320, 320),
        )
        .unwrap();
    let snapshot = manager.snapshot().unwrap();
    assert_eq!(snapshot.charged_bytes, 0);
    assert_eq!(snapshot.known_physical_bytes, 320);
    assert_eq!(snapshot.unattributed_bytes, 320);
    assert_eq!(
        snapshot.allocations[0].charge_mode,
        AllocationChargeMode::Compatibility
    );
    assert!(allocation.release_now().unwrap().is_complete());
}

#[test]
fn concurrent_process_grants_never_oversubscribe() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        1 << 20,
        ProcessMemoryLimits {
            host_bytes: 1024,
            ..unlimited()
        },
    );
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let start = Arc::new(Barrier::new(17));
    let ready = Arc::new(Barrier::new(17));
    let release = Arc::new(Barrier::new(17));
    let successes = Arc::new(AtomicUsize::new(0));
    let threads = (0..16)
        .map(|_| {
            let binding = binding.clone();
            let holder = fixture.holder.clone();
            let start = Arc::clone(&start);
            let ready = Arc::clone(&ready);
            let release = Arc::clone(&release);
            let successes = Arc::clone(&successes);
            thread::spawn(move || {
                start.wait();
                let allocation = binding
                    .allocate(
                        AllocationRequest::managed(
                            128,
                            64,
                            Tier::Host,
                            MemoryRole::Workspace { step_scoped: true },
                            holder,
                            128,
                        ),
                        AllocationPublication::exclusive(128, 128, 128),
                    )
                    .ok();
                if allocation.is_some() {
                    successes.fetch_add(1, Ordering::Relaxed);
                }
                ready.wait();
                release.wait();
                if let Some(allocation) = allocation {
                    assert!(allocation.release_now().unwrap().is_complete());
                }
            })
        })
        .collect::<Vec<_>>();
    start.wait();
    ready.wait();
    assert_eq!(successes.load(Ordering::Relaxed), 8);
    assert_eq!(fixture.manager.process_used(Tier::Host), 1024);
    release.wait();
    for thread in threads {
        thread.join().unwrap();
    }
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
}

#[test]
fn process_quota_checked_arithmetic_refuses_wraparound() {
    let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
        host_bytes: u64::MAX,
        ..unlimited()
    })
    .unwrap();
    let context = manager
        .register_provider_context(DeviceKey::HOST, "context", Arc::new(Pin))
        .unwrap();
    let authority = manager
        .register_compatibility_authority(DeviceKey::HOST, "compat", Arc::new(Pin))
        .unwrap();
    let holder = manager.register_holder(&authority, "holder", None).unwrap();
    let allocator = TestAllocator::new(DeviceKey::HOST);
    let mechanism = manager
        .register_allocator(
            &context,
            &authority,
            "allocator",
            allocator as Arc<dyn DeviceAllocator>,
        )
        .unwrap();
    let binding = manager.bind_registered(&mechanism).unwrap();
    let first = binding
        .allocate(
            AllocationRequest::compatibility(
                1,
                1,
                Tier::Host,
                MemoryRole::Activation,
                holder.clone(),
            )
            .with_process_reservation(u64::MAX),
            AllocationPublication {
                charged_bytes: 0,
                process_reserved_bytes: u64::MAX,
                physical_bytes: Some(1),
                mapped_bytes: Some(1),
                unattributed_bytes: 1,
                shared_physical: None,
            },
        )
        .unwrap();
    let error = binding
        .allocate(
            AllocationRequest::compatibility(1, 1, Tier::Host, MemoryRole::Activation, holder)
                .with_process_reservation(1),
            AllocationPublication {
                charged_bytes: 0,
                process_reserved_bytes: 1,
                physical_bytes: Some(1),
                mapped_bytes: Some(1),
                unattributed_bytes: 1,
                shared_physical: None,
            },
        )
        .unwrap_err();
    assert!(matches!(
        error,
        AllocationTransactionError::Memory(MemoryError::InvalidRequest { .. })
            | AllocationTransactionError::Memory(MemoryError::TierExhausted { .. })
    ));
    assert!(first.release_now().unwrap().is_complete());
}

#[test]
fn authority_delegations_cannot_double_grant_process_capacity() {
    let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
        device_bytes: 1024,
        ..unlimited()
    })
    .unwrap();
    let mut authorities = Vec::new();
    for index in 0..2 {
        let device = DeviceKey::device(index);
        let context = manager
            .register_provider_context(device, format!("context:{index}"), Arc::new(Pin))
            .unwrap();
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            device, 600, 0, 0,
        )));
        let authority = manager
            .register_authority(
                device,
                format!("authority:{index}"),
                Arc::new(Pin),
                governor as Arc<dyn MemoryGovernor + Send + Sync>,
            )
            .unwrap();
        let allocator = TestAllocator::new(device);
        let mechanism = manager
            .register_allocator(
                &context,
                &authority,
                format!("allocator:{index}"),
                allocator as Arc<dyn DeviceAllocator>,
            )
            .unwrap();
        let holder = manager
            .register_holder(&authority, format!("holder:{index}"), None)
            .unwrap();
        authorities.push((authority, mechanism, holder));
    }

    manager
        .delegate_authority_capacity(&authorities[0].0, Tier::Device, 600)
        .unwrap();
    assert!(authorities[0].0.has_process_delegation(Tier::Device));
    let error = manager
        .delegate_authority_capacity(&authorities[1].0, Tier::Device, 600)
        .unwrap_err();
    assert!(matches!(
        error,
        AllocationTransactionError::Memory(MemoryError::TierExhausted { .. })
    ));
    assert_eq!(manager.process_used(Tier::Device), 600);
    assert!(manager.set_process_limit(Tier::Device, 599).is_err());
    assert_eq!(manager.process_limit(Tier::Device), 1024);

    let mut request = AllocationRequest::managed(
        128,
        64,
        Tier::Device,
        MemoryRole::KvCache,
        authorities[0].2.clone(),
        128,
    );
    request.process_reserve_bytes = 0;
    let allocation = manager
        .bind_registered(&authorities[0].1)
        .unwrap()
        .allocate(
            request,
            AllocationPublication {
                charged_bytes: 128,
                process_reserved_bytes: 0,
                physical_bytes: Some(128),
                mapped_bytes: Some(128),
                unattributed_bytes: 0,
                shared_physical: None,
            },
        )
        .unwrap();
    assert_eq!(manager.process_used(Tier::Device), 600);
    assert!(allocation.release_now().unwrap().is_complete());
    assert_eq!(manager.process_used(Tier::Device), 600);
}

#[test]
fn authority_managed_charge_requires_parent_delegation_under_a_finite_limit() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        512,
        ProcessMemoryLimits {
            host_bytes: 512,
            ..unlimited()
        },
    );
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let request = || {
        AllocationRequest::authority_managed(
            128,
            64,
            Tier::Host,
            MemoryRole::Workspace { step_scoped: false },
            fixture.holder.clone(),
            128,
        )
    };
    let error = binding
        .allocate(
            request(),
            AllocationPublication {
                charged_bytes: 128,
                process_reserved_bytes: 0,
                physical_bytes: None,
                mapped_bytes: Some(128),
                unattributed_bytes: 0,
                shared_physical: None,
            },
        )
        .unwrap_err();
    assert!(matches!(
        error,
        AllocationTransactionError::InsufficientProcessCoverage { .. }
    ));
    let mut undercovered = request();
    undercovered.process_reserve_bytes = 1;
    let error = binding
        .allocate(
            undercovered,
            AllocationPublication {
                charged_bytes: 128,
                process_reserved_bytes: 1,
                physical_bytes: None,
                mapped_bytes: Some(128),
                unattributed_bytes: 0,
                shared_physical: None,
            },
        )
        .unwrap_err();
    assert!(matches!(
        error,
        AllocationTransactionError::InsufficientProcessCoverage {
            required: 128,
            reserved: 1,
            ..
        }
    ));
    fixture
        .manager
        .delegate_authority_capacity(&fixture.authority, Tier::Host, 512)
        .unwrap();
    fixture.governor.ledger().set_limit(Tier::Host, 600);
    let error = binding
        .allocate(
            request(),
            AllocationPublication {
                charged_bytes: 128,
                process_reserved_bytes: 0,
                physical_bytes: None,
                mapped_bytes: Some(128),
                unattributed_bytes: 0,
                shared_physical: None,
            },
        )
        .unwrap_err();
    assert!(matches!(
        error,
        AllocationTransactionError::StaleProcessDelegation { .. }
    ));
    fixture.governor.ledger().set_limit(Tier::Host, 512);
    let allocation = binding
        .allocate(
            request(),
            AllocationPublication {
                charged_bytes: 128,
                process_reserved_bytes: 0,
                physical_bytes: None,
                mapped_bytes: Some(128),
                unattributed_bytes: 0,
                shared_physical: None,
            },
        )
        .unwrap();
    assert_eq!(fixture.manager.process_used(Tier::Host), 512);
    assert!(allocation.release_now().unwrap().is_complete());
    assert_eq!(fixture.manager.process_used(Tier::Host), 512);
}

#[test]
fn finite_limit_adopts_unlimited_authority_managed_charges_without_double_counting() {
    let fixture = Fixture::new(DeviceKey::HOST, 1024, unlimited());
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let allocation = binding
        .allocate(
            AllocationRequest::authority_managed(
                128,
                64,
                Tier::Host,
                MemoryRole::Weights,
                fixture.holder.clone(),
                128,
            )
            .with_process_reservation(32),
            AllocationPublication {
                charged_bytes: 128,
                process_reserved_bytes: 32,
                physical_bytes: None,
                mapped_bytes: Some(128),
                unattributed_bytes: 0,
                shared_physical: None,
            },
        )
        .unwrap();
    assert_eq!(fixture.manager.process_used(Tier::Host), 32);

    fixture.manager.set_process_limit(Tier::Host, 128).unwrap();
    assert_eq!(fixture.manager.process_limit(Tier::Host), 128);
    assert_eq!(
        fixture.manager.process_used(Tier::Host),
        128,
        "the transition must add only the 96 unleased bytes"
    );

    assert!(allocation.release_now().unwrap().is_complete());
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
}

#[test]
fn failed_unlimited_to_finite_transition_is_atomic_and_retryable_after_release() {
    let fixture = Fixture::new(DeviceKey::HOST, 1024, unlimited());
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let allocate = || {
        binding
            .allocate(
                AllocationRequest::authority_managed(
                    128,
                    64,
                    Tier::Host,
                    MemoryRole::Weights,
                    fixture.holder.clone(),
                    128,
                ),
                AllocationPublication {
                    charged_bytes: 128,
                    process_reserved_bytes: 0,
                    physical_bytes: None,
                    mapped_bytes: Some(128),
                    unattributed_bytes: 0,
                    shared_physical: None,
                },
            )
            .unwrap()
    };
    let first = allocate();
    let second = allocate();

    let error = fixture
        .manager
        .set_process_limit(Tier::Host, 128)
        .unwrap_err();
    assert!(matches!(
        error,
        MemoryError::TierExhausted { used: 256, .. }
    ));
    assert_eq!(fixture.manager.process_limit(Tier::Host), u64::MAX);
    assert_eq!(
        fixture.manager.process_used(Tier::Host),
        0,
        "a rejected transition must not install partial retroactive leases"
    );

    assert!(first.release_now().unwrap().is_complete());
    fixture.manager.set_process_limit(Tier::Host, 128).unwrap();
    assert_eq!(fixture.manager.process_used(Tier::Host), 128);
    assert!(second.release_now().unwrap().is_complete());
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
}

#[test]
fn finite_limit_racing_unlimited_publication_cannot_miss_the_live_charge() {
    let fixture = Fixture::new(DeviceKey::HOST, 1024, unlimited());
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let holder = fixture.holder.clone();
    let entered = Arc::new(Barrier::new(2));
    let resume = Arc::new(Barrier::new(2));
    let transaction = {
        let entered = Arc::clone(&entered);
        let resume = Arc::clone(&resume);
        thread::spawn(move || {
            binding.allocate_with(
                AllocationRequest::authority_managed(
                    128,
                    64,
                    Tier::Host,
                    MemoryRole::Weights,
                    holder,
                    128,
                ),
                |context| context.allocate_owning(),
                |_| {
                    entered.wait();
                    resume.wait();
                    Ok(AllocationPublication {
                        charged_bytes: 128,
                        process_reserved_bytes: 0,
                        physical_bytes: None,
                        mapped_bytes: Some(128),
                        unattributed_bytes: 0,
                        shared_physical: None,
                    })
                },
            )
        })
    };

    entered.wait();
    fixture.manager.set_process_limit(Tier::Host, 64).unwrap();
    resume.wait();
    let error = transaction.join().unwrap().unwrap_err();
    assert!(matches!(
        error,
        AllocationTransactionError::Step {
            stage: "publish",
            ..
        }
    ));
    assert_eq!(fixture.manager.process_limit(Tier::Host), 64);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert!(fixture.manager.snapshot().unwrap().allocations.is_empty());
}

#[derive(Debug)]
struct ReentrantReclaimer {
    manager: ProcessMemoryManager,
    allocation: Mutex<Option<nxrt_memory_governor::ManagedAllocation>>,
    calls: AtomicUsize,
    want: AtomicU64,
}

#[derive(Debug)]
struct LossListener {
    manager: ProcessMemoryManager,
    calls: AtomicUsize,
}

impl nxrt_memory_governor::DeviceLossListener for LossListener {
    fn mark_device_lost(&self, _reason: &str) {
        let _ = self
            .manager
            .snapshot()
            .expect("device-loss reentrant snapshot");
        self.calls.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn device_loss_broadcasts_to_all_sibling_contexts_without_manager_locks() {
    let manager = ProcessMemoryManager::new().unwrap();
    let first = Arc::new(LossListener {
        manager: manager.clone(),
        calls: AtomicUsize::new(0),
    });
    let second = Arc::new(LossListener {
        manager: manager.clone(),
        calls: AtomicUsize::new(0),
    });
    let first_listener: Arc<dyn nxrt_memory_governor::DeviceLossListener> = first.clone();
    let second_listener: Arc<dyn nxrt_memory_governor::DeviceLossListener> = second.clone();
    let first_generation = manager
        .register_device_loss_listener(DeviceKey::device(0), &first_listener)
        .unwrap();
    manager
        .register_device_loss_listener(DeviceKey::device(0), &second_listener)
        .unwrap();
    manager
        .invalidate_device(DeviceKey::device(0), "shared device loss")
        .unwrap();
    assert_eq!(manager.release_health().unwrap().device_losses, 1);
    assert_eq!(first.calls.load(Ordering::Relaxed), 1);
    assert_eq!(second.calls.load(Ordering::Relaxed), 1);
    assert!(matches!(
        manager.finish_device_registration(DeviceKey::device(0), first_generation),
        Err(AllocationTransactionError::DeviceRegistrationLost { .. })
    ));
    let late = Arc::new(LossListener {
        manager: manager.clone(),
        calls: AtomicUsize::new(0),
    });
    let late_listener: Arc<dyn nxrt_memory_governor::DeviceLossListener> = late.clone();
    let late_generation = manager
        .register_device_loss_listener(DeviceKey::device(0), &late_listener)
        .unwrap();
    assert_eq!(late.calls.load(Ordering::Relaxed), 1);
    assert!(
        manager
            .finish_device_registration(DeviceKey::device(0), late_generation)
            .is_err()
    );
}

impl nxrt_memory_governor::PressureResponder for ReentrantReclaimer {
    fn on_pressure(&self, _tier: Tier, want: u64) -> Result<u64, nxrt_memory_api::MemoryError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.want.store(want, Ordering::Relaxed);
        let _ = self.manager.snapshot().expect("reentrant snapshot");
        Ok(self
            .allocation
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
            .map_or(0, |allocation| {
                let bytes = allocation.len() as u64;
                assert!(
                    allocation
                        .release_now()
                        .expect("holder release")
                        .is_complete()
                );
                bytes
            }))
    }
}

#[test]
fn pressure_callback_is_reentrant_and_runs_without_manager_locks() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        256,
        ProcessMemoryLimits {
            host_bytes: 256,
            ..unlimited()
        },
    );
    let reclaimer = Arc::new(ReentrantReclaimer {
        manager: fixture.manager.clone(),
        allocation: Mutex::new(None),
        calls: AtomicUsize::new(0),
        want: AtomicU64::new(0),
    });
    let reclaiming_holder = fixture
        .manager
        .register_holder(
            &fixture.authority,
            "reclaiming holder",
            Some(Arc::clone(&reclaimer) as Arc<dyn nxrt_memory_governor::PressureResponder>),
        )
        .unwrap();
    let requester = fixture
        .manager
        .register_holder(&fixture.authority, "requester", None)
        .unwrap();
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let held = binding
        .allocate(
            AllocationRequest::managed(
                256,
                64,
                Tier::Host,
                MemoryRole::Weights,
                reclaiming_holder,
                256,
            ),
            AllocationPublication::exclusive(256, 256, 256),
        )
        .unwrap();
    *reclaimer
        .allocation
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(held);
    let replacement = binding
        .allocate(
            AllocationRequest::managed(256, 64, Tier::Host, MemoryRole::KvCache, requester, 256),
            AllocationPublication::exclusive(256, 256, 256),
        )
        .expect("pressure made room");
    assert_eq!(reclaimer.calls.load(Ordering::Relaxed), 1);
    assert!(replacement.release_now().unwrap().is_complete());
}

#[test]
fn pressure_uses_one_shared_round_for_either_quota_or_authority_shortfall() {
    for (authority_limit, process_limits) in [
        (256, unlimited()),
        (
            1024,
            ProcessMemoryLimits {
                host_bytes: 256,
                ..unlimited()
            },
        ),
        (
            256,
            ProcessMemoryLimits {
                host_bytes: 256,
                ..unlimited()
            },
        ),
    ] {
        let fixture = Fixture::new(DeviceKey::HOST, authority_limit, process_limits);
        let reclaimer = Arc::new(ReentrantReclaimer {
            manager: fixture.manager.clone(),
            allocation: Mutex::new(None),
            calls: AtomicUsize::new(0),
            want: AtomicU64::new(0),
        });
        let holder = fixture
            .manager
            .register_holder(&fixture.authority, "idle weights", Some(reclaimer.clone()))
            .unwrap();
        let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
        let held = binding
            .allocate(
                AllocationRequest::managed(200, 64, Tier::Host, MemoryRole::Weights, holder, 200),
                AllocationPublication::exclusive(200, 200, 200),
            )
            .unwrap();
        *reclaimer.allocation.lock().unwrap() = Some(held);
        assert!(
            binding
                .allocate(
                    AllocationRequest::managed(
                        300,
                        64,
                        Tier::Host,
                        MemoryRole::KvCache,
                        fixture.holder.clone(),
                        300
                    ),
                    AllocationPublication::exclusive(300, 300, 300)
                )
                .is_err()
        );
        assert_eq!(
            reclaimer.calls.load(Ordering::Relaxed),
            0,
            "an impossible process/authority request cannot flush the cache"
        );
        assert_eq!(fixture.governor.used(Tier::Host), 200);
        assert_eq!(fixture.manager.process_used(Tier::Host), 200);
        let replacement = binding
            .allocate(
                AllocationRequest::managed(
                    100,
                    64,
                    Tier::Host,
                    MemoryRole::KvCache,
                    fixture.holder.clone(),
                    100,
                ),
                AllocationPublication::exclusive(100, 100, 100),
            )
            .unwrap();
        assert_eq!(reclaimer.calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            reclaimer.want.load(Ordering::Relaxed),
            44,
            "manager must not pre-drive a full-request authority eviction pass"
        );
        assert_eq!(fixture.governor.used(Tier::Host), 100);
        assert_eq!(fixture.manager.process_used(Tier::Host), 100);
        assert!(replacement.release_now().unwrap().is_complete());
        assert_eq!(fixture.manager.process_used(Tier::Host), 0);
    }
}

#[test]
fn pressure_callback_failure_preserves_its_cause_and_refunds_new_process_quota() {
    use std::error::Error;
    struct Broken;
    impl nxrt_memory_governor::PressureResponder for Broken {
        fn on_pressure(&self, tier: Tier, want: u64) -> Result<u64, MemoryError> {
            Err(MemoryError::ReclaimFailed {
                tier: tier.name(),
                requested: want,
                source: Box::new(std::io::Error::other(
                    "fixture reclaimer failed; restore its allocator",
                )),
            })
        }
    }
    let fixture = Fixture::new(DeviceKey::HOST, 32, unlimited());
    let broken: Arc<dyn nxrt_memory_governor::PressureResponder> = Arc::new(Broken);
    let _holder = fixture
        .manager
        .register_holder(&fixture.authority, "broken cache", Some(broken.clone()))
        .unwrap();
    let held = fixture.allocate(32);
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let error = binding
        .allocate(
            AllocationRequest::managed(
                1,
                64,
                Tier::Host,
                MemoryRole::KvCache,
                fixture.holder.clone(),
                1,
            ),
            AllocationPublication::exclusive(1, 1, 1),
        )
        .unwrap_err();
    match error {
        AllocationTransactionError::Memory(source) => {
            assert!(matches!(
                source,
                MemoryError::ReclaimFailed { requested: 1, .. }
            ));
            assert!(
                source
                    .source()
                    .unwrap()
                    .downcast_ref::<std::io::Error>()
                    .is_some()
            );
            assert!(source.to_string().contains("restore its allocator"));
        }
        other => panic!("pressure cause lost: {other}"),
    }
    assert_eq!(fixture.allocator.allocations.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.governor.used(Tier::Host), 32);
    assert_eq!(fixture.manager.process_used(Tier::Host), 32);
    assert!(held.release_now().unwrap().is_complete());
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
}

#[test]
fn device_loss_retains_charge_until_context_termination() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    let context_scope = fixture
        .manager
        .bind_registered(&fixture.mechanism)
        .unwrap()
        .context_scope();
    let allocation = fixture.allocate(512);
    fixture
        .manager
        .invalidate_device(DeviceKey::HOST, "injected device loss")
        .unwrap();
    assert!(matches!(
        context_scope.enter(),
        Err(AllocationTransactionError::TerminatedContext(_))
    ));
    drop(allocation);
    assert_eq!(fixture.governor.used(Tier::Host), 512);
    let lost = fixture.manager.snapshot().unwrap();
    assert_eq!(lost.allocations.len(), 1);
    assert_eq!(
        lost.allocations[0].state,
        nxrt_memory_governor::ManagedAllocationState::DeviceLost
    );
    fixture
        .manager
        .confirm_context_terminated(&fixture.context)
        .unwrap();
    fixture
        .manager
        .confirm_context_terminated(&fixture.context)
        .expect("duplicate confirmation stays terminal and idempotent");
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert!(fixture.manager.snapshot().unwrap().allocations.is_empty());
    fixture.allocator.cleanup();
}

#[test]
fn context_termination_waits_for_manager_publication_and_rejects_new_work() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let holder = fixture.holder.clone();
    let entered = Arc::new(Barrier::new(2));
    let resume = Arc::new(Barrier::new(2));
    let transaction = {
        let entered = Arc::clone(&entered);
        let resume = Arc::clone(&resume);
        thread::spawn(move || {
            binding.allocate_with(
                AllocationRequest::managed(
                    256,
                    64,
                    Tier::Host,
                    MemoryRole::Workspace { step_scoped: false },
                    holder,
                    256,
                ),
                |context| context.allocate_owning(),
                |_| {
                    entered.wait();
                    resume.wait();
                    Ok(AllocationPublication::exclusive(256, 256, 256))
                },
            )
        })
    };
    entered.wait();
    fixture
        .manager
        .invalidate_device(DeviceKey::HOST, "loss during publication")
        .unwrap();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let manager = fixture.manager.clone();
    let context = fixture.context.clone();
    let confirmation = thread::spawn(move || {
        let result = manager.confirm_context_terminated(&context);
        done_tx.send(()).unwrap();
        result
    });
    assert!(
        done_rx
            .recv_timeout(std::time::Duration::from_millis(20))
            .is_err(),
        "termination must wait for manager publication"
    );
    resume.wait();
    let allocation = transaction.join().unwrap().unwrap();
    done_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("termination completed after publication");
    confirmation.join().unwrap().unwrap();
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    let error = fixture
        .manager
        .register_allocator(
            &fixture.context,
            &fixture.authority,
            "late mechanism",
            TestAllocator::new(DeviceKey::HOST) as Arc<dyn DeviceAllocator>,
        )
        .unwrap_err();
    assert!(matches!(
        error,
        AllocationTransactionError::TerminatedContext(_)
    ));
    drop(allocation);
    fixture.allocator.cleanup();
}

#[test]
fn context_closure_waits_for_all_scope_guards_including_unwinding() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    let scope = fixture
        .manager
        .bind_registered(&fixture.mechanism)
        .unwrap()
        .context_scope();
    let first = scope.enter().unwrap();
    let second = scope.enter().unwrap();
    fixture.manager.retire_context(&fixture.context).unwrap();
    assert!(matches!(
        scope.enter(),
        Err(AllocationTransactionError::TerminatedContext(_))
    ));
    fixture
        .manager
        .invalidate_device(DeviceKey::HOST, "loss after retirement")
        .unwrap();
    let manager = fixture.manager.clone();
    let context = fixture.context.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let confirmation = thread::spawn(move || {
        let result = manager.confirm_context_terminated(&context);
        tx.send(()).unwrap();
        result
    });
    drop(first);
    assert!(
        rx.recv_timeout(std::time::Duration::from_millis(20))
            .is_err(),
        "the second admitted scope must still prevent termination"
    );
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _guard = second;
        panic!("injected scope unwind");
    }));
    assert!(panic.is_err());
    rx.recv_timeout(std::time::Duration::from_secs(5))
        .expect("unwinding the final scope must unblock termination");
    confirmation.join().unwrap().unwrap();
    assert!(matches!(
        scope.enter(),
        Err(AllocationTransactionError::TerminatedContext(_))
    ));
    assert_eq!(fixture.governor.used(Tier::Host), 0);
}

#[test]
fn manager_can_drop_before_a_live_allocation_settles() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    let allocation = fixture.allocate(128);
    let governor = Arc::clone(&fixture.governor);
    let allocator = Arc::clone(&fixture.allocator);
    drop(fixture);
    assert_eq!(governor.used(Tier::Host), 128);
    assert!(allocation.release_now().unwrap().is_complete());
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(allocator.releases.load(Ordering::Relaxed), 1);
}

#[test]
fn quiescent_registration_teardown_releases_registry_pins() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    let allocation = fixture.allocate(64);
    assert!(allocation.release_now().unwrap().is_complete());
    fixture.manager.retire(&fixture.mechanism).unwrap();
    fixture
        .manager
        .remove_mechanism(&fixture.mechanism)
        .unwrap();
    fixture.manager.unregister_holder(&fixture.holder).unwrap();
    fixture
        .manager
        .remove_provider_context(&fixture.context)
        .unwrap();
    fixture
        .manager
        .remove_authority(&fixture.authority)
        .unwrap();
    let snapshot = fixture.manager.snapshot().unwrap();
    assert_eq!(snapshot.authority_count, 0);
    assert!(snapshot.mechanism_snapshots.is_empty());
    assert!(snapshot.allocations.is_empty());
}

#[test]
fn manager_can_drop_with_a_prepared_release_still_live() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    let prepared = fixture.allocate(192).prepare_release().unwrap();
    let governor = Arc::clone(&fixture.governor);
    let allocator = Arc::clone(&fixture.allocator);
    drop(fixture);
    assert_eq!(governor.used(Tier::Host), 192);
    assert!(prepared.execute().is_complete());
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(allocator.releases.load(Ordering::Relaxed), 1);
}

#[test]
fn abandoning_a_prepared_release_quarantines_without_refund() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    let prepared = fixture.allocate(224).prepare_release().unwrap();
    assert_eq!(
        fixture.manager.snapshot().unwrap().allocations[0].state,
        nxrt_memory_governor::ManagedAllocationState::Queued
    );
    drop(prepared);
    let snapshot = fixture.manager.snapshot().unwrap();
    assert_eq!(snapshot.allocations.len(), 1);
    assert_eq!(
        snapshot.allocations[0].state,
        nxrt_memory_governor::ManagedAllocationState::Quarantined
    );
    assert_eq!(snapshot.allocations[0].charged_bytes, 224);
    assert_eq!(fixture.governor.used(Tier::Host), 224);
    assert_eq!(fixture.allocator.releases.load(Ordering::Relaxed), 0);
    fixture.allocator.cleanup();
}

#[test]
fn settlement_token_drop_with_waiter_retains_quarantined_snapshot() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    let allocation = fixture.allocate(160);
    let wait = allocation.settlement_wait();
    let prepared = allocation.prepare_release().unwrap();
    // SAFETY: this test intentionally simulates a provider losing its final
    // settlement owner while a diagnostics/admission waiter remains.
    let (request, settlement) = unsafe { prepared.into_parts() };
    drop(settlement);

    assert_eq!(
        wait.status(),
        nxrt_memory_governor::AllocationSettlementStatus::Retained(
            nxrt_memory_governor::ManagedAllocationState::Quarantined
        )
    );
    let snapshot = fixture.manager.snapshot().unwrap();
    assert_eq!(snapshot.allocations.len(), 1);
    assert_eq!(
        snapshot.allocations[0].state,
        nxrt_memory_governor::ManagedAllocationState::Quarantined
    );
    assert_eq!(snapshot.allocations[0].charged_bytes, 160);
    assert_eq!(fixture.governor.used(Tier::Host), 160);

    drop(request);
    fixture.allocator.cleanup();
}

#[test]
fn last_token_drop_cannot_reinsert_after_context_termination() {
    let fixture = Fixture::new(DeviceKey::HOST, 4096, unlimited());
    let allocation = fixture.allocate(160);
    let wait = allocation.settlement_wait();
    let prepared = allocation.prepare_release().unwrap();
    // SAFETY: the test preserves both halves and drives the exact device-loss
    // outcome before external context termination.
    let (request, settlement) = unsafe { prepared.into_parts() };
    fixture
        .manager
        .invalidate_device(DeviceKey::HOST, "loss before token drop")
        .unwrap();
    let outcome = request.quarantine_device_lost();
    assert_eq!(
        outcome.state(),
        nxrt_memory_api::AllocationReleaseState::DeviceLost
    );
    fixture
        .manager
        .confirm_context_terminated(&fixture.context)
        .unwrap();
    assert_eq!(
        wait.status(),
        nxrt_memory_governor::AllocationSettlementStatus::Released
    );

    drop(settlement);
    assert!(
        fixture.manager.snapshot().unwrap().allocations.is_empty(),
        "last-token abandonment must not resurrect a terminal charge"
    );
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    fixture.allocator.cleanup();
}

#[test]
fn deterministic_switch_and_teardown_stress() {
    for round in 0..64 {
        let fixture = Fixture::new(DeviceKey::HOST, 8192, unlimited());
        let mut allocations = Vec::new();
        for index in 0..16 {
            let allocation = fixture.allocate(64 + (index % 4) * 64);
            if (round + index) % 3 == 0 {
                assert!(allocation.release_now().unwrap().is_complete());
            } else {
                allocations.push(allocation);
            }
        }
        for allocation in allocations.into_iter().rev() {
            assert!(allocation.release_now().unwrap().is_complete());
        }
        assert_eq!(fixture.governor.used(Tier::Host), 0);
        assert_eq!(fixture.manager.process_used(Tier::Host), 0);
        assert!(fixture.manager.snapshot().unwrap().allocations.is_empty());
    }
}

#[test]
fn erased_third_party_allocator_adapter_remains_supported() {
    let manager = ProcessMemoryManager::new().unwrap();
    let context = manager
        .register_provider_context(DeviceKey::HOST, "third-party context", Arc::new(Pin))
        .unwrap();
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1024,
        0,
    )));
    let authority = manager
        .register_authority(
            DeviceKey::HOST,
            "third-party authority",
            Arc::new(Pin),
            governor as Arc<dyn MemoryGovernor + Send + Sync>,
        )
        .unwrap();
    let holder = manager
        .register_holder(&authority, "third-party caller", None)
        .unwrap();
    let concrete = TestAllocator::new(DeviceKey::HOST);
    let erased: Arc<dyn DeviceAllocator> = concrete.clone();
    let mechanism = manager
        .register_allocator(&context, &authority, "erased allocator", erased)
        .unwrap();
    let allocation = manager
        .bind_registered(&mechanism)
        .unwrap()
        .allocate(
            AllocationRequest::managed(128, 64, Tier::Host, MemoryRole::Weights, holder, 128),
            AllocationPublication::exclusive(128, 128, 128),
        )
        .unwrap();
    assert!(allocation.release_now().unwrap().is_complete());
    assert_eq!(concrete.allocations.load(Ordering::Relaxed), 1);
    assert_eq!(concrete.releases.load(Ordering::Relaxed), 1);
}

#[test]
fn holder_identity_cannot_cross_authority_boundaries() {
    let first = Fixture::new(DeviceKey::HOST, 1024, unlimited());
    let second_manager = ProcessMemoryManager::new().unwrap();
    let second_context = second_manager
        .register_provider_context(DeviceKey::HOST, "second", Arc::new(Pin))
        .unwrap();
    let second_governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1024,
        0,
    )));
    let second_authority = second_manager
        .register_authority(
            DeviceKey::HOST,
            "second",
            Arc::new(Pin),
            second_governor as Arc<dyn MemoryGovernor + Send + Sync>,
        )
        .unwrap();
    let second_allocator = TestAllocator::new(DeviceKey::HOST);
    let second_mechanism = second_manager
        .register_allocator(
            &second_context,
            &second_authority,
            "second",
            second_allocator as Arc<dyn DeviceAllocator>,
        )
        .unwrap();
    let error = second_manager
        .bind_registered(&second_mechanism)
        .unwrap()
        .allocate(
            AllocationRequest::managed(64, 64, Tier::Host, MemoryRole::Weights, first.holder, 64),
            AllocationPublication::exclusive(64, 64, 64),
        )
        .unwrap_err();
    assert!(matches!(
        error,
        AllocationTransactionError::ForeignHandle("holder")
    ));
}

#[test]
fn holder_ids_are_manager_issued_not_caller_selected() {
    let fixture = Fixture::new(DeviceKey::HOST, 1024, unlimited());
    let second = fixture
        .manager
        .register_holder(&fixture.authority, "second", None)
        .unwrap();
    assert_ne!(fixture.holder.id(), second.id());
    assert_ne!(fixture.holder.id(), HolderId::new(0));
}

#[test]
fn authority_pressure_registry_is_the_existing_physical_admission_registry() {
    let fixture = Fixture::new(DeviceKey::HOST, 256, unlimited());
    let registry = fixture.authority.pressure_registry().unwrap().unwrap();
    assert_eq!(
        registry.authority_id(),
        fixture.governor.authority_id(Tier::Host)
    );
    assert_eq!(registry.tier(), Tier::Host);
    let idle = Arc::new(ReentrantReclaimer {
        manager: fixture.manager.clone(),
        allocation: Mutex::new(None),
        calls: AtomicUsize::new(0),
        want: AtomicU64::new(0),
    });
    let responder: Arc<dyn nxrt_memory_governor::PressureResponder> = idle.clone();
    let registration = registry.register(&responder).unwrap();
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let allocation = binding
        .allocate(
            AllocationRequest::managed(
                200,
                64,
                Tier::Host,
                MemoryRole::Workspace { step_scoped: true },
                fixture.holder.clone(),
                200,
            ),
            AllocationPublication::exclusive(200, 200, 200),
        )
        .unwrap();
    let wait = allocation.settlement_wait();
    assert_eq!(wait.charged_bytes(), 200);
    *idle.allocation.lock().unwrap() = Some(allocation);
    // Admission through the governor must see the callback enrolled via the
    // registered authority, without constructing another holder or ledger.
    let lease = fixture
        .governor
        .reserve(Tier::Host, 100, MemoryRole::KvCache, HolderId::new(91))
        .unwrap();
    assert_eq!(idle.calls.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.governor.used(Tier::Host), 100);
    assert_eq!(
        wait.status(),
        nxrt_memory_governor::AllocationSettlementStatus::Released
    );
    assert_eq!(wait.charged_bytes(), 0);
    drop(lease);
    drop(registration);
    assert_eq!(fixture.governor.used(Tier::Host), 0);
}

#[test]
fn external_capacity_is_admitted_owned_and_rolled_back_without_allocator_facts() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        16,
        ProcessMemoryLimits {
            host_bytes: 12,
            ..ProcessMemoryLimits::UNLIMITED
        },
    );
    let reserve = |bytes| {
        fixture.manager.reserve_external_capacity(
            &fixture.authority,
            &fixture.holder,
            Tier::Host,
            MemoryRole::Weights,
            bytes,
        )
    };
    let first = reserve(8).expect("external capacity");
    assert_eq!(fixture.governor.used(Tier::Host), 8);
    assert_eq!(fixture.manager.process_used(Tier::Host), 8);
    assert!(
        reserve(5).is_err(),
        "process quota must deny before acquiring backing"
    );
    assert_eq!(fixture.governor.used(Tier::Host), 8);
    assert_eq!(fixture.manager.process_used(Tier::Host), 8);
    let snapshot = fixture.manager.snapshot().expect("snapshot");
    assert_eq!(snapshot.external_capacities.len(), 1);
    assert!(
        snapshot.allocations.is_empty(),
        "external backing has no allocator identity"
    );
    assert!(fixture.manager.unregister_holder(&fixture.holder).is_err());
    drop(first);
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
    let retry = reserve(12).expect("retry after final owner drop");
    drop(retry);
    assert!(
        fixture
            .manager
            .snapshot()
            .unwrap()
            .external_capacities
            .is_empty()
    );
}

#[test]
fn external_capacity_shrink_returns_only_its_own_unused_authority_and_process_grants() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        16,
        ProcessMemoryLimits {
            host_bytes: 12,
            ..ProcessMemoryLimits::UNLIMITED
        },
    );
    let reserve = |bytes| {
        fixture.manager.reserve_external_capacity(
            &fixture.authority,
            &fixture.holder,
            Tier::Host,
            MemoryRole::Weights,
            bytes,
        )
    };
    let mut first = reserve(8).unwrap();
    assert_eq!(first.shrink(0), 0);
    assert_eq!(first.shrink(3), 3);
    assert_eq!(first.bytes(), 5);
    assert_eq!(fixture.governor.used(Tier::Host), 5);
    assert_eq!(fixture.manager.process_used(Tier::Host), 5);
    let snapshot = fixture.manager.snapshot().unwrap();
    assert_eq!(snapshot.external_capacities.len(), 1);
    assert_eq!(snapshot.external_capacities[0].bytes, 5);
    assert_eq!(snapshot.external_capacities[0].process_reserved_bytes, 5);
    let second = reserve(7).expect("returned process headroom must be reusable");
    assert_eq!(fixture.manager.process_used(Tier::Host), 12);
    assert!(reserve(1).is_err());
    assert_eq!(first.shrink(u64::MAX), 5);
    assert_eq!(first.shrink(1), 0);
    assert_eq!(first.bytes(), 0);
    assert_eq!(fixture.governor.used(Tier::Host), 7);
    assert_eq!(fixture.manager.process_used(Tier::Host), 7);
    let snapshot = fixture.manager.snapshot().unwrap();
    assert_eq!(snapshot.external_capacities[0].bytes, 0);
    assert_eq!(snapshot.external_capacities[0].process_reserved_bytes, 0);
    drop(second);
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
    assert!(
        fixture.manager.unregister_holder(&fixture.holder).is_err(),
        "a narrowed owner keeps its registration alive until the owner drops"
    );
    drop(first);
    assert!(
        fixture
            .manager
            .snapshot()
            .unwrap()
            .external_capacities
            .is_empty()
    );
    fixture.manager.unregister_holder(&fixture.holder).unwrap();
}

#[test]
fn external_capacity_shrink_preserves_the_parent_process_delegation() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        16,
        ProcessMemoryLimits {
            host_bytes: 16,
            ..ProcessMemoryLimits::UNLIMITED
        },
    );
    fixture
        .manager
        .delegate_authority_capacity(&fixture.authority, Tier::Host, 16)
        .unwrap();
    let reserve = |bytes| {
        fixture.manager.reserve_external_capacity(
            &fixture.authority,
            &fixture.holder,
            Tier::Host,
            MemoryRole::Weights,
            bytes,
        )
    };
    let mut first = reserve(16).unwrap();
    assert_eq!(first.shrink(8), 8);
    assert_eq!(fixture.governor.used(Tier::Host), 8);
    assert_eq!(fixture.manager.process_used(Tier::Host), 16);
    let snapshot = fixture.manager.snapshot().unwrap();
    assert_eq!(snapshot.external_capacities[0].bytes, 8);
    assert_eq!(snapshot.external_capacities[0].process_reserved_bytes, 0);
    let second = reserve(8).expect("authority headroom is reusable within its existing delegation");
    assert_eq!(fixture.governor.used(Tier::Host), 16);
    assert_eq!(fixture.manager.process_used(Tier::Host), 16);
    assert!(reserve(1).is_err());
    assert_eq!(first.shrink(u64::MAX), 8);
    assert_eq!(fixture.governor.used(Tier::Host), 8);
    assert_eq!(fixture.manager.process_used(Tier::Host), 16);
    drop(first);
    drop(second);
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 16);
    assert!(fixture.manager.set_process_limit(Tier::Host, 15).is_err());
    assert!(
        fixture
            .manager
            .snapshot()
            .unwrap()
            .external_capacities
            .is_empty()
    );
}

#[test]
fn external_capacity_authority_denial_refunds_process_and_rejects_foreign_handles() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        4,
        ProcessMemoryLimits {
            host_bytes: 12,
            ..ProcessMemoryLimits::UNLIMITED
        },
    );
    assert!(
        fixture
            .manager
            .reserve_external_capacity(
                &fixture.authority,
                &fixture.holder,
                Tier::Host,
                MemoryRole::Weights,
                5
            )
            .is_err()
    );
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
    let foreign = ProcessMemoryManager::new().unwrap();
    assert!(
        foreign
            .reserve_external_capacity(
                &fixture.authority,
                &fixture.holder,
                Tier::Host,
                MemoryRole::Weights,
                1
            )
            .is_err()
    );
    assert!(
        fixture
            .manager
            .reserve_external_capacity(
                &fixture.authority,
                &fixture.holder,
                Tier::Device,
                MemoryRole::Weights,
                1
            )
            .is_err()
    );
}

#[test]
fn external_capacity_honors_delegation_and_checks_arithmetic_before_grant() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        16,
        ProcessMemoryLimits {
            host_bytes: 16,
            ..ProcessMemoryLimits::UNLIMITED
        },
    );
    fixture
        .manager
        .delegate_authority_capacity(&fixture.authority, Tier::Host, 16)
        .unwrap();
    let lease = fixture
        .manager
        .reserve_external_capacity(
            &fixture.authority,
            &fixture.holder,
            Tier::Host,
            MemoryRole::Weights,
            16,
        )
        .unwrap();
    assert_eq!(fixture.manager.process_used(Tier::Host), 16);
    assert_eq!(
        fixture.manager.snapshot().unwrap().external_capacities[0].process_reserved_bytes,
        0
    );
    drop(lease);
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    let wide = Fixture::new(DeviceKey::HOST, u64::MAX, ProcessMemoryLimits::UNLIMITED);
    let first = wide
        .manager
        .reserve_external_capacity(
            &wide.authority,
            &wide.holder,
            Tier::Host,
            MemoryRole::Weights,
            1,
        )
        .unwrap();
    assert!(
        wide.manager
            .reserve_external_capacity(
                &wide.authority,
                &wide.holder,
                Tier::Host,
                MemoryRole::Weights,
                u64::MAX
            )
            .is_err()
    );
    assert_eq!(wide.governor.used(Tier::Host), 1);
    assert_eq!(wide.manager.process_used(Tier::Host), 1);
    drop(first);
}

#[derive(Debug)]
struct ExternalAdmissionPause {
    manager: ProcessMemoryManager,
    authority: RegisteredMemoryAuthority,
    entered: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    resume: Arc<Barrier>,
}
impl nxrt_memory_governor::PressureResponder for ExternalAdmissionPause {
    fn on_pressure(&self, tier: Tier, _want: u64) -> Result<u64, MemoryError> {
        assert_eq!(tier, Tier::Host);
        // Positive reentrancy control: admission must hold neither registration
        // nor state locks while it asks the actual governor to reclaim bytes.
        let temporary = self
            .manager
            .register_holder(&self.authority, "reentrant pressure owner", None)
            .expect("registration callback must be reentrant");
        self.manager
            .unregister_holder(&temporary)
            .expect("closing callback must be reentrant");
        self.manager
            .snapshot()
            .expect("snapshot callback must be reentrant");
        self.entered
            .lock()
            .unwrap()
            .take()
            .unwrap()
            .send(())
            .unwrap();
        self.resume.wait();
        // The controlling thread released a real eight-byte ledger lease.
        Ok(8)
    }
}

#[test]
fn external_capacity_close_wins_during_reentrant_pressure_and_refunds_before_retry() {
    for registration in ["holder", "authority"] {
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 64,
            ..ProcessMemoryLimits::UNLIMITED
        })
        .unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            8,
            0,
        )));
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "external close race",
                Arc::new(Pin),
                books.clone(),
            )
            .unwrap();
        let blocker = books
            .reserve(Tier::Host, 8, MemoryRole::Weights, HolderId::new(991))
            .unwrap();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let resume = Arc::new(Barrier::new(2));
        let callback = Arc::new(ExternalAdmissionPause {
            manager: manager.clone(),
            authority: authority.clone(),
            entered: Mutex::new(Some(entered_tx)),
            resume: Arc::clone(&resume),
        });
        let holder = manager
            .register_holder(
                &authority,
                "external admitting owner",
                Some(callback.clone()),
            )
            .unwrap();
        let task = {
            let manager = manager.clone();
            let authority = authority.clone();
            let holder = holder.clone();
            thread::spawn(move || {
                manager.reserve_external_capacity(
                    &authority,
                    &holder,
                    Tier::Host,
                    MemoryRole::Weights,
                    1,
                )
            })
        };
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("real pressure callback must enter without registration/state locks");
        assert_eq!(
            manager.process_used(Tier::Host),
            1,
            "process grant is provisional while authority admission pauses"
        );
        if registration == "holder" {
            manager
                .unregister_holder(&holder)
                .expect("close wins before publication");
        } else {
            manager
                .remove_authority(&authority)
                .expect("close wins before publication");
        }
        drop(blocker);
        resume.wait();
        let error = task
            .join()
            .unwrap()
            .expect_err("closed registrations must prevent owner publication");
        assert!(
            matches!(error,AllocationTransactionError::ExternalRegistrationClosed {registration:closed,..} if closed==registration),
            "{error}"
        );
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
        // Retry on the same real books/process policy with fresh registrations.
        if registration == "authority" {
            manager.unregister_holder(&holder).unwrap();
        }
        let authority = if registration == "authority" {
            manager
                .register_authority(
                    DeviceKey::HOST,
                    "retry external authority",
                    Arc::new(Pin),
                    books.clone(),
                )
                .unwrap()
        } else {
            authority
        };
        let retry_holder = manager
            .register_holder(&authority, "retry external owner", None)
            .unwrap();
        let retry = manager
            .reserve_external_capacity(
                &authority,
                &retry_holder,
                Tier::Host,
                MemoryRole::Weights,
                1,
            )
            .unwrap();
        assert_eq!(books.used(Tier::Host), 1);
        assert_eq!(manager.process_used(Tier::Host), 1);
        drop(retry);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[test]
fn external_capacity_publication_wins_and_blocks_registration_close_until_owner_drop() {
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        8,
        0,
    )));
    let authority = manager
        .register_authority(
            DeviceKey::HOST,
            "published external authority",
            Arc::new(Pin),
            books.clone(),
        )
        .unwrap();
    let holder = manager
        .register_holder(&authority, "published external owner", None)
        .unwrap();
    let owner = manager
        .reserve_external_capacity(&authority, &holder, Tier::Host, MemoryRole::Weights, 8)
        .unwrap();
    assert!(matches!(
        manager.unregister_holder(&holder),
        Err(AllocationTransactionError::HolderInUse(_))
    ));
    assert!(matches!(
        manager.remove_authority(&authority),
        Err(AllocationTransactionError::Binding(_))
    ));
    assert_eq!(books.used(Tier::Host), 8);
    assert_eq!(manager.process_used(Tier::Host), 8);
    assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
    drop(owner);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    manager.unregister_holder(&holder).unwrap();
    manager.remove_authority(&authority).unwrap();
}

#[test]
fn external_capacity_quota_refusal_preserves_concrete_memory_error_source() {
    use std::error::Error;
    let fixture = Fixture::new(
        DeviceKey::HOST,
        8,
        ProcessMemoryLimits {
            host_bytes: 0,
            ..ProcessMemoryLimits::UNLIMITED
        },
    );
    let error = fixture
        .manager
        .reserve_external_capacity(
            &fixture.authority,
            &fixture.holder,
            Tier::Host,
            MemoryRole::Weights,
            1,
        )
        .expect_err("real process quota must refuse");
    let cause = error
        .source()
        .expect("transaction error must retain its typed capacity cause");
    assert!(
        matches!(
            cause.downcast_ref::<MemoryError>(),
            Some(MemoryError::TierExhausted {
                tier: "host",
                requested: 1,
                limit: 0,
                ..
            })
        ),
        "{error}"
    );
    let message = error.to_string();
    assert!(
        message.contains("memory capacity admission failed"),
        "{message}"
    );
    assert!(message.contains("raise the host limit"), "{message}");
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
    assert_eq!(fixture.governor.used(Tier::Host), 0);
}

#[test]
fn workspace_range_publishes_only_actual_capacity_and_refunds_allocation_failure() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        48,
        ProcessMemoryLimits {
            host_bytes: 96,
            ..ProcessMemoryLimits::UNLIMITED
        },
    );
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let range = CapacityRange::new(16, 96).unwrap();
    let role = MemoryRole::Workspace { step_scoped: true };
    fixture
        .allocator
        .fail_allocate
        .store(true, Ordering::Release);
    let error = binding
        .allocate_host_workspace(range, 16, role, fixture.holder.clone())
        .unwrap_err();
    assert!(error.to_string().contains("injected allocation failure"));
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
    assert_eq!(fixture.manager.snapshot().unwrap().allocations.len(), 0);
    fixture
        .allocator
        .fail_allocate
        .store(false, Ordering::Release);
    let owner = binding
        .allocate_host_workspace(range, 16, role, fixture.holder.clone())
        .unwrap();
    assert_eq!(owner.len(), 48);
    assert_eq!(fixture.governor.used(Tier::Host), 48);
    assert_eq!(fixture.manager.process_used(Tier::Host), 48);
    assert_eq!(fixture.allocator.allocations.load(Ordering::Relaxed), 1);
    assert!(owner.release_now().unwrap().is_complete());
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
    assert_eq!(fixture.allocator.releases.load(Ordering::Relaxed), 1);
}

#[test]
fn failed_workspace_range_release_keeps_actual_capacity_charged() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        48,
        ProcessMemoryLimits {
            host_bytes: 96,
            ..ProcessMemoryLimits::UNLIMITED
        },
    );
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let owner = binding
        .allocate_host_workspace(
            CapacityRange::new(16, 96).unwrap(),
            16,
            MemoryRole::Workspace { step_scoped: true },
            fixture.holder.clone(),
        )
        .unwrap();
    fixture.allocator.quarantine();
    assert!(!owner.release_now().unwrap().is_complete());
    assert_eq!(fixture.governor.used(Tier::Host), 48);
    assert_eq!(fixture.manager.process_used(Tier::Host), 48);
    assert_eq!(fixture.manager.snapshot().unwrap().allocations.len(), 1);
    fixture.allocator.cleanup();
}

#[derive(Debug)]
struct MinimumOnlyGovernor {
    inner: LedgerGovernor,
    manager: ProcessMemoryManager,
    calls: AtomicUsize,
}
impl MemoryGovernor for MinimumOnlyGovernor {
    fn authority_id(&self, tier: Tier) -> nxrt_memory_governor::MemoryAuthorityId {
        self.inner.authority_id(tier)
    }
    fn pressure_registry(&self, tier: Tier) -> Option<nxrt_memory_governor::PressureRegistry> {
        self.inner.pressure_registry(tier)
    }
    fn reserve(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<nxrt_memory_governor::MemoryLease, MemoryError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        assert_eq!(
            self.manager.process_used(tier),
            bytes,
            "no provisional preferred process bytes may survive into minimum-only admission"
        );
        self.inner.reserve(tier, bytes, role, holder)
    }
    fn available(&self, tier: Tier) -> u64 {
        self.inner.available(tier)
    }
    fn used(&self, tier: Tier) -> u64 {
        self.inner.used(tier)
    }
}

#[test]
fn unsupported_range_releases_parent_surplus_before_minimum_admission() {
    let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
        host_bytes: 96,
        ..ProcessMemoryLimits::UNLIMITED
    })
    .unwrap();
    let governor = Arc::new(MinimumOnlyGovernor {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 96, 0)),
        manager: manager.clone(),
        calls: AtomicUsize::new(0),
    });
    let pool =
        nxrt_memory_governor::HostWorkspacePool::governed(&manager, governor.clone()).unwrap();
    let owner = pool
        .checkout(
            CapacityRange::new(16, 96).unwrap(),
            16,
            MemoryRole::Workspace { step_scoped: true },
        )
        .unwrap();
    assert_eq!(owner.len(), 16);
    assert_eq!(governor.calls.load(Ordering::SeqCst), 1);
    assert_eq!(manager.process_used(Tier::Host), 16);
    let identity = owner.identity();
    let mut owner = Some(owner);
    assert!(
        !pool
            .try_upgrade(
                &mut owner,
                nxrt_memory_governor::TightWorkspaceRequest::new(
                    64,
                    16,
                    MemoryRole::Workspace { step_scoped: true }
                )
                .unwrap(),
            )
            .unwrap()
    );
    assert_eq!(owner.as_ref().unwrap().identity(), identity);
    assert_eq!(
        governor.calls.load(Ordering::SeqCst),
        1,
        "optional admission must not invoke mandatory reserve when range admission is unsupported"
    );
    assert_eq!(manager.process_used(Tier::Host), 16);
    pool.recycle_completed(owner.take().unwrap()).unwrap();
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn authority_range_surplus_is_immediately_available_to_another_process_claimant() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        48,
        ProcessMemoryLimits {
            host_bytes: 96,
            ..ProcessMemoryLimits::UNLIMITED
        },
    );
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let role = MemoryRole::Workspace { step_scoped: true };
    let first = binding
        .allocate_host_workspace(
            CapacityRange::new(16, 96).unwrap(),
            16,
            role,
            fixture.holder.clone(),
        )
        .unwrap();
    let manager = fixture.manager.clone();
    thread::spawn(move || {
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            48,
            0,
        )));
        let pool = nxrt_memory_governor::HostWorkspacePool::governed(&manager, governor).unwrap();
        let second = pool.checkout(CapacityRange::exact(48), 16, role).unwrap();
        assert_eq!(manager.process_used(Tier::Host), 96);
        pool.recycle_completed(second).unwrap();
        pool.trim_idle(u64::MAX).unwrap();
    })
    .join()
    .unwrap();
    assert_eq!(fixture.manager.process_used(Tier::Host), 48);
    assert!(first.release_now().unwrap().is_complete());
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
}

#[derive(Debug)]
struct ReleaseForMinimum {
    manager: ProcessMemoryManager,
    reservation: Mutex<Option<nxrt_memory_governor::MemoryLease>>,
    calls: AtomicUsize,
}
impl nxrt_memory_governor::PressureResponder for ReleaseForMinimum {
    fn on_pressure(&self, tier: Tier, want: u64) -> Result<u64, MemoryError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        assert_eq!(want, 16, "only the required shortfall may cause pressure");
        assert_eq!(
            self.manager.process_used(tier),
            16,
            "preferred parent surplus must be gone before pressure callbacks"
        );
        let lease = self.reservation.lock().unwrap().take();
        let released = lease.as_ref().map_or(0, |lease| lease.bytes());
        drop(lease);
        Ok(released)
    }
}

#[test]
fn range_capacity_refusal_drops_surplus_before_minimum_only_pressure() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        96,
        ProcessMemoryLimits {
            host_bytes: 96,
            ..ProcessMemoryLimits::UNLIMITED
        },
    );
    let reservation = fixture
        .governor
        .reserve(Tier::Host, 96, MemoryRole::Weights, HolderId::new(999))
        .unwrap();
    let observed = Arc::new(ReleaseForMinimum {
        manager: fixture.manager.clone(),
        reservation: Mutex::new(Some(reservation)),
        calls: AtomicUsize::new(0),
    });
    let responder: Arc<dyn nxrt_memory_governor::PressureResponder> = observed.clone();
    let _registration = fixture
        .governor
        .pressure_registry(Tier::Host)
        .unwrap()
        .register(&responder)
        .unwrap();
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let owner = binding
        .allocate_host_workspace(
            CapacityRange::new(16, 96).unwrap(),
            16,
            MemoryRole::Workspace { step_scoped: true },
            fixture.holder.clone(),
        )
        .unwrap();
    assert_eq!(owner.len(), 16);
    assert_eq!(observed.calls.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.manager.process_used(Tier::Host), 16);
    assert_eq!(fixture.governor.used(Tier::Host), 16);
    assert!(owner.release_now().unwrap().is_complete());
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
    assert_eq!(fixture.governor.used(Tier::Host), 0);
}

#[test]
fn optional_workspace_retains_old_owner_and_charges_complete_candidate() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        64,
        ProcessMemoryLimits {
            host_bytes: 64,
            ..ProcessMemoryLimits::UNLIMITED
        },
    );
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let role = MemoryRole::Workspace { step_scoped: true };
    let old = binding
        .allocate_host_workspace(CapacityRange::exact(16), 16, role, fixture.holder.clone())
        .unwrap();
    let identity = old.identity();
    // A 64-byte candidate cannot fit alongside the live 16-byte mandatory owner.
    assert!(
        binding
            .try_allocate_host_workspace(CapacityRange::exact(64), 16, role, fixture.holder.clone())
            .unwrap()
            .is_none()
    );
    assert_eq!(old.identity(), identity);
    assert_eq!(fixture.governor.used(Tier::Host), 16);
    assert_eq!(fixture.manager.process_used(Tier::Host), 16);
    let candidate = binding
        .try_allocate_host_workspace(CapacityRange::exact(48), 16, role, fixture.holder.clone())
        .unwrap()
        .unwrap();
    assert_eq!(candidate.len(), 48);
    assert_ne!(candidate.identity(), identity);
    assert_eq!(fixture.governor.used(Tier::Host), 64);
    assert_eq!(fixture.manager.process_used(Tier::Host), 64);
    assert_eq!(fixture.manager.snapshot().unwrap().allocations.len(), 2);
    assert!(old.release_now().unwrap().is_complete());
    assert_eq!(fixture.governor.used(Tier::Host), 48);
    assert!(candidate.release_now().unwrap().is_complete());
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
}

#[test]
fn optional_workspace_only_swallows_known_backing_refusal() {
    let fixture = Fixture::new(DeviceKey::HOST, 64, ProcessMemoryLimits::UNLIMITED);
    let binding = fixture.manager.bind_registered(&fixture.mechanism).unwrap();
    let role = MemoryRole::Workspace { step_scoped: true };
    let old = binding
        .allocate_host_workspace(CapacityRange::exact(16), 16, role, fixture.holder.clone())
        .unwrap();
    fixture
        .allocator
        .refuse_backing
        .store(true, Ordering::Release);
    assert!(
        binding
            .try_allocate_host_workspace(CapacityRange::exact(32), 16, role, fixture.holder.clone())
            .unwrap()
            .is_none()
    );
    fixture
        .allocator
        .refuse_backing
        .store(false, Ordering::Release);
    fixture
        .allocator
        .fail_allocate
        .store(true, Ordering::Release);
    let error = binding
        .try_allocate_host_workspace(CapacityRange::exact(32), 16, role, fixture.holder.clone())
        .unwrap_err();
    assert!(
        matches!(error, AllocationTransactionError::AllocationMemory { ref source } if matches!(source, MemoryError::AllocationFailed { .. }))
    );
    assert!(error.to_string().contains("injected allocation failure"));
    assert!(matches!(
        std::error::Error::source(&error)
            .unwrap()
            .downcast_ref::<MemoryError>(),
        Some(MemoryError::AllocationFailed { .. })
    ));
    assert_eq!(fixture.governor.used(Tier::Host), 16);
    assert_eq!(fixture.manager.process_used(Tier::Host), 16);
    assert_eq!(fixture.manager.snapshot().unwrap().allocations.len(), 1);
    assert!(old.release_now().unwrap().is_complete());
    assert_eq!(fixture.governor.used(Tier::Host), 0);
}

#[test]
fn optional_upgrade_keeps_new_owner_when_old_release_is_quarantined() {
    let fixture = Fixture::new(DeviceKey::HOST, 64, ProcessMemoryLimits::UNLIMITED);
    let pool = nxrt_memory_governor::HostWorkspacePool::new(
        &fixture.manager,
        &fixture.authority,
        fixture.manager.bind_registered(&fixture.mechanism).unwrap(),
    )
    .unwrap();
    let role = MemoryRole::Workspace { step_scoped: true };
    let mut owner = Some(pool.checkout(CapacityRange::exact(16), 16, role).unwrap());
    let original = owner.as_ref().unwrap().identity();
    fixture.allocator.quarantine();
    let error = pool
        .try_upgrade(
            &mut owner,
            nxrt_memory_governor::TightWorkspaceRequest::new(32, 16, role).unwrap(),
        )
        .unwrap_err();
    assert!(matches!(
        error,
        nxrt_memory_governor::HostPoolError::IncompleteRelease { .. }
    ));
    assert_ne!(owner.as_ref().unwrap().identity(), original);
    assert_eq!(owner.as_ref().unwrap().len(), 32);
    assert_eq!(fixture.governor.used(Tier::Host), 48);
    assert_eq!(fixture.manager.process_used(Tier::Host), 48);
    assert_eq!(fixture.manager.snapshot().unwrap().allocations.len(), 2);
    // Both releases refuse; neither may manufacture a capacity refund.
    assert!(!owner.take().unwrap().release_now().unwrap().is_complete());
    assert_eq!(fixture.governor.used(Tier::Host), 48);
    fixture.allocator.cleanup();
}

#[test]
fn external_capacity_split_transfers_full_budget_and_each_owner_refunds_only_its_share() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        8,
        ProcessMemoryLimits {
            host_bytes: 8,
            ..ProcessMemoryLimits::UNLIMITED
        },
    );
    let mut original = fixture
        .manager
        .reserve_external_capacity(
            &fixture.authority,
            &fixture.holder,
            Tier::Host,
            MemoryRole::Weights,
            8,
        )
        .unwrap();
    assert!(
        fixture
            .manager
            .reserve_external_capacity(
                &fixture.authority,
                &fixture.holder,
                Tier::Host,
                MemoryRole::Weights,
                1,
            )
            .is_err(),
        "the split must succeed without temporary admission headroom"
    );
    let mut share = original.split_off(3).unwrap();
    assert_eq!(original.bytes(), 5);
    assert_eq!(share.bytes(), 3);
    assert_eq!(fixture.governor.used(Tier::Host), 8);
    assert_eq!(fixture.manager.process_used(Tier::Host), 8);
    let records = fixture.manager.snapshot().unwrap().external_capacities;
    assert_eq!(records.len(), 2);
    assert_eq!(records.iter().map(|r| r.bytes).sum::<u64>(), 8);
    assert_eq!(
        records
            .iter()
            .map(|r| r.process_reserved_bytes)
            .sum::<u64>(),
        8
    );
    assert!(original.split_off(6).is_err());
    assert_eq!(original.bytes(), 5);
    assert_eq!(fixture.governor.used(Tier::Host), 8);
    assert_eq!(fixture.manager.process_used(Tier::Host), 8);
    assert_eq!(
        fixture
            .manager
            .snapshot()
            .unwrap()
            .external_capacities
            .len(),
        2
    );
    assert_eq!(share.shrink(1), 1);
    assert_eq!(fixture.governor.used(Tier::Host), 7);
    assert_eq!(fixture.manager.process_used(Tier::Host), 7);
    drop(original);
    assert_eq!(fixture.governor.used(Tier::Host), 2);
    assert_eq!(fixture.manager.process_used(Tier::Host), 2);
    assert!(matches!(
        fixture.manager.unregister_holder(&fixture.holder),
        Err(AllocationTransactionError::HolderInUse(_))
    ));
    drop(share);
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
    assert!(
        fixture
            .manager
            .snapshot()
            .unwrap()
            .external_capacities
            .is_empty()
    );
    fixture.manager.unregister_holder(&fixture.holder).unwrap();
}

#[test]
fn external_capacity_split_preserves_delegated_process_coverage() {
    let fixture = Fixture::new(
        DeviceKey::HOST,
        16,
        ProcessMemoryLimits {
            host_bytes: 16,
            ..ProcessMemoryLimits::UNLIMITED
        },
    );
    fixture
        .manager
        .delegate_authority_capacity(&fixture.authority, Tier::Host, 16)
        .unwrap();
    let mut original = fixture
        .manager
        .reserve_external_capacity(
            &fixture.authority,
            &fixture.holder,
            Tier::Host,
            MemoryRole::Weights,
            16,
        )
        .unwrap();
    let mut share = original.split_off(7).unwrap();
    assert_eq!(fixture.governor.used(Tier::Host), 16);
    assert_eq!(fixture.manager.process_used(Tier::Host), 16);
    let records = fixture.manager.snapshot().unwrap().external_capacities;
    assert_eq!(records.len(), 2);
    assert!(records.iter().all(|r| r.process_reserved_bytes == 0));
    drop(original);
    assert_eq!(fixture.governor.used(Tier::Host), 7);
    assert_eq!(fixture.manager.process_used(Tier::Host), 16);
    assert_eq!(share.shrink(4), 4);
    assert_eq!(fixture.governor.used(Tier::Host), 3);
    assert_eq!(fixture.manager.process_used(Tier::Host), 16);
    drop(share);
    assert_eq!(fixture.governor.used(Tier::Host), 0);
    assert_eq!(
        fixture.manager.process_used(Tier::Host),
        16,
        "the delegation remains independently owned, not refunded twice"
    );
    assert!(
        fixture
            .manager
            .snapshot()
            .unwrap()
            .external_capacities
            .is_empty()
    );
}
