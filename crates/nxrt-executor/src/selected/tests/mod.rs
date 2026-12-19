use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use nxrt_ep_api::{
    CaptureSupport, Cost, EpConfig, EpError, ExecutionProviderCapabilities, Fence, Kernel,
    NegotiatedWeight, executor_artifacts::ExecutorArtifactPolicy,
    executor_artifacts::ExecutorArtifactReport, executor_artifacts::ExecutorArtifactState,
    executor_artifacts::ExecutorRouteResidencyConfig,
};
use nxrt_memory_api::{MemoryRole, Tier};
use nxrt_memory_governor::MemoryGovernor;

use super::*;

fn build_main_exec(graph: Graph) -> Executor {
    session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap()
}

#[track_caller]
fn assert_deferred_collection(executor: &Executor) {
    let report = executor
        .workspace_collection_memo
        .as_ref()
        .expect("successful Deferred metadata collection is cached without claiming backing")
        .collected
        .report();
    assert!(
        matches!(report, WorkspacePreparationReport::Deferred { .. }),
        "live execution or an admission failure must not turn Deferred metadata into a complete report: {report:?}"
    );
}

struct CountingAllocator;

thread_local! {
    static COUNT_HOST_ALLOCATIONS: Cell<bool> = const { Cell::new(false) };
    static HOST_ALLOCATION_COUNT: Cell<u64> = const { Cell::new(0) };
    static HOST_ALLOCATION_SIZES: Cell<[usize; 8]> = const { Cell::new([0; 8]) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT_HOST_ALLOCATIONS.with(|enabled| {
            if enabled.get() {
                HOST_ALLOCATION_COUNT.with(|count| {
                    let index = count.get() as usize;
                    count.set(count.get() + 1);
                    HOST_ALLOCATION_SIZES.with(|sizes| {
                        let mut values = sizes.get();
                        if index < values.len() {
                            values[index] = layout.size();
                            sizes.set(values);
                        }
                    });
                });
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        COUNT_HOST_ALLOCATIONS.with(|enabled| {
            if enabled.get() {
                HOST_ALLOCATION_COUNT.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNT_HOST_ALLOCATIONS.with(|enabled| {
            if enabled.get() {
                HOST_ALLOCATION_COUNT.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static TEST_ALLOCATOR: CountingAllocator = CountingAllocator;

fn count_host_allocations<T>(operation: impl FnOnce() -> T) -> (T, u64) {
    HOST_ALLOCATION_COUNT.with(|count| count.set(0));
    HOST_ALLOCATION_SIZES.with(|sizes| sizes.set([0; 8]));
    COUNT_HOST_ALLOCATIONS.with(|enabled| enabled.set(true));
    let result = operation();
    COUNT_HOST_ALLOCATIONS.with(|enabled| enabled.set(false));
    (result, HOST_ALLOCATION_COUNT.with(Cell::get))
}

#[derive(Clone, Copy)]
enum TestWorkspaceDemand {
    FixedBound(usize),
    Runtime,
}
struct DeferredValidationKernel {
    workspace_demand: TestWorkspaceDemand,
    workspace_lifetime: WorkspaceLifetime,
    workspace_scale: usize,
    workspace_bytes: Arc<AtomicUsize>,
    fail_next: Arc<AtomicBool>,
    panic_next: Arc<AtomicBool>,
    host_failure_next: Arc<AtomicBool>,
    validation_latch: Arc<AtomicU32>,
    executions: Arc<AtomicUsize>,
}

impl Kernel for DeferredValidationKernel {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspacePreparation> {
        let bytes = match self.workspace_demand {
            TestWorkspaceDemand::Runtime => {
                return Ok(nxrt_ep_api::WorkspacePreparation::Deferred);
            }
            TestWorkspaceDemand::FixedBound(bytes) => bytes,
        };
        Ok(nxrt_ep_api::WorkspacePreparation::Ready(
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(
                    (bytes
                        * inputs
                            .first()
                            .map_or(0, |input| input.shape.iter().product::<usize>())
                        * self.workspace_scale) as u64,
                ),
                alignment: 64,
                lifetime: self.workspace_lifetime,
            },
        ))
    }

    fn workspace_requirement_for_execution(
        &self,
        _inputs: &[TensorView],
        _outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        _facts: &[OutputMetadata<'_>],
        _cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        let bytes = self.workspace_bytes.load(Ordering::Relaxed);
        if let TestWorkspaceDemand::FixedBound(bound) = self.workspace_demand
            && bytes > bound
        {
            return Err(EpError::KernelFailed(format!(
                "test workspace demand {bytes} exceeds static bound {bound}; use the runtime-demand fixture for same-shape growth"
            )));
        }
        Ok(nxrt_ep_api::WorkspaceExecutionPreparation::Ready(
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(
                    (bytes
                        * metadata
                            .first()
                            .map_or(0, |input| input.shape.iter().product::<usize>())
                        * self.workspace_scale) as u64,
                ),
                alignment: 64,
                lifetime: self.workspace_lifetime,
            },
        ))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        let workspace = kernel_execution_context.workspace();

        let required = self.workspace_bytes.load(Ordering::Relaxed)
            * inputs
                .first()
                .map_or(0, |input| input.shape.iter().product::<usize>())
            * self.workspace_scale;
        if required != 0 {
            let scratch =
                workspace.ok_or_else(|| EpError::KernelFailed("test workspace missing".into()))?;
            assert!(scratch.bytes() >= required);
            // SAFETY: this Host fixture exclusively borrows the checked scratch extent.
            unsafe { std::ptr::write_bytes(scratch.ptr().0.cast::<u8>(), 0xA5, required) };
        }
        self.execute(inputs, outputs)
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        if inputs.len() != 1
            || outputs.len() != 1
            || inputs[0].byte_size() != outputs[0].byte_size()
        {
            return Err(EpError::KernelFailed(
                "deferred validation test kernel received invalid I/O".into(),
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                inputs[0].data.0.cast::<u8>(),
                outputs[0].data.0.cast::<u8>(),
                inputs[0].byte_size(),
            );
        }
        self.executions.fetch_add(1, Ordering::Relaxed);
        if self.host_failure_next.swap(false, Ordering::Relaxed) {
            return Err(EpError::KernelFailed(
                "forced host kernel failure without device flags".into(),
            ));
        }
        if self.fail_next.swap(false, Ordering::Relaxed) {
            self.validation_latch.store(0x40, Ordering::Relaxed);
        }
        if self.panic_next.swap(false, Ordering::Relaxed) {
            panic!("forced deferred validation kernel panic");
        }
        Ok(())
    }
}

type WorkspaceReleaseHook = Arc<dyn Fn(usize) + Send + Sync>;

struct DeferredValidationEp {
    runtime_workspace_demand: bool,
    workspace_bytes: Arc<AtomicUsize>,
    workspace_registry: Option<nxrt_memory_governor::PressureRegistry>,
    workspace_allocations: AtomicUsize,
    workspace_releases: AtomicUsize,
    workspace_registry_calls: AtomicUsize,
    fail_workspace_registry: AtomicBool,
    workspace_release_hook: std::sync::Mutex<Option<WorkspaceReleaseHook>>,
    completion_observation_enabled: AtomicBool,
    completion_observations: AtomicUsize,
    fail_workspace_release: AtomicBool,
    fail_workspace_sync: AtomicBool,
    panic_workspace_sync: AtomicBool,
    cpu: CpuExecutionProvider,
    fail_next: Arc<AtomicBool>,
    validation_latch: Arc<AtomicU32>,
    executions: Arc<AtomicUsize>,
    synchronized_executions: Arc<AtomicUsize>,
    resets: Arc<AtomicUsize>,
    reset_failure_at: Arc<AtomicUsize>,
    validation_state: Arc<std::sync::Mutex<DeferredValidationState>>,
    next_validation_generation: Arc<AtomicU64>,
    validation_consume_attempts: Arc<AtomicUsize>,
    sync_calls: Arc<AtomicUsize>,
    panic_next: Arc<AtomicBool>,
    host_failure_next: Arc<AtomicBool>,
    graph_reset_failure: Arc<AtomicBool>,
    graph_reset_calls: Arc<AtomicUsize>,
    route_boundary_calls: Arc<AtomicUsize>,
    route_boundary_before_sync: Arc<AtomicBool>,
    route_boundary_before_validation: Arc<AtomicBool>,
    route_boundary_required: Arc<AtomicBool>,
    return_foreign_config_device: Arc<AtomicBool>,
    return_foreign_artifact_finalization: Arc<AtomicBool>,
    replay_artifact_finalization: Arc<AtomicBool>,
    panic_artifact_inspection: AtomicBool,
    artifact_drains: AtomicUsize,
    fail_artifact_drain: AtomicBool,
    artifact_finalization_cache: Arc<std::sync::Mutex<Option<ExecutorArtifactReport>>>,
    route_boundary_executors: Arc<std::sync::Mutex<Vec<ExecutorInstanceId>>>,
    route_lifecycle_events: Arc<std::sync::Mutex<Vec<&'static str>>>,
}

#[derive(Default)]
struct DeferredValidationState {
    active: Option<nxrt_ep_api::DeviceValidationToken>,
    recipients: Vec<nxrt_ep_api::DeviceValidationOwner>,
    owners: HashMap<nxrt_ep_api::DeviceValidationOwner, Option<(u64, u32)>>,
}

struct TestArtifactUseGuard;

impl nxrt_ep_api::executor_artifacts::ExecutorArtifactUseGuard for TestArtifactUseGuard {}

struct TestArtifactRequirement;

impl nxrt_ep_api::executor_artifacts::ExecutorArtifactRequirementState for TestArtifactRequirement {
    fn acquire_use(
        &self,
    ) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::executor_artifacts::ExecutorArtifactUseGuard>>
    {
        Ok(Box::new(TestArtifactUseGuard))
    }
}

impl DeferredValidationEp {
    fn new() -> Self {
        let mut cpu = CpuExecutionProvider::new().unwrap();
        cpu.initialize(&EpConfig::default()).unwrap();
        Self {
            cpu,
            workspace_bytes: Arc::new(AtomicUsize::new(0)),
            workspace_registry: None,
            runtime_workspace_demand: false,
            workspace_allocations: AtomicUsize::new(0),
            workspace_releases: AtomicUsize::new(0),
            workspace_registry_calls: AtomicUsize::new(0),
            fail_workspace_registry: AtomicBool::new(false),
            workspace_release_hook: std::sync::Mutex::new(None),
            completion_observation_enabled: AtomicBool::new(false),
            completion_observations: AtomicUsize::new(0),
            fail_workspace_release: AtomicBool::new(false),
            fail_workspace_sync: AtomicBool::new(false),
            panic_workspace_sync: AtomicBool::new(false),
            fail_next: Arc::new(AtomicBool::new(true)),
            validation_latch: Arc::new(AtomicU32::new(0)),
            executions: Arc::new(AtomicUsize::new(0)),
            synchronized_executions: Arc::new(AtomicUsize::new(0)),
            resets: Arc::new(AtomicUsize::new(0)),
            reset_failure_at: Arc::new(AtomicUsize::new(0)),
            validation_state: Arc::new(std::sync::Mutex::new(DeferredValidationState::default())),
            next_validation_generation: Arc::new(AtomicU64::new(1)),
            validation_consume_attempts: Arc::new(AtomicUsize::new(0)),
            sync_calls: Arc::new(AtomicUsize::new(0)),
            panic_next: Arc::new(AtomicBool::new(false)),
            host_failure_next: Arc::new(AtomicBool::new(false)),
            graph_reset_failure: Arc::new(AtomicBool::new(false)),
            graph_reset_calls: Arc::new(AtomicUsize::new(0)),
            route_boundary_calls: Arc::new(AtomicUsize::new(0)),
            route_boundary_before_sync: Arc::new(AtomicBool::new(false)),
            route_boundary_before_validation: Arc::new(AtomicBool::new(false)),
            route_boundary_required: Arc::new(AtomicBool::new(false)),
            return_foreign_config_device: Arc::new(AtomicBool::new(false)),
            return_foreign_artifact_finalization: Arc::new(AtomicBool::new(false)),
            replay_artifact_finalization: Arc::new(AtomicBool::new(false)),
            panic_artifact_inspection: AtomicBool::new(false),
            artifact_drains: AtomicUsize::new(0),
            fail_artifact_drain: AtomicBool::new(false),
            artifact_finalization_cache: Arc::new(std::sync::Mutex::new(None)),
            route_boundary_executors: Arc::new(std::sync::Mutex::new(Vec::new())),
            route_lifecycle_events: Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }

    fn consume_validation_token(
        &self,
        token: nxrt_ep_api::DeviceValidationToken,
    ) -> nxrt_ep_api::Result<u32> {
        self.validation_consume_attempts
            .fetch_add(1, Ordering::Relaxed);
        self.route_lifecycle_events.lock().unwrap().push("receipt");
        let mut state = self.validation_state.lock().unwrap();
        if let Some(Some((generation, flags))) = state.owners.get(&token.owner())
            && *generation == token.generation()
        {
            return Ok(*flags);
        }
        match state.active {
            Some(expected)
                if expected.generation() == token.generation()
                    && state.recipients.contains(&token.owner()) => {}
            Some(expected) => {
                return Err(EpError::KernelFailed(format!(
                    "validation token owner={} generation={} cannot consume active owner={} \
                     generation={}",
                    token.owner().get(),
                    token.generation(),
                    expected.owner().get(),
                    expected.generation()
                )));
            }
            None => {
                return Err(EpError::KernelFailed(format!(
                    "validation token owner={} generation={} is stale",
                    token.owner().get(),
                    token.generation()
                )));
            }
        }
        let result = self
            .check_validation_latch()
            .and_then(|flags| self.reset_validation_latch().map(|()| flags));
        if let Ok(flags) = &result {
            let generation = token.generation();
            for owner in state.recipients.clone() {
                state.owners.insert(owner, Some((generation, *flags)));
            }
            state.active = None;
            state.recipients.clear();
        }
        result
    }
}

impl ExecutionProvider for DeferredValidationEp {
    fn name(&self) -> &str {
        "deferred_validation_test_ep"
    }

    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }

    fn device_id(&self) -> nxrt_ir::DeviceId {
        nxrt_ir::DeviceId::cpu()
    }

    fn initialize(&mut self, _config: &EpConfig) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn supports_op(
        &self,
        op: &Node,
        _opset: u64,
        _shapes: &[Shape],
        _input_dtypes: &[DataType],
        _layouts: &[TensorLayout],
    ) -> KernelMatch {
        if op.op_type == "DeferredValidation" {
            KernelMatch::Supported {
                workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
                cost: Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous()],
            }
        } else {
            KernelMatch::unsupported("test EP only supports DeferredValidation")
        }
    }

    fn get_kernel(
        &self,
        op: &Node,
        _shapes: &[Vec<usize>],
        _opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        Ok(Box::new(DeferredValidationKernel {
            workspace_demand: if self.runtime_workspace_demand {
                TestWorkspaceDemand::Runtime
            } else {
                TestWorkspaceDemand::FixedBound(self.workspace_bytes.load(Ordering::Relaxed))
            },
            workspace_lifetime: if op.attr("persistent_workspace").and_then(Attribute::as_int)
                == Some(1)
            {
                WorkspaceLifetime::SessionPersistent
            } else {
                WorkspaceLifetime::StepScoped
            },
            workspace_scale: op
                .attr("workspace_scale")
                .and_then(Attribute::as_int)
                .map_or(1, |scale| scale as usize),
            workspace_bytes: Arc::clone(&self.workspace_bytes),
            fail_next: Arc::clone(&self.fail_next),
            panic_next: Arc::clone(&self.panic_next),
            host_failure_next: Arc::clone(&self.host_failure_next),
            validation_latch: Arc::clone(&self.validation_latch),
            executions: Arc::clone(&self.executions),
        }))
    }

    fn workspace_pressure_registry(
        &self,
    ) -> nxrt_ep_api::Result<Option<nxrt_memory_governor::PressureRegistry>> {
        self.workspace_registry_calls
            .fetch_add(1, Ordering::Relaxed);
        if self.fail_workspace_registry.load(Ordering::Relaxed) {
            return Err(EpError::KernelFailed(
                "forced pressure registry failure; retry after restoring workspace authority"
                    .into(),
            ));
        }
        Ok(self.workspace_registry.clone())
    }

    fn allocate_workspace(
        &self,
        capacity: nxrt_ep_api::CapacityRange,
        alignment: usize,
        role: MemoryRole,
    ) -> nxrt_ep_api::Result<WorkspaceAllocation> {
        self.workspace_allocations.fetch_add(1, Ordering::Relaxed);
        self.cpu.allocate_workspace(capacity, alignment, role)
    }

    fn deallocate_workspace(&self, workspace: WorkspaceAllocation) -> nxrt_ep_api::Result<()> {
        let release = self.workspace_releases.fetch_add(1, Ordering::Relaxed) + 1;
        let hook = self.workspace_release_hook.lock().unwrap().clone();
        if let Some(hook) = hook {
            hook(release);
        }
        if self.fail_workspace_release.swap(false, Ordering::Relaxed) {
            return Err(EpError::KernelFailed(
                "forced workspace release failure; ownership remains quarantined".into(),
            ));
        }

        if self.workspace_registry.is_none() {
            return self.cpu.deallocate_workspace(workspace);
        }
        let nxrt_ep_api::BoundBufferOwnership::Managed(owner) = workspace
            .into_buffer()
            .into_bound_ownership()
            .expect("managed test workspace")
        else {
            panic!("managed test workspace");
        };
        let outcome = (*owner)
            .release_now()
            .map_err(|error| EpError::KernelFailed(error.to_string()))?;
        assert!(outcome.is_complete());
        Ok(())
    }

    fn allocate(&self, size: usize, alignment: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        self.cpu.allocate(size, alignment)
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        self.cpu.deallocate(buffer)
    }

    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.cpu.copy(src, dst, size)
    }

    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<Fence> {
        self.cpu.copy_async(src, dst, size)
    }

    fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> nxrt_ep_api::Result<()> {
        self.sync()?;
        self.cpu.copy_to_host(src, dst)
    }

    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.sync_calls.fetch_add(1, Ordering::Relaxed);
        if self.panic_workspace_sync.swap(false, Ordering::Relaxed) {
            panic!("forced workspace preflight sync panic");
        }
        if self.fail_workspace_sync.swap(false, Ordering::Relaxed) {
            return Err(EpError::KernelFailed("forced workspace preflight sync failure; restore completion before replacing workspace".into()));
        }
        self.synchronized_executions
            .store(self.executions.load(Ordering::Relaxed), Ordering::Relaxed);
        self.route_lifecycle_events.lock().unwrap().push("sync");
        Ok(())
    }

    fn register_device_validation_owner(
        &self,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::DeviceValidationRegistration> {
        let owner = nxrt_ep_api::DeviceValidationOwner::new();
        let mut state = self.validation_state.lock().unwrap();
        if state.owners.insert(owner, None).is_some() {
            return Err(EpError::KernelFailed(format!(
                "validation owner {} already registered",
                owner.get()
            )));
        }
        Ok(nxrt_ep_api::DeviceValidationRegistration::new(owner, ()))
    }

    fn unregister_device_validation_owner(
        &self,
        registration: &mut nxrt_ep_api::DeviceValidationRegistration,
    ) -> nxrt_ep_api::Result<()> {
        let owner = registration.owner();
        let mut state = self.validation_state.lock().unwrap();
        if state.active.is_some() && state.recipients.contains(&owner) {
            return Err(EpError::KernelFailed(format!(
                "validation owner {} still pending",
                owner.get()
            )));
        }
        state.owners.remove(&owner);
        Ok(())
    }

    fn begin_device_validation(
        &self,
        registration: &nxrt_ep_api::DeviceValidationRegistration,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::DeviceValidationToken> {
        let owner = registration.owner();
        let mut state = self.validation_state.lock().unwrap();
        if let Some(token) = state.active {
            return Err(EpError::KernelFailed(format!(
                "previous deferred device validation is still pending (owner={} generation={})",
                token.owner().get(),
                token.generation()
            )));
        }
        if !state.owners.contains_key(&owner) {
            return Err(EpError::KernelFailed(format!(
                "validation owner {} is unregistered",
                owner.get()
            )));
        }
        self.reset_validation_latch()?;
        let generation = self
            .next_validation_generation
            .fetch_add(1, Ordering::Relaxed);
        let token = nxrt_ep_api::DeviceValidationToken::new(owner, generation);
        state.active = Some(token);
        state.recipients.clear();
        state.recipients.push(owner);
        state.owners.insert(owner, None);
        Ok(token)
    }

    fn add_device_validation_recipient(
        &self,
        submission: nxrt_ep_api::DeviceValidationToken,
        recipient: &nxrt_ep_api::DeviceValidationRegistration,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::DeviceValidationToken> {
        let recipient = recipient.owner();
        let mut state = self.validation_state.lock().unwrap();
        if state.active != Some(submission) || !state.owners.contains_key(&recipient) {
            return Err(EpError::KernelFailed(
                "validation recipient does not belong to the active submission".into(),
            ));
        }
        state.recipients.push(recipient);
        state.owners.insert(recipient, None);
        Ok(nxrt_ep_api::DeviceValidationToken::new(
            recipient,
            submission.generation(),
        ))
    }

    fn defers_device_validation(&self) -> bool {
        true
    }

    fn abort_device_validation_submission(
        &self,
        token: nxrt_ep_api::DeviceValidationToken,
    ) -> nxrt_ep_api::Result<u32> {
        self.consume_validation_token(token)
    }

    fn poll_device_validation_completion(
        &self,
        registration: &nxrt_ep_api::DeviceValidationRegistration,
        token: nxrt_ep_api::DeviceValidationToken,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::DeviceValidationCompletion> {
        use nxrt_ep_api::DeviceValidationCompletion as Completion;
        self.completion_observations.fetch_add(1, Ordering::Relaxed);
        if !self.completion_observation_enabled.load(Ordering::Relaxed) {
            return Ok(Completion::Unavailable);
        }
        if token.owner() != registration.owner() {
            return Err(EpError::KernelFailed(
                "foreign completion token owner".into(),
            ));
        }
        let state = self.validation_state.lock().unwrap();
        if let Some(Some((generation, flags))) = state.owners.get(&token.owner())
            && *generation == token.generation()
        {
            return Ok(Completion::Complete { flags: *flags });
        }
        if state
            .active
            .is_some_and(|active| active.generation() == token.generation())
            && state.recipients.contains(&token.owner())
        {
            return Ok(Completion::Pending);
        }
        Err(EpError::KernelFailed(
            "stale completion generation; retain the original token".into(),
        ))
    }

    fn consume_device_validation_error(
        &self,
        registration: &nxrt_ep_api::DeviceValidationRegistration,
        token: nxrt_ep_api::DeviceValidationToken,
    ) -> nxrt_ep_api::Result<u32> {
        if registration.owner() != token.owner() {
            return Err(EpError::KernelFailed(format!(
                "validation token owner={} is foreign to registration owner={}",
                token.owner().get(),
                registration.owner().get()
            )));
        }
        self.consume_validation_token(token)
    }

    fn reset_owned_device_graph(
        &self,
        _token: nxrt_ep_api::DeviceGraphToken,
    ) -> nxrt_ep_api::Result<bool> {
        self.graph_reset_calls.fetch_add(1, Ordering::Relaxed);
        if self.graph_reset_failure.load(Ordering::Relaxed) {
            return Err(EpError::KernelFailed(
                "forced device graph reset failure".into(),
            ));
        }
        Ok(true)
    }

    fn consume_route_residency_at_boundary_for_executor(
        &self,
        executor: ExecutorInstanceId,
    ) -> nxrt_ep_api::Result<()> {
        if self.synchronized_executions.load(Ordering::Relaxed)
            != self.executions.load(Ordering::Relaxed)
        {
            self.route_boundary_before_sync
                .store(true, Ordering::Relaxed);
        }
        let mut events = self.route_lifecycle_events.lock().unwrap();
        if !events.ends_with(&["sync", "receipt"]) {
            self.route_boundary_before_validation
                .store(true, Ordering::Relaxed);
        }
        events.push("boundary");
        drop(events);
        self.route_boundary_executors.lock().unwrap().push(executor);
        self.route_boundary_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn executor_artifact_policy(&self) -> nxrt_ep_api::Result<ExecutorArtifactPolicy> {
        Ok(ExecutorArtifactPolicy::new(
            nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId::UNSCOPED,
            if self.return_foreign_config_device.load(Ordering::Relaxed) {
                nxrt_ir::DeviceId::cuda(0)
            } else {
                self.device_id()
            },
            if self.route_boundary_required.load(Ordering::Relaxed) {
                ExecutorRouteResidencyConfig::Enabled
            } else {
                ExecutorRouteResidencyConfig::Disabled
            },
        ))
    }

    fn inspect_executor_artifacts(
        &self,
        _provider: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
        readiness: ExecutorArtifactReadinessEpoch,
        _graph: &Graph,
        _banks: &[nxrt_ep_api::FinalizedExpertBank],
    ) -> nxrt_ep_api::Result<ExecutorArtifactReport> {
        assert!(
            !self.panic_artifact_inspection.load(Ordering::Relaxed),
            "injected panic during artifact inspection"
        );
        if self
            .return_foreign_artifact_finalization
            .load(Ordering::Relaxed)
        {
            return Ok(ExecutorArtifactReport::observed(
                nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId::from_raw(1),
                ExecutorInstanceId::from_raw(executor.get().saturating_add(1)),
                generation,
                readiness,
                ExecutorArtifactState::Required,
            ));
        }
        if self.replay_artifact_finalization.load(Ordering::Relaxed)
            && let Some(cached) = self.artifact_finalization_cache.lock().unwrap().clone()
        {
            return Ok(cached);
        }
        let report = ExecutorArtifactReport::observed(
            nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId::UNSCOPED,
            executor,
            generation,
            readiness,
            if self.route_boundary_required.load(Ordering::Relaxed) {
                ExecutorArtifactState::Required
            } else {
                ExecutorArtifactState::Disabled
            },
        );
        *self.artifact_finalization_cache.lock().unwrap() = Some(report.clone());
        Ok(report)
    }

    fn executor_artifact_requirement(
        &self,
        _provider: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
        _executor: ExecutorInstanceId,
        _generation: ExecutorArtifactGeneration,
    ) -> nxrt_ep_api::Result<
        Option<Arc<dyn nxrt_ep_api::executor_artifacts::ExecutorArtifactRequirementState>>,
    > {
        Ok(self
            .route_boundary_required
            .load(Ordering::Relaxed)
            .then(|| {
                Arc::new(TestArtifactRequirement)
                    as Arc<dyn nxrt_ep_api::executor_artifacts::ExecutorArtifactRequirementState>
            }))
    }

    fn drain_executor_artifacts(
        &self,
        _: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
        _: ExecutorInstanceId,
        _: ExecutorArtifactGeneration,
    ) -> nxrt_ep_api::Result<()> {
        self.artifact_drains.fetch_add(1, Ordering::Relaxed);
        if self.fail_artifact_drain.load(Ordering::Relaxed) {
            Err(EpError::KernelFailed(
                "injected artifact drain failure".into(),
            ))
        } else {
            Ok(())
        }
    }
}

#[test]
fn aborted_transaction_cannot_publish_its_prepared_artifacts() {
    let ep = Arc::new(DeferredValidationEp::new());
    let (transaction, mut artifacts) = test_artifact_owner(ep.clone());
    drop(transaction);

    let error = artifacts
        .finalize_if_needed(&Graph::new(), &[])
        .unwrap_err();
    assert!(error.to_string().contains("already retired this scope"));
    assert!(ep.artifact_finalization_cache.lock().unwrap().is_none());
}

#[test]
fn poisoned_or_cleanup_failed_build_cannot_commit_artifact_owner() {
    for panic in [true, false] {
        let ep = Arc::new(DeferredValidationEp::new());
        let (mut transaction, mut artifacts) = test_artifact_owner(ep.clone());
        if panic {
            ep.panic_artifact_inspection.store(true, Ordering::Relaxed);
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    artifacts.finalize_if_needed(&Graph::new(), &[])
                }))
                .is_err()
            );
        } else {
            transaction.record_buffer_cleanup_error(EpError::KernelFailed(
                "injected staged buffer cleanup failure".into(),
            ));
            ep.fail_artifact_drain.store(true, Ordering::Relaxed);
        }
        let result: crate::RuntimeResult<_> = Ok(artifacts);
        let mut quarantined = false;
        let failure = match transaction.finish(
            result,
            |artifacts| artifacts,
            |_| {
                quarantined = true;
            },
        ) {
            Ok(_) => panic!("a failed build must not commit"),
            Err(failure) => failure,
        };
        if panic {
            assert!(failure.build.to_string().contains("panicked during build"));
            assert!(failure.rollback.is_none());
        } else {
            assert!(matches!(
                failure.build,
                crate::RuntimeError::ArtifactCommitCleanupFailed { .. }
            ));
            assert!(
                failure
                    .rollback
                    .unwrap()
                    .to_string()
                    .contains("injected artifact drain failure")
            );
        }
        assert_eq!(quarantined, !panic);
        assert_eq!(ep.artifact_drains.load(Ordering::Relaxed), 1);
    }
}

#[test]
fn failed_buffer_cleanup_drain_quarantines_candidate_at_handoff_without_retry() {
    let ep = Arc::new(DeferredValidationEp::new());
    let (mut transaction, artifacts) = test_artifact_owner(ep.clone());
    ep.fail_artifact_drain.store(true, Ordering::Relaxed);
    assert!(!transaction.abort_for_buffer_cleanup());

    let mut quarantined = false;
    let result: crate::RuntimeResult<_> = Ok(artifacts);
    let failure = match transaction.finish(
        result,
        |artifacts| artifacts,
        |_| {
            quarantined = true;
        },
    ) {
        Ok(_) => panic!("a previously failed drain must reject handoff"),
        Err(failure) => failure,
    };
    assert!(matches!(
        failure.build,
        crate::RuntimeError::ArtifactCommitCleanupFailed { .. }
    ));
    assert!(quarantined);
    assert_eq!(ep.artifact_drains.load(Ordering::Relaxed), 1);
}

#[test]
fn route_residency_finalization_rejects_foreign_capability() {
    let ep = Arc::new(DeferredValidationEp::new());
    ep.route_boundary_required.store(true, Ordering::Relaxed);
    ep.return_foreign_artifact_finalization
        .store(true, Ordering::Relaxed);
    let (_transaction, mut artifacts) = test_artifact_owner(ep.clone());
    let executor = artifacts.scope().executor();

    let error = artifacts
        .finalize_if_needed(&Graph::new(), &[])
        .expect_err("a provider cannot resolve another executor's route boundary");
    assert!(
        error
            .to_string()
            .contains("provider artifact report mismatch")
            && error
                .to_string()
                .contains(&format!("executor {}", executor.get())),
        "unexpected foreign-owner diagnostic: {error}"
    );
}

#[test]
fn executor_build_rejects_foreign_provider_device_before_compilation() {
    let ep = Arc::new(DeferredValidationEp::new());
    ep.return_foreign_config_device
        .store(true, Ordering::Relaxed);
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([2]));
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "DeferredValidation",
        vec![Some(input)],
        vec![output],
    ));
    graph.add_output(output);

    let error = match crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::clone(&ep) as Arc<dyn ExecutionProvider>,
        None,
        None,
        &Default::default(),
    ) {
        Ok(_) => panic!("a foreign-device artifact template must fail before compilation"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("configuration for device")
            && error.to_string().contains("authoritative device"),
        "unexpected foreign-device diagnostic: {error}"
    );
    assert_eq!(ep.executions.load(Ordering::Relaxed), 0);
    assert!(ep.artifact_finalization_cache.lock().unwrap().is_none());
}

#[test]
fn disabled_artifact_config_rejects_required_finalization_without_publication() {
    let ep = Arc::new(DeferredValidationEp::new());
    ep.return_foreign_artifact_finalization
        .store(true, Ordering::Relaxed);
    let (_transaction, mut artifacts) = test_artifact_owner(ep.clone());
    assert_eq!(
        artifacts.scope().route_residency(),
        ExecutorRouteResidencyConfig::Disabled
    );

    let error = artifacts
        .finalize_if_needed(&Graph::new(), &[])
        .expect_err("Disabled cannot accept a Required finalization");
    assert!(
        error
            .to_string()
            .contains("provider artifact report mismatch"),
        "unexpected Disabled/Required diagnostic: {error}"
    );
    assert_eq!(ep.route_boundary_calls.load(Ordering::Relaxed), 0);
    assert!(ep.route_lifecycle_events.lock().unwrap().is_empty());
}

#[test]
fn stale_finalization_epoch_replay_fails_closed() {
    let ep = Arc::new(DeferredValidationEp::new());
    ep.route_boundary_required.store(true, Ordering::Relaxed);
    let (_transaction, mut artifacts) = test_artifact_owner(ep.clone());
    artifacts
        .finalize_if_needed(&Graph::new(), &[])
        .expect("initial exact-generation finalization");

    artifacts.advance_to(ExecutorArtifactReadinessEpoch::new(1));
    ep.replay_artifact_finalization
        .store(true, Ordering::Relaxed);
    let error = artifacts
        .finalize_if_needed(&Graph::new(), &[])
        .expect_err("a finalization from the previous epoch cannot be replayed");
    assert!(
        error
            .to_string()
            .contains("provider artifact report mismatch")
            && error.to_string().contains("epoch 0")
            && error.to_string().contains("epoch 1"),
        "unexpected stale-epoch diagnostic: {error}"
    );
    assert_eq!(ep.route_boundary_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn readiness_exhaustion_rejects_before_kernel_publication_and_stays_exhausted() {
    let ep = Arc::new(CpuExecutionProvider::new().unwrap());
    let (_transaction, mut artifacts) = test_artifact_owner(ep.clone());
    let mut cache = KernelCache::default();
    artifacts.advance_to(ExecutorArtifactReadinessEpoch::new(u64::MAX));
    let node = Node::new(NodeId(0), "Relu", vec![Some(ValueId(0))], vec![ValueId(1)]);

    for _ in 0..2 {
        let error = match cache.get_or_create(
            NodeId(0),
            &node,
            &[vec![1]],
            &[DataType::Float32],
            &[false],
            &[None],
            17,
            KernelShapeFacts::default(),
            &mut artifacts,
            ep.as_ref(),
            [None; DeviceGraphSlot::COUNT],
            None,
        ) {
            Ok(_) => panic!("readiness exhaustion must fail closed"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("readiness epoch space exhausted"),
            "unexpected exhaustion diagnostic: {error}"
        );
        assert_eq!(
            cache.stats().entries,
            0,
            "an exhausted epoch must not publish a kernel"
        );
    }
}

impl DeferredValidationEp {
    fn reset_validation_latch(&self) -> nxrt_ep_api::Result<()> {
        let call = self.resets.fetch_add(1, Ordering::Relaxed) + 1;
        if self.reset_failure_at.load(Ordering::Relaxed) == call {
            return Err(EpError::KernelFailed(
                "forced device validation reset failure".into(),
            ));
        }
        self.validation_latch.store(0, Ordering::Relaxed);
        Ok(())
    }

    fn check_validation_latch(&self) -> nxrt_ep_api::Result<u32> {
        if self.synchronized_executions.load(Ordering::Relaxed)
            != self.executions.load(Ordering::Relaxed)
        {
            return Err(EpError::KernelFailed(
                "device validation latch checked before synchronization".into(),
            ));
        }
        Ok(self.validation_latch.load(Ordering::Relaxed))
    }
}

fn deferred_validation_bound_fixture_for_provider(
    ep: Arc<DeferredValidationEp>,
) -> (Executor, Vec<DeviceIoBinding>) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([2]));
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "DeferredValidation",
        vec![Some(input)],
        vec![output],
    ));
    graph.add_output(output);

    let executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::clone(&ep) as Arc<dyn ExecutionProvider>,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let mut bindings = vec![
        executor
            .allocate_device_binding("input".into(), None, DataType::Float32, vec![2], vec![2])
            .unwrap(),
        executor
            .allocate_device_output_binding("output".into(), DataType::Float32, vec![2], vec![2])
            .unwrap(),
    ];
    bindings[0]
        .write_bytes(
            0,
            &[3.0f32, 7.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    (executor, bindings)
}

fn deferred_validation_bound_fixture() -> (Executor, Arc<DeferredValidationEp>, Vec<DeviceIoBinding>)
{
    let ep = Arc::new(DeferredValidationEp::new());
    let (executor, bindings) = deferred_validation_bound_fixture_for_provider(Arc::clone(&ep));
    (executor, ep, bindings)
}

#[test]
fn deferred_device_validation_is_request_local_and_checked_after_sync() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([2]));
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "DeferredValidation",
        vec![Some(input)],
        vec![output],
    ));
    graph.add_output(output);

    let ep = Arc::new(DeferredValidationEp::new());
    let resets = Arc::clone(&ep.resets);
    let executions = Arc::clone(&ep.executions);
    let synchronized = Arc::clone(&ep.synchronized_executions);
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep as Arc<dyn ExecutionProvider>,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_f32(&[2], &[3.0, 7.0]).unwrap();

    let first = executor.run(&[("input", &input)]).unwrap_err();
    assert!(
        first
            .to_string()
            .contains("device validation failed (flags=0x40)"),
        "the run that set the deferred latch must fail after synchronization: {first}"
    );

    let second = executor
        .run(&[("input", &input)])
        .expect("the prior run's validation latch must not poison a healthy request");
    assert_eq!(second[0].to_vec_f32(), vec![3.0, 7.0]);
    assert_eq!(executions.load(Ordering::Relaxed), 2);
    assert_eq!(
        synchronized.load(Ordering::Relaxed),
        executions.load(Ordering::Relaxed),
        "validation must be checked only after the request synchronization boundary"
    );
    assert_eq!(
        resets.load(Ordering::Relaxed),
        4,
        "each request must reset the latch before execution and after checking it"
    );
}

#[test]
fn unconsumed_bound_failure_rejects_later_success_or_failure_without_erasure() {
    for second_would_fail in [false, true] {
        let (mut executor, ep, mut bindings) = deferred_validation_bound_fixture();

        executor
            .run_with_device_bindings(&[], &mut bindings)
            .expect("bound run A submits asynchronously");
        assert_eq!(ep.executions.load(Ordering::Relaxed), 1);

        ep.fail_next.store(second_would_fail, Ordering::Relaxed);
        let second = executor
            .run_with_device_bindings(&[], &mut bindings)
            .expect_err("run B must be rejected until run A is consumed");
        assert!(
            second
                .to_string()
                .contains("previous deferred device validation is still pending"),
            "unexpected run-B refusal: {second}"
        );
        assert_eq!(
            ep.executions.load(Ordering::Relaxed),
            1,
            "rejected run B must not execute, regardless of whether it would succeed or fail"
        );

        let first = bindings[1].read_bytes_range(0, 4).unwrap_err();
        assert!(
            first
                .to_string()
                .contains("device validation failed (flags=0x40)"),
            "run A's sticky failure must remain observable after run B: {first}"
        );
        assert!(ep.validation_state.lock().unwrap().active.is_none());
    }
}

#[test]
fn foreign_binding_executor_drop_and_reset_cannot_consume_owned_validation() {
    #[derive(Clone, Copy, Debug)]
    enum ForeignAction {
        BindingDrop,
        ExecutorDrop,
        GraphReset,
    }

    for action in [
        ForeignAction::BindingDrop,
        ForeignAction::ExecutorDrop,
        ForeignAction::GraphReset,
    ] {
        let ep = Arc::new(DeferredValidationEp::new());
        let (mut owner, mut owner_bindings) =
            deferred_validation_bound_fixture_for_provider(Arc::clone(&ep));
        let (foreign, mut foreign_bindings) =
            deferred_validation_bound_fixture_for_provider(Arc::clone(&ep));
        assert_ne!(
            owner.validation_registration.as_ref().unwrap().owner(),
            foreign.validation_registration.as_ref().unwrap().owner()
        );

        owner
            .run_with_device_bindings(&[], &mut owner_bindings)
            .expect("the owner submits one deferred failing generation");
        assert_eq!(
            ep.executions.load(Ordering::Relaxed),
            1,
            "{action:?}: positive control must execute the owner's failing kernel"
        );
        let active = ep
            .validation_state
            .lock()
            .unwrap()
            .active
            .expect("the owner's validation token must remain pending");
        assert_eq!(
            active.owner(),
            owner.validation_registration.as_ref().unwrap().owner()
        );

        let sync_before = ep.sync_calls.load(Ordering::Relaxed);
        let mut foreign = Some(foreign);
        match action {
            ForeignAction::BindingDrop => {
                drop(foreign_bindings.remove(1));
            }
            ForeignAction::ExecutorDrop => {
                drop(foreign.take());
            }
            ForeignAction::GraphReset => {
                assert!(!foreign.as_mut().unwrap().reset_device_graph().unwrap());
            }
        }
        assert!(
            ep.sync_calls.load(Ordering::Relaxed) > sync_before,
            "{action:?}: positive control must prove the foreign teardown/reset synchronized"
        );
        assert_eq!(
            ep.validation_consume_attempts.load(Ordering::Relaxed),
            0,
            "{action:?}: a foreign owner must not even attempt to consume the active token"
        );
        assert_eq!(
            ep.validation_state
                .lock()
                .unwrap()
                .active
                .expect("foreign action must preserve the owner's token"),
            active
        );

        let error = owner_bindings[1].read_bytes_range(0, 4).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("device validation failed (flags=0x40)"),
            "{action:?}: the submitting owner's unseen failure must remain observable: {error}"
        );
        assert_eq!(
            ep.validation_consume_attempts.load(Ordering::Relaxed),
            1,
            "{action:?}: only the submitting binding may consume the token"
        );
        assert!(ep.validation_state.lock().unwrap().active.is_none());
    }
}

#[test]
fn completed_binding_receipt_survives_more_than_64_later_owner_submissions() {
    const LATER_SUBMISSIONS: usize = 96;

    let ep = Arc::new(DeferredValidationEp::new());
    let (mut first, mut first_bindings) =
        deferred_validation_bound_fixture_for_provider(Arc::clone(&ep));
    first
        .run_with_device_bindings(&[], &mut first_bindings)
        .expect("first owner submits one deferred failure");
    assert_eq!(
        first.check_device_capture_error().unwrap(),
        0x40,
        "the executor receipt must complete the shared submission while the binding stays unread"
    );

    ep.fail_next.store(false, Ordering::Relaxed);
    for submission in 0..LATER_SUBMISSIONS {
        let (mut sibling, mut sibling_bindings) =
            deferred_validation_bound_fixture_for_provider(Arc::clone(&ep));
        sibling
            .run_with_device_bindings(&[], &mut sibling_bindings)
            .unwrap_or_else(|error| panic!("later submission {submission} failed: {error}"));
        sibling_bindings[1]
            .read_bytes_range(0, 4)
            .unwrap_or_else(|error| panic!("later receipt {submission} failed: {error}"));
        drop(sibling_bindings);
        drop(sibling);
    }

    assert_eq!(
        ep.validation_state.lock().unwrap().owners.len(),
        3,
        "all 96 sibling executor/binding registrations must retire without leaking"
    );
    for observation in 1..=2 {
        let error = first_bindings[1].read_bytes_range(0, 4).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("device validation failed (flags=0x40)"),
            "old receipt observation {observation} was overwritten after {LATER_SUBMISSIONS} \
             later submissions: {error}"
        );
    }

    drop(first_bindings);
    drop(first);
    assert_eq!(
        ep.validation_state.lock().unwrap().owners.len(),
        0,
        "final owner teardown must retire every setup-time validation slot"
    );
    eprintln!(
        "validation-lifetime old_receipt_observations=2 later_submissions={LATER_SUBMISSIONS} \
         leaked_owner_slots=0"
    );
}

#[test]
fn stale_generation_cannot_consume_or_clear_current_submission() {
    let (mut executor, ep, mut bindings) = deferred_validation_bound_fixture();
    executor
        .run_with_device_bindings(&[], &mut bindings)
        .expect("first submission");
    let stale = bindings[1]
        .device_validation_token()
        .expect("first binding token");
    assert_eq!(executor.check_device_capture_error().unwrap(), 0x40);

    ep.fail_next.store(true, Ordering::Relaxed);
    executor
        .run_with_device_bindings(&[], &mut bindings)
        .expect("second submission");
    let current = bindings[1]
        .device_validation_token()
        .expect("second binding token");
    assert_ne!(stale.generation(), current.generation());
    let error = ep
        .consume_device_validation_error(bindings[1].validation_registration(), stale)
        .expect_err("stale generation must fail closed");
    assert!(
        error.to_string().contains("cannot consume active"),
        "stale token must be rejected without touching the active generation: {error}"
    );
    assert_eq!(
        ep.validation_state.lock().unwrap().active,
        Some(nxrt_ep_api::DeviceValidationToken::new(
            executor.validation_registration.as_ref().unwrap().owner(),
            current.generation()
        )),
        "stale consume must not clear or replace the current active submission"
    );
    let current_error = bindings[1].read_bytes_range(0, 4).unwrap_err();
    assert!(
        current_error
            .to_string()
            .contains("device validation failed (flags=0x40)")
    );
}

#[test]
fn panicking_bound_run_consumes_deferred_validation_before_reuse() {
    let (mut executor, ep, mut bindings) = deferred_validation_bound_fixture();
    ep.panic_next.store(true, Ordering::Relaxed);

    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = executor.run_with_device_bindings(&[], &mut bindings);
    }));
    assert!(panic.is_err());
    assert!(
        ep.validation_state.lock().unwrap().active.is_none(),
        "the unwind guard must consume the pending generation"
    );
    assert_eq!(
        ep.validation_latch.load(Ordering::Acquire),
        0,
        "the failing latch must be cleared only after it was observed during unwind"
    );

    ep.fail_next.store(false, Ordering::Relaxed);
    executor
        .run_with_device_bindings(&[], &mut bindings)
        .expect("the executor must remain reusable after panic cleanup");
    bindings[1]
        .read_bytes_range(0, 4)
        .expect("the healthy follow-up run must consume cleanly");
}

#[test]
fn failed_graph_reset_preserves_the_exact_local_installation_token() {
    let (mut executor, ep, _bindings) = deferred_validation_bound_fixture();
    let token =
        nxrt_ep_api::DeviceGraphToken::new(executor.graph_owner, DeviceGraphSlot::Primary, 7);
    executor.cap_mut().device_graph_token = Some(token);
    ep.graph_reset_failure.store(true, Ordering::Relaxed);

    let error = executor.reset_device_graph().unwrap_err();
    assert!(
        error
            .to_string()
            .contains("forced device graph reset failure"),
        "unexpected reset error: {error}"
    );
    assert_eq!(
        executor.cap().device_graph_token,
        Some(token),
        "host state must retain the token until provider reset succeeds"
    );

    ep.graph_reset_failure.store(false, Ordering::Relaxed);
    assert!(executor.reset_device_graph().unwrap());
    assert_eq!(executor.cap().device_graph_token, None);
    assert_eq!(ep.graph_reset_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn device_bound_validation_is_deferred_until_a_partial_host_read() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([2]));
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "DeferredValidation",
        vec![Some(input)],
        vec![output],
    ));
    graph.add_output(output);

    let ep = Arc::new(DeferredValidationEp::new());
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::clone(&ep) as Arc<dyn ExecutionProvider>,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let mut bindings = vec![
        executor
            .allocate_device_binding("input".into(), None, DataType::Float32, vec![2], vec![2])
            .unwrap(),
        executor
            .allocate_device_output_binding("output".into(), DataType::Float32, vec![2], vec![2])
            .unwrap(),
    ];
    bindings[0]
        .write_bytes(
            0,
            &[3.0f32, 7.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();

    let outputs = executor
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();
    assert_eq!(outputs.len(), 1);
    assert!(outputs[0].is_none());
    assert_eq!(ep.synchronized_executions.load(Ordering::Relaxed), 0);
    let error = bindings[1].read_bytes_range(0, 4).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("device validation failed (flags=0x40)"),
        "the partial binding read must surface the deferred validation failure: {error}"
    );
    assert_eq!(ep.synchronized_executions.load(Ordering::Relaxed), 1);
    assert_eq!(ep.resets.load(Ordering::Relaxed), 2);
}

#[test]
fn route_residency_owner_boundary_forces_device_bound_receipt_synchronization() {
    let ep = Arc::new(DeferredValidationEp::new());
    ep.fail_next.store(false, Ordering::Relaxed);
    ep.route_boundary_required.store(true, Ordering::Relaxed);
    let (mut executor, mut bindings) =
        deferred_validation_bound_fixture_for_provider(Arc::clone(&ep));
    let owner = executor.instance_id;

    let outputs = executor
        .run_with_device_bindings(&[], &mut bindings)
        .expect("healthy owner-scoped request");
    assert_eq!(outputs.len(), 1);
    assert!(outputs[0].is_none());
    assert_eq!(ep.sync_calls.load(Ordering::Relaxed), 1);
    assert_eq!(ep.validation_consume_attempts.load(Ordering::Relaxed), 1);
    assert_eq!(ep.route_boundary_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        ep.route_lifecycle_events.lock().unwrap().as_slice(),
        &["sync", "receipt", "boundary"]
    );
    assert_eq!(
        ep.route_boundary_executors.lock().unwrap().as_slice(),
        &[owner]
    );
    assert!(!ep.route_boundary_before_sync.load(Ordering::Relaxed));
    assert!(!ep.route_boundary_before_validation.load(Ordering::Relaxed));

    ep.fail_next.store(true, Ordering::Relaxed);
    let error = executor
        .run_with_device_bindings(&[], &mut bindings)
        .expect_err("failed exact-owner receipt must fail the request");
    assert!(
        error.to_string().contains("device validation failed"),
        "unexpected typed validation failure: {error}"
    );
    assert_eq!(
        ep.route_boundary_calls.load(Ordering::Relaxed),
        1,
        "a failed owner receipt must prevent route-boundary consumption"
    );
}

#[test]
fn route_residency_boundary_rejects_missing_owner_receipt() {
    let ep = Arc::new(DeferredValidationEp::new());
    ep.route_boundary_required.store(true, Ordering::Relaxed);
    let (mut executor, _bindings) = deferred_validation_bound_fixture_for_provider(Arc::clone(&ep));

    let error = executor
        .finish_device_validation_boundary()
        .expect_err("a route boundary without an owner receipt must fail closed");
    assert!(
        error
            .to_string()
            .contains("missing its owner-scoped device-validation receipt"),
        "unexpected missing-receipt error: {error}"
    );
    assert_eq!(
        ep.route_boundary_calls.load(Ordering::Relaxed),
        0,
        "an unscoped/manual boundary cannot run without an owner receipt"
    );
}

#[test]
fn route_residency_boundary_fires_once_per_top_level_run_after_sync() {
    // Slice-7C reachability: the boundary consumer must be driven from the real
    // request lifecycle exactly once per top-level `run`, and only after the
    // request synchronization boundary (`sync`), never per kernel.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([2]));
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "DeferredValidation",
        vec![Some(input)],
        vec![output],
    ));
    graph.add_output(output);

    let ep = Arc::new(DeferredValidationEp::new());
    // The boundary only fires on a clean validation latch, so keep every request
    // healthy (the failing-latch path is covered by the request-local test).
    ep.fail_next.store(false, Ordering::Relaxed);
    ep.route_boundary_required.store(true, Ordering::Relaxed);
    let boundary_calls = Arc::clone(&ep.route_boundary_calls);
    let before_sync = Arc::clone(&ep.route_boundary_before_sync);
    let before_validation = Arc::clone(&ep.route_boundary_before_validation);
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::clone(&ep) as Arc<dyn ExecutionProvider>,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_f32(&[2], &[3.0, 7.0]).unwrap();

    for run in 1..=3 {
        let out = executor.run(&[("input", &input)]).unwrap();
        assert_eq!(out[0].to_vec_f32(), vec![3.0, 7.0]);
        assert_eq!(
            boundary_calls.load(Ordering::Relaxed),
            run,
            "the Slice-7C boundary consumer must fire exactly once per top-level request"
        );
    }
    assert!(
        !before_sync.load(Ordering::Relaxed),
        "the boundary consumer must run only after the request synchronization boundary"
    );
    assert!(
        !before_validation.load(Ordering::Relaxed),
        "the boundary consumer must run only after exact receipt consumption"
    );
    assert!(
        ep.route_boundary_executors
            .lock()
            .unwrap()
            .iter()
            .all(|owner| *owner == executor.instance_id),
        "every boundary must carry the exact executor owner"
    );
}

#[test]
fn route_residency_boundary_skips_nested_control_flow_runs() {
    // One top-level kernel plus one kernel inside a taken `If` branch (a nested
    // `run_scoped_mode`). The Slice-7C boundary lives at the single top-level
    // host boundary, so it must fire exactly once for the whole request and
    // never for the nested subgraph run, even though two kernels execute.
    fn deferred_branch() -> Graph {
        let mut b = Graph::new();
        b.set_opset_import(String::new(), 17);
        // Producer-less "X": a capture bound from the enclosing scope by name.
        let x = b.create_named_value("X", DataType::Float32, static_shape([2]));
        let out = b.create_named_value("branch_out", DataType::Float32, static_shape([2]));
        b.insert_node(Node::new(
            NodeId(0),
            "DeferredValidation",
            vec![Some(x)],
            vec![out],
        ));
        b.add_output(out);
        b
    }

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let cond = graph.create_named_value("cond", DataType::Bool, static_shape([1]));
    graph.add_input(cond);
    let x = graph.create_named_value("X", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    let top_out = graph.create_named_value("top_out", DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "DeferredValidation",
        vec![Some(x)],
        vec![top_out],
    ));
    let y = graph.create_named_value("Y", DataType::Float32, static_shape([2]));
    let if_node = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![y]));
    graph.set_subgraph(if_node, "then_branch", deferred_branch());
    graph.set_subgraph(if_node, "else_branch", deferred_branch());
    graph.add_output(top_out);
    graph.add_output(y);

    let ep = Arc::new(DeferredValidationEp::new());
    ep.fail_next.store(false, Ordering::Relaxed);
    ep.route_boundary_required.store(true, Ordering::Relaxed);
    let boundary_calls = Arc::clone(&ep.route_boundary_calls);
    let executions = Arc::clone(&ep.executions);
    let before_sync = Arc::clone(&ep.route_boundary_before_sync);
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::clone(&ep) as Arc<dyn ExecutionProvider>,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let cond_t = Tensor::from_raw(DataType::Bool, vec![1], &[1u8]).unwrap();
    let x_t = Tensor::from_f32(&[2], &[3.0, 7.0]).unwrap();

    let out = executor.run(&[("cond", &cond_t), ("X", &x_t)]).unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(
        executions.load(Ordering::Relaxed),
        2,
        "one top-level kernel plus one nested branch kernel must both execute"
    );
    assert_eq!(
        boundary_calls.load(Ordering::Relaxed),
        1,
        "the boundary consumer must fire once for the request, never for the nested subgraph run"
    );
    assert!(
        !before_sync.load(Ordering::Relaxed),
        "the boundary consumer must run only after the request synchronization boundary"
    );
}

#[test]
fn device_validation_reset_failure_is_not_ignored_after_a_run() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([1]));
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(0),
        "DeferredValidation",
        vec![Some(input)],
        vec![output],
    ));
    graph.add_output(output);

    let ep = Arc::new(DeferredValidationEp::new());
    ep.fail_next.store(false, Ordering::Relaxed);
    ep.reset_failure_at.store(2, Ordering::Relaxed);
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::clone(&ep) as Arc<dyn ExecutionProvider>,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_f32(&[1], &[5.0]).unwrap();

    let error = executor.run(&[("input", &input)]).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("forced device validation reset failure"),
        "the post-run latch reset error must propagate: {error}"
    );
    assert_eq!(ep.executions.load(Ordering::Relaxed), 1);
    assert_eq!(ep.resets.load(Ordering::Relaxed), 2);
}

#[test]
fn a_late_lazy_gate_initialisation_cannot_revert_a_forced_gate() {
    // Regression test for an intermittent failure of
    // `activation_memory_planner_reports_static_decode_graph_savings` on
    // `Rust coverage (Windows x86_64)`: it forced the planner gate on, and the
    // run that followed published no stats, so the `expect` on them panicked.
    //
    // The third writer is the cause. `globals_lock` serialises the *tests* that
    // force these gates, but `activation_plan_enabled` also writes, from any
    // thread, without the lock - `run.rs` consults it on every executor run, so
    // under the parallel runner a sibling test is a writer too. Its
    // load / read-env / store is not atomic, so with an unconditional `store`
    // its answer could land after a forced value and revert it.
    //
    // Driven through the real gate and the real publish path rather than a
    // copy, so the test cannot pass against a seam that has drifted from the
    // code it stands in for.
    let _globals = phase_profile::globals_lock();

    // The interleaving that failed: a reader entered the initialiser, was
    // descheduled while reading the environment, and published `off` after the
    // force. Both env answers, because the defect is in publishing at all.
    for env_says in [false, true] {
        phase_profile::force_activation_plan_enabled(true);
        assert!(
            phase_profile::publish_env_derived(phase_profile::activation_plan_gate(), env_says),
            "a late initialiser must report the value in force, not its own"
        );
        assert!(
            phase_profile::activation_plan_enabled(),
            "a lazy initialisation that lands after a force (env_says={env_says}) \
             reverted it; the forcing test then runs with the planner off and \
             fails on stats it correctly asked for"
        );
    }

    // Non-vacuity: the initialiser must still publish when nothing is in force,
    // or the assertions above would hold for a `publish` that never stores.
    // On a scratch gate, so an unowned process-global is never left `UNKNOWN`
    // for a concurrent reader to re-derive.
    for env_says in [false, true] {
        let unowned = AtomicU8::new(phase_profile::UNKNOWN);
        assert_eq!(
            phase_profile::publish_env_derived(&unowned, env_says),
            env_says,
            "an uncontended initialiser must report its own env-derived answer"
        );
        let expected = if env_says {
            phase_profile::ON
        } else {
            phase_profile::OFF
        };
        assert_eq!(
            unowned.load(Ordering::Relaxed),
            expected,
            "an uncontended initialiser must publish, or every later reader \
             pays the environment read again"
        );
    }

    // Leave the planner off, as every other test in this file expects.
    phase_profile::force_activation_plan_enabled(false);
}

#[test]
fn phase_profile_gating_and_accumulation() {
    // The process-global gates have no per-test isolation, so every test that
    // writes them takes this lock.
    let _globals = phase_profile::globals_lock();

    // Disabled: a span records nothing and never captures a timestamp.
    phase_profile::force_enabled(false);
    let disabled_phase = "test.phase.disabled";
    let before = phase_profile::snapshot(disabled_phase);
    {
        let _s = phase_span!(disabled_phase);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(
        phase_profile::snapshot(disabled_phase),
        before,
        "a disabled phase span must not accumulate any samples"
    );

    // Enabled: a span accumulates exactly one positive-duration sample.
    phase_profile::force_enabled(true);
    let enabled_phase = "test.phase.enabled";
    let (base_ns, base_count) = phase_profile::snapshot(enabled_phase).unwrap_or((0, 0));
    {
        let _s = phase_span!(enabled_phase);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let (after_ns, after_count) =
        phase_profile::snapshot(enabled_phase).expect("enabled span must record a sample");
    assert_eq!(after_count, base_count + 1, "one span => one sample");
    assert!(
        after_ns > base_ns,
        "an enabled span must accumulate a positive duration"
    );
    assert!(
        phase_profile::snapshot(enabled_phase).is_some(),
        "enabled phase must appear in stats before reset"
    );
    phase_profile::reset();
    // Other tests can repopulate the process-global stats map under the
    // parallel runner, so assert only this test's unique phase was cleared.
    assert!(
        phase_profile::snapshot(enabled_phase).is_none(),
        "reset must clear this test's accumulated phase stats"
    );

    // Turning on phase profiling must **not** turn on the activation-memory
    // planner. The planner re-plans every activation on every run - work the
    // shipped runtime never does - so while `--phase-profile` enabled it the
    // profiler perturbed the run it was measuring, by about 3% on a softmax
    // decode, and reported its own cost back as a phase of that run.
    //
    // The two gates are separate on purpose: `enable_for_process` (what
    // `--phase-profile` calls) drives only the profiler, while the planner
    // reads the environment. Asserted here rather than in a sibling test so
    // the process-global enable flag stays owned by this one test, per the
    // note at the top. Skipped when the environment already asks for planning,
    // because then the separation is not observable.
    let env_requests_planning = ["NXRT_ACTIVATION_MEMORY_PLAN", "NXRT_EXEC_PHASE_PROFILE"]
        .iter()
        .any(|key| std::env::var(key).is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true")));
    if !env_requests_planning {
        phase_profile::force_activation_plan_enabled(false);
        phase_profile::enable_for_process();
        assert!(phase_profile::enabled());
        assert!(
            !phase_profile::activation_plan_enabled(),
            "phase profiling must not drag the activation-memory planner in \
             with it: the planner costs about a third of a small run and would \
             be charged to the run it is supposed to be measuring"
        );
        // The explicit opt-in still works, so the capability is decoupled from
        // phase profiling rather than lost.
        phase_profile::enable_activation_plan_for_process();
        assert!(phase_profile::activation_plan_enabled());
    }

    // Restore the default (disabled) state so other tests stay inert.
    phase_profile::force_enabled(false);
    phase_profile::force_activation_plan_enabled(false);
}

// A produced top-level output is handed to the caller by moving its host
// buffer out of the executor (zero-copy), while a producer-less output (an
// initializer routed straight to a graph output) stays on the copy path so
// its borrowed/shared storage is never freed. Repeated runs must keep
// producing correct bytes even though the produced buffer was moved out and
// its `buffer_shapes` entry cleared (forcing a fresh allocation each run).
#[test]
fn zero_copy_output_move_reallocates_and_preserves_producer_less_output() {
    use nxrt_ir::TensorData;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let a = graph.create_named_value("a", DataType::Float32, static_shape([3]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([3]));
    graph.add_input(a);
    graph.add_input(b);

    // Producer-less graph output: an initializer wired straight to an output.
    let k = graph.create_named_value("k", DataType::Float32, static_shape([3]));
    graph.set_initializer(
        k,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![3],
                [100.0f32, 200.0, 300.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );

    // Produced output: Add(a, b). This is the movable, owned, host output.
    let sum = graph.create_named_value("sum", DataType::Float32, static_shape([3]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![sum],
    ));
    graph.add_output(sum);
    graph.add_output(k);

    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let a_val = Tensor::from_f32(&[3], &[1.0, 2.0, 3.0]).unwrap();
    let b_val = Tensor::from_f32(&[3], &[10.0, 20.0, 30.0]).unwrap();

    // Three runs prove the move-out survives buffer reallocation: run 1 moves
    // `sum`'s buffer out, so runs 2 and 3 must reallocate it from scratch.
    for _ in 0..3 {
        let outputs = executor
            .run(&[("a", &a_val), ("b", &b_val)])
            .expect("run must succeed after a prior output buffer was moved out");
        assert_eq!(outputs[0].to_vec_f32(), vec![11.0, 22.0, 33.0]);
        assert_eq!(
            outputs[1].to_vec_f32(),
            vec![100.0, 200.0, 300.0],
            "producer-less initializer output must stay intact across runs"
        );
        // The produced output was handed off zero-copy: its buffer is gone
        // from the executor. The initializer stays resident (copy path).
        assert!(
            !executor.buffers.contains_key(&sum),
            "produced output buffer must be moved out, not copied"
        );
        assert!(
            executor.buffers.contains_key(&k),
            "producer-less output must not have its buffer stolen"
        );
    }
}

fn inplace_chain_graph(keep_input_output: bool, keep_input_live: bool) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([4]));
    graph.add_input(input);
    let first = graph.create_named_value("first", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Tanh", vec![Some(input)], vec![first]));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    if keep_input_live {
        graph.insert_node(Node::new(
            NodeId(1),
            "Add",
            vec![Some(input), Some(first)],
            vec![output],
        ));
    } else {
        graph.insert_node(Node::new(
            NodeId(1),
            "Tanh",
            vec![Some(first)],
            vec![output],
        ));
    }
    if keep_input_output {
        graph.add_output(input);
        graph.add_output(first);
    }
    graph.add_output(output);
    graph
}

#[test]
fn compute_in_place_chain_is_byte_identical_and_fires() {
    let values = Tensor::from_f32(&[4], &[-2.0, -0.5, 0.5, 2.0]).unwrap();
    let weights = Arc::new(WeightStore::new());
    let ep = auto_detect_cpu_ep().unwrap();
    let mut enabled = crate::session_build::build(
        inplace_chain_graph(false, false),
        Arc::clone(&weights),
        Arc::clone(&ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let enabled_output = enabled.run(&[("input", &values)]).unwrap()[0]
        .as_bytes()
        .to_vec();
    // One alias, not two: the graph input is bound zero-copy (its buffer
    // borrows the caller's `values` tensor), and a borrowed buffer must never
    // be written, so `Tanh` cannot run in place on it. The intermediate value
    // `first` is executor-owned and still aliases. Trading one in-place alias
    // (which saves an allocation the run makes anyway on the next step) for
    // eliminating a full host->EP copy of every graph input is the point of
    // `prepare_run_buffers`.
    assert_eq!(enabled.compute_in_place_alias_count, 1);

    let mut disabled = crate::session_build::build(
        inplace_chain_graph(false, false),
        weights,
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    disabled.compute_in_place_enabled = false;
    let disabled_output = disabled.run(&[("input", &values)]).unwrap()[0]
        .as_bytes()
        .to_vec();
    assert_eq!(disabled.compute_in_place_alias_count, 0);
    assert_eq!(enabled_output, disabled_output);
}

#[test]
fn compute_in_place_refuses_live_and_graph_output_inputs() {
    let values = Tensor::from_f32(&[4], &[-2.0, -0.5, 0.5, 2.0]).unwrap();
    for (keep_input_output, keep_input_live) in [(true, false), (false, true)] {
        let mut executor = crate::session_build::build(
            inplace_chain_graph(keep_input_output, keep_input_live),
            Arc::new(WeightStore::new()),
            auto_detect_cpu_ep().unwrap(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let outputs = executor.run(&[("input", &values)]).unwrap();
        assert_eq!(executor.compute_in_place_alias_count, 0);
        if keep_input_output {
            assert_eq!(outputs[0].as_bytes(), values.as_bytes());
        }
    }
}

#[test]
fn compute_in_place_preserves_owned_initializers_across_runs() {
    use nxrt_ir::TensorData;
    // Empty initializers (0 bytes) and overridable initializers are uploaded
    // into owned EP buffers rather than borrowed read-only slices. An in-place
    // kernel such as `CumSum` must never consume or mutate those initializer
    // buffers on run 1, otherwise run 2 either fails with a missing buffer or
    // reads corrupted weights.
    let ep = auto_detect_cpu_ep().unwrap();
    let axis = Tensor::from_i64(&[], &[0]).unwrap();

    // Case 1: Empty [0] constant initializer + runtime axis, executed twice.
    {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let init = graph.create_named_value("empty_x", DataType::Float32, static_shape([0]));
        graph.set_initializer(
            init,
            WeightRef::Inline(TensorData::from_raw(DataType::Float32, vec![0], Vec::new()).into()),
        );
        let ax = graph.create_named_value("axis", DataType::Int64, static_shape([]));
        graph.add_input(ax);
        let out = graph.create_named_value("y", DataType::Float32, static_shape([0]));
        graph.insert_node(Node::new(
            NodeId(0),
            "CumSum",
            vec![Some(init), Some(ax)],
            vec![out],
        ));
        graph.add_output(out);

        let mut executor = crate::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            Arc::clone(&ep),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        for run in 0..2 {
            let outputs = executor
                .run(&[("axis", &axis)])
                .unwrap_or_else(|e| panic!("empty-initializer CumSum run {run} failed: {e}"));
            assert_eq!(outputs[0].shape, vec![0]);
            assert!(outputs[0].as_bytes().is_empty());
        }
        assert_eq!(executor.compute_in_place_alias_count, 0);
    }

    // Case 2: Non-empty [4] overridable initializer + runtime axis, executed
    // twice without caller override; the second run must see the original data.
    {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let init = graph.create_named_value("x", DataType::Float32, static_shape([4]));
        graph.add_input(init);
        graph.set_initializer(
            init,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    vec![4],
                    [1.0f32, 2.0, 3.0, 4.0]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                )
                .into(),
            ),
        );
        let ax = graph.create_named_value("axis", DataType::Int64, static_shape([]));
        graph.add_input(ax);
        let out = graph.create_named_value("y", DataType::Float32, static_shape([4]));
        graph.insert_node(Node::new(
            NodeId(0),
            "CumSum",
            vec![Some(init), Some(ax)],
            vec![out],
        ));
        graph.add_output(out);

        let mut executor = crate::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            ep,
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let expected: Vec<u8> = [1.0f32, 3.0, 6.0, 10.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        for run in 0..2 {
            let outputs = executor
                .run(&[("axis", &axis)])
                .unwrap_or_else(|e| panic!("overridable-initializer CumSum run {run} failed: {e}"));
            assert_eq!(outputs[0].as_bytes(), expected.as_slice());
        }
        assert_eq!(executor.compute_in_place_alias_count, 0);
    }
}

#[test]
fn compute_in_place_validates_external_output_shape() {
    // A dead internal producer feeding an in-place op (`ScatterElements`) must
    // still run external output binding shape validation instead of bypassing
    // `ensure_output_backings` when the caller supplies a same-byte-count,
    // wrong-shape external binding (`[4]` for a `[2, 2]` graph output).
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let idx = graph.create_named_value("idx", DataType::Int64, static_shape([2, 1]));
    let upd = graph.create_named_value("upd", DataType::Float32, static_shape([2, 1]));
    graph.add_input(x);
    graph.add_input(idx);
    graph.add_input(upd);

    let mid = graph.create_named_value("mid", DataType::Float32, static_shape([2, 2]));
    graph.insert_node(Node::new(NodeId(0), "Tanh", vec![Some(x)], vec![mid]));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([2, 2]));
    graph.insert_node(Node::new(
        NodeId(1),
        "ScatterElements",
        vec![Some(mid), Some(idx), Some(upd)],
        vec![out],
    ));
    graph.add_output(out);

    let mut exec = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let x_val = Tensor::from_f32(&[2, 2], &[0.1, 0.2, 0.3, 0.4]).unwrap();
    let idx_val = Tensor::from_i64(&[2, 1], &[0, 1]).unwrap();
    let upd_val = Tensor::from_f32(&[2, 1], &[9.0, 8.0]).unwrap();
    let mut ext_buf = vec![-1.0f32; 4];
    let ptr = ext_buf.as_mut_ptr().cast::<core::ffi::c_void>();
    let len_bytes = std::mem::size_of_val(ext_buf.as_slice());
    let mut binding = unsafe {
        exec.device_binding_from_external_memory(crate::tensor::ExternalMemorySpec::output(
            "out",
            DataType::Float32,
            vec![4],
            vec![4],
            ptr,
            len_bytes,
        ))
    }
    .unwrap();

    let err = exec
        .run_with_device_bindings(
            &[("x", &x_val), ("idx", &idx_val), ("upd", &upd_val)],
            std::slice::from_mut(&mut binding),
        )
        .unwrap_err();
    drop(binding);
    assert!(
        err.to_string().contains("shape") || err.to_string().contains("[2, 2]"),
        "expected external output shape mismatch error, got: {err}"
    );
    assert_eq!(
        ext_buf,
        vec![-1.0f32; 4],
        "rejected wrong-shape external output binding must not be written"
    );
}

/// An `If` branch body of `branch_out = Identity(h)`, capturing the outer value
/// `h` by name (a producer-less named value bound from the enclosing scope).
fn identity_capture_body() -> Graph {
    let mut body = Graph::new();
    body.set_opset_import(String::new(), 17);
    let captured = body.create_named_value("h", DataType::Float32, static_shape([4]));
    let out = body.create_named_value("branch_out", DataType::Float32, static_shape([4]));
    body.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(captured)],
        vec![out],
    ));
    body.add_output(out);
    body
}

/// `h = Relu(x); t = Tanh(h); y = If(cond){ Identity(h) }`. The intermediate `h`
/// has exactly one *formal* consumer (the in-place-eligible `Tanh`, whose output
/// `t` is dead), but both `If` branches capture `h` by name afterwards. Liveness
/// that ignores control-flow captures would mark `h` dead at `Tanh` and alias its
/// buffer away, so the later capture would read freed memory.
fn inplace_capture_if_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let cond = graph.create_named_value("cond", DataType::Bool, static_shape([1]));
    graph.add_input(cond);
    let h = graph.create_named_value("h", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![h]));
    let t = graph.create_named_value("t", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(1), "Tanh", vec![Some(h)], vec![t]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(2), "If", vec![Some(cond)], vec![y]));
    graph.set_subgraph(NodeId(2), "then_branch", identity_capture_body());
    graph.set_subgraph(NodeId(2), "else_branch", identity_capture_body());
    graph.add_output(y);
    graph
}

#[test]
fn session_child_hook_retains_capture_diagnostic_policy() {
    let mut session = session_build::build_with_policy(
        inplace_capture_if_graph(),
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        false,
        true,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert!(session.log_growing_symbols);

    let inputs = Tensor::from_f32(&[4], &[-2.0, -0.5, 0.5, 2.0]).unwrap();
    for branch in [1, 0, 1] {
        let cond = Tensor::from_raw(DataType::Bool, vec![1], &[branch]).unwrap();
        let outputs = session.run(&[("x", &inputs), ("cond", &cond)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), vec![0.0, 0.0, 0.5, 2.0]);
    }

    let children = &session.subgraph_execs;
    assert_eq!(children.len(), 2);
    for child in children.values() {
        assert_eq!(child.stats().builds, 1);
        assert!(child.compiled[0].exec.log_growing_symbols);
    }
}

/// Regression (issue #85): a value captured by an `If`/`Loop`/`Scan` body must
/// never be aliased away by an earlier in-place op, even though the capture is
/// implicit (by name) and absent from every plan node's formal `inputs`. Asserts
/// the default (enabled) path succeeds, returns `Relu(x)`, and is byte-identical
/// to the fully out-of-place reference path.
#[test]
fn compute_in_place_preserves_control_flow_captures() {
    let values = Tensor::from_f32(&[4], &[-2.0, -0.5, 0.5, 2.0]).unwrap();
    let cond = Tensor::from_raw(DataType::Bool, vec![1], &[1]).unwrap();
    let weights = Arc::new(WeightStore::new());
    let ep = auto_detect_cpu_ep().unwrap();

    let mut enabled = crate::session_build::build(
        inplace_capture_if_graph(),
        Arc::clone(&weights),
        Arc::clone(&ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let enabled_output = enabled.run(&[("x", &values), ("cond", &cond)]).unwrap()[0]
        .as_bytes()
        .to_vec();

    let mut disabled = crate::session_build::build(
        inplace_capture_if_graph(),
        weights,
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    disabled.compute_in_place_enabled = false;
    let disabled_output = disabled.run(&[("x", &values), ("cond", &cond)]).unwrap()[0]
        .as_bytes()
        .to_vec();

    let expected = Tensor::from_f32(&[4], &[0.0, 0.0, 0.5, 2.0]).unwrap();
    assert_eq!(enabled_output, expected.as_bytes());
    assert_eq!(enabled_output, disabled_output);
}

/// A multi-layer, decode-shaped graph over a length-4 activation vector,
/// mixing the two hazards a real transformer decode step combines and that a
/// single-op unit graph cannot exercise together:
///
///   * **residual reuse** — each layer computes `n = Tanh(prev)` then
///     `r = Add(prev, n)`, so `prev` is read *twice* and stays live across the
///     activation; and
///   * **a long-lived carry** (`k = Relu(x)`, a stand-in for a KV/cache value)
///     that is produced first and consumed only at the very end, staying live
///     across every intervening layer.
///
/// A pure activation chain (`t = Tanh(a); u = Tanh(t); ...`) is layered on the
/// tail so compute-in-place *does* fire (each link's input is genuinely dead),
/// while the residual and carry values above must be recognised as still-live
/// and left un-aliased. If liveness ever mis-marks a residual input or the carry
/// as dead and aliases its buffer away — the regression class issue #85 guards —
/// the enabled path reads clobbered memory and diverges from the out-of-place
/// reference, so the byte-identical assertion below fails.
fn decode_shaped_residual_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);

    // Long-lived carry produced first, consumed last (KV/cache stand-in).
    let k = graph.create_named_value("k", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![k]));

    // Three residual layers: `prev` feeds both the activation and the add, so it
    // must stay live across `Tanh` — a naive "dead at its next single use"
    // liveness would wrongly alias it away.
    let mut prev = x;
    let mut nid = 1u32;
    for layer in 0..3 {
        let n = graph.create_named_value(format!("n{layer}"), DataType::Float32, static_shape([4]));
        graph.insert_node(Node::new(NodeId(nid), "Tanh", vec![Some(prev)], vec![n]));
        nid += 1;
        let r = graph.create_named_value(format!("r{layer}"), DataType::Float32, static_shape([4]));
        graph.insert_node(Node::new(
            NodeId(nid),
            "Add",
            vec![Some(prev), Some(n)],
            vec![r],
        ));
        nid += 1;
        prev = r;
    }

    // Merge the carry back in — this is `k`'s only (and therefore last) use.
    let merged = graph.create_named_value("merged", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(nid),
        "Add",
        vec![Some(prev), Some(k)],
        vec![merged],
    ));
    nid += 1;

    // Pure activation tail: each link's input is genuinely dead, so
    // compute-in-place is *expected* to fire here (proving the optimization is
    // active in this graph, not silently disabled).
    let mut cur = merged;
    for tail in 0..3 {
        let out =
            graph.create_named_value(format!("tail{tail}"), DataType::Float32, static_shape([4]));
        graph.insert_node(Node::new(NodeId(nid), "Tanh", vec![Some(cur)], vec![out]));
        nid += 1;
        cur = out;
    }
    graph.add_output(cur);
    graph
}

fn reshaped_activation() -> (Graph, ValueId, ValueId, ValueId) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);

    let owned = graph.create_named_value("owned", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![owned]));

    let shape = int64_initializer(&mut graph, "shape", vec![2], &[2, 2]);
    let view = graph.create_named_value("view", DataType::Float32, static_shape([2, 2]));
    graph.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(owned), Some(shape)],
        vec![view],
    ));

    (graph, owned, shape, view)
}

#[test]
fn compute_in_place_requires_the_last_full_streaming_view() {
    for (streaming, expose_root, sibling, expected) in [
        (true, false, false, 1),
        (false, false, false, 0),
        (true, true, false, 0),
        (true, false, true, 0),
    ] {
        let (mut graph, owned, shape, view) = reshaped_activation();
        if expose_root {
            graph.add_output(owned);
        }
        if sibling {
            let other = graph.create_named_value("other", DataType::Float32, static_shape([2, 2]));
            graph.insert_node(Node::new(
                NodeId(2),
                "Reshape",
                vec![Some(owned), Some(shape)],
                vec![other],
            ));
            graph.add_output(other);
        }
        let out = graph.create_named_value("out", DataType::Float32, static_shape([2, 2]));
        graph.insert_node(Node::new(NodeId(3), "Tanh", vec![Some(view)], vec![out]));
        graph.add_output(out);
        let mut reference = build_main_exec(graph.clone());
        reference.compute_in_place_enabled = false;
        let mut exec = build_main_exec(graph);
        exec.set_release_dead_values(streaming);
        for step in 1..=3 {
            let x = Tensor::from_f32(&[4], &[-1.0, 0.25, 0.5, step as f32]).unwrap();
            let inputs = [("x", &x)];
            let want = reference.run(&inputs).unwrap();
            let got = exec.run(&inputs).unwrap();
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(&want) {
                assert_eq!(a.as_bytes(), b.as_bytes());
            }
            assert_eq!(
                exec.compute_in_place_alias_count,
                step * expected,
                "streaming={streaming} expose_root={expose_root} sibling={sibling}"
            );
            assert!(exec.streaming_view_refcounts.is_empty());
            assert!(exec.streaming_dead_view_roots.is_empty());
        }
    }
}

#[test]
fn compute_in_place_rejects_a_contiguous_prefix_of_a_streaming_root() {
    let (mut graph, _, _, view) = reshaped_activation();
    let start = int64_initializer(&mut graph, "start", vec![1], &[0]);
    let end = int64_initializer(&mut graph, "end", vec![1], &[1]);
    let prefix = graph.create_value(DataType::Float32, static_shape([1, 2]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Slice",
        vec![Some(view), Some(start), Some(end)],
        vec![prefix],
    ));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([1, 2]));
    graph.insert_node(Node::new(NodeId(3), "Tanh", vec![Some(prefix)], vec![out]));
    graph.add_output(out);
    let mut exec = build_main_exec(graph);
    exec.set_release_dead_values(true);
    let x = Tensor::from_f32(&[4], &[-1.0, 0.0, 1.0, 2.0]).unwrap();
    assert_eq!(exec.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [0.0, 0.0]);
    assert_eq!(exec.compute_in_place_alias_count, 0);
}

fn view_shaped_activation_graph() -> Graph {
    let (mut graph, owned, shape, view) = reshaped_activation();
    let live_use = graph.create_named_value("live_use", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Tanh",
        vec![Some(owned)],
        vec![live_use],
    ));

    let live_use_2d =
        graph.create_named_value("live_use_2d", DataType::Float32, static_shape([2, 2]));
    graph.insert_node(Node::new(
        NodeId(3),
        "Reshape",
        vec![Some(live_use), Some(shape)],
        vec![live_use_2d],
    ));

    let merged = graph.create_named_value("merged", DataType::Float32, static_shape([2, 2]));
    graph.insert_node(Node::new(
        NodeId(4),
        "Add",
        vec![Some(view), Some(live_use_2d)],
        vec![merged],
    ));
    graph.add_output(merged);
    graph
}

/// Regression guard for the issue #85 class the reported native/CUDA decode
/// scare pointed at: a still-live value (a residual input or a long-lived
/// KV/cache carry) must never be aliased away by an earlier in-place op on a
/// *real, multi-layer* decode-shaped graph — the shape a single-op unit test
/// cannot reproduce. Asserts the default (enabled) path (a) actually aliases
/// (so the guard is exercised, not vacuously satisfied) and (b) is byte-for-byte
/// identical to the fully out-of-place reference. Weakening the liveness guard
/// so a residual/carry input is aliased away makes the enabled output diverge
/// and this test fail (verified by mutation).
#[test]
fn compute_in_place_multilayer_decode_residual_is_byte_identical_and_fires() {
    let values = Tensor::from_f32(&[4], &[-2.0, -0.5, 0.5, 2.0]).unwrap();
    let weights = Arc::new(WeightStore::new());
    let ep = auto_detect_cpu_ep().unwrap();

    let mut enabled = crate::session_build::build(
        decode_shaped_residual_graph(),
        Arc::clone(&weights),
        Arc::clone(&ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let enabled_output = enabled.run(&[("x", &values)]).unwrap()[0]
        .as_bytes()
        .to_vec();
    assert!(
        enabled.compute_in_place_alias_count >= 3,
        "compute-in-place must fire on the decode-shaped graph's activation tail \
         (expected >= 3 aliases, got {}); a zero count would make this guard vacuous",
        enabled.compute_in_place_alias_count,
    );

    let mut disabled = crate::session_build::build(
        decode_shaped_residual_graph(),
        weights,
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    disabled.compute_in_place_enabled = false;
    let disabled_output = disabled.run(&[("x", &values)]).unwrap()[0]
        .as_bytes()
        .to_vec();
    assert_eq!(disabled.compute_in_place_alias_count, 0);
    assert_eq!(
        enabled_output, disabled_output,
        "compute-in-place aliased a still-live residual/carry value on a multi-layer \
         decode-shaped graph — the exact corruption class issue #85 must prevent",
    );
}

#[test]
fn activation_memory_planner_reports_static_decode_graph_savings() {
    // The planner is off by default, in tests as in production, so a test that
    // needs its stats asks for them explicitly. The guard takes the globals
    // lock (the gate is a process-global atomic) and clears the gate again on
    // drop, including on panic - leaving it set would let a reader test that
    // does not take the lock observe a planner this test switched on.
    let _planner = phase_profile::ActivationPlanForTest::on();

    let values = Tensor::from_f32(&[4], &[-2.0, -0.5, 0.5, 2.0]).unwrap();
    let weights = Arc::new(WeightStore::new());
    let ep = auto_detect_cpu_ep().unwrap();
    let mut exec = crate::session_build::build(
        decode_shaped_residual_graph(),
        weights,
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    assert_eq!(
        exec.activation_memory_plan_stats(),
        None,
        "build-time planning would be view-blind, so it must not publish stats"
    );

    exec.run(&[("x", &values)]).unwrap();
    let run_stats = exec
        .activation_memory_plan_stats()
        .expect("run should refresh activation memory plan stats");
    assert!(run_stats.complete, "run stats were deferred: {run_stats:?}");
    assert!(run_stats.naive_bytes > run_stats.peak_bytes);
    assert!(run_stats.savings_ratio > 0.0);
}

#[test]
fn activation_memory_planner_uses_runtime_view_edges() {
    // The planner is off by default, in tests as in production, so a test that
    // needs its stats asks for them explicitly. The guard takes the globals
    // lock (the gate is a process-global atomic) and clears the gate again on
    // drop, including on panic - leaving it set would let a reader test that
    // does not take the lock observe a planner this test switched on.
    let _planner = phase_profile::ActivationPlanForTest::on();

    let values = Tensor::from_f32(&[4], &[-2.0, -0.5, 0.5, 2.0]).unwrap();
    let weights = Arc::new(WeightStore::new());
    let ep = auto_detect_cpu_ep().unwrap();
    let mut exec = crate::session_build::build(
        view_shaped_activation_graph(),
        weights,
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    assert_eq!(
        exec.activation_memory_plan_stats(),
        None,
        "load-time stats would see an empty ViewMap for this Reshape fixture"
    );

    exec.run(&[("x", &values)]).unwrap();
    let run_stats = exec
        .activation_memory_plan_stats()
        .expect("run should measure after Reshape has reported view outputs");
    assert!(run_stats.complete, "run stats were deferred: {run_stats:?}");
    assert_eq!(run_stats.view_edges, 2);
    assert_eq!(run_stats.assignments, 3);
    assert_eq!(run_stats.naive_bytes, 48);
}

struct CaptureDecliningKernel;

impl Kernel for CaptureDecliningKernel {
    fn execute(
        &self,
        _inputs: &[TensorView],
        _outputs: &mut [TensorMut],
    ) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn capture_support(&self) -> CaptureSupport {
        CaptureSupport::unsupported(
            "requires M==1 decode GEMV without group_indices; got a prefill signature",
        )
    }
}

// Mirrors the bypass kernels Harry flagged (`UnaryMathKernel`, `NotKernel`,
// `BitwiseNotKernel`): returns `CaptureSupport::Supported` unconditionally and
// deliberately does NOT override `configure_shape_facts`, so the kernel
// alone would happily admit a classifier-disqualified growing node into capture.
struct UnconditionalCaptureKernel;

impl Kernel for UnconditionalCaptureKernel {
    fn execute(
        &self,
        _inputs: &[TensorView],
        _outputs: &mut [TensorMut],
    ) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn capture_support(&self) -> CaptureSupport {
        CaptureSupport::Supported
    }
}

#[cfg(test)]
fn capture_admission_graph(nodes: usize, first_is_if: bool, first_grows: bool) -> Graph {
    use nxrt_ir::static_shape;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    for index in 0..nodes {
        let is_if = index == 0 && first_is_if;
        let dims = if index == 0 && first_grows {
            vec![Dim::Symbolic(graph.intern_symbol("growing_extent"))]
        } else {
            static_shape([1])
        };
        let input = graph.create_named_value(
            format!("input_{index}"),
            if is_if {
                DataType::Bool
            } else {
                DataType::Float32
            },
            if is_if {
                static_shape([])
            } else {
                dims.clone()
            },
        );
        let output =
            graph.create_named_value(format!("output_{index}"), DataType::Float32, dims.clone());
        graph.add_input(input);
        graph.add_output(output);
        let node = graph.insert_node(Node::new(
            NodeId(0),
            if is_if { "If" } else { "Identity" },
            vec![Some(input)],
            vec![output],
        ));
        if is_if {
            let captured = graph.create_named_value("branch_input", DataType::Float32, dims);
            graph.add_input(captured);
            for name in ["then_branch", "else_branch"] {
                let mut body = Graph::new();
                let dims = if first_grows {
                    vec![Dim::Symbolic(body.intern_symbol("growing_extent"))]
                } else {
                    static_shape([1])
                };
                let captured =
                    body.create_named_value("branch_input", DataType::Float32, dims.clone());
                let result = body.create_value(DataType::Float32, dims);
                body.insert_node(Node::new(
                    NodeId(0),
                    "Identity",
                    vec![Some(captured)],
                    vec![result],
                ));
                body.add_output(result);
                graph.set_subgraph(node, name, body);
            }
        }
    }
    graph
}

#[cfg(test)]
fn build_capture_admission_fixture(
    first_is_if: bool,
    first_grows: bool,
) -> (Executor, Vec<KernelKey>, FastMap<ValueId, Vec<usize>>) {
    let graph = capture_admission_graph(2, first_is_if, first_grows);
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().expect("CPU EP"),
        None,
        None,
        &Default::default(),
    )
    .expect("representative static graph");
    let mut resolved = executor
        .value_shapes
        .iter()
        .filter_map(|(&value, shape)| {
            shape
                .as_ref()
                .and_then(|shape| as_static_shape(shape))
                .map(|shape| (value, shape))
        })
        .collect::<FastMap<_, _>>();
    if first_grows {
        let output = executor.plan[0].outputs[0];
        let [Dim::Symbolic(growing)] = executor.graph.value(output).shape() else {
            panic!("first capture candidate must retain a growing output axis");
        };
        executor.capture_growing_symbols.insert(*growing);
        for (&value, shape) in &executor.value_shapes {
            if let Some(shape) = shape {
                resolved
                    .entry(value)
                    .or_insert_with(|| vec![1; shape.len()]);
            }
        }
    }
    let keys = executor
        .plan
        .iter()
        .enumerate()
        .map(|(pi, plan)| {
            KernelKey::new(
                plan.node_id.0,
                plan.inputs
                    .iter()
                    .map(|input| {
                        input
                            .map(|value| resolved[&value].clone())
                            .unwrap_or_default()
                    })
                    .collect(),
                executor.kernel_shape_facts[pi],
            )
        })
        .collect::<Vec<_>>();
    (executor, keys, resolved)
}

// Round-7 central capture veto (PR #728): a classifier-DISQUALIFIED node (an
// output shape references a GROWING KV/total-sequence-length symbol) wired to a
// kernel that returns `CaptureSupport::Supported` unconditionally MUST still be
// declined at the real capture-admission chokepoint (`node_capture_reason`). The
// veto is applied BEFORE the kernel's own `capture_support()` is consulted, so no
// bypass kernel can re-admit a disqualified node. Fail-pre (veto absent): the
// node is admitted (`None`) because every structural check passes and the kernel
// says Supported — silent decode corruption. Pass-post: `ClassifierDisqualified`.
#[test]
fn classifier_disqualified_node_is_vetoed_despite_supported_kernel() {
    let (mut executor, keys, resolved) = build_capture_admission_fixture(false, true);

    // The kernel alone would admit capture (unconditional Supported, no flag
    // override) — exactly the bypass path Harry called out.
    executor.cache.entries.insert(
        keys[0].clone(),
        CachedKernel::new(Box::new(UnconditionalCaptureKernel)),
    );

    let decline = executor
        .node_capture_reason(0, &resolved)
        .expect("classifier-disqualified node must be declined for capture");
    assert_eq!(
        decline.seam_reason,
        Some(SeamReason::ClassifierDisqualified),
        "the growing-symbol node must be vetoed centrally, not admitted by the kernel"
    );
}

// Positive companion: a classifier-QUALIFIED (sequence-independent) node with the
// same unconditional-`Supported` kernel is still admitted (`None`). The central
// veto is strictly additive — it only ever declines disqualified nodes and never
// suppresses a legitimately capturable one.
#[test]
fn classifier_qualified_node_with_supported_kernel_is_admitted() {
    let (mut executor, keys, resolved) = build_capture_admission_fixture(false, false);

    // No growing symbol touches this node's edges; the classifier qualifies it.
    executor.cache.entries.insert(
        keys[0].clone(),
        CachedKernel::new(Box::new(UnconditionalCaptureKernel)),
    );

    assert!(
        executor.node_capture_reason(0, &resolved).is_none(),
        "a sequence-independent node with a Supported kernel must remain capture-eligible"
    );
}

// Round-8 veto-precedence fix (PR #728): a host control-flow node (`If`) that
// ALSO references a GROWING symbol is disqualified by the classifier AND
// classified as `HostControlFlowOrSequence` by the EP structural policy. The
// structural HOST seam must WIN so the public capture-segmentation report labels
// it a HOST round trip, not an eager DEVICE seam. Fail-pre (veto placed first, as
// on HEAD 9555b354): `node_capture_reason` returns `ClassifierDisqualified` whose
// `path_kind()` is `EagerDeviceSeam` — a host node mislabeled as a device seam.
// Pass-post (veto reordered after structural): `HostControlFlowOrSequence` whose
// `path_kind()` is `HostSeam`.
#[test]
fn disqualified_control_flow_node_reports_host_seam_not_device_seam() {
    let (mut executor, keys, resolved) = build_capture_admission_fixture(true, true);
    assert!(
        is_control_flow_op(
            &executor.graph.node(executor.plan[0].node_id).op_type,
            executor.graph.node(executor.plan[0].node_id).domain(),
        ),
        "fixture node must be recognized as control flow"
    );

    // Also make it classifier-disqualified: an output shape references a GROWING
    // KV/total-sequence-length symbol, so the veto would ALSO fire on this node.
    assert!(
        !node_capture_seq_independent(
            &executor.graph,
            executor.graph.node(executor.plan[0].node_id),
            &executor.capture_growing_symbols,
        ),
        "the growing-symbol output must make the node classifier-disqualified"
    );

    // A warmed unconditional-`Supported` kernel is present too; it must not matter
    // because structural host classification precedes both the veto and the kernel.
    executor.cache.entries.insert(
        keys[0].clone(),
        CachedKernel::new(Box::new(UnconditionalCaptureKernel)),
    );

    let decline = executor
        .node_capture_reason(0, &resolved)
        .expect("control-flow node must be declined for capture");
    assert_eq!(
        decline.seam_reason,
        Some(SeamReason::HostControlFlowOrSequence),
        "a disqualified control-flow node must report the HOST control-flow seam, \
         not ClassifierDisqualified"
    );
    assert_eq!(
        decline
            .seam_reason
            .expect("seam reason present")
            .path_kind(),
        CapturePathKind::HostSeam,
        "the disqualified control-flow node must land on the HOST seam path, not an \
         eager DEVICE seam"
    );
}

#[test]
fn kernel_capture_reason_propagates_into_structured_report() {
    let mut node = Node::new(NodeId(9), "MatMulNBits", vec![], vec![]);
    node.set_domain("com.microsoft");
    let decline =
        kernel_capture_decline(node.id(), &node, &CaptureDecliningKernel).expect("decline");
    let report = CaptureDeclineReport::one(decline);

    assert_eq!(
        report.entries,
        vec![CaptureDecline {
            node_id: Some(9),
            op_type: "MatMulNBits".to_string(),
            domain: "com.microsoft".to_string(),
            reason: "requires M==1 decode GEMV without group_indices; got a prefill signature"
                .to_string(),
            seam_reason: Some(SeamReason::KernelCaptureUnsupported),
        }]
    );
    assert!(report.to_string().contains("node 9"));
    assert!(
        report
            .to_string()
            .contains("requires M==1 decode GEMV without group_indices")
    );
}

#[test]
fn seam_reasons_map_to_structural_capture_paths() {
    let cases = [
        (
            SeamReason::HostControlFlowOrSequence,
            CapturePathKind::HostSeam,
            "host-seam",
        ),
        (
            SeamReason::UnresolvedOutputShape,
            CapturePathKind::EagerDeviceSeam,
            "eager-device-seam",
        ),
        (
            SeamReason::UnresolvedInputShape,
            CapturePathKind::EagerDeviceSeam,
            "eager-device-seam",
        ),
        (
            SeamReason::KernelNotWarmed,
            CapturePathKind::EagerDeviceSeam,
            "eager-device-seam",
        ),
        (
            SeamReason::KernelCaptureUnsupported,
            CapturePathKind::EagerDeviceSeam,
            "eager-device-seam",
        ),
    ];

    for (reason, expected_kind, expected_label) in cases {
        assert_eq!(reason.path_kind(), expected_kind);
        assert_eq!(reason.label(), expected_label);
    }
    assert_eq!(CapturePathKind::CaptureRegion.label(), "capture-region");
}

#[test]
fn ep_structural_plan_plus_executor_kernel_checks_matches_legacy_declines() {
    fn legacy_node_capture_reason(
        executor: &Executor,
        pi: usize,
        resolved: &FastMap<ValueId, Vec<usize>>,
    ) -> Option<CaptureDecline> {
        let plan = &executor.plan[pi];
        let node = executor.graph.node(plan.node_id);
        if is_control_flow_op(&node.op_type, node.domain())
            || is_sequence_op(&node.op_type, node.domain())
        {
            return Some(CaptureDecline::node(
                plan.node_id,
                node,
                SeamReason::HostControlFlowOrSequence,
                "control-flow and sequence nodes are not device-graph capturable",
            ));
        }
        if plan
            .outputs
            .iter()
            .any(|output| !resolved.contains_key(output))
        {
            return Some(CaptureDecline::node(
                plan.node_id,
                node,
                SeamReason::UnresolvedOutputShape,
                "data-dependent output shape was unresolved before capture",
            ));
        }
        let Some(input_shapes) = plan
            .inputs
            .iter()
            .map(|input| {
                input
                    .map(|value| resolved.get(&value).cloned())
                    .unwrap_or(Some(Vec::new()))
            })
            .collect::<Option<Vec<_>>>()
        else {
            return Some(CaptureDecline::node(
                plan.node_id,
                node,
                SeamReason::UnresolvedInputShape,
                "data-dependent input shape was unresolved before capture",
            ));
        };
        let key = KernelKey::new(
            plan.node_id.0,
            input_shapes,
            executor.kernel_shape_facts[pi],
        );
        let Some(kernel) = executor.cache.entries.get(&key) else {
            return Some(CaptureDecline::node(
                plan.node_id,
                node,
                SeamReason::KernelNotWarmed,
                "kernel has not been warmed for the requested capture shape",
            ));
        };
        kernel_capture_decline(plan.node_id, node, kernel.kernel())
    }

    let graph = capture_admission_graph(6, true, false);
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().expect("CPU EP"),
        None,
        None,
        &Default::default(),
    )
    .expect("representative static graph");
    let mut resolved = executor
        .value_shapes
        .iter()
        .filter_map(|(&value, shape)| {
            shape
                .as_ref()
                .and_then(|shape| as_static_shape(shape))
                .map(|shape| (value, shape))
        })
        .collect::<FastMap<_, _>>();
    let keys = executor
        .plan
        .iter()
        .enumerate()
        .map(|(pi, plan)| {
            KernelKey::new(
                plan.node_id.0,
                plan.inputs
                    .iter()
                    .map(|input| {
                        input
                            .map(|value| resolved[&value].clone())
                            .unwrap_or_default()
                    })
                    .collect(),
                executor.kernel_shape_facts[pi],
            )
        })
        .collect::<Vec<_>>();

    resolved.remove(&executor.plan[0].outputs[0]);
    resolved.remove(&executor.plan[0].inputs[0].expect("present input"));
    resolved.remove(&executor.plan[1].outputs[0]);
    resolved.remove(&executor.plan[1].inputs[0].expect("present input"));
    resolved.remove(&executor.plan[2].inputs[0].expect("present input"));
    executor.cache.entries.remove(&keys[3]);
    executor.cache.entries.insert(
        keys[4].clone(),
        CachedKernel::new(Box::new(CaptureDecliningKernel)),
    );

    let legacy = executor
        .plan
        .iter()
        .enumerate()
        .map(|(pi, _)| legacy_node_capture_reason(&executor, pi, &resolved))
        .collect::<Vec<_>>();
    let refactored = executor
        .plan
        .iter()
        .enumerate()
        .map(|(pi, _)| executor.node_capture_reason(pi, &resolved))
        .collect::<Vec<_>>();

    assert_eq!(refactored, legacy);
    assert_eq!(
        refactored
            .iter()
            .map(|decline| decline.as_ref().and_then(|decline| decline.seam_reason))
            .collect::<Vec<_>>(),
        vec![
            Some(SeamReason::HostControlFlowOrSequence),
            Some(SeamReason::UnresolvedOutputShape),
            Some(SeamReason::UnresolvedInputShape),
            Some(SeamReason::KernelNotWarmed),
            Some(SeamReason::KernelCaptureUnsupported),
            None,
        ]
    );
}

#[test]
fn capture_shapes_seed_unresolved_external_values_without_overwriting_resolved_shapes() {
    let external_value = |shape| ExternalValue {
        backing_source: None,
        dtype: DataType::Float32,
        shape,
        accepts_subshape: false,
        strides: None,
        fixed_stride_shape: None,
        ptr: 0,
        len: 0,
        alignment: 1,
        device: nxrt_ir::DeviceId::cpu(),
    };
    let mut external = ExternalBindings::default();
    external
        .inputs
        .insert(ValueId(0), external_value(vec![1, 2]));
    external
        .outputs
        .insert(ValueId(1), external_value(vec![1, 4, 128, 64]));
    external
        .outputs
        .insert(ValueId(2), external_value(vec![1, 4, 128, 64]));

    let mut resolved: FastMap<_, _> = [(ValueId(0), vec![1, 1])].into_iter().collect();
    external.seed_capture_shapes(&mut resolved);

    assert_eq!(resolved[&ValueId(0)], vec![1, 1]);
    assert_eq!(resolved[&ValueId(1)], vec![1, 4, 128, 64]);
    assert_eq!(resolved[&ValueId(2)], vec![1, 4, 128, 64]);
}

#[test]
fn only_gqa_cache_inputs_use_physical_capacity_as_kernel_geometry() {
    let mut gqa = Node::new(NodeId(0), "GroupQueryAttention", vec![], vec![]);
    gqa.set_domain("com.microsoft");
    let attention = Node::new(NodeId(1), "Attention", vec![], vec![]);

    assert!(kernel_input_uses_physical_capacity(&gqa, 3));
    assert!(kernel_input_uses_physical_capacity(&gqa, 4));
    assert!(!kernel_input_uses_physical_capacity(&gqa, 0));
    assert!(!kernel_input_uses_physical_capacity(&attention, 4));
}

#[test]
fn index_share_binding_and_capture_use_the_same_capacity_contract() {
    for (has_bias, aliases_present, capacity_safe) in [
        (true, true, true),
        (true, false, false),
        (false, true, false),
    ] {
        let mut graph = Graph::new();
        let seq = graph.intern_symbol("state_extent");
        let state_shape = vec![
            Dim::Static(1),
            Dim::Static(1),
            Dim::Symbolic(seq),
            Dim::Static(4),
        ];
        let key = graph.create_named_value("key_state", DataType::Float32, state_shape.clone());
        let value = graph.create_named_value("value_state", DataType::Float32, state_shape.clone());
        let query =
            graph.create_named_value("query", DataType::Float32, static_shape([1, 1, 1, 4]));
        let bias = graph.create_named_value("bias", DataType::Float32, state_shape.clone());
        let mut outputs = vec![graph.create_named_value(
            "attended",
            DataType::Float32,
            static_shape([1, 1, 1, 4]),
        )];
        if aliases_present {
            outputs.extend([
                graph.create_named_value("key_result", DataType::Float32, state_shape.clone()),
                graph.create_named_value("value_result", DataType::Float32, state_shape),
            ]);
        }
        let mut node = Node::new(
            NodeId(0),
            "IndexShare",
            vec![
                Some(query),
                None,
                None,
                Some(key),
                Some(value),
                None,
                has_bias.then_some(bias),
            ],
            outputs,
        );
        node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
        assert_eq!(kernel_input_uses_physical_capacity(&node, 3), capacity_safe);
        assert_eq!(kernel_input_uses_physical_capacity(&node, 4), capacity_safe);
        assert!(!kernel_input_uses_physical_capacity(&node, 6));
        graph.insert_node(node);
        assert_eq!(
            collect_capacity_pinned_kv_symbols(&graph).contains(&seq),
            capacity_safe
        );
    }
}

// C1 (build-time growing-symbol classifier, DENYLIST on BOTH edges): a pointwise
// op is capture-eligible iff NEITHER any input NOR any output references a symbol
// in the GROWING set (`compute_capture_growing_symbols`) — the KV/total-sequence
// length symbols on attention `past`/`present` cache sequence axes. Benign FRESH
// symbols (warm-decode-seeded non-growing extents) are absent from that set, so
// ops carrying only batch/query-seq/fresh dims stay capturable, preserving the
// 154→34 collapse.
//
// This test builds a synthetic decode graph (declared `inputs_embeds`/`logits`
// I/O plus a GQA node minting a growing KV-length symbol) and asserts: an op
// whose dims are batch/query-seq only is capturable, and an op that carries a
// growing KV symbol on its OUTPUT stays eager. The first-hop input alias and the
// harder downstream-consumer alias are covered by their own tests below
// (`growing_symbol_alias_keeps_downstream_consumer_eager`). No model files, no
// per-model hardcoding — growing membership, not dim position.
#[test]
fn growing_symbol_classifier_admits_pinned_and_rejects_growing_and_aliased_ops() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    // Interned symbols. `batch`/`seq` are pinned (never on a KV sequence axis);
    // `seq_kv` GROWS each decode step (KV penultimate).
    let batch = graph.create_symbol(None);
    let seq = graph.create_symbol(None);
    let seq_kv = graph.create_symbol(None);

    // Declared decode I/O: inputs_embeds `[batch, seq, 512]`, logits
    // `[batch, seq, vocab]`.
    let embeds = graph.create_named_value(
        "inputs_embeds",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(512)],
    );
    graph.add_input(embeds);
    // GQA past_key input (index 3): `[batch, kv_heads, seq_kv, head_dim]`.
    let past_key = graph.create_named_value(
        "past_key",
        DataType::Float32,
        vec![sym(batch), st(4), sym(seq_kv), st(64)],
    );
    graph.add_input(past_key);
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(32000)],
    );
    graph.add_output(logits);

    let mut gqa = Node::new(
        NodeId(0),
        "GroupQueryAttention",
        vec![
            Some(embeds),
            Some(embeds),
            Some(embeds),
            Some(past_key),
            Some(past_key),
        ],
        vec![],
    );
    gqa.set_domain("com.microsoft");
    graph.insert_node(gqa);

    let growing = compute_capture_growing_symbols(&graph);
    assert!(
        growing.contains(&seq_kv),
        "the growing KV-length symbol (past_key penultimate) must be collected, got {growing:?}"
    );
    assert!(
        !growing.contains(&batch) && !growing.contains(&seq),
        "batch/query-seq must NOT be growing, got {growing:?}"
    );

    // Positive: a pointwise op whose only symbolic dims are batch/seq (no growing
    // symbol on any edge) is capture-eligible.
    let pinned_out = graph.create_named_value(
        "pinned_pointwise_out",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(512)],
    );
    let pinned_op = Node::new(NodeId(1), "Sigmoid", vec![Some(embeds)], vec![pinned_out]);
    assert!(
        node_capture_seq_independent(&graph, &pinned_op, &growing),
        "an op whose only symbolic dims are batch/seq must be capturable"
    );

    // Negative: a pointwise op whose OUTPUT carries the growing KV-length symbol
    // MUST stay eager (a different buffer extent every decode step).
    let kv_out = graph.create_named_value(
        "kv_pointwise_out",
        DataType::Float32,
        vec![sym(seq_kv), st(128)],
    );
    let kv_op = Node::new(NodeId(2), "Sigmoid", vec![Some(embeds)], vec![kv_out]);
    assert!(
        !node_capture_seq_independent(&graph, &kv_op, &growing),
        "an op whose output carries the growing KV-length symbol must stay eager"
    );
}

// Finding 1 (downstream-consumer alias — the hard case Harry called out).
// Shape inference substitutes the lower-id representative when broadcasting two
// distinct symbols (`context.rs::broadcast_dim`), so a growing KV symbol can be
// unified INTO `batch` on an aliasing op's OUTPUT; a DOWNSTREAM pointwise op then
// copies that shape, and BOTH its edges show only the pinned-looking `batch`.
// Exact per-symbol membership on the raw growing set would wrongly admit that
// consumer (silent decode corruption). `compute_capture_growing_symbols` closes
// the growing set under that same unification, so `batch` is marked growing and
// BOTH the aliasing op AND its downstream consumer stay EAGER. This asserts the
// consumer, not just the first aliasing op — the exact hole the re-review flagged.
#[test]
fn growing_symbol_alias_keeps_downstream_consumer_eager() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    let seq_kv = graph.create_symbol(None);

    let embeds =
        graph.create_named_value("inputs_embeds", DataType::Float32, vec![sym(batch), st(64)]);
    graph.add_input(embeds);
    // GQA mints the growing `seq_kv` on past_key's penultimate axis.
    let past_key = graph.create_named_value(
        "past_key",
        DataType::Float32,
        vec![sym(batch), st(4), sym(seq_kv), st(64)],
    );
    graph.add_input(past_key);
    let logits = graph.create_named_value("logits", DataType::Float32, vec![sym(batch), st(32000)]);
    graph.add_output(logits);
    let mut gqa = Node::new(
        NodeId(0),
        "GroupQueryAttention",
        vec![
            Some(embeds),
            Some(embeds),
            Some(embeds),
            Some(past_key),
            Some(past_key),
        ],
        vec![],
    );
    gqa.set_domain("com.microsoft");
    graph.insert_node(gqa);

    // Aliasing broadcast op: input carries the growing `seq_kv`, the other input
    // carries `batch`; inference unifies them and writes the lower-id
    // representative (`batch`, created first) onto the OUTPUT `aliased_out`.
    let kv_shaped =
        graph.create_named_value("kv_shaped_in", DataType::Float32, vec![sym(seq_kv), st(64)]);
    graph.add_input(kv_shaped);
    let batch_shaped = graph.create_named_value(
        "batch_shaped_in",
        DataType::Float32,
        vec![sym(batch), st(64)],
    );
    graph.add_input(batch_shaped);
    let aliased_out =
        graph.create_named_value("aliased_out", DataType::Float32, vec![sym(batch), st(64)]);
    let aliased_op = Node::new(
        NodeId(1),
        "Add",
        vec![Some(kv_shaped), Some(batch_shaped)],
        vec![aliased_out],
    );
    graph.insert_node(aliased_op.clone());

    // Downstream consumer: reads and re-emits ONLY the representative `batch` on
    // both edges — no raw `seq_kv` anywhere on this op.
    let consumer_out = graph.create_named_value(
        "downstream_consumer_out",
        DataType::Float32,
        vec![sym(batch), st(64)],
    );
    let consumer_op = Node::new(
        NodeId(2),
        "Sigmoid",
        vec![Some(aliased_out)],
        vec![consumer_out],
    );

    // Drive REAL inference: the `Add` broadcast records union(seq_kv, batch) via
    // the single `broadcast_dim` chokepoint, persisting it onto
    // `graph.symbol_unifications` — the authoritative record the closure reads.
    let registry = InferenceRegistry::default_registry();
    let opsets = graph.opset_imports().clone();
    registry
        .infer_graph(&mut graph, &opsets, MergePolicy::Permissive)
        .expect("inference on the alias graph must succeed");

    let growing = compute_capture_growing_symbols(&graph);
    assert!(
        growing.contains(&seq_kv),
        "the growing KV symbol must be collected, got {growing:?}"
    );
    // The broadcast of the growing `seq_kv` against `batch` cannot claim the two
    // are equal, so inference names the result with a fresh extent derived from
    // both. What must hold either way is that whatever symbol lands on the
    // aliasing op's OUTPUT is itself disqualifying — otherwise the downstream
    // consumer, which only ever sees that symbol, would look capture-eligible.
    let alias_rep = match graph.value(aliased_out).shape()[0] {
        Dim::Symbolic(s) => s,
        ref other => panic!("expected a symbolic aliased extent, got {other:?}"),
    };
    assert!(
        growing.contains(&alias_rep),
        "the extent a growing symbol broadcast into must be in the CLOSED growing set, \
         got {growing:?} for {alias_rep:?}"
    );
    assert!(
        !node_capture_seq_independent(&graph, &aliased_op, &growing),
        "the first-hop aliasing op must stay eager"
    );
    assert!(
        !node_capture_seq_independent(&graph, &consumer_op, &growing),
        "the DOWNSTREAM consumer whose edges show only the representative must ALSO stay eager \
         (this fails on an un-closed exact-membership denylist)"
    );
}

// Finding 1, NON-elementwise aliasing (the escape Harry reproduced). Shape
// inference substitutes the lower-id representative for two distinct symbols not
// only in elementwise `broadcast`, but wherever any handler broadcasts — here a
// `MatMul` batch-dim broadcast (`linalg.rs::matmul_shape` → `ctx.broadcast`):
// `[seq_kv, M, K] @ [batch, K, N] -> [batch, M, N]` ERASES the growing `seq_kv`
// batch symbol into the pinned-looking `batch`. A downstream pointwise op then
// copies `[batch, M, N]` onto both edges. An elementwise-only closure (the prior
// revision) does NOT union MatMul batch dims, so it wrongly admitted that
// consumer — silent decode corruption. The authoritative
// `Graph::symbol_unifications` record (populated at the single `broadcast_dim`
// chokepoint that MatMul also funnels through) closes the growing set over
// `union(seq_kv, batch)`, so `batch` is marked growing and the consumer stays
// EAGER — with zero per-op enumeration in the executor. This drives REAL
// inference so the record→close path is exercised end to end; it FAILS on
// HEAD 817eee53 (elementwise-only closure ignores the MatMul alias).
#[test]
fn matmul_batch_alias_keeps_downstream_consumer_eager() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    // `batch` is created first, so its id is lower and it becomes the surviving
    // representative — the case where the growing symbol is genuinely erased.
    let batch = graph.create_symbol(None);
    let seq_kv = graph.create_symbol(None);

    // Declared `past_key` KV boundary mints the growing `seq_kv` (source-2 scan).
    let past_key = graph.create_named_value(
        "past_key",
        DataType::Float32,
        vec![sym(batch), st(4), sym(seq_kv), st(64)],
    );
    graph.add_input(past_key);

    // MatMul batch-dim broadcast: lhs batch axis = growing `seq_kv`, rhs batch
    // axis = `batch`; the contraction (last two) axes are static and match.
    let lhs = graph.create_named_value("qk", DataType::Float32, vec![sym(seq_kv), st(8), st(16)]);
    graph.add_input(lhs);
    let rhs = graph.create_named_value("w", DataType::Float32, vec![sym(batch), st(16), st(32)]);
    graph.add_input(rhs);
    let matmul_out = graph.create_named_value(
        "matmul_out",
        DataType::Float32,
        vec![sym(batch), st(8), st(32)],
    );
    let matmul = Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(lhs), Some(rhs)],
        vec![matmul_out],
    );
    graph.insert_node(matmul);

    // Downstream consumer sees ONLY the representative `batch` on both edges.
    let consumer_out = graph.create_named_value(
        "matmul_consumer_out",
        DataType::Float32,
        vec![sym(batch), st(8), st(32)],
    );
    let consumer = Node::new(
        NodeId(1),
        "Sigmoid",
        vec![Some(matmul_out)],
        vec![consumer_out],
    );
    graph.insert_node(consumer.clone());
    graph.add_output(consumer_out);

    // Real inference records union(seq_kv, batch) at the MatMul batch broadcast.
    let registry = InferenceRegistry::default_registry();
    let opsets = graph.opset_imports().clone();
    registry
        .infer_graph(&mut graph, &opsets, MergePolicy::Permissive)
        .expect("inference on the MatMul-alias graph must succeed");

    let growing = compute_capture_growing_symbols(&graph);
    assert!(
        growing.contains(&seq_kv),
        "the growing KV symbol must be collected, got {growing:?}"
    );
    let matmul_rep = match graph.value(matmul_out).shape()[0] {
        Dim::Symbolic(s) => s,
        ref other => panic!("expected a symbolic MatMul batch extent, got {other:?}"),
    };
    assert!(
        growing.contains(&matmul_rep),
        "the extent a MatMul batch-dim broadcast folded the growing `seq_kv` into must be in the \
         CLOSED growing set — this FAILS on an elementwise-only closure, got {growing:?} for \
         {matmul_rep:?}"
    );
    assert!(
        !node_capture_seq_independent(&graph, &consumer, &growing),
        "the downstream consumer whose edges show only the MatMul-aliased representative must \
         stay EAGER"
    );
}

// Round-4 escape (Harry): a DERIVED-symbol lineage loss. `Reshape([seq_kv,8],
// [-1])` forms the derived expression `seq_kv*8`; `SymbolInterner::lower` interns
// that non-bare expression to a BRAND-NEW fresh `SymbolId` and (pre-fix) records
// NOTHING, so `symbol_unifications` carries no edge `seq_kv -> fresh`. A
// downstream `Sigmoid` carrying only the fresh symbol was wrongly classified
// capture-safe -> silent decode corruption. The fix records a derivation edge
// `fresh -> seq_kv` at the `lower` chokepoint and closes the disqualifying set
// over derivation edges, so the fresh symbol is disqualifying and the `Sigmoid`
// stays EAGER. This drives REAL inference so the `lower`->record->close path is
// exercised end to end; it FAILS on HEAD 571ea0d9 (no derivation provenance).
#[test]
fn reshape_derived_growing_symbol_keeps_downstream_consumer_eager() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    let seq_kv = graph.create_symbol(None);

    // Declared `past_key` KV boundary mints the growing `seq_kv` (source-2 scan).
    let past_key = graph.create_named_value(
        "past_key",
        DataType::Float32,
        vec![sym(batch), st(4), sym(seq_kv), st(64)],
    );
    graph.add_input(past_key);

    // A `[seq_kv, 8]` tensor carrying the growing symbol.
    let kv2d = graph.create_named_value("kv2d", DataType::Float32, vec![sym(seq_kv), st(8)]);
    graph.add_input(kv2d);

    // Reshape target `[-1]` as an int64 initializer -> shape-data source. The
    // derived output dim is `seq_kv*8`, which `lower` interns to a fresh symbol.
    let target = graph.create_named_value("reshape_target", DataType::Int64, vec![st(1)]);
    {
        use nxrt_ir::{TensorData, WeightRef};
        graph.set_initializer(
            target,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], (-1i64).to_le_bytes().to_vec())
                    .into(),
            ),
        );
    }
    let reshaped = graph.create_named_value("reshaped", DataType::Float32, Shape::new());
    let reshape = Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(kv2d), Some(target)],
        vec![reshaped],
    );
    graph.insert_node(reshape);

    // Downstream consumer sees only the derived (fresh) symbol on both edges.
    let sig_out = graph.create_named_value("reshape_sig_out", DataType::Float32, Shape::new());
    let consumer = Node::new(NodeId(1), "Sigmoid", vec![Some(reshaped)], vec![sig_out]);
    graph.insert_node(consumer.clone());
    graph.add_output(sig_out);

    let registry = InferenceRegistry::default_registry();
    let opsets = graph.opset_imports().clone();
    registry
        .infer_graph(&mut graph, &opsets, MergePolicy::Permissive)
        .expect("inference on the reshape-derived graph must succeed");

    let growing = compute_capture_growing_symbols(&graph);
    assert!(
        growing.contains(&seq_kv),
        "the growing KV symbol must be collected, got {growing:?}"
    );
    // The reshape output's fresh derived symbol must be in the CLOSED set (it
    // depends on the growing `seq_kv` via the recorded derivation edge).
    let reshaped_dim = graph
        .try_value(reshaped)
        .and_then(|v| v.shape().first().copied());
    let Some(Dim::Symbolic(derived)) = reshaped_dim else {
        panic!("reshape output must be a derived symbolic dim, got {reshaped_dim:?}");
    };
    assert!(
        growing.contains(&derived),
        "the fresh symbol `seq_kv*8` derived from a growing symbol must be in the CLOSED \
         disqualifying set (this FAILS on HEAD 571ea0d9 — no derivation provenance), got {growing:?}"
    );
    assert!(
        !node_capture_seq_independent(&graph, &consumer, &growing),
        "the downstream consumer of a growing-derived reshape output must stay EAGER"
    );
}

// Same round-4 escape via `Flatten` (`transform.rs::flatten`), whose collapsed
// axes form the derived product `prod(dims[axis..])`. `Flatten` of `[seq_kv, 8]`
// at axis=1 keeps outer `seq_kv`, but at axis=0 forms `1 x (seq_kv*8)`; here we
// flatten `[batch, seq_kv, 8]` at axis=1 so the trailing dim is the derived
// `seq_kv*8`. Its fresh symbol must be disqualifying and the consumer EAGER.
#[test]
fn flatten_derived_growing_symbol_keeps_downstream_consumer_eager() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    let seq_kv = graph.create_symbol(None);

    let past_key = graph.create_named_value(
        "past_key",
        DataType::Float32,
        vec![sym(batch), st(4), sym(seq_kv), st(64)],
    );
    graph.add_input(past_key);

    let kv3d = graph.create_named_value(
        "kv3d",
        DataType::Float32,
        vec![sym(batch), sym(seq_kv), st(8)],
    );
    graph.add_input(kv3d);

    // Flatten at axis=1 -> `[batch, seq_kv*8]`; the trailing dim is derived.
    let flat = graph.create_named_value("flat", DataType::Float32, Shape::new());
    let mut flatten = Node::new(NodeId(0), "Flatten", vec![Some(kv3d)], vec![flat]);
    flatten.attributes.insert("axis".into(), Attribute::Int(1));
    graph.insert_node(flatten);

    let sig_out = graph.create_named_value("flatten_sig_out", DataType::Float32, Shape::new());
    let consumer = Node::new(NodeId(1), "Sigmoid", vec![Some(flat)], vec![sig_out]);
    graph.insert_node(consumer.clone());
    graph.add_output(sig_out);

    let registry = InferenceRegistry::default_registry();
    let opsets = graph.opset_imports().clone();
    registry
        .infer_graph(&mut graph, &opsets, MergePolicy::Permissive)
        .expect("inference on the flatten-derived graph must succeed");

    let growing = compute_capture_growing_symbols(&graph);
    let flat_dim = graph
        .try_value(flat)
        .and_then(|v| v.shape().get(1).copied());
    let Some(Dim::Symbolic(derived)) = flat_dim else {
        panic!("flatten trailing dim must be a derived symbolic dim, got {flat_dim:?}");
    };
    assert!(
        growing.contains(&derived),
        "the fresh symbol `seq_kv*8` derived by Flatten from a growing symbol must be in the \
         CLOSED disqualifying set (FAILS on HEAD 571ea0d9), got {growing:?}"
    );
    assert!(
        !node_capture_seq_independent(&graph, &consumer, &growing),
        "the downstream consumer of a growing-derived flatten output must stay EAGER"
    );
}

// FAIL-SAFE (Step 2), part 1 — provenance RECOVERS a pinned-derived fresh
// symbol. `Reshape([batch, 8], [-1])` derives `batch*8`, interned to a fresh
// symbol whose recorded provenance traces ONLY to the pinned root `batch`. The
// fail-safe classifier therefore does NOT disqualify it, so the consumer stays
// CAPTURABLE — this is precisely why the fail-safe (with the Step-1 provenance
// record) does not regress into the naive pinned-allowlist's segment collapse:
// a fresh symbol built purely from pinned sources is provably pinned.
#[test]
fn failsafe_pinned_derived_fresh_symbol_stays_capturable() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);

    let pinned_2d =
        graph.create_named_value("pinned_2d", DataType::Float32, vec![sym(batch), st(8)]);
    graph.add_input(pinned_2d);

    let target = graph.create_named_value("reshape_target", DataType::Int64, vec![st(1)]);
    {
        use nxrt_ir::{TensorData, WeightRef};
        graph.set_initializer(
            target,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], (-1i64).to_le_bytes().to_vec())
                    .into(),
            ),
        );
    }
    let reshaped = graph.create_named_value("reshaped", DataType::Float32, Shape::new());
    let reshape = Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(pinned_2d), Some(target)],
        vec![reshaped],
    );
    graph.insert_node(reshape);

    let sig_out = graph.create_named_value("sig_out", DataType::Float32, Shape::new());
    let consumer = Node::new(NodeId(1), "Sigmoid", vec![Some(reshaped)], vec![sig_out]);
    graph.insert_node(consumer.clone());
    graph.add_output(sig_out);

    let registry = InferenceRegistry::default_registry();
    let opsets = graph.opset_imports().clone();
    registry
        .infer_graph(&mut graph, &opsets, MergePolicy::Permissive)
        .expect("inference must succeed");

    let derived = match graph
        .try_value(reshaped)
        .and_then(|v| v.shape().first().copied())
    {
        Some(Dim::Symbolic(s)) => s,
        other => panic!("reshape output must be a derived symbolic dim, got {other:?}"),
    };

    let not_pinned = compute_not_pinned_symbols(&graph);
    assert!(
        !not_pinned.contains(&derived),
        "a fresh symbol derived only from the pinned root `batch` must NOT be disqualifying \
         under the fail-safe classifier, got {not_pinned:?}"
    );
    assert!(
        node_capture_seq_independent(&graph, &consumer, &not_pinned),
        "a consumer of a pinned-derived reshape output must stay CAPTURABLE under fail-safe"
    );
}

// FAIL-SAFE (Step 2), part 2 — the structural win. An inference-minted symbol
// with NO recorded provenance (here a permissive-broadcast degrade of two
// unequal static extents `[batch,4] (+) [batch,5]`, standing in for any
// data-dependent `NonZero`/`Range`/`Slice` fresh dim) is UNTRACEABLE. The
// DENYLIST admits it (not proven growing ⇒ capturable) — the latent
// silent-corruption hole. The FAIL-SAFE classifier disqualifies it (unknown ⇒
// eager ⇒ safe), structurally eliminating the whole "unrecorded lineage site"
// bug class without a per-site whack-a-mole fix.
#[test]
fn failsafe_untraceable_minted_symbol_is_eager_but_denylist_admits_it() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);

    let a = graph.create_named_value("a", DataType::Float32, vec![sym(batch), st(4)]);
    let b = graph.create_named_value("b", DataType::Float32, vec![sym(batch), st(5)]);
    graph.add_input(a);
    graph.add_input(b);
    // Permissive broadcast of unequal, non-1 static extents mints an honest
    // "unknown" fresh symbol with no provenance (context.rs `broadcast_dim`).
    let added = graph.create_named_value("added", DataType::Float32, Shape::new());
    let add = Node::new(NodeId(0), "Add", vec![Some(a), Some(b)], vec![added]);
    graph.insert_node(add);

    let sig_out = graph.create_named_value("sig_out", DataType::Float32, Shape::new());
    let consumer = Node::new(NodeId(1), "Sigmoid", vec![Some(added)], vec![sig_out]);
    graph.insert_node(consumer.clone());
    graph.add_output(sig_out);

    let registry = InferenceRegistry::default_registry();
    let opsets = graph.opset_imports().clone();
    registry
        .infer_graph(&mut graph, &opsets, MergePolicy::Permissive)
        .expect("inference must succeed");

    let unknown = match graph
        .try_value(added)
        .and_then(|v| v.shape().get(1).copied())
    {
        Some(Dim::Symbolic(s)) => s,
        other => panic!("Add output last dim must be an unknown minted symbol, got {other:?}"),
    };
    assert!(
        unknown.0
            >= graph
                .inference_symbol_floor
                .expect("inference sets the floor"),
        "the degrade symbol must be inference-minted (id above the floor)"
    );

    // DENYLIST: not growing, no provenance ⇒ capturable (the latent hole).
    let denylist = compute_capture_growing_symbols(&graph);
    assert!(
        !denylist.contains(&unknown),
        "the denylist does not disqualify an untraceable minted symbol, got {denylist:?}"
    );
    assert!(
        node_capture_seq_independent(&graph, &consumer, &denylist),
        "under the denylist the consumer of an untraceable symbol is (unsafely) capturable"
    );

    // FAIL-SAFE: untraceable minted symbol ⇒ disqualifying ⇒ consumer EAGER.
    let not_pinned = compute_not_pinned_symbols(&graph);
    assert!(
        not_pinned.contains(&unknown),
        "the fail-safe classifier must disqualify an untraceable minted symbol, got {not_pinned:?}"
    );
    assert!(
        !node_capture_seq_independent(&graph, &consumer, &not_pinned),
        "under fail-safe the consumer of an untraceable symbol must stay EAGER"
    );
}

// Finding 2 (coverage of CompressedSparseAttention): CSA mints a growing
// cache-record symbol from `total_sequence_length` on `outputs[1]`/`[3]`
// (`[query[0], records, width]`). The `attention_kv_cache_slots` CSA entry
// collects that symbol as GROWING, so any pointwise op consuming a CSA cache
// tensor stays EAGER on the denylist — closing the finding-2 gap that the old
// 3-op collector left open.
#[test]
fn csa_cache_record_symbol_keeps_consuming_ops_eager() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    let seq = graph.create_symbol(None);
    let records = graph.create_symbol(None); // total_sequence_length-derived

    let embeds = graph.create_named_value(
        "inputs_embeds",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(512)],
    );
    graph.add_input(embeds);
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(32000)],
    );
    graph.add_output(logits);

    // CSA output[1] cache record: `[query[0], records, width]`, penultimate =
    // records (the growing total-sequence-length-derived axis).
    let attn_out = graph.create_named_value(
        "csa_attn",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(512)],
    );
    let cache_out = graph.create_named_value(
        "csa_cache",
        DataType::Float32,
        vec![sym(batch), sym(records), st(64)],
    );
    let mut csa = Node::new(
        NodeId(0),
        "CompressedSparseAttention",
        vec![Some(embeds)],
        vec![attn_out, cache_out],
    );
    csa.set_domain("pkg.nxrt._private");
    graph.insert_node(csa);

    let growing = compute_capture_growing_symbols(&graph);
    assert!(
        growing.contains(&records),
        "the CSA total_sequence_length-derived cache-record symbol must be GROWING, got {growing:?}"
    );

    // A pointwise op consuming the CSA cache tensor stays eager.
    let cache_pointwise = graph.create_named_value(
        "csa_cache_pointwise",
        DataType::Float32,
        vec![sym(batch), sym(records), st(64)],
    );
    let cache_op = Node::new(
        NodeId(1),
        "Relu",
        vec![Some(cache_out)],
        vec![cache_pointwise],
    );
    assert!(
        !node_capture_seq_independent(&graph, &cache_op, &growing),
        "an op consuming a CSA cache-record tensor must stay eager"
    );
}

// Finding 2 (CSA ratio-4 output 5 `selections`): the dynamic ratio-4 variant
// mints a fresh, growing `selections` symbol on the LAST axis of output 5
// (`[query[0], index_heads, query_seq, selections]`,
// custom_ops.rs::compressed_sparse_attention). The penultimate scan that covers
// outputs 1/3 would miss it, so `KvCacheSlots::last_axis_outputs` collects the
// trailing axis of output 5. A pointwise op consuming that `selections`-shaped
// value must therefore stay EAGER.
#[test]
fn csa_output5_selections_symbol_keeps_consuming_ops_eager() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    let seq = graph.create_symbol(None);
    let records = graph.create_symbol(None); // total_sequence_length-derived
    let selections = graph.create_symbol(None); // output-5 last axis (fresh, growing)

    let embeds = graph.create_named_value(
        "inputs_embeds",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(512)],
    );
    graph.add_input(embeds);
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(32000)],
    );
    graph.add_output(logits);

    // Six ratio-4 outputs. Output 0 = attention; outputs 1/3 = cache records
    // (penultimate `records`); outputs 2/4 = static compressor tensors; output 5
    // = `[query[0], index_heads, query_seq, selections]` (selections on LAST
    // axis). Only `records` and `selections` are growing.
    let out0 = graph.create_named_value(
        "csa_attn",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(512)],
    );
    let out1 = graph.create_named_value(
        "csa_cache",
        DataType::Float32,
        vec![sym(batch), sym(records), st(64)],
    );
    let out2 = graph.create_named_value(
        "csa_comp",
        DataType::Float32,
        vec![sym(batch), st(8), st(2), st(128)],
    );
    let out3 = graph.create_named_value(
        "csa_index",
        DataType::Uint8,
        vec![sym(batch), sym(records), st(8)],
    );
    let out4 = graph.create_named_value(
        "csa_index_comp",
        DataType::Float32,
        vec![sym(batch), st(8), st(2), st(64)],
    );
    let out5 = graph.create_named_value(
        "csa_selections",
        DataType::Int32,
        vec![sym(batch), st(8), sym(seq), sym(selections)],
    );
    let mut csa = Node::new(
        NodeId(0),
        "CompressedSparseAttention",
        vec![Some(embeds)],
        vec![out0, out1, out2, out3, out4, out5],
    );
    csa.set_domain("pkg.nxrt._private");
    graph.insert_node(csa);

    let growing = compute_capture_growing_symbols(&graph);
    assert!(
        growing.contains(&selections),
        "the CSA output-5 last-axis `selections` symbol must be GROWING, got {growing:?}"
    );
    assert!(
        growing.contains(&records),
        "the CSA output-1/3 penultimate `records` symbol must be GROWING, got {growing:?}"
    );

    // A pointwise op consuming the CSA `selections`-shaped output stays eager.
    let sel_pointwise = graph.create_named_value(
        "csa_selections_pointwise",
        DataType::Int32,
        vec![sym(batch), st(8), sym(seq), sym(selections)],
    );
    let sel_op = Node::new(NodeId(1), "Sign", vec![Some(out5)], vec![sel_pointwise]);
    assert!(
        !node_capture_seq_independent(&graph, &sel_op, &growing),
        "an op consuming the CSA output-5 `selections` axis must stay eager"
    );
}

// Finding 2 (generic declared-KV-I/O coverage): even without any recognized
// attention op, a model that declares a `present…` rank-4 KV output boundary
// tensor (`[batch, kv_heads, present_seq, head_dim]`) has its growing sequence
// symbol collected by the generic scan, so a pointwise op sized by it stays
// eager. This is what makes finding-2 robust against unrecognized attention
// variants without minting a per-op entry.
#[test]
fn generic_declared_present_kv_output_is_collected_as_growing() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    let present_seq = graph.create_symbol(None);

    // Declared `present.0.key` KV output with a rank-4 layout and a symbolic
    // penultimate (sequence) axis — the ONNX GenAI KV-cache contract.
    let present_key = graph.create_named_value(
        "present.0.key",
        DataType::Float32,
        vec![sym(batch), st(4), sym(present_seq), st(64)],
    );
    graph.add_output(present_key);

    let growing = compute_capture_growing_symbols(&graph);
    assert!(
        growing.contains(&present_seq),
        "a declared present.* rank-4 KV output's sequence symbol must be GROWING, got {growing:?}"
    );

    let out = graph.create_named_value(
        "kv_sized_out",
        DataType::Float32,
        vec![sym(batch), sym(present_seq), st(64)],
    );
    let op = Node::new(NodeId(0), "Sigmoid", vec![Some(present_key)], vec![out]);
    assert!(
        !node_capture_seq_independent(&graph, &op, &growing),
        "an op sized by a declared present.* KV sequence symbol must stay eager"
    );
}

#[test]
fn explicitly_varying_extent_guards_opaque_ports_without_legacy_names() {
    let mut graph = Graph::new();
    let width = graph.intern_symbol("width");
    let input = graph.create_named_value(
        "state_buffer",
        DataType::Float32,
        vec![Dim::Static(2), Dim::Symbolic(width)],
    );
    graph.add_input(input);
    let output = graph.create_named_value(
        "result",
        DataType::Float32,
        vec![Dim::Static(2), Dim::Symbolic(width)],
    );
    let reader = Node::new(NodeId(0), "Identity", vec![Some(input)], vec![output]);
    let before = compute_capture_growing_symbols(&graph);
    assert!(node_capture_seq_independent(&graph, &reader, &before));

    graph.declare_varying_boundary_extent("state_buffer", 1);
    let after = compute_capture_growing_symbols(&graph);
    assert!(after.contains(&width));
    assert!(!node_capture_seq_independent(&graph, &reader, &after));
    assert!(
        !compute_capture_growing_symbols_excluding(&graph, &HashSet::from([width]))
            .contains(&width)
    );
}

#[test]
fn varying_output_extent_disqualifies_its_final_derived_symbol() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    let width = graph.intern_symbol("width");
    let input = graph.create_named_value(
        "state_buffer",
        DataType::Float32,
        vec![Dim::Static(2), Dim::Symbolic(width), Dim::Static(3)],
    );
    let output = graph.create_named_value("result", DataType::Float32, Shape::new());
    graph.value_mut(output).clear_shape();
    graph.add_input(input);
    graph.add_output(output);
    let flatten = graph.insert_node(Node::new(
        NodeId(0),
        "Flatten",
        vec![Some(input)],
        vec![output],
    ));
    let infer = |graph: &mut Graph| {
        let opsets = graph.opset_imports().clone();
        InferenceRegistry::default_registry()
            .infer_graph(graph, &opsets, MergePolicy::Permissive)
            .unwrap();
        let [Dim::Static(2), Dim::Symbolic(derived)] = graph.value(output).shape() else {
            panic!("Flatten must infer [2, width * 3]");
        };
        *derived
    };
    let original = infer(&mut graph);
    graph.declare_varying_boundary_extent("result", 1);
    let mut prepared = graph.clone();
    let current = infer(&mut prepared);
    assert_ne!(original, current, "re-inference must replace the symbol");

    let growing = compute_capture_growing_symbols(&prepared);
    assert_eq!(growing, HashSet::from([current]));
    assert!(!node_capture_seq_independent(
        &prepared,
        prepared.node(flatten),
        &growing
    ));
}

#[test]
fn logical_boundary_append_marks_its_axis_without_cache_names_or_rank_four() {
    for (legacy_names, appended_extent) in [(false, 1), (false, 0), (true, 1), (true, 0)] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let channels = graph.intern_symbol("channels");
        let old_extent = graph.intern_symbol("old_extent");
        let new_extent = graph.intern_symbol("new_extent");
        let shape = |tail| {
            if legacy_names {
                vec![
                    Dim::Static(1),
                    Dim::Static(1),
                    Dim::Symbolic(channels),
                    tail,
                ]
            } else {
                vec![Dim::Symbolic(channels), tail]
            }
        };
        let input = graph.create_named_value(
            if legacy_names { "past.0.key" } else { "buffer" },
            DataType::Float32,
            shape(Dim::Symbolic(old_extent)),
        );
        let append = graph.create_named_value(
            "frame",
            DataType::Float32,
            shape(Dim::Static(appended_extent)),
        );
        let output = graph.create_named_value(
            if legacy_names {
                "present.0.key"
            } else {
                "updated"
            },
            DataType::Float32,
            shape(Dim::Symbolic(new_extent)),
        );
        graph.add_input(input);
        graph.add_input(append);
        graph.add_output(output);
        let mut concat = Node::new(
            NodeId(0),
            "Concat",
            vec![Some(input), Some(append)],
            vec![output],
        );
        concat.attributes.insert("axis".into(), Attribute::Int(-1));
        graph.insert_node(concat);

        let growing = compute_capture_growing_symbols(&graph);
        assert_eq!(growing.contains(&old_extent), appended_extent != 0);
        assert_eq!(growing.contains(&new_extent), appended_extent != 0);
        assert!(!growing.contains(&channels));
    }
}

#[test]
fn fixed_offset_append_is_not_treated_as_opaque_named_growth() {
    let mut graph = Graph::new();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let capacity = graph.intern_symbol("capacity");
    let shape = vec![
        Dim::Static(1),
        Dim::Static(1),
        Dim::Symbolic(capacity),
        Dim::Static(4),
    ];
    let input = graph.create_named_value("past.0.key", DataType::Float32, shape.clone());
    let output = graph.create_named_value("present.0.key", DataType::Float32, shape);
    let frame = graph.create_named_value("frame", DataType::Float32, static_shape([1, 1, 1, 4]));
    let position = graph.create_named_value("position", DataType::Int64, static_shape([1, 1]));
    for value in [input, frame, position] {
        graph.add_input(value);
    }
    graph.add_output(output);
    let mut append = Node::new(
        NodeId(0),
        KV_CAPACITY_APPEND_OP,
        vec![Some(input), Some(frame), Some(position)],
        vec![output],
    );
    append.set_domain(KV_CAPACITY_APPEND_DOMAIN);
    graph.insert_node(append);
    assert!(!compute_capture_growing_symbols(&graph).contains(&capacity));
}

#[test]
fn fixed_append_total_does_not_hide_an_opaque_variable_prefix() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let prefix = graph.intern_symbol("prefix");
    let suffix = graph.intern_symbol("suffix");
    let shape = |extent| vec![Dim::Static(1), Dim::Static(1), extent, Dim::Static(4)];
    let past = graph.create_named_value(
        "past.0.key",
        DataType::Float32,
        shape(Dim::Symbolic(prefix)),
    );
    let frame = graph.create_named_value("frame", DataType::Float32, shape(Dim::Symbolic(suffix)));
    let present =
        graph.create_named_value("present.0.key", DataType::Float32, shape(Dim::Static(16)));
    graph.add_input(past);
    graph.add_input(frame);
    graph.add_output(present);
    let mut append = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(past), Some(frame)],
        vec![present],
    );
    append.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(append);

    assert!(compute_capture_growing_symbols(&graph).contains(&prefix));
}

#[test]
fn classified_append_does_not_hide_the_opaque_use_of_a_shared_state_input() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import("test.state", 1);
    let sequence = graph.intern_symbol("sequence");
    let width = graph.intern_symbol("width");
    let next_width = graph.intern_symbol("next_width");
    let opaque_sequence = graph.intern_symbol("opaque_sequence");
    let shape = |sequence, width| vec![Dim::Static(1), Dim::Static(1), sequence, width];
    let past = graph.create_named_value(
        "past.0.key",
        DataType::Float32,
        shape(Dim::Symbolic(sequence), Dim::Symbolic(width)),
    );
    let frame = graph.create_named_value(
        "frame",
        DataType::Float32,
        shape(Dim::Symbolic(sequence), Dim::Static(1)),
    );
    let expanded = graph.create_named_value(
        "wider",
        DataType::Float32,
        shape(Dim::Symbolic(sequence), Dim::Symbolic(next_width)),
    );
    let present = graph.create_named_value(
        "present.0.key",
        DataType::Float32,
        shape(Dim::Symbolic(opaque_sequence), Dim::Symbolic(width)),
    );
    graph.add_input(past);
    graph.add_input(frame);
    graph.add_output(expanded);
    graph.add_output(present);
    let mut append = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(past), Some(frame)],
        vec![expanded],
    );
    append.attributes.insert("axis".into(), Attribute::Int(-1));
    graph.insert_node(append);
    let mut lexical_graph = graph.clone();
    let mut opaque = Node::new(NodeId(0), "StateUpdate", vec![Some(past)], vec![present]);
    opaque.set_domain("test.state");
    graph.insert_node(opaque);

    let cond = lexical_graph.create_named_value("condition", DataType::Bool, static_shape([]));
    lexical_graph.add_input(cond);
    let owner =
        lexical_graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![present]));
    let mut body = Graph::new();
    body.set_opset_import("test.state", 1);
    let branch_prefix = Dim::Symbolic(body.intern_symbol("branch_prefix"));
    let branch_present = Dim::Symbolic(body.intern_symbol("branch_present"));
    let branch_width = Dim::Symbolic(body.intern_symbol("branch_width"));
    let branch_input = body.create_named_value(
        "past.0.key",
        DataType::Float32,
        shape(branch_prefix, branch_width),
    );
    let branch_output = body.create_named_value(
        "branch_result",
        DataType::Float32,
        shape(branch_present, branch_width),
    );
    let mut update = Node::new(
        NodeId(0),
        "StateUpdate",
        vec![Some(branch_input)],
        vec![branch_output],
    );
    update.set_domain("test.state");
    body.insert_node(update);
    body.add_output(branch_output);
    lexical_graph.set_subgraph(owner, "then_branch", body.clone());
    lexical_graph.set_subgraph(owner, "else_branch", body);
    assert_eq!(lexical_graph.value(past).consumers().len(), 1);
    assert_eq!(lexical_graph.captured_inputs_by_node()[&owner], [past]);

    let expected = HashSet::from([sequence, width, next_width, opaque_sequence]);
    assert_eq!(compute_capture_growing_symbols(&graph), expected);
    assert_eq!(compute_capture_growing_symbols(&lexical_graph), expected);
}

// Design tradeoff of the growing DENYLIST (the accepted fallback): a benign
// FRESH symbol — one warm-decode-seeded from a data-dependent extent, neither
// batch/query-seq nor on a KV sequence axis — is NOT in the growing set, so an op
// carrying it stays CAPTURABLE. This is deliberate and load-bearing: a pinned
// ALLOWLIST would keep all such ops eager and dissolve the 154→34 collapse. Only
// a genuinely growing dim disqualifies an op.
#[test]
fn benign_fresh_symbol_is_not_growing_and_stays_capturable() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    let seq = graph.create_symbol(None);
    let fresh = graph.create_symbol(None); // warm-seeded data-dependent extent

    let embeds = graph.create_named_value(
        "inputs_embeds",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(512)],
    );
    graph.add_input(embeds);
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(32000)],
    );
    graph.add_output(logits);

    let growing = compute_capture_growing_symbols(&graph);
    assert!(
        !growing.contains(&fresh),
        "a fresh non-KV symbol must NOT be growing, got {growing:?}"
    );

    let out = graph.create_named_value(
        "fresh_out",
        DataType::Float32,
        vec![sym(batch), sym(fresh), st(128)],
    );
    let op = Node::new(NodeId(0), "Sigmoid", vec![Some(embeds)], vec![out]);
    assert!(
        node_capture_seq_independent(&graph, &op, &growing),
        "an op carrying only a benign fresh (non-growing) symbol must stay capturable"
    );
}

// A recurrent-state cache (GatedDeltaNet conv/recurrent state) has a STATIC
// penultimate axis, so it must NOT contribute a growing symbol — the whole point
// that lets GDN pointwise ops become capture-eligible. A pure-recurrent graph
// with no attention KV cache yields an empty growing set (broaden all), which is
// correct: nothing grows step-to-step.
#[test]
fn recurrent_state_shapes_contribute_no_growing_symbols() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let batch = graph.create_symbol(None);
    let sym = Dim::Symbolic;
    let st = Dim::Static;

    // A fixed-capacity recurrent conv state: penultimate axis is STATIC.
    let conv_state = graph.create_named_value(
        "conv_state",
        DataType::Float32,
        vec![sym(batch), st(16), st(4), st(128)],
    );
    let q = graph.create_named_value("q", DataType::Float32, vec![sym(batch), st(1), st(512)]);
    // A default-domain `Attention` node with the recurrent state at input 4:
    // because its penultimate axis is static, no growing symbol is collected.
    let attention = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(q), Some(q), Some(q), Some(conv_state)],
        vec![],
    );
    graph.insert_node(attention);

    let growing = compute_capture_growing_symbols(&graph);
    assert!(
        growing.is_empty(),
        "a static-penultimate recurrent state must contribute no growing symbols, got {growing:?}"
    );
}

#[test]
fn only_capacity_aware_inputs_keep_physical_capacity() {
    let shape = Node::new(NodeId(0), "Shape", vec![], vec![]);
    let reduce_sum = Node::new(NodeId(1), "ReduceSum", vec![], vec![]);
    let cumsum = Node::new(NodeId(2), "CumSum", vec![], vec![]);
    let unsqueeze = Node::new(NodeId(3), "Unsqueeze", vec![], vec![]);

    assert!(kernel_input_uses_padded_capacity(&shape, 0));
    assert!(kernel_input_uses_padded_capacity(&reduce_sum, 0));
    assert!(!kernel_input_uses_padded_capacity(&cumsum, 0));
    assert!(!kernel_input_uses_padded_capacity(&unsqueeze, 0));
    assert!(!kernel_input_uses_padded_capacity(&shape, 1));

    // GLM-5.2's `indexer` attention branch consumes the attention mask
    // through elementwise arithmetic (a `Cast`→`Add` that combines a
    // logical-width indexer score with the mask). Such a consumer is NOT
    // padded-capacity-safe: it must observe the logical valid length, or the
    // padded physical capacity (`max_len`) leaks into the `Add` and fails to
    // broadcast against the logical-width score. Because it is not in the
    // Shape/ReduceSum allowlist, the binding is forced to expose its logical
    // prefix — which is exactly what fixes the GLM-5.2 decode broadcast bug.
    let indexer_add = Node::new(NodeId(4), "Add", vec![], vec![]);
    let indexer_cast = Node::new(NodeId(5), "Cast", vec![], vec![]);
    assert!(!kernel_input_uses_padded_capacity(&indexer_add, 0));
    assert!(!kernel_input_uses_padded_capacity(&indexer_cast, 0));
}

/// A decline is only actionable if it names the consumer that caused it.
/// `describe_non_padded_consumer` is the single place that formats that name,
/// and it is derived from the same allowlist as the predicate so the two cannot
/// drift apart.
#[test]
fn non_padded_consumers_are_named_for_attribution() {
    let mut cast = Node::new(NodeId(0), "Cast", vec![], vec![]);
    cast.name = "model/Cast_node_5".to_string();
    assert_eq!(
        describe_non_padded_consumer(&cast, 0).as_deref(),
        Some("model/Cast_node_5(Cast)[input 0]")
    );

    // A capacity-safe consumer is not an offender and must not be reported,
    // otherwise every model would look like it had a blocker.
    let shape = Node::new(NodeId(1), "Shape", vec![], vec![]);
    assert_eq!(describe_non_padded_consumer(&shape, 0), None);

    // Non-zero slots are outside the allowlist regardless of op type, and an
    // unnamed node still has to produce a usable message.
    let unnamed = Node::new(NodeId(2), "Shape", vec![], vec![]);
    assert_eq!(
        describe_non_padded_consumer(&unnamed, 1).as_deref(),
        Some("<unnamed>(Shape)[input 1]")
    );
}

// A capacity-form default-domain `Attention`: mask at input 3, KV cache at
// inputs 4/5 — so it derives the valid length from the mask frontier and binds
// the KV cache at physical capacity, in either the causal or non-causal form.
fn capacity_form_attention(id: u32, q: ValueId, mask: ValueId, out: ValueId) -> Node {
    Node::new(
        NodeId(id),
        "Attention",
        vec![Some(q), Some(q), Some(q), Some(mask), Some(q), Some(q)],
        vec![out],
    )
}

#[test]
fn capacity_form_attention_mask_input_classifier() {
    // The mask slot (input 3) of a capacity-form `Attention` is a valid frozen-mask
    // leaf in both the non-causal and causal form (the frozen additive mask carries
    // the valid length on-device either way); a non-mask slot is not, and neither is
    // a masked `Attention` that lacks the KV cache bindings.
    let q = ValueId(0);
    let capacity = capacity_form_attention(0, q, q, q);
    assert!(is_capacity_form_attention_mask_input(&capacity, 3));
    assert!(!is_capacity_form_attention_mask_input(&capacity, 0));
    assert!(!is_capacity_form_attention_mask_input(&capacity, 4));

    let mut causal = capacity_form_attention(1, q, q, q);
    causal
        .attributes
        .insert("is_causal".into(), Attribute::Int(1));
    assert!(
        is_capacity_form_attention_mask_input(&causal, 3),
        "a frozen causal additive mask carries the valid length at its last-row frontier, \
         so the causal capacity-form Attention is a valid frozen-mask leaf"
    );
    causal
        .attributes
        .insert("left_window_size".into(), Attribute::Int(-1));
    assert!(is_capacity_form_attention_mask_input(&causal, 3));
    causal
        .attributes
        .insert("left_window_size".into(), Attribute::Int(128));
    assert!(kernel_input_uses_physical_capacity(&causal, 4));
    assert!(is_capacity_form_attention_mask_input(&causal, 3));
    causal
        .attributes
        .insert("right_window_size".into(), Attribute::Int(0));
    assert!(!kernel_input_uses_physical_capacity(&causal, 4));
    assert!(!is_capacity_form_attention_mask_input(&causal, 3));

    // A live `qk_matmul_output` (4th output, e.g. attention sinks) must stay
    // on logical past extents so its score width matches shape inference.
    let with_qk_out = Node::new(
        NodeId(3),
        "Attention",
        vec![Some(q), Some(q), Some(q), Some(q), Some(q), Some(q)],
        vec![q, q, q, q],
    );
    assert!(!kernel_input_uses_physical_capacity(&with_qk_out, 4));
    assert!(!is_capacity_form_attention_mask_input(&with_qk_out, 3));

    // A masked `Attention` with no past KV bindings (inputs 4/5 absent) is not a
    // capacity-form leaf regardless of causality.
    let mask_only = Node::new(
        NodeId(2),
        "Attention",
        vec![Some(q), Some(q), Some(q), Some(q)],
        vec![q],
    );
    assert!(!is_capacity_form_attention_mask_input(&mask_only, 3));
}

// Build the standard additive causal-mask builder cone feeding a capacity-form
// `Attention` (the DeepSeek-V2-Lite / MLA topology). Returns the graph and the
// `attention_mask` binding value id.
fn v2lite_mask_builder_graph() -> (Graph, ValueId) {
    use nxrt_ir::static_shape;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sh = || static_shape([1]);

    let mask = graph.create_named_value("attention_mask", DataType::Int64, sh());
    graph.add_input(mask);
    let q = graph.create_named_value("q", DataType::Float32, sh());

    // Causal branch: attention_mask → CumSum → Unsqueeze → GreaterOrEqual.
    let cumsum = graph.create_named_value("cumsum", DataType::Int64, sh());
    graph.insert_node(Node::new(
        NodeId(0),
        "CumSum",
        vec![Some(mask)],
        vec![cumsum],
    ));
    let unsq0 = graph.create_named_value("unsq0", DataType::Int64, sh());
    graph.insert_node(Node::new(
        NodeId(1),
        "Unsqueeze",
        vec![Some(cumsum)],
        vec![unsq0],
    ));
    let ge = graph.create_named_value("ge", DataType::Bool, sh());
    graph.insert_node(Node::new(
        NodeId(2),
        "GreaterOrEqual",
        vec![Some(unsq0)],
        vec![ge],
    ));

    // Padding branch: attention_mask → Unsqueeze → Cast(bool).
    let unsq1 = graph.create_named_value("unsq1", DataType::Int64, sh());
    graph.insert_node(Node::new(
        NodeId(3),
        "Unsqueeze",
        vec![Some(mask)],
        vec![unsq1],
    ));
    let padbool = graph.create_named_value("padbool", DataType::Bool, sh());
    graph.insert_node(Node::new(
        NodeId(4),
        "Cast",
        vec![Some(unsq1)],
        vec![padbool],
    ));

    // And → Where(0/-inf) → Cast(fp16) → Unsqueeze → additive mask bias.
    let and = graph.create_named_value("and", DataType::Bool, sh());
    graph.insert_node(Node::new(
        NodeId(5),
        "And",
        vec![Some(ge), Some(padbool)],
        vec![and],
    ));
    let where_o = graph.create_named_value("where", DataType::Float32, sh());
    graph.insert_node(Node::new(
        NodeId(6),
        "Where",
        vec![Some(and)],
        vec![where_o],
    ));
    let cast_o = graph.create_named_value("cast", DataType::Float32, sh());
    graph.insert_node(Node::new(
        NodeId(7),
        "Cast",
        vec![Some(where_o)],
        vec![cast_o],
    ));
    let mask_bias = graph.create_named_value("mask_bias", DataType::Float32, sh());
    graph.insert_node(Node::new(
        NodeId(8),
        "Unsqueeze",
        vec![Some(cast_o)],
        vec![mask_bias],
    ));

    // Benign physical-extent read.
    let shp = graph.create_named_value("shp", DataType::Int64, sh());
    graph.insert_node(Node::new(NodeId(9), "Shape", vec![Some(mask)], vec![shp]));

    // Two capacity-form Attention layers both consuming the shared mask bias.
    let attn0 = graph.create_named_value("attn0", DataType::Float32, sh());
    graph.insert_node(capacity_form_attention(10, q, mask_bias, attn0));
    let attn1 = graph.create_named_value("attn1", DataType::Float32, sh());
    graph.insert_node(capacity_form_attention(11, q, mask_bias, attn1));
    graph.add_output(attn0);
    graph.add_output(attn1);

    (graph, mask)
}

#[test]
fn vestigial_window_mask_builder_routes_to_padded_capacity() {
    // The full additive-mask builder (prefix-sensitive CumSum/Unsqueeze included)
    // terminating at capacity-form `Attention` inputs is padded-capacity-safe: the
    // frozen physical-width mask yields a byte-identical additive bias.
    let (graph, mask) = v2lite_mask_builder_graph();
    assert!(
        mask_binding_feeds_capacity_form_attention(&graph, mask),
        "vestigial-window additive-mask builder → capacity-form Attention must route padded-safe"
    );
}

#[test]
fn deepseek_shape_feeding_slice_window_keeps_logical_width() {
    use nxrt_ir::static_shape;
    // DeepSeek-V2-Lite's HF-style causal-mask builder reads `Shape(attention_mask)`
    // and feeds it into `Sub`→`Slice` query-position arithmetic:
    //   Slice(CumSum(mask), start = Shape(mask) - q_seq, end = Shape(mask)).
    // `Shape` returns the *physical* padded width, so freezing the mask to
    // capacity selects query positions [max_len-q_seq .. max_len) instead of
    // [0 .. q_seq), producing a non-causal mask and incoherent decode. When the
    // `Shape` output is consumed like this the binding MUST keep exposing its
    // logical valid length (regression guard for the CUDA-EP coherence fix).
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sh = || static_shape([1]);

    let mask = graph.create_named_value("attention_mask", DataType::Int64, sh());
    graph.add_input(mask);
    let q = graph.create_named_value("q", DataType::Float32, sh());

    // Physical-extent read that is *consumed* by the window arithmetic.
    let shp = graph.create_named_value("shp", DataType::Int64, sh());
    graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(mask)], vec![shp]));
    let start = graph.create_named_value("start", DataType::Int64, sh());
    graph.insert_node(Node::new(NodeId(1), "Sub", vec![Some(shp)], vec![start]));

    // Causal branch: CumSum → Slice(start .. Shape) → Unsqueeze → GreaterOrEqual.
    let cumsum = graph.create_named_value("cumsum", DataType::Int64, sh());
    graph.insert_node(Node::new(
        NodeId(2),
        "CumSum",
        vec![Some(mask)],
        vec![cumsum],
    ));
    let sliced = graph.create_named_value("sliced", DataType::Int64, sh());
    graph.insert_node(Node::new(
        NodeId(3),
        "Slice",
        vec![Some(cumsum), Some(start), Some(shp)],
        vec![sliced],
    ));
    let unsq0 = graph.create_named_value("unsq0", DataType::Int64, sh());
    graph.insert_node(Node::new(
        NodeId(4),
        "Unsqueeze",
        vec![Some(sliced)],
        vec![unsq0],
    ));
    let ge = graph.create_named_value("ge", DataType::Bool, sh());
    graph.insert_node(Node::new(
        NodeId(5),
        "GreaterOrEqual",
        vec![Some(unsq0)],
        vec![ge],
    ));
    let where_o = graph.create_named_value("where", DataType::Float32, sh());
    graph.insert_node(Node::new(NodeId(6), "Where", vec![Some(ge)], vec![where_o]));
    let mask_bias = graph.create_named_value("mask_bias", DataType::Float32, sh());
    graph.insert_node(Node::new(
        NodeId(7),
        "Unsqueeze",
        vec![Some(where_o)],
        vec![mask_bias],
    ));
    let attn = graph.create_named_value("attn", DataType::Float32, sh());
    graph.insert_node(capacity_form_attention(8, q, mask_bias, attn));
    graph.add_output(attn);

    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "DeepSeek Shape(mask)→Sub→Slice window arithmetic must keep logical width"
    );
}

/// Build `attention_mask → Cast → Unsqueeze → Expand(target) → Unsqueeze →
/// capacity-form Attention`, the HY-MT1.5 mask builder. `mask_derived_target`
/// picks whether the `Expand` target shape is built from `Shape(mask)` (the real
/// model) or from an unrelated value.
fn expand_mask_builder_graph(mask_derived_target: bool) -> (Graph, ValueId) {
    use nxrt_ir::static_shape;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sh = || static_shape([1]);

    let mask = graph.create_named_value("attention_mask", DataType::Int64, sh());
    graph.add_input(mask);
    let q = graph.create_named_value("q", DataType::Float32, sh());
    let other = graph.create_named_value("input_ids", DataType::Int64, sh());
    graph.add_input(other);

    let cast = graph.create_named_value("cast", DataType::Float32, sh());
    graph.insert_node(Node::new(NodeId(0), "Cast", vec![Some(mask)], vec![cast]));
    let unsq = graph.create_named_value("unsq", DataType::Float32, sh());
    graph.insert_node(Node::new(
        NodeId(1),
        "Unsqueeze",
        vec![Some(cast)],
        vec![unsq],
    ));

    // Target axes: batch/query from `input_ids`, and the mask length axis from
    // either `Shape(mask)` (self-consistent) or `Shape(input_ids)` (not).
    let shape_other = graph.create_named_value("shape_other", DataType::Int64, sh());
    graph.insert_node(Node::new(
        NodeId(2),
        "Shape",
        vec![Some(other)],
        vec![shape_other],
    ));
    let len_axis = if mask_derived_target {
        let shape_mask = graph.create_named_value("shape_mask", DataType::Int64, sh());
        graph.insert_node(Node::new(
            NodeId(3),
            "Shape",
            vec![Some(mask)],
            vec![shape_mask],
        ));
        shape_mask
    } else {
        let shape_other2 = graph.create_named_value("shape_other2", DataType::Int64, sh());
        graph.insert_node(Node::new(
            NodeId(3),
            "Shape",
            vec![Some(other)],
            vec![shape_other2],
        ));
        shape_other2
    };
    let target = graph.create_named_value("target", DataType::Int64, sh());
    graph.insert_node(Node::new(
        NodeId(4),
        "Concat",
        vec![Some(shape_other), Some(len_axis)],
        vec![target],
    ));

    let expanded = graph.create_named_value("expanded", DataType::Float32, sh());
    graph.insert_node(Node::new(
        NodeId(5),
        "Expand",
        vec![Some(unsq), Some(target)],
        vec![expanded],
    ));
    let mask_bias = graph.create_named_value("mask_bias", DataType::Float32, sh());
    graph.insert_node(Node::new(
        NodeId(6),
        "Unsqueeze",
        vec![Some(expanded)],
        vec![mask_bias],
    ));
    let attn = graph.create_named_value("attn", DataType::Float32, sh());
    graph.insert_node(capacity_form_attention(7, q, mask_bias, attn));
    graph.add_output(attn);
    (graph, mask)
}

/// HY-MT1.5's builder broadcasts the mask with `Expand`, whose target shape
/// carries the mask length axis from `Shape(mask)` itself. Freezing is then a
/// uniform substitution — the mask is expanded to exactly its own frozen width —
/// so the binding is decode-freeze-safe and the decode step may capture.
///
/// Static freezing is still refused, because `Shape(mask)` is *consumed*: the
/// multi-token prefill window needs the logical length. Only the weaker
/// decode-time predicate holds.
#[test]
fn expand_with_mask_derived_target_is_decode_freeze_safe() {
    let (graph, mask) = expand_mask_builder_graph(true);
    assert!(
        mask_binding_feeds_additive_causal_builder(&graph, mask),
        "an Expand whose target length axis comes from Shape(mask) must be decode-freeze-safe"
    );
    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "a consumed Shape(mask) must still refuse *static* freezing"
    );
}

/// The same builder, but the `Expand` target sources the length axis from
/// somewhere the substitution does not reach. A mask frozen to `max_len` could
/// not broadcast against a target still carrying the logical length, so this
/// must be refused under both policies.
#[test]
fn expand_with_foreign_target_is_rejected() {
    let (graph, mask) = expand_mask_builder_graph(false);
    assert!(
        !mask_binding_feeds_additive_causal_builder(&graph, mask),
        "an Expand target not derived from Shape(mask) must not be freeze-safe"
    );
    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "an Expand target not derived from Shape(mask) must not be statically freezable"
    );
}

#[test]
fn precomputed_input_binding_shape_policies_match_mask_and_kv_alias_semantics() {
    let make_runnable = |mut graph: Graph| {
        graph.set_opset_import(String::new(), 23);
        let free: Vec<ValueId> = graph
            .values()
            .iter()
            .filter_map(|(vid, val)| {
                (val.producer().is_none()
                    && !graph.inputs().contains(&vid)
                    && !graph.initializers().contains_key(&vid))
                .then_some(vid)
            })
            .collect();
        for vid in free {
            graph.add_input(vid);
        }
        build_main_exec(graph)
    };

    // 1) Decode-freeze-safe-only mask (`Shape(mask)` consumed by `Expand`).
    let (decode_safe_graph, decode_safe_mask) = expand_mask_builder_graph(true);
    let exec_decode_safe = make_runnable(decode_safe_graph);
    assert_eq!(
        exec_decode_safe
            .input_binding_shape_policies
            .get(&decode_safe_mask),
        Some(&InputBindingShapePolicy {
            uses_physical_capacity: false,
            requires_physical_capacity: false,
            uses_padded_capacity: false,
            decode_freeze_safe_mask: true,
        })
    );
    let mut mask_buf = vec![0i64; 8];
    let spec = crate::tensor::ExternalMemorySpec::input(
        "attention_mask",
        None::<&str>,
        DataType::Int64,
        vec![1, 8],
        vec![1, 4],
        mask_buf.as_mut_ptr().cast(),
        mask_buf.len() * std::mem::size_of::<i64>(),
    );
    // SAFETY: `mask_buf` outlives `binding` and matches the declared shape/alignment.
    let binding = unsafe { exec_decode_safe.device_binding_from_external_memory(spec) }.unwrap();
    assert!(binding.exposes_logical_input_shape());
    assert!(binding.mask_decode_freeze_safe());

    // 2) Disqualified mask (`Expand` target from foreign input).
    let (foreign_graph, foreign_mask) = expand_mask_builder_graph(false);
    let exec_foreign = make_runnable(foreign_graph);
    assert_eq!(
        exec_foreign.input_binding_shape_policies.get(&foreign_mask),
        Some(&InputBindingShapePolicy {
            uses_physical_capacity: false,
            requires_physical_capacity: false,
            uses_padded_capacity: false,
            decode_freeze_safe_mask: false,
        })
    );
    let spec_foreign = crate::tensor::ExternalMemorySpec::input(
        "attention_mask",
        None::<&str>,
        DataType::Int64,
        vec![1, 8],
        vec![1, 4],
        mask_buf.as_mut_ptr().cast(),
        mask_buf.len() * std::mem::size_of::<i64>(),
    );
    // SAFETY: `mask_buf` outlives `binding_foreign`.
    let binding_foreign =
        unsafe { exec_foreign.device_binding_from_external_memory(spec_foreign) }.unwrap();
    assert!(binding_foreign.exposes_logical_input_shape());
    assert!(!binding_foreign.mask_decode_freeze_safe());

    // 3) Static padded-safe mask + KV alias input (`binds_output = true`).
    let mut kv_graph = Graph::new();
    kv_graph.set_opset_import(String::new(), 23);
    let mask = kv_graph.create_named_value("attention_mask", DataType::Int64, static_shape([1, 8]));
    let q = kv_graph.create_named_value("q", DataType::Float32, static_shape([1, 1, 1, 4]));
    let past_k =
        kv_graph.create_named_value("past_k", DataType::Float32, static_shape([1, 1, 8, 4]));
    let idx = kv_graph.create_named_value("idx", DataType::Int64, static_shape([1, 1, 1, 4]));
    let upd = kv_graph.create_named_value("upd", DataType::Float32, static_shape([1, 1, 1, 4]));
    for id in [mask, q, past_k, idx, upd] {
        kv_graph.add_input(id);
    }
    let present_k =
        kv_graph.create_named_value("present_k", DataType::Float32, static_shape([1, 1, 8, 4]));
    let mut scatter = Node::new(
        NodeId(0),
        "ScatterElements",
        vec![Some(past_k), Some(idx), Some(upd)],
        vec![present_k],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(2));
    kv_graph.insert_node(scatter);
    let mask_bool = kv_graph.create_value(DataType::Bool, static_shape([1, 8]));
    let mut cast = Node::new(NodeId(1), "Cast", vec![Some(mask)], vec![mask_bool]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Bool as i64));
    kv_graph.insert_node(cast);
    let attn_out = kv_graph.create_value(DataType::Float32, static_shape([1, 1, 1, 4]));
    kv_graph.insert_node(capacity_form_attention(2, q, mask_bool, attn_out));
    kv_graph.add_output(present_k);
    kv_graph.add_output(attn_out);

    let exec_kv = build_main_exec(kv_graph);
    assert_eq!(
        exec_kv.input_binding_shape_policies.get(&mask),
        Some(&InputBindingShapePolicy {
            uses_physical_capacity: false,
            requires_physical_capacity: false,
            uses_padded_capacity: true,
            decode_freeze_safe_mask: true,
        })
    );
    assert_eq!(
        exec_kv.input_binding_shape_policies.get(&past_k),
        Some(&InputBindingShapePolicy {
            uses_physical_capacity: false,
            requires_physical_capacity: false,
            uses_padded_capacity: false,
            decode_freeze_safe_mask: false,
        })
    );
    let mut kv_buf = vec![0f32; 32];
    let spec_kv = crate::tensor::ExternalMemorySpec::input(
        "past_k",
        Some("present_k"),
        DataType::Float32,
        vec![1, 1, 8, 4],
        vec![1, 1, 8, 4],
        kv_buf.as_mut_ptr().cast(),
        kv_buf.len() * std::mem::size_of::<f32>(),
    );
    // SAFETY: `kv_buf` outlives `kv_binding`.
    let kv_binding = unsafe { exec_kv.device_binding_from_external_memory(spec_kv) }.unwrap();
    assert!(kv_binding.exposes_logical_input_shape());
    assert!(!kv_binding.mask_decode_freeze_safe());
    assert!(!exec_kv.binding_consumers_use_physical_capacity(past_k));
    assert!(exec_kv.binding_consumers_use_padded_capacity(mask));
    assert!(exec_kv.binding_mask_is_decode_freeze_safe(mask));
    // Unrecognized input name defaults safely to `(false, false)`.
    let spec_unknown = crate::tensor::ExternalMemorySpec::input(
        "nonexistent_input",
        None::<&str>,
        DataType::Float32,
        vec![1, 4],
        vec![1, 4],
        kv_buf.as_mut_ptr().cast(),
        4 * std::mem::size_of::<f32>(),
    );
    // SAFETY: `kv_buf` outlives `unknown_binding`.
    let unknown_binding =
        unsafe { exec_kv.device_binding_from_external_memory(spec_unknown) }.unwrap();
    assert!(!unknown_binding.exposes_logical_input_shape());
    assert!(!unknown_binding.mask_decode_freeze_safe());
}

#[test]
fn shared_symbolic_kv_dim_downgrades_physical_capacity_when_any_peer_exposes_logical_extent() {
    use nxrt_ir::{Dim, SymbolId, static_shape};

    let build_graph = |with_sliding_peer: bool| {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 25);
        let batch = SymbolId(10);
        let past_tokens = SymbolId(11);
        let kv_shape = vec![
            Dim::Symbolic(batch),
            Dim::Static(1),
            Dim::Symbolic(past_tokens),
            Dim::Static(4),
        ];
        let q = g.create_named_value("q", DataType::Float32, static_shape([1, 1, 1, 4]));
        let mask = g.create_named_value("mask", DataType::Bool, static_shape([1, 8]));
        let full_k = g.create_named_value("full_k", DataType::Float32, kv_shape.clone());
        let full_v = g.create_named_value("full_v", DataType::Float32, kv_shape.clone());
        let peer_k = g.create_named_value("peer_k", DataType::Float32, kv_shape.clone());
        let peer_v = g.create_named_value("peer_v", DataType::Float32, kv_shape);
        for id in [q, mask, full_k, full_v, peer_k, peer_v] {
            g.add_input(id);
        }

        let out_full = g.create_value(DataType::Float32, static_shape([1, 1, 1, 4]));
        let out_full_k = g.create_value(DataType::Float32, static_shape([1, 1, 8, 4]));
        let out_full_v =
            g.create_named_value("out_full_v", DataType::Float32, static_shape([1, 1, 8, 4]));
        g.insert_node(Node::new(
            NodeId(0),
            "Attention",
            vec![
                Some(q),
                Some(q),
                Some(q),
                Some(mask),
                Some(full_k),
                Some(full_v),
            ],
            vec![out_full, out_full_k, out_full_v],
        ));

        let out_peer = g.create_value(DataType::Float32, static_shape([1, 1, 1, 4]));
        let out_peer_k = g.create_value(DataType::Float32, static_shape([1, 1, 8, 4]));
        let out_peer_v = g.create_value(DataType::Float32, static_shape([1, 1, 8, 4]));
        let mut peer_attn = Node::new(
            NodeId(1),
            "Attention",
            vec![
                Some(q),
                Some(q),
                Some(q),
                Some(mask),
                Some(peer_k),
                Some(peer_v),
            ],
            vec![out_peer, out_peer_k, out_peer_v],
        );
        if with_sliding_peer {
            peer_attn
                .attributes
                .insert("left_window_size".into(), Attribute::Int(128));
        }
        g.insert_node(peer_attn);
        g.add_output(out_full);
        g.add_output(out_full_v);
        g.add_output(out_peer);

        let exec = build_main_exec(g);
        (exec, full_k, full_v, peer_k, peer_v)
    };

    // Control: when both peers use physical capacity, `past_tokens` binds
    // uniformly to physical capacity.
    let (exec_uniform, full_k, full_v, peer_k, peer_v) = build_graph(false);
    for vid in [full_k, full_v, peer_k, peer_v] {
        assert!(exec_uniform.binding_consumers_use_physical_capacity(vid));
    }

    // Mixed full + sliding-window attention (e.g. Gemma-3): sliding-window KV
    // exposes logical extent, so full-attention KV sharing `past_tokens` must
    // downgrade to logical extent too instead of triggering `SymbolConflict`.
    let (exec_mixed, full_k, full_v, peer_k, peer_v) = build_graph(true);
    for vid in [full_k, full_v, peer_k, peer_v] {
        assert!(
            !exec_mixed.binding_consumers_use_physical_capacity(vid),
            "input {vid:?} sharing logical-only past_tokens must not bind physical capacity"
        );
    }

    // Even when all peers statically support physical capacity on output-aliasing
    // bindings (`exec_uniform`), binding one peer input-only (`exposes_logical == true`)
    // and another output-aliasing (`exposes_logical == false`) with `logical < physical`
    // must reconcile the shared `past_tokens` symbol to logical extent at bind time
    // instead of failing `bind_symbols` with `SymbolConflict`.
    let mut exec_mixed_mode = exec_uniform;
    let full_k_binding = exec_mixed_mode
        .allocate_device_binding(
            "full_k".into(),
            None,
            DataType::Float32,
            vec![1, 1, 8, 4],
            vec![1, 1, 3, 4],
        )
        .unwrap();
    let full_v_binding = exec_mixed_mode
        .allocate_device_binding(
            "full_v".into(),
            Some("out_full_v".into()),
            DataType::Float32,
            vec![1, 1, 8, 4],
            vec![1, 1, 3, 4],
        )
        .unwrap();
    assert!(full_k_binding.exposes_logical_input_shape());
    assert!(!full_v_binding.exposes_logical_input_shape());
    let mut mixed_bindings = [full_k_binding, full_v_binding];
    let external = exec_mixed_mode
        .prepare_external_bindings_mode(&mut mixed_bindings, false)
        .unwrap();
    let bound = exec_mixed_mode
        .bind_symbols::<&Tensor>(&[], &external)
        .unwrap();
    assert_eq!(bound.get(&SymbolId(11)), Some(&3));
}

#[test]
fn minimal_cast_to_capacity_attention_routes_to_padded_capacity() {
    use nxrt_ir::static_shape;
    // The tiny-fixture shape: attention_mask → Cast(bool) → capacity-form Attention.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sh = || static_shape([1]);
    let mask = graph.create_named_value("attention_mask", DataType::Int64, sh());
    graph.add_input(mask);
    let q = graph.create_named_value("q", DataType::Float32, sh());
    let bool_mask = graph.create_named_value("attn_mask_bool", DataType::Bool, sh());
    graph.insert_node(Node::new(
        NodeId(0),
        "Cast",
        vec![Some(mask)],
        vec![bool_mask],
    ));
    let attn = graph.create_named_value("attn", DataType::Float32, sh());
    graph.insert_node(capacity_form_attention(1, q, bool_mask, attn));
    graph.add_output(attn);
    assert!(mask_binding_feeds_capacity_form_attention(&graph, mask));
}

#[test]
fn glm_indexer_add_mask_keeps_logical_width() {
    use nxrt_ir::static_shape;
    // GLM-5.2's indexer branch mixes the mask with a logical-width score through
    // Cast→Add. `Add` is not an additive-mask-builder op, so the cone is rejected
    // and the mask keeps exposing its logical valid length (regression guard).
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sh = || static_shape([1]);
    let mask = graph.create_named_value("attention_mask", DataType::Int64, sh());
    graph.add_input(mask);
    let score = graph.create_named_value("indexer_score", DataType::Float32, sh());
    let cast = graph.create_named_value("cast", DataType::Float32, sh());
    graph.insert_node(Node::new(NodeId(0), "Cast", vec![Some(mask)], vec![cast]));
    let add = graph.create_named_value("add", DataType::Float32, sh());
    graph.insert_node(Node::new(
        NodeId(1),
        "Add",
        vec![Some(cast), Some(score)],
        vec![add],
    ));
    graph.add_output(add);
    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "GLM-5.2 indexer Add mask must NOT be classified padded-safe"
    );
}

/// Build the minimized DeepSeek-V4-shaped decomposed-attention skeleton: a
/// `past_key` graph input grown by a KV-cache-growth `Concat` into a
/// `present_key` graph output, then read as `MatMul`'s *rhs* to produce a score
/// (matching ONNX's trailing-axis semantics, exactly as `derives_from_kv_cache_
/// growth`'s `MatMul` rule expects). Returns `(graph, mask, score)` so each test
/// below only has to wire the mask-combining tail differently.
fn decomposed_kv_growth_score_graph() -> (Graph, ValueId, ValueId) {
    use nxrt_ir::static_shape;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sh = || static_shape([1]);
    let mask = graph.create_named_value("attention_mask", DataType::Float32, sh());
    graph.add_input(mask);
    let past_key = graph.create_named_value("past_key", DataType::Float32, sh());
    graph.add_input(past_key);
    let current_key = graph.create_named_value("current_key", DataType::Float32, sh());
    let present_key = graph.create_named_value("present_key", DataType::Float32, sh());
    graph.insert_node(Node::new(
        NodeId(0),
        "Concat",
        vec![Some(past_key), Some(current_key)],
        vec![present_key],
    ));
    graph.add_output(present_key);
    let q = graph.create_named_value("q", DataType::Float32, sh());
    let score = graph.create_named_value("score", DataType::Float32, sh());
    graph.insert_node(Node::new(
        NodeId(1),
        "MatMul",
        vec![Some(q), Some(present_key)],
        vec![score],
    ));
    (graph, mask, score)
}

/// The safe case the generalized classifier exists for: DeepSeek-V4's
/// decomposed `score = Q @ present_keyᵀ`; `Add(score, mask)`; last-axis
/// `Softmax` -- the decomposed-attention analogue of a fused `Attention`'s
/// internal padding neutralization. `score`'s length axis structurally derives
/// from the KV-cache-growth `Concat` above, so the mask may be frozen to
/// physical capacity: this must classify as capacity-safe under BOTH policies
/// (no `Shape(mask)` is consumed here, so static and decode-freeze predicates
/// agree).
#[test]
fn decomposed_add_over_kv_cache_growth_score_then_softmax_is_capacity_safe() {
    let (mut graph, mask, score) = decomposed_kv_growth_score_graph();
    let add = graph.create_named_value("add", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(score), Some(mask)],
        vec![add],
    ));
    let softmax = graph.create_named_value("softmax", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(3),
        "Softmax",
        vec![Some(add)],
        vec![softmax],
    ));
    graph.add_output(softmax);
    assert!(
        mask_binding_feeds_capacity_form_attention(&graph, mask),
        "a decomposed Add(score, mask) whose score derives from a KV-cache-growth \
         Concat, normalized by a last-axis Softmax, must be capacity-safe"
    );
    assert!(
        mask_binding_feeds_additive_causal_builder(&graph, mask),
        "the same graph must also hold under the weaker decode-freeze-safe policy"
    );
}

/// Opset-gating for the `Softmax` "axis absent" default: opset <= 12 defaults
/// `axis` to `1` with "coerce to 2D" semantics (merging every dim from `axis`
/// onward into one normalization group), not `-1`/last-axis-only. The exact
/// same graph as the safe case above, but pinned to opset 12 with no explicit
/// `axis` attribute, must therefore be rejected: this call site has no tensor
/// rank to confirm the coerced group is only the length axis.
#[test]
fn decomposed_add_then_softmax_with_absent_axis_at_old_opset_is_rejected() {
    let (mut graph, mask, score) = decomposed_kv_growth_score_graph();
    graph.set_opset_import(String::new(), 12);
    let add = graph.create_named_value("add", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(score), Some(mask)],
        vec![add],
    ));
    let softmax = graph.create_named_value("softmax", DataType::Float32, static_shape([1]));
    // No `axis` attribute set -- opset 12's implicit default is `1`, not `-1`.
    graph.insert_node(Node::new(
        NodeId(3),
        "Softmax",
        vec![Some(add)],
        vec![softmax],
    ));
    graph.add_output(softmax);
    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "a Softmax with no explicit axis attribute at opset <= 12 must NOT be treated as \
         last-axis-only neutralization (its default coerces to 2D at axis=1 instead)"
    );
}

/// Unsafe counterexample: "external width" — the `Add`'s other operand does
/// NOT derive from the KV-cache-growth `Concat` (it is an unrelated value with
/// no producer at all), even though the tail still normalizes with a last-axis
/// `Softmax`. Freezing the mask here would compare `max_len` against a value
/// still at its own, unrelated logical length, so this must be rejected.
#[test]
fn decomposed_add_over_foreign_width_score_is_rejected() {
    let (mut graph, mask, _kv_growth_score) = decomposed_kv_growth_score_graph();
    // A second, unrelated score with no KV-cache-growth provenance at all.
    let foreign_score =
        graph.create_named_value("foreign_score", DataType::Float32, static_shape([1]));
    let add = graph.create_named_value("add", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(foreign_score), Some(mask)],
        vec![add],
    ));
    let softmax = graph.create_named_value("softmax", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(3),
        "Softmax",
        vec![Some(add)],
        vec![softmax],
    ));
    graph.add_output(softmax);
    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "an Add whose other operand does not derive from a KV-cache-growth Concat \
         must NOT be classified capacity-safe, even with a trailing last-axis Softmax"
    );
}

/// Unsafe counterexample: "non-neutralized padded lanes" — the `Add`'s score
/// does correctly derive from the KV-cache-growth `Concat`, but the result
/// reaches a `MatMul` directly instead of a neutralizing `Softmax`. The
/// substitution's padded lanes are never forced to a neutral value before a
/// non-padding-aware consumer, so this must be rejected even though the `Add`
/// step itself would have been sound in isolation.
#[test]
fn decomposed_add_without_softmax_neutralization_is_rejected() {
    let (mut graph, mask, score) = decomposed_kv_growth_score_graph();
    let add = graph.create_named_value("add", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(score), Some(mask)],
        vec![add],
    ));
    // No Softmax: the additive bias feeds straight into another MatMul, so the
    // padded lanes are never neutralized before a non-padding-aware consumer.
    let w = graph.create_named_value("w", DataType::Float32, static_shape([1]));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(3),
        "MatMul",
        vec![Some(add), Some(w)],
        vec![out],
    ));
    graph.add_output(out);
    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "an Add(score, mask) that reaches a MatMul instead of a neutralizing Softmax \
         must NOT be classified capacity-safe"
    );
}

/// Unsafe counterexample: "wrong axis" — the same safe `Add`→`Softmax` shape as
/// [`decomposed_add_over_kv_cache_growth_score_then_softmax_is_capacity_safe`],
/// but `Softmax`'s `axis` attribute normalizes over axis `0` instead of the
/// last axis. Padding neutralization only happens along the length axis, so a
/// `Softmax` over any other axis must not be treated as a neutralizing sink.
#[test]
fn decomposed_add_then_softmax_over_wrong_axis_is_rejected() {
    let (mut graph, mask, score) = decomposed_kv_growth_score_graph();
    let add = graph.create_named_value("add", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(score), Some(mask)],
        vec![add],
    ));
    let softmax = graph.create_named_value("softmax", DataType::Float32, static_shape([1]));
    let mut softmax_node = Node::new(NodeId(3), "Softmax", vec![Some(add)], vec![softmax]);
    softmax_node
        .attributes
        .insert("axis".into(), Attribute::Int(0));
    graph.insert_node(softmax_node);
    graph.add_output(softmax);
    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "a Softmax normalizing over axis 0 (not the last axis) must NOT neutralize \
         the mask's padded lanes, so the binding must not be classified capacity-safe"
    );
}

/// Unsafe counterexample: "mixed consumer" via `Concat` — DeepSeek-V4's real
/// attention-sink pattern appends a fixed-size bias column onto the masked
/// score via `Concat` before `Softmax`. This poisons that pattern by making the
/// *other* `Concat` operand ALSO derive from the KV-cache-growth `Concat`
/// (instead of a structurally-independent initializer-derived bias), so the
/// two operands would not stay the same size once the mask is frozen — this
/// must be rejected.
#[test]
fn decomposed_concat_with_kv_growth_derived_other_operand_is_rejected() {
    let (mut graph, mask, score) = decomposed_kv_growth_score_graph();
    let add = graph.create_named_value("add", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(score), Some(mask)],
        vec![add],
    ));
    // The "sink bias" operand is poisoned: instead of an independent
    // initializer-derived value, it is itself read straight from `score`
    // (via a plain `Identity`, still reachable by `derives_from_kv_cache_
    // growth`'s unconditional-descent op set), so it is NOT structurally
    // independent of the mask-derived operand.
    let poisoned_bias =
        graph.create_named_value("poisoned_bias", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(4),
        "Cast",
        vec![Some(score)],
        vec![poisoned_bias],
    ));
    let concat = graph.create_named_value("concat", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(3),
        "Concat",
        vec![Some(add), Some(poisoned_bias)],
        vec![concat],
    ));
    let softmax = graph.create_named_value("softmax", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(5),
        "Softmax",
        vec![Some(concat)],
        vec![softmax],
    ));
    graph.add_output(softmax);
    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "a Concat whose other operand also derives from a KV-cache-growth Concat \
         must NOT be classified capacity-safe: the two operands would not stay the \
         same size once the mask is frozen"
    );
}

/// Safe counterpart to the previous test: the attention-sink `Concat`'s other
/// operand is a genuinely independent value (no producer at all, standing in
/// for an initializer-derived learned bias, as DeepSeek-V4's real `attn_sink`
/// is). This must remain capacity-safe -- proving the generalized `Concat` rule
/// still accepts the legitimate pattern it was designed for, not just reject
/// the poisoned one above.
#[test]
fn decomposed_concat_with_independent_sink_bias_is_capacity_safe() {
    let (mut graph, mask, score) = decomposed_kv_growth_score_graph();
    let add = graph.create_named_value("add", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(score), Some(mask)],
        vec![add],
    ));
    // A genuinely independent sink-bias operand: no producer node at all,
    // standing in for a value traced back to a graph initializer.
    let sink_bias = graph.create_named_value("attn_sink", DataType::Float32, static_shape([1]));
    let concat = graph.create_named_value("concat", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(3),
        "Concat",
        vec![Some(add), Some(sink_bias)],
        vec![concat],
    ));
    let softmax = graph.create_named_value("softmax", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(4),
        "Softmax",
        vec![Some(concat)],
        vec![softmax],
    ));
    graph.add_output(softmax);
    assert!(
        mask_binding_feeds_capacity_form_attention(&graph, mask),
        "a Concat whose other operand is structurally independent of any \
         KV-cache-growth Concat (e.g. an initializer-derived sink bias) must \
         remain capacity-safe"
    );
}

/// Builds `decomposed_kv_growth_score_graph`'s K-role cone (`Add(score,
/// mask)` -> `Softmax`) and extends it with a V-role: `Softmax` output ->
/// `MatMul(probs, present_value)`, where `present_value` is a *second*,
/// independent KV-cache-growth `Concat` (a distinct `past_value`/
/// `current_value` pair from the K-role's `past_key`/`current_key`). Returns
/// the graph, the mask, the K-role concat's `NodeId`, and the V-role concat's
/// `NodeId`, so tests can assert exactly which node identities the eligibility
/// scan reports.
fn decomposed_kv_growth_score_and_value_graph() -> (Graph, ValueId, NodeId, NodeId) {
    let (mut graph, mask, score) = decomposed_kv_growth_score_graph();
    let key_concat_id = NodeId(0);

    let add = graph.create_named_value("add", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(score), Some(mask)],
        vec![add],
    ));
    let softmax = graph.create_named_value("softmax", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(3),
        "Softmax",
        vec![Some(add)],
        vec![softmax],
    ));

    let past_value = graph.create_named_value("past_value", DataType::Float32, static_shape([1]));
    graph.add_input(past_value);
    let current_value =
        graph.create_named_value("current_value", DataType::Float32, static_shape([1]));
    let present_value =
        graph.create_named_value("present_value", DataType::Float32, static_shape([1]));
    let value_concat_id = NodeId(4);
    graph.insert_node(Node::new(
        value_concat_id,
        "Concat",
        vec![Some(past_value), Some(current_value)],
        vec![present_value],
    ));
    graph.add_output(present_value);

    let out = graph.create_named_value("out", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(5),
        "MatMul",
        vec![Some(softmax), Some(present_value)],
        vec![out],
    ));
    graph.add_output(out);

    (graph, mask, key_concat_id, value_concat_id)
}

/// The S3 capacity-emission entry point: [`kv_capacity_write_eligible_concats`]
/// must report BOTH the K-role concat (reached via the `Add` "score-role" rule
/// already proven by #1838's mask-cone walk) and the V-role concat (reached
/// via the new forward `Softmax` -> `MatMul` walk) for the same decomposed
/// attention cone, not just one or the other.
#[test]
fn kv_capacity_eligible_concats_includes_both_score_and_value_role() {
    let (graph, _mask, key_concat_id, value_concat_id) =
        decomposed_kv_growth_score_and_value_graph();
    let eligible = kv_capacity_write_eligible_concats(&graph);
    assert!(
        eligible.contains(&key_concat_id),
        "the K-role (score) KV-cache-growth Concat must be eligible: {eligible:?}"
    );
    assert!(
        eligible.contains(&value_concat_id),
        "the V-role (value) KV-cache-growth Concat must be eligible: {eligible:?}"
    );
    assert_eq!(
        eligible.len(),
        2,
        "exactly the two KV-cache-growth Concats in this cone should be eligible, got {eligible:?}"
    );
}

/// Counterexample: a `MatMul` reachable from a proven-safe `Softmax` sink, but
/// whose *other* operand does NOT derive from any KV-cache-growth `Concat`
/// (e.g. a static weight/value with no producer at all). The value-role rule
/// must not spuriously invent eligibility here — the eligible set stays
/// exactly the K-role concat.
#[test]
fn kv_capacity_eligible_concats_excludes_matmul_with_foreign_value_operand() {
    let (mut graph, _mask, score) = decomposed_kv_growth_score_graph();
    let mask = graph
        .inputs()
        .first()
        .copied()
        .expect("mask is graph input 0");
    let add = graph.create_named_value("add", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(score), Some(mask)],
        vec![add],
    ));
    let softmax = graph.create_named_value("softmax", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(3),
        "Softmax",
        vec![Some(add)],
        vec![softmax],
    ));
    // A "V" operand with no KV-cache-growth provenance at all.
    let foreign_value =
        graph.create_named_value("foreign_value", DataType::Float32, static_shape([1]));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(4),
        "MatMul",
        vec![Some(softmax), Some(foreign_value)],
        vec![out],
    ));
    graph.add_output(out);

    let eligible = kv_capacity_write_eligible_concats(&graph);
    assert_eq!(
        eligible,
        std::iter::once(NodeId(0)).collect(),
        "only the K-role concat should be eligible when the MatMul's other operand \
         has no KV-cache-growth provenance: {eligible:?}"
    );
}

/// A mask cone that fails the underlying capacity-safety proof entirely (the
/// "external width" counterexample) must report zero eligible concats, even
/// though a KV-cache-growth `Concat` exists in the graph: eligibility must
/// never be granted independent of the proof it is a byproduct of.
#[test]
fn kv_capacity_eligible_concats_is_empty_when_mask_cone_is_rejected() {
    let (mut graph, mask, _kv_growth_score) = decomposed_kv_growth_score_graph();
    let foreign_score =
        graph.create_named_value("foreign_score", DataType::Float32, static_shape([1]));
    let add = graph.create_named_value("add", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(foreign_score), Some(mask)],
        vec![add],
    ));
    let softmax = graph.create_named_value("softmax", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(3),
        "Softmax",
        vec![Some(add)],
        vec![softmax],
    ));
    graph.add_output(softmax);

    let eligible = kv_capacity_write_eligible_concats(&graph);
    assert!(
        eligible.is_empty(),
        "a rejected mask cone must contribute zero eligible concats: {eligible:?}"
    );
}

/// A minimal test-double `ExecutionProvider` for exercising
/// [`rewrite_kv_capacity_appends`] in isolation: it wraps a real
/// `CpuExecutionProvider` for everything (so `supports_op` still gives
/// truthful answers for ordinary ops, `Graph::validate()`-adjacent behavior
/// stays realistic, etc.), and overrides only the one decision this pass
/// actually asks of an EP — whether `pkg.nxrt._private::KvCacheCapacityAppend` is
/// supported — via a constructor flag. This directly models the real
/// contract: CPU (accept = false) leaves every candidate Concat untouched;
/// CUDA (accept = true) is the only EP that has ever registered the kernel.
struct KvCapacityAppendTestEp {
    cpu: CpuExecutionProvider,
    accept_capacity_append: bool,
}

impl KvCapacityAppendTestEp {
    fn new(accept_capacity_append: bool) -> Self {
        let mut cpu = CpuExecutionProvider::new().unwrap();
        cpu.initialize(&EpConfig::default()).unwrap();
        Self {
            cpu,
            accept_capacity_append,
        }
    }
}

impl ExecutionProvider for KvCapacityAppendTestEp {
    fn name(&self) -> &str {
        "kv_capacity_append_test_ep"
    }

    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }

    fn device_id(&self) -> nxrt_ir::DeviceId {
        nxrt_ir::DeviceId::cpu()
    }

    fn initialize(&mut self, _config: &EpConfig) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        if op.domain() == "pkg.nxrt._private" && op.op_type == "KvCacheCapacityAppend" {
            return if self.accept_capacity_append {
                KernelMatch::Supported {
                    workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
                    cost: Cost::ZERO,
                    required_input_layouts: None,
                    output_layouts: vec![TensorLayout::contiguous(); op.outputs().len()],
                }
            } else {
                KernelMatch::unsupported(
                    "test EP does not register pkg.nxrt._private::KvCacheCapacityAppend",
                )
            };
        }
        self.cpu
            .supports_op(op, opset, shapes, input_dtypes, layouts)
    }

    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        self.cpu.get_kernel(op, shapes, opset)
    }

    fn allocate(&self, size: usize, alignment: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        self.cpu.allocate(size, alignment)
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        self.cpu.deallocate(buffer)
    }

    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.cpu.copy(src, dst, size)
    }

    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<Fence> {
        self.cpu.copy_async(src, dst, size)
    }

    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.cpu.sync()
    }
}

/// Rewrites a KV-cache-growth `Concat` node's `past`/`current`/`present`
/// operand shapes to a realistic rank-4 `[batch, heads, capacity/1,
/// head_dim]` physical layout and stamps its mandatory `axis` attribute to
/// `2` (the sequence axis) — the shape/axis precondition
/// [`rewrite_kv_capacity_appends`] now requires before it will rewrite a
/// candidate `Concat` (see that function's axis-normalization comment). The
/// rest of the cone (`mask`/`score`/`softmax`/etc.) is deliberately left at
/// its placeholder rank-1 `[1]` shape: the classifier's proof and the pass's
/// other preconditions are purely topological and never inspect those
/// shapes, so only the two values this new gate actually reads need to carry
/// realistic ranks.
fn shape_kv_growth_concat_as_rank4_axis2(graph: &mut Graph, concat_id: NodeId) {
    let node = graph.node(concat_id);
    let axis = 2;
    let past = node.inputs()[0].expect("KV-growth Concat must have a past operand");
    let current = node.inputs()[1].expect("KV-growth Concat must have a current operand");
    let present = node.outputs()[0].expect("Concat output must be present");
    graph.value_mut(past).set_shape(static_shape([1, 2, 4, 8]));
    graph
        .value_mut(current)
        .set_shape(static_shape([1, 2, 1, 8]));
    graph
        .value_mut(present)
        .set_shape(static_shape([1, 2, 4, 8]));
    graph
        .node_mut(concat_id)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(axis));
}

/// Adds a `position_ids` graph input to
/// [`decomposed_kv_growth_score_and_value_graph`]'s cone — the load-bearing
/// signal [`rewrite_kv_capacity_appends`] requires before it will even run
/// the classifier — and shapes both KV-growth `Concat`s (see
/// [`shape_kv_growth_concat_as_rank4_axis2`]) to satisfy the rewrite's
/// rank-4/axis-2 precondition. Returns the same tuple plus the new value id.
fn decomposed_kv_growth_cone_with_position_ids() -> (Graph, NodeId, NodeId, ValueId) {
    let (mut graph, _mask, key_concat_id, value_concat_id) =
        decomposed_kv_growth_score_and_value_graph();
    shape_kv_growth_concat_as_rank4_axis2(&mut graph, key_concat_id);
    shape_kv_growth_concat_as_rank4_axis2(&mut graph, value_concat_id);
    let position_ids =
        graph.create_named_value("position_ids", DataType::Int64, static_shape([1, 1]));
    graph.add_input(position_ids);
    (graph, key_concat_id, value_concat_id, position_ids)
}

/// The core positive case: given a cone with both a K-role and a V-role
/// KV-cache-growth `Concat` (both proven eligible by the classifier), a
/// `position_ids` input, and an EP that accepts the new op, both Concats must
/// be rewritten in place into `pkg.nxrt._private::KvCacheCapacityAppend` — same
/// `NodeId`, inputs `[past, current, position_ids]`, output unchanged — and
/// the `pkg.nxrt._private` opset-import must be recorded.
#[test]
fn rewrite_kv_capacity_appends_rewrites_every_eligible_concat_when_ep_supports_the_op() {
    let (mut graph, key_concat_id, value_concat_id, position_ids) =
        decomposed_kv_growth_cone_with_position_ids();
    let ep = KvCapacityAppendTestEp::new(true);

    let rewritten = rewrite_kv_capacity_appends(&mut graph, &ep);

    assert!(rewritten, "an eligible cone with a supporting EP must fire");
    for (id, expected_past_name, expected_current_name) in [
        (key_concat_id, "past_key", "current_key"),
        (value_concat_id, "past_value", "current_value"),
    ] {
        let node = graph.node(id);
        assert_eq!(
            node.domain(),
            "pkg.nxrt._private",
            "node {id:?} must be re-domained"
        );
        assert_eq!(
            node.op_type, "KvCacheCapacityAppend",
            "node {id:?} must be re-typed"
        );
        assert_eq!(node.inputs().len(), 3, "node {id:?} must gain position_ids");
        let past = node.inputs()[0].expect("past operand must survive");
        let current = node.inputs()[1].expect("current operand must survive");
        assert_eq!(
            graph.value(past).name.as_deref(),
            Some(expected_past_name),
            "node {id:?}'s past operand must be preserved exactly"
        );
        assert_eq!(
            graph.value(current).name.as_deref(),
            Some(expected_current_name),
            "node {id:?}'s current operand must be preserved exactly"
        );
        assert_eq!(
            node.inputs()[2],
            Some(position_ids),
            "node {id:?}'s third input must be the graph's position_ids value"
        );
        assert_eq!(node.outputs().len(), 1);
    }
    assert_eq!(
        graph.opset_imports().get("pkg.nxrt._private"),
        Some(&1),
        "the pkg.nxrt._private opset-import must be recorded once a rewrite fires"
    );
    assert!(
        graph.validate().is_ok(),
        "the rewritten graph must remain structurally valid: {:?}",
        graph.validate().err()
    );
}

/// The eligibility classifier proves the KV-growth `Concat`'s output
/// *provenance* is safe — it never inspects which axis the concatenation
/// grows on. A `Concat` that structurally matched but grows on an axis other
/// than 2 (of a rank-4 `[batch, heads, seq, head_dim]` layout) is not one
/// `pkg.nxrt._private::KvCacheCapacityAppend`'s kernel understands (it hardcodes axis
/// 2), so the rewrite must decline it and leave the original, axis-generic
/// `Concat` completely untouched — never silently write into the wrong
/// physical dimension. Covers both an explicit non-2 axis and a negative
/// axis that normalizes away from 2.
#[test]
fn rewrite_kv_capacity_appends_is_a_no_op_when_concat_axis_is_not_the_sequence_axis() {
    for wrong_axis in [1_i64, -1_i64] {
        let (mut graph, key_concat_id, value_concat_id, _position_ids) =
            decomposed_kv_growth_cone_with_position_ids();
        graph
            .node_mut(key_concat_id)
            .attributes_mut()
            .insert("axis".into(), Attribute::Int(wrong_axis));
        let ep = KvCapacityAppendTestEp::new(true);

        // The pass legitimately still fires overall (the unrelated,
        // correctly-shaped value-role Concat below is rewritten), so this
        // test asserts on the per-node outcome, not the pass's aggregate
        // "did anything change" return value.
        rewrite_kv_capacity_appends(&mut graph, &ep);

        assert_eq!(
            graph.node(key_concat_id).op_type,
            "Concat",
            "the wrong-axis Concat must remain untouched for axis={wrong_axis}"
        );
        // The unrelated, correctly-axis-2 value-role Concat in the same graph
        // is unaffected by the key-role node's axis being wrong — this is a
        // per-node structural gate, not an all-or-nothing graph veto.
        assert_eq!(
            graph.node(value_concat_id).op_type,
            "KvCacheCapacityAppend",
            "an unrelated correctly-shaped Concat must still be rewritten for axis={wrong_axis}"
        );
    }
}

/// The same axis precondition also declines a `Concat` whose `past`/`present`
/// operands are not rank 4 at all (e.g. a rank-3 layout with no separate
/// heads axis) — there is no well-defined "axis 2 of a 4-D physical layout"
/// to even ask about, so the rewrite must leave it as a plain `Concat`
/// regardless of what its `axis` attribute says.
#[test]
fn rewrite_kv_capacity_appends_is_a_no_op_when_past_is_not_rank4() {
    let (mut graph, key_concat_id, value_concat_id, _position_ids) =
        decomposed_kv_growth_cone_with_position_ids();
    let past = graph.node(key_concat_id).inputs()[0].unwrap();
    let present = graph.node(key_concat_id).outputs()[0].expect("Concat output must be present");
    graph.value_mut(past).set_shape(static_shape([2, 4, 8]));
    graph.value_mut(present).set_shape(static_shape([2, 4, 8]));
    let ep = KvCapacityAppendTestEp::new(true);

    // As above: the sibling value-role Concat is still rank-4/axis-2 and is
    // legitimately rewritten, so only the per-node outcome is asserted.
    rewrite_kv_capacity_appends(&mut graph, &ep);

    assert_eq!(
        graph.node(key_concat_id).op_type,
        "Concat",
        "a rank-3 past operand must never be rewritten regardless of its axis attribute"
    );
    assert_eq!(
        graph.node(value_concat_id).op_type,
        "KvCacheCapacityAppend",
        "an unrelated correctly rank-4 value-role Concat must still be rewritten"
    );
}

/// The capability gate: the exact same eligible cone, but the EP does not
/// support the new op (modeling every EP except CUDA today, e.g. CPU). Every
/// candidate Concat must be left completely untouched, and no `pkg.nxrt._private`
/// opset-import may be introduced — this is what makes the pass a
/// capability-gated rewrite instead of a model/op allowlist that assumes the
/// kernel always exists.
#[test]
fn rewrite_kv_capacity_appends_is_a_no_op_when_ep_does_not_support_the_op() {
    let (mut graph, key_concat_id, value_concat_id, _position_ids) =
        decomposed_kv_growth_cone_with_position_ids();
    let ep = KvCapacityAppendTestEp::new(false);

    let rewritten = rewrite_kv_capacity_appends(&mut graph, &ep);

    assert!(
        !rewritten,
        "a non-supporting EP must leave the pass a no-op"
    );
    for id in [key_concat_id, value_concat_id] {
        let node = graph.node(id);
        assert!(
            node.is_default_domain(),
            "node {id:?} must remain default-domain when the EP has no kernel"
        );
        assert_eq!(
            node.op_type, "Concat",
            "node {id:?} must remain a plain Concat when the EP has no kernel"
        );
    }
    assert!(
        !graph.opset_imports().contains_key("pkg.nxrt._private"),
        "no pkg.nxrt._private opset-import may be introduced when nothing was rewritten"
    );
}

/// A supporting EP does not matter if the graph has no `position_ids` input
/// at all (e.g. an encoder-style export, or any graph that never threads
/// position ids): the rewrite has nothing to bind its third operand to, so it
/// must bail before even consulting the classifier, leaving every Concat
/// untouched.
#[test]
fn rewrite_kv_capacity_appends_is_a_no_op_without_a_position_ids_input() {
    let (mut graph, _mask, key_concat_id, value_concat_id) =
        decomposed_kv_growth_score_and_value_graph();
    assert!(
        graph
            .inputs()
            .iter()
            .all(|&v| graph.value(v).name.as_deref() != Some("position_ids")),
        "precondition: this graph must have no position_ids input"
    );
    let ep = KvCapacityAppendTestEp::new(true);

    let rewritten = rewrite_kv_capacity_appends(&mut graph, &ep);

    assert!(
        !rewritten,
        "a graph with no position_ids input must never be rewritten, \
         regardless of EP support"
    );
    for id in [key_concat_id, value_concat_id] {
        assert_eq!(graph.node(id).op_type, "Concat");
    }
}

/// A supporting EP and a present `position_ids` input do not matter if the
/// classifier itself rejects the cone (the "external width" counterexample):
/// eligibility must always flow through the classifier's own proof, never be
/// granted merely because a `Concat` and `position_ids` happen to coexist in
/// the graph.
#[test]
fn rewrite_kv_capacity_appends_is_a_no_op_when_classifier_rejects_the_cone() {
    let (mut graph, mask, _kv_growth_score) = decomposed_kv_growth_score_graph();
    let foreign_score =
        graph.create_named_value("foreign_score", DataType::Float32, static_shape([1]));
    let add = graph.create_named_value("add", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(foreign_score), Some(mask)],
        vec![add],
    ));
    let softmax = graph.create_named_value("softmax", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(3),
        "Softmax",
        vec![Some(add)],
        vec![softmax],
    ));
    graph.add_output(softmax);
    let position_ids = graph.create_named_value("position_ids", DataType::Int64, static_shape([1]));
    graph.add_input(position_ids);
    assert!(
        kv_capacity_write_eligible_concats(&graph).is_empty(),
        "precondition: the classifier must reject this cone"
    );
    let ep = KvCapacityAppendTestEp::new(true);

    let rewritten = rewrite_kv_capacity_appends(&mut graph, &ep);

    assert!(
        !rewritten,
        "a classifier-rejected cone must never be rewritten, even with a \
         supporting EP and a position_ids input present"
    );
    assert_eq!(graph.node(NodeId(0)).op_type, "Concat");
}

#[test]
fn mask_builder_without_capacity_attention_is_rejected() {
    use nxrt_ir::static_shape;
    // A mask cone that reaches no `Attention` at all (only a Cast to a graph
    // output) must not be classified padded-safe: there is no capacity-form
    // consumer, so the mask keeps exposing its logical valid length.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sh = || static_shape([1]);
    let mask = graph.create_named_value("attention_mask", DataType::Int64, sh());
    graph.add_input(mask);
    let cast = graph.create_named_value("cast", DataType::Float32, sh());
    graph.insert_node(Node::new(NodeId(0), "Cast", vec![Some(mask)], vec![cast]));
    graph.add_output(cast);
    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "a mask cone reaching no capacity-form Attention is not padded-safe"
    );
}

#[test]
fn mask_feeding_only_shape_is_not_padded_capacity_via_topology() {
    use nxrt_ir::static_shape;
    // A mask that reaches no capacity-form Attention (only Shape) is not blessed by
    // the topology path: `reached_attention` stays false.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sh = || static_shape([1]);
    let mask = graph.create_named_value("attention_mask", DataType::Int64, sh());
    graph.add_input(mask);
    let shp = graph.create_named_value("shp", DataType::Int64, sh());
    graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(mask)], vec![shp]));
    graph.add_output(shp);
    assert!(!mask_binding_feeds_capacity_form_attention(&graph, mask));
}

#[test]
fn mask_feeding_non_builder_consumer_is_rejected() {
    use nxrt_ir::static_shape;
    // A mask consumed by an arbitrary op (here MatMul) that is neither a shape read,
    // a builder op, nor a capacity-form Attention input disqualifies the binding.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sh = || static_shape([1]);
    let mask = graph.create_named_value("attention_mask", DataType::Float32, sh());
    graph.add_input(mask);
    let w = graph.create_named_value("w", DataType::Float32, sh());
    let mm = graph.create_named_value("mm", DataType::Float32, sh());
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(mask), Some(w)],
        vec![mm],
    ));
    graph.add_output(mm);
    assert!(!mask_binding_feeds_capacity_form_attention(&graph, mask));
}

#[test]
fn mask_builder_to_attention_without_past_kv_is_rejected() {
    use nxrt_ir::static_shape;
    // A masked, non-causal default-domain `Attention` with only q/k/v/mask (no
    // past_key/past_value KV binding at inputs 4/5) is NOT a capacity-form leaf:
    // the CUDA `Attention` kernel's fixed-capacity append contract requires both
    // past caches. The cone must reach no valid capacity-form Attention, so the
    // mask keeps exposing its logical valid length.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sh = || static_shape([1]);
    let mask = graph.create_named_value("attention_mask", DataType::Int64, sh());
    graph.add_input(mask);
    let q = graph.create_named_value("q", DataType::Float32, sh());
    let cast = graph.create_named_value("cast", DataType::Float32, sh());
    graph.insert_node(Node::new(NodeId(0), "Cast", vec![Some(mask)], vec![cast]));
    // Attention with q/k/v/mask only — no KV cache at inputs 4/5.
    let attn = graph.create_named_value("attn", DataType::Float32, sh());
    graph.insert_node(Node::new(
        NodeId(1),
        "Attention",
        vec![Some(q), Some(q), Some(q), Some(cast)],
        vec![attn],
    ));
    graph.add_output(attn);
    // Sanity: the leaf classifier itself rejects the KV-less Attention.
    let kvless = graph.node(NodeId(1));
    assert!(
        !is_capacity_form_attention_mask_input(kvless, 3),
        "an Attention without past_key/past_value is not a capacity-form leaf"
    );
    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "a mask cone reaching only a KV-less Attention must not be padded-safe"
    );
}

// Build the DeepSeek-V2-Lite additive causal-mask builder cone with SYMBOLIC
// shapes (the MLA / HF-causal-mask topology), so the mask/bias length symbol is
// visible to the capture classifier. Returns the graph, the `attention_mask`
// binding, the mask/bias length symbol, and the capacity-form `Attention` node.
fn v2lite_symbolic_mask_graph() -> (Graph, ValueId, SymbolId, Node) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    // The mask / total-sequence length axis (the symbol whose non-pinning keeps
    // the whole cone + Attention eager). Lives on the mask input and its cone,
    // NOT on any KV slot.
    let seq = graph.create_symbol(None);
    let m2 = |b, s| vec![sym(b), sym(s)];
    let m3 = |b, s| vec![sym(b), st(1), sym(s)];

    let mask = graph.create_named_value("attention_mask", DataType::Int64, m2(batch, seq));
    graph.add_input(mask);
    let cumsum = graph.create_named_value("cumsum", DataType::Int64, m2(batch, seq));
    graph.insert_node(Node::new(
        NodeId(0),
        "CumSum",
        vec![Some(mask)],
        vec![cumsum],
    ));
    let unsq0 = graph.create_named_value("unsq0", DataType::Int64, m3(batch, seq));
    graph.insert_node(Node::new(
        NodeId(1),
        "Unsqueeze",
        vec![Some(cumsum)],
        vec![unsq0],
    ));
    let ge = graph.create_named_value("ge", DataType::Bool, m3(batch, seq));
    graph.insert_node(Node::new(
        NodeId(2),
        "GreaterOrEqual",
        vec![Some(unsq0)],
        vec![ge],
    ));
    let unsq1 = graph.create_named_value("unsq1", DataType::Int64, m3(batch, seq));
    graph.insert_node(Node::new(
        NodeId(3),
        "Unsqueeze",
        vec![Some(mask)],
        vec![unsq1],
    ));
    let padbool = graph.create_named_value("padbool", DataType::Bool, m3(batch, seq));
    graph.insert_node(Node::new(
        NodeId(4),
        "Cast",
        vec![Some(unsq1)],
        vec![padbool],
    ));
    let and = graph.create_named_value("and", DataType::Bool, m3(batch, seq));
    graph.insert_node(Node::new(
        NodeId(5),
        "And",
        vec![Some(ge), Some(padbool)],
        vec![and],
    ));
    let where_o = graph.create_named_value("where", DataType::Float32, m3(batch, seq));
    graph.insert_node(Node::new(
        NodeId(6),
        "Where",
        vec![Some(and)],
        vec![where_o],
    ));
    let cast_o = graph.create_named_value("cast", DataType::Float32, m3(batch, seq));
    graph.insert_node(Node::new(
        NodeId(7),
        "Cast",
        vec![Some(where_o)],
        vec![cast_o],
    ));
    let bias = graph.create_named_value(
        "mask_bias",
        DataType::Float32,
        vec![sym(batch), st(1), st(1), sym(seq)],
    );
    graph.insert_node(Node::new(
        NodeId(8),
        "Unsqueeze",
        vec![Some(cast_o)],
        vec![bias],
    ));

    // Capacity-form `Attention` consuming the additive bias (input 3) with past
    // KV bindings at inputs 4/5.
    let q = graph.create_named_value("q", DataType::Float32, vec![sym(batch), st(1), st(256)]);
    let attn =
        graph.create_named_value("attn", DataType::Float32, vec![sym(batch), st(1), st(256)]);
    let node = capacity_form_attention(10, q, bias, attn);
    graph.insert_node(node.clone());
    graph.add_output(attn);
    (graph, mask, seq, node)
}

#[test]
fn freeze_safe_mask_symbols_are_collected_and_admit_the_attention() {
    // The DeepSeek-V2-Lite decode-freeze-safe mask/bias length symbol is NOT a
    // KV-slot symbol, so `collect_capacity_pinned_kv_symbols` misses it and it
    // keeps the whole causal-mask cone + every Attention that consumes the bias
    // eager. `collect_freeze_safe_mask_symbols` recovers it, and pinning it makes
    // the Attention capture-eligible.
    let (mut graph, mask, seq, attn) = v2lite_symbolic_mask_graph();

    // Precondition: this binding is classified decode-freeze-safe.
    assert!(
        mask_binding_feeds_additive_causal_builder(&graph, mask),
        "the symbolic v2lite mask cone must be decode-freeze-safe"
    );

    // Make the mask/bias length symbol disqualifying (as inference minting does
    // for the real model) so the Attention is baseline-eager on its bias edge.
    graph.symbol_opaque.push(seq);
    let baseline = compute_capture_disqualifying_symbols(&graph);
    assert!(
        baseline.contains(&seq),
        "the mask/bias length symbol must be disqualifying baseline, got {baseline:?}"
    );
    assert!(
        !node_capture_seq_independent(&graph, &attn, &baseline),
        "without the pin the bias-consuming Attention must stay eager"
    );

    // The KV-slot pin alone does NOT recover the mask/bias symbol.
    let kv_pinned = collect_capacity_pinned_kv_symbols(&graph);
    assert!(
        !kv_pinned.contains(&seq),
        "the mask/bias symbol lives off the KV slots, so the KV pin must miss it, got {kv_pinned:?}"
    );

    // The freeze-safe mask collector recovers it.
    let mask_pinned = collect_freeze_safe_mask_symbols(&graph);
    assert!(
        mask_pinned.contains(&seq),
        "collect_freeze_safe_mask_symbols must recover the mask/bias length symbol, got {mask_pinned:?}"
    );

    // Pinning it excludes it from the disqualifying set and admits the Attention.
    let mut pinned = kv_pinned;
    pinned.extend(mask_pinned);
    let pinned_set = compute_capture_disqualifying_symbols_excluding(&graph, &pinned);
    assert!(
        !pinned_set.contains(&seq),
        "the pinned mask/bias symbol must be excluded from the disqualifying set, got {pinned_set:?}"
    );
    assert!(
        node_capture_seq_independent(&graph, &attn, &pinned_set),
        "with the freeze-safe mask pin the Attention must be capture-eligible"
    );

    // Idempotent.
    assert_eq!(
        collect_freeze_safe_mask_symbols(&graph),
        collect_freeze_safe_mask_symbols(&graph),
    );
}

#[test]
fn freeze_safe_mask_symbols_empty_for_non_freeze_safe_masks() {
    // GLM-5.2's indexer mixes the mask into a logical-width score via `Add` (not
    // an additive-mask-builder op), so the cone is NOT decode-freeze-safe and no
    // symbol is collected — the mask keeps exposing its logical length every step
    // and its symbol must never be pinned into capture.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sym = Dim::Symbolic;
    let batch = graph.create_symbol(None);
    let seq = graph.create_symbol(None);
    let sh = |b, s| vec![sym(b), sym(s)];
    let mask = graph.create_named_value("attention_mask", DataType::Int64, sh(batch, seq));
    graph.add_input(mask);
    let score = graph.create_named_value("indexer_score", DataType::Float32, sh(batch, seq));
    let cast = graph.create_named_value("cast", DataType::Float32, sh(batch, seq));
    graph.insert_node(Node::new(NodeId(0), "Cast", vec![Some(mask)], vec![cast]));
    let add = graph.create_named_value("add", DataType::Float32, sh(batch, seq));
    graph.insert_node(Node::new(
        NodeId(1),
        "Add",
        vec![Some(cast), Some(score)],
        vec![add],
    ));
    graph.add_output(add);
    assert!(
        !mask_binding_feeds_additive_causal_builder(&graph, mask),
        "the GLM indexer Add cone must NOT be decode-freeze-safe"
    );
    assert!(
        collect_freeze_safe_mask_symbols(&graph).is_empty(),
        "a non-freeze-safe mask must contribute no pinned symbols"
    );
}

#[test]
fn mask_binding_that_is_graph_output_is_rejected() {
    use nxrt_ir::static_shape;
    // The mask binding itself is ALSO a graph output while feeding the builder to
    // a capacity-form Attention. Freezing it to physical width would leak the
    // padded `max_len` into the output escape, so the root must be rejected too.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sh = || static_shape([1]);
    let mask = graph.create_named_value("attention_mask", DataType::Int64, sh());
    graph.add_input(mask);
    let q = graph.create_named_value("q", DataType::Float32, sh());
    let bool_mask = graph.create_named_value("attn_mask_bool", DataType::Bool, sh());
    graph.insert_node(Node::new(
        NodeId(0),
        "Cast",
        vec![Some(mask)],
        vec![bool_mask],
    ));
    let attn = graph.create_named_value("attn", DataType::Float32, sh());
    graph.insert_node(capacity_form_attention(1, q, bool_mask, attn));
    graph.add_output(attn);
    // The mask binding escapes as a graph output as well.
    graph.add_output(mask);
    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "a mask binding that is itself a graph output must not be padded-safe"
    );
}

struct WeightDeliveryKernel {
    deliveries: Arc<std::sync::Mutex<Vec<&'static str>>>,
    workspace_bytes: u64,
    workspace_bytes_per_row: u64,
}

impl WeightDeliveryKernel {
    fn copy_bytes(bytes: &[u8], output: &mut TensorMut<'_>) -> nxrt_ep_api::Result<()> {
        if bytes.len() != output.byte_size() {
            return Err(EpError::KernelFailed(
                "test output byte count mismatch".into(),
            ));
        }
        // SAFETY: the executor bounds-checked and exclusively borrowed the
        // output allocation, which is exactly `output.byte_size()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), output.data.0.cast::<u8>(), bytes.len());
        }
        Ok(())
    }
}

impl Kernel for WeightDeliveryKernel {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspacePreparation> {
        let rows = inputs
            .first()
            .and_then(|input| input.shape.first())
            .copied()
            .unwrap_or(1) as u64;
        let bytes = if self.workspace_bytes_per_row == 0 {
            self.workspace_bytes
        } else {
            self.workspace_bytes_per_row
                .checked_mul(rows)
                .ok_or_else(|| EpError::KernelFailed("test workspace overflow".into()))?
        };
        Ok(nxrt_ep_api::WorkspacePreparation::Ready(
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(bytes),
                alignment: if rows >= 4 { 512 } else { 256 },
                lifetime: WorkspaceLifetime::SessionPersistent,
            },
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        self.deliveries.lock().unwrap().push("resident");
        let bytes = unsafe {
            std::slice::from_raw_parts(inputs[0].data_ptr::<u8>(), inputs[0].byte_size())
        };
        Self::copy_bytes(bytes, &mut outputs[0])
    }

    fn execute_with_inputs(
        &self,
        inputs: &[KernelInput<'_>],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        let workspace = kernel_execution_context.workspace();

        match &inputs[0] {
            KernelInput::Tensor(view) => self.execute(std::slice::from_ref(view), outputs),
            KernelInput::Weight(handle) => {
                self.deliveries.lock().unwrap().push("lazy");
                let NegotiatedWeight::Lazy(lazy) =
                    handle.negotiate(&ExecutionProviderCapabilities::nxrt_weight_paging())?
                else {
                    return Err(EpError::KernelFailed(
                        "nxrt test EP expected a lazy WeightHandle".into(),
                    ));
                };
                let resident = lazy.materialize()?;
                let rows = resident.shape.first().copied().unwrap_or(1) as u64;
                let required = if self.workspace_bytes_per_row == 0 {
                    self.workspace_bytes
                } else {
                    rows.checked_mul(self.workspace_bytes_per_row).unwrap()
                } as usize;
                if required != 0 {
                    let workspace = workspace.ok_or_else(|| {
                        EpError::KernelFailed(
                            "lazy test kernel requires its prepared workspace".into(),
                        )
                    })?;
                    if workspace.bytes() < required || resident.bytes().len() > required {
                        return Err(EpError::KernelFailed(format!(
                            "lazy test kernel needs {required} workspace bytes, received {}",
                            workspace.bytes()
                        )));
                    }
                    // SAFETY: the enclosing executor exclusively lends this Host
                    // workspace; both the source and output extents are checked.
                    let scratch = unsafe {
                        std::slice::from_raw_parts_mut(workspace.ptr().0.cast::<u8>(), required)
                    };
                    scratch[..resident.bytes().len()].copy_from_slice(resident.bytes());
                    return Self::copy_bytes(&scratch[..resident.bytes().len()], &mut outputs[0]);
                }
                assert!(workspace.is_none());
                Self::copy_bytes(resident.bytes(), &mut outputs[0])
            }
        }
    }
}

struct WorkspaceOnlyKernel {
    bytes: u64,
}

impl Kernel for WorkspaceOnlyKernel {
    fn workspace_requirement(
        &self,
        _inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspacePreparation> {
        Ok(nxrt_ep_api::WorkspacePreparation::Ready(
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(self.bytes),
                alignment: 256,
                lifetime: WorkspaceLifetime::SessionPersistent,
            },
        ))
    }

    fn execute(
        &self,
        _inputs: &[TensorView],
        _outputs: &mut [TensorMut],
    ) -> nxrt_ep_api::Result<()> {
        Err(EpError::KernelFailed(
            "test workspace-only kernel requires prepared workspace".into(),
        ))
    }

    fn execute_in_context(
        &self,
        _inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        let workspace = kernel_execution_context.workspace();

        let workspace =
            workspace.ok_or_else(|| EpError::KernelFailed("missing test workspace".into()))?;
        if workspace.bytes() < self.bytes as usize {
            return Err(EpError::KernelFailed(
                "test workspace was undersized".into(),
            ));
        }
        unsafe {
            std::ptr::write_bytes(outputs[0].data.0.cast::<u8>(), 0, outputs[0].byte_size());
        }
        Ok(())
    }
}

fn test_selected_node_contracts(
    graph: &Graph,
    provider: &dyn ExecutionProvider,
) -> HashMap<NodeId, super::build::SelectedNodeContract> {
    super::build::resolve_selected_node_contracts(graph, provider).unwrap()
}

type NativeDeliveryQuery = (String, String, u64, usize);

#[derive(Clone, Copy)]
struct GraphMappingWitness {
    region: nxrt_ep_api::ExternalMmapRegion,
    pointer: usize,
}

/// The graph adapter must receive the same live host view as the leaf kernel.
/// Actual numerical work and workspace planning remain with the real CPU kernel.
struct MappedGraphKernel {
    inner: Box<dyn Kernel>,
    source: GraphMappingWitness,
    observations: Arc<std::sync::Mutex<Vec<&'static str>>>,
}
impl Kernel for MappedGraphKernel {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspacePreparation> {
        self.inner.workspace_requirement(inputs, outputs)
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        output_metadata: &[nxrt_ep_api::OutputMetadata<'_>],
        cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        self.inner.workspace_requirement_for_execution(
            inputs,
            outputs,
            metadata,
            output_metadata,
            cached,
        )
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        self.check_mapping(inputs);
        self.inner.execute(inputs, outputs)
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        self.check_mapping(inputs);
        self.inner.execute_in_context(inputs, outputs, context)
    }
}
impl MappedGraphKernel {
    fn check_mapping(&self, inputs: &[TensorView]) {
        assert_eq!(inputs.len(), 2);
        assert_eq!(
            inputs[1].backing,
            nxrt_ep_api::TensorBacking::ExternalMmap(self.source.region)
        );
        assert_eq!(inputs[1].data_ptr::<u8>() as usize, self.source.pointer);
        assert_eq!(inputs[1].byte_size(), self.source.region.len);
        self.observations
            .lock()
            .unwrap()
            .push("graph.mapped.execute");
    }
}

struct WeightDeliveryEp {
    cpu: CpuExecutionProvider,
    lazy: bool,
    // Some runs real CPU kernels; bool controls only cold metadata observation.
    native_metadata_observer: Option<bool>,
    graph_mapping: Option<GraphMappingWitness>,
    native_delivery_queries: Arc<std::sync::Mutex<Vec<NativeDeliveryQuery>>>,
    optional_input_contract: bool,
    host_mapping_slots: Vec<(NodeId, usize)>,
    deliveries: Arc<std::sync::Mutex<Vec<&'static str>>>,
    device: nxrt_ir::DeviceId,
    allocations: Arc<AtomicUsize>,
    host_uploads: Arc<AtomicUsize>,
    workspace_bytes: u64,
    workspace_bytes_per_row: u64,
    support_index_share_workspace: bool,
    fail_next_allocation: Arc<AtomicBool>,
    fail_allocation_size: Arc<AtomicUsize>,
    /// Count of `acquire_routed_residency` calls, for the dispatch-site
    /// integration tests below (issue #82 slice 5): proves the executor
    /// gates guard acquisition on QMoE-family boundary nodes only.
    routed_residency_calls: Arc<AtomicUsize>,
}

impl WeightDeliveryEp {
    fn new(lazy: bool, deliveries: Arc<std::sync::Mutex<Vec<&'static str>>>) -> Self {
        Self::with_device(
            lazy,
            deliveries,
            nxrt_ir::DeviceId::cpu(),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        )
    }

    fn non_host(
        lazy: bool,
        deliveries: Arc<std::sync::Mutex<Vec<&'static str>>>,
        allocations: Arc<AtomicUsize>,
        host_uploads: Arc<AtomicUsize>,
    ) -> Self {
        Self::with_device(
            lazy,
            deliveries,
            nxrt_ir::DeviceId::new(nxrt_ir::DeviceType::Custom(7), 0),
            allocations,
            host_uploads,
        )
    }

    fn with_device(
        lazy: bool,
        deliveries: Arc<std::sync::Mutex<Vec<&'static str>>>,
        device: nxrt_ir::DeviceId,
        allocations: Arc<AtomicUsize>,
        host_uploads: Arc<AtomicUsize>,
    ) -> Self {
        let mut cpu = CpuExecutionProvider::new().unwrap();
        cpu.initialize(&EpConfig::default()).unwrap();
        Self {
            cpu,
            lazy,
            native_metadata_observer: None,
            graph_mapping: None,
            native_delivery_queries: Arc::new(std::sync::Mutex::new(Vec::new())),
            optional_input_contract: false,
            host_mapping_slots: Vec::new(),
            deliveries,
            device,
            allocations,
            host_uploads,
            workspace_bytes: 0,
            workspace_bytes_per_row: 0,
            support_index_share_workspace: false,
            fail_next_allocation: Arc::new(AtomicBool::new(false)),
            fail_allocation_size: Arc::new(AtomicUsize::new(0)),
            routed_residency_calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn copy_bytes(&self, src: *const u8, dst: *mut u8, size: usize) -> nxrt_ep_api::Result<()> {
        if size != 0 {
            // The test EP tags host allocations as a non-host custom device
            // so executor placement is realistic while bytes stay inspectable.
            unsafe { std::ptr::copy_nonoverlapping(src, dst, size) };
        }
        Ok(())
    }
}

impl ExecutionProvider for WeightDeliveryEp {
    fn expert_bank_metadata(
        &self,
        graph: &Graph,
        node: &Node,
    ) -> nxrt_ep_api::Result<Vec<nxrt_ep_api::ExpertBankMetadata>> {
        if let Some(enabled) = self.native_metadata_observer {
            return if enabled {
                self.cpu.expert_bank_metadata(graph, node)
            } else {
                Ok(Vec::new())
            };
        }
        if node.op_type == "QMoE" && node.domain() == "com.microsoft" {
            Ok(nxrt_ep_api::expert_banks::qmoe_metadata(graph, node))
        } else {
            Ok(Vec::new())
        }
    }

    fn weight_delivery(&self, node: &Node, opset: u64) -> nxrt_ep_api::NodeWeightDelivery {
        if self.graph_mapping.is_some() {
            return nxrt_ep_api::NodeWeightDelivery::Independent(vec![(
                1,
                nxrt_ep_api::LazyWeightDelivery::BorrowHostMapping {
                    boundary: LazyWeightBoundary::MatMul,
                },
            )]);
        }
        if self.native_metadata_observer.is_some() {
            let declaration = self.cpu.weight_delivery(node, opset);
            // Observation remains per-slot for existing assertions; only one
            // actual selected-factory query is performed for this node.
            for slot in 0..node.inputs().len() {
                self.native_delivery_queries.lock().unwrap().push((
                    node.name.clone(),
                    node.op_type.clone(),
                    opset,
                    slot,
                ));
            }
            return declaration;
        }
        // A transport-only mock has one independent weight operand. It does
        // not advertise an incomplete expert bank as an atomic MoE operation.
        if node.domain() == "test.weight_delivery" && node.op_type == "CopyWeight" {
            return nxrt_ep_api::NodeWeightDelivery::Independent(vec![(
                0,
                nxrt_ep_api::LazyWeightDelivery::PageBeforeExecution {
                    boundary: LazyWeightBoundary::MatMulNBits,
                    prefetch: true,
                },
            )]);
        }
        let Some(boundary) = LazyWeightBoundary::for_op(node.domain(), &node.op_type) else {
            return nxrt_ep_api::NodeWeightDelivery::Resident;
        };
        if matches!(
            boundary,
            LazyWeightBoundary::QMoe | LazyWeightBoundary::BlockQuantizedMoe
        ) {
            return nxrt_ep_api::NodeWeightDelivery::Atomic(nxrt_ep_api::AtomicWeightBank::new(
                (2..node.inputs().len()).collect(),
                nxrt_ep_api::LazyWeightDelivery::PageBeforeExecution {
                    boundary,
                    prefetch: boundary == LazyWeightBoundary::BlockQuantizedMoe,
                },
            ));
        }
        nxrt_ep_api::NodeWeightDelivery::Independent(
            (0..node.inputs().len())
                .map(|slot| {
                    (
                        slot,
                        if self.host_mapping_slots.contains(&(node.id(), slot)) {
                            nxrt_ep_api::LazyWeightDelivery::BorrowHostMapping { boundary }
                        } else {
                            nxrt_ep_api::LazyWeightDelivery::PageBeforeExecution {
                                boundary,
                                prefetch: true,
                            }
                        },
                    )
                })
                .collect(),
        )
    }

    fn name(&self) -> &str {
        if self.lazy {
            "nxrt_test_ep"
        } else {
            "stock_test_ep"
        }
    }

    fn device_type(&self) -> nxrt_ir::DeviceType {
        self.device.device_type
    }

    fn device_id(&self) -> nxrt_ir::DeviceId {
        self.device
    }

    fn capabilities(&self) -> ExecutionProviderCapabilities {
        if self.lazy {
            ExecutionProviderCapabilities::nxrt_weight_paging()
        } else {
            ExecutionProviderCapabilities::stock()
        }
    }

    fn initialize(&mut self, _config: &EpConfig) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        _shapes: &[Shape],
        input_dtypes: &[DataType],
        _layouts: &[TensorLayout],
    ) -> KernelMatch {
        if self.native_metadata_observer.is_some() {
            return self
                .cpu
                .supports_op(op, opset, _shapes, input_dtypes, _layouts);
        }
        if self.optional_input_contract && op.op_type == "OptionalContract" {
            let expected: Vec<_> = op
                .inputs()
                .iter()
                .enumerate()
                .map(|(index, input)| {
                    if input.is_none() {
                        DataType::Undefined
                    } else if index == 0 {
                        DataType::Float32
                    } else {
                        assert_eq!(index, 2);
                        DataType::Bool
                    }
                })
                .collect();
            if input_dtypes == expected && _shapes.len() == op.inputs().len() {
                self.deliveries.lock().unwrap().push("optional.claim");
                return KernelMatch::Supported {
                    workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
                    cost: Cost::ZERO,
                    required_input_layouts: None,
                    output_layouts: vec![TensorLayout::contiguous()],
                };
            }
            return KernelMatch::unsupported(format!(
                "OptionalContract requires {expected:?} positional dtypes and matching shapes, got {input_dtypes:?} and {_shapes:?}"
            ));
        }
        if self.support_index_share_workspace
            && op.domain() == nxrt_ir::RUNTIME_DOMAIN
            && op.op_type == "IndexShare"
        {
            return KernelMatch::Supported {
                workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
                cost: Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if (op.domain() == "test.weight_delivery" && op.op_type == "CopyWeight")
            || LazyWeightBoundary::BlockQuantizedMoe.matches(op.domain(), &op.op_type)
            || LazyWeightBoundary::MatMulNBits.matches(op.domain(), &op.op_type)
            || LazyWeightBoundary::QMoe.matches(op.domain(), &op.op_type)
            || (op.is_default_domain() && op.op_type == "Identity")
        {
            KernelMatch::Supported {
                workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
                cost: Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous()],
            }
        } else {
            KernelMatch::unsupported(format!(
                "no handler for {}::{} at opset {opset} — test EP intentionally declines this op",
                canonical_domain(op),
                op.op_type
            ))
        }
    }

    fn claim_graph(&self, graph: &Graph) -> nxrt_ep_api::Result<Vec<NodeId>> {
        if self.graph_mapping.is_none() {
            return Ok(Vec::new());
        }
        assert_eq!(graph.num_nodes(), 1);
        self.deliveries.lock().unwrap().push("graph.mapped.claim");
        Ok(graph.nodes().iter().map(|(id, _)| id).collect())
    }

    fn get_graph_kernel(
        &self,
        request: nxrt_ep_api::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        let source = self
            .graph_mapping
            .expect("only the mapped graph witness claims nodes");
        assert_eq!(request.node.op_type, "MatMul");
        assert_eq!(request.inputs, request.node.inputs());
        assert!(matches!(
            request.scope,
            nxrt_ep_api::GraphKernelScope::Executor { .. }
        ));
        self.deliveries.lock().unwrap().push("graph.mapped.compile");
        Ok(Box::new(MappedGraphKernel {
            inner: self.cpu.get_kernel(request.node, shapes, opset)?,
            source,
            observations: self.deliveries.clone(),
        }))
    }

    fn page_lazy_weight(
        &self,
        _: u64,
        _: &nxrt_ep_api::LazyWeight,
        _: &dyn nxrt_ep_api::MmapRegionSource,
    ) -> nxrt_ep_api::Result<Option<nxrt_ep_api::PagedWeight>> {
        if self.graph_mapping.is_some() {
            self.deliveries
                .lock()
                .unwrap()
                .push("graph.mapped.forbidden_page");
            return Err(EpError::KernelFailed("host-mapped graph provider rejects paging: preserve its selected BorrowHostMapping declaration and original mmap source".into()));
        }
        Ok(None)
    }

    fn get_kernel(
        &self,
        op: &Node,
        _shapes: &[Vec<usize>],
        _opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        if self.graph_mapping.is_some() {
            return Err(EpError::KernelFailed("mapped graph witness forbids ordinary-kernel fallback; dispatch its accepted graph claim".into()));
        }
        if self.native_metadata_observer.is_some() {
            return self.cpu.get_kernel(op, _shapes, _opset);
        }
        if self.optional_input_contract && op.op_type == "OptionalContract" {
            assert_eq!(
                _shapes.len(),
                op.inputs().len(),
                "compilation must preserve every optional slot"
            );
            assert_eq!(_shapes[0], [1]);
            assert!(_shapes[1..].iter().all(Vec::is_empty));
            self.deliveries.lock().unwrap().push("optional.compile");
            return Ok(Box::new(OptionalSlotContractKernel {
                arity: op.inputs().len(),
                deliveries: Arc::clone(&self.deliveries),
            }));
        }
        if self.support_index_share_workspace
            && op.domain() == nxrt_ir::RUNTIME_DOMAIN
            && op.op_type == "IndexShare"
        {
            return Ok(Box::new(WorkspaceOnlyKernel {
                bytes: self.workspace_bytes,
            }));
        }
        Ok(Box::new(WeightDeliveryKernel {
            deliveries: Arc::clone(&self.deliveries),
            workspace_bytes: self.workspace_bytes,
            workspace_bytes_per_row: self.workspace_bytes_per_row,
        }))
    }

    fn allocate(&self, size: usize, alignment: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        if self.fail_next_allocation.swap(false, Ordering::Relaxed) {
            return Err(EpError::OutOfMemory {
                requested: size,
                available: 0,
            });
        }
        if self
            .fail_allocation_size
            .compare_exchange(size, 0, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return Err(EpError::OutOfMemory {
                requested: size,
                available: 0,
            });
        }
        self.allocations.fetch_add(1, Ordering::Relaxed);
        if self.device.is_host_accessible() {
            return self.cpu.allocate(size, alignment);
        }
        let layout = std::alloc::Layout::from_size_align(size.max(1), alignment)
            .map_err(|_| EpError::AlignmentError)?;
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            return Err(EpError::OutOfMemory {
                requested: size,
                available: 0,
            });
        }
        Ok(unsafe { DeviceBuffer::from_raw_parts(ptr.cast(), self.device, size, alignment) })
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        if self.device.is_host_accessible() {
            return self.cpu.deallocate(buffer);
        }
        let size = buffer.len();
        let alignment = buffer.alignment();
        let ptr = buffer.into_raw().cast::<u8>();
        let layout = std::alloc::Layout::from_size_align(size.max(1), alignment)
            .expect("test EP allocated this layout");
        unsafe { std::alloc::dealloc(ptr, layout) };
        Ok(())
    }

    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<()> {
        if size > src.len() || size > dst.len() {
            return Err(EpError::KernelFailed("test EP copy out of bounds".into()));
        }
        self.copy_bytes(src.as_ptr().cast(), dst.as_mut_ptr().cast(), size)
    }

    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<Fence> {
        self.copy(src, dst, size)?;
        Ok(Fence::default())
    }

    fn sync(&self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn copy_from_host(&self, src: &[u8], dst: &mut DeviceBuffer) -> nxrt_ep_api::Result<()> {
        if src.len() > dst.len() {
            return Err(EpError::KernelFailed(
                "test EP host upload out of bounds".into(),
            ));
        }
        self.host_uploads.fetch_add(1, Ordering::Relaxed);
        self.copy_bytes(src.as_ptr(), dst.as_mut_ptr().cast(), src.len())
    }

    fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> nxrt_ep_api::Result<()> {
        if dst.len() > src.len() {
            return Err(EpError::KernelFailed(
                "test EP host download out of bounds".into(),
            ));
        }
        self.copy_bytes(src.as_ptr().cast(), dst.as_mut_ptr(), dst.len())
    }

    fn prefetch_lazy_weight(
        &self,
        _key: u64,
        _weight: &nxrt_ep_api::LazyWeight,
        _source: &dyn nxrt_ep_api::MmapRegionSource,
    ) -> nxrt_ep_api::Result<bool> {
        self.deliveries.lock().unwrap().push("prefetch");
        Ok(true)
    }

    fn acquire_routed_residency(
        &self,
        _key: u64,
        requirement: nxrt_ep_api::RoutedResidencyRequirement<'_>,
        catalog: &nxrt_ir::weight_layout::WeightRegionCatalog,
    ) -> nxrt_ep_api::Result<Option<Box<dyn nxrt_ep_api::RoutedResidencyGuardHandle>>> {
        self.routed_residency_calls.fetch_add(1, Ordering::Relaxed);
        if self.native_metadata_observer.is_some() {
            return Err(EpError::KernelFailed(
                "metadata-only CPU execution must not request residency".into(),
            ));
        }
        let proof = nxrt_ep_api::prove_routed_residency(requirement, catalog);
        struct TestGuardHandle(nxrt_ep_api::RoutedResidencyProof);
        impl nxrt_ep_api::RoutedResidencyGuardHandle for TestGuardHandle {
            fn proof(&self) -> &nxrt_ep_api::RoutedResidencyProof {
                &self.0
            }
        }
        Ok(Some(Box::new(TestGuardHandle(proof))))
    }

    fn allocate_workspace(
        &self,
        capacity: nxrt_ep_api::CapacityRange,
        alignment: usize,
        role: nxrt_memory_api::MemoryRole,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceAllocation> {
        if self.native_metadata_observer.is_some() {
            self.deliveries.lock().unwrap().push("allocate_workspace");
            return self.cpu.allocate_workspace(capacity, alignment, role);
        }
        let size = usize::try_from(capacity.minimum()).map_err(|_| {
            nxrt_ep_api::EpError::KernelFailed(format!(
                "workspace minimum {} exceeds usize; reduce workspace dimensions",
                capacity.minimum()
            ))
        })?;

        let bytes = size as u64;
        assert_eq!(role, MemoryRole::Workspace { step_scoped: false });
        self.deliveries.lock().unwrap().push("allocate_workspace");
        // Static-bytes fixtures allocate exactly `workspace_bytes`. The per-row
        // fixture (`workspace_bytes_per_row != 0`, e.g.
        // `inference_session_fallback_workspace_grows_retries_and_reuses`)
        // allocates `rows * per_row`, so the workspace allocation legitimately
        // scales with the input row count — 2048 for 2 rows, 4096 for 4. This
        // method has no row count to recompute the exact figure, so it asserts
        // the non-vacuous invariant that the allocation is a positive multiple
        // of the per-row size (the exact bytes are separately pinned at each
        // call site). A zero or mis-sized allocation still fails here.
        if self.workspace_bytes_per_row == 0 {
            assert_eq!(bytes, self.workspace_bytes);
        } else {
            assert!(
                bytes != 0 && bytes.is_multiple_of(self.workspace_bytes_per_row),
                "per-row workspace allocation {bytes} must be a positive multiple of {}",
                self.workspace_bytes_per_row
            );
        }
        self.allocate(size, alignment)
            .map(nxrt_ep_api::WorkspaceAllocation::new)
    }
    fn deallocate_workspace(
        &self,
        workspace: nxrt_ep_api::WorkspaceAllocation,
    ) -> nxrt_ep_api::Result<()> {
        if self.native_metadata_observer.is_some() {
            self.cpu.deallocate_workspace(workspace)
        } else {
            self.deallocate(workspace.into_buffer())
        }
    }
}

fn weight_delivery_fixture() -> (Graph, Arc<WeightStore>, std::path::PathBuf) {
    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
    let root = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap().join("target"))
        .join("weight-handle-tests");
    std::fs::create_dir_all(&root).unwrap();
    let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
    let path = root.join(format!(
        "independent-weight-copy-{}-{id}.bin",
        std::process::id()
    ));
    std::fs::write(&path, [1u8, 2, 3, 4]).unwrap();

    let mut graph = Graph::new();
    graph.set_opset_import("test.weight_delivery", 1);
    let weight = graph.create_named_value("weight", DataType::Uint8, static_shape([4]));
    graph.set_initializer(
        weight,
        WeightRef::External {
            path: path.clone(),
            offset: 0,
            length: 4,
            dtype: DataType::Uint8,
            dims: vec![4],
        },
    );
    let output = graph.create_named_value("output", DataType::Uint8, static_shape([4]));
    let mut node = Node::new(NodeId(0), "CopyWeight", vec![Some(weight)], vec![output]);
    node.set_domain("test.weight_delivery");
    graph.insert_node(node);
    graph.add_output(output);

    let mut store = WeightStore::new();
    store.map_external(&path).unwrap();
    (graph, Arc::new(store), path)
}

#[test]
fn prepare_reserves_static_nested_qmoe_workspace_and_child_reuses_it() {
    fn branch(name: &str) -> Graph {
        let mut graph = Graph::new();
        let input = graph.create_named_value(
            format!("{name}_input"),
            DataType::Float32,
            static_shape([4]),
        );
        graph.set_initializer(
            input,
            WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Float32,
                    vec![4],
                    [1.0f32, 2.0, 3.0, 4.0]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                )
                .into(),
            ),
        );
        let output = graph.create_named_value(
            format!("{name}_output"),
            DataType::Float32,
            static_shape([4]),
        );
        let mut node = Node::new(
            NodeId(0),
            "BlockQuantizedMoE",
            vec![Some(input)],
            vec![output],
        );
        node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
        graph.insert_node(node);
        graph.add_output(output);
        graph
    }

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let cond = graph.create_named_value("cond", DataType::Bool, static_shape([]));
    graph.add_input(cond);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    graph.add_output(output);
    let if_id = NodeId(0);
    graph.insert_node(Node::new(if_id, "If", vec![Some(cond)], vec![output]));
    graph.set_subgraph(if_id, "then_branch", branch("then"));
    graph.set_subgraph(if_id, "else_branch", branch("else"));

    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut ep = WeightDeliveryEp::new(false, deliveries);
    ep.workspace_bytes = 4096;
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let cond = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let requirement = executor
        .prepare_with_device_bindings(&[("cond", &cond)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    assert_eq!(requirement.persistent().capacity.minimum(), 4096);
    assert_eq!(requirement.step().capacity.minimum(), 0);
    assert_eq!(
        executor
            .workspaces
            .active_mut()
            .persistent
            .as_ref()
            .unwrap()
            .bytes,
        4096
    );

    let output = executor.run(&[("cond", &cond)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn prepare_reserves_static_index_share_workspace() {
    let mut graph = Graph::new();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let q = graph.create_named_value("q", DataType::Float32, static_shape([1, 2, 3, 4]));
    let k = graph.create_named_value("k", DataType::Float32, static_shape([1, 1, 3, 4]));
    let v = graph.create_named_value("v", DataType::Float32, static_shape([1, 1, 3, 4]));
    let selected =
        graph.create_named_value("selected", DataType::Int64, static_shape([1, 1, 3, 2]));
    for input in [q, k, v, selected] {
        graph.add_input(input);
    }
    let out = graph.create_named_value("out", DataType::Float32, static_shape([1, 2, 3, 4]));
    graph.add_output(out);
    let mut node = Node::new(
        NodeId(0),
        "IndexShare",
        vec![Some(q), Some(k), Some(v), None, None, Some(selected)],
        vec![out],
    );
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    graph.insert_node(node);

    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut ep = WeightDeliveryEp::new(false, Arc::clone(&deliveries));
    ep.support_index_share_workspace = true;
    ep.workspace_bytes = 768;
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let q_tensor = Tensor::zeros(DataType::Float32, vec![1, 2, 3, 4]).unwrap();
    let k_tensor = Tensor::zeros(DataType::Float32, vec![1, 1, 3, 4]).unwrap();
    let v_tensor = Tensor::zeros(DataType::Float32, vec![1, 1, 3, 4]).unwrap();
    let selected_tensor = Tensor::from_i64(&[1, 1, 3, 2], &[0, 1, 0, 1, 0, 1]).unwrap();
    let requirement = executor
        .prepare_with_device_bindings(
            &[
                ("q", &q_tensor),
                ("k", &k_tensor),
                ("v", &v_tensor),
                ("selected", &selected_tensor),
            ],
            &mut [],
        )
        .unwrap()
        .require_complete()
        .unwrap();
    assert_eq!(requirement.persistent().capacity.minimum(), 768);
    assert_eq!(requirement.step().capacity.minimum(), 0);
    assert_eq!(
        requirement.persistent().role(),
        MemoryRole::Workspace { step_scoped: false }
    );
    assert_eq!(
        executor
            .workspaces
            .active_mut()
            .persistent
            .as_ref()
            .unwrap()
            .bytes,
        768
    );
    assert_eq!(
        deliveries.lock().unwrap().as_slice(),
        ["allocate_workspace"],
        "IndexShare prepare must use the executor workspace path instead of a kernel-internal allocation"
    );
}

#[test]
fn inference_session_fallback_workspace_grows_retries_and_reuses() {
    let mut graph = Graph::new();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let rows = SymbolId(0);
    let shape = vec![Dim::Symbolic(rows)];
    let input = graph.create_named_value("input", DataType::Float32, shape.clone());
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, shape);
    graph.add_output(output);
    let mut node = Node::new(
        NodeId(0),
        "BlockQuantizedMoE",
        vec![Some(input)],
        vec![output],
    );
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    graph.insert_node(node);

    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut ep = WeightDeliveryEp::new(false, deliveries);
    ep.workspace_bytes_per_row = 1024;
    let fail_size = Arc::clone(&ep.fail_allocation_size);
    let exec = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let mut session = exec;

    let small = Tensor::from_f32(&[2], &[1.0, 2.0]).unwrap();
    assert_eq!(
        session.run(&[("input", &small)]).unwrap()[0].to_vec_f32(),
        vec![1.0, 2.0]
    );
    assert_eq!(
        session
            .workspaces
            .active_mut()
            .persistent
            .as_ref()
            .unwrap()
            .bytes,
        2048
    );
    assert_eq!(
        session
            .workspaces
            .active_mut()
            .persistent
            .as_ref()
            .unwrap()
            .alignment,
        256
    );

    let large = Tensor::from_f32(&[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    fail_size.store(4096, Ordering::Relaxed);
    let _error = session
        .run(&[("input", &large)])
        .expect_err("workspace replacement allocation must fail once");
    assert!(
        session.workspaces.active_mut().persistent.is_none(),
        "failed growth must leave a valid empty slot"
    );

    assert_eq!(
        session.run(&[("input", &large)]).unwrap()[0].to_vec_f32(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    let grown = session.workspaces.active_mut().persistent.as_ref().unwrap();
    assert_eq!(grown.bytes, 4096);
    assert_eq!(grown.alignment, 512);
    let ptr = grown.buffer.as_ptr();

    assert_eq!(
        session.run(&[("input", &small)]).unwrap()[0].to_vec_f32(),
        vec![1.0, 2.0]
    );
    let reused = session.workspaces.active_mut().persistent.as_ref().unwrap();
    assert_eq!(reused.bytes, 4096);
    assert_eq!(reused.buffer.as_ptr(), ptr);
}

/// #1223: a *prepared* session must re-prepare its governed workspace when
/// execution rebuckets to a larger shape bucket than preparation reserved for.
///
/// Preparation reserves one governed-workspace slot per lifetime class from the
/// shapes it is handed, and — so a captured device graph can bake a stable
/// pointer — a prepared session otherwise refuses to (re)allocate at execution
/// time. That invariant only holds *within* one shape bucket. When decode grows
/// past a bucket edge (or a prompt lands in a different bucket than its decode
/// steps), the slot reserved under the old bucket's geometry can be undersized
/// for the new one. Before the fix, the larger bucket failed the prepared-
/// workspace invariant with "workspace invariant mismatch"; #1221 fixed the same
/// failure mode *in-bucket* for `Attention` but scoped the cross-bucket case out.
///
/// This drives the exact gap on the executor's shared workspace path (not any
/// one op-type): reserve a `SessionPersistent` per-row slot for a 2-row bucket,
/// then execute a 4-row bucket. The rebucket lands on an eager dispatch (as it
/// does on the real growing-KV decode path, which declines capture, and on the
/// eager re-warm a capture-eligible model runs after a KV-growth graph
/// invalidation), so the slot is re-prepared in place. Reverting the fix makes
/// the 4-row execute fail with "workspace invariant mismatch".
#[test]
fn prepared_session_reprepares_workspace_when_execution_rebuckets() {
    let mut graph = Graph::new();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let rows = SymbolId(0);
    let shape = vec![Dim::Symbolic(rows)];
    let input = graph.create_named_value("input", DataType::Float32, shape.clone());
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, shape);
    graph.add_output(output);
    let mut node = Node::new(
        NodeId(0),
        "BlockQuantizedMoE",
        vec![Some(input)],
        vec![output],
    );
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    graph.insert_node(node);

    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut ep = WeightDeliveryEp::new(false, deliveries);
    ep.workspace_bytes_per_row = 1024;
    let exec = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let mut session = exec;

    // Bucket A: preparation reserves the SessionPersistent slot for a 2-row
    // shape and latches "workspace preparation required", so execution may no
    // longer lazily grow the slot within this bucket.
    let bucket_a = Tensor::from_f32(&[2], &[1.0, 2.0]).unwrap();
    session
        .prepare_with_device_bindings(&[("input", &bucket_a)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    let reserved = session.workspaces.active_mut().persistent.as_ref().unwrap();
    assert_eq!(reserved.bytes, 2048);
    assert_eq!(reserved.alignment, 256);
    assert!(
        session.workspace_collection_memo.is_some(),
        "complete preparation publishes a reusable metadata memo"
    );

    // In-bucket execution still fits under the reservation.
    assert_eq!(
        session.run(&[("input", &bucket_a)]).unwrap()[0].to_vec_f32(),
        vec![1.0, 2.0]
    );

    // Bucket B: a larger bucket needs 4096 bytes at a tighter alignment than the
    // 2-row reservation. Without the #1223 fix this eager rebucket dispatch
    // fails the prepared-workspace invariant; with it, preparation is re-run in
    // place and the slot grows.
    let bucket_b = Tensor::from_f32(&[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(
        session.run(&[("input", &bucket_b)]).unwrap()[0].to_vec_f32(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    let grown = session.workspaces.active_mut().persistent.as_ref().unwrap();
    assert_eq!(grown.bytes, 4096);
    assert_eq!(grown.alignment, 512);
    assert!(
        session.workspace_collection_memo.is_some(),
        "eager growth must preserve the original metadata memo for its matching bindings"
    );

    // Rebucketing back down reuses the grown slot (a slot only ever grows).
    assert_eq!(
        session.run(&[("input", &bucket_a)]).unwrap()[0].to_vec_f32(),
        vec![1.0, 2.0]
    );
    assert_eq!(
        session
            .workspaces
            .active_mut()
            .persistent
            .as_ref()
            .unwrap()
            .bytes,
        4096
    );
}

include!("qmoe_and_lazy_weights.rs");
include!("decode_memo_and_capture.rs");
include!("workspace_and_storage.rs");
