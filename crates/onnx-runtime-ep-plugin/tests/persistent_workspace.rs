//! Host vertical slice: registered factory -> provider-bound compiled kernels ->
//! CreateState -> repeated Compute -> ReleaseState, with real governed backing.
//! The ORT host is mocked; this does not validate CUDA ordering or capture.
use onnx_runtime_ep_api::kernel::{
    OutputMetadata, TensorMetadata, WorkspaceLifetime, WorkspaceRequirement, WorkspaceView,
};
use onnx_runtime_ep_api::provider::{
    DeviceBuffer, EpConfig, ExecutionProvider, WorkspaceAllocation,
};
use onnx_runtime_ep_api::{EpError, Kernel, Result as EpResult, TensorMut, TensorView};
use onnx_runtime_ep_cpu::{CpuExecutionProvider, CpuMemoryResources, DerivedWeightMemory};
use onnx_runtime_ep_plugin::{
    ExportedEp,
    compute::{CompiledKernelEntry, ExportedComputeInfo, ShapeInference},
    factory,
};
use onnx_runtime_memory_api::{MemoryRole, Tier};
use onnx_runtime_memory_governor::{
    HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
};
use onnx_runtime_ort_sys as ort;
use std::{
    ptr,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

thread_local! { static LAST_ERROR: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) }; }
thread_local! {
    static ABI_INPUT_DIMS: std::cell::RefCell<Option<Vec<i64>>> = const { std::cell::RefCell::new(None) };
    static STATUS_MESSAGE: std::cell::RefCell<std::ffi::CString> = std::cell::RefCell::new(std::ffi::CString::default());
    static RELEASED_STATUSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ABI_DATA_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

unsafe extern "C" fn status(
    _: ort::OrtErrorCode,
    msg: *const std::ffi::c_char,
) -> *mut ort::OrtStatus {
    LAST_ERROR.with(|error| {
        *error.borrow_mut() = unsafe { std::ffi::CStr::from_ptr(msg) }
            .to_string_lossy()
            .into_owned()
    });
    STATUS_MESSAGE.with(|message| {
        *message.borrow_mut() = unsafe { std::ffi::CStr::from_ptr(msg) }.to_owned()
    });
    ptr::dangling_mut()
}
unsafe extern "C" fn error_message(_: *const ort::OrtStatus) -> *const std::ffi::c_char {
    STATUS_MESSAGE.with(|message| message.borrow().as_ptr())
}
unsafe extern "C" fn release_status(_: *mut ort::OrtStatus) {
    RELEASED_STATUSES.with(|count| count.set(count.get() + 1));
}
unsafe extern "C" fn input_count(
    _: *const ort::OrtKernelContext,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    unsafe { *out = ABI_INPUT_DIMS.with(|d| usize::from(d.borrow().is_some())) };
    ptr::null_mut()
}
unsafe extern "C" fn input(
    _: *const ort::OrtKernelContext,
    _: usize,
    out: *mut *const ort::OrtValue,
) -> ort::OrtStatusPtr {
    unsafe {
        *out = ABI_INPUT_DIMS.with(|d| {
            if d.borrow().is_some() {
                ptr::dangling()
            } else {
                ptr::null()
            }
        })
    };
    ptr::null_mut()
}
unsafe extern "C" fn shape(
    _: *const ort::OrtValue,
    dtype: *mut ort::ONNXTensorElementDataType,
    dims: *mut *const i64,
    count: *mut usize,
) -> ort::OrtStatusPtr {
    let supplied = ABI_INPUT_DIMS.with(|d| {
        let d = d.borrow();
        if let Some(shape) = d.as_ref() {
            unsafe {
                *dtype = 1;
                *dims = shape.as_ptr();
                *count = shape.len();
            }
            true
        } else {
            false
        }
    });
    if supplied {
        return ptr::null_mut();
    }
    unsafe {
        status(
            ort::ORT_FAIL,
            c"zero-input fixture unexpectedly requested shape".as_ptr(),
        )
    }
}
unsafe extern "C" fn data(
    _: *const ort::OrtValue,
    out: *mut *const std::ffi::c_void,
) -> ort::OrtStatusPtr {
    ABI_DATA_CALLS.with(|n| n.set(n.get() + 1));
    if ABI_INPUT_DIMS.with(|d| d.borrow().is_some()) {
        static VALUE: f32 = 0.;
        unsafe {
            *out = (&VALUE as *const f32).cast();
        }
        return ptr::null_mut();
    }
    unsafe {
        status(
            ort::ORT_FAIL,
            c"zero-input fixture unexpectedly requested data".as_ptr(),
        )
    }
}
unsafe extern "C" fn memory_info(
    _: *const ort::OrtValue,
    out: *mut *const ort::OrtMemoryInfo,
) -> ort::OrtStatusPtr {
    if ABI_INPUT_DIMS.with(|d| d.borrow().is_some()) {
        unsafe { *out = ptr::dangling() };
        return ptr::null_mut();
    }
    unsafe {
        status(
            ort::ORT_FAIL,
            c"zero-input fixture unexpectedly requested memory info".as_ptr(),
        )
    }
}
unsafe extern "C" fn memory_device_type(
    _: *const ort::OrtMemoryInfo,
    out: *mut ort::OrtMemoryInfoDeviceType,
) {
    unsafe { *out = ort::OrtMemoryInfoDeviceType_CPU };
}
unsafe extern "C" fn memory_name(
    _: *const ort::OrtMemoryInfo,
    out: *mut *const std::ffi::c_char,
) -> ort::OrtStatusPtr {
    unsafe { *out = c"Cpu".as_ptr() };
    ptr::null_mut()
}
unsafe extern "C" fn memory_id(_: *const ort::OrtMemoryInfo, out: *mut i32) -> ort::OrtStatusPtr {
    unsafe { *out = 0 };
    ptr::null_mut()
}
unsafe extern "C" fn api(_: u32) -> *const ort::OrtApi {
    static API: OnceLock<ort::OrtApi> = OnceLock::new();
    API.get_or_init(|| ort::OrtApi {
        CreateStatus: Some(status),
        GetErrorMessage: Some(error_message),
        ReleaseStatus: Some(release_status),
        KernelContext_GetInputCount: Some(input_count),
        KernelContext_GetInput: Some(input),
        GetTensorElementTypeAndShapeDataReference: Some(shape),
        GetTensorData: Some(data),
        GetTensorMemoryInfo: Some(memory_info),
        MemoryInfoGetDeviceType: Some(memory_device_type),
        MemoryInfoGetName: Some(memory_name),
        MemoryInfoGetId: Some(memory_id),
        ..Default::default()
    })
}

// Inject a return failure *after* physically returning to the real CPU pool.
// The bridge must still retire, report both failures and never retry the owner.
struct ReturnProbe {
    cpu: CpuExecutionProvider,
    mode: Arc<AtomicUsize>,
    returns: Arc<AtomicUsize>,
}
impl ExecutionProvider for ReturnProbe {
    fn name(&self) -> &str {
        self.cpu.name()
    }
    fn device_type(&self) -> onnx_runtime_ir::DeviceType {
        self.cpu.device_type()
    }
    fn device_id(&self) -> onnx_runtime_ir::DeviceId {
        self.cpu.device_id()
    }
    fn initialize(&mut self, config: &EpConfig) -> EpResult<()> {
        self.cpu.initialize(config)
    }
    fn shutdown(&mut self) -> EpResult<()> {
        self.cpu.shutdown()
    }
    fn supports_op(
        &self,
        op: &onnx_runtime_ir::Node,
        opset: u64,
        shapes: &[onnx_runtime_ir::Shape],
        dtypes: &[onnx_runtime_ir::DataType],
        layouts: &[onnx_runtime_ir::TensorLayout],
    ) -> onnx_runtime_ep_api::KernelMatch {
        self.cpu.supports_op(op, opset, shapes, dtypes, layouts)
    }
    fn get_kernel(
        &self,
        op: &onnx_runtime_ir::Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> EpResult<Box<dyn Kernel>> {
        self.cpu.get_kernel(op, shapes, opset)
    }
    fn allocate(&self, bytes: usize, align: usize) -> EpResult<DeviceBuffer> {
        self.cpu.allocate(bytes, align)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> EpResult<()> {
        self.cpu.deallocate(buffer)
    }
    fn allocate_workspace(
        &self,
        capacity: onnx_runtime_ep_api::CapacityRange,
        alignment: usize,
        role: MemoryRole,
    ) -> EpResult<WorkspaceAllocation> {
        self.cpu.allocate_workspace(capacity, alignment, role)
    }
    fn replace_workspace(
        &self,
        old: &mut Option<WorkspaceAllocation>,
        capacity: onnx_runtime_ep_api::CapacityRange,
        alignment: usize,
        role: MemoryRole,
    ) -> EpResult<WorkspaceAllocation> {
        self.cpu.replace_workspace(old, capacity, alignment, role)
    }
    fn deallocate_workspace(&self, owner: WorkspaceAllocation) -> EpResult<()> {
        self.returns.fetch_add(1, Ordering::SeqCst);
        self.cpu.deallocate_workspace(owner)?;
        match self.mode.load(Ordering::SeqCst) {
            1 => Err(EpError::KernelFailed("injected return error".into())),
            2 => panic!("injected return panic"),
            _ => Ok(()),
        }
    }
    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, bytes: usize) -> EpResult<()> {
        self.cpu.copy(src, dst, bytes)
    }
    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        bytes: usize,
    ) -> EpResult<onnx_runtime_ep_api::Fence> {
        self.cpu.copy_async(src, dst, bytes)
    }
    fn sync(&self) -> EpResult<()> {
        self.cpu.sync()
    }
}

struct ScratchKernel {
    lifetime: WorkspaceLifetime,
    preferred: u64,
    capacities: Arc<Mutex<Vec<usize>>>,
    bound_warmed: AtomicBool,
    deferred: Arc<AtomicBool>,
    bound: Arc<AtomicBool>,
    bound_fail: Arc<AtomicBool>,
    bound_calls: Arc<AtomicUsize>,
    requested: Arc<AtomicUsize>,
    metadata_calls: Arc<AtomicUsize>,
    refinements: Arc<AtomicUsize>,
    bytes: usize,
    seen: Arc<Mutex<Vec<usize>>>,
    fail: Arc<AtomicBool>,
    calls: Arc<AtomicUsize>,
    active: Arc<AtomicUsize>,
    panic_next: Arc<AtomicBool>,
}
impl Kernel for ScratchKernel {
    fn workspace_requirement(
        &self,
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
    ) -> EpResult<onnx_runtime_ep_api::WorkspacePreparation> {
        self.metadata_calls.fetch_add(1, Ordering::SeqCst);
        if self.deferred.load(Ordering::SeqCst) || self.bound.load(Ordering::SeqCst) {
            return Ok(onnx_runtime_ep_api::WorkspacePreparation::Deferred);
        }
        Ok(onnx_runtime_ep_api::WorkspacePreparation::Ready(
            WorkspaceRequirement {
                capacity: onnx_runtime_ep_api::CapacityRange::new(
                    self.requested.load(Ordering::SeqCst) as u64,
                    self.preferred
                        .max(self.requested.load(Ordering::SeqCst) as u64),
                )
                .unwrap(),
                alignment: 16,
                lifetime: self.lifetime,
            },
        ))
    }
    fn workspace_requirement_for_execution(
        &self,
        _: &[TensorView],
        outputs: &[TensorMut],
        _: &[TensorMetadata<'_>],
        facts: &[OutputMetadata<'_>],
        cached: Option<onnx_runtime_ep_api::WorkspacePreparation>,
    ) -> EpResult<onnx_runtime_ep_api::WorkspaceExecutionPreparation> {
        self.refinements.fetch_add(1, Ordering::SeqCst);
        assert!(outputs.is_empty() && facts.is_empty());
        if self.bound.load(Ordering::SeqCst) {
            let requirement = WorkspaceRequirement {
                capacity: onnx_runtime_ep_api::CapacityRange::new(
                    self.requested.load(Ordering::SeqCst) as u64,
                    self.preferred
                        .max(self.requested.load(Ordering::SeqCst) as u64),
                )
                .unwrap(),
                alignment: 16,
                lifetime: self.lifetime,
            };
            return Ok(if self.bound_warmed.load(Ordering::SeqCst) {
                onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(requirement)
            } else {
                onnx_runtime_ep_api::WorkspaceExecutionPreparation::Bind(WorkspaceRequirement {
                    capacity: onnx_runtime_ep_api::CapacityRange::exact(
                        requirement.capacity.minimum().min(16),
                    ),
                    ..requirement
                })
            });
        }
        match cached.expect("ORT must carry its cached metadata preparation") {
            onnx_runtime_ep_api::WorkspacePreparation::Ready(requirement) => Ok(
                onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(requirement),
            ),
            onnx_runtime_ep_api::WorkspacePreparation::Deferred => Ok(
                onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(WorkspaceRequirement {
                    capacity: onnx_runtime_ep_api::CapacityRange::exact(
                        self.requested.load(Ordering::SeqCst) as u64,
                    ),
                    alignment: 16,
                    lifetime: self.lifetime,
                }),
            ),
        }
    }
    fn workspace_requirement_for_bound_execution(
        &self,
        binding: Option<WorkspaceView>,
    ) -> EpResult<WorkspaceRequirement> {
        let bytes = self.requested.load(Ordering::SeqCst) as u64;
        if bytes == 0 {
            assert!(binding.is_none());
        } else {
            assert!(
                binding.is_some_and(|view| view.bytes() >= bytes.min(16) as usize
                    && (view.ptr().0 as usize).is_multiple_of(16))
            );
        }
        self.bound_calls.fetch_add(1, Ordering::SeqCst);
        if self.bound_fail.swap(false, Ordering::SeqCst) {
            return Err(EpError::KernelFailed(
                "injected ORT bound planner failure; retry preparation".into(),
            ));
        }
        Ok(WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::exact(bytes),
            alignment: 16,
            lifetime: self.lifetime,
        })
    }
    fn execute(&self, _: &[TensorView<'_>], _: &mut [TensorMut<'_>]) -> EpResult<()> {
        Err(EpError::KernelFailed(
            "fixture requires its caller workspace".into(),
        ))
    }
    fn execute_in_context(
        &self,
        _: &[TensorView<'_>],
        _: &mut [TensorMut<'_>],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> EpResult<()> {
        let workspace = kernel_execution_context.workspace();

        if self.requested.load(Ordering::SeqCst) == 0 && self.preferred == 0 {
            assert!(workspace.is_none());
            self.calls.fetch_add(1, Ordering::SeqCst);
            return Ok(());
        }
        let workspace = workspace
            .ok_or_else(|| EpError::KernelFailed("fixture did not receive workspace".into()))?;
        if self.requested.load(Ordering::SeqCst) != 0 {
            assert!(workspace.bytes() >= self.bytes);
        }
        assert!(workspace.bytes() >= self.requested.load(Ordering::SeqCst));
        let words = workspace.bytes().min(self.bytes) / 8;
        let scratch = if words == 0 {
            &mut [][..]
        } else {
            unsafe { std::slice::from_raw_parts_mut(workspace.ptr().0.cast::<u64>(), words) }
        };
        let generation = self.calls.fetch_add(1, Ordering::SeqCst) as u64;
        assert!(
            !self.panic_next.swap(false, Ordering::SeqCst),
            "planned shared kernel panic"
        );
        assert_eq!(
            self.active.fetch_add(1, Ordering::SeqCst),
            0,
            "Send-only shared kernel must not execute concurrently"
        );
        for _ in 0..8 {
            std::thread::yield_now();
        }
        for (i, slot) in scratch.iter_mut().enumerate() {
            *slot = generation + i as u64;
        }
        assert_eq!(
            scratch.iter().sum::<u64>(),
            words as u64 * generation + (words * words.saturating_sub(1) / 2) as u64
        );
        self.seen.lock().unwrap().push(workspace.ptr().0 as usize);
        self.capacities.lock().unwrap().push(workspace.bytes());
        assert_eq!(self.active.fetch_sub(1, Ordering::SeqCst), 1);
        if self.fail.load(Ordering::SeqCst) {
            return Err(EpError::KernelFailed(
                "planned post-submission failure".into(),
            ));
        }
        self.bound_warmed.store(true, Ordering::SeqCst);
        Ok(())
    }
}
struct Fixture {
    return_mode: Arc<AtomicUsize>,
    returns: Arc<AtomicUsize>,
    capacities: Arc<Mutex<Vec<usize>>>,
    deferred: Arc<AtomicBool>,
    bound: Arc<AtomicBool>,
    bound_fail: Arc<AtomicBool>,
    bound_calls: Arc<AtomicUsize>,
    requested: Arc<AtomicUsize>,
    metadata_calls: Arc<AtomicUsize>,
    refinements: Arc<AtomicUsize>,
    factory: *mut ort::OrtEpFactory,
    facade: *mut ort::OrtEp,
    info: Box<ExportedComputeInfo>,
    seen: Arc<Mutex<Vec<usize>>>,
    fail: Arc<AtomicBool>,
    calls: Arc<AtomicUsize>,
    active: Arc<AtomicUsize>,
    panic_next: Arc<AtomicBool>,
}
impl Fixture {
    fn new(
        resources: CpuMemoryResources,
        registered: bool,
        preflight: Option<factory::WorkspaceExecutionGuard>,
    ) -> Self {
        Self::with_workspace(
            resources,
            registered,
            preflight,
            WorkspaceLifetime::SessionPersistent,
            0,
        )
    }
    fn with_workspace(
        resources: CpuMemoryResources,
        registered: bool,
        preflight: Option<factory::WorkspaceExecutionGuard>,
        lifetime: WorkspaceLifetime,
        preferred: u64,
    ) -> Self {
        let return_mode = Arc::new(AtomicUsize::new(0));
        let returns = Arc::new(AtomicUsize::new(0));
        let mode = return_mode.clone();
        let observed_returns = returns.clone();
        let base = ort::OrtApiBase {
            GetApi: Some(api),
            GetVersionString: None,
        };
        let mut factory = ptr::null_mut();
        let mut count = 0;
        assert!(
            unsafe {
                factory::create_ep_factories(&base, &mut factory, 1, &mut count, move || {
                    Box::new(ReturnProbe {
                        cpu: CpuExecutionProvider::with_resources(resources.clone()).unwrap(),
                        mode: mode.clone(),
                        returns: observed_returns.clone(),
                    })
                })
            }
            .is_null()
        );
        assert_eq!(count, 1);
        if registered {
            // SAFETY: CPU kernel fixture finishes every scratch access inline.
            assert!(
                unsafe {
                    factory::register_workspace_execution(
                        factory,
                        factory::WorkspaceExecution::SynchronousHost,
                        preflight,
                    )
                }
                .is_null()
            );
        }
        let mut facade = ptr::null_mut();
        assert!(
            unsafe {
                (*factory).CreateEp.unwrap()(
                    factory,
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    &mut facade,
                )
            }
            .is_null()
        );
        assert!(!facade.is_null());
        let deferred = Arc::new(AtomicBool::new(false));
        let bound = Arc::new(AtomicBool::new(false));
        let bound_fail = Arc::new(AtomicBool::new(false));
        let bound_calls = Arc::new(AtomicUsize::new(0));
        let requested = Arc::new(AtomicUsize::new(64));
        let metadata_calls = Arc::new(AtomicUsize::new(0));
        let refinements = Arc::new(AtomicUsize::new(0));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let fail = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let active = Arc::new(AtomicUsize::new(0));
        let panic_next = Arc::new(AtomicBool::new(false));
        let capacities = Arc::new(Mutex::new(Vec::new()));
        let entry = CompiledKernelEntry {
            kernel: Box::new(ScratchKernel {
                lifetime,
                preferred,
                capacities: capacities.clone(),
                bound_warmed: AtomicBool::new(false),
                bound: bound.clone(),
                bound_fail: bound_fail.clone(),
                bound_calls: bound_calls.clone(),
                deferred: deferred.clone(),
                requested: requested.clone(),
                metadata_calls: metadata_calls.clone(),
                refinements: refinements.clone(),
                bytes: 64,
                seen: seen.clone(),
                fail: fail.clone(),
                calls: calls.clone(),
                active: active.clone(),
                panic_next: panic_next.clone(),
            }),
            num_inputs: 0,
            num_outputs: 0,
            output_dtypes: vec![],
            absent_output_slots: Default::default(),
            shape_inference: ShapeInference::StaticOutputs(vec![]),
            input_slots: vec![],
        };
        let info =
            Box::new(unsafe { &*facade.cast::<ExportedEp>() }.wrap_compiled_kernels(vec![entry]));
        Self {
            return_mode,
            returns,
            capacities,
            bound,
            bound_fail,
            bound_calls,
            deferred,
            requested,
            metadata_calls,
            refinements,
            factory,
            facade,
            info,
            seen,
            fail,
            calls,
            active,
            panic_next,
        }
    }
    fn state(&mut self) -> *mut std::ffi::c_void {
        let mut state = ptr::null_mut();
        assert!(
            unsafe {
                self.info.vtable.CreateState.unwrap()(
                    &mut self.info.vtable,
                    ptr::null_mut(),
                    &mut state,
                )
            }
            .is_null()
        );
        assert!(!state.is_null());
        state
    }
    fn compute(&mut self, state: *mut std::ffi::c_void) -> *mut ort::OrtStatus {
        unsafe {
            self.info.vtable.Compute.unwrap()(&mut self.info.vtable, state, ptr::dangling_mut())
        }
    }
    fn release(&mut self, state: *mut std::ffi::c_void) {
        unsafe { self.info.vtable.ReleaseState.unwrap()(&mut self.info.vtable, state) }
    }
    fn release_facade(&mut self) {
        if !self.facade.is_null() {
            unsafe { (*self.factory).ReleaseEp.unwrap()(self.factory, self.facade) };
            self.facade = ptr::null_mut();
        }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        self.release_facade();
        assert!(unsafe { factory::release_ep_factory(self.factory) }.is_null());
    }
}

#[test]
fn persistent_workspace_registered_factory_reuses_governed_backing_without_warm_issuer_calls() {
    let books = Arc::new(RecordingGovernor::new_host(256));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = CpuMemoryResources::new(
        DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    // Positive controls catch even zero-byte calls, which lease Drop may skip.
    let before = books.claims();
    let zero = books
        .reserve(
            Tier::Host,
            0,
            MemoryRole::Workspace { step_scoped: false },
            HolderId::new(99),
        )
        .unwrap();
    drop(zero);
    assert_eq!(books.claims(), before + 1);
    let before = books.releases();
    books.probe_zero_release();
    assert_eq!(books.releases(), before + 1);
    let mut fixture = Fixture::new(resources, true, None);
    let state = fixture.state();
    fixture.release_facade();
    assert!(fixture.compute(state).is_null());
    let before = (books.claims(), books.releases());
    for _ in 0..32 {
        assert!(fixture.compute(state).is_null());
    }
    assert_eq!(
        (books.claims(), books.releases()),
        before,
        "fitting warm Compute must make zero issuer callbacks"
    );
    let seen = fixture.seen.lock().unwrap();
    assert_eq!(seen.len(), 33);
    assert!(seen.iter().all(|ptr| *ptr == seen[0]));
    drop(seen);
    assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
    fixture.release(state);
    assert_eq!(
        books.used(Tier::Host),
        64,
        "pool-retained physical backing stays charged"
    );
    drop(fixture);
    drop(pool);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn deferred_workspace_ort_refines_cached_geometry_before_admission_and_skips_warm_quota_calls() {
    let books = Arc::new(RecordingGovernor::new_host(512));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = CpuMemoryResources::new(
        DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let mut fixture = Fixture::new(resources, true, None);
    fixture.deferred.store(true, Ordering::SeqCst);
    fixture.requested.store(0, Ordering::SeqCst);
    let state = fixture.state();
    let before = (books.claims(), books.releases());
    assert!(fixture.compute(state).is_null());
    assert_eq!(
        (books.claims(), books.releases()),
        before,
        "deferred zero is resolved without an issuer callback"
    );
    fixture.requested.store(64, Ordering::SeqCst);
    assert!(fixture.compute(state).is_null());
    let warm = (books.claims(), books.releases());
    for _ in 0..8 {
        assert!(fixture.compute(state).is_null());
    }
    assert_eq!((books.claims(), books.releases()), warm);
    fixture.requested.store(128, Ordering::SeqCst);
    assert!(fixture.compute(state).is_null());
    assert!(
        books.claims() > warm.0,
        "runtime growth must acquire actual capacity"
    );
    let grown = (books.claims(), books.releases());
    fixture.requested.store(64, Ordering::SeqCst);
    assert!(fixture.compute(state).is_null());
    fixture.requested.store(0, Ordering::SeqCst);
    assert!(fixture.compute(state).is_null());
    assert_eq!((books.claims(), books.releases()), grown);
    assert_eq!(
        fixture.metadata_calls.load(Ordering::SeqCst),
        1,
        "only Deferred, never its runtime byte count, enters the geometry cache"
    );
    assert_eq!(fixture.refinements.load(Ordering::SeqCst), 13);
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 13);
    fixture.release(state);
    drop(fixture);
    drop(pool);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn persistent_workspace_compute_failure_stops_subsequent_submissions() {
    let mut fixture = Fixture::new(CpuMemoryResources::default(), true, None);
    let state = fixture.state();
    fixture.fail.store(true, Ordering::SeqCst);
    assert!(!fixture.compute(state).is_null());
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 1);
    fixture.fail.store(false, Ordering::SeqCst);
    assert!(!fixture.compute(state).is_null());
    LAST_ERROR.with(|error| {
        assert!(
            error.borrow().contains("recreate the session"),
            "{}",
            error.borrow()
        )
    });
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 1);
    fixture.release(state);
}

#[test]
fn persistent_workspace_unknown_ordering_is_rejected_before_kernel_or_allocation() {
    let mut fixture = Fixture::new(CpuMemoryResources::default(), false, None);
    let state = fixture.state();
    assert!(!fixture.compute(state).is_null());
    LAST_ERROR.with(|error| {
        assert!(
            error.borrow().contains("registered execution ordering"),
            "{}",
            error.borrow()
        )
    });
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    fixture.release(state);
}
/// Observe real issuer callbacks, including zero-byte requests, while
/// keeping the ledger's pressure/retry protocol intact.
#[derive(Clone)]
pub struct RecordingGovernor(std::sync::Arc<RecordingBooks>);
#[derive(Debug)]
struct RecordingBooks {
    governor: onnx_runtime_memory_governor::LedgerGovernor,
    claims: std::sync::atomic::AtomicUsize,
    releases: std::sync::atomic::AtomicUsize,
}
impl RecordingGovernor {
    pub fn new_host(host_bytes: u64) -> Self {
        Self(std::sync::Arc::new(RecordingBooks {
            governor: onnx_runtime_memory_governor::LedgerGovernor::new(
                onnx_runtime_memory_governor::LeaseLedger::new_for_device(
                    onnx_runtime_memory_api::DeviceKey::HOST,
                    0,
                    host_bytes,
                    0,
                ),
            ),
            claims: std::sync::atomic::AtomicUsize::new(0),
            releases: std::sync::atomic::AtomicUsize::new(0),
        }))
    }
    /// Probe the actual test issuer; MemoryLease deliberately skips a
    /// zero-byte drop, so that wrapper cannot falsify this counter itself.
    pub fn probe_zero_release(&self) {
        onnx_runtime_memory_governor::LeaseAccounting::release(
            self.0.as_ref(),
            onnx_runtime_memory_api::Tier::Host,
            0,
        );
    }
    pub fn claims(&self) -> usize {
        self.0.claims.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn releases(&self) -> usize {
        self.0.releases.load(std::sync::atomic::Ordering::Relaxed)
    }
}
impl onnx_runtime_memory_governor::LeaseAccounting for RecordingBooks {
    fn authority_id(&self) -> Option<onnx_runtime_memory_governor::MemoryAuthorityId> {
        Some(onnx_runtime_memory_governor::MemoryGovernor::authority_id(
            &self.governor,
            onnx_runtime_memory_api::Tier::Host,
        ))
    }
    fn try_claim(
        &self,
        tier: onnx_runtime_memory_api::Tier,
        bytes: u64,
        role: onnx_runtime_memory_api::MemoryRole,
    ) -> std::result::Result<(), onnx_runtime_memory_api::MemoryError> {
        self.claims
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.governor.ledger().try_claim(tier, bytes, role)
    }
    fn release(&self, tier: onnx_runtime_memory_api::Tier, bytes: u64) {
        self.releases
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        onnx_runtime_memory_governor::LeaseAccounting::release(
            self.governor.ledger().as_ref(),
            tier,
            bytes,
        );
    }
}
impl onnx_runtime_memory_governor::MemoryGovernor for RecordingGovernor {
    fn authority_id(
        &self,
        tier: onnx_runtime_memory_api::Tier,
    ) -> onnx_runtime_memory_governor::MemoryAuthorityId {
        self.0.governor.authority_id(tier)
    }
    fn reserve(
        &self,
        tier: onnx_runtime_memory_api::Tier,
        bytes: u64,
        role: onnx_runtime_memory_api::MemoryRole,
        holder: onnx_runtime_memory_governor::HolderId,
    ) -> std::result::Result<
        onnx_runtime_memory_governor::MemoryLease,
        onnx_runtime_memory_api::MemoryError,
    > {
        onnx_runtime_memory_governor::LeaseAccounting::try_claim(
            self.0.as_ref(),
            tier,
            bytes,
            role,
        )?;
        Ok(onnx_runtime_memory_governor::MemoryLease::new(
            tier,
            bytes,
            role,
            holder,
            self.0.clone(),
        ))
    }
    fn available(&self, tier: onnx_runtime_memory_api::Tier) -> u64 {
        self.0.governor.available(tier)
    }
    fn used(&self, tier: onnx_runtime_memory_api::Tier) -> u64 {
        self.0.governor.used(tier)
    }
    fn pressure_registry(
        &self,
        tier: onnx_runtime_memory_api::Tier,
    ) -> Option<onnx_runtime_memory_governor::PressureRegistry> {
        self.0.governor.pressure_registry(tier)
    }
}

#[test]
fn persistent_workspace_capture_preflight_rejects_before_submission_and_retires_state() {
    let checks = Arc::new(AtomicUsize::new(0));
    let seen = checks.clone();
    let preflight: factory::WorkspaceExecutionGuard = Arc::new(move || {
        seen.fetch_add(1, Ordering::SeqCst);
        Err("planned external capture without ownership pins; recreate the session".into())
    });
    let mut fixture = Fixture::new(CpuMemoryResources::default(), true, Some(preflight));
    let state = fixture.state();
    assert!(!fixture.compute(state).is_null());
    assert_eq!(checks.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    LAST_ERROR.with(|error| {
        assert!(
            error.borrow().contains("external capture"),
            "{}",
            error.borrow()
        )
    });
    assert!(!fixture.compute(state).is_null());
    assert_eq!(
        checks.load(Ordering::SeqCst),
        1,
        "retired state must not try submission again"
    );
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    fixture.release(state);
}

#[test]
fn persistent_workspace_serial_nodes_share_peak_capacity_and_one_preflight_per_compute() {
    for (lifetime, second_lifetime) in [
        (
            WorkspaceLifetime::SessionPersistent,
            WorkspaceLifetime::SessionPersistent,
        ),
        (WorkspaceLifetime::StepScoped, WorkspaceLifetime::StepScoped),
        (
            WorkspaceLifetime::SessionPersistent,
            WorkspaceLifetime::StepScoped,
        ),
        (
            WorkspaceLifetime::StepScoped,
            WorkspaceLifetime::SessionPersistent,
        ),
    ] {
        let books = Arc::new(RecordingGovernor::new_host(512));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = CpuMemoryResources::new(
            DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let checks = Arc::new(AtomicUsize::new(0));
        let observed = checks.clone();
        let preflight: factory::WorkspaceExecutionGuard = Arc::new(move || {
            observed.fetch_add(1, Ordering::SeqCst);
            Ok(())
        });
        let mut fixture = Fixture::with_workspace(resources, true, Some(preflight), lifetime, 0);
        let mut entries = std::mem::take(&mut fixture.info.entries);
        entries.push(CompiledKernelEntry {
            kernel: Box::new(ScratchKernel {
                lifetime: second_lifetime,
                preferred: 0,
                capacities: fixture.capacities.clone(),
                bound_warmed: AtomicBool::new(false),
                bound: fixture.bound.clone(),
                bound_fail: fixture.bound_fail.clone(),
                bound_calls: fixture.bound_calls.clone(),
                deferred: fixture.deferred.clone(),
                requested: Arc::new(AtomicUsize::new(128)),
                metadata_calls: Arc::new(AtomicUsize::new(0)),
                refinements: Arc::new(AtomicUsize::new(0)),
                bytes: 128,
                seen: fixture.seen.clone(),
                fail: fixture.fail.clone(),
                calls: fixture.calls.clone(),
                active: fixture.active.clone(),
                panic_next: fixture.panic_next.clone(),
            }),
            num_inputs: 0,
            num_outputs: 0,
            output_dtypes: vec![],
            absent_output_slots: Default::default(),
            shape_inference: ShapeInference::StaticOutputs(vec![]),
            input_slots: vec![],
        });
        fixture.info = Box::new(
            unsafe { &*fixture.facade.cast::<ExportedEp>() }.wrap_compiled_kernels(entries),
        );
        fixture
            .info
            .set_routing(onnx_runtime_ep_plugin::compute::SubgraphRouting {
                input_sources: vec![vec![], vec![]],
                output_sinks: vec![vec![], vec![]],
                num_intermediate_buffers: 0,
            });
        let state = fixture.state();
        assert!(fixture.compute(state).is_null());
        let before = (books.claims(), books.releases());
        for _ in 0..32 {
            assert!(fixture.compute(state).is_null());
        }
        assert_eq!((books.claims(), books.releases()), before);
        assert_eq!(
            checks.load(Ordering::SeqCst),
            33,
            "preflight is per Compute, not per kernel"
        );
        assert_eq!(fixture.calls.load(Ordering::SeqCst), 66);
        let seen = fixture.seen.lock().unwrap();
        assert_eq!(seen.len(), 66);
        if lifetime == second_lifetime {
            assert!(
                seen[2..].iter().all(|address| *address == seen[2]),
                "same-lifetime serial nodes share one peak owner"
            );
        } else {
            assert_ne!(
                seen[2], seen[3],
                "step and persistent owners remain distinct"
            );
            assert!(seen[2..].chunks_exact(2).all(|pair| pair == &seen[2..4]));
        }
        drop(seen);
        fixture.release(state);
        drop(fixture);
        drop(pool);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(books.used(Tier::Host), 0);
    }
}

#[test]
fn persistent_workspace_states_serialize_shared_send_only_kernel_and_keep_distinct_owners() {
    let mut fixture = Fixture::new(CpuMemoryResources::default(), true, None);
    let states = [fixture.state(), fixture.state()];
    let info_address = std::ptr::from_mut(&mut fixture.info.vtable) as usize;
    let compute = fixture.info.vtable.Compute.unwrap();
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for state in states {
            let state_address = state as usize;
            let barrier = &barrier;
            scope.spawn(move || {
                barrier.wait();
                for _ in 0..32 {
                    let status = unsafe {
                        compute(
                            info_address as *mut ort::OrtNodeComputeInfo,
                            state_address as *mut std::ffi::c_void,
                            ptr::dangling_mut(),
                        )
                    };
                    assert!(status.is_null(), "concurrent state execution failed");
                }
            });
        }
    });
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 64);
    let seen = fixture.seen.lock().unwrap();
    assert_eq!(
        seen.iter()
            .copied()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        2,
        "two live states need independent owners"
    );
    drop(seen);
    for state in states {
        fixture.release(state);
    }
}

#[test]
fn persistent_workspace_kernel_panic_rejects_other_states_of_same_compiled_info() {
    let mut fixture = Fixture::new(CpuMemoryResources::default(), true, None);
    let first = fixture.state();
    let second = fixture.state();
    fixture.panic_next.store(true, Ordering::SeqCst);
    assert!(!fixture.compute(first).is_null());
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 1);
    assert!(!fixture.compute(second).is_null());
    LAST_ERROR.with(|error| {
        assert!(
            error
                .borrow()
                .contains("shared compiled kernels were poisoned"),
            "{}",
            error.borrow()
        )
    });
    assert_eq!(
        fixture.calls.load(Ordering::SeqCst),
        1,
        "another state cannot reenter a panicked shared kernel"
    );
    fixture.release(first);
    fixture.release(second);
}

#[test]
fn bound_workspace_ort_retires_failed_state_then_warms_replacement_without_quota() {
    let books = Arc::new(RecordingGovernor::new_host(512));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = CpuMemoryResources::new(
        DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let mut fixture = Fixture::new(resources, true, None);
    fixture.bound.store(true, Ordering::SeqCst);
    fixture.bound_fail.store(true, Ordering::SeqCst);
    let state = fixture.state();
    assert!(!fixture.compute(state).is_null());
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    LAST_ERROR.with(|error| {
        assert!(
            error.borrow().contains("bound planner failure"),
            "{}",
            error.borrow()
        )
    });
    // Preserve the bridge's existing conservative rule: every Compute error
    // retires that state, even if this fixture failed before submission.
    assert!(!fixture.compute(state).is_null());
    assert_eq!(fixture.bound_calls.load(Ordering::SeqCst), 1);
    fixture.release(state);
    let state = fixture.state();
    assert!(fixture.compute(state).is_null());
    assert_eq!(fixture.bound_calls.load(Ordering::SeqCst), 2);
    let callbacks = (books.claims(), books.releases());
    fixture.bound_fail.store(true, Ordering::SeqCst);
    for _ in 0..8 {
        assert!(fixture.compute(state).is_null());
    }
    assert_eq!(fixture.bound_calls.load(Ordering::SeqCst), 2);
    assert!(fixture.bound_fail.load(Ordering::SeqCst));
    assert_eq!((books.claims(), books.releases()), callbacks);
    fixture.release(state);
    drop(fixture);
    drop(pool);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn bound_workspace_ort_final_admission_failure_never_launches_and_retires_prefix() {
    let books = Arc::new(RecordingGovernor::new_host(32));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = CpuMemoryResources::new(
        DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let mut fixture = Fixture::new(resources, true, None);
    fixture.bound.store(true, Ordering::SeqCst);
    let state = fixture.state();
    assert!(!fixture.compute(state).is_null());
    assert_eq!(fixture.bound_calls.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    LAST_ERROR.with(|error| {
        assert!(
            error.borrow().contains("workspace") && error.borrow().contains("64"),
            "{}",
            error.borrow()
        )
    });
    fixture.release(state);
    drop(fixture);
    drop(pool);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn invalid_input_suffix_returns_status_before_kernel_and_new_state_recovers() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ABI_INPUT_DIMS.with(|d| *d.borrow_mut() = None);
            ABI_DATA_CALLS.with(|n| n.set(0));
        }
    }
    let _reset = Reset;
    let books = Arc::new(RecordingGovernor::new_host(256));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = CpuMemoryResources::new(
        DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let mut fixture = Fixture::new(resources, true, None);
    let state = fixture.state();
    ABI_INPUT_DIMS.with(|d| *d.borrow_mut() = Some(vec![0, i64::MAX, i64::MAX]));
    ABI_DATA_CALLS.with(|n| n.set(0));
    assert!(!fixture.compute(state).is_null());
    LAST_ERROR.with(|e| {
        let e = e.borrow();
        assert!(
            e.contains("input 0") && e.contains("axis 0") && e.contains("suffix product"),
            "{e}"
        );
    });
    assert_eq!(ABI_DATA_CALLS.with(std::cell::Cell::get), 0);
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
    ABI_INPUT_DIMS.with(|d| *d.borrow_mut() = None);
    assert!(
        !fixture.compute(state).is_null(),
        "failed state remains retired"
    );
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    fixture.release(state);
    let replacement = fixture.state();
    assert!(fixture.compute(replacement).is_null());
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 1);
    fixture.release(replacement);
    drop(fixture);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn absent_output_scratch_overflow_fails_before_kernel_submission_in_both_compute_paths() {
    use onnx_runtime_ep_plugin::compute::{NodeOutputSink, SubgraphRouting};
    use onnx_runtime_ir::DataType;
    for routed in [false, true] {
        for shape in [vec![usize::MAX, 2], vec![isize::MAX as usize / 8 + 1]] {
            let mut fixture = Fixture::new(CpuMemoryResources::default(), true, None);
            let mut entries = std::mem::take(&mut fixture.info.entries);
            entries[0].num_outputs = 1;
            entries[0].output_dtypes = vec![DataType::Float16];
            entries[0].absent_output_slots.insert(0);
            entries[0].shape_inference = ShapeInference::StaticOutputs(vec![shape]);
            *fixture.info =
                unsafe { &*fixture.facade.cast::<ExportedEp>() }.wrap_compiled_kernels(entries);
            if routed {
                fixture.info.set_routing(SubgraphRouting {
                    input_sources: vec![vec![]],
                    output_sinks: vec![vec![NodeOutputSink::Absent]],
                    num_intermediate_buffers: 0,
                });
            }
            let state = fixture.state();
            assert!(!fixture.compute(state).is_null(), "routed={routed}");
            let error = LAST_ERROR.with(|error| error.borrow().clone());
            assert!(
                error.contains("output slot 0") && error.contains("padded scratch storage"),
                "routed={routed}: {error}"
            );
            assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
            fixture.release(state);
        }
    }
}

#[test]
fn synchronous_step_compute_returns_to_pool_on_success_error_and_unwind() {
    for failure in ["success", "error", "panic"] {
        let books = Arc::new(RecordingGovernor::new_host(256));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = CpuMemoryResources::new(
            DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        // RecordingGovernor deliberately has no range capability: minimum-only
        // implementations must work even with a larger kernel preference.
        let mut fixture =
            Fixture::with_workspace(resources, true, None, WorkspaceLifetime::StepScoped, 192);
        let state = fixture.state();
        assert!(fixture.compute(state).is_null());
        let warm = (books.claims(), books.releases());
        for _ in 0..64 {
            assert!(fixture.compute(state).is_null());
        }
        assert_eq!(
            (books.claims(), books.releases()),
            warm,
            "warm Compute makes zero issuer calls"
        );
        assert!(
            fixture
                .capacities
                .lock()
                .unwrap()
                .iter()
                .all(|&bytes| bytes == 64)
        );
        if failure == "error" {
            fixture.fail.store(true, Ordering::SeqCst);
        }
        if failure == "panic" {
            fixture.panic_next.store(true, Ordering::SeqCst);
        }
        let status = fixture.compute(state);
        assert_eq!(status.is_null(), failure == "success");
        // Trim *before* ReleaseState: proves the guard returned the owner even
        // on errors/unwind, instead of merely hiding it in a retained state.
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(manager.process_used(Tier::Host), 0, "{failure}");
        assert_eq!(books.used(Tier::Host), 0, "{failure}");
        fixture.release(state);
    }
}

#[test]
fn synchronous_step_compute_receives_funded_preference_and_returns_exact_charge() {
    for budget in [64, 128, 192] {
        let books = Arc::new(onnx_runtime_memory_governor::LedgerGovernor::new(
            onnx_runtime_memory_governor::LeaseLedger::new_for_device(
                onnx_runtime_memory_api::DeviceKey::HOST,
                0,
                budget,
                0,
            ),
        ));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = CpuMemoryResources::new(
            DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let mut fixture =
            Fixture::with_workspace(resources, true, None, WorkspaceLifetime::StepScoped, 192);
        let state = fixture.state();
        assert!(fixture.compute(state).is_null());
        assert_eq!(*fixture.capacities.lock().unwrap(), [budget as usize]);
        assert_eq!(books.used(Tier::Host), budget);
        assert_eq!(manager.process_used(Tier::Host), budget);
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        fixture.release(state);
    }
}

#[test]
fn step_return_error_or_panic_preserves_execution_status_and_never_retries() {
    for execution_fails in [false, true] {
        for mode in [1, 2] {
            let mut fixture = Fixture::with_workspace(
                CpuMemoryResources::default(),
                true,
                None,
                WorkspaceLifetime::StepScoped,
                0,
            );
            fixture.return_mode.store(mode, Ordering::SeqCst);
            fixture.fail.store(execution_fails, Ordering::SeqCst);
            RELEASED_STATUSES.with(|count| count.set(0));
            let state = fixture.state();
            assert!(!fixture.compute(state).is_null());
            LAST_ERROR.with(|message| {
                let message = message.borrow();
                assert_eq!(
                    message.contains("planned post-submission failure"),
                    execution_fails,
                    "{message}"
                );
                assert!(
                    message.contains(if mode == 1 {
                        "injected return error"
                    } else {
                        "return panicked"
                    }),
                    "{message}"
                );
            });
            RELEASED_STATUSES.with(|count| {
                assert_eq!(
                    count.get(),
                    usize::from(execution_fails),
                    "original execution status released once when present"
                )
            });
            assert_eq!(fixture.returns.load(Ordering::SeqCst), 1);
            assert!(!fixture.compute(state).is_null(), "lane is retired");
            fixture.release(state);
            assert_eq!(
                fixture.returns.load(Ordering::SeqCst),
                1,
                "consumed owner must never be retried"
            );
        }
    }
}

#[test]
fn step_bound_planner_failure_returns_its_prefix_before_state_release() {
    let books = Arc::new(RecordingGovernor::new_host(256));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = CpuMemoryResources::new(
        DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let mut fixture =
        Fixture::with_workspace(resources, true, None, WorkspaceLifetime::StepScoped, 0);
    fixture.bound.store(true, Ordering::SeqCst);
    fixture.bound_fail.store(true, Ordering::SeqCst);
    let state = fixture.state();
    assert!(!fixture.compute(state).is_null());
    assert_eq!(fixture.bound_calls.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    assert_eq!(fixture.returns.load(Ordering::SeqCst), 1);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    fixture.release(state);
    assert_eq!(fixture.returns.load(Ordering::SeqCst), 1);
}

#[test]
fn optional_only_compute_caches_zero_partial_and_full_offers_and_returns_on_failure() {
    for panic in [false, true] {
        for lifetime in [
            WorkspaceLifetime::StepScoped,
            WorkspaceLifetime::SessionPersistent,
        ] {
            for budget in [0, 32, 192] {
                let books = Arc::new(onnx_runtime_memory_governor::LedgerGovernor::new(
                    onnx_runtime_memory_governor::LeaseLedger::new_for_device(
                        onnx_runtime_memory_api::DeviceKey::HOST,
                        0,
                        budget,
                        0,
                    ),
                ));
                let manager = ProcessMemoryManager::new().unwrap();
                let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
                let resources = CpuMemoryResources::new(
                    DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
                    Default::default(),
                )
                .unwrap()
                .with_workspace_pool(pool.clone())
                .unwrap();
                let mut fixture = Fixture::with_workspace(resources, true, None, lifetime, 192);
                fixture.requested.store(0, Ordering::SeqCst);
                let state = fixture.state();
                assert!(fixture.compute(state).is_null());
                let identity = manager.snapshot().unwrap().allocations[0].identity;
                for _ in 0..32 {
                    assert!(fixture.compute(state).is_null());
                    assert_eq!(
                        manager.snapshot().unwrap().allocations[0].identity,
                        identity
                    );
                }
                assert!(
                    fixture
                        .capacities
                        .lock()
                        .unwrap()
                        .iter()
                        .all(|&bytes| bytes == budget as usize)
                );
                assert_eq!(books.used(Tier::Host), budget);
                if panic {
                    fixture.panic_next.store(true, Ordering::SeqCst);
                } else {
                    fixture.fail.store(true, Ordering::SeqCst);
                }
                assert!(!fixture.compute(state).is_null());
                fixture.release(state);
                pool.trim_idle(u64::MAX).unwrap();
                assert!(manager.snapshot().unwrap().allocations.is_empty());
                assert_eq!(books.used(Tier::Host), 0);
                assert_eq!(manager.process_used(Tier::Host), 0);
            }
        }
    }
}

#[test]
fn optional_only_unsupported_range_keeps_zero_owner_without_warm_issuer_calls() {
    for lifetime in [
        WorkspaceLifetime::StepScoped,
        WorkspaceLifetime::SessionPersistent,
    ] {
        let books = Arc::new(RecordingGovernor::new_host(0));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = CpuMemoryResources::new(
            DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let mut fixture = Fixture::with_workspace(resources, true, None, lifetime, 192);
        fixture.requested.store(0, Ordering::SeqCst);
        let state = fixture.state();
        assert!(fixture.compute(state).is_null());
        let before = (books.claims(), books.releases());
        drop(
            books
                .reserve(
                    Tier::Host,
                    0,
                    MemoryRole::Workspace {
                        step_scoped: matches!(lifetime, WorkspaceLifetime::StepScoped),
                    },
                    HolderId::new(99),
                )
                .unwrap(),
        );
        books.probe_zero_release();
        assert_eq!(
            (books.claims(), books.releases()),
            (before.0 + 1, before.1 + 1)
        );
        let warm = (books.claims(), books.releases());
        for _ in 0..128 {
            assert!(fixture.compute(state).is_null());
        }
        assert_eq!((books.claims(), books.releases()), warm);
        assert!(fixture.capacities.lock().unwrap().iter().all(|&n| n == 0));
        fixture.release(state);
        pool.trim_idle(u64::MAX).unwrap();
        assert!(manager.snapshot().unwrap().allocations.is_empty());
    }
}
