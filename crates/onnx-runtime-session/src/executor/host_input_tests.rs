use super::*;
use crate::HostTensorRef;
use onnx_runtime_ep_api::{EpConfig, KernelMatch};
use onnx_runtime_ir::static_shape;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct ProbeEp {
    cpu: CpuExecutionProvider,
    observed: Arc<AtomicUsize>,
    uploads: AtomicUsize,
    panic_next: Arc<AtomicBool>,
    fail_next: Arc<AtomicBool>,
    cleanup_fault: AtomicUsize,
    faulted_owner: std::sync::Mutex<Option<(onnx_runtime_memory_api::AllocationIdentity, u64)>>,
    faulted_buffer: std::sync::Mutex<Option<DeviceBuffer>>,
}
impl ProbeEp {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
            observed: Default::default(),
            uploads: Default::default(),
            panic_next: Default::default(),
            fail_next: Default::default(),
            cleanup_fault: Default::default(),
            faulted_owner: Default::default(),
            faulted_buffer: Default::default(),
        })
    }
}
struct ProbeKernel {
    inner: Box<dyn Kernel>,
    observed: Arc<AtomicUsize>,
    panic_next: Arc<AtomicBool>,
    fail_next: Arc<AtomicBool>,
}
impl Kernel for ProbeKernel {
    fn execute(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> onnx_runtime_ep_api::Result<()> {
        self.observed
            .store(inputs[0].data_ptr::<u8>() as usize, Ordering::Relaxed);
        assert!(
            !self.panic_next.swap(false, Ordering::Relaxed),
            "host input loan panic witness"
        );
        if self.fail_next.swap(false, Ordering::Relaxed) {
            return Err(onnx_runtime_ep_api::EpError::KernelFailed(
                "scoped Host kernel failure witness".into(),
            ));
        }
        self.inner.execute(inputs, outputs)
    }
}
impl ExecutionProvider for ProbeEp {
    fn name(&self) -> &str {
        "host_input_probe"
    }
    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }
    fn device_id(&self) -> onnx_runtime_ir::DeviceId {
        onnx_runtime_ir::DeviceId::cpu()
    }
    fn initialize(&mut self, config: &EpConfig) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.initialize(config)
    }
    fn shutdown(&mut self) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.shutdown()
    }
    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        self.cpu.supports_op(node, opset, shapes, dtypes, layouts)
    }
    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        Ok(Box::new(ProbeKernel {
            inner: self.cpu.get_kernel(node, shapes, opset)?,
            observed: self.observed.clone(),
            panic_next: self.panic_next.clone(),
            fail_next: self.fail_next.clone(),
        }))
    }
    fn allocate(
        &self,
        bytes: usize,
        alignment: usize,
    ) -> onnx_runtime_ep_api::Result<DeviceBuffer> {
        self.cpu.allocate(bytes, alignment)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> onnx_runtime_ep_api::Result<()> {
        let mode = self.cleanup_fault.load(Ordering::Relaxed);
        if !buffer.is_borrowed()
            && matches!(mode, 2 | 5)
            && self
                .cleanup_fault
                .compare_exchange(mode, 0, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            let owner = buffer
                .managed_owner()
                .expect("fault probe uses its real managed CPU owner");
            *self.faulted_owner.lock().unwrap() = Some((
                owner.identity(),
                buffer.managed_settlement_wait().unwrap().charged_bytes(),
            ));
            if mode == 5 {
                // The unsafe provider retains the actual allocation before
                // unwinding. Its owner/code stay reachable from the poisoned
                // arena; the test does not fake failure by freeing its input.
                *self.faulted_buffer.lock().unwrap() = Some(buffer);
                panic!("injected private arena release panic");
            }
            // An actual rejected managed raw owner is quarantined by its
            // original DeviceBuffer Drop; no backing is freed or refunded.
            drop(buffer);
            return Err(EpError::KernelFailed(
                "injected private arena release failure".into(),
            ));
        }
        self.cpu.deallocate(buffer)
    }
    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        bytes: usize,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.copy(src, dst, bytes)
    }
    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        bytes: usize,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::Fence> {
        self.cpu.copy_async(src, dst, bytes)
    }
    fn copy_from_host(
        &self,
        src: &[u8],
        dst: &mut DeviceBuffer,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.uploads.fetch_add(1, Ordering::Relaxed);
        self.cpu.copy_from_host(src, dst)
    }
    fn supports_overridable_initializer_inputs(&self) -> bool {
        self.cpu.supports_overridable_initializer_inputs()
    }
    fn host_payload_funding(&self) -> Option<onnx_runtime_ep_api::HostPayloadFunding> {
        self.cpu.host_payload_funding()
    }
    fn synchronous_host_workspace(
        &self,
    ) -> Option<&dyn onnx_runtime_ep_api::SynchronousHostWorkspace> {
        self.cpu.synchronous_host_workspace()
    }
    fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
        if self.cleanup_fault.load(Ordering::Relaxed) == 4 {
            panic!("injected private arena sync panic");
        }
        if self.cleanup_fault.load(Ordering::Relaxed) == 1 {
            return Err(EpError::KernelFailed(
                "injected private arena sync failure".into(),
            ));
        }
        self.cpu.sync()
    }
    fn wait_for_deferred_releases(&self) -> onnx_runtime_ep_api::Result<()> {
        if self.cleanup_fault.load(Ordering::Relaxed) == 6 {
            panic!("injected private arena wait panic");
        }
        if self.cleanup_fault.load(Ordering::Relaxed) == 3 {
            return Err(EpError::KernelFailed(
                "injected private arena wait failure".into(),
            ));
        }
        self.cpu.wait_for_deferred_releases()
    }
}

fn graph(passthrough: bool) -> (Graph, ValueId) {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([4]));
    graph.add_input(input);
    let output = if passthrough {
        input
    } else {
        let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(input)],
            vec![output],
        ));
        output
    };
    graph.add_output(output);
    (graph, input)
}

#[test]
fn host_view_reaches_actual_kernel_without_copying_or_retaining_the_source() {
    let ep = ProbeEp::new();
    let (graph, input) = graph(false);
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    for data in [[-1., 2., -3., 4.], [-5., 6., -7., 8.]] {
        let source = Tensor::from_f32(&[4], &data).unwrap();
        assert!(
            (source.as_bytes().as_ptr() as usize)
                .is_multiple_of(TensorLayout::contiguous().alignment)
        );
        let view = HostTensorRef::new(DataType::Float32, &[4], source.as_bytes()).unwrap();
        let output = executor.run_host_inputs(&[("input", view)]).unwrap();
        assert_eq!(output[0].to_vec_f32(), [0., data[1], 0., data[3]]);
        assert_eq!(
            ep.observed.load(Ordering::Relaxed),
            source.as_bytes().as_ptr() as usize
        );
        assert_eq!(ep.uploads.load(Ordering::Relaxed), 0);
        assert!(executor.parked_input_buffers.is_empty());
        assert!(!executor.buffers[&input].is_borrowed());
        assert_ne!(
            executor.buffers[&input].as_ptr() as usize,
            source.as_bytes().as_ptr() as usize
        );
    }
}

#[test]
fn misaligned_host_view_uses_the_existing_copy_guard() {
    let ep = ProbeEp::new();
    let (graph, _) = graph(false);
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let bytes: Vec<u8> = std::iter::once(0)
        .chain([-1f32, 2., -3., 4.].into_iter().flat_map(f32::to_le_bytes))
        .collect();
    let source = Tensor::from_raw(DataType::Uint8, vec![bytes.len()], &bytes).unwrap();
    let raw = &source.as_bytes()[1..];
    assert!(!(raw.as_ptr() as usize).is_multiple_of(TensorLayout::contiguous().alignment));
    let input = HostTensorRef::new(DataType::Float32, &[4], raw).unwrap();
    assert_eq!(
        executor.run_host_inputs(&[("input", input)]).unwrap()[0].to_vec_f32(),
        [0., 2., 0., 4.]
    );
    assert_ne!(ep.observed.load(Ordering::Relaxed), raw.as_ptr() as usize);
    assert_eq!(
        ep.uploads.load(Ordering::Relaxed),
        1,
        "positive control must actually copy"
    );
}

#[test]
fn passthrough_output_cannot_take_ownership_of_borrowed_host_storage() {
    let ep = ProbeEp::new();
    let (graph, _) = graph(true);
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let source = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
    let view = HostTensorRef::new(DataType::Float32, &[4], source.as_bytes()).unwrap();
    let mut outputs = executor.run_host_inputs(&[("input", view)]).unwrap();
    assert_ne!(outputs[0].as_bytes().as_ptr(), source.as_bytes().as_ptr());
    outputs[0].overwrite_bytes(&[0; 16]).unwrap();
    assert_eq!(source.to_vec_f32(), [1., 2., 3., 4.]);
    assert!(
        ep.uploads.load(Ordering::Relaxed) > 0,
        "the graph-output guard must take the copying path"
    );
}

#[test]
fn borrowed_host_input_unwind_ends_the_real_loan_before_source_release() {
    let ep = ProbeEp::new();
    let (graph, input) = graph(false);
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let source = Tensor::from_f32(&[4], &[1.; 4]).unwrap();
    let view = HostTensorRef::new(DataType::Float32, &[4], source.as_bytes()).unwrap();
    ep.panic_next.store(true, Ordering::Relaxed);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || executor.run_host_inputs(&[("input", view)])
        ))
        .is_err()
    );
    assert_eq!(
        ep.observed.load(Ordering::Relaxed),
        source.as_bytes().as_ptr() as usize
    );
    assert!(executor.parked_input_buffers.is_empty());
    assert!(!executor.buffers[&input].is_borrowed());
    drop(source);
    let next = Tensor::from_f32(&[4], &[2.; 4]).unwrap();
    let view = HostTensorRef::new(DataType::Float32, &[4], next.as_bytes()).unwrap();
    assert_eq!(
        executor.run_host_inputs(&[("input", view)]).unwrap()[0].to_vec_f32(),
        [2.; 4]
    );
}

#[test]
fn pure_view_output_is_owned_before_the_borrowed_source_can_expire() {
    let ep = ProbeEp::new();
    let (mut graph, _) = graph(false);
    graph.node_mut(NodeId(0)).op_type = "Identity".into();
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let source = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let input = HostTensorRef::new(DataType::Float32, &[4], source.as_bytes()).unwrap();
    let mut outputs = executor.run_host_inputs(&[("input", input)]).unwrap();
    assert_ne!(outputs[0].as_bytes().as_ptr(), source.as_bytes().as_ptr());
    assert_eq!(outputs[0].to_vec_f32(), [-1., 2., -3., 4.]);
    outputs[0].overwrite_bytes(&[0; 16]).unwrap();
    assert_eq!(source.to_vec_f32(), [-1., 2., -3., 4.]);
    drop(source);
    assert_eq!(outputs[0].to_vec_f32(), [0.; 4]);
}

fn dynamic_session(ep: Arc<ProbeEp>, passthrough: bool) -> (crate::InferenceSession, ValueId) {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let n = graph.create_symbol(Some("rows".into()));
    let shape = vec![onnx_runtime_ir::Dim::Symbolic(n)];
    let input = graph.create_named_value("input", DataType::Float32, shape.clone());
    graph.add_input(input);
    let output = if passthrough {
        input
    } else {
        let output = graph.create_named_value("output", DataType::Float32, shape);
        graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(input)],
            vec![output],
        ));
        output
    };
    graph.add_output(output);
    (
        crate::InferenceSession::from_graph_with_provider(
            graph,
            Arc::new(WeightStore::new()),
            std::path::Path::new("."),
            ep,
            None,
        )
        .unwrap(),
        input,
    )
}
#[test]
fn fixed_host_outputs_survive_failed_execution_and_retry_without_aliasing() {
    let ep = ProbeEp::new();
    let (mut session, _) = dynamic_session(ep.clone(), false);
    let outputs = [(0, DataType::Float32, vec![4])];
    let first = Tensor::from_f32(&[4], &[1.0, -1.0, 2.0, -2.0]).unwrap();
    let old = session
        .run_with_fixed_host_outputs(&[("input", &first)], &outputs)
        .unwrap();
    let snapshot = old[0].as_bytes().to_vec();

    let next = Tensor::from_f32(&[4], &[-3.0, 3.0, -4.0, 4.0]).unwrap();
    ep.fail_next.store(true, Ordering::Relaxed);
    let failure = session.run_with_fixed_host_outputs(&[("input", &next)], &outputs);
    assert!(failure.is_err());
    assert_eq!(old[0].as_bytes(), snapshot);

    let retried = session
        .run_with_fixed_host_outputs(&[("input", &next)], &outputs)
        .unwrap();
    let expected = session.run(&[("input", &next)]).unwrap();
    assert_eq!(retried[0].as_bytes(), expected[0].as_bytes());
    assert_ne!(retried[0].device_ptr(), old[0].device_ptr());
    assert_eq!(old[0].as_bytes(), snapshot);
}

#[test]
fn public_scoped_host_inputs_exclude_dynamic_owned_staging_while_ordinary_run_retains_it() {
    for scoped in [false, true] {
        let ep = ProbeEp::new();
        let (mut session, input) = dynamic_session(ep.clone(), false);
        let empty = Tensor::from_f32(&[0], &[]).unwrap();
        let zero = [0];
        drop(
            session
                .run_host_inputs(&[(
                    "input",
                    HostTensorRef::new(DataType::Float32, &zero, empty.as_bytes()).unwrap(),
                )])
                .unwrap(),
        );
        assert_eq!(
            session.exec.buffers[&input].len(),
            1,
            "positive empty ordinary call materializes its real one-byte owned placeholder"
        );
        let source = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        let shape = [4];
        let view = HostTensorRef::new(DataType::Float32, &shape, source.as_bytes()).unwrap();
        let output = if scoped {
            session.run_scoped_host_inputs(&[("input", view)])
        } else {
            session.run_host_inputs(&[("input", view)])
        }
        .unwrap();
        assert_eq!(output[0].to_vec_f32(), [0., 2., 0., 4.]);
        assert_eq!(
            ep.observed.load(Ordering::Relaxed),
            source.as_bytes().as_ptr() as usize
        );
        if scoped {
            assert!(
                !session.exec.buffers.contains_key(&input),
                "an eligible invocation loan must not retain resized owned input staging"
            );
            assert!(
                session
                    .exec
                    .scratch_external_bindings
                    .inputs
                    .values()
                    .all(|binding| binding.ptr == 0)
            );
        } else {
            assert_eq!(session.exec.buffers[&input].len(), 16);
            assert!(!session.exec.buffers[&input].is_borrowed());
            assert_ne!(
                session.exec.buffers[&input].as_ptr() as usize,
                source.as_bytes().as_ptr() as usize
            );
        }
        assert!(session.exec.parked_input_buffers.is_empty());
    }
}
#[test]
fn public_scoped_host_inputs_clear_actual_loans_on_kernel_error_and_unwind_then_retry() {
    for panic in [false, true] {
        let ep = ProbeEp::new();
        let (mut session, input) = dynamic_session(ep.clone(), false);
        let source = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        let shape = [4];
        let view = HostTensorRef::new(DataType::Float32, &shape, source.as_bytes()).unwrap();
        if panic {
            ep.panic_next.store(true, Ordering::Relaxed);
        } else {
            ep.fail_next.store(true, Ordering::Relaxed);
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            session.run_scoped_host_inputs(&[("input", view)])
        }));
        if panic {
            assert!(result.is_err());
        } else {
            assert!(
                result
                    .unwrap()
                    .unwrap_err()
                    .to_string()
                    .contains("scoped Host kernel failure witness")
            );
        }
        assert_eq!(
            ep.observed.load(Ordering::Relaxed),
            source.as_bytes().as_ptr() as usize
        );
        assert!(session.exec.parked_input_buffers.is_empty());
        assert!(!session.exec.buffers.contains_key(&input));
        assert!(
            session
                .exec
                .scratch_input_infos
                .iter()
                .all(|input| { input.base_ptr == 0 && input.root_len == 0 && !input.present }),
            "ended scoped inputs must not leave dispatch addresses live after error or unwind"
        );
        assert!(
            session
                .exec
                .scratch_external_bindings
                .inputs
                .values()
                .all(|binding| binding.ptr == 0)
        );
        assert!(session.exec.views.is_empty());
        assert!(session.exec.pinned.is_empty());
        drop(source);
        let next = Tensor::from_f32(&[4], &[5.; 4]).unwrap();
        let view = HostTensorRef::new(DataType::Float32, &shape, next.as_bytes()).unwrap();
        assert_eq!(
            session.run_scoped_host_inputs(&[("input", view)]).unwrap()[0].to_vec_f32(),
            [5.; 4]
        );
    }
}
#[test]
fn public_scoped_host_input_output_fallback_owns_its_output_after_the_source_drops() {
    let ep = ProbeEp::new();
    let (mut session, _) = dynamic_session(ep.clone(), true);
    let source = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
    let shape = [4];
    let view = HostTensorRef::new(DataType::Float32, &shape, source.as_bytes()).unwrap();
    let mut outputs = session.run_scoped_host_inputs(&[("input", view)]).unwrap();
    assert_ne!(outputs[0].as_bytes().as_ptr(), source.as_bytes().as_ptr());
    assert!(ep.uploads.load(Ordering::Relaxed) > 0);
    outputs[0].overwrite_bytes(&[0; 16]).unwrap();
    assert_eq!(source.to_vec_f32(), [1., 2., 3., 4.]);
    drop(source);
    assert_eq!(outputs[0].to_vec_f32(), [0.; 4]);
    let next = Tensor::from_f32(&[4], &[6.; 4]).unwrap();
    let view = HostTensorRef::new(DataType::Float32, &shape, next.as_bytes()).unwrap();
    assert_eq!(
        session.run_scoped_host_inputs(&[("input", view)]).unwrap()[0].to_vec_f32(),
        [6.; 4]
    );
    assert_eq!(
        outputs[0].to_vec_f32(),
        [0.; 4],
        "later scoped staging must not mutate the retained old output"
    );
}

/// A temporary historical run must not mistake ordinary scoped-address
/// cleanup for restoration of the original physical executor arena. Ordinary
/// calls legitimately resize staging; scoped calls legitimately remove it.
#[test]
fn managed_dynamic_input_replacement_records_original_arena_owner_transition() {
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    for scoped in [false, true] {
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024 * 1024,
            0,
        )));
        let manager = ProcessMemoryManager::new().unwrap();
        let domain =
            onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
        let resources = onnx_runtime_ep_cpu::CpuMemoryResources::default()
            .with_buffer_memory(domain.clone())
            .unwrap();
        let ep = Arc::new(ProbeEp {
            cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
            observed: Default::default(),
            uploads: Default::default(),
            panic_next: Default::default(),
            fail_next: Default::default(),
            cleanup_fault: Default::default(),
            faulted_owner: Default::default(),
            faulted_buffer: Default::default(),
        });
        let (mut session, input) = dynamic_session(ep.clone(), false);
        let large = Tensor::from_f32(&[3], &[-1., 2., 3.]).unwrap();
        let outputs = session
            .run_host_inputs(&[(
                "input",
                HostTensorRef::new(DataType::Float32, &[3], large.as_bytes()).unwrap(),
            )])
            .unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [0., 2., 3.]);
        for tensor in outputs {
            drop(crate::PendingHostTensor::new(tensor));
        }
        let old = &session.exec.buffers[&input];
        let old_identity = old.managed_owner().unwrap().identity();
        let old_pointer = old.as_ptr() as usize;
        assert_eq!(old.len(), 12);
        assert_eq!(session.exec.buffer_shapes[&input], [3]);
        assert_eq!(domain.retained_bytes(), 0);
        assert_eq!(books.used(Tier::Host), 12);
        assert_eq!(manager.process_used(Tier::Host), 12);
        let small = Tensor::from_f32(&[1], &[7.]).unwrap();
        let view = HostTensorRef::new(DataType::Float32, &[1], small.as_bytes()).unwrap();
        let outputs = if scoped {
            session.run_scoped_host_inputs(&[("input", view)])
        } else {
            session.run_host_inputs(&[("input", view)])
        }
        .unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [7.]);
        for tensor in outputs {
            drop(crate::PendingHostTensor::new(tensor));
        }
        let snapshot = manager.snapshot().unwrap();
        let original = snapshot.allocations.iter().find(|record| record.identity == old_identity).expect("normal retirement retains the actual old funded owner, not a fabricated new accounting record");
        assert_eq!(original.charged_bytes, 12);
        assert_eq!(
            domain.retained_bytes(),
            12,
            "the old published input is now funded idle, not the old live arena slot"
        );
        if scoped {
            assert!(
                !session.exec.buffers.contains_key(&input),
                "existing scoped-address semantics must continue removing eligible owned input staging"
            );
            assert!(!session.exec.buffer_shapes.contains_key(&input));
            assert_eq!(books.used(Tier::Host), 12);
            assert_eq!(manager.process_used(Tier::Host), 12);
        } else {
            let replacement = &session.exec.buffers[&input];
            assert_ne!(
                replacement.managed_owner().unwrap().identity(),
                old_identity
            );
            assert_ne!(replacement.as_ptr() as usize, old_pointer);
            assert_eq!(replacement.len(), 4);
            assert_eq!(session.exec.buffer_shapes[&input], [1]);
            assert_eq!(books.used(Tier::Host), 16);
            assert_eq!(manager.process_used(Tier::Host), 16);
        }
        assert!(session.exec.parked_input_buffers.is_empty());
        assert!(
            session
                .exec
                .scratch_external_bindings
                .inputs
                .values()
                .all(|binding| binding.ptr == 0)
        );
        // Only final actual domain-owner release settles its legitimate idle
        // cache. No rollback path or test pressure oracle trims the global pool.
        drop(session);
        drop(ep);
        drop(domain);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[test]
fn temporary_host_arena_restores_original_managed_slots_after_second_run_error_and_unwind() {
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    for failure in [0, 1, 2] {
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024 * 1024,
            0,
        )));
        let manager = ProcessMemoryManager::new().unwrap();
        let domain =
            onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
        let resources = onnx_runtime_ep_cpu::CpuMemoryResources::default()
            .with_buffer_memory(domain.clone())
            .unwrap();
        let cpu = CpuExecutionProvider::initialized_with_resources(resources).unwrap();
        let funding = cpu
            .resource_domain()
            .unwrap()
            .funding(DeviceKey::HOST)
            .unwrap();
        let ep = Arc::new(ProbeEp {
            cpu,
            observed: Default::default(),
            uploads: Default::default(),
            panic_next: Default::default(),
            fail_next: Default::default(),
            cleanup_fault: Default::default(),
            faulted_owner: Default::default(),
            faulted_buffer: Default::default(),
        });
        let (mut session, input) = dynamic_session(ep.clone(), false);
        let original = Tensor::from_f32(&[3], &[-1., 2., 3.]).unwrap();
        let output = session
            .run_host_inputs(&[(
                "input",
                HostTensorRef::new(DataType::Float32, &[3], original.as_bytes()).unwrap(),
            )])
            .unwrap();
        for tensor in output {
            drop(crate::PendingHostTensor::new(tensor));
        }
        let identity = session.exec.buffers[&input]
            .managed_owner()
            .unwrap()
            .identity();
        let pointer = session.exec.buffers[&input].as_ptr() as usize;
        let baseline = books.used(Tier::Host);
        assert_eq!(baseline, 12);
        assert_eq!(manager.process_used(Tier::Host), baseline);
        assert_eq!(domain.retained_bytes(), 0);
        let ticket = session.begin_temporary_host_arena(&funding, 2).unwrap();
        let small = Tensor::from_f32(&[1], &[7.]).unwrap();
        let inputs = [(
            "input",
            HostTensorRef::new(DataType::Float32, &[1], small.as_bytes()).unwrap(),
        )];
        assert!(
            session.run_host_inputs(&inputs).is_err(),
            "ordinary execution must not consume the private arena"
        );
        let first = session
            .run_in_temporary_host_arena(&ticket, &inputs)
            .unwrap();
        assert_eq!(first[0].to_vec_f32(), [7.]);
        drop(first);
        match failure {
            1 => ep.fail_next.store(true, Ordering::Relaxed),
            2 => ep.panic_next.store(true, Ordering::Relaxed),
            _ => {}
        }
        let second = session.run_in_temporary_host_arena(&ticket, &inputs);
        if failure == 0 {
            assert_eq!(second.unwrap()[0].to_vec_f32(), [7.]);
        } else {
            assert!(second.is_err());
        }
        session.finish_temporary_host_arena(ticket).unwrap();
        let restored = &session.exec.buffers[&input];
        assert_eq!(restored.managed_owner().unwrap().identity(), identity);
        assert_eq!(restored.as_ptr() as usize, pointer);
        assert_eq!(session.exec.buffer_shapes[&input], [3]);
        assert!(session.exec.parked_input_buffers.is_empty());
        assert_eq!(
            domain.retained_bytes(),
            0,
            "temporary new buffers must not become ordinary idle cache"
        );
        assert_eq!(books.used(Tier::Host), baseline);
        assert_eq!(manager.process_used(Tier::Host), baseline);
        drop(session);
        drop(funding);
        drop(ep);
        drop(domain);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

struct ManagedArenaFixture {
    session: crate::InferenceSession,
    input: ValueId,
    ep: Arc<ProbeEp>,
    memory: onnx_runtime_ep_cpu::CpuBufferMemory,
    books: Arc<onnx_runtime_memory_governor::LedgerGovernor>,
    manager: onnx_runtime_memory_governor::ProcessMemoryManager,
    funding: onnx_runtime_ep_api::resources::ResourceFunding,
}
impl ManagedArenaFixture {
    fn new() -> Self {
        Self::build(false)
    }
    fn with_owned_intermediate() -> Self {
        Self::build(true)
    }
    fn build(owned_intermediate: bool) -> Self {
        Self::build_protocol(owned_intermediate, true)
    }
    fn cold_symbolic() -> Self {
        Self::build_protocol(false, false)
    }
    fn build_protocol(owned_intermediate: bool, warm: bool) -> Self {
        use onnx_runtime_memory_api::DeviceKey;
        use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024 * 1024,
            0,
        )));
        let manager = ProcessMemoryManager::new().unwrap();
        let memory =
            onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
        let resources = onnx_runtime_ep_cpu::CpuMemoryResources::default()
            .with_buffer_memory(memory.clone())
            .unwrap();
        let cpu = CpuExecutionProvider::initialized_with_resources(resources).unwrap();
        let funding = cpu
            .resource_domain()
            .unwrap()
            .funding(DeviceKey::HOST)
            .unwrap();
        let ep = Arc::new(ProbeEp {
            cpu,
            observed: Default::default(),
            uploads: Default::default(),
            panic_next: Default::default(),
            fail_next: Default::default(),
            cleanup_fault: Default::default(),
            faulted_owner: Default::default(),
            faulted_buffer: Default::default(),
        });
        let (mut session, input) = if owned_intermediate {
            let mut graph = Graph::new();
            graph.opset_imports.insert(String::new(), 24);
            let n = graph.create_symbol(Some("rows".into()));
            let shape = vec![onnx_runtime_ir::Dim::Symbolic(n)];
            let input = graph.create_named_value("input", DataType::Float32, shape.clone());
            let middle =
                graph.create_named_value("retained_intermediate", DataType::Float32, shape);
            let output = graph.create_named_value("squared_norm", DataType::Float32, vec![]);
            graph.add_input(input);
            graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(input)], vec![middle]));
            graph.insert_node(Node::new(
                NodeId(1),
                "MatMul",
                vec![Some(middle), Some(middle)],
                vec![output],
            ));
            graph.add_output(output);
            (
                crate::InferenceSession::from_graph_with_provider(
                    graph,
                    Arc::new(WeightStore::new()),
                    std::path::Path::new("."),
                    ep.clone(),
                    None,
                )
                .unwrap(),
                input,
            )
        } else {
            dynamic_session(ep.clone(), false)
        };
        if warm {
            let source = Tensor::from_f32(&[3], &[-1., 2., 3.]).unwrap();
            let inputs = [(
                "input",
                HostTensorRef::new(DataType::Float32, &[3], source.as_bytes()).unwrap(),
            )];
            for tensor in session.run_host_inputs(&inputs).unwrap() {
                if owned_intermediate {
                    assert_eq!(tensor.to_vec_f32(), [14.]);
                }
                drop(crate::PendingHostTensor::new(tensor));
            }
        }
        Self {
            session,
            input,
            ep,
            memory,
            books,
            manager,
            funding,
        }
    }
}
fn arena_owner_ids(
    manager: &onnx_runtime_memory_governor::ProcessMemoryManager,
) -> std::collections::HashSet<onnx_runtime_memory_api::AllocationIdentity> {
    manager
        .snapshot()
        .unwrap()
        .allocations
        .into_iter()
        .map(|row| row.identity)
        .collect()
}
fn run_small_private(session: &mut crate::InferenceSession, ticket: &crate::HostArenaTicket) {
    let source = Tensor::from_f32(&[1], &[7.]).unwrap();
    let inputs = [(
        "input",
        HostTensorRef::new(DataType::Float32, &[1], source.as_bytes()).unwrap(),
    )];
    let output = session
        .run_in_temporary_host_arena(ticket, &inputs)
        .unwrap();
    assert_eq!(output[0].to_vec_f32(), [7.]);
    drop(output);
}
#[test]
fn temporary_host_arena_credit_outlives_actual_state_box_and_success_restores_exact_owners() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    let ManagedArenaFixture {
        mut session,
        input,
        ep,
        memory,
        books,
        manager,
        funding,
    } = ManagedArenaFixture::new();
    let baseline = books.used(Tier::Host);
    let original_ids = arena_owner_ids(&manager);
    let identity = session.exec.buffers[&input]
        .managed_owner()
        .unwrap()
        .identity();
    let pointer = session.exec.buffers[&input].as_ptr();
    let ticket = session.begin_temporary_host_arena(&funding, 1).unwrap();
    let credit = books.used(Tier::Host) - baseline;
    assert!(credit >= std::mem::size_of::<super::host_arena::HostArenaOwner>() as u64);
    let events = Arc::new(std::sync::Mutex::new(Vec::new()));
    let observer = super::host_arena::observe_arena_owner_drop(Box::new({
        let events = events.clone();
        let books = books.clone();
        let manager = manager.clone();
        move |phase| {
            events.lock().unwrap().push((
                phase,
                books.used(Tier::Host),
                manager.process_used(Tier::Host),
            ))
        }
    }));
    run_small_private(&mut session, &ticket);
    session.finish_temporary_host_arena(ticket).unwrap();
    assert_eq!(
        *events.lock().unwrap(),
        [
            (
                "state-box-deallocated",
                baseline + credit,
                baseline + credit
            ),
            ("metadata-credit-released", baseline, baseline)
        ]
    );
    drop(observer);
    assert_eq!(
        session.exec.buffers[&input]
            .managed_owner()
            .unwrap()
            .identity(),
        identity
    );
    assert_eq!(session.exec.buffers[&input].as_ptr(), pointer);
    assert_eq!(session.exec.buffer_shapes[&input], [3]);
    assert_eq!(arena_owner_ids(&manager), original_ids);
    assert_eq!(memory.retained_bytes(), 0);
    drop(session);
    drop(funding);
    drop(ep);
    drop(memory);
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        (0, 0)
    );
}
#[test]
fn temporary_host_arena_foreign_funding_and_consumed_ticket_preserve_both_real_frames() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    let mut a = ManagedArenaFixture::new();
    let mut b = ManagedArenaFixture::new();
    let before = (a.books.used(Tier::Host), b.books.used(Tier::Host));
    let a_ids = arena_owner_ids(&a.manager);
    let b_ids = arena_owner_ids(&b.manager);
    let error = match a.session.begin_temporary_host_arena(&b.funding, 1) {
        Ok(_) => panic!("foreign Host funding accepted"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("different Host books/process"),
        "{error}"
    );
    assert_eq!((a.books.used(Tier::Host), b.books.used(Tier::Host)), before);
    assert_eq!(a.manager.process_used(Tier::Host), before.0);
    assert_eq!(b.manager.process_used(Tier::Host), before.1);
    assert_eq!(arena_owner_ids(&a.manager), a_ids);
    assert_eq!(arena_owner_ids(&b.manager), b_ids);
    let ta = a.session.begin_temporary_host_arena(&a.funding, 1).unwrap();
    let tb = b.session.begin_temporary_host_arena(&b.funding, 1).unwrap();
    let error = b.session.finish_temporary_host_arena(ta).unwrap_err();
    assert!(error.to_string().contains("foreign"), "{error}");
    run_small_private(&mut b.session, &tb);
    b.session.finish_temporary_host_arena(tb).unwrap();
    let source = Tensor::from_f32(&[1], &[7.]).unwrap();
    let inputs = [(
        "input",
        HostTensorRef::new(DataType::Float32, &[1], source.as_bytes()).unwrap(),
    )];
    assert!(
        a.session.run_host_inputs(&inputs).is_err(),
        "consuming a foreign ticket must not publish its original frame"
    );
    assert_eq!(a.memory.retained_bytes(), 0);
    assert_eq!(b.memory.retained_bytes(), 0);
    // Session Drop owns the missing ticket's safe cleanup. Only completed normal
    // buffers may subsequently become idle; no failed cleanup is trimmed.
    drop(a.session);
    drop(b.session);
    drop(a.funding);
    drop(b.funding);
    drop(a.ep);
    drop(b.ep);
    assert_eq!(a.books.used(Tier::Host), a.memory.retained_bytes());
    assert_eq!(
        a.manager.process_used(Tier::Host),
        a.memory.retained_bytes()
    );
    assert_eq!(b.books.used(Tier::Host), b.memory.retained_bytes());
    assert_eq!(
        b.manager.process_used(Tier::Host),
        b.memory.retained_bytes()
    );
    drop(a.memory);
    drop(b.memory);
    assert_eq!(
        (a.books.used(Tier::Host), a.manager.process_used(Tier::Host)),
        (0, 0)
    );
    assert_eq!(
        (b.books.used(Tier::Host), b.manager.process_used(Tier::Host)),
        (0, 0)
    );
}
#[test]
fn temporary_host_arena_dropped_ticket_keeps_actual_frame_until_session_drop() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    let ManagedArenaFixture {
        mut session,
        ep,
        memory,
        books,
        manager,
        funding,
        ..
    } = ManagedArenaFixture::new();
    let original_ids = arena_owner_ids(&manager);
    let ticket = session.begin_temporary_host_arena(&funding, 1).unwrap();
    let admitted = books.used(Tier::Host);
    drop(ticket);
    assert_eq!(books.used(Tier::Host), admitted);
    assert_eq!(manager.process_used(Tier::Host), admitted);
    assert_eq!(arena_owner_ids(&manager), original_ids);
    assert_eq!(memory.retained_bytes(), 0);
    let source = Tensor::from_f32(&[1], &[7.]).unwrap();
    assert!(
        session
            .run_host_inputs(&[(
                "input",
                HostTensorRef::new(DataType::Float32, &[1], source.as_bytes()).unwrap()
            )])
            .is_err()
    );
    drop(session);
    drop(funding);
    drop(ep);
    drop(memory);
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        (0, 0)
    );
}
fn private_arena_cleanup_failure(mode: usize, expected: &str) {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{MemoryGovernor, manager::ManagedAllocationState};
    let ManagedArenaFixture {
        mut session,
        input,
        ep,
        memory,
        books,
        manager,
        funding,
    } = ManagedArenaFixture::with_owned_intermediate();
    let baseline = books.used(Tier::Host);
    let old_ids = arena_owner_ids(&manager);
    let identity = session.exec.buffers[&input]
        .managed_owner()
        .unwrap()
        .identity();
    let pointer = session.exec.buffers[&input].as_ptr();
    let mut saved_original_bytes = [0u8; 12];
    ep.cpu
        .copy_to_host(&session.exec.buffers[&input], &mut saved_original_bytes)
        .unwrap();
    let ticket = session.begin_temporary_host_arena(&funding, 1).unwrap();
    let credit = books.used(Tier::Host) - baseline;
    let source = Tensor::from_f32(&[1], &[7.]).unwrap();
    let inputs = [(
        "input",
        HostTensorRef::new(DataType::Float32, &[1], source.as_bytes()).unwrap(),
    )];
    let result = session
        .run_in_temporary_host_arena(&ticket, &inputs)
        .unwrap();
    assert_eq!(result[0].to_vec_f32(), [49.]);
    drop(result);
    let before_finish = books.used(Tier::Host);
    let active_ids = arena_owner_ids(&manager);
    assert!(active_ids.len() > old_ids.len());
    ep.cleanup_fault.store(mode, Ordering::Relaxed);
    let error = session.finish_temporary_host_arena(ticket).unwrap_err();
    assert!(error.to_string().contains(expected), "{error}");
    assert_eq!(
        session.exec.buffers[&input]
            .managed_owner()
            .unwrap()
            .identity(),
        identity
    );
    assert_eq!(session.exec.buffers[&input].as_ptr(), pointer);
    assert_eq!(session.exec.buffer_shapes[&input], [3]);
    let mut original_bytes = [0u8; 12];
    ep.cpu
        .copy_to_host(&session.exec.buffers[&input], &mut original_bytes)
        .unwrap();
    assert_eq!(original_bytes, saved_original_bytes);
    let after_ids = arena_owner_ids(&manager);
    let expected_used = match mode {
        1 | 4 => {
            assert_eq!(after_ids, active_ids);
            before_finish
        }
        2 | 5 => {
            let (fault_id, charge) = ep
                .faulted_owner
                .lock()
                .unwrap()
                .expect("release must reject one actual managed owner");
            let records = manager.snapshot().unwrap();
            let row = records
                .allocations
                .iter()
                .find(|row| row.identity == fault_id)
                .unwrap();
            assert_eq!(row.charged_bytes, charge);
            if mode == 2 {
                assert_eq!(row.state, ManagedAllocationState::Quarantined);
            } else {
                assert_eq!(row.state, ManagedAllocationState::Live);
                assert_eq!(
                    ep.faulted_buffer
                        .lock()
                        .unwrap()
                        .as_ref()
                        .unwrap()
                        .managed_owner()
                        .unwrap()
                        .identity(),
                    fault_id
                );
            }
            let mut expected_ids = old_ids.clone();
            expected_ids.insert(fault_id);
            assert_eq!(after_ids, expected_ids);
            baseline + credit + charge
        }
        3 | 6 => {
            assert_eq!(after_ids, old_ids);
            baseline + credit
        }
        _ => unreachable!(),
    };
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        (expected_used, expected_used)
    );
    assert_eq!(
        memory.retained_bytes(),
        0,
        "failed private storage cannot become ordinary idle"
    );
    let source = Tensor::from_f32(&[1], &[7.]).unwrap();
    let inputs = [(
        "input",
        HostTensorRef::new(DataType::Float32, &[1], source.as_bytes()).unwrap(),
    )];
    assert!(session.run_host_inputs(&inputs).is_err());
    assert!(
        session.begin_temporary_host_arena(&funding, 1).is_err(),
        "failed retirement permanently poisons this generation"
    );
    ep.cleanup_fault.store(0, Ordering::Relaxed);
    drop(session);
    // Failure never refunds the frame credit or unsettled backing, even if the
    // provider would later answer differently. Keep the genuine unresolved owner.
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        (expected_used, expected_used)
    );
    assert_eq!(arena_owner_ids(&manager), after_ids);
    assert_eq!(memory.retained_bytes(), 0);
}
#[test]
fn temporary_host_arena_sync_failure_retains_actual_unsettled_box_and_credit() {
    private_arena_cleanup_failure(1, "sync failure");
}
#[test]
fn temporary_host_arena_release_failure_quarantines_only_actual_rejected_owner() {
    private_arena_cleanup_failure(2, "release failure");
}
#[test]
fn temporary_host_arena_wait_failure_retains_credit_and_permanently_blocks_generation() {
    private_arena_cleanup_failure(3, "wait failure");
}

#[test]
fn temporary_host_arena_readiness_is_allocation_free_under_real_quota_and_refuses_foreign_funding()
{
    use onnx_runtime_ep_api::resources::ResourceClass;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    let ManagedArenaFixture {
        mut session,
        input,
        ep,
        memory,
        books,
        manager,
        funding,
    } = ManagedArenaFixture::new();
    let baseline = books.used(Tier::Host);
    let old_ids = arena_owner_ids(&manager);
    let pointer = session.exec.buffers[&input].as_ptr();
    let blocker = funding
        .reserve(ResourceClass::StepWorkspace, 1024 * 1024 - baseline)
        .unwrap();
    let denied_baseline = books.used(Tier::Host);
    session.validate_temporary_host_arena(&funding).unwrap();
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        (denied_baseline, denied_baseline)
    );
    assert_eq!(arena_owner_ids(&manager), old_ids);
    let error = match session.begin_temporary_host_arena(&funding, 1) {
        Ok(_) => panic!("private arena ignored its actual metadata quota"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("admit native resource capacity"),
        "{error:#}"
    );
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        (denied_baseline, denied_baseline)
    );
    assert_eq!(arena_owner_ids(&manager), old_ids);
    assert_eq!(session.exec.buffers[&input].as_ptr(), pointer);
    assert_eq!(memory.retained_bytes(), 0);
    let foreign = ManagedArenaFixture::new();
    let error = session
        .validate_temporary_host_arena(&foreign.funding)
        .unwrap_err();
    assert!(
        error.to_string().contains("different Host books/process"),
        "{error}"
    );
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        (denied_baseline, denied_baseline)
    );
    drop(blocker);
    let ticket = session.begin_temporary_host_arena(&funding, 1).unwrap();
    run_small_private(&mut session, &ticket);
    session.finish_temporary_host_arena(ticket).unwrap();
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        (baseline, baseline)
    );
    assert_eq!(arena_owner_ids(&manager), old_ids);
    drop(session);
    drop(funding);
    drop(ep);
    drop(memory);
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        (0, 0)
    );
}

#[test]
fn temporary_host_arena_sync_panic_retains_actual_unsettled_box_and_credit() {
    private_arena_cleanup_failure(4, "sync panic");
}
#[test]
fn temporary_host_arena_release_panic_retains_actual_provider_owned_buffer_and_credit() {
    private_arena_cleanup_failure(5, "release panic");
}
#[test]
fn temporary_host_arena_wait_panic_retains_credit_and_permanently_blocks_generation() {
    private_arena_cleanup_failure(6, "wait panic");
}

#[test]
fn temporary_host_arena_readiness_rejects_actual_overridable_initializer_before_reservation() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    let fixture = ManagedArenaFixture::new();
    let mut graph = fixture.session.exec.graph.clone();
    graph.initializers.insert(
        fixture.input,
        onnx_runtime_ir::WeightRef::Inline(Arc::new(onnx_runtime_ir::TensorData::from_raw(
            DataType::Float32,
            vec![3],
            [1_f32, 2., 3.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        ))),
    );
    let mut session = crate::InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(WeightStore::new()),
        std::path::Path::new("."),
        fixture.ep.clone(),
        None,
    )
    .unwrap();
    let before = (
        fixture.books.used(Tier::Host),
        fixture.manager.process_used(Tier::Host),
    );
    let ids = arena_owner_ids(&fixture.manager);
    let observed = fixture.ep.observed.load(Ordering::Relaxed);
    let uploads = fixture.ep.uploads.load(Ordering::Relaxed);
    let error = session
        .validate_temporary_host_arena(&fixture.funding)
        .unwrap_err();
    assert!(
        error.to_string().contains("overridable or writable"),
        "{error}"
    );
    let error = match session.begin_temporary_host_arena(&fixture.funding, 1) {
        Ok(_) => panic!("overridable initializer admitted to readonly private arena"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("overridable or writable"),
        "{error}"
    );
    assert_eq!(
        (
            fixture.books.used(Tier::Host),
            fixture.manager.process_used(Tier::Host)
        ),
        before
    );
    assert_eq!(arena_owner_ids(&fixture.manager), ids);
    assert_eq!(fixture.ep.observed.load(Ordering::Relaxed), observed);
    assert_eq!(fixture.ep.uploads.load(Ordering::Relaxed), uploads);
    drop(session);
}

#[test]
fn temporary_host_arena_rejects_runtime_string_owners_without_changing_ordinary_string_execution() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    let fixture = ManagedArenaFixture::new();
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let value = graph.create_named_value("text", DataType::String, static_shape([1]));
    graph.add_input(value);
    graph.add_output(value);
    let mut session = crate::InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(WeightStore::new()),
        std::path::Path::new("."),
        fixture.ep.clone(),
        None,
    )
    .unwrap();
    let first = Tensor::from_strings(vec![1], vec!["héllo".into()]).unwrap();
    assert_eq!(
        session.run(&[("text", &first)]).unwrap()[0]
            .as_strings()
            .unwrap(),
        ["héllo"]
    );
    let before = (
        fixture.books.used(Tier::Host),
        fixture.manager.process_used(Tier::Host),
    );
    let ids = arena_owner_ids(&fixture.manager);
    let error = session
        .validate_temporary_host_arena(&fixture.funding)
        .unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("text")
            && message.contains("String")
            && message.contains("ordinary Session"),
        "{message}"
    );
    let error = match session.begin_temporary_host_arena(&fixture.funding, 1) {
        Ok(_) => {
            panic!("variable-width runtime payload admitted without a complete owner contract")
        }
        Err(error) => error,
    };
    assert!(error.to_string().contains("fixed-width"), "{error}");
    assert_eq!(
        (
            fixture.books.used(Tier::Host),
            fixture.manager.process_used(Tier::Host)
        ),
        before
    );
    assert_eq!(arena_owner_ids(&fixture.manager), ids);
    let next = Tensor::from_strings(vec![1], vec!["world".into()]).unwrap();
    assert_eq!(
        session.run(&[("text", &next)]).unwrap()[0]
            .as_strings()
            .unwrap(),
        ["world"]
    );
    assert_eq!(first.as_strings().unwrap(), ["héllo"]);
}

/// Cold capability checks must reject a real nested owner before any seed,
/// sibling construction, metadata admission, upload, or kernel invocation.
#[test]
fn temporary_host_arena_cold_scan_readiness_and_begin_reject_without_new_records() {
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1024 * 1024,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::default()
        .with_buffer_memory(memory.clone())
        .unwrap();
    let cpu = CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let funding = cpu
        .resource_domain()
        .unwrap()
        .funding(DeviceKey::HOST)
        .unwrap();
    let ep = Arc::new(ProbeEp {
        cpu,
        observed: Default::default(),
        uploads: Default::default(),
        panic_next: Default::default(),
        fail_next: Default::default(),
        cleanup_fault: Default::default(),
        faulted_owner: Default::default(),
        faulted_buffer: Default::default(),
    });
    // A real recurrent, single-trip Scan: state_out = state + scan_input.
    // Both parent inputs are authored ports; no initializer or model seed runs.
    let mut body = Graph::new();
    body.opset_imports.insert(String::new(), 17);
    let state = body.create_named_value("state", DataType::Float32, static_shape([1]));
    let step = body.create_named_value("step", DataType::Float32, static_shape([1]));
    let next = body.create_named_value("next", DataType::Float32, static_shape([1]));
    body.add_input(state);
    body.add_input(step);
    body.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(state), Some(step)],
        vec![next],
    ));
    let scan_value = body.create_named_value("scan_value", DataType::Float32, static_shape([1]));
    body.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(next)],
        vec![scan_value],
    ));
    body.add_output(next);
    body.add_output(scan_value);
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let initial = graph.create_named_value("initial", DataType::Float32, static_shape([1]));
    let sequence = graph.create_named_value("sequence", DataType::Float32, static_shape([1, 1]));
    let final_state = graph.create_named_value("final_state", DataType::Float32, static_shape([1]));
    let stacked = graph.create_named_value("stacked", DataType::Float32, static_shape([1, 1]));
    graph.add_input(initial);
    graph.add_input(sequence);
    let mut scan = Node::new(
        NodeId(0),
        "Scan",
        vec![Some(initial), Some(sequence)],
        vec![final_state, stacked],
    );
    scan.attributes
        .insert("num_scan_inputs".into(), onnx_runtime_ir::Attribute::Int(1));
    let scan_id = graph.insert_node(scan);
    graph.subgraphs.insert((scan_id, "body".into()), body);
    graph.add_output(final_state);
    graph.add_output(stacked);
    let mut session = crate::InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(WeightStore::new()),
        std::path::Path::new("."),
        ep.clone(),
        None,
    )
    .unwrap();
    assert!(
        !session.decode_inline_ready(),
        "the actual Scan sibling remains unbuilt"
    );
    assert_eq!(
        session.exec.graph.subgraphs.len(),
        1,
        "the loaded graph retains its real nested owner"
    );
    assert!(
        session.exec.subgraph_execs.is_empty(),
        "no child invocation has been prepared"
    );
    assert_eq!(
        ep.observed.load(Ordering::Relaxed),
        0,
        "no kernel has executed"
    );
    assert_eq!(
        ep.uploads.load(Ordering::Relaxed),
        0,
        "no seed has been uploaded"
    );
    let before = (books.used(Tier::Host), manager.process_used(Tier::Host));
    let ids = arena_owner_ids(&manager);
    let external = |m: &ProcessMemoryManager| {
        m.snapshot()
            .unwrap()
            .external_capacities
            .into_iter()
            .map(|r| (r.id, r.bytes, r.process_reserved_bytes))
            .collect::<Vec<_>>()
    };
    let original_external = external(&manager);
    let error = session.validate_temporary_host_arena(&funding).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("nested/container/shared-element"),
        "{error}"
    );
    let error = match session.begin_temporary_host_arena(&funding, 1) {
        Ok(_) => panic!("cold Scan graph admitted without complete nested-owner isolation"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("nested/container/shared-element"),
        "{error}"
    );
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        before
    );
    assert_eq!(
        arena_owner_ids(&manager),
        ids,
        "neither rejection adds actual allocation records"
    );
    assert_eq!(
        external(&manager),
        original_external,
        "neither rejection reserves external metadata"
    );
    assert!(
        !session.decode_inline_ready(),
        "readiness never constructs the lazy sibling"
    );
    assert!(session.exec.subgraph_execs.is_empty());
    assert!(session.exec.temporary_host_arena.is_none());
    assert_eq!(ep.observed.load(Ordering::Relaxed), 0);
    assert_eq!(ep.uploads.load(Ordering::Relaxed), 0);
    drop(session);
    drop(ep);
    drop(funding);
    drop(memory);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn provider_cleanup_preserves_owned_borrowed_and_nonstring_panic_causes() {
    let ep = ProbeEp::new();
    for case in 0..3 {
        let error = cleanup_provider_call::<()>(
            ep.as_ref(),
            "checking cleanup panic context",
            || match case {
                0 => std::panic::panic_any(String::from("owned provider cause")),
                1 => std::panic::panic_any("borrowed provider cause"),
                _ => std::panic::panic_any(7usize),
            },
        )
        .unwrap_err();
        let message = error.to_string();
        let expected = match case {
            0 => "owned provider cause",
            1 => "borrowed provider cause",
            _ => "non-string Rust panic payload",
        };
        assert!(
            message.contains(expected)
                && message.contains("host_input_probe")
                && message.contains("checking cleanup panic context")
                && message.contains("quarantined"),
            "{message}"
        );
    }
}

#[test]
fn temporary_host_arena_accounts_reissued_idle_without_retiring_live_original_owners() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{AllocationSettlementStatus, MemoryGovernor};
    for kernel_error in [false, true] {
        let ManagedArenaFixture {
            mut session,
            input,
            ep,
            memory,
            books,
            manager,
            funding,
        } = ManagedArenaFixture::with_owned_intermediate();
        let active_ids = arena_owner_ids(&manager);
        let live = session
            .exec
            .buffers
            .iter()
            .filter_map(|(&id, buffer)| {
                buffer.managed_owner().map(|owner| {
                    let mut data = vec![0u8; buffer.len()];
                    ep.cpu.copy_to_host(buffer, &mut data).unwrap();
                    (id, owner.identity(), buffer.as_ptr() as usize, data)
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(memory.retained_bytes(), 0);
        // A real ordinary model writes a managed output binding. Its identity
        // is observed through the existing settlement capability, not guessed
        // from its size or role. Normal final Drop then publishes idle reuse.
        let (mut ordinary, _) = dynamic_session(ep.clone(), false);
        let mut binding = DeviceIoBinding::allocate(
            ep.clone(),
            crate::tensor::DeviceBindingSpec {
                input_name: String::new(),
                bind_input: false,
                output_name: Some("output".into()),
                dtype: DataType::Float32,
                physical_shape: vec![1],
                logical_shape: vec![1],
                expose_logical_input_shape: false,
                decode_freeze_safe_mask: false,
                fixed_physical_strides: false,
                allocation_bytes: None,
                committed_ranges: None,
            },
        )
        .unwrap();
        let idle = binding.buffer().managed_settlement_wait().unwrap();
        let idle_id = idle.identity();
        let idle_charge = idle.charged_bytes();
        let source = Tensor::from_f32(&[1], &[7.]).unwrap();
        let inputs = [(
            "input",
            HostTensorRef::new(DataType::Float32, &[1], source.as_bytes()).unwrap(),
        )];
        ordinary
            .run_host_inputs_with_device_bindings(&inputs, std::slice::from_mut(&mut binding))
            .unwrap();
        let mut ordinary_bytes = [0u8; 4];
        ep.cpu
            .copy_to_host(binding.buffer(), &mut ordinary_bytes)
            .unwrap();
        assert_eq!(ordinary_bytes, 7_f32.to_le_bytes());
        drop(ordinary);
        drop(binding);
        assert_eq!(memory.retained_bytes(), idle_charge);
        let baseline = books.used(Tier::Host);
        assert_eq!(manager.process_used(Tier::Host), baseline);
        let ticket = session
            .begin_temporary_host_arena(&funding, if kernel_error { 2 } else { 1 })
            .unwrap();
        let output = session
            .run_in_temporary_host_arena(&ticket, &inputs)
            .unwrap();
        assert_eq!(output[0].to_vec_f32(), [49.]);
        drop(output);
        if kernel_error {
            ep.fail_next.store(true, Ordering::Relaxed);
            assert!(
                session
                    .run_in_temporary_host_arena(&ticket, &inputs)
                    .is_err()
            );
        }
        session.finish_temporary_host_arena(ticket).unwrap();
        for (value, identity, pointer, data) in &live {
            let buffer = &session.exec.buffers[value];
            assert_eq!(buffer.managed_owner().unwrap().identity(), *identity);
            assert_eq!(buffer.as_ptr() as usize, *pointer);
            let mut after = vec![0u8; buffer.len()];
            ep.cpu.copy_to_host(buffer, &mut after).unwrap();
            assert_eq!(&after, data);
        }
        assert_eq!(session.exec.buffer_shapes[&input], [3]);
        let status = idle.status();
        let released = status == AllocationSettlementStatus::Released;
        let expected = baseline - if released { idle_charge } else { 0 };
        assert_eq!(
            (books.used(Tier::Host), manager.process_used(Tier::Host)),
            (expected, expected)
        );
        assert_eq!(
            memory.retained_bytes(),
            if released { 0 } else { idle_charge }
        );
        let mut expected_ids = active_ids;
        if !released {
            expected_ids.insert(idle_id);
        }
        let after = manager.snapshot().unwrap();
        let charged_ids = after
            .allocations
            .iter()
            .filter(|row| {
                row.charged_bytes > 0 || row.physical_bytes.is_some_and(|bytes| bytes > 0)
            })
            .map(|row| row.identity)
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(
            charged_ids, expected_ids,
            "no new private owner may remain; only original live owners and any unreissued idle owner are permitted"
        );
        eprintln!(
            "ACTUAL_ARENA_IDLE_ORIGIN kernel_error={kernel_error} idle={idle_id:?} charge={idle_charge} settlement={status:?} before={baseline} after={} retained={}",
            books.used(Tier::Host),
            memory.retained_bytes()
        );
        drop(idle);
        drop(session);
        drop(funding);
        drop(ep);
        drop(memory);
        assert_eq!(
            (books.used(Tier::Host), manager.process_used(Tier::Host)),
            (0, 0)
        );
    }
}

#[derive(Debug)]
#[repr(align(64))]
struct AlignedArenaInitializer([u8; 12]);
struct FundedArenaInitializer {
    bytes: Box<AlignedArenaInitializer>,
    // Pay for the actual aligned payload, not the diagnostic Weak control block.
    // The Box is completely deallocated before returning its original credit.
    _grant: onnx_runtime_ep_api::resources::ResourceGrant,
}
impl std::fmt::Debug for FundedArenaInitializer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FundedArenaInitializer")
            .field("bytes", &self.bytes)
            .field("admitted_bytes", &self._grant.bytes())
            .finish()
    }
}
#[derive(Debug)]
struct SharedArenaInitializer(Arc<FundedArenaInitializer>);
impl onnx_runtime_ir::TensorByteStorage for SharedArenaInitializer {
    fn as_bytes(&self) -> &[u8] {
        &self.0.bytes.0
    }
}

struct ArenaSourceFiles(std::path::PathBuf);
impl ArenaSourceFiles {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let path = std::env::temp_dir().join(format!(
            "nxrt-arena-initializers-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for ArenaSourceFiles {
    fn drop(&mut self) {
        for name in ["selected.bin", "unrelated.bin"] {
            let path = self.0.join(name);
            if let Err(error) = std::fs::remove_file(&path)
                && error.kind() != std::io::ErrorKind::NotFound
            {
                eprintln!(
                    "initializer test retains mapped source {} until process exit: {error}",
                    path.display()
                );
            }
        }
        if let Err(error) = std::fs::remove_dir(&self.0) {
            eprintln!(
                "initializer test directory {} remains until source cleanup: {error}",
                self.0.display()
            );
        }
    }
}
fn arena_external_receipts(
    manager: &onnx_runtime_memory_governor::ProcessMemoryManager,
) -> std::collections::BTreeMap<u64, u64> {
    manager
        .snapshot()
        .unwrap()
        .external_capacities
        .into_iter()
        .map(|row| (row.id, row.bytes))
        .collect()
}
fn new_arena_source_receipt(
    before: &std::collections::BTreeMap<u64, u64>,
    manager: &onnx_runtime_memory_governor::ProcessMemoryManager,
) -> u64 {
    let added = arena_external_receipts(manager)
        .into_keys()
        .filter(|id| !before.contains_key(id))
        .collect::<Vec<_>>();
    assert_eq!(
        added.len(),
        1,
        "one original source admission must have one actual receipt"
    );
    added[0]
}

#[test]
fn temporary_host_arena_reads_original_inline_and_mapped_initializers_and_retains_only_actual_sources_on_failed_drop()
 {
    use onnx_runtime_ep_api::resources::ResourceClass;
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    for external in [false, true] {
        for sync_failure in [false, true] {
            let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                1024 * 1024,
                0,
            )));
            let manager = ProcessMemoryManager::new().unwrap();
            let memory =
                onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
            let cpu = CpuExecutionProvider::initialized_with_resources(
                onnx_runtime_ep_cpu::CpuMemoryResources::default()
                    .with_buffer_memory(memory.clone())
                    .unwrap(),
            )
            .unwrap();
            let funding = cpu
                .resource_domain()
                .unwrap()
                .funding(DeviceKey::HOST)
                .unwrap();
            let ep = Arc::new(ProbeEp {
                cpu,
                observed: Default::default(),
                uploads: Default::default(),
                panic_next: Default::default(),
                fail_next: Default::default(),
                cleanup_fault: Default::default(),
                faulted_owner: Default::default(),
                faulted_buffer: Default::default(),
            });
            let files = ArenaSourceFiles::new();
            let policy: Arc<dyn onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission> =
                Arc::new(
                    onnx_runtime_ep_api::sources::ResourceMappingAdmission::new(funding.clone())
                        .unwrap(),
                );
            let weak_policy = Arc::downgrade(&policy);
            let mut store = WeightStore::with_mapping_admission(policy.clone());
            drop(policy);
            let unrelated = files.0.join("unrelated.bin");
            std::fs::write(&unrelated, [0xa5u8; 96]).unwrap();
            let before = arena_external_receipts(&manager);
            store.map_external(&unrelated).unwrap();
            let unrelated_receipt = new_arena_source_receipt(&before, &manager);
            let mut data = [0u8; 12];
            for (chunk, value) in data.chunks_exact_mut(4).zip([2_f32, -3., 4.]) {
                chunk.copy_from_slice(&value.to_le_bytes());
            }
            let weak_inline;
            let source_receipt;
            let source_pointer;
            let weight = if external {
                let path = files.0.join("selected.bin");
                let mut file = [0u8; 64];
                file[..12].copy_from_slice(&data);
                std::fs::write(&path, file).unwrap();
                let before = arena_external_receipts(&manager);
                store.map_external(&path).unwrap();
                source_receipt = new_arena_source_receipt(&before, &manager);
                let weight = onnx_runtime_ir::WeightRef::External {
                    path,
                    offset: 0,
                    length: 12,
                    dtype: DataType::Float32,
                    dims: vec![3],
                };
                source_pointer = store.bytes(&weight).unwrap().as_ptr() as usize;
                weak_inline = None;
                weight
            } else {
                let layout = std::alloc::Layout::new::<AlignedArenaInitializer>();
                let before = arena_external_receipts(&manager);
                let grant = funding
                    .reserve(
                        ResourceClass::Weights,
                        u64::try_from(layout.size()).unwrap(),
                    )
                    .unwrap();
                source_receipt = new_arena_source_receipt(&before, &manager);
                let bytes = Arc::new(FundedArenaInitializer {
                    bytes: Box::new(AlignedArenaInitializer(data)),
                    _grant: grant,
                });
                source_pointer = bytes.bytes.0.as_ptr() as usize;
                weak_inline = Some(Arc::downgrade(&bytes));
                onnx_runtime_ir::WeightRef::Inline(Arc::new(onnx_runtime_ir::TensorData {
                    name: Some("immutable_nonzero_weight".into()),
                    dtype: DataType::Float32,
                    dims: vec![3],
                    data: onnx_runtime_ir::TensorBytes::from_storage(SharedArenaInitializer(bytes)),
                    strings: Arc::new(Vec::new()),
                }))
            };
            let mut graph = Graph::new();
            graph.opset_imports.insert(String::new(), 24);
            let w = graph.create_named_value(
                "immutable_nonzero_weight",
                DataType::Float32,
                static_shape([3]),
            );
            graph.set_initializer(w, weight);
            let x = graph.create_named_value("input", DataType::Float32, static_shape([3]));
            graph.add_input(x);
            let y = graph.create_named_value("output", DataType::Float32, static_shape([3]));
            graph.add_output(y);
            graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(w), Some(x)], vec![y]));
            let store = Arc::new(store);
            let weak_store = Arc::downgrade(&store);
            let mut session = crate::InferenceSession::from_graph_with_provider(
                graph,
                store.clone(),
                &files.0,
                ep.clone(),
                None,
            )
            .unwrap();
            drop(store);
            assert!(session.exec.buffers[&w].is_borrowed());
            assert_eq!(session.exec.buffers[&w].as_ptr() as usize, source_pointer);
            let original = Tensor::from_f32(&[3], &[1., 2., 3.]).unwrap();
            let output = session
                .run_host_inputs(&[(
                    "input",
                    HostTensorRef::new(DataType::Float32, &[3], original.as_bytes()).unwrap(),
                )])
                .unwrap();
            assert_eq!(output[0].to_vec_f32(), [3., -1., 7.]);
            for tensor in output {
                drop(crate::PendingHostTensor::new(tensor));
            }
            let source_before = arena_external_receipts(&manager);
            let owner_before = arena_owner_ids(&manager);
            let ticket = session.begin_temporary_host_arena(&funding, 1).unwrap();
            assert!(session.exec.buffers[&w].is_borrowed());
            assert_eq!(session.exec.buffers[&w].as_ptr() as usize, source_pointer);
            let source = Tensor::from_f32(&[3], &[10., 20., 30.]).unwrap();
            let output = session
                .run_in_temporary_host_arena(
                    &ticket,
                    &[(
                        "input",
                        HostTensorRef::new(DataType::Float32, &[3], source.as_bytes()).unwrap(),
                    )],
                )
                .unwrap();
            assert_eq!(output[0].to_vec_f32(), [12., 17., 34.]);
            assert_eq!(
                ep.observed.load(Ordering::Relaxed),
                source_pointer,
                "the actual private kernel must read the original borrowed initializer, not a copied substitute"
            );
            drop(output);
            for (id, bytes) in &source_before {
                assert_eq!(arena_external_receipts(&manager).get(id), Some(bytes));
            }
            if sync_failure {
                ep.cleanup_fault.store(1, Ordering::Relaxed);
            }
            let result = session.finish_temporary_host_arena(ticket);
            if sync_failure {
                assert!(result.unwrap_err().to_string().contains("sync failure"));
            } else {
                result.unwrap();
                assert_eq!(arena_owner_ids(&manager), owner_before);
            }
            assert!(session.exec.buffers[&w].is_borrowed());
            assert_eq!(session.exec.buffers[&w].as_ptr() as usize, source_pointer);
            let mut actual = [0u8; 12];
            ep.cpu
                .copy_to_host(&session.exec.buffers[&w], &mut actual)
                .unwrap();
            assert_eq!(actual, data);
            ep.cleanup_fault.store(0, Ordering::Relaxed);
            drop(session);
            assert!(
                weak_store.upgrade().is_none(),
                "retaining one initializer must not retain the WeightStore catalog"
            );
            let after = arena_external_receipts(&manager);
            assert!(
                !after.contains_key(&unrelated_receipt),
                "unrelated map must unmap and return its actual original grant"
            );
            assert_eq!(
                after.contains_key(&source_receipt),
                sync_failure,
                "only unresolved original source ownership may retain its original receipt"
            );
            assert_eq!(
                weak_policy.upgrade().is_some(),
                external && sync_failure,
                "the selected original mapping retains its exact policy; inline owners must not retain an unrelated mapping policy"
            );
            if let Some(weak) = weak_inline {
                assert_eq!(weak.upgrade().is_some(), sync_failure);
                if let Some(bytes) = weak.upgrade() {
                    assert_eq!(bytes.bytes.0, data);
                }
            }
            if sync_failure {
                assert_eq!(memory.retained_bytes(), 0);
                assert_eq!(books.used(Tier::Host), manager.process_used(Tier::Host));
            } else {
                assert_eq!(books.used(Tier::Host), memory.retained_bytes());
                assert_eq!(manager.process_used(Tier::Host), memory.retained_bytes());
            }
            eprintln!(
                "ACTUAL_ARENA_INITIALIZER_ORIGIN external={external} sync_failure={sync_failure} pointer={source_pointer} source_receipt={source_receipt} unrelated_receipt={unrelated_receipt} source_retained={} unrelated_retained={}",
                after.contains_key(&source_receipt),
                after.contains_key(&unrelated_receipt)
            );
            drop(funding);
            drop(ep);
            drop(memory);
            if !sync_failure {
                assert_eq!(
                    (books.used(Tier::Host), manager.process_used(Tier::Host)),
                    (0, 0)
                );
            }
        }
    }
}

#[test]
fn temporary_host_arena_returned_tensor_keeps_original_provider_and_payload_credit_after_finish() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    let ManagedArenaFixture {
        mut session,
        input,
        ep,
        memory,
        books,
        manager,
        funding,
    } = ManagedArenaFixture::new();
    let baseline = books.used(Tier::Host);
    let old_ids = arena_owner_ids(&manager);
    let pointer = session.exec.buffers[&input].as_ptr();
    let mut original_bytes = [0u8; 12];
    ep.cpu
        .copy_to_host(&session.exec.buffers[&input], &mut original_bytes)
        .unwrap();
    let ticket = session.begin_temporary_host_arena(&funding, 1).unwrap();
    let source = Tensor::from_f32(&[1], &[7.]).unwrap();
    let outputs = session
        .run_in_temporary_host_arena(
            &ticket,
            &[(
                "input",
                HostTensorRef::new(DataType::Float32, &[1], source.as_bytes()).unwrap(),
            )],
        )
        .unwrap();
    session.finish_temporary_host_arena(ticket).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [7.]);
    assert_eq!(session.exec.buffers[&input].as_ptr(), pointer);
    assert_eq!(session.exec.buffer_shapes[&input], [3]);
    let mut restored = [0u8; 12];
    ep.cpu
        .copy_to_host(&session.exec.buffers[&input], &mut restored)
        .unwrap();
    assert_eq!(restored, original_bytes);
    let snapshot = manager.snapshot().unwrap();
    let returned = snapshot
        .allocations
        .iter()
        .filter(|row| !old_ids.contains(&row.identity))
        .collect::<Vec<_>>();
    assert_eq!(
        returned.len(),
        1,
        "the caller-held real return, not an arena container, owns the remaining new allocation"
    );
    let payload = returned[0].charged_bytes;
    assert!(payload > 0);
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        (baseline + payload, baseline + payload)
    );
    assert_eq!(memory.retained_bytes(), 0);
    drop(session);
    assert_eq!(outputs[0].to_vec_f32(), [7.]);
    assert_eq!(books.used(Tier::Host), payload + memory.retained_bytes());
    assert_eq!(
        manager.process_used(Tier::Host),
        payload + memory.retained_bytes()
    );
    drop(funding);
    drop(ep);
    drop(memory);
    assert_eq!(
        outputs[0].to_vec_f32(),
        [7.],
        "the returned value retains its original EP after the Session and external resource handles drop"
    );
    drop(outputs);
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        (0, 0)
    );
}

#[test]
fn temporary_host_arena_cold_symbolic_begin_has_no_execution_and_first_run_restores_owners() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    let ManagedArenaFixture {
        mut session,
        ep,
        memory,
        books,
        manager,
        funding,
        ..
    } = ManagedArenaFixture::cold_symbolic();
    assert!(
        session
            .exec
            .provider_artifact_readiness
            .is_initial_unfinalized()
    );
    assert_eq!(ep.observed.load(Ordering::Relaxed), 0);
    let allocator = crate::HostTensorAllocator::new(ep.clone()).unwrap();
    let mut original = allocator.array::<f32>(2).unwrap();
    original.as_mut_slice().copy_from_slice(&[13., 17.]);
    let original_pointer = original.as_slice().as_ptr();
    let baseline = (books.used(Tier::Host), manager.process_used(Tier::Host));
    let old_ids = arena_owner_ids(&manager);
    let missing = session.run(&[]).unwrap_err();
    let cause = format!("{missing:#}");
    assert!(
        cause.contains("input"),
        "actual missing input must survive cleanup: {cause}"
    );
    assert!(
        !cause.contains("provider artifacts are pending"),
        "cold cleanup must not replace the original input error: {cause}"
    );
    assert_eq!(ep.observed.load(Ordering::Relaxed), 0);
    assert!(
        session.exec.pending_device_validation.is_none(),
        "invalid inputs cannot issue an execution validation receipt"
    );
    assert_eq!(arena_owner_ids(&manager), old_ids);
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        baseline
    );
    session.validate_temporary_host_arena(&funding).unwrap();
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        baseline
    );
    let ticket = session.begin_temporary_host_arena(&funding, 1).unwrap();
    assert!(
        session
            .exec
            .provider_artifact_readiness
            .is_initial_unfinalized()
    );
    assert_eq!(
        ep.observed.load(Ordering::Relaxed),
        0,
        "begin cannot warm up by executing the model"
    );
    run_small_private(&mut session, &ticket);
    assert_ne!(ep.observed.load(Ordering::Relaxed), 0);
    assert!(
        !session
            .exec
            .provider_artifact_readiness
            .is_initial_unfinalized()
    );
    session.finish_temporary_host_arena(ticket).unwrap();
    assert_eq!(arena_owner_ids(&manager), old_ids);
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        baseline
    );
    assert_eq!(memory.retained_bytes(), 0);
    assert_eq!(original.as_slice().as_ptr(), original_pointer);
    assert_eq!(original.as_slice(), [13., 17.]);
}
