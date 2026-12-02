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
}
impl ProbeEp {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
            observed: Default::default(),
            uploads: Default::default(),
            panic_next: Default::default(),
        })
    }
}
struct ProbeKernel {
    inner: Box<dyn Kernel>,
    observed: Arc<AtomicUsize>,
    panic_next: Arc<AtomicBool>,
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
    fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.sync()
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
    let mut executor =
        Executor::build(graph, Arc::new(WeightStore::new()), ep.clone(), None, None).unwrap();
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
    let mut executor =
        Executor::build(graph, Arc::new(WeightStore::new()), ep.clone(), None, None).unwrap();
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
    let mut executor =
        Executor::build(graph, Arc::new(WeightStore::new()), ep.clone(), None, None).unwrap();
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
    let mut executor =
        Executor::build(graph, Arc::new(WeightStore::new()), ep.clone(), None, None).unwrap();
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
    let mut executor =
        Executor::build(graph, Arc::new(WeightStore::new()), ep, None, None).unwrap();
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
