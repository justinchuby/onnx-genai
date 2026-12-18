//! Tests for heterogeneous multi-provider partitioning and execution (#65).
//!
//! The correctness oracle is byte-identical output between a graph executed
//! heterogeneously (nodes split across two providers on two logical devices)
//! and the same graph executed entirely on a single reference provider. Both
//! providers are CPU-backed here so CI can run the placement / partition /
//! transfer-insertion logic without a GPU; the "accelerator" provider reports a
//! distinct, host-accessible logical device ([`DeviceType::Mlx`]) and a
//! restricted capability set, which is exactly the two-logical-CPU-provider
//! shape the design sanctions for CPU testing. A real CUDA end-to-end check is
//! gated separately (GPU-only) and is not part of CI.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nxrt_ir::ModelFunctionKey;
use prost::Message;

use nxrt_ep_api::{
    Cost, DeviceBuffer, DeviceId, DeviceType, EpConfig, EpId, ExecutionProvider, Fence, Kernel,
    KernelMatch, KernelSizedOutputPolicy, Result as EpResult, TensorMut, TensorView,
};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{
    Attribute, DataType, Graph, ModelFunction, Node, NodeId, Shape, TensorData, TensorLayout,
    WeightRef, static_shape,
};
use nxrt_loader::WeightStore;
use nxrt_loader::proto::onnx;

use super::*;

/// A host-backed "accelerator" provider: it executes on the CPU but advertises a
/// distinct, host-accessible logical device and only supports a fixed op set, so
/// a graph must be split across it and the CPU EP.
struct AcceleratorEp {
    inner: CpuExecutionProvider,
    allowed: Vec<&'static str>,
    claim_only: Vec<&'static str>,
    device_sized: Vec<&'static str>,
    unavailable_kernel: bool,
    device: DeviceId,
}

impl AcceleratorEp {
    fn new(allowed: Vec<&'static str>) -> Self {
        let mut inner = CpuExecutionProvider::new().unwrap();
        inner.initialize(&EpConfig::default()).unwrap();
        Self {
            inner,
            allowed,
            claim_only: Vec::new(),
            device_sized: Vec::new(),
            unavailable_kernel: false,
            // Mlx is host-accessible, so the CPU execution path stays valid while
            // the device id differs from CPU:0 for transfer planning.
            device: DeviceId::new(DeviceType::Mlx, 0),
        }
    }

    fn claim_only(allowed: Vec<&'static str>) -> Self {
        let mut ep = Self::new(Vec::new());
        ep.claim_only = allowed;
        ep
    }

    fn device_sized(allowed: Vec<&'static str>) -> Self {
        let mut ep = Self::new(Vec::new());
        ep.device_sized = allowed;
        ep
    }
}

impl ExecutionProvider for AcceleratorEp {
    fn name(&self) -> &str {
        "accel_ep"
    }
    fn device_type(&self) -> DeviceType {
        self.device.device_type
    }
    fn device_id(&self) -> DeviceId {
        self.device
    }
    fn initialize(&mut self, config: &EpConfig) -> EpResult<()> {
        self.inner.initialize(config)
    }
    fn shutdown(&mut self) -> EpResult<()> {
        self.inner.shutdown()
    }
    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        if self.claim_only.contains(&op.op_type.as_str())
            || self.device_sized.contains(&op.op_type.as_str())
        {
            return KernelMatch::Supported {
                workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
                cost: Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous(); op.outputs().len()],
            };
        }
        if self.allowed.contains(&op.op_type.as_str()) {
            self.inner
                .supports_op(op, opset, shapes, input_dtypes, layouts)
        } else {
            KernelMatch::unsupported("accelerator does not support this op")
        }
    }
    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> EpResult<Box<dyn Kernel>> {
        if self.unavailable_kernel {
            return Err(nxrt_ep_api::EpError::NotInitialized);
        }
        if self.device_sized.contains(&op.op_type.as_str()) {
            return Ok(Box::new(DeviceSizedKernel));
        }
        self.inner.get_kernel(op, shapes, opset)
    }
    fn allocate(&self, size: usize, alignment: usize) -> EpResult<DeviceBuffer> {
        self.inner.allocate(size, alignment)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> EpResult<()> {
        if buffer.is_borrowed() {
            return Ok(());
        }
        self.inner.deallocate(buffer)
    }
    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> EpResult<()> {
        self.inner.copy(src, dst, size)
    }
    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> EpResult<Fence> {
        self.inner.copy_async(src, dst, size)
    }
    fn sync(&self) -> EpResult<()> {
        self.inner.sync()
    }
}

struct AsyncAcceleratorEp {
    inner: AcceleratorEp,
    pending: Mutex<Option<(Vec<u8>, usize)>>,
    waits: Arc<AtomicUsize>,
}

struct DeviceSizedKernel;

impl Kernel for DeviceSizedKernel {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> EpResult<()> {
        unreachable!("heterogeneous build must reject this kernel before execution")
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }

    fn kernel_sized_output_policy(&self) -> KernelSizedOutputPolicy {
        KernelSizedOutputPolicy::DeviceWorkspace
    }
}

impl AsyncAcceleratorEp {
    fn new(allowed: Vec<&'static str>, waits: Arc<AtomicUsize>) -> Self {
        Self {
            inner: AcceleratorEp::new(allowed),
            pending: Mutex::new(None),
            waits,
        }
    }
}

impl ExecutionProvider for AsyncAcceleratorEp {
    fn name(&self) -> &str {
        "async_accel_ep"
    }

    fn device_type(&self) -> DeviceType {
        self.inner.device_type()
    }

    fn device_id(&self) -> DeviceId {
        self.inner.device_id()
    }

    fn initialize(&mut self, config: &EpConfig) -> EpResult<()> {
        self.inner.initialize(config)
    }

    fn shutdown(&mut self) -> EpResult<()> {
        self.inner.shutdown()
    }

    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        self.inner
            .supports_op(op, opset, shapes, input_dtypes, layouts)
    }

    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> EpResult<Box<dyn Kernel>> {
        self.inner.get_kernel(op, shapes, opset)
    }

    fn allocate(&self, size: usize, alignment: usize) -> EpResult<DeviceBuffer> {
        let mut buffer = self.inner.allocate(size, alignment)?;
        self.inner.copy_from_host(&vec![0; size], &mut buffer)?;
        Ok(buffer)
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> EpResult<()> {
        self.inner.deallocate(buffer)
    }

    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> EpResult<()> {
        self.inner.copy(src, dst, size)
    }

    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> EpResult<Fence> {
        let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), size) }.to_vec();
        *self.pending.lock().expect("pending copy lock") = Some((bytes, dst.as_mut_ptr() as usize));
        Ok(Fence::new(1))
    }

    fn wait_fence(&self, fence: &Fence) -> EpResult<()> {
        if fence.is_signalled() {
            return Ok(());
        }
        let (bytes, destination) = self
            .pending
            .lock()
            .expect("pending copy lock")
            .take()
            .expect("wait must consume a pending async copy");
        // SAFETY: the destination allocation is owned by the live binding that
        // requested the copy and remains allocated until this wait returns.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), destination as *mut u8, bytes.len());
        }
        self.waits.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> EpResult<()> {
        self.inner.copy_to_host(src, dst)
    }

    fn sync(&self) -> EpResult<()> {
        self.inner.sync()
    }
}

fn cpu_slot(ep: u32) -> ProviderPlacement {
    let mut inner = CpuExecutionProvider::new().unwrap();
    inner.initialize(&EpConfig::default()).unwrap();
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(inner),
    }
}

fn accel_slot(ep: u32, allowed: Vec<&'static str>) -> ProviderPlacement {
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(AcceleratorEp::new(allowed)),
    }
}

fn async_accel_slot(
    ep: u32,
    allowed: Vec<&'static str>,
    waits: Arc<AtomicUsize>,
) -> ProviderPlacement {
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(AsyncAcceleratorEp::new(allowed, waits)),
    }
}

fn claim_only_slot(ep: u32, allowed: Vec<&'static str>) -> ProviderPlacement {
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(AcceleratorEp::claim_only(allowed)),
    }
}

fn device_sized_slot(ep: u32) -> ProviderPlacement {
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(AcceleratorEp::device_sized(vec!["RuntimeSized"])),
    }
}

fn weights() -> Arc<WeightStore> {
    Arc::new(WeightStore::new())
}

/// Build a unary op chain `x -> op0 -> op1 -> ... -> out`.
fn build_chain(ops: &[&str]) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let mut current = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(current);
    for (i, op) in ops.iter().enumerate() {
        let out = graph.create_named_value(format!("t{i}"), DataType::Float32, static_shape([4]));
        graph.insert_node(Node::new(NodeId(0), *op, vec![Some(current)], vec![out]));
        current = out;
    }
    graph.add_output(current);
    graph
}

fn unique_chain_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let relu = graph.create_named_value("relu", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![relu]));
    let unique = graph.create_named_value("unique", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Unique",
        vec![Some(relu)],
        vec![unique],
    ));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(unique)],
        vec![output],
    ));
    graph.add_output(output);
    graph
}

/// Reference execution: the whole graph on a single CPU EP.
fn reference(graph: &Graph, inputs: &[(&str, &Tensor)]) -> Vec<Tensor> {
    let ep = cpu_slot(0).provider;
    let mut exec = crate::session_build::build(
        graph.clone(),
        weights(),
        ep,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    exec.run(inputs).unwrap()
}

fn assert_byte_identical(a: &[Tensor], b: &[Tensor]) {
    assert_eq!(a.len(), b.len(), "output arity differs");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.as_bytes(),
            y.as_bytes(),
            "output {i} is not byte-identical (f32 bits differ)"
        );
    }
}

fn inline_f32(dims: &[usize], data: &[f32]) -> WeightRef {
    WeightRef::Inline(
        TensorData::from_raw(
            DataType::Float32,
            dims.to_vec(),
            data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .into(),
    )
}

fn inline_i64(dims: &[usize], data: &[i64]) -> WeightRef {
    WeightRef::Inline(
        TensorData::from_raw(
            DataType::Int64,
            dims.to_vec(),
            data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .into(),
    )
}

fn add_relu_body(name: &str, inner_call: Option<&str>) -> ModelFunction {
    let mut body = Graph::new();
    body.set_opset_import(String::new(), 17);
    let x = body.create_named_value("X", DataType::Float32, static_shape([4]));
    let b = body.create_named_value("B", DataType::Float32, static_shape([4]));
    body.add_input(x);
    body.add_input(b);
    let y = body.create_named_value("Y", DataType::Float32, static_shape([4]));
    match inner_call {
        Some(inner) => {
            let mut call = Node::new(NodeId(0), inner, vec![Some(x), Some(b)], vec![y]);
            call.set_domain("custom.domain");
            body.insert_node(call);
        }
        None => {
            let sum = body.create_named_value("sum", DataType::Float32, static_shape([4]));
            body.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(x), Some(b)],
                vec![sum],
            ));
            body.insert_node(Node::new(NodeId(0), "Relu", vec![Some(sum)], vec![y]));
        }
    }
    body.add_output(y);
    ModelFunction {
        declaration: onnx::FunctionProto {
            domain: "custom.domain".to_string(),
            name: name.to_string(),
            input: vec!["X".to_string(), "B".to_string()],
            output: vec!["Y".to_string()],
            opset_import: vec![onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 17,
            }],
            ..Default::default()
        },
        body,
    }
}

fn kept_fused_add_relu_graph(nested: bool) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import("custom.domain", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let b = graph.create_named_value("b", DataType::Float32, static_shape([4]));
    graph.set_initializer(b, inline_f32(&[4], &[1.0, -3.0, 10.0, -20.0]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    let op = if nested {
        "OuterFusedAddRelu"
    } else {
        "FusedAddRelu"
    };
    let mut fused = Node::new(NodeId(0), op, vec![Some(x), Some(b)], vec![y]);
    fused.set_domain("custom.domain");
    graph.insert_node(fused);
    graph.add_output(y);
    if nested {
        graph.model_functions.insert(
            ModelFunctionKey::new("custom.domain", "OuterFusedAddRelu", ""),
            add_relu_body("OuterFusedAddRelu", Some("InnerFusedAddRelu")),
        );
        graph.model_functions.insert(
            ModelFunctionKey::new("custom.domain", "InnerFusedAddRelu", ""),
            add_relu_body("InnerFusedAddRelu", None),
        );
    } else {
        graph.model_functions.insert(
            ModelFunctionKey::new("custom.domain", "FusedAddRelu", ""),
            add_relu_body("FusedAddRelu", None),
        );
    }
    graph
}

fn primitive_add_relu_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let b = graph.create_named_value("b", DataType::Float32, static_shape([4]));
    graph.set_initializer(b, inline_f32(&[4], &[1.0, -3.0, 10.0, -20.0]));
    let sum = graph.create_named_value("sum", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(b)],
        vec![sum],
    ));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(sum)], vec![y]));
    graph.add_output(y);
    graph
}

fn op_count(graph: &Graph, op: &str) -> usize {
    graph
        .nodes()
        .iter()
        .filter(|(_, node)| node.op_type == op)
        .count()
}

fn onnx_tensor_type(dims: &[i64]) -> onnx::TypeProto {
    use onnx::tensor_shape_proto::{Dimension, dimension::Value as DV};
    onnx::TypeProto {
        value: Some(onnx::type_proto::Value::TensorType(
            onnx::type_proto::Tensor {
                elem_type: 1,
                shape: Some(onnx::TensorShapeProto {
                    dim: dims
                        .iter()
                        .map(|&n| Dimension {
                            value: Some(DV::DimValue(n)),
                            ..Default::default()
                        })
                        .collect(),
                }),
            },
        )),
        ..Default::default()
    }
}

fn onnx_value_info(name: &str, dims: &[i64]) -> onnx::ValueInfoProto {
    onnx::ValueInfoProto {
        name: name.to_string(),
        r#type: Some(onnx_tensor_type(dims)),
        ..Default::default()
    }
}

fn onnx_f32_initializer(name: &str, data: &[f32]) -> onnx::TensorProto {
    onnx::TensorProto {
        name: name.to_string(),
        data_type: 1,
        dims: vec![data.len() as i64],
        raw_data: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ..Default::default()
    }
}

fn onnx_node(op: &str, inputs: &[&str], outputs: &[&str]) -> onnx::NodeProto {
    onnx::NodeProto {
        op_type: op.to_string(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: outputs.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}

fn onnx_call(op: &str, domain: &str, inputs: &[&str], outputs: &[&str]) -> onnx::NodeProto {
    let mut node = onnx_node(op, inputs, outputs);
    node.domain = domain.to_string();
    node
}

fn onnx_float_attr(name: &str, value: f32) -> onnx::AttributeProto {
    onnx::AttributeProto {
        name: name.to_string(),
        r#type: onnx::attribute_proto::AttributeType::Float as i32,
        f: Some(value),
        ..Default::default()
    }
}

fn onnx_ref_attr(name: &str, ref_attr_name: &str) -> onnx::AttributeProto {
    onnx::AttributeProto {
        name: name.to_string(),
        ref_attr_name: ref_attr_name.to_string(),
        r#type: onnx::attribute_proto::AttributeType::Float as i32,
        ..Default::default()
    }
}

fn onnx_call_with_attrs(
    op: &str,
    domain: &str,
    inputs: &[&str],
    outputs: &[&str],
    attributes: Vec<onnx::AttributeProto>,
) -> onnx::NodeProto {
    let mut node = onnx_call(op, domain, inputs, outputs);
    node.attribute = attributes;
    node
}

fn attributed_leaky_relu_model_bytes() -> Vec<u8> {
    let mut body = onnx_node("LeakyRelu", &["X"], &["Y"]);
    body.attribute = vec![onnx_ref_attr("alpha", "alpha")];
    let func = onnx::FunctionProto {
        name: "ParamLeakyRelu".to_string(),
        domain: "custom.domain".to_string(),
        input: vec!["X".to_string()],
        output: vec!["Y".to_string()],
        attribute: vec!["alpha".to_string()],
        node: vec![body],
        opset_import: vec![onnx::OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        ..Default::default()
    };
    let graph = onnx::GraphProto {
        input: vec![onnx_value_info("x", &[4])],
        output: vec![onnx_value_info("y", &[4])],
        node: vec![onnx_call_with_attrs(
            "ParamLeakyRelu",
            "custom.domain",
            &["x"],
            &["y"],
            vec![onnx_float_attr("alpha", 0.25)],
        )],
        ..Default::default()
    };
    onnx::ModelProto {
        ir_version: 8,
        opset_import: vec![
            onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 17,
            },
            onnx::OperatorSetIdProto {
                domain: "custom.domain".to_string(),
                version: 1,
            },
        ],
        graph: Some(graph),
        functions: vec![func],
        ..Default::default()
    }
    .encode_to_vec()
}

fn fused_add_relu_model_bytes() -> Vec<u8> {
    let func = onnx::FunctionProto {
        name: "FusedAddRelu".to_string(),
        domain: "custom.domain".to_string(),
        input: vec!["X".to_string(), "B".to_string()],
        output: vec!["Y".to_string()],
        node: vec![
            onnx_node("Add", &["X", "B"], &["sum"]),
            onnx_node("Relu", &["sum"], &["Y"]),
        ],
        opset_import: vec![onnx::OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        ..Default::default()
    };
    let graph = onnx::GraphProto {
        input: vec![onnx_value_info("x", &[4])],
        output: vec![onnx_value_info("y", &[4])],
        initializer: vec![onnx_f32_initializer("b", &[1.0, -3.0, 10.0, -20.0])],
        node: vec![onnx_call(
            "FusedAddRelu",
            "custom.domain",
            &["x", "b"],
            &["y"],
        )],
        ..Default::default()
    };
    onnx::ModelProto {
        ir_version: 8,
        opset_import: vec![
            onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 17,
            },
            onnx::OperatorSetIdProto {
                domain: "custom.domain".to_string(),
                version: 1,
            },
        ],
        graph: Some(graph),
        functions: vec![func],
        ..Default::default()
    }
    .encode_to_vec()
}

#[test]
fn pure_cpu_single_partition() {
    // Accelerator supports nothing; every node lands on the CPU EP as one
    // partition, with no cross-device transfers.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec![]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(plan.partitions[0].ep, EpId(1));
    assert!(plan.transfers.is_empty());

    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let out = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_byte_identical(&out, &reference(&graph, &[("x", &x)]));
}

#[test]
fn kept_function_declined_by_assignment_ep_is_inlined_and_runs() {
    let bytes = fused_add_relu_model_bytes();
    let keep = |node: &Node,
                _opset: u64,
                _dtypes: &[DataType],
                _function: &nxrt_ir::onnx::FunctionProto,
                _local_calls: bool| node.op_type == "FusedAddRelu";
    let (graph, store) = nxrt_loader::load_model_bytes_with_weights_filtered(
        &bytes,
        ".",
        &keep,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .expect("filtered load keeps synthetic fused function");
    assert_eq!(
        op_count(&graph, "FusedAddRelu"),
        1,
        "load-time keep predicate should leave the fused function call in the graph"
    );
    let (reference_graph, reference_store) = nxrt_loader::load_model_bytes_with_weights(
        &bytes,
        ".",
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .expect("unfiltered load inlines function body");
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let legalized = plan
        .legalized_graph
        .as_ref()
        .expect("fused function should be legalized");

    assert_eq!(op_count(legalized, "FusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "Add"), 1);
    assert_eq!(op_count(legalized, "Relu"), 1);
    assert!(
        plan.node_placement
            .iter()
            .any(|(&node, &ep)| legalized.node(node).op_type == "Relu" && ep == EpId(0)),
        "primitive body ops should be repartitioned after legalization"
    );

    let x = Tensor::from_f32(&[4], &[-2.0, 4.0, -5.0, 100.0]).unwrap();
    let hetero = execute(
        &plan,
        &graph,
        &store,
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let mut reference_exec = crate::session_build::build(
        reference_graph,
        reference_store,
        cpu_slot(0).provider,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let reference = reference_exec.run(&[("x", &x)]).unwrap();
    assert_byte_identical(&hetero, &reference);
}

#[test]
fn attribute_parameterized_kept_function_binds_during_legalization() {
    let bytes = attributed_leaky_relu_model_bytes();
    let keep = |node: &Node,
                _opset: u64,
                _dtypes: &[DataType],
                _function: &nxrt_ir::onnx::FunctionProto,
                _local_calls: bool| node.op_type == "ParamLeakyRelu";
    let (graph, _store) = nxrt_loader::load_model_bytes_with_weights_filtered(
        &bytes,
        ".",
        &keep,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .expect("filtered load keeps synthetic attributed function");
    assert_eq!(op_count(&graph, "ParamLeakyRelu"), 1);
    let function = graph
        .model_functions
        .get(&ModelFunctionKey::new(
            "custom.domain",
            "ParamLeakyRelu",
            "",
        ))
        .expect("model-local function catalog should retain metadata");
    assert_eq!(function.declaration.attribute, vec!["alpha".to_string()]);

    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default())
        .expect("formal attributes should bind during legalization");
    let legalized = plan.legalized_graph.as_ref().unwrap();
    let leaky = legalized
        .nodes()
        .iter()
        .find(|(_, node)| node.op_type == "LeakyRelu")
        .map(|(_, node)| node)
        .expect("function body should be present");
    assert_eq!(
        leaky.attr("alpha").and_then(Attribute::as_float),
        Some(0.25)
    );
}

#[test]
fn nested_kept_functions_legalize_to_fixpoint() {
    let graph = kept_fused_add_relu_graph(true);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let legalized = plan
        .legalized_graph
        .as_ref()
        .expect("nested fused functions should be legalized");

    assert_eq!(op_count(legalized, "OuterFusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "InnerFusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "Add"), 1);
    assert_eq!(op_count(legalized, "Relu"), 1);

    let x = Tensor::from_f32(&[4], &[-2.0, 4.0, -5.0, 100.0]).unwrap();
    let hetero = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let reference = reference(&primitive_add_relu_graph(), &[("x", &x)]);
    assert_byte_identical(&hetero, &reference);
}

#[test]
fn mixed_plan_uses_one_legalized_graph_for_metadata_and_binding_diagnostics() {
    let graph = kept_fused_add_relu_graph(true);
    let mut plan = crate::session_build::build_with_heterogeneous_enabled(
        graph,
        weights(),
        accel_slot(0, vec!["Relu"]).provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let crate::session_plan::SessionPlan::Mixed {
        scaffold,
        execution,
    } = &plan
    else {
        panic!("Add should stay on Host while Relu runs on the other provider");
    };
    assert!(std::ptr::eq(plan.graph(), execution.graph()));
    assert_eq!(scaffold.graph().num_nodes(), 0);
    assert_eq!(op_count(plan.graph(), "OuterFusedAddRelu"), 0);
    assert_eq!(op_count(plan.graph(), "Relu"), 1);
    assert_eq!(plan.pin_fixed_capacity_kv_capture_symbols(), 0);

    let mut binding = plan
        .core()
        .allocate_device_binding_fixed_strides(
            String::new(),
            "y".into(),
            DataType::Float16,
            vec![1, 1, 1, 1],
            vec![1, 1, 1, 1],
        )
        .unwrap();
    let unchanged = [0x00, 0x3c];
    binding.write_bytes(0, &unchanged).unwrap();
    let positions = 0_i64.to_le_bytes();
    let inputs = [
        (
            "past",
            crate::HostTensorRef::new(DataType::Float16, &[1, 1, 2, 1], &[0; 4]).unwrap(),
        ),
        (
            "positions",
            crate::HostTensorRef::new(DataType::Int64, &[1, 1], &positions).unwrap(),
        ),
    ];
    let error = plan
        .run_with_caller_sized_kv_tails(
            &inputs,
            std::slice::from_mut(&mut binding),
            &[("past", "y")],
            "positions",
            false,
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("terminal output 'y' from 'past' has no caller-sized compact declaration"),
        "{error}"
    );
    assert_eq!(binding.read_bytes_range(0, 2).unwrap(), unchanged);
}

#[test]
fn overloaded_model_function_legalizes_by_exact_identity() {
    let mut graph = kept_fused_add_relu_graph(false);
    let mut selected = graph.model_functions.values().next().unwrap().clone();
    graph.model_functions.clear();

    let mut other = selected.clone();
    other.declaration.overload = "other".to_string();
    let other_nodes: Vec<_> = other.body.nodes().keys().collect();
    for node_id in other_nodes {
        let mut node = other.body.node_mut(node_id);
        if node.op_type == "Relu" {
            node.set_op_type("Abs".to_string());
        }
    }
    selected.declaration.overload = "selected".to_string();
    let graph_nodes: Vec<_> = graph.nodes().keys().collect();
    for node_id in graph_nodes {
        let mut node = graph.node_mut(node_id);
        if node.op_type == "FusedAddRelu" {
            node.set_overload("selected".to_string());
        }
    }
    graph.model_functions.insert(other.key(), other);
    graph.model_functions.insert(selected.key(), selected);

    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let legalized = plan.legalized_graph.as_ref().unwrap();
    assert_eq!(op_count(legalized, "Relu"), 1);
    assert_eq!(op_count(legalized, "Abs"), 0);
}

#[test]
fn claimed_function_stays_kept_when_assigned_provider_supports_it() {
    let graph = kept_fused_add_relu_graph(false);
    let providers = vec![claim_only_slot(0, vec!["FusedAddRelu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert!(
        plan.legalized_graph.is_none(),
        "single-provider-supported fused function should not be decomposed"
    );
    assert_eq!(plan.partitions.len(), 1);
    let fused_node = plan.partitions[0].nodes[0];
    assert_eq!(graph.node(fused_node).op_type, "FusedAddRelu");
    assert_eq!(plan.partitions[0].ep, EpId(0));
}

#[test]
fn fully_accelerator_single_partition() {
    // Accelerator supports every op; one partition on the Mlx device. Only the
    // graph input must be staged host->Mlx.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Abs", "Neg"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(plan.partitions[0].ep, EpId(0));
    assert_eq!(plan.partitions[0].device, DeviceId::new(DeviceType::Mlx, 0));
    // Graph-input staging belongs to the partition executor, not the
    // cross-provider transfer plan.
    assert!(plan.transfers.is_empty());

    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let out = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_byte_identical(&out, &reference(&graph, &[("x", &x)]));
}

#[test]
fn mixed_multiple_partition_boundaries() {
    // Relu(accel) -> Abs(cpu) -> Sqrt(accel) -> Neg(cpu): four partitions and
    // three device crossings, plus the host->accel input transfer.
    let graph = build_chain(&["Relu", "Abs", "Sqrt", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Sqrt"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert_eq!(plan.partitions.len(), 4, "each op is its own partition");
    let eps: Vec<_> = plan.partitions.iter().map(|p| p.ep).collect();
    assert_eq!(eps, vec![EpId(0), EpId(1), EpId(0), EpId(1)]);

    let x = Tensor::from_f32(&[4], &[1.0, 4.0, 9.0, 16.0]).unwrap();
    let hetero = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let reference = reference(&graph, &[("x", &x)]);
    assert_byte_identical(&hetero, &reference);

    // --- Mutation probe 1: misplace execution order (drop the topological
    // guarantee). Running a consumer partition before its producer leaves a
    // boundary input unmaterialized, so execution must fail. ---------------
    let mut misordered = plan.clone();
    misordered.partitions.reverse();
    let broken = execute(
        &misordered,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    );
    assert!(
        broken.is_err(),
        "reversing partition order must break execution (topological order is load-bearing)"
    );

    // --- Mutation probe 2: drop a boundary transfer by clearing a producer
    // partition's outputs, so the downstream partition never receives it. ---
    let mut dropped = plan.clone();
    dropped.partitions[0].outputs.clear();
    let broken2 = execute(
        &dropped,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    );
    assert!(
        broken2.is_err(),
        "dropping a boundary transfer must break execution"
    );

    // --- Restore: the unmutated plan is byte-identical again. --------------
    let restored = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_byte_identical(&restored, &reference);

    // --- Oracle self-check: a single flipped bit is detected. --------------
    let mut corrupted = reference.clone();
    let mut bytes = corrupted[0].as_bytes().to_vec();
    bytes[0] ^= 0x01;
    corrupted[0] = Tensor::from_raw(DataType::Float32, vec![4], &bytes).unwrap();
    assert_ne!(
        hetero[0].as_bytes(),
        corrupted[0].as_bytes(),
        "oracle must detect a one-bit difference"
    );
}

#[test]
fn fan_out_boundary_transfer_is_deduplicated() {
    // Relu(accel) produces `y`; `y` fans out to Abs(cpu) and Neg(cpu), which are
    // two separate CPU partitions on the same device. The Mlx->CPU transfer of
    // `y` must be materialized exactly once, not once per consumer.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    let a = graph.create_named_value("a", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(y)], vec![a]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![b]));
    graph.add_output(a);
    graph.add_output(b);

    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    // Three partitions: {Relu}@Mlx, {Abs}@cpu, {Neg}@cpu.
    assert_eq!(plan.partitions.len(), 3);
    let cpu_dev = DeviceId::cpu();
    let mlx = DeviceId::new(DeviceType::Mlx, 0);
    // Exactly one transfer of `y` onto the CPU device (fan-out dedup), plus one
    // host->Mlx transfer of `x`.
    let y_to_cpu: Vec<_> = plan
        .transfers
        .iter()
        .filter(|t| t.value == y && t.to == cpu_dev)
        .collect();
    assert_eq!(
        y_to_cpu.len(),
        1,
        "fan-out value must be transferred to CPU exactly once"
    );
    assert_eq!(y_to_cpu[0].from, mlx);
    assert_eq!(plan.transfers.iter().filter(|t| t.value == x).count(), 0);

    let x_val = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let out = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x_val)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_byte_identical(&out, &reference(&graph, &[("x", &x_val)]));
}

#[test]
fn topological_order_preserved() {
    // Every producing partition precedes its consumers in the plan order.
    let graph = build_chain(&["Relu", "Abs", "Sqrt", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Sqrt"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    let mut produced_by: std::collections::HashMap<ValueId, usize> = Default::default();
    for (i, part) in plan.partitions.iter().enumerate() {
        for &node in &part.nodes {
            for out in graph.node(node).output_values() {
                produced_by.insert(out, i);
            }
        }
    }
    for (j, part) in plan.partitions.iter().enumerate() {
        for &input in &part.inputs {
            if let Some(&i) = produced_by.get(&input) {
                assert!(i < j, "partition {j} consumes a value produced by {i}");
            }
        }
    }
}

#[test]
fn empty_graph_has_no_partitions() {
    // A graph with a single pass-through value (input == output) and no nodes:
    // no partitions, no transfers; execution returns the input unchanged.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let v = graph.create_named_value("x", DataType::Float32, static_shape([3]));
    graph.add_input(v);
    graph.add_output(v);

    let providers = vec![accel_slot(0, vec![]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert!(plan.partitions.is_empty());
    assert!(plan.transfers.is_empty());

    let x = Tensor::from_f32(&[3], &[7.0, 8.0, 9.0]).unwrap();
    let out = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].as_bytes(), x.as_bytes());
}

#[test]
fn initializer_only_outputs_use_canonical_bytes_including_zero_size() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let values = graph.create_named_value("values", DataType::Int64, static_shape([3]));
    graph.set_initializer(values, inline_i64(&[3], &[7, -2, 99]));
    graph.add_output(values);
    let empty = graph.create_named_value("empty", DataType::Float32, static_shape([0]));
    graph.set_initializer(empty, inline_f32(&[0], &[]));
    graph.add_output(empty);

    let providers = vec![cpu_slot(0)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert!(plan.partitions.is_empty());
    assert!(plan.transfers.is_empty());

    let output = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(output.len(), 2);
    assert_eq!(output[0].dtype, DataType::Int64);
    assert_eq!(output[0].shape, [3]);
    assert_eq!(output[0].device(), DeviceId::cpu());
    assert_eq!(
        output[0].as_bytes(),
        [7i64, -2, 99]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    );
    assert_eq!(output[1].dtype, DataType::Float32);
    assert_eq!(output[1].shape, [0]);
    assert_eq!(output[1].device(), DeviceId::cpu());
    assert!(output[1].as_bytes().is_empty());
}

#[test]
fn initializer_consumed_by_partition_and_returned_as_output_is_not_a_transfer() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let bias = graph.create_named_value("bias", DataType::Float32, static_shape([4]));
    let bias_values = [1.0f32, -3.0, 10.0, -20.0];
    graph.set_initializer(bias, inline_f32(&[4], &bias_values));
    graph.add_output(bias);
    let sum = graph.create_named_value("sum", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(bias)],
        vec![sum],
    ));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(sum)], vec![output]));
    graph.add_output(output);

    let providers = vec![accel_slot(0, vec!["Add"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(
        plan.transfers.len(),
        1,
        "the initializer is attached to its partition, not planned as a transfer"
    );
    let mut executor = HeterogeneousExecutor::build(
        plan,
        &graph,
        &weights(),
        &providers,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let input = Tensor::from_f32(&[4], &[2.0, 4.0, -5.0, 8.0]).unwrap();
    let outputs = executor.run(&[("x", &input)]).unwrap();

    let bias_bytes = bias_values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    assert_eq!(outputs[0].as_bytes(), bias_bytes);
    assert_eq!(outputs[0].device(), DeviceId::cpu());
    assert_eq!(outputs[1].to_vec_f32(), vec![3.0, 1.0, 5.0, 12.0]);
    assert_eq!(executor.last_transfer_count(), 1);
    assert_eq!(executor.last_release_count(sum, EpId(0)), 1);
    assert_eq!(executor.last_release_count(sum, EpId(1)), 1);
    assert_eq!(
        executor.last_release_count(bias, EpId(0)),
        0,
        "canonical initializer storage is owned by the child executor/WeightStore, not duplicated \
         as a heterogeneous resident"
    );
}

#[test]
fn unknown_producerless_output_fails_with_source_classification() {
    let mut graph = Graph::new();
    let orphan = graph.create_named_value("orphan", DataType::Float32, static_shape([1]));
    graph.add_output(orphan);
    let providers = vec![cpu_slot(0)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let error = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[],
        &OnnxLoadLimits::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("orphan"), "{error}");
    assert!(
        error.contains("neither a graph input nor an initializer"),
        "{error}"
    );
    assert!(error.contains("optional absent"), "{error}");
}

#[test]
fn node_unsupported_by_all_providers_fails_before_execution() {
    // No provider supports Sqrt (both slots only advertise Relu), so planning
    // must fail with an actionable error before any execution.
    let graph = build_chain(&["Relu", "Sqrt"]);
    let providers = vec![accel_slot(0, vec!["Relu"]), accel_slot(1, vec!["Relu"])];
    let err = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Sqrt"),
        "error should name the unsupported op: {msg}"
    );
    assert_eq!(
        msg.matches("accelerator does not support this op").count(),
        2,
        "the error must preserve both provider decline reasons: {msg}"
    );
    assert!(msg.contains("ai.onnx::Sqrt"), "{msg}");
    assert!(msg.contains("opset 17"), "{msg}");
}

#[test]
fn placement_is_deterministic_across_runs() {
    let graph = build_chain(&["Relu", "Abs", "Sqrt", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Sqrt"]), cpu_slot(1)];
    let a = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let b = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert_eq!(a.node_placement, b.node_placement);
    assert_eq!(a.partitions, b.partitions);
    assert_eq!(a.transfers, b.transfers);
}

// ---------------------------------------------------------------------------
// Thread-3 Phase 3: default-path classification + fail-closed execution guard.
// ---------------------------------------------------------------------------

#[test]
fn classify_homogeneous_graph_is_single_provider() {
    // The accelerator claims every op, so the whole graph collapses onto ep#0
    // with no cross-device transfers: the caller keeps its single-EP path.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Abs", "Neg"]), cpu_slot(1)];
    match classify_placement(&graph, &providers, &OnnxLoadLimits::default()).unwrap() {
        PlacementDecision::SingleProvider(ep) => assert_eq!(ep, EpId(0)),
        other => panic!("expected SingleProvider, got {other:?}"),
    }
}

#[test]
fn classify_whole_session_cpu_fallback_is_single_provider() {
    // The accelerator claims nothing, so every node lands on the CPU EP: this is
    // the existing whole-session fallback shape, and it must NOT be flagged as
    // heterogeneous (so the guard lets the byte-identical fallback proceed).
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec![]), cpu_slot(1)];
    match classify_placement(&graph, &providers, &OnnxLoadLimits::default()).unwrap() {
        PlacementDecision::SingleProvider(ep) => assert_eq!(ep, EpId(1)),
        other => panic!("expected SingleProvider, got {other:?}"),
    }
}

#[test]
fn classify_mixed_graph_is_heterogeneous() {
    // Relu/Neg on the accelerator, Abs on CPU: a genuine per-op split.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    match classify_placement(&graph, &providers, &OnnxLoadLimits::default()).unwrap() {
        PlacementDecision::Heterogeneous(plan) => {
            assert!(!plan.transfers.is_empty(), "a split needs transfers");
            let eps: std::collections::HashSet<_> = plan.node_placement.values().copied().collect();
            assert_eq!(eps.len(), 2, "nodes must span both providers");
        }
        other => panic!("expected Heterogeneous, got {other:?}"),
    }
}

#[test]
fn ordered_session_prefers_first_whole_graph_provider() {
    use crate::{ExecutionProviderOrder, InferenceSession};

    let graph = build_chain(&["Relu", "Abs"]);
    let order = || {
        let mut whole = AcceleratorEp::new(vec!["Relu", "Abs"]);
        whole.device.index = 1;
        ExecutionProviderOrder::new(accel_slot(0, vec!["Relu"]).provider)
            .then(Arc::new(whole))
            .then(cpu_slot(2).provider)
    };
    let ir_session = InferenceSession::from_graph_with_providers(
        graph.clone(),
        weights(),
        Path::new("."),
        order(),
        None,
    )
    .unwrap();
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
    let bytes_session = InferenceSession::builder()
        .model_bytes(bytes.to_vec())
        .execution_providers(order())
        .build()
        .unwrap();
    let tensor = Tensor::from_f32(&[4], &[-2.0, 1.0, -3.0, 4.0]).unwrap();
    let inputs = [("x", &tensor)];
    let expected = reference(&graph, &inputs);
    for mut session in [ir_session, bytes_session] {
        assert_eq!(session.device_id(), DeviceId::new(DeviceType::Mlx, 1));
        assert!(session.heterogeneous_placement_report().is_none());
        assert_eq!(
            session.run(&inputs).unwrap()[0].as_bytes(),
            expected[0].as_bytes()
        );
    }
}

#[test]
fn ordered_session_can_select_a_whole_provider_for_symbolic_shapes() {
    let mut graph = build_chain(&["Relu", "Abs"]);
    let n = graph.create_symbol(Some("n".into()));
    let values = graph.values().iter().map(|(id, _)| id).collect::<Vec<_>>();
    for id in values {
        graph
            .value_mut(id)
            .set_shape(vec![nxrt_ir::Dim::Symbolic(n)]);
    }
    let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec!["Relu"]).provider)
        .then(cpu_slot(1).provider);
    let mut session = crate::InferenceSession::from_graph_with_providers(
        graph,
        weights(),
        Path::new("."),
        order,
        None,
    )
    .unwrap();
    assert_eq!(session.device_id(), DeviceId::cpu());
    assert!(session.heterogeneous_placement_report().is_none());
    let input = Tensor::from_f32(&[3], &[-1.0, 3.0, 2.0]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        &[0.0, 3.0, 2.0]
    );
}

#[test]
fn ordered_session_selects_a_host_provider_for_the_whole_string_graph() {
    let mut secondary = AcceleratorEp::new(vec!["Neg", "StringConcat"]);
    secondary.device.index = 1;
    let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec!["Neg"]).provider)
        .then(Arc::new(secondary));
    let mut session = crate::InferenceSession::from_graph_with_providers(
        string_then_numeric_graph(),
        weights(),
        Path::new("."),
        order,
        Some(cpu_slot(2).provider),
    )
    .unwrap();
    assert_eq!(session.device_id(), DeviceId::new(DeviceType::Mlx, 1));
    assert!(session.heterogeneous_placement_report().is_none());
    let x = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
    let text =
        Tensor::from_strings(vec![4], ["a", "b", "", "z"].map(String::from).to_vec()).unwrap();
    let output = session.run(&[("x", &x), ("text", &text)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), vec![-1., -2., -3., -4.]);
    assert_eq!(output[1].as_strings().unwrap(), &["aa", "bb", "", "zz"]);
}

#[test]
fn ordered_executor_keeps_automatic_cuda_string_split_but_not_in_strict_mode() {
    let order = || {
        let mut cuda = AcceleratorEp::new(vec!["Neg"]);
        cuda.device = DeviceId::new(DeviceType::Cuda, 0);
        crate::ExecutionProviderOrder::new(Arc::new(cuda))
            .then(accel_slot(1, vec!["StringConcat"]).provider)
    };
    let graph = string_then_numeric_graph();
    let exec = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order(),
        false,
        false,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let report = exec.heterogeneous_placement_report().unwrap();
    assert!(report.contains("1 node(s) on cpu_ep"), "{report}");
    assert!(report.contains("1 node(s) on accel_ep"), "{report}");
    let error = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        order(),
        true,
        false,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject managed strings instead of probing host providers");
    assert!(matches!(
        error,
        crate::error::SessionError::HeterogeneousPlacementRequired { .. }
    ));
}

fn if_with_captured_inputs(cond_name: &str, then_branch: Graph, else_branch: Graph) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let cond = graph.create_named_value(cond_name, DataType::Bool, vec![]);
    let output = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    graph.add_input(cond);
    graph.add_output(output);
    let node = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![output]));
    for (attribute, mut branch) in [("then_branch", then_branch), ("else_branch", else_branch)] {
        branch.set_inputs(vec![]);
        branch.clear_opset_imports();
        graph.set_subgraph(node, attribute, branch);
    }
    graph
}

#[test]
fn ordered_session_probes_even_the_unselected_nested_branch() {
    let mut graph = if_with_captured_inputs(
        "outer",
        if_with_captured_inputs("inner", build_chain(&["Abs"]), build_chain(&["Neg"])),
        build_chain(&["Abs"]),
    );
    let inner = graph.create_named_value("inner", DataType::Bool, vec![]);
    graph.add_input(inner);
    let mut secondary = AcceleratorEp::new(vec!["Abs", "Neg"]);
    secondary.device.index = 1;
    let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec!["Abs"]).provider)
        .then(Arc::new(secondary));
    let mut session = crate::InferenceSession::from_graph_with_providers(
        graph,
        weights(),
        Path::new("."),
        order,
        None,
    )
    .unwrap();
    assert_eq!(session.device_id(), DeviceId::new(DeviceType::Mlx, 1));
    assert!(session.heterogeneous_placement_report().is_none());
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let outer = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    for (inner, expected) in [(1, [1., 2., 3., 4.]), (0, [1., -2., 3., -4.])] {
        let inner = Tensor::from_raw(DataType::Bool, vec![], &[inner]).unwrap();
        let output = session
            .run(&[("x", &x), ("outer", &outer), ("inner", &inner)])
            .unwrap();
        assert_eq!(output[0].to_vec_f32(), expected);
    }
}

#[test]
fn ordered_executor_uses_explicit_fallback_for_an_unsplittable_sequence_graph() {
    let mut graph = build_chain(&["Neg"]);
    let value = graph.outputs()[0];
    let sequence = graph.create_value(DataType::Float32, vec![]);
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceConstruct",
        vec![Some(value)],
        vec![sequence],
    ));
    let output = graph.create_named_value("len", DataType::Int64, vec![]);
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceLength",
        vec![Some(sequence)],
        vec![output],
    ));
    graph.set_outputs(vec![output]);
    let order = || {
        crate::ExecutionProviderOrder::new(accel_slot(0, vec![]).provider)
            .then(accel_slot(1, vec![]).provider)
    };
    let error = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order(),
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("an ineligible split must not introduce an implicit CPU provider");
    assert!(matches!(
        error,
        crate::error::SessionError::OrderedProviderDeclined { .. }
    ));
    let mut executor = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        order(),
        false,
        true,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(executor.device_id(), DeviceId::cpu());
    assert!(executor.heterogeneous_placement_report().is_none());
    let x = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
    assert_eq!(
        executor.run(&[("x", &x)]).unwrap()[0].as_bytes(),
        &1_i64.to_ne_bytes()
    );
}

#[test]
fn ordered_executor_splits_across_explicit_providers_and_cpu_only_when_enabled() {
    use crate::ExecutionProviderOrder;

    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let waits = Arc::new(AtomicUsize::new(0));
    let order = || {
        ExecutionProviderOrder::new(accel_slot(0, vec!["Relu"]).provider)
            .then(async_accel_slot(1, vec!["Relu", "Abs"], Arc::clone(&waits)).provider)
    };
    let tensor = Tensor::from_f32(&[4], &[-2.0, 1.0, -3.0, 4.0]).unwrap();
    let inputs = [("x", &tensor)];
    let expected = reference(&graph, &inputs);
    let mut mixed = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order(),
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let report = mixed.heterogeneous_placement_report().unwrap();
    assert!(report.contains("1 node(s) on accel_ep"));
    assert!(report.contains("1 node(s) on async_accel_ep"));
    assert!(report.contains("1 node(s) on cpu_ep"));
    assert!(report.contains("2 cross-provider transfer(s)"));
    assert_eq!(
        mixed.run(&inputs).unwrap()[0].as_bytes(),
        expected[0].as_bytes()
    );
    assert_eq!(waits.load(Ordering::Relaxed), 1);

    let mut single = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        order(),
        false,
        false,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(single.heterogeneous_placement_report().is_none());
    assert_eq!(single.device_id(), DeviceId::cpu());
    assert_eq!(
        single.run(&inputs).unwrap()[0].as_bytes(),
        expected[0].as_bytes()
    );
}

#[test]
fn ordered_executor_uses_single_fallback_for_ineligible_split_and_preserves_strict_cuda() {
    use crate::ExecutionProviderOrder;

    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let order = || {
        ExecutionProviderOrder::new(Arc::new(AcceleratorEp::device_sized(vec!["Relu"])))
            .then(accel_slot(1, vec![]).provider)
    };
    let mut single = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order(),
        false,
        true,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(single.heterogeneous_placement_report().is_none());
    let tensor = Tensor::from_f32(&[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let inputs = [("x", &tensor)];
    assert_eq!(
        single.run(&inputs).unwrap()[0].as_bytes(),
        reference(&graph, &inputs)[0].as_bytes()
    );
    let error = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        order(),
        true,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject this non-CUDA primary");
    assert!(
        error
            .to_string()
            .contains("SessionRuntimePolicy::require_cuda")
    );
}

#[test]
fn ordered_executor_keeps_mixed_kernel_errors_visible() {
    let mut failing = AcceleratorEp::new(vec!["Relu"]);
    failing.unavailable_kernel = true;
    let order = crate::ExecutionProviderOrder::new(Arc::new(failing))
        .then(accel_slot(1, vec!["Abs"]).provider);
    let error = crate::session_build::build_ordered_with_mode(
        build_chain(&["Relu", "Abs", "Neg"]),
        weights(),
        order,
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("an accepted claim that cannot compile is not mixed ineligibility");
    let message = error.to_string();
    assert!(
        message.contains("Relu") && message.contains("not initialized"),
        "{message}"
    );
}

#[test]
fn classified_heterogeneous_plan_still_executes_byte_identically() {
    // De-latenting proof: a classified mixed plan, executed per-op via the
    // standalone host-staged executor, is byte-identical to the single-EP
    // reference.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let plan = match classify_placement(&graph, &providers, &OnnxLoadLimits::default()).unwrap() {
        PlacementDecision::Heterogeneous(plan) => *plan,
        other => panic!("expected Heterogeneous, got {other:?}"),
    };
    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let hetero = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_byte_identical(&hetero, &reference(&graph, &[("x", &x)]));
}

#[test]
fn accel_cpu_accel_executes_with_two_planned_transfers_and_owned_lifetimes() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let accel_nodes = plan
        .node_placement
        .values()
        .filter(|&&ep| ep == EpId(0))
        .count();
    let cpu_nodes = plan
        .node_placement
        .values()
        .filter(|&&ep| ep == EpId(1))
        .count();
    assert_eq!((accel_nodes, cpu_nodes), (2, 1));
    assert_eq!(
        plan.transfers.len(),
        2,
        "only Accel->CPU and CPU->Accel edges are transfers"
    );

    let boundary = |name| {
        graph
            .values()
            .iter()
            .find_map(|(id, value)| (value.name.as_deref() == Some(name)).then_some(id))
            .unwrap()
    };
    let first_boundary = boundary("t0");
    let second_boundary = boundary("t1");
    let mut executor = HeterogeneousExecutor::build(
        plan,
        &graph,
        &weights(),
        &providers,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let output = executor.run(&[("x", &x)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), vec![-0.0, -2.0, -0.0, -4.0]);
    assert_eq!(executor.last_transfer_count(), 2);
    for (value, source, destination) in [
        (first_boundary, EpId(0), EpId(1)),
        (second_boundary, EpId(1), EpId(0)),
    ] {
        assert_eq!(executor.last_release_count(value, source), 1);
        assert_eq!(executor.last_release_count(value, destination), 1);
    }
    assert!(
        executor
            .placement_report()
            .contains("2 node(s) on accel_ep")
    );
    assert!(executor.placement_report().contains("1 node(s) on cpu_ep"));
    assert!(
        executor
            .placement_report()
            .contains("2 cross-provider transfer(s)")
    );
}

#[test]
fn default_executor_opt_in_uses_mixed_plan_instead_of_whole_cpu_fallback() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let accelerator: Arc<dyn ExecutionProvider> = Arc::new(AcceleratorEp::new(vec!["Relu", "Neg"]));
    let mut executor = crate::session_build::build_with_heterogeneous_enabled(
        graph,
        weights(),
        accelerator,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(
        executor
            .core()
            .execution_provider_fallback_report()
            .is_none(),
        "mixed execution must not retain a whole-session CPU fallback report"
    );
    let report = executor
        .heterogeneous_placement_report()
        .expect("the opt-in executor must expose placement");
    assert!(report.contains("2 node(s) on accel_ep"), "{report}");
    assert!(report.contains("1 node(s) on cpu_ep"), "{report}");
    assert!(report.contains("2 cross-provider transfer(s)"), "{report}");

    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    assert_eq!(
        executor.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        vec![-0.0, -2.0, -0.0, -4.0]
    );

    let binding_error = executor
        .run_with_device_bindings(&[("x", &x)], &mut [])
        .unwrap_err()
        .to_string();
    assert!(binding_error.contains("persistent device bindings"));
    let capture_error = match executor.try_capture_with_device_bindings(&[("x", &x)], &mut []) {
        Err(error) => error.to_string(),
        Ok(_) => panic!("mixed-provider capture must fail closed"),
    };
    assert!(capture_error.contains("device-graph capture"));
}

#[test]
fn strict_cuda_declines_text_before_partition_execution() {
    let graph = string_then_numeric_graph();
    let mut cuda = AcceleratorEp::new(vec!["Neg"]);
    cuda.device = DeviceId::new(DeviceType::Cuda, 0);
    let error = crate::session_build::build_with_mode(
        graph,
        weights(),
        Arc::new(cuda),
        true,
        false,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject a graph with managed string nodes");
    let crate::SessionError::HeterogeneousPlacementRequired { unsupported_nodes } = error else {
        panic!("unexpected strict CUDA failure: {error}");
    };
    assert!(
        unsupported_nodes.contains("StringConcat"),
        "{unsupported_nodes}"
    );
    assert!(
        unsupported_nodes.contains("no device representation"),
        "{unsupported_nodes}"
    );
}

#[test]
fn equal_string_strict_cuda_declines_and_hetero_transfers_only_bool() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 19);
    let lhs = graph.create_named_value("lhs", DataType::String, static_shape([2, 1]));
    let rhs = graph.create_named_value("rhs", DataType::String, static_shape([3]));
    graph.add_input(lhs);
    graph.add_input(rhs);
    let equal = graph.create_named_value("matches", DataType::Bool, static_shape([2, 3]));
    let eq_node = graph.insert_node(Node::new(
        NodeId(0),
        "Equal",
        vec![Some(lhs), Some(rhs)],
        vec![equal],
    ));
    let negated = graph.create_named_value("negated", DataType::Bool, static_shape([2, 3]));
    let not_node = graph.insert_node(Node::new(
        NodeId(0),
        "Not",
        vec![Some(equal)],
        vec![negated],
    ));
    graph.add_output(negated);

    // A CUDA-labelled capability oracle: plan only, no driver or GPU needed.
    let mut cuda = AcceleratorEp::new(vec!["Equal", "Not"]);
    cuda.device = DeviceId::new(DeviceType::Cuda, 0);
    let cuda: Arc<dyn ExecutionProvider> = Arc::new(cuda);
    let error = crate::session_build::build_with_mode(
        graph.clone(),
        weights(),
        Arc::clone(&cuda),
        true,
        false,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject Equal with managed strings");
    let crate::SessionError::HeterogeneousPlacementRequired { unsupported_nodes } = error else {
        panic!("unexpected strict CUDA failure: {error}");
    };
    assert!(unsupported_nodes.contains("Equal"), "{unsupported_nodes}");
    assert!(
        unsupported_nodes.contains("no device representation"),
        "{unsupported_nodes}"
    );

    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: cuda,
        },
        cpu_slot(1),
    ];
    let placed = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(placed.node_placement[&eq_node], EpId(1));
    assert_eq!(placed.node_placement[&not_node], EpId(0));
    assert_eq!(placed.transfers.len(), 1);
    assert_eq!(placed.transfers[0].value, equal);
    assert_eq!(placed.transfers[0].from_ep, EpId(1));
    assert_eq!(placed.transfers[0].to_ep, EpId(0));
}

#[test]
fn producerless_string_output_keeps_cuda_nodes_and_declines_strict_cuda() {
    let mut graph = build_chain(&["Neg"]);
    let text = graph.create_named_value("passthrough", DataType::String, static_shape([4]));
    graph.add_input(text);
    graph.add_output(text);
    let mut cuda = AcceleratorEp::new(vec!["Neg"]);
    cuda.device = DeviceId::new(DeviceType::Cuda, 0);
    let cuda: Arc<dyn ExecutionProvider> = Arc::new(cuda);
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::clone(&cuda),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(AcceleratorEp::new(vec!["Neg"])),
        },
    ];
    let PlacementDecision::Heterogeneous(placement) =
        classify_placement(&graph, &providers, &OnnxLoadLimits::default()).unwrap()
    else {
        panic!("a CUDA node and a host string output need separate storage");
    };
    assert_eq!(placement.partitions.len(), 1);
    assert_eq!(placement.partitions[0].ep, EpId(0));
    assert!(placement.transfers.is_empty());
    assert!(
        placement_summary(&placement, &graph, &providers)
            .contains("1 producerless string output(s) kept on host")
    );
    let error = crate::session_build::build_with_mode(
        graph,
        weights(),
        cuda,
        true,
        false,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject a host string output")
    .to_string();
    assert!(error.contains("graph output 'passthrough'"), "{error}");
    assert!(error.contains("no device representation"), "{error}");
}

fn string_then_numeric_graph() -> Graph {
    let mut graph = build_chain(&["Neg"]);
    graph.set_opset_import(String::new(), 20);
    let input = graph.create_named_value("text", DataType::String, static_shape([4]));
    graph.add_input(input);
    let joined = graph.create_named_value("joined", DataType::String, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "StringConcat",
        vec![Some(input), Some(input)],
        vec![joined],
    ));
    graph.add_output(joined);
    graph
}

#[test]
fn planner_declines_device_string_claims_and_rejects_cross_provider_string_transfer() {
    let mut graph = string_then_numeric_graph();
    let joined = *graph.outputs().last().unwrap();
    let matches = graph.create_named_value("matches", DataType::Bool, static_shape([4]));
    let mut regex = Node::new(
        NodeId(0),
        "RegexFullMatch",
        vec![Some(joined)],
        vec![matches],
    );
    regex
        .attributes
        .insert("pattern".into(), Attribute::String(b"aa".to_vec()));
    let regex = graph.insert_node(regex);
    graph.add_output(matches);

    // Even an EP whose declared kernel capability accepts a string op cannot
    // claim it on a device with no representation for the operand.
    let mut device = AcceleratorEp::new(vec!["RegexFullMatch", "Neg"]);
    device.device = DeviceId::new(DeviceType::Cuda, 0);
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(device),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(AcceleratorEp::new(vec!["StringConcat", "RegexFullMatch"])),
        },
    ];
    let placed = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(placed.node_placement[&regex], EpId(1));
    assert!(placed.transfers.is_empty());

    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(AcceleratorEp::new(vec!["RegexFullMatch", "Neg"])),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(AcceleratorEp::new(vec!["StringConcat"])),
        },
    ];
    let error = plan(&graph, &providers, &OnnxLoadLimits::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("tensor(string) 'joined'"), "{error}");
    assert!(error.contains("crosses EpId(1) -> EpId(0)"), "{error}");
}

#[test]
fn mixed_string_outputs_stay_host_owned_and_keep_graph_order() {
    let mut graph = string_then_numeric_graph();
    let joined = graph.remove_output(graph.outputs().len() - 1);
    let matches = graph.create_named_value("matches", DataType::Bool, static_shape([4]));
    let mut regex = Node::new(
        NodeId(0),
        "RegexFullMatch",
        vec![Some(joined)],
        vec![matches],
    );
    regex
        .attributes
        .insert("pattern".into(), Attribute::String(b"aa".to_vec()));
    graph.insert_node(regex);
    let mask = graph.create_named_value("mask", DataType::Float32, static_shape([4]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(matches)], vec![mask]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cast);
    graph.add_output(mask);
    graph.add_output(joined);

    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(AcceleratorEp::new(vec!["Neg", "Cast"])),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(AcceleratorEp::new(vec!["StringConcat", "RegexFullMatch"])),
        },
    ];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let mut executor = HeterogeneousExecutor::build(
        plan,
        &graph,
        &weights(),
        &providers,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let x = Tensor::from_f32(&[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let text = Tensor::from_strings(
        vec![4],
        ["a", "b", "a", ""].into_iter().map(String::from).collect(),
    )
    .unwrap();
    let outputs = executor.run(&[("x", &x), ("text", &text)]).unwrap();
    assert_eq!(executor.last_transfer_count(), 1);
    assert_eq!(outputs[0].to_vec_f32(), vec![-1.0, -2.0, -3.0, -4.0]);
    assert_eq!(outputs[1].to_vec_f32(), vec![1.0, 0.0, 1.0, 0.0]);
    assert_eq!(outputs[2].as_strings().unwrap(), &["aa", "bb", "aa", ""]);
    assert!(outputs[2].device().is_host_accessible());
    assert!(outputs[2].device_ptr().is_null());
}

#[test]
fn async_destination_waits_for_transfer_before_consumer_runs() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let waits = Arc::new(AtomicUsize::new(0));
    let providers = vec![
        async_accel_slot(0, vec!["Relu", "Neg"], Arc::clone(&waits)),
        cpu_slot(1),
    ];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let mut executor = HeterogeneousExecutor::build(
        plan,
        &graph,
        &weights(),
        &providers,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let output = executor.run(&[("x", &x)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), vec![-0.0, -2.0, -0.0, -4.0]);
    assert_eq!(
        waits.load(Ordering::SeqCst),
        1,
        "the CPU->accelerator copy fence must be awaited exactly once"
    );
}

#[test]
fn control_flow_and_sequence_fail_during_planning() {
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];

    let control_flow = build_chain(&["If"]);
    let error = plan(&control_flow, &providers, &OnnxLoadLimits::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("control flow"), "{error}");
    assert!(error.contains("If"), "{error}");

    let sequence = build_chain(&["SequenceEmpty"]);
    let error = plan(&sequence, &providers, &OnnxLoadLimits::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("structural container operator"), "{error}");
    assert!(error.contains("SequenceEmpty"), "{error}");
}

#[test]
fn view_producing_kernel_is_rejected_before_partition_execution() {
    let graph = build_chain(&["Transpose"]);
    let providers = vec![cpu_slot(0)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let error = HeterogeneousExecutor::build(
        plan,
        &graph,
        &weights(),
        &providers,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("view-producing boundary must fail closed")
    .to_string();
    assert!(error.contains("Transpose"), "{error}");
    assert!(error.contains("aliased/view output"), "{error}");
}

#[test]
fn transpose_packed_cpu_is_admitted_by_heterogeneous_preflight() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 25);
    let x = graph.create_named_value("x", DataType::Uint2, static_shape([3, 5]));
    let y = graph.create_named_value("y", DataType::Uint2, static_shape([5, 3]));
    graph.add_input(x);
    graph.insert_node(Node::new(NodeId(0), "Transpose", vec![Some(x)], vec![y]));
    graph.add_output(y);
    let providers = vec![cpu_slot(0)];
    let packed = Tensor::from_raw(DataType::Uint2, vec![3, 5], &[0xac, 0xc1, 0x1a, 0xec]).unwrap();
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let outputs = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &packed)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(outputs[0].as_bytes(), &[0xd0, 0xe0, 0xe8, 0x29]);
}

#[test]
fn host_kernel_sized_unique_is_rejected_before_partition_execution() {
    let graph = unique_chain_graph();
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(
        plan.node_placement
            .values()
            .copied()
            .collect::<HashSet<_>>(),
        HashSet::from([EpId(0), EpId(1)])
    );
    let error = HeterogeneousExecutor::build(
        plan,
        &graph,
        &weights(),
        &providers,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("declared static shape must not admit runtime-sized Unique")
    .to_string();
    assert!(error.contains("ai.onnx::Unique@17"), "{error}");
    assert!(error.contains("cpu_ep"), "{error}");
    assert!(error.contains("HostOwned"), "{error}");
    assert!(error.contains("runtime cardinality may differ"), "{error}");
}

#[cfg(feature = "cuda")]
#[test]
fn real_cuda_device_workspace_unique_hits_the_generic_gate() {
    let Ok(mut cuda) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
        eprintln!("skipping heterogeneous CUDA Unique gate: CUDA runtime unavailable");
        return;
    };
    ExecutionProvider::initialize(&mut cuda, &EpConfig::default()).unwrap();
    let graph = unique_chain_graph();
    let providers = vec![
        accel_slot(0, vec!["Relu", "Neg"]),
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(cuda),
        },
    ];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let error = HeterogeneousExecutor::build(
        plan,
        &graph,
        &weights(),
        &providers,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("real CUDA Unique must hit the kernel-sized output gate")
    .to_string();
    assert!(error.contains("ai.onnx::Unique@17"), "{error}");
    assert!(error.contains("cuda_ep"), "{error}");
    assert!(error.contains("DeviceWorkspace"), "{error}");
}

#[test]
fn host_kernel_sized_nms_is_rejected_despite_static_declared_output() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let boxes = graph.create_named_value("boxes", DataType::Float32, static_shape([1, 3, 4]));
    graph.add_input(boxes);
    let scores = graph.create_named_value("scores", DataType::Float32, static_shape([1, 1, 3]));
    graph.add_input(scores);
    let relu_scores =
        graph.create_named_value("relu_scores", DataType::Float32, static_shape([1, 1, 3]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(scores)],
        vec![relu_scores],
    ));
    let limit = graph.create_named_value("limit", DataType::Int64, static_shape([]));
    graph.set_initializer(limit, inline_i64(&[], &[1]));
    let selected = graph.create_named_value("selected", DataType::Int64, static_shape([3, 3]));
    graph.insert_node(Node::new(
        NodeId(0),
        "NonMaxSuppression",
        vec![Some(boxes), Some(relu_scores), Some(limit)],
        vec![selected],
    ));
    graph.add_output(selected);

    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let error = HeterogeneousExecutor::build(
        plan,
        &graph,
        &weights(),
        &providers,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("declared [3,3] must not preallocate a data-dependent NMS output")
    .to_string();
    assert!(error.contains("ai.onnx::NonMaxSuppression@17"), "{error}");
    assert!(error.contains("cpu_ep"), "{error}");
    assert!(error.contains("HostOwned"), "{error}");
}

#[test]
fn device_workspace_kernel_sized_policy_hits_the_same_capability_gate() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import("test.dynamic", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let dynamic = graph.create_named_value("dynamic", DataType::Float32, static_shape([4]));
    let mut node = Node::new(NodeId(0), "RuntimeSized", vec![Some(x)], vec![dynamic]);
    node.set_domain("test.dynamic");
    graph.insert_node(node);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(dynamic)],
        vec![output],
    ));
    graph.add_output(output);

    let providers = vec![accel_slot(0, vec!["Relu"]), device_sized_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let error = HeterogeneousExecutor::build(
        plan,
        &graph,
        &weights(),
        &providers,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("device-workspace runtime cardinality must fail the generic kernel gate")
    .to_string();
    assert!(error.contains("test.dynamic::RuntimeSized@1"), "{error}");
    assert!(error.contains("accel_ep"), "{error}");
    assert!(error.contains("DeviceWorkspace"), "{error}");
}

#[test]
fn placement_summary_names_the_fallback_op() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let summary = placement_summary(&plan, &graph, &providers);
    assert!(
        summary.contains("Abs"),
        "summary should name Abs: {summary}"
    );
    assert!(
        summary.contains("transfer"),
        "summary should report transfers: {summary}"
    );
}

#[test]
fn guard_disabled_is_a_noop() {
    // With the opt-in flag off, even a genuinely mixed graph is a no-op: the
    // caller's whole-session fallback proceeds unchanged (byte-identical).
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    guard_heterogeneous_fallback(&graph, &providers, false, &OnnxLoadLimits::default()).unwrap();
}

#[test]
fn guard_enabled_homogeneous_is_ok() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec![]), cpu_slot(1)];
    guard_heterogeneous_fallback(&graph, &providers, true, &OnnxLoadLimits::default()).unwrap();
}

#[test]
fn guard_enabled_mixed_fails_closed() {
    // With the flag on and a genuine split, fail closed with an actionable
    // error naming the fallback op instead of silently dropping the session.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let err = guard_heterogeneous_fallback(&graph, &providers, true, &OnnxLoadLimits::default())
        .unwrap_err();
    assert!(matches!(
        err,
        SessionError::HeterogeneousExecutionUnsupported { .. }
    ));
    let msg = err.to_string();
    assert!(
        msg.contains("Abs"),
        "error should name the fallback op: {msg}"
    );
    assert!(
        msg.contains("#603"),
        "error should point at the deferred issue: {msg}"
    );
}

#[test]
fn borrowed_host_input_api_rejects_a_mixed_plan_before_running_it() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let accelerator: Arc<dyn ExecutionProvider> = Arc::new(AcceleratorEp::new(vec!["Relu", "Neg"]));
    let mut executor = crate::session_build::build_with_heterogeneous_enabled(
        graph,
        weights(),
        accelerator,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(executor.heterogeneous_placement_report().is_some());
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let view = crate::HostTensorRef::new(DataType::Float32, &[4], input.as_bytes()).unwrap();
    let error = executor
        .run_host_inputs(&[("x", view)])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("heterogeneous plan") && error.contains("owned Tensor"),
        "{error}"
    );
    let Err(error) = executor.try_capture_with_device_bindings(&[("x", &input)], &mut []) else {
        panic!("mixed capture must not enter the selected executor");
    };
    assert!(matches!(
        error,
        SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("mixed-provider device-graph capture")
    ));
    assert_eq!(
        executor.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-0., -2., -0., -4.]
    );
}

#[test]
fn logical_child_mixed_execution_preserves_outputs_but_invalidates_parent_portability() {
    let graph = build_chain(&["Relu", "Abs"]);
    let input = Tensor::from_f32(&[4], &[-2.0, 1.0, -3.0, 4.0]).unwrap();
    let inputs = [("x", &input)];
    let expected = reference(&graph, &inputs);
    let (mut child, parent_inventory) =
        crate::session_build::build_logical_child_with_heterogeneous_enabled(
            graph,
            weights(),
            accel_slot(0, vec!["Relu"]).provider,
            &OnnxLoadLimits::default(),
        )
        .unwrap();
    let report = child.heterogeneous_placement_report().unwrap();
    assert!(report.contains("1 node(s) on accel_ep"), "{report}");
    assert!(report.contains("1 node(s) on cpu_ep"), "{report}");
    assert_eq!(
        child.run(&inputs).unwrap()[0].as_bytes(),
        expected[0].as_bytes()
    );
    let child_error = child.into_control_flow_child().err().unwrap().to_string();
    assert!(
        child_error.contains("identical provider instance"),
        "{child_error}"
    );
    let error = parent_inventory.unwrap_err().to_string();
    assert!(error.contains("then_branch"), "{error}");
    assert!(
        error.contains("executed across multiple providers"),
        "{error}"
    );
    assert!(
        error.contains("before portable capture or restore"),
        "{error}"
    );
}

#[test]
fn preserved_function_legalization_obeys_shared_load_limits_and_can_retry() {
    let graph = kept_fused_add_relu_graph(true);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(1).unwrap(),
        ..Default::default()
    };
    let error = plan(&graph, &providers, &limits).unwrap_err().to_string();
    assert!(error.contains("expanded_nodes"), "{error}");
    assert_eq!(op_count(&graph, "OuterFusedAddRelu"), 1);
    let planned = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let legalized = planned.legalized_graph.as_ref().unwrap();
    assert_eq!(op_count(legalized, "OuterFusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "InnerFusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "Add"), 1);
}

#[test]
fn expand_model_function_nodes_inlines_declined_call_and_refreshes_shapes() {
    let mut graph = kept_fused_add_relu_graph(false);
    let call_id = graph
        .nodes()
        .iter()
        .find_map(|(id, node)| (node.op_type == "FusedAddRelu").then_some(id))
        .expect("preserved model-local function call");
    assert!(contains_model_function_calls(&graph));

    let changed = expand_model_function_nodes(&mut graph, &[call_id], &OnnxLoadLimits::default())
        .expect("expand declined model-local function node");
    assert!(changed);
    assert!(!contains_model_function_calls(&graph));
    assert_eq!(op_count(&graph, "FusedAddRelu"), 0);
    assert_eq!(op_count(&graph, "Add"), 1);
    assert_eq!(op_count(&graph, "Relu"), 1);

    // Non-function nodes are ignored without mutating the graph.
    let add_id = graph
        .nodes()
        .iter()
        .find_map(|(id, node)| (node.op_type == "Add").then_some(id))
        .expect("inlined Add node");
    assert!(
        !expand_model_function_nodes(&mut graph, &[add_id], &OnnxLoadLimits::default()).unwrap()
    );
}
