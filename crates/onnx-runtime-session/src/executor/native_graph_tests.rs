use super::native_graph::{NativeGraphCompiler, NativeGraphKernel};
use super::*;
use onnx_runtime_ep_api::{
    EpConfig, GraphKernelRequest, GraphKernelScope, KernelSizedOutput, TensorBodyRequest,
};
use onnx_runtime_ir::{TensorData, static_shape};

fn provider(weights: Arc<WeightStore>) -> Arc<CpuExecutionProvider> {
    let mut provider = CpuExecutionProvider::new()
        .unwrap()
        .with_graph_compiler(Arc::new(NativeGraphCompiler::new(
            weights,
            Default::default(),
        )));
    provider.initialize(&EpConfig::default()).unwrap();
    Arc::new(provider)
}
fn compile(graph: &Graph, node: NodeId, ep: &CpuExecutionProvider) -> Box<dyn Kernel> {
    assert!(
        ep.claim_graph(graph).unwrap().contains(&node),
        "whole graph must be claimed"
    );
    let mut inputs = graph.node(node).inputs.clone();
    for capture in graph
        .captured_inputs_by_node()
        .get(&node)
        .into_iter()
        .flatten()
    {
        if !inputs.contains(&Some(*capture)) {
            inputs.push(Some(*capture));
        }
    }
    let shapes: Vec<_> = inputs
        .iter()
        .map(|input| {
            input
                .map(|id| {
                    graph
                        .value(id)
                        .shape()
                        .iter()
                        .map(|dim| dim.as_static().unwrap_or(0))
                        .collect()
                })
                .unwrap_or_default()
        })
        .collect();
    ep.get_graph_kernel(
        GraphKernelRequest {
            initializer_resolver: None,
            execution_resources: None,
            scope: GraphKernelScope::Unscoped,
            graph,
            node: graph.node(node),
            inputs: &inputs,
        },
        &shapes,
        graph
            .effective_opset(graph.node(node))
            .expect("native graph fixture must declare its operator version"),
    )
    .unwrap()
}
fn view<'a>(tensor: &'a Tensor, strides: &'a [i64]) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(tensor.as_bytes().as_ptr() as *const std::ffi::c_void),
        tensor.dtype,
        &tensor.shape,
        strides,
        onnx_runtime_ir::DeviceId::cpu(),
    )
}
fn floats(output: &[Option<KernelSizedOutput>]) -> Vec<f32> {
    onnx_runtime_ir::read_vec_le(&output[0].as_ref().unwrap().bytes).unwrap()
}
fn if_graph() -> (Graph, NodeId) {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let noise = graph.create_named_value("noise", DataType::Float32, static_shape([2]));
    graph.add_input(noise);
    let unused = graph.create_named_value("unused", DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(noise)],
        vec![unused],
    ));
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    graph.add_input(condition);
    let bank = graph.create_named_value("bank", DataType::Float32, static_shape([4]));
    graph.add_input(bank);
    let extent = graph.intern_symbol("output_extent");
    let output = graph.create_named_value("output", DataType::Float32, vec![Dim::Symbolic(extent)]);
    graph.add_output(output);
    let node = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    for (name, then) in [("then_branch", true), ("else_branch", false)] {
        let mut body = Graph::new();
        let x = body.create_named_value("bank", DataType::Float32, static_shape([4]));
        let y = if then {
            let one = body.create_named_value("offset", DataType::Float32, static_shape([4]));
            body.set_initializer(
                one,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Float32,
                        vec![4],
                        [1f32; 4].into_iter().flat_map(f32::to_le_bytes).collect(),
                    )
                    .into(),
                ),
            );
            let sum = body.create_named_value("sum", DataType::Float32, static_shape([4]));
            body.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(x), Some(one)],
                vec![sum],
            ));
            let y = body.create_named_value("result", DataType::Float32, static_shape([4]));
            body.insert_node(Node::new(NodeId(0), "Relu", vec![Some(sum)], vec![y]));
            y
        } else {
            let y = body.create_named_value("result", DataType::Float32, static_shape([8]));
            let mut concat = Node::new(NodeId(0), "Concat", vec![Some(x), Some(x)], vec![y]);
            concat.attributes.insert("axis".into(), Attribute::Int(0));
            body.insert_node(concat);
            y
        };
        body.add_output(y);
        graph.subgraphs.insert((node, name.into()), body);
    }
    (graph, node)
}

#[test]
fn native_compiler_executes_arbitrary_if_bodies_and_rebinds_dynamic_inputs() {
    let weights = Arc::new(WeightStore::new());
    let ep = provider(weights.clone());
    let (graph, node) = if_graph();
    let kernel = compile(&graph, node, &ep);
    drop(graph);
    let yes = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let no = Tensor::from_raw(DataType::Bool, vec![], &[0]).unwrap();
    let first = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        floats(
            &kernel
                .execute_kernel_sized(
                    &[view(&yes, &[]), view(&first, &[1])],
                    &[true],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None)
                )
                .unwrap()
        ),
        [0., 3., 0., 5.]
    );
    assert_eq!(
        floats(
            &kernel
                .execute_kernel_sized(
                    &[view(&no, &[]), view(&first, &[1])],
                    &[true],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None)
                )
                .unwrap()
        ),
        [-1., 2., -3., 4., -1., 2., -3., 4.]
    );
    drop(first);
    let second = Tensor::from_f32(&[4], &[5.; 4]).unwrap();
    assert_eq!(
        floats(
            &kernel
                .execute_kernel_sized(
                    &[view(&yes, &[]), view(&second, &[1])],
                    &[true],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None)
                )
                .unwrap()
        ),
        [6.; 4]
    );
    let native = kernel
        .as_ref()
        .as_any()
        .downcast_ref::<NativeGraphKernel>()
        .unwrap();
    let executor = native.executor.lock().unwrap();
    assert_eq!(
        executor.graph.nodes.len(),
        1,
        "unrelated owning-graph siblings are not executed"
    );
    assert_eq!(executor.graph.inputs().len(), 2);
    assert_eq!(executor.control_flow_stats().subgraph_runs, 3);
    for child in executor.subgraph_execs.values() {
        assert!(Arc::ptr_eq(&executor.ep, &child.ep));
        assert!(Arc::ptr_eq(&executor.weights, &child.weights));
    }
}

fn loop_scan_graph(op: &str) -> (Graph, NodeId) {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let bank = graph.create_named_value("bank", DataType::Float32, static_shape([2]));
    graph.set_initializer(
        bank,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [1f32, 2.].into_iter().flat_map(f32::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    let mut body = Graph::new();
    let mut arguments = Vec::new();
    if op == "Loop" {
        for (name, dtype) in [
            ("trip_count", DataType::Int64),
            ("condition", DataType::Bool),
        ] {
            let id = graph.create_named_value(name, dtype, static_shape([]));
            graph.add_input(id);
            arguments.push(Some(id));
        }
        for (name, dtype) in [
            ("iteration", DataType::Int64),
            ("condition", DataType::Bool),
        ] {
            let id = body.create_named_value(name, dtype, static_shape([]));
            body.add_input(id);
        }
        body.add_output(body.inputs()[1]);
    }
    let shape = if op == "Loop" { vec![2] } else { vec![3, 2] };
    let input = graph.create_named_value("input", DataType::Float32, static_shape(shape.clone()));
    graph.add_input(input);
    arguments.push(Some(input));
    let carried = body.create_named_value("value", DataType::Float32, static_shape([2]));
    body.add_input(carried);
    let capture = body.create_named_value("bank", DataType::Float32, static_shape([2]));
    let sum = body.create_named_value("sum", DataType::Float32, static_shape([2]));
    body.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(carried), Some(capture)],
        vec![sum],
    ));
    body.add_output(sum);
    let output = graph.create_named_value("output", DataType::Float32, static_shape(shape));
    graph.add_output(output);
    let mut node = Node::new(NodeId(0), op, arguments, vec![output]);
    if op == "Scan" {
        node.attributes
            .insert("num_scan_inputs".into(), Attribute::Int(1));
    }
    let node = graph.insert_node(node);
    graph.subgraphs.insert((node, "body".into()), body);
    (graph, node)
}

#[test]
fn native_compiler_executes_loop_and_scan_with_the_same_leaf_and_weight_store() {
    for op in ["Loop", "Scan"] {
        let weights = Arc::new(WeightStore::new());
        let ep = provider(weights.clone());
        let (graph, node) = loop_scan_graph(op);
        let kernel = compile(&graph, node, &ep);
        let bank = Tensor::from_f32(&[2], &[1., 2.]).unwrap();
        let count = Tensor::from_raw(DataType::Int64, vec![], &3i64.to_le_bytes()).unwrap();
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
        let input = if op == "Loop" {
            Tensor::from_f32(&[2], &[0.; 2]).unwrap()
        } else {
            Tensor::from_f32(&[3, 2], &[0.; 6]).unwrap()
        };
        let views = if op == "Loop" {
            vec![
                view(&count, &[]),
                view(&condition, &[]),
                view(&input, &[1]),
                view(&bank, &[1]),
            ]
        } else {
            vec![view(&input, &[2, 1]), view(&bank, &[1])]
        };
        let expected = if op == "Loop" {
            vec![3., 6.]
        } else {
            vec![1., 2., 1., 2., 1., 2.]
        };
        for _ in 0..2 {
            assert_eq!(
                floats(
                    &kernel
                        .execute_kernel_sized(
                            &views,
                            &[true],
                            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None)
                        )
                        .unwrap()
                ),
                expected,
                "{op}"
            );
        }
        let native = kernel
            .as_ref()
            .as_any()
            .downcast_ref::<NativeGraphKernel>()
            .unwrap();
        let executor = native.executor.lock().unwrap();
        assert_eq!(executor.control_flow_stats().subgraph_runs, 6);
        for child in executor.subgraph_execs.values() {
            assert!(Arc::ptr_eq(&executor.ep, &child.ep));
            assert!(Arc::ptr_eq(&weights, &child.weights));
        }
    }
}

#[test]
fn compile_errors_name_the_missing_capture_or_unsupported_body() {
    let ep = provider(Arc::new(WeightStore::new()));
    let (mut graph, node) = if_graph();
    let request = GraphKernelRequest {
        initializer_resolver: None,
        execution_resources: None,
        scope: GraphKernelScope::Unscoped,
        graph: &graph,
        node: graph.node(node),
        inputs: &graph.node(node).inputs,
    };
    let error = match ep.get_graph_kernel(request, &[vec![]], 24) {
        Ok(_) => panic!("missing capture"),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("bank") && error.contains("complete graph"),
        "{error}"
    );
    graph
        .subgraphs
        .get_mut(&(node, "then_branch".into()))
        .unwrap()
        .node_mut(NodeId(0))
        .op_type = "UnsupportedBodyOperation".into();
    assert!(!ep.claim_graph(&graph).unwrap().contains(&node));
    let inputs = [graph.node(node).inputs[0], Some(graph.inputs()[2])];
    let request = GraphKernelRequest {
        initializer_resolver: None,
        execution_resources: None,
        scope: GraphKernelScope::Unscoped,
        graph: &graph,
        node: graph.node(node),
        inputs: &inputs,
    };
    let error = match ep.get_graph_kernel(request, &[vec![], vec![4]], 24) {
        Ok(_) => panic!("unsupported body"),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("UnsupportedBodyOperation") && error.contains("then_branch"),
        "{error}"
    );
}

#[test]
fn scoped_capture_bank_needs_no_cold_or_warm_staging_and_forgets_addresses() {
    use onnx_runtime_memory_api::{DeviceAllocator, DeviceKey, HostAllocator, MemoryError};
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicUsize, Ordering};
    const ELEMENTS: usize = 4096;
    #[derive(Debug, Default)]
    struct Allocations {
        inner: HostAllocator,
        bank_allocations: AtomicUsize,
    }
    impl DeviceAllocator for Allocations {
        fn device(&self) -> DeviceKey {
            self.inner.device()
        }
        fn allocate(
            &self,
            bytes: usize,
            align: usize,
        ) -> std::result::Result<NonNull<u8>, MemoryError> {
            if bytes >= ELEMENTS * 4 {
                self.bank_allocations.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.allocate(bytes, align)
        }
        unsafe fn release(
            &self,
            pointer: NonNull<u8>,
            bytes: usize,
            align: usize,
        ) -> onnx_runtime_memory_api::AllocationReleaseOutcome {
            unsafe { self.inner.release(pointer, bytes, align) }
        }
    }
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let cond = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let bank = graph.create_named_value("bank", DataType::Float32, static_shape([ELEMENTS]));
    graph.add_input(cond);
    graph.add_input(bank);
    let output = graph.create_named_value("result", DataType::Float32, static_shape([]));
    graph.add_output(output);
    let node = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![output]));
    for name in ["then_branch", "else_branch"] {
        let mut body = Graph::new();
        let capture = body.create_named_value("bank", DataType::Float32, static_shape([ELEMENTS]));
        let sum = body.create_named_value("sum", DataType::Float32, static_shape([]));
        let mut reduce = Node::new(NodeId(0), "ReduceSum", vec![Some(capture)], vec![sum]);
        reduce
            .attributes
            .insert("keepdims".into(), Attribute::Int(0));
        body.insert_node(reduce);
        body.add_output(sum);
        graph.subgraphs.insert((node, name.into()), body);
    }
    let allocations = Arc::new(Allocations::default());
    let mut ep = CpuExecutionProvider::new()
        .unwrap()
        .with_memory(allocations.clone())
        .unwrap()
        .with_graph_compiler(Arc::new(NativeGraphCompiler::default()));
    ep.initialize(&EpConfig::default()).unwrap();
    let kernel = compile(&graph, node, &ep);
    for (condition, number) in [(true, 1.), (false, 2.), (true, 3.)] {
        // Distinct backing per call; no warmed input staging may mask a copy.
        let bank = Tensor::from_f32(&[ELEMENTS], &vec![number; ELEMENTS]).unwrap();
        let cond = Tensor::from_raw(DataType::Bool, vec![], &[u8::from(condition)]).unwrap();
        let result = kernel
            .execute_kernel_sized(
                &[view(&cond, &[]), view(&bank, &[1])],
                &[true],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
            )
            .unwrap();
        assert_eq!(floats(&result), [number * ELEMENTS as f32]);
        let native = kernel
            .as_ref()
            .as_any()
            .downcast_ref::<NativeGraphKernel>()
            .unwrap();
        let executor = native.executor.lock().unwrap();
        fn cleared(executor: &Executor) {
            assert!(executor.decode_view_plan.is_none());
            assert!(executor.cap().capture_warm_signature.is_none());
            assert!(
                executor
                    .scratch_external_bindings
                    .inputs
                    .values()
                    .all(|input| input.ptr == 0)
            );
            assert!(
                executor
                    .scratch_input_infos
                    .iter()
                    .all(|input| input.base_ptr == 0)
            );
            for child in executor.subgraph_execs.values() {
                for plan in &child.compiled {
                    cleared(&plan.exec);
                }
            }
        }
        cleared(&executor);
        assert_eq!(
            allocations.bank_allocations.load(Ordering::SeqCst),
            0,
            "compilation, cold branch compilation and warm dispatch must not allocate bank-sized input or capture staging"
        );
    }
    // Positive control: the public host-input API intentionally reserves owned
    // staging. The allocator must observe that allocation on a fresh executor.
    let mut owned = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let bank = Tensor::from_f32(&[ELEMENTS], &vec![1.; ELEMENTS]).unwrap();
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    owned
        .run_host_inputs(&[
            (
                "condition",
                crate::HostTensorRef::new(DataType::Bool, &[], condition.as_bytes()).unwrap(),
            ),
            (
                "bank",
                crate::HostTensorRef::new(DataType::Float32, &[ELEMENTS], bank.as_bytes()).unwrap(),
            ),
        ])
        .unwrap();
    assert!(
        allocations.bank_allocations.load(Ordering::SeqCst) > 0,
        "the allocation detector must observe the ordinary owned-staging path"
    );
}

#[test]
fn native_required_empty_tensor_may_have_a_null_address() {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let input = graph.create_named_value("empty", DataType::Float32, static_shape([0]));
    let output = graph.create_named_value("result", DataType::Float32, static_shape([0]));
    graph.add_input(condition);
    graph.add_input(input);
    graph.add_output(output);
    let node = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    for name in ["then_branch", "else_branch"] {
        let mut body = Graph::new();
        let input = body.create_named_value("empty", DataType::Float32, static_shape([0]));
        let output = body.create_named_value("out", DataType::Float32, static_shape([0]));
        body.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(input)],
            vec![output],
        ));
        body.add_output(output);
        graph.subgraphs.insert((node, name.into()), body);
    }
    let ep = provider(Arc::new(WeightStore::new()));
    let kernel = compile(&graph, node, &ep);
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let empty = TensorView::new(
        DevicePtr(std::ptr::null()),
        DataType::Float32,
        &[0],
        &[1],
        onnx_runtime_ir::DeviceId::cpu(),
    );
    let result = kernel
        .execute_kernel_sized(
            &[view(&condition, &[]), empty],
            &[true],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
    let output = result[0].as_ref().unwrap();
    assert_eq!(output.shape, [0]);
    assert!(output.bytes.is_empty());
}

#[test]
fn native_branch_materializes_a_strided_view_of_scoped_capture() {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let input = graph.create_named_value("bank", DataType::Float32, static_shape([2, 3]));
    let output = graph.create_named_value("result", DataType::Float32, static_shape([3, 2]));
    graph.add_input(condition);
    graph.add_input(input);
    graph.add_output(output);
    let node = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    for name in ["then_branch", "else_branch"] {
        let mut body = Graph::new();
        let input = body.create_named_value("bank", DataType::Float32, static_shape([2, 3]));
        let output = body.create_named_value("out", DataType::Float32, static_shape([3, 2]));
        body.insert_node(Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(input)],
            vec![output],
        ));
        body.add_output(output);
        graph.subgraphs.insert((node, name.into()), body);
    }
    let ep = provider(Arc::new(WeightStore::new()));
    let kernel = compile(&graph, node, &ep);
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let bank = Tensor::from_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
    let result = kernel
        .execute_kernel_sized(
            &[view(&condition, &[]), view(&bank, &[3, 1])],
            &[true],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
    assert_eq!(result[0].as_ref().unwrap().shape, [3, 2]);
    assert_eq!(floats(&result), [1., 4., 2., 5., 3., 6.]);
}

#[test]
fn native_output_retains_the_admitted_tensor_instead_of_copying_its_payload() {
    use onnx_runtime_memory_api::{DeviceAllocator, DeviceKey, HostAllocator, MemoryError};
    use std::ptr::NonNull;
    #[derive(Debug, Default)]
    struct Allocations {
        inner: HostAllocator,
        live: std::sync::Mutex<HashSet<usize>>,
    }
    impl DeviceAllocator for Allocations {
        fn device(&self) -> DeviceKey {
            self.inner.device()
        }
        fn allocate(
            &self,
            bytes: usize,
            alignment: usize,
        ) -> std::result::Result<NonNull<u8>, MemoryError> {
            let pointer = self.inner.allocate(bytes, alignment)?;
            self.live.lock().unwrap().insert(pointer.as_ptr() as usize);
            Ok(pointer)
        }
        unsafe fn release(
            &self,
            pointer: NonNull<u8>,
            bytes: usize,
            alignment: usize,
        ) -> onnx_runtime_memory_api::AllocationReleaseOutcome {
            assert!(
                self.live
                    .lock()
                    .unwrap()
                    .remove(&(pointer.as_ptr() as usize))
            );
            unsafe { self.inner.release(pointer, bytes, alignment) }
        }
    }
    let allocations = Arc::new(Allocations::default());
    let mut ep = CpuExecutionProvider::new()
        .unwrap()
        .with_memory(allocations.clone())
        .unwrap()
        .with_graph_compiler(Arc::new(NativeGraphCompiler::default()));
    ep.initialize(&EpConfig::default()).unwrap();
    let (graph, node) = if_graph();
    let kernel = compile(&graph, node, &ep);
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let bank = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
    let first = kernel
        .execute_kernel_sized(
            &[view(&condition, &[]), view(&bank, &[1])],
            &[true],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
    let pointer = first[0].as_ref().unwrap().bytes.as_ptr() as usize;
    assert!(
        allocations.live.lock().unwrap().contains(&pointer),
        "the returned bytes must use the admitted output Tensor allocation, not a new global Vec"
    );
    let next_bank = Tensor::from_f32(&[4], &[9.; 4]).unwrap();
    let next = kernel
        .execute_kernel_sized(
            &[view(&condition, &[]), view(&next_bank, &[1])],
            &[true],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
    assert_eq!(floats(&first), [2., 3., 4., 5.]);
    assert_eq!(floats(&next), [10.; 4]);
    let cloned = first[0].as_ref().unwrap().bytes.clone();
    drop(first);
    drop(next);
    drop(kernel);
    drop(ep);
    assert!(allocations.live.lock().unwrap().contains(&pointer));
    assert_eq!(
        onnx_runtime_ir::read_vec_le::<f32>(&cloned).unwrap(),
        [2., 3., 4., 5.]
    );
    drop(cloned);
    assert!(
        !allocations.live.lock().unwrap().contains(&pointer),
        "last output owner releases its actual allocation"
    );
}

#[test]
fn native_control_flow_fuses_standard_grouped_matmul_moe_inside_selected_bodies() {
    use onnx_runtime_ir::dequantize_packed::Format;
    use onnx_runtime_ort_testkit::routed_moe::{fixture_banks, unfused_reference};
    for (tokens, width, formats) in [
        (1, 16, [None, None]),
        (2, 32, [None, None]),
        (2, 32, [Some(Format::Q4_0), Some(Format::Q8_0)]),
        (2, 32, [None, Some(Format::Q4_0)]),
    ] {
        let fixture = fixture_banks(tokens, width, 32, formats);
        let mut reference =
            crate::InferenceSession::from_graph(unfused_reference(&fixture.graph, fixture.banks))
                .unwrap();
        let mut body = fixture.graph;
        let experts = fixture
            .banks
            .map(|bank| body.value(bank).shape()[0].as_static().unwrap());
        let mut graph = Graph::new();
        graph.opset_imports = body.opset_imports.clone();
        let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
        graph.add_input(condition);
        let mut inputs = Vec::new();
        for &id in body.inputs() {
            let value = body.value(id);
            let name = value.name.clone().unwrap();
            let shape = onnx_runtime_ir::as_static_shape(value.shape()).unwrap();
            let parent = graph.create_named_value(&name, value.dtype(), value.shape().to_vec());
            graph.add_input(parent);
            let elements = shape.iter().product::<usize>();
            let tensor = if value.dtype() == DataType::Float32 {
                let values = (0..elements)
                    .map(|i| {
                        if name == "router" {
                            [2., 3., 1., -1., 0.5, 2.][i % 6]
                        } else {
                            0.125
                        }
                    })
                    .collect::<Vec<_>>();
                Tensor::from_f32(&shape, &values).unwrap()
            } else {
                Tensor::from_raw(
                    value.dtype(),
                    shape,
                    &vec![if name.starts_with('z') { 0x88 } else { 0x99 }; elements],
                )
                .unwrap()
            };
            inputs.push((name, tensor));
        }
        body.set_inputs(Vec::new());
        let source_output = body.value(body.outputs()[0]);
        let output =
            graph.create_named_value("result", source_output.dtype(), source_output.shape().to_vec());
        graph.add_output(output);
        let node = graph.insert_node(Node::new(
            NodeId(0),
            "If",
            vec![Some(condition)],
            vec![output],
        ));
        let mut negative = body.clone();
        let negated = negative.create_value(source_output.dtype(), source_output.shape().to_vec());
        negative.insert_node(Node::new(
            NodeId(0),
            "Neg",
            vec![Some(negative.outputs()[0])],
            vec![negated],
        ));
        negative.set_outputs(vec![negated]);
        graph.subgraphs.insert((node, "then_branch".into()), body);
        graph
            .subgraphs
            .insert((node, "else_branch".into()), negative);
        let ep = provider(Arc::new(WeightStore::new()));
        let kernel = compile(&graph, node, &ep);
        let mut first_output = None;
        for (iteration, selected) in [true, false, true].into_iter().enumerate() {
            // Revisit the first compiled branch with fresh, changed dynamic banks.
            // A cached MoE kernel must not treat a capture as an immutable weight.
            for (name, tensor) in &mut inputs {
                if name.starts_with('w') {
                    let mut bytes = vec![0u8; tensor.as_bytes().len()];
                    let bank = usize::from(name.as_str() == "w2");
                    let per_expert = bytes.len() / experts[bank];
                    for (expert, data) in bytes.chunks_exact_mut(per_expert).enumerate() {
                        let code = 0x99 + (iteration + expert) as u8 * 0x11;
                        data.fill(code);
                        if let Some(format) = formats[bank] {
                            let (_, block_bytes) = format.block();
                            for block in data.chunks_exact_mut(block_bytes) {
                                block[..2].copy_from_slice(&[0, 0x30]); // f16 scale 0.125
                                block[2..].fill(if format == Format::Q4_0 {
                                    code
                                } else {
                                    1 + (iteration + expert) as u8
                                });
                            }
                        }
                    }
                    *tensor = Tensor::from_raw(tensor.dtype, tensor.shape.clone(), &bytes).unwrap();
                }
            }
            let condition =
                Tensor::from_raw(DataType::Bool, vec![], &[u8::from(selected)]).unwrap();
            let strides: Vec<_> = inputs
                .iter()
                .map(|(_, tensor)| compute_contiguous_strides(&tensor.shape).unwrap())
                .collect();
            let mut views = vec![view(&condition, &[])];
            views.extend(
                inputs
                    .iter()
                    .zip(&strides)
                    .map(|((_, tensor), strides)| view(tensor, strides)),
            );
            let got = floats(
                &kernel
                    .execute_kernel_sized(
                        &views,
                        &[true],
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
                    )
                    .unwrap(),
            );
            let input_refs: Vec<_> = inputs
                .iter()
                .map(|(name, tensor)| (name.as_str(), tensor))
                .collect();
            let mut expected = reference.run(&input_refs).unwrap()[0].to_vec_f32();
            if !selected {
                expected.iter_mut().for_each(|value| *value = -*value);
            }
            if iteration == 0 {
                first_output = Some(got.clone());
            } else if iteration == 2 {
                assert_ne!(
                    got,
                    *first_output.as_ref().unwrap(),
                    "changed bank values must change the revisited branch's output"
                );
            }
            assert_eq!(got.len(), expected.len());
            assert!(expected.iter().any(|value| value.abs() > 0.01));
            for (got, expected) in got.iter().zip(&expected) {
                assert!(
                    (got - expected).abs() <= 1e-6 * (1. + expected.abs()),
                    "{formats:?}, tokens={tokens}, width={width}, iteration={iteration}, selected={selected}: {got} != {expected}"
                );
            }
        }
        let native = kernel
            .as_ref()
            .as_any()
            .downcast_ref::<NativeGraphKernel>()
            .unwrap();
        let executor = native.executor.lock().unwrap();
        assert_eq!(executor.control_flow_stats().subgraph_runs, 3);
        assert_eq!(
            executor.control_flow_stats().subgraph_builds,
            2,
            "bank-value changes must reuse the warmed branch plans"
        );
        assert_eq!(executor.subgraph_execs.len(), 2);
        for ((_, branch), child) in &executor.subgraph_execs {
            assert_eq!(child.compiled.len(), 1);
            let plan = &child.compiled[0].exec;
            let fused = plan
                .graph
                .nodes
                .values()
                .filter(|node| node.op_type == onnx_runtime_ir::routed_moe::OP)
                .collect::<Vec<_>>();
            assert_eq!(
                fused.len(),
                1,
                "{formats:?}, {branch}: each body must contain exactly one fused routed region"
            );
            assert_eq!(fused[0].domain, onnx_runtime_ir::RUNTIME_DOMAIN);
            let target = plan
                .graph
                .node(plan.graph.value(plan.graph.outputs()[0]).producer().unwrap());
            if branch.name == "else_branch" {
                assert_eq!(target.op_type, "Neg");
                assert_eq!(
                    target.inputs[0], fused[0].outputs[0],
                    "the fusion must feed the remaining branch consumer"
                );
            } else {
                assert_eq!(target.id, fused[0].id);
            }
            assert!(!plan.graph.nodes.values().any(|node| matches!(
                node.op_type.as_str(),
                "GroupedMatMul" | "PackedGroupedMatMul"
            )));
        }
    }
}

#[test]
fn extracted_complete_expert_region_executes_with_original_weights_and_math() {
    // The surrounding router/combine are intentionally outside this boundary.
    // An expert body is a real closed graph, not a fabricated control-flow op.
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    graph.add_input(x);
    let mut constant = |name: &str, shape: Vec<usize>, values: &[f32]| {
        let id =
            graph.create_named_value(name, DataType::Float32, static_shape(shape.iter().copied()));
        graph.set_initializer(
            id,
            onnx_runtime_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                shape,
                values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ))),
        );
        id
    };
    let first_weight = constant("first_weight", vec![2, 3], &[1., -2., 3., 4., 5., -6.]);
    let down_weight = constant("down_weight", vec![3, 2], &[2., -1., 3., 4., -5., 6.]);
    let first_result = graph.create_named_value("first", DataType::Float32, static_shape([2, 3]));
    let first = graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(first_weight)],
        vec![first_result],
    ));
    let activated = graph.create_named_value("activated", DataType::Float32, static_shape([2, 3]));
    let activation = graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(first_result)],
        vec![activated],
    ));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2]));
    let down = graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(activated), Some(down_weight)],
        vec![y],
    ));
    let combined = graph.create_named_value("combined", DataType::Float32, static_shape([2, 2]));
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![combined]));
    graph.add_output(combined);
    // Deliberately unavailable whole-bank declarations: a tensor-body
    // compiler must not read or materialize these runtime boundary operands.
    for (id, shape) in [(first_weight, vec![2, 3]), (down_weight, vec![3, 2])] {
        graph.set_initializer(
            id,
            onnx_runtime_ir::WeightRef::External {
                path: std::path::PathBuf::from("/nonexistent/nxrt-runtime-expert-bank.bin"),
                offset: 0,
                length: 24,
                dtype: DataType::Float32,
                dims: shape,
            },
        );
    }
    let weights = Arc::new(WeightStore::new());
    let ep = provider(weights.clone());
    let rejection = match ep.get_tensor_body_kernel(TensorBodyRequest {
        initializer_resolver: None,
        execution_resources: None,
        output_storage: onnx_runtime_ep_api::TensorBodyOutputStorage::CallerProvided,
        scope: GraphKernelScope::Unscoped,
        graph: &graph,
        nodes: &[down, first, activation],
        inputs: &[down_weight, x, first_weight],
        outputs: &[y],
    }) {
        Ok(_) => panic!("owned-output Executor must reject borrowed destination requirement"),
        Err(error) => error.to_string(),
    };
    assert!(
        rejection.contains("cannot execute into caller-provided storage"),
        "{rejection}"
    );
    // Reorder runtime slots independently from source node operands.
    let expert = ep
        .get_tensor_body_kernel(TensorBodyRequest {
            initializer_resolver: None,
            execution_resources: None,
            output_storage: onnx_runtime_ep_api::TensorBodyOutputStorage::KernelOwned,
            scope: GraphKernelScope::Unscoped,
            graph: &graph,
            nodes: &[down, first, activation],
            inputs: &[down_weight, x, first_weight],
            outputs: &[y],
        })
        .unwrap();
    {
        let native = expert
            .as_ref()
            .as_any()
            .downcast_ref::<NativeGraphKernel>()
            .unwrap();
        let executor = native.executor.lock().unwrap();
        assert!(executor.graph.initializers().is_empty());
        assert!(
            !executor
                .graph
                .nodes
                .values()
                .any(|node| node.op_type == "Neg" || node.op_type == "If")
        );
        assert!(Arc::ptr_eq(&executor.weights, &weights));
    }
    for value in [first_weight, down_weight] {
        graph.remove_initializer(value);
    }
    graph.set_inputs(vec![x, first_weight, down_weight]);
    let leaf = ep.fork_for_native_execution().unwrap();
    let mut full = Executor::build(graph, weights, leaf, None, None, &Default::default()).unwrap();
    for (values, first_values, down_values) in [
        (
            [1., 2., -3., 4.],
            [1., -2., 3., 4., 5., -6.],
            [2., -1., 3., 4., -5., 6.],
        ),
        (
            [0., -1., 2., 3.],
            [-7., 2., 1., 3., -4., 5.],
            [1., 3., -2., 4., 6., -5.],
        ),
    ] {
        let input = Tensor::from_f32(&[2, 2], &values).unwrap();
        let first_tensor = Tensor::from_f32(&[2, 3], &first_values).unwrap();
        let down_tensor = Tensor::from_f32(&[3, 2], &down_values).unwrap();
        let bindings = [
            ("x", &input),
            ("first_weight", &first_tensor),
            ("down_weight", &down_tensor),
        ];
        assert!(
            expert
                .execute_kernel_sized(
                    &[
                        view(&down_tensor, &[2, 1]),
                        view(&first_tensor, &[3, 1]),
                        view(&first_tensor, &[3, 1])
                    ],
                    &[true],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
                )
                .is_err(),
            "bad activation geometry must fail without retaining its scoped input views"
        );
        let actual = floats(
            &expert
                .execute_kernel_sized(
                    &[
                        view(&down_tensor, &[2, 1]),
                        view(&input, &[2, 1]),
                        view(&first_tensor, &[3, 1]),
                    ],
                    &[true],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
                )
                .unwrap(),
        );
        let expected = full.run(&bindings).unwrap()[0].to_vec_f32();
        assert_eq!(
            actual.iter().map(|x| (-x).to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn tensor_body_compilation_rejects_invalid_regions_and_missing_compilers() {
    let ep = provider(Arc::new(WeightStore::new()));
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    let node = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    graph.add_output(y);
    fn error(ep: &dyn ExecutionProvider, request: TensorBodyRequest<'_>) -> String {
        match ep.get_tensor_body_kernel(request) {
            Ok(_) => panic!("invalid tensor body unexpectedly compiled"),
            Err(error) => error.to_string(),
        }
    }
    let missing = error(
        ep.as_ref(),
        TensorBodyRequest {
            initializer_resolver: None,
            execution_resources: None,
            output_storage: onnx_runtime_ep_api::TensorBodyOutputStorage::KernelOwned,
            scope: GraphKernelScope::Unscoped,
            graph: &graph,
            nodes: &[node],
            inputs: &[],
            outputs: &[y],
        },
    );
    assert!(
        missing.contains("boundary omits dependency") && missing.contains("tensor body"),
        "{missing}"
    );
    graph.node_mut(node).op_type = "UnsupportedExpertBody".into();
    let unsupported = error(
        ep.as_ref(),
        TensorBodyRequest {
            initializer_resolver: None,
            execution_resources: None,
            output_storage: onnx_runtime_ep_api::TensorBodyOutputStorage::KernelOwned,
            scope: GraphKernelScope::Unscoped,
            graph: &graph,
            nodes: &[node],
            inputs: &[x],
            outputs: &[y],
        },
    );
    assert!(
        unsupported.contains("UnsupportedExpertBody") && unsupported.contains("opset 24"),
        "{unsupported}"
    );
    let cpu = CpuExecutionProvider::new().unwrap();
    let unsupported = match cpu.get_tensor_body_kernel(TensorBodyRequest {
        initializer_resolver: None,
        execution_resources: None,
        output_storage: onnx_runtime_ep_api::TensorBodyOutputStorage::KernelOwned,
        scope: GraphKernelScope::Unscoped,
        graph: &graph,
        nodes: &[node],
        inputs: &[x],
        outputs: &[y],
    }) {
        Ok(_) => panic!("provider has no compiler"),
        Err(error) => error.to_string(),
    };
    assert!(
        unsupported.contains("no compiler") && unsupported.contains("GraphKernelCompiler"),
        "{unsupported}"
    );
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH and a real Apple GPU"]
fn mlx_tensor_body_executes_runtime_experts_without_cpu_fallback() {
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .expect("set NXRT_MLX_PLUGIN_PATH to the real MLX plugin library");
    let host = provider(Arc::new(WeightStore::new()));
    let ep = crate::PluginExecutionProvider::new(
        crate::plugin_interop::NativePluginSpec::host(
            path.into(),
            None,
            "mlx_test",
            "mlx",
            Default::default(),
            crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
        )
        .unwrap(),
        host.clone(),
    )
    .unwrap();
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 29);
    let rows = graph.intern_symbol("expert_rows");
    let shape = vec![Dim::Symbolic(rows), Dim::Static(2)];
    let x = graph.create_named_value("x", DataType::Float32, shape.clone());
    let first = graph.create_named_value("first_weight", DataType::Float32, static_shape([2, 2]));
    let up = graph.create_named_value("up_weight", DataType::Float32, static_shape([2, 2]));
    let down = graph.create_named_value("down_weight", DataType::Float32, static_shape([2, 2]));
    graph.set_inputs(vec![x, first, up, down]);
    let gate = graph.create_named_value("gate", DataType::Float32, shape.clone());
    let gate_node = graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(first)],
        vec![gate],
    ));
    let linear = graph.create_named_value("linear", DataType::Float32, shape.clone());
    let up_node = graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(up)],
        vec![linear],
    ));
    let activated = graph.create_named_value("activated", DataType::Float32, shape.clone());
    let mut activation = Node::new(
        NodeId(0),
        "SwiGLU",
        vec![Some(gate), Some(linear)],
        vec![activated],
    );
    activation
        .attributes
        .insert("alpha".into(), Attribute::Float(1.3));
    let activation = graph.insert_node(activation);
    let y = graph.create_named_value("y", DataType::Float32, shape);
    let down_node = graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(activated), Some(down)],
        vec![y],
    ));
    graph.set_outputs(vec![y, activated]);
    let mut rejected = graph.clone();
    let unsupported = rejected.create_named_value(
        "unsupported_output",
        DataType::Float32,
        rejected.value(y).shape().to_vec(),
    );
    let unsupported_node = rejected.insert_node(Node::new(
        NodeId(0),
        "UnsupportedExpertBody",
        vec![Some(y)],
        vec![unsupported],
    ));
    rejected.set_outputs(vec![unsupported, activated]);
    let refusal = match ep.get_tensor_body_kernel(TensorBodyRequest {
        initializer_resolver: None,
        execution_resources: None,
        output_storage: onnx_runtime_ep_api::TensorBodyOutputStorage::CallerProvided,
        scope: GraphKernelScope::Unscoped,
        graph: &rejected,
        nodes: &[gate_node, up_node, activation, down_node, unsupported_node],
        inputs: &[down, x, up, first],
        outputs: &[unsupported, activated],
    }) {
        Ok(_) => panic!("partial MLX coverage must not fall back to CPU"),
        Err(error) => error.to_string(),
    };
    assert!(refusal.contains("requires one complete claim"), "{refusal}");
    let body = ep
        .get_tensor_body_kernel(TensorBodyRequest {
            initializer_resolver: None,
            execution_resources: None,
            output_storage: onnx_runtime_ep_api::TensorBodyOutputStorage::CallerProvided,
            scope: GraphKernelScope::Unscoped,
            graph: &graph,
            nodes: &[gate_node, up_node, activation, down_node],
            inputs: &[down, x, up, first],
            outputs: &[y, activated],
        })
        .unwrap();
    let leaf = host.fork_for_native_execution().unwrap();
    let mut reference = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        leaf,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    for (expert, count) in [1usize, 3, 2].into_iter().enumerate() {
        let values: Vec<f32> = (0..count * 2).map(|i| (i as f32 - 2.) * 0.2).collect();
        let x = Tensor::from_f32(&[count, 2], &values).unwrap();
        let scale = expert as f32 + 1.;
        let first = Tensor::from_f32(&[2, 2], &[scale, -0.4, 0.3, 0.8]).unwrap();
        let up = Tensor::from_f32(&[2, 2], &[0.7, scale, -0.2, 0.5]).unwrap();
        let down = Tensor::from_f32(&[2, 2], &[-0.6, 0.9, scale, 0.4]).unwrap();
        let expected = reference
            .run(&[
                ("x", &x),
                ("first_weight", &first),
                ("up_weight", &up),
                ("down_weight", &down),
            ])
            .unwrap();
        let mut actual = vec![f32::NAN; count * 2];
        let mut intermediate = vec![f32::NAN; count * 2];
        let shape = [count, 2];
        let output = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &[2, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let activated_output = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(intermediate.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &[2, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        body.execute(
            &[
                view(&down, &[2, 1]),
                view(&x, &[2, 1]),
                view(&up, &[2, 1]),
                view(&first, &[2, 1]),
            ],
            &mut [output, activated_output],
        )
        .unwrap();
        for (actual, reference) in [actual, intermediate].iter().zip(&expected) {
            let expected = reference.to_vec_f32();
            for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    actual.is_finite()
                        && (actual - expected).abs() <= 1e-5 * expected.abs().max(1.),
                    "expert {expert} row-width index {index}: MLX {actual} vs CPU {expected}"
                );
            }
        }
    }
}

#[test]
fn affine_expert_body_matches_original_grouped_matmul_source() {
    expert_dispatch_fixture::check_affine_expert_source(false, false);
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH and a real Apple GPU"]
fn mlx_routed_dispatch_matches_original_grouped_matmul_source() {
    expert_dispatch_fixture::check_affine_expert_source(true, false);
}

#[path = "expert_dispatch_tests.rs"]
mod expert_dispatch_fixture;

#[test]
#[ignore = "requires resource-enabled NXRT_MLX_PLUGIN_PATH and actual Metal device"]
fn funded_mlx_routed_session_matches_original_grouped_matmul_source() {
    expert_dispatch_fixture::check_affine_expert_source(true, true);
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH and an actual Apple GPU"]
fn mlx_whole_packed_moe_matches_unfused_reference() {
    check_whole_packed_moe(false, false, None, Default::default());
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH and an actual Apple GPU"]
fn mlx_whole_packed_moe_reuses_fixed_encoded_banks() {
    check_whole_packed_moe(true, false, None, Default::default());
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH and an actual Apple GPU"]
fn mlx_whole_packed_moe_recovers_capture_after_prefill() {
    check_whole_packed_moe(false, true, None, Default::default());
}

#[test]
#[ignore = "benchmark: requires an exclusive host lock and actual Apple GPU"]
fn mlx_whole_packed_moe_fixed_bank_latency_sample() {
    check_whole_packed_moe(true, false, Some(64), Default::default());
}

#[test]
#[ignore = "benchmark: requires an exclusive host lock and actual Apple GPU"]
fn mlx_whole_packed_moe_mutable_bank_latency_sample() {
    check_whole_packed_moe(false, false, Some(64), Default::default());
}

fn plugin_config_test_graph() -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 21);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1]));
    graph.add_input(x);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1]));
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
    graph
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH and actual Apple GPU"]
fn mlx_plugin_receives_cold_session_options() {
    let options = onnx_runtime_ep_api::abi::PluginSessionOptions::new([
        ("ep.mlx.enable_compile".into(), "0".into()),
        ("ep.mlx.cache_limit_bytes".into(), "0".into()),
    ])
    .unwrap();
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("supply the actual MLX library");
    // SAFETY: the test explicitly selects the production plugin image.
    let library =
        unsafe { onnx_runtime_ep_api::abi::PluginLibrary::open(std::path::Path::new(&path)) }
            .unwrap()
            .with_session_config(options.clone());
    let frozen = onnx_runtime_ir::FrozenGraph::build(plugin_config_test_graph()).unwrap();
    let view = frozen.view();
    let claims = onnx_runtime_ep_api::abi::OrtGraphView::new(&view)
        .query_plugin_capabilities(&library, None, None)
        .unwrap();
    assert_eq!(claims.len(), 1);
    assert_eq!(claims[0].node_ids, [NodeId(0)]);
    check_whole_packed_moe(false, false, None, options);
}

#[test]
#[ignore = "requires the production MLX plugin library"]
fn mlx_plugin_rejects_invalid_cold_configuration() {
    use onnx_runtime_ep_api::abi::{OrtGraphView, PluginLibrary, PluginSessionOptions};
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("supply the actual MLX library");
    let options =
        PluginSessionOptions::new([("ep.mlx.cache_limit_bytes".into(), "invalid".into())]).unwrap();
    let graph = plugin_config_test_graph();
    // SAFETY: the test explicitly selects the production native plugin.
    let library = unsafe { PluginLibrary::open(std::path::Path::new(&path)) }
        .unwrap()
        .with_session_config(options.clone());
    let frozen = onnx_runtime_ir::FrozenGraph::build(graph.clone()).unwrap();
    let view = frozen.view();
    let error = OrtGraphView::new(&view)
        .query_plugin_capabilities(&library, None, None)
        .unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("ep.mlx.cache_limit_bytes")
            && message.contains("nonnegative decimal byte count"),
        "{message}"
    );
    let cpu =
        Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
    for strict in [false, true] {
        let ep = crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path.clone().into(),
                None,
                "mlx",
                "mlx",
                options.clone(),
                if strict {
                    crate::plugin_interop::HostPluginPlacement::Exclusive
                } else {
                    crate::plugin_interop::HostPluginPlacement::AllowCpuFallback
                },
            )
            .unwrap(),
            cpu.clone(),
        )
        .unwrap();
        let error = crate::InferenceSession::builder()
            .model_graph(graph.clone(), Arc::new(WeightStore::new()))
            .execution_provider(Arc::new(ep))
            .build()
            .err()
            .expect("invalid EP configuration must fail even when CPU op fallback is allowed");
        let message = error.to_string();
        assert!(
            message.contains("ep.mlx.cache_limit_bytes")
                && message.contains("nonnegative decimal byte count"),
            "{message}"
        );
    }
    let ep = crate::PluginExecutionProvider::new(
        crate::plugin_interop::NativePluginSpec::host(
            path.into(),
            None,
            "mlx",
            "mlx",
            Default::default(),
            crate::plugin_interop::HostPluginPlacement::Exclusive,
        )
        .unwrap(),
        cpu,
    )
    .unwrap();
    let mut healthy = crate::InferenceSession::builder()
        .model_graph(graph, Arc::new(WeightStore::new()))
        .execution_provider(Arc::new(ep))
        .build()
        .unwrap();
    let input = Tensor::from_f32(&[1], &[2.]).unwrap();
    let output = healthy.run(&[("x", &input)]).unwrap();
    assert_eq!(
        output[0].to_vec_f32(),
        [4.],
        "rejected configuration must not poison a new session"
    );
}

fn check_whole_packed_moe(
    fixed_banks: bool,
    dynamic_tokens: bool,
    measured_samples: Option<usize>,
    session_options: onnx_runtime_ep_api::abi::PluginSessionOptions,
) {
    use onnx_runtime_ort_testkit::routed_moe::{fixture_banks, unfused_reference};
    let fixture = fixture_banks(
        3,
        64,
        64,
        [Some(onnx_runtime_ir::dequantize_packed::Format::Q4_0); 2],
    );
    let original = fixture.graph;
    let mut graph = original.clone();
    if dynamic_tokens {
        // Compare two otherwise identical fixtures to identify token-dependent
        // dimensions without accidentally making the three-expert bank dynamic.
        // Token and flattened token*top-k dimensions have distinct symbols.
        let other = fixture_banks(
            5,
            64,
            64,
            [Some(onnx_runtime_ir::dequantize_packed::Format::Q4_0); 2],
        );
        let tokens = graph.intern_symbol("tokens");
        let pairs = graph.intern_symbol("token_expert_pairs");
        let values: Vec<_> = graph.values.iter().map(|(id, _)| id).collect();
        for id in values {
            let value = graph.value_mut(id);
            let counterpart = other.graph.value(id);
            assert_eq!(value.shape().len(), counterpart.shape().len());
            let mut new_shape = value.shape().to_vec();
            for (dim, other_dim) in new_shape.iter_mut().zip(counterpart.shape()) {
                if dim != other_dim {
                    let symbol = match (dim.as_static(), other_dim.as_static()) {
                        (Some(3), Some(5)) => tokens,
                        (Some(6), Some(10)) => pairs,
                        unexpected => {
                            panic!("unexpected token-dependent fixture dimension {unexpected:?}")
                        }
                    };
                    *dim = Dim::Symbolic(symbol);
                }
            }
            value.set_shape(new_shape);
        }
    }
    let reference_graph = graph.clone();
    if fixed_banks {
        let initial = whole_packed_moe_inputs(&original, 0, 0);
        let bank_ids: Vec<_> = graph
            .inputs()
            .iter()
            .copied()
            .filter(|&id| {
                graph
                    .value(id)
                    .name
                    .as_deref()
                    .is_some_and(|name| name.starts_with('w'))
            })
            .collect();
        assert_eq!(bank_ids.len(), 2);
        for id in &bank_ids {
            let value = graph.value(*id);
            let tensor = &initial
                .iter()
                .find(|(name, _)| Some(name) == value.name.as_ref())
                .unwrap()
                .1;
            graph.set_initializer(
                *id,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    value.dtype(),
                    onnx_runtime_ir::as_static_shape(value.shape()).unwrap(),
                    tensor.as_bytes().to_vec(),
                ))),
            );
        }
        graph.set_inputs(
            graph
                .inputs()
                .iter()
                .copied()
                .filter(|id| !bank_ids.contains(id))
                .collect(),
        );
    }
    use onnx_runtime_ep_api::resources::{ExecutionResources, ResourceClass};
    use onnx_runtime_memory_api::DeviceKey;
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        256 << 20,
        0,
    )));
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            onnx_runtime_ep_cpu::CpuMemoryResources::default()
                .with_buffer_memory(
                    onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books).unwrap(),
                )
                .unwrap(),
        )
        .unwrap(),
    );
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("supply the production MLX library");
    let resources = {
        let factory =
            onnx_runtime_ep_api::abi::native_arena::NativeArenaFactory::load(&path).unwrap();
        let domain = host.resource_domain().unwrap().clone();
        let funding = domain.funding(DeviceKey::HOST).unwrap();
        let scopes = [
            ResourceClass::Weights,
            ResourceClass::SessionWorkspace,
            ResourceClass::StepWorkspace,
        ]
        .into_iter()
        .map(|class| {
            factory
                .prepare_scope(
                    &funding,
                    class,
                    onnx_runtime_ep_api::CapacityRange::exact(16 << 20),
                )
                .unwrap()
        })
        .collect();
        Arc::new(ExecutionResources::new(domain, scopes).unwrap())
    };
    let ep = Arc::new(
        crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path.into(),
                None,
                "mlx_whole_moe",
                "mlx",
                session_options,
                crate::plugin_interop::HostPluginPlacement::Exclusive,
            )
            .unwrap(),
            host,
        )
        .unwrap(),
    );
    let mut reference =
        crate::InferenceSession::from_graph(unfused_reference(&reference_graph, fixture.banks))
            .unwrap();
    let mut builder = crate::InferenceSession::builder()
        .model_graph(graph.clone(), Arc::new(WeightStore::new()))
        .execution_provider(ep)
        .option("optimization", "basic");
    builder = builder.execution_resources(resources);
    let mut target = builder.build().unwrap();
    assert_eq!(
        target.graph().nodes.len(),
        1,
        "one whole-layer device region is required"
    );
    assert!(
        target
            .graph()
            .nodes
            .values()
            .all(crate::plugin_provider::is_plugin_fused_node)
    );
    let fused = target.graph().nodes.values().next().unwrap();
    let source = crate::plugin_provider::plugin_shape_graph(fused)
        .expect("inspect the actual compiled partition's retained source");
    for (op, count) in [
        ("TopK", 1),
        ("GroupedMatMul", 2),
        ("DequantizePacked", 2),
        ("ReduceSum", 1),
    ] {
        assert_eq!(
            source
                .nodes
                .values()
                .filter(|node| node.op_type == op)
                .count(),
            count,
            "the device partition must retain the complete {op} source contract"
        );
    }
    let rows: &[usize] = if dynamic_tokens {
        &[3, 3, 5, 3, 5, 3]
    } else {
        &[3, 3, 3]
    };
    const WARMUPS: usize = 16;
    let steps = measured_samples.map_or(rows.len(), |samples| WARMUPS + samples);
    let mut latencies_ns = Vec::new();
    for step in 0..steps {
        let rows = rows[step % rows.len()];
        let generation = step % 3;
        let concrete = fixture_banks(
            rows,
            64,
            64,
            [Some(onnx_runtime_ir::dequantize_packed::Format::Q4_0); 2],
        );
        let inputs = whole_packed_moe_inputs(
            &concrete.graph,
            generation,
            if fixed_banks { 0 } else { generation },
        );
        let borrowed: Vec<_> = inputs.iter().map(|(name, t)| (name.as_str(), t)).collect();
        let expected = reference.run(&borrowed).unwrap();
        let runtime: Vec<_> = borrowed
            .iter()
            .copied()
            .filter(|(name, _)| !fixed_banks || *name == "x" || *name == "router")
            .collect();
        let expected_values = expected[0].to_vec_f32();
        // Include Session::run and the complete CPU-readable output copy. The
        // plugin's host boundary evaluates Metal work before exposing these
        // bytes; this is completed-call latency, not asynchronous enqueue time.
        // Fixture/input construction, CPU oracle and assertions stay outside.
        let started = measured_samples.map(|_| std::time::Instant::now());
        let actual = target.run(&runtime).unwrap();
        let actual_values = actual[0].to_vec_f32();
        if let Some(started) = started {
            latencies_ns.push(started.elapsed().as_nanos() as u64);
        }
        assert_eq!(actual[0].shape, expected[0].shape);
        let expected = expected_values;
        let actual = actual_values;
        assert_eq!(actual.len(), expected.len());
        assert!(expected.iter().any(|v| v.abs() > 1e-3));
        for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                a.is_finite() && (a - e).abs() <= 2e-5 * e.abs().max(1.),
                "generation={generation} output[{i}] actual={a} expected={e}"
            );
        }
    }
    if let Some(samples) = measured_samples {
        assert_eq!(latencies_ns.len(), WARMUPS + samples);
        println!(
            "NXRT_WHOLE_MOE_LATENCY {}",
            serde_json::json!({
                "fixed_banks": fixed_banks,
                "token_rows": 3,
                "hidden": 64,
                "intermediate": 64,
                "warmups_ns": &latencies_ns[..WARMUPS],
                "samples_ns": &latencies_ns[WARMUPS..],
            })
        );
    }
}

fn whole_packed_moe_inputs(
    graph: &Graph,
    generation: usize,
    bank_generation: usize,
) -> Vec<(String, Tensor)> {
    graph
        .inputs()
        .iter()
        .map(|&id| {
            let value = graph.value(id);
            let name = value.name.clone().unwrap();
            let shape = onnx_runtime_ir::as_static_shape(value.shape()).unwrap();
            let count = shape.iter().product::<usize>();
            let tensor = if value.dtype() == DataType::Float32 {
                let values: Vec<_> = (0..count)
                    .map(|i| {
                        if name == "router" {
                            [
                                [4., 3., -2., 4., -2., 3., -2., 4., 3.],
                                [-2., 4., 3., 4., 3., -2., 4., -2., 3.],
                                [4., -2., 3., -2., 4., 3., 4., 3., -2.],
                            ][generation][i % 9]
                        } else if name.starts_with('s') {
                            0.01 * (1 + (i + generation) % 5) as f32
                        } else {
                            0.25 + (i % 7) as f32 * 0.03125 + generation as f32 * 0.015625
                        }
                    })
                    .collect();
                Tensor::from_f32(&shape, &values).unwrap()
            } else {
                // Valid GGUF Q4_0 blocks: f16 scale followed by packed nibbles.
                let mut bytes = Vec::with_capacity(count);
                for block in 0..count / 18 {
                    bytes.extend_from_slice(&0x1800u16.to_le_bytes());
                    for k in 0..16 {
                        let low = 9 + (block + k + bank_generation) % 3;
                        let high = 9 + (block + k + bank_generation + 1) % 3;
                        bytes.push(((high << 4) | low) as u8);
                    }
                }
                assert_eq!(bytes.len(), count);
                Tensor::from_raw(value.dtype(), shape, &bytes).unwrap()
            };
            (name, tensor)
        })
        .collect()
}
