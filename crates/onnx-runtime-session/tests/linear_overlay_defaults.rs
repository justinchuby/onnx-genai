//! Validate the existing generic ONNX optional-parameter seam before wiring
//! automatic adapter discovery into decoder/session state. No model names.
use onnx_runtime_ir::{
    DataType, Dim, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};
use onnx_runtime_session::InferenceSession;
use std::sync::Arc;

fn constant(
    graph: &mut Graph,
    name: &str,
    dtype: DataType,
    shape: Vec<usize>,
    bytes: Vec<u8>,
    overridable: bool,
) -> ValueId {
    let value = graph.create_named_value(name, dtype, static_shape(shape.iter().copied()));
    if overridable {
        graph.add_input(value);
    }
    graph.set_initializer(
        value,
        WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, shape, bytes))),
    );
    value
}
fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
fn source_graph(overlay: bool) -> Graph {
    let mut graph = Graph::new();
    graph.ir_version = Some(10);
    graph.opset_imports.insert(String::new(), 17);
    let batch = graph.intern_symbol("rows");
    let x = graph.create_named_value(
        "source",
        DataType::Float32,
        vec![Dim::Symbolic(batch), Dim::Static(2)],
    );
    graph.add_input(x);
    let weight = constant(
        &mut graph,
        "weight",
        DataType::Float32,
        vec![2, 2],
        floats(&[2., 0., 0., 3.]),
        false,
    );
    let base = graph.create_named_value(
        "base",
        DataType::Float32,
        vec![Dim::Symbolic(batch), Dim::Static(2)],
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(weight)],
        vec![base],
    ));
    if !overlay {
        graph.add_output(base);
        return graph;
    }
    let rank = graph.intern_symbol("overlay_rank");
    let a = constant(
        &mut graph,
        "factor_a",
        DataType::Float32,
        vec![2, 0],
        Vec::new(),
        true,
    );
    let b = constant(
        &mut graph,
        "factor_b",
        DataType::Float32,
        vec![0, 2],
        Vec::new(),
        true,
    );
    graph.value_mut(a).set_shape(vec![Dim::Static(2), Dim::Symbolic(rank)]);
    graph.value_mut(b).set_shape(vec![Dim::Symbolic(rank), Dim::Static(2)]);
    let active = constant(
        &mut graph,
        "overlay_active",
        DataType::Bool,
        vec![],
        vec![0],
        true,
    );
    let output = graph.create_named_value(
        "output",
        DataType::Float32,
        vec![Dim::Symbolic(batch), Dim::Static(2)],
    );
    let choose = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(active)], vec![output]));
    for enabled in [false, true] {
        let mut body = Graph::new();
        body.opset_imports.insert(String::new(), 17);
        let batch = body.intern_symbol("rows");
        let rank = body.intern_symbol("overlay_rank");
        let base = body.create_named_value(
            "base",
            DataType::Float32,
            vec![Dim::Symbolic(batch), Dim::Static(2)],
        );
        let output = body.create_named_value(
            "result",
            DataType::Float32,
            vec![Dim::Symbolic(batch), Dim::Static(2)],
        );
        if enabled {
            let x = body.create_named_value(
                "source",
                DataType::Float32,
                vec![Dim::Symbolic(batch), Dim::Static(2)],
            );
            let a = body.create_named_value(
                "factor_a",
                DataType::Float32,
                vec![Dim::Static(2), Dim::Symbolic(rank)],
            );
            let b = body.create_named_value(
                "factor_b",
                DataType::Float32,
                vec![Dim::Symbolic(rank), Dim::Static(2)],
            );
            let low = body.create_named_value(
                "low",
                DataType::Float32,
                vec![Dim::Symbolic(batch), Dim::Symbolic(rank)],
            );
            let delta = body.create_named_value(
                "delta",
                DataType::Float32,
                vec![Dim::Symbolic(batch), Dim::Static(2)],
            );
            body.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(x), Some(a)],
                vec![low],
            ));
            body.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(low), Some(b)],
                vec![delta],
            ));
            body.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(base), Some(delta)],
                vec![output],
            ));
        } else {
            body.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(base)],
                vec![output],
            ));
        }
        body.add_output(output);
        graph.subgraphs.insert(
            (
                choose,
                if enabled {
                    "then_branch"
                } else {
                    "else_branch"
                }
                .into(),
            ),
            body,
        );
    }
    graph.add_output(output);
    graph
}

#[test]
fn empty_factor_defaults_preserve_base_and_true_overrides_do_not_leak_to_next_run() {
    for optimize in [false, true] {
        let mut graph = source_graph(true);
        if optimize {
            onnx_runtime_optimizer::run_passes(
                &mut graph,
                &onnx_runtime_optimizer::default_passes(),
                &onnx_runtime_ir::graph_rewrite::PassContext::new(),
            )
            .unwrap();
            assert!(
                graph.nodes.values().any(|node| node.op_type == "If"),
                "overridable false is not an immutable graph constant"
            );
        }
        let mut base = InferenceSession::from_graph(source_graph(false)).unwrap();
        let mut adapted = InferenceSession::from_graph(graph).unwrap();
        let allocator = adapted.host_tensor_allocator().unwrap();
        let a = allocator.from_f32(&[2, 1], &[1., -1.]).unwrap();
        let b = allocator.from_f32(&[1, 2], &[4., 5.]).unwrap();
        let active = allocator
            .fill(DataType::Bool, vec![], |bytes| {
                bytes[0] = 1;
                Ok(())
            })
            .unwrap();
        for (rows, x, expected) in [
            (1, vec![1., 2.], vec![-2., 1.]),
            (2, vec![1., 2., 3., 1.], vec![-2., 1., 14., 13.]),
        ] {
            let x = allocator.from_f32(&[rows, 2], &x).unwrap();
            let original = base.run(&[("source", &x)]).unwrap();
            let empty = adapted.run(&[("source", &x)]).unwrap();
            assert_eq!(empty[0].as_bytes(), original[0].as_bytes());
            let selected = adapted
                .run(&[
                    ("source", &x),
                    ("factor_a", &a),
                    ("factor_b", &b),
                    ("overlay_active", &active),
                ])
                .unwrap();
            assert_eq!(selected[0].try_as_slice_f32().unwrap(), expected);
            let restored = adapted.run(&[("source", &x)]).unwrap();
            assert_eq!(
                restored[0].as_bytes(),
                original[0].as_bytes(),
                "omitted auxiliary inputs must restore defaults instead of retaining a prior request"
            );
        }
        let x = allocator
            .from_f32(&[1, 2], &[f32::from_bits(0x7fc0_1234), -0.])
            .unwrap();
        let original = base.run(&[("source", &x)]).unwrap();
        let empty = adapted.run(&[("source", &x)]).unwrap();
        assert_eq!(
            empty[0].as_bytes(),
            original[0].as_bytes(),
            "base branch retains the original floating payload without adding a numeric zero"
        );
    }
}

#[derive(Clone, Copy)]
enum InputContract {
    Static,
    Symbolic,
    UnknownRank,
}
fn parameter_graph(
    contract: InputContract,
    legacy: bool,
    direct: bool,
) -> (Graph, Arc<TensorData>) {
    let mut graph = Graph::new();
    graph.ir_version = Some(if legacy { 3 } else { 10 });
    graph.opset_imports.insert(String::new(), 17);
    let value = graph.create_named_value("parameter", DataType::Float32, static_shape([2]));
    graph.add_input(value);
    let source = Arc::new(TensorData::from_raw(
        DataType::Float32,
        vec![2],
        floats(&[4., 9.]),
    ));
    graph.set_initializer(value, WeightRef::Inline(Arc::clone(&source)));
    match contract {
        InputContract::Static => {}
        InputContract::Symbolic => {
            let n = graph.intern_symbol("width");
            graph.value_mut(value).set_shape(vec![Dim::Symbolic(n)]);
        }
        InputContract::UnknownRank => graph.mark_value_shape_unknown(value),
    }
    if direct {
        graph.add_output(value);
    } else {
        let output = graph.create_named_value(
            "output",
            DataType::Float32,
            graph.value(value).shape().to_vec(),
        );
        if matches!(contract, InputContract::UnknownRank) {
            graph.mark_value_shape_unknown(output);
        }
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(value)],
            vec![output],
        ));
        graph.add_output(output);
    }
    (graph, source)
}
#[test]
fn static_defaults_validate_shape_dtype_and_legacy_inputs_stay_immutable() {
    let (graph, source) = parameter_graph(InputContract::Static, false, false);
    let mut session = InferenceSession::from_graph(graph).unwrap();
    let allocator = session.host_tensor_allocator().unwrap();
    let wrong_shape = allocator.from_f32(&[3], &[1., 2., 3.]).unwrap();
    let wrong_type = allocator.from_i64(&[2], &[1, 2]).unwrap();
    for value in [&wrong_shape, &wrong_type] {
        let error = session.run(&[("parameter", value)]).unwrap_err();
        assert!(error.to_string().contains("parameter"), "{error}");
    }
    assert_eq!(
        session.run(&[]).unwrap()[0].try_as_slice_f32().unwrap(),
        [4., 9.]
    );
    let replacement = allocator.from_f32(&[2], &[-1., 7.]).unwrap();
    let changed = session.run(&[("parameter", &replacement)]).unwrap();
    assert_eq!(changed[0].try_as_slice_f32().unwrap(), [-1., 7.]);
    assert_eq!(
        source.data.as_slice(),
        floats(&[4., 9.]),
        "override never writes the immutable default source"
    );
    assert_eq!(
        session.run(&[]).unwrap()[0].try_as_slice_f32().unwrap(),
        [4., 9.]
    );
    let (legacy, _) = parameter_graph(InputContract::Static, true, false);
    let mut legacy = InferenceSession::from_graph(legacy).unwrap();
    assert!(
        legacy
            .run(&[("parameter", &replacement)])
            .unwrap_err()
            .to_string()
            .contains("parameter")
    );
    assert_eq!(
        legacy.run(&[]).unwrap()[0].try_as_slice_f32().unwrap(),
        [4., 9.]
    );
}
#[test]
fn unknown_rank_defaults_restore_after_rank_change_and_retained_outputs_keep_their_bytes() {
    for direct in [false, true] {
        let (graph, source) = parameter_graph(InputContract::UnknownRank, false, direct);
        let mut session = InferenceSession::from_graph(graph).unwrap();
        let allocator = session.host_tensor_allocator().unwrap();
        let original = session.run(&[]).unwrap();
        let replacement = allocator.from_f32(&[2, 2], &[1., 2., 3., 4.]).unwrap();
        let changed = session.run(&[("parameter", &replacement)]).unwrap();
        assert_eq!(changed[0].shape, [2, 2]);
        assert_eq!(changed[0].try_as_slice_f32().unwrap(), [1., 2., 3., 4.]);
        assert_eq!(original[0].try_as_slice_f32().unwrap(), [4., 9.]);
        let restored = session.run(&[]).unwrap();
        assert_eq!(restored[0].shape, [2]);
        assert_eq!(restored[0].try_as_slice_f32().unwrap(), [4., 9.]);
        drop(session);
        assert_eq!(original[0].try_as_slice_f32().unwrap(), [4., 9.]);
        assert_eq!(changed[0].try_as_slice_f32().unwrap(), [1., 2., 3., 4.]);
        assert_eq!(source.data.as_slice(), floats(&[4., 9.]));
    }
}
#[test]
fn external_initializer_overrides_and_output_only_defaults_use_current_run_shapes() {
    let (graph, _) = parameter_graph(InputContract::Symbolic, false, true);
    let mut session = InferenceSession::from_graph(graph).unwrap();
    let mut input = session
        .allocate_device_binding(
            "parameter",
            None::<String>,
            DataType::Float32,
            vec![3],
            vec![3],
        )
        .unwrap();
    input.write_bytes(0, &floats(&[2., 5., 8.])).unwrap();
    let outputs = session
        .run_with_device_bindings(&[], std::slice::from_mut(&mut input))
        .unwrap();
    assert_eq!(
        outputs[0].as_ref().unwrap().try_as_slice_f32().unwrap(),
        [2., 5., 8.]
    );
    assert_eq!(
        session.run(&[]).unwrap()[0].try_as_slice_f32().unwrap(),
        [4., 9.]
    );
    let mut output = session
        .allocate_device_output_binding("parameter", DataType::Float32, vec![2], vec![2])
        .unwrap();
    session
        .run_with_device_bindings(&[], std::slice::from_mut(&mut output))
        .unwrap();
    assert_eq!(output.read_bytes().unwrap(), floats(&[4., 9.]));
    let replacement = session
        .host_tensor_allocator()
        .unwrap()
        .from_f32(&[2], &[6., 7.])
        .unwrap();
    session
        .run_with_device_bindings(
            &[("parameter", &replacement)],
            std::slice::from_mut(&mut output),
        )
        .unwrap();
    assert_eq!(output.read_bytes().unwrap(), floats(&[6., 7.]));
    session
        .run_with_device_bindings(&[], std::slice::from_mut(&mut output))
        .unwrap();
    assert_eq!(output.read_bytes().unwrap(), floats(&[4., 9.]));
}
#[test]
fn string_defaults_restore_and_string_control_flow_preserves_explicit_refusal() {
    use onnx_runtime_session::Tensor;
    let mut graph = Graph::new();
    graph.ir_version = Some(10);
    graph.opset_imports.insert(String::new(), 17);
    let parameter = graph.create_named_value("parameter", DataType::String, static_shape([2]));
    graph.add_input(parameter);
    let mut source = TensorData::from_raw(DataType::String, vec![2], Vec::new());
    source.strings = Arc::new(vec![b"first".to_vec(), "κόσμος".as_bytes().to_vec()]);
    graph.set_initializer(parameter, WeightRef::Inline(Arc::new(source)));
    let mut standalone = graph.clone();
    standalone.add_output(parameter);
    let condition = constant(
        &mut graph,
        "condition",
        DataType::Bool,
        vec![],
        vec![1],
        false,
    );
    let output = graph.create_named_value("output", DataType::String, static_shape([2]));
    let choose = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    for branch in ["then_branch", "else_branch"] {
        let mut body = Graph::new();
        body.opset_imports.insert(String::new(), 17);
        let capture = body.create_named_value("parameter", DataType::String, static_shape([2]));
        let output = body.create_named_value("result", DataType::String, static_shape([2]));
        body.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(capture)],
            vec![output],
        ));
        body.add_output(output);
        graph.subgraphs.insert((choose, branch.into()), body);
    }
    graph.add_output(output);
    let mut unsupported = InferenceSession::from_graph(graph).unwrap();
    let refusal = unsupported.run(&[]).unwrap_err().to_string();
    assert!(
        refusal.contains("If")
            && refusal.contains("tensor(string)")
            && refusal.contains("move text operators"),
        "{refusal}"
    );
    let mut session = InferenceSession::from_graph(standalone).unwrap();
    assert_eq!(
        session.run(&[]).unwrap()[0].as_strings().unwrap(),
        ["first", "κόσμος"]
    );
    let replacement =
        Tensor::from_strings(vec![2], vec!["changed".into(), "different".into()]).unwrap();
    assert_eq!(
        session.run(&[("parameter", &replacement)]).unwrap()[0]
            .as_strings()
            .unwrap(),
        ["changed", "different"]
    );
    assert_eq!(
        session.run(&[]).unwrap()[0].as_strings().unwrap(),
        ["first", "κόσμος"]
    );
}

#[test]
fn default_override_allocation_refusal_recovers_and_retained_outputs_own_their_capacity() {
    use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    let manager = ProcessMemoryManager::new().unwrap();
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        4096,
        0,
    )));
    let resources = CpuMemoryResources::default()
        .with_buffer_memory(CpuBufferMemory::governed(&manager, governor.clone()).unwrap())
        .unwrap();
    let provider = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let (graph, source) = parameter_graph(InputContract::UnknownRank, false, true);
    let mut session = InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(onnx_runtime_loader::WeightStore::new()),
        std::path::Path::new("."),
        provider.clone(),
        None,
    )
    .unwrap();
    let allocator = session.host_tensor_allocator().unwrap();
    let foreign =
        InferenceSession::from_graph(parameter_graph(InputContract::UnknownRank, false, true).0)
            .unwrap();
    let replacement = foreign
        .host_tensor_allocator()
        .unwrap()
        .from_f32(&[128], &[3.; 128])
        .unwrap();
    let blocker = allocator
        .zeros(
            DataType::Uint8,
            vec![governor.available(Tier::Host) as usize],
        )
        .unwrap();
    let before = governor.used(Tier::Host);
    let error = session.run(&[("parameter", &replacement)]).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("allocat")
            || message.contains("budget")
            || message.contains("memory")
            || message.contains("capacity"),
        "{message}"
    );
    assert!(
        governor.used(Tier::Host) <= before,
        "refused allocation cannot leak a new lease"
    );
    assert_eq!(source.data.as_slice(), floats(&[4., 9.]));
    drop(blocker);
    let changed = session.run(&[("parameter", &replacement)]).unwrap();
    assert_eq!(changed[0].try_as_slice_f32().unwrap(), [3.; 128]);
    let restored = session.run(&[]).unwrap();
    assert_eq!(restored[0].try_as_slice_f32().unwrap(), [4., 9.]);
    drop(allocator);
    drop(session);
    drop(provider);
    assert_eq!(changed[0].try_as_slice_f32().unwrap(), [3.; 128]);
    assert_eq!(restored[0].try_as_slice_f32().unwrap(), [4., 9.]);
    assert!(
        manager.process_used(Tier::Host) >= 520,
        "both returned tensors retain their actual funded backing"
    );
    drop(changed);
    drop(restored);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn providers_without_mutable_default_capability_refuse_before_allocating_or_compiling() {
    use onnx_runtime_ep_api::{DeviceBuffer, EpConfig, ExecutionProvider, Kernel, KernelMatch};
    use onnx_runtime_ir::{DeviceId, DeviceType, Shape, TensorLayout};
    struct ImmutableOnly;
    impl ExecutionProvider for ImmutableOnly {
        fn name(&self) -> &str {
            "immutable-only-test"
        }
        fn device_type(&self) -> DeviceType {
            DeviceType::Cpu
        }
        fn device_id(&self) -> DeviceId {
            DeviceId::cpu()
        }
        fn initialize(&mut self, _: &EpConfig) -> onnx_runtime_ep_api::Result<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> onnx_runtime_ep_api::Result<()> {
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
            KernelMatch::unsupported("test only")
        }
        fn get_kernel(
            &self,
            _: &Node,
            _: &[Vec<usize>],
            _: u64,
        ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
            panic!("capability refusal must precede kernel compilation")
        }
        fn allocate(&self, _: usize, _: usize) -> onnx_runtime_ep_api::Result<DeviceBuffer> {
            panic!("capability refusal must precede allocation")
        }
        fn copy_async(
            &self,
            _: &DeviceBuffer,
            _: &mut DeviceBuffer,
            _: usize,
        ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::Fence> {
            panic!("capability refusal must precede asynchronous copy")
        }
        fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
            Ok(())
        }
        fn deallocate(&self, _: DeviceBuffer) -> onnx_runtime_ep_api::Result<()> {
            panic!("nothing was allocated")
        }
        fn copy(
            &self,
            _: &DeviceBuffer,
            _: &mut DeviceBuffer,
            _: usize,
        ) -> onnx_runtime_ep_api::Result<()> {
            panic!("capability refusal must precede copy")
        }
    }
    let (graph, _) = parameter_graph(InputContract::Static, false, false);
    let error = InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(onnx_runtime_loader::WeightStore::new()),
        std::path::Path::new("."),
        Arc::new(ImmutableOnly),
        None,
    )
    .err()
    .expect("undeclared capability must refuse")
    .to_string();
    assert!(
        error.contains("immutable-only-test")
            && error.contains("parameter")
            && error.contains("overridable initializer")
            && error.contains("select a provider"),
        "{error}"
    );
}

#[test]
fn duplicate_default_sources_refuse_and_do_not_leak_into_the_next_run() {
    let (graph, _) = parameter_graph(InputContract::Static, false, true);
    let mut session = InferenceSession::from_graph(graph).unwrap();
    let input = session
        .host_tensor_allocator()
        .unwrap()
        .from_f32(&[2], &[1., 2.])
        .unwrap();
    let error = session
        .run(&[("parameter", &input), ("parameter", &input)])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("parameter") && error.contains("more than once"),
        "{error}"
    );
    let mut binding = session
        .allocate_device_binding(
            "parameter",
            None::<String>,
            DataType::Float32,
            vec![2],
            vec![2],
        )
        .unwrap();
    binding.write_bytes(0, &floats(&[6., 7.])).unwrap();
    let error = session
        .run_with_device_bindings(&[("parameter", &input)], std::slice::from_mut(&mut binding))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("parameter") && error.contains("both"),
        "{error}"
    );
    assert_eq!(
        session.run(&[]).unwrap()[0].try_as_slice_f32().unwrap(),
        [4., 9.]
    );
}

#[test]
fn modern_loop_formal_cannot_also_be_an_initializer_default() {
    let mut graph = Graph::new();
    graph.ir_version = Some(10);
    graph.opset_imports.insert(String::new(), 17);
    let trips = constant(
        &mut graph,
        "trips",
        DataType::Int64,
        vec![],
        1_i64.to_le_bytes().to_vec(),
        false,
    );
    let condition = constant(
        &mut graph,
        "condition",
        DataType::Bool,
        vec![],
        vec![1],
        false,
    );
    let initial = constant(
        &mut graph,
        "initial",
        DataType::Float32,
        vec![2],
        floats(&[1., 2.]),
        false,
    );
    let result = graph.create_named_value("result", DataType::Float32, static_shape([2]));
    let loop_node = graph.insert_node(Node::new(
        NodeId(0),
        "Loop",
        vec![Some(trips), Some(condition), Some(initial)],
        vec![result],
    ));
    graph.add_output(result);
    let mut body = Graph::new();
    body.ir_version = Some(10);
    body.opset_imports.insert(String::new(), 17);
    let iteration = body.create_named_value("iteration", DataType::Int64, vec![]);
    let keep = body.create_named_value("keep", DataType::Bool, vec![]);
    let carried = constant(
        &mut body,
        "carried",
        DataType::Float32,
        vec![2],
        floats(&[4., 9.]),
        false,
    );
    body.add_input(iteration);
    body.add_input(keep);
    body.add_input(carried);
    body.add_output(keep);
    body.add_output(carried);
    graph.subgraphs.insert((loop_node, "body".into()), body);
    let reason = InferenceSession::from_graph(graph)
        .err()
        .expect("modern Loop formal/default overlap must be rejected before execution")
        .to_string();
    assert!(
        reason.contains("Loop")
            && reason.contains("body")
            && reason.contains("carried")
            && reason.contains("initializer")
            && reason.contains("formal")
            && reason.contains("remove"),
        "{reason}"
    );
}

#[test]
fn prepare_and_run_refresh_input_presence_before_default_shape_binding() {
    let (graph, _) = parameter_graph(InputContract::Symbolic, false, false);
    let mut session = InferenceSession::from_graph(graph).unwrap();
    let allocator = session.host_tensor_allocator().unwrap();
    let replacement = allocator.from_f32(&[3], &[2., 5., 8.]).unwrap();
    let wrong_rank = allocator.from_f32(&[1, 3], &[2., 5., 8.]).unwrap();
    session
        .prepare_with_device_bindings(&[("parameter", &replacement)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    session
        .prepare_with_device_bindings(&[], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    assert_eq!(
        session.run(&[]).unwrap()[0].try_as_slice_f32().unwrap(),
        [4., 9.]
    );
    assert_eq!(
        session.run(&[("parameter", &replacement)]).unwrap()[0]
            .try_as_slice_f32()
            .unwrap(),
        [2., 5., 8.]
    );
    // Shape validation historically precedes duplicate-source rejection.
    let error = session
        .run(&[("parameter", &replacement), ("parameter", &wrong_rank)])
        .unwrap_err()
        .to_string();
    assert!(error.contains("rank"), "{error}");
    assert!(!error.contains("more than once"), "{error}");
    let error = session
        .prepare_with_device_bindings(
            &[("parameter", &replacement), ("unknown", &replacement)],
            &mut [],
        )
        .unwrap_err()
        .to_string();
    assert!(error.contains("unknown"), "{error}");
    session
        .prepare_with_device_bindings(&[], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    assert_eq!(
        session.run(&[]).unwrap()[0].try_as_slice_f32().unwrap(),
        [4., 9.]
    );
}

#[test]
fn many_default_inputs_restore_after_large_then_sparse_host_overrides() {
    let mut graph = Graph::new();
    graph.ir_version = Some(10);
    graph.opset_imports.insert(String::new(), 17);
    let names = (0..128)
        .map(|i| format!("parameter_{i}"))
        .collect::<Vec<_>>();
    for (index, name) in names.iter().enumerate() {
        let value = constant(
            &mut graph,
            name,
            DataType::Float32,
            vec![1],
            floats(&[index as f32 + 1.]),
            true,
        );
        graph.add_output(value);
    }
    let mut session = InferenceSession::from_graph(graph).unwrap();
    let override_value = session
        .host_tensor_allocator()
        .unwrap()
        .from_f32(&[1], &[-1.])
        .unwrap();
    let all = names
        .iter()
        .map(|name| (name.as_str(), &override_value))
        .collect::<Vec<_>>();
    assert!(
        session
            .run(&all)
            .unwrap()
            .iter()
            .all(|output| output.try_as_slice_f32().unwrap() == [-1.])
    );
    let sparse = session
        .run(&[(names[0].as_str(), &override_value)])
        .unwrap();
    assert_eq!(sparse[0].try_as_slice_f32().unwrap(), [-1.]);
    for (index, output) in sparse.iter().enumerate().skip(1) {
        assert_eq!(output.try_as_slice_f32().unwrap(), [index as f32 + 1.]);
    }
    for (index, output) in session.run(&[]).unwrap().iter().enumerate() {
        assert_eq!(output.try_as_slice_f32().unwrap(), [index as f32 + 1.]);
    }
}
