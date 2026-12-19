use nxrt_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, TensorLayout, static_shape};
use nxrt_session::{InferenceSession, SessionError, Tensor};
use std::sync::{Arc, Mutex};

struct ReluVersionProvider {
    cpu: Arc<nxrt_ep_cpu::CpuExecutionProvider>,
    seen: Arc<Mutex<Vec<u64>>>,
    compiled: Arc<Mutex<Vec<u64>>>,
    max_opset: u64,
}

impl nxrt_ep_api::ExecutionProvider for ReluVersionProvider {
    fn name(&self) -> &str {
        "relu-version-test"
    }
    fn device_type(&self) -> nxrt_ir::DeviceType {
        self.cpu.device_type()
    }
    fn device_id(&self) -> nxrt_ir::DeviceId {
        self.cpu.device_id()
    }
    fn initialize(&mut self, _: &nxrt_ep_api::EpConfig) -> nxrt_ep_api::Result<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }
    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[nxrt_ir::Shape],
        dtypes: &[DataType],
        layouts: &[nxrt_ir::TensorLayout],
    ) -> nxrt_ep_api::KernelMatch {
        if node.op_type == "Relu" {
            if layouts != [TensorLayout::contiguous()] {
                return nxrt_ep_api::KernelMatch::unsupported(
                    "test provider needs one contiguous Relu input layout",
                );
            }
            self.seen.lock().unwrap().push(opset);
            if opset > self.max_opset {
                return nxrt_ep_api::KernelMatch::unsupported(
                    "test provider only implements Relu through opset 28; select a provider supporting 29",
                );
            }
        }
        self.cpu.supports_op(node, opset, shapes, dtypes, layouts)
    }
    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::Kernel>> {
        if node.op_type == "Relu" {
            self.compiled.lock().unwrap().push(opset);
        }
        self.cpu.get_kernel(node, shapes, opset)
    }
    fn allocate(
        &self,
        size: usize,
        alignment: usize,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::DeviceBuffer> {
        self.cpu.allocate(size, alignment)
    }
    fn deallocate(&self, buffer: nxrt_ep_api::DeviceBuffer) -> nxrt_ep_api::Result<()> {
        self.cpu.deallocate(buffer)
    }
    fn copy(
        &self,
        source: &nxrt_ep_api::DeviceBuffer,
        target: &mut nxrt_ep_api::DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.cpu.copy(source, target, size)
    }
    fn copy_async(
        &self,
        source: &nxrt_ep_api::DeviceBuffer,
        target: &mut nxrt_ep_api::DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::Fence> {
        self.cpu.copy_async(source, target, size)
    }
    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.cpu.sync()
    }
}

fn softmax_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 2, 3]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2, 3]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]));
    graph
}

#[test]
fn strict_conversion_runs_before_native_fusion_and_preserves_softmax_semantics() {
    let graph = softmax_graph();
    let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
    let mut baseline = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .option("optimization", "none")
        .build()
        .unwrap();
    let mut converted = InferenceSession::builder()
        .model_graph(graph, weights)
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(converted.graph().opset_import(""), Some(29));
    let tensor = Tensor::from_f32(&[1, 2, 3], &[0.5, -1.0, 2.0, -0.5, 1.5, 0.25]).unwrap();
    let reference = baseline.run(&[("x", &tensor)]).unwrap();
    let actual = converted.run(&[("x", &tensor)]).unwrap();
    assert_eq!(actual.len(), 1);
    assert_eq!(actual[0].shape, reference[0].shape);
    for (actual, reference) in actual[0].to_vec_f32().iter().zip(reference[0].to_vec_f32()) {
        assert!(
            (actual - reference).abs() <= 1e-6,
            "{actual} != {reference}"
        );
    }
    assert!((actual[0].to_vec_f32().iter().sum::<f32>() - 1.0).abs() <= 1e-6);
}

#[test]
fn strict_softmax_conversion_preserves_empty_static_and_dynamic_shapes() {
    for symbolic in [false, true] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 12);
        let mut shape = static_shape([2, 3, 0, 4, 5]);
        if symbolic {
            shape[2] = Dim::Symbolic(graph.intern_symbol("extent"));
        }
        let x = graph.create_named_value("x", DataType::Float32, shape.clone());
        let y = graph.create_named_value("y", DataType::Float32, shape);
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]);
        node.attributes.insert("axis".into(), Attribute::Int(3));
        graph.insert_node(node);
        let weights = Arc::new(nxrt_loader::WeightStore::new());
        let mut baseline = InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .option("optimization", "none")
            .build()
            .unwrap();
        let mut converted = InferenceSession::builder()
            .model_graph(graph, weights)
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(converted.graph().opset_import(""), Some(29));
        let extents: &[usize] = if symbolic { &[0, 1, 0] } else { &[0] };
        for &extent in extents {
            let shape = [2, 3, extent, 4, 5];
            let data = (0..shape.iter().product())
                .map(|i| (i % 20) as f32 * 0.1)
                .collect::<Vec<_>>();
            let input = Tensor::from_f32(&shape, &data).unwrap();
            let expected = baseline.run(&[("x", &input)]).unwrap();
            let actual = converted.run(&[("x", &input)]).unwrap();
            assert_eq!(actual[0].shape, shape);
            assert_eq!(actual[0].shape, expected[0].shape);
            for (actual, expected) in actual[0].to_vec_f32().iter().zip(expected[0].to_vec_f32()) {
                assert!((actual - expected).abs() <= 1e-6, "{actual} != {expected}");
            }
        }
    }
}

#[test]
fn strict_unknown_node_reports_scope_and_invalid_policy_is_explicit() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "FutureOp", vec![Some(x)], vec![y]);
    node.name = "future".into();
    graph.insert_node(node);
    let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
    let error = match InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .option("opset_conversion", "strict")
        .build()
    {
        Err(error) => error,
        Ok(_) => panic!("strict conversion must reject an unknown standard operator"),
    };
    assert!(
        matches!(error, SessionError::OpsetConversion { diagnostics } if diagnostics.contains("model/future") && diagnostics.contains("FutureOp"))
    );
    assert!(matches!(
        InferenceSession::builder().model_graph(graph, weights).option("opset_conversion", "invalid").build(),
        Err(SessionError::InvalidOption { key, .. }) if key == "opset_conversion"
    ));
}

#[test]
fn hamming_window_conversion_keeps_legacy_coefficients_bit_exact() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    let x = graph.create_named_value("x", DataType::Int64, static_shape([]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([8]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "HammingWindow",
        vec![Some(x)],
        vec![y],
    ));
    let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
    let mut baseline = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .option("optimization", "none")
        .build()
        .unwrap();
    let mut converted = InferenceSession::builder()
        .model_graph(graph, weights)
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(converted.graph().opset_import(""), Some(29));
    let node = converted
        .graph()
        .nodes()
        .values()
        .find(|node| node.op_type == "HammingWindow")
        .unwrap();
    assert_eq!(
        node.attr("alpha").and_then(Attribute::as_float),
        Some((25.0f64 / 46.0) as f32)
    );
    let input = Tensor::from_raw(DataType::Int64, vec![], &8i64.to_le_bytes()).unwrap();
    let old = baseline.run(&[("x", &input)]).unwrap();
    let new = converted.run(&[("x", &input)]).unwrap();
    assert_eq!(old[0].to_vec_f32(), new[0].to_vec_f32());
}

#[test]
fn auto_retains_fp16_group_norm_when_rewrite_is_not_claimed() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    let x = graph.create_named_value("x", DataType::Float16, static_shape([1, 4, 3]));
    let scale = graph.create_named_value("scale", DataType::Float16, static_shape([2]));
    let bias = graph.create_named_value("bias", DataType::Float16, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float16, static_shape([1, 4, 3]));
    for value in [x, scale, bias] {
        graph.add_input(value);
    }

    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "GroupNormalization",
        vec![Some(x), Some(scale), Some(bias)],
        vec![y],
    );
    node.attributes
        .insert("num_groups".into(), Attribute::Int(2));
    graph.insert_node(node);
    let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
    let auto = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .build()
        .unwrap();
    assert_eq!(auto.graph().opset_import(""), Some(18));
    let strict = match InferenceSession::builder()
        .model_graph(graph, weights)
        .option("opset_conversion", "strict")
        .build()
    {
        Err(error) => error,
        Ok(_) => {
            panic!("strict conversion must report the unsupported rewritten GroupNormalization")
        }
    };
    assert!(
        matches!(strict, SessionError::OpsetConversion { diagnostics } if diagnostics.contains("GroupNormalization") && diagnostics.contains("stash_type=10"))
    );
}

fn relu_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]);
    node.name = "relu".into();
    graph.insert_node(node);
    graph
}

#[test]
fn compatible_opset_bumps_keep_layout_sensitive_primary() {
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
    let compiled = Arc::new(Mutex::new(Vec::new()));
    let primary = Arc::new(ReluVersionProvider {
        cpu: cpu.clone(),
        seen: Default::default(),
        compiled: compiled.clone(),
        max_opset: 29,
    });
    for policy in ["auto", "strict"] {
        compiled.lock().unwrap().clear();
        let mut session = InferenceSession::builder()
            .model_graph(relu_graph(), Arc::new(nxrt_loader::WeightStore::new()))
            .execution_providers(
                nxrt_session::ExecutionProviderOrder::new(primary.clone()).then(cpu.clone()),
            )
            .option("opset_conversion", policy)
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import(""), Some(29));
        let input = Tensor::from_f32(&[2], &[-1.0, 2.0]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            &[0.0, 2.0]
        );
        assert!(
            compiled.lock().unwrap().contains(&29),
            "{policy}: primary did not compile Relu at opset 29"
        );
    }
}

#[test]
fn compatible_opset_bumps_check_primary_and_additional_provider_claims() {
    let graph = relu_graph();
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let primary = Arc::new(ReluVersionProvider {
        cpu: cpu.clone(),
        seen: seen.clone(),
        compiled: Default::default(),
        max_opset: 28,
    });
    let auto = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_provider(primary.clone())
        .build()
        .unwrap();
    assert_eq!(auto.graph().opset_import(""), Some(11));
    assert!(seen.lock().unwrap().contains(&29));
    seen.lock().unwrap().clear();
    let strict = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_provider(primary.clone())
        .option("opset_conversion", "strict")
        .build();
    assert!(
        matches!(strict, Err(SessionError::OpsetConversion { diagnostics }) if diagnostics.contains("relu") && diagnostics.contains("opset 29") && diagnostics.contains("through opset 28"))
    );
    let order = nxrt_session::ExecutionProviderOrder::new(primary).then(cpu);
    let auto = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_providers(order.clone())
        .build()
        .unwrap();
    assert_eq!(auto.graph().opset_import(""), Some(11));
    seen.lock().unwrap().clear();
    let mut ordered = InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(order)
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(ordered.graph().opset_import(""), Some(29));
    let queries = seen.lock().unwrap().clone();
    assert!(queries.contains(&29));
    assert!(
        queries.contains(&11),
        "baseline primary claim must be queried before reporting provider movement"
    );
    let input = Tensor::from_f32(&[2], &[-1.0, 2.0]).unwrap();
    assert_eq!(
        ordered.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        &[0.0, 2.0]
    );
}

#[test]
fn configured_cpu_fallback_participates_in_opset_checks() {
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
    let limited = |max_opset| {
        Arc::new(ReluVersionProvider {
            cpu: cpu.clone(),
            seen: Default::default(),
            compiled: Default::default(),
            max_opset,
        })
    };
    for (additional_limit, policy, want_opset) in
        [(0, "strict", 29), (0, "auto", 29), (28, "auto", 11)]
    {
        let order =
            nxrt_session::ExecutionProviderOrder::new(limited(0)).then(limited(additional_limit));
        let mut session = InferenceSession::builder()
            .model_graph(relu_graph(), Arc::new(nxrt_loader::WeightStore::new()))
            .execution_providers(order)
            .cpu_fallback_provider(cpu.clone())
            .option("opset_conversion", policy)
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import(""), Some(want_opset));
        let x = Tensor::from_f32(&[2], &[-1.0, 2.0]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            &[0.0, 2.0]
        );
    }
}

#[test]
fn strict_conversion_checks_if_bodies_but_does_not_require_an_if_kernel() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(condition);
    graph.add_input(x);
    graph.add_output(y);
    let choose = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![y]));
    for (attribute, op) in [("then_branch", "Relu"), ("else_branch", "Neg")] {
        let mut branch = Graph::new();
        let captured = branch.create_named_value("x", DataType::Float32, static_shape([2]));
        let out = branch.create_named_value("out", DataType::Float32, static_shape([2]));
        branch.add_output(out);
        branch.insert_node(Node::new(NodeId(0), op, vec![Some(captured)], vec![out]));
        graph.set_subgraph(choose, attribute, branch);
    }

    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let mut session = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(session.graph().opset_import(""), Some(29));
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let x = Tensor::from_f32(&[2], &[-1.0, 2.0]).unwrap();
    assert_eq!(
        session
            .run(&[("condition", &condition), ("x", &x)])
            .unwrap()[0]
            .to_vec_f32(),
        &[0.0, 2.0]
    );

    let limited = InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_provider(Arc::new(ReluVersionProvider {
            cpu: Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
            seen: Default::default(),
            compiled: Default::default(),
            max_opset: 28,
        }))
        .option("opset_conversion", "strict")
        .build();
    assert!(matches!(
        limited, Err(SessionError::OpsetConversion { diagnostics })
            if diagnostics.contains("attribute then_branch") && diagnostics.contains("Relu opset 29")
    ));
}
