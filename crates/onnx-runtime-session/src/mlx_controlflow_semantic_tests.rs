//! Actual whole-graph MLX control flow. Node-state inventory is tested here;
//! explicit-input A/B/A replay is not a full workflow/KV snapshot or rewind.
use super::*;
use onnx_runtime_ir::{DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
use std::sync::Arc;

fn plugin() -> Arc<PluginExecutionProvider> {
    let library = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .expect("set NXRT_MLX_PLUGIN_PATH to the production MLX semantic/control-flow plugin");
    let cpu = Arc::new(
        onnx_runtime_ep_cpu::CpuExecutionProvider::with_resources_and_backend(
            Default::default(),
            onnx_runtime_ep_cpu::CpuBackend::Generic,
        ),
    );
    Arc::new(
        PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                library.into(),
                None,
                "mlx",
                "mlx",
                Default::default(),
                crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            cpu,
        )
        .unwrap(),
    )
}
fn session(graph: Graph, ep: Arc<PluginExecutionProvider>) -> InferenceSession {
    let session = InferenceSession::builder()
        .model_graph(graph, Arc::new(onnx_runtime_loader::WeightStore::new()))
        .execution_provider(ep)
        .option("optimization", "none")
        .build()
        .unwrap();
    assert_eq!(
        session.graph().nodes.len(),
        1,
        "whole source control-flow graph must be claimed, not split into CPU branches"
    );
    assert!(
        session
            .graph()
            .nodes
            .values()
            .all(crate::plugin_provider::is_plugin_fused_node)
    );
    session
}
fn stateless_inventory(session: &mut InferenceSession) {
    let mut visits = 0;
    session
        .visit_initial_node_execution_states(|_, _| {
            visits += 1;
            Ok(())
        })
        .unwrap();
    session
        .visit_node_execution_states(|_, _| {
            visits += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(
        visits, 0,
        "the complete actual plan is stateless; no portable mutable codec is fabricated"
    );
}
fn condition(value: bool) -> Tensor {
    Tensor::from_raw(DataType::Bool, vec![], &[u8::from(value)]).unwrap()
}
fn if_graph(random_else: bool) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let cond = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_input(cond);
    graph.add_input(x);
    graph.add_output(y);
    let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![y]));
    for (name, then) in [("then_branch", true), ("else_branch", false)] {
        let mut body = Graph::new();
        // No formal branch inputs: x is a genuine outer lexical capture.
        let captured = body.create_named_value("x", DataType::Float32, static_shape([4]));
        let output = body.create_named_value("branch_output", DataType::Float32, static_shape([4]));
        if then {
            let bias = body.create_named_value("bias", DataType::Float32, static_shape([]));
            body.initializers.insert(
                bias,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    vec![],
                    3_f32.to_le_bytes().to_vec(),
                ))),
            );
            body.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(captured), Some(bias)],
                vec![output],
            ));
        } else {
            body.insert_node(Node::new(
                NodeId(0),
                if random_else {
                    "RandomUniformLike"
                } else {
                    "Neg"
                },
                vec![Some(captured)],
                vec![output],
            ));
        }
        body.add_output(output);
        graph.subgraphs.insert((owner, name.into()), body);
    }
    graph
}
fn loop_graph(random_body: bool) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let trip = graph.create_named_value("trip", DataType::Int64, static_shape([]));
    let cond = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_input(trip);
    graph.add_input(cond);
    graph.add_input(x);
    graph.add_output(y);
    let owner = graph.insert_node(Node::new(
        NodeId(0),
        "Loop",
        vec![Some(trip), Some(cond), Some(x)],
        vec![y],
    ));
    let mut body = Graph::new();
    let iteration = body.create_named_value("iteration", DataType::Int64, static_shape([]));
    let cond_in = body.create_named_value("cond_in", DataType::Bool, static_shape([]));
    // The formal carried argument shadows the outer graph's lexical `x`.
    // Every iteration must read the current formal value, not freeze/reuse
    // the original outer capture when compiled specializations are replayed.
    let carried = body.create_named_value("x", DataType::Float32, static_shape([4]));
    body.add_input(iteration);
    body.add_input(cond_in);
    body.add_input(carried);
    let cond_out = body.create_named_value("cond_out", DataType::Bool, static_shape([]));
    body.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(cond_in)],
        vec![cond_out],
    ));
    let output = body.create_named_value("carried_out", DataType::Float32, static_shape([4]));
    if random_body {
        body.insert_node(Node::new(
            NodeId(0),
            "RandomUniformLike",
            vec![Some(carried)],
            vec![output],
        ));
    } else {
        let delta = body.create_named_value("delta", DataType::Float32, static_shape([]));
        body.initializers.insert(
            delta,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![],
                2_f32.to_le_bytes().to_vec(),
            ))),
        );
        body.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(carried), Some(delta)],
            vec![output],
        ));
    }
    body.add_output(cond_out);
    body.add_output(output);
    graph.subgraphs.insert((owner, "body".into()), body);
    graph
}
fn run_if(session: &mut InferenceSession, selected: bool, values: [f32; 4]) -> Vec<f32> {
    let cond = condition(selected);
    let x = Tensor::from_f32(&[4], &values).unwrap();
    session.run(&[("condition", &cond), ("x", &x)]).unwrap()[0].to_vec_f32()
}
fn run_loop(
    session: &mut InferenceSession,
    trip: i64,
    selected: bool,
    values: [f32; 4],
) -> Vec<f32> {
    let trip = Tensor::from_i64(&[], &[trip]).unwrap();
    let cond = condition(selected);
    let x = Tensor::from_f32(&[4], &values).unwrap();
    session
        .run(&[("trip", &trip), ("condition", &cond), ("x", &x)])
        .unwrap()[0]
        .to_vec_f32()
}

#[test]
#[ignore = "requires actual MLX/Metal semantic-controlflow plugin; run in its own process"]
fn mlx_if_lexical_capture_uses_current_condition_and_inputs_a_b_a() {
    let ep = plugin();
    let mut session = session(if_graph(false), ep);
    stateless_inventory(&mut session);
    for (selected, values) in [
        (true, [1., -2., 4., 0.5]),
        (false, [8., 3., -1., 2.]),
        (true, [1., -2., 4., 0.5]),
        (true, [-3., 7., 2., 9.]),
    ] {
        let expected: Vec<_> = values
            .iter()
            .map(|&x| if selected { x + 3. } else { -x })
            .collect();
        assert_eq!(run_if(&mut session, selected, values), expected);
        stateless_inventory(&mut session);
    }
}

#[test]
#[ignore = "requires actual MLX/Metal, general compilation and a fresh trace; run in its own process"]
fn mlx_loop_current_carried_values_survive_more_than_sixteen_host_specializations() {
    let trace_path =
        std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").expect("supply a fresh trace path");
    assert!(!std::path::Path::new(&trace_path).exists());
    for key in [
        "ONNXRUNTIME_EP_MLX_NO_COMPILE",
        "ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE",
    ] {
        assert!(
            std::env::var_os(key).is_none_or(|value| value == "0"),
            "{key} must permit the actual compiled-to-eager gate"
        );
    }
    let ep = plugin();
    let mut session = session(loop_graph(false), ep.clone());
    stateless_inventory(&mut session);
    // Twenty distinct trip values exhaust the sixteen-entry host-value cache.
    // Every invocation supplies a different current carried tensor.
    for trip in 0..20_i64 {
        let a = trip as f32 * 0.25;
        let values = [a, -a, 2. * a, -0.5];
        assert_eq!(
            run_loop(&mut session, trip, true, values),
            values.map(|x| x + 2. * trip as f32)
        );
    }
    assert_eq!(
        run_loop(&mut session, 3, false, [11., -7., 2., 8.]),
        [11., -7., 2., 8.]
    );
    assert_eq!(
        run_loop(&mut session, 1, true, [8., 3., -1., 2.]),
        [10., 5., 1., 4.]
    );
    assert_eq!(
        run_loop(&mut session, 3, true, [1., -2., 4., 0.5]),
        [7., 4., 10., 6.5]
    );
    stateless_inventory(&mut session);
    drop(session);
    drop(ep);
    let trace: serde_json::Value =
        serde_json::from_slice(&std::fs::read(trace_path).unwrap()).unwrap();
    let events = trace
        .as_array()
        .or_else(|| {
            trace
                .get("traceEvents")
                .and_then(serde_json::Value::as_array)
        })
        .unwrap();
    let count = |name: &str| events.iter().filter(|event| event["name"] == name).count();
    assert!(
        count("mlx.compute[general]") >= 16,
        "the first sixteen actual host specializations must compile"
    );
    assert!(
        count("mlx.compute[eager]") >= 4,
        "new host values after the bound must use the actual eager path"
    );
    assert!(
        count("mlx.eval") > 0,
        "actual MLX GPU evaluation must occur"
    );
}

#[test]
#[ignore = "requires actual MLX/Metal semantic-controlflow plugin; run in its own process"]
fn mlx_unselected_rng_branch_and_zero_trip_rng_body_refuse_semantic_inventory() {
    let ep = plugin();
    for is_loop in [false, true] {
        let mut session = session(
            if is_loop {
                loop_graph(true)
            } else {
                if_graph(true)
            },
            ep.clone(),
        );
        let values = [1., -2., 4., 0.5];
        if is_loop {
            assert_eq!(run_loop(&mut session, 0, true, values), values);
        } else {
            assert_eq!(run_if(&mut session, true, values), values.map(|x| x + 3.));
        }
        let mut visited = 0;
        let error = session
            .visit_node_execution_states(|_, _| {
                visited += 1;
                Ok(())
            })
            .unwrap_err()
            .to_string();
        assert_eq!(
            visited, 0,
            "incomplete actual-plan inventory must refuse before publishing any codecs"
        );
        assert!(
            error.contains("Random") || error.contains("random"),
            "unselected RNG must remain an actual-plan semantic refusal: {error}"
        );
        assert!(
            session
                .visit_initial_node_execution_states(|_, _| Ok(()))
                .is_err()
        );
    }
}
