//! Shared host EP contract. A selected plugin must execute the entire graph.
use nxrt_ep_api::ExecutionProvider;
use nxrt_ep_cpu::{CpuBackend, CpuExecutionProvider};
use nxrt_ir::{DataType, Graph, Node, NodeId, static_shape};
use nxrt_session::plugin_interop::{HostPluginPlacement, NativePluginSpec};
use nxrt_session::{InferenceSession, PluginExecutionProvider, Tensor};
use std::sync::Arc;

fn provider(plugin: bool) -> Arc<dyn ExecutionProvider> {
    let cpu = Arc::new(CpuExecutionProvider::with_resources_and_backend(
        Default::default(),
        CpuBackend::Generic,
    ));
    if !plugin {
        return cpu;
    }
    let library = std::env::var_os("NXRT_CONFORMANCE_EP_LIB").expect("set NXRT_CONFORMANCE_EP_LIB");
    let name = std::env::var("NXRT_CONFORMANCE_EP_NAME").expect("set NXRT_CONFORMANCE_EP_NAME");
    let spec = NativePluginSpec::host(
        library.into(),
        None,
        &name,
        &name,
        Default::default(),
        HostPluginPlacement::Exclusive,
    )
    .unwrap();
    Arc::new(PluginExecutionProvider::new(spec, cpu).unwrap())
}

fn exercise(plugin: bool) {
    for op in ["Add", "Mul", "MatMul"] {
        let mut graph = Graph::default();
        graph.set_opset_import(String::new(), 13);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2]));
        let z = graph.create_named_value("z", DataType::Float32, static_shape([2, 2]));
        graph.add_input(x);
        graph.add_input(y);
        graph.add_output(z);
        graph.insert_node(Node::new(NodeId(0), op, vec![Some(x), Some(y)], vec![z]));
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
            .execution_provider(provider(plugin))
            .option("optimization", "none")
            .build()
            .unwrap();
        if plugin {
            assert_eq!(session.graph().nodes().len(), 1);
            assert!(
                session
                    .graph()
                    .nodes()
                    .values()
                    .all(nxrt_ep_api::abi::is_plugin_fused_node),
                "{op} fell back to CPU"
            );
        }
        let b = Tensor::from_f32(&[2, 2], &[2., 1., 0., -1.]).unwrap();
        let mut retained = Vec::new();
        for scale in [1., -2., 1.] {
            let a =
                Tensor::from_f32(&[2, 2], &[scale, 2. * scale, 3. * scale, 4. * scale]).unwrap();
            assert!(session.run(&[("x", &a)]).is_err());
            let out = session.run(&[("x", &a), ("y", &b)]).unwrap();
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].shape, [2, 2]);
            let expected = match op {
                "Add" => [scale + 2., 2. * scale + 1., 3. * scale, 4. * scale - 1.],
                "Mul" => [2. * scale, 2. * scale, 0., -4. * scale],
                "MatMul" => [2. * scale, -scale, 6. * scale, -scale],
                _ => unreachable!(),
            };
            assert_eq!(out[0].to_vec_f32(), expected, "{op}");
            retained.push((out, expected));
        }
        drop(session);
        for (out, expected) in retained {
            assert_eq!(out[0].to_vec_f32(), expected, "{op}");
        }
    }
}

fn suite(plugin: bool) {
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| exercise(plugin));
        }
    });
    exercise(plugin);
}

#[test]
fn builtin_cpu() {
    suite(false);
}

#[test]
#[ignore = "requires an explicitly selected host EP cdylib"]
fn selected_plugin() {
    suite(true);
}
