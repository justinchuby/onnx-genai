use onnx_runtime_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, RUNTIME_DOMAIN, static_shape,
};
use onnx_runtime_memory_api::{DeviceKey, Tier};
use onnx_runtime_memory_governor::{
    HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};
use onnx_runtime_session::{InferenceSession, Tensor};
use std::sync::Arc;
fn bytes(t: usize) -> u64 {
    if t == 0 {
        0
    } else {
        let routes = 2 * t;
        // Contiguous inner rows (including padded outer strides) need no
        // activation snapshot. Each route uses an index and a permutation slot
        // for decoded-block reuse.
        let staging = (2 * routes * size_of::<f32>()).next_multiple_of(align_of::<usize>());
        (staging + 2 * routes * size_of::<usize>()) as u64
    }
}
fn model(int32: bool, echo: bool, transposed: bool) -> Vec<u8> {
    let mut g = Graph::new();
    g.opset_imports.insert(RUNTIME_DOMAIN.into(), 1);
    if transposed {
        g.opset_imports.insert(String::new(), 29);
    }
    let t = Dim::Symbolic(g.create_symbol(Some("tokens".into())));
    let x_shape = if transposed {
        vec![Dim::Static(64), t]
    } else {
        vec![t, Dim::Static(64)]
    };
    let x = g.create_named_value("x", DataType::Float32, x_shape);
    let w = g.create_named_value("weights", DataType::Uint8, static_shape([216]));
    let r = g.create_named_value(
        "routes",
        if int32 {
            DataType::Int32
        } else {
            DataType::Int64
        },
        vec![t, Dim::Static(2)],
    );
    for v in [x, w, r] {
        g.add_input(v);
    }
    let activation = if transposed {
        let activation =
            g.create_named_value("transposed_x", DataType::Float32, vec![t, Dim::Static(64)]);
        let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(x)], vec![activation]);
        transpose
            .attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0]));
        g.insert_node(transpose);
        activation
    } else {
        x
    };
    let y = g.create_named_value(
        "y",
        DataType::Float32,
        vec![t, Dim::Static(2), Dim::Static(2)],
    );
    g.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        onnx_runtime_ir::quantized_grouped::PACKED_OP,
        vec![Some(activation), Some(w), Some(r)],
        vec![y],
    );
    node.domain = RUNTIME_DOMAIN.into();
    node.attributes
        .insert("format".into(), Attribute::String("gguf:q4_0".into()));
    node.attributes
        .insert("shape".into(), Attribute::Ints(vec![3, 2, 64]));
    g.insert_node(node);
    if echo {
        g.add_output(x);
    }
    onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&g)).unwrap()
}

fn setup(
    budget: u64,
    int32: bool,
    echo: bool,
) -> (
    InferenceSession,
    Arc<LedgerGovernor>,
    HostWorkspacePool,
    ProcessMemoryManager,
) {
    setup_with_transpose(budget, int32, echo, false)
}
fn setup_with_transpose(
    budget: u64,
    int32: bool,
    echo: bool,
    transposed: bool,
) -> (
    InferenceSession,
    Arc<LedgerGovernor>,
    HostWorkspacePool,
    ProcessMemoryManager,
) {
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        budget,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let cpu =
        onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let session = InferenceSession::builder()
        .model_bytes(&model(int32, echo, transposed))
        .execution_provider(Arc::new(cpu))
        .build()
        .unwrap();
    (session, books, pool, manager)
}
fn banks(t: usize, int32: bool) -> [Tensor; 2] {
    let routes = (0..2 * t).map(|i| (i % 3) as i64).collect::<Vec<_>>();
    let routes = if int32 {
        Tensor::from_raw(
            DataType::Int32,
            vec![t, 2],
            &routes
                .iter()
                .flat_map(|&v| (v as i32).to_ne_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap()
    } else {
        Tensor::from_i64(&[t, 2], &routes).unwrap()
    };
    let mut codes = Vec::new();
    for _ in 0..12 {
        codes.extend_from_slice(&[0, 0x3c]);
        codes.extend_from_slice(&[0x99; 16]);
    }
    [
        Tensor::from_raw(DataType::Uint8, vec![216], &codes).unwrap(),
        routes,
    ]
}

fn check(output: &Tensor, t: usize) {
    assert_eq!(output.shape, [t, 2, 2]);
    assert_eq!(
        output.as_bytes(),
        vec![16f32.to_ne_bytes(); 4 * t]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
    );
}
#[test]
fn live_budget_is_exact_and_dynamic_requests_reuse_one_retained_peak() {
    for int32 in [false, true] {
        for budget in [bytes(3) - 1, bytes(3)] {
            let (mut session, books, pool, manager) = setup(budget, int32, false);
            let mut identity = None;
            for (iteration, t) in [3, 1, 0, 3].into_iter().enumerate() {
                let x = Tensor::from_f32(&[t, 64], &vec![0.25; t * 64]).unwrap();
                let b = banks(t, int32);
                let inputs = [("x", &x), ("weights", &b[0]), ("routes", &b[1])];
                if budget < bytes(3) {
                    assert!(
                        session
                            .prepare_with_device_bindings(&inputs, &mut [])
                            .unwrap()
                            .require_complete()
                            .is_err()
                    );
                    assert!(session.run(&inputs).is_err());
                    assert_eq!(books.used(Tier::Host), 0);
                    assert!(manager.snapshot().unwrap().allocations.is_empty());
                    break;
                }
                let report = session
                    .prepare_with_device_bindings(&inputs, &mut [])
                    .unwrap();
                if t == 0 {
                    assert_eq!(
                        report.require_complete().unwrap().step().capacity.minimum(),
                        0
                    );
                } else {
                    assert!(report.require_complete().is_err());
                }
                for _ in 0..2 {
                    let outputs = session.run(&inputs).unwrap();
                    check(&outputs[0], t);
                    let snapshot = manager.snapshot().unwrap();
                    if t == 0 {
                        assert!(snapshot.allocations.is_empty());
                        assert_eq!(books.used(Tier::Host), 0);
                    } else {
                        assert_eq!(snapshot.allocations.len(), 1);
                        assert_eq!(
                            snapshot.allocations[0].identity,
                            *identity.get_or_insert(snapshot.allocations[0].identity)
                        );
                        assert_eq!(books.used(Tier::Host), bytes(3));
                    }
                }
                if iteration == 1 {
                    pool.trim_idle(u64::MAX).unwrap();
                    identity = None;
                    assert_eq!(books.used(Tier::Host), 0);
                }
            }
            drop(session);
            pool.trim_idle(u64::MAX).unwrap();
            assert_eq!(manager.process_used(Tier::Host), 0);
        }
    }
}
#[test]
fn fixed_outer_strides_reach_packed_without_full_activation_snapshot() {
    let t = 3;
    let (mut session, books, pool, manager) = setup(bytes(t), false, true);
    let b = banks(t, false);
    let mut binding = session
        .allocate_device_binding_fixed_strides(
            "x",
            "x",
            DataType::Float32,
            vec![t, 128],
            vec![t, 64],
        )
        .unwrap();
    let mut physical = vec![123f32; t * 128];
    for row in 0..t {
        physical[row * 128..row * 128 + 64].fill(0.25);
    }
    binding
        .write_bytes(
            0,
            &physical
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let inputs = [("weights", &b[0]), ("routes", &b[1])];
    let report = session
        .prepare_with_device_bindings(&inputs, std::slice::from_mut(&mut binding))
        .unwrap();
    assert!(report.require_complete().is_err());
    let mut identity = None;
    for tokens in [3, 1, 3] {
        binding.set_logical_shape(vec![tokens, 64]).unwrap();
        // Preparation validates physical symbolic capacity even at a smaller
        // logical prefix; live dispatch admits the actual row workspace.
        let report = session
            .prepare_with_device_bindings(&inputs, std::slice::from_mut(&mut binding))
            .unwrap();
        assert!(report.require_complete().is_err());
        let current = banks(tokens, false);
        let current = [("weights", &current[0]), ("routes", &current[1])];
        let output = session
            .run_with_device_bindings(&current, std::slice::from_mut(&mut binding))
            .unwrap();
        check(output[0].as_ref().unwrap(), tokens);
        let snapshot = manager.snapshot().unwrap();
        assert_eq!(snapshot.allocations.len(), 1);
        assert_eq!(
            snapshot.allocations[0].identity,
            *identity.get_or_insert(snapshot.allocations[0].identity)
        );
        assert_eq!(books.used(Tier::Host), bytes(t));
    }
    drop(binding);
    drop(session);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn binding_capacity_validation_rejects_wrong_static_prefix_and_shared_symbol_conflicts() {
    let (mut session, books, pool, manager) = setup(bytes(3), false, true);
    let b = banks(3, false);
    let inputs = [("weights", &b[0]), ("routes", &b[1])];
    let mut bad = session
        .allocate_device_binding_fixed_strides(
            "x",
            "x",
            DataType::Float32,
            vec![3, 128],
            vec![3, 63],
        )
        .unwrap();
    let text = session
        .prepare_with_device_bindings(&inputs, std::slice::from_mut(&mut bad))
        .unwrap_err()
        .to_string();
    assert!(
        text.contains("axis 1") && text.contains("logical extent 64"),
        "{text}"
    );
    assert!(
        session
            .allocate_device_binding_fixed_strides(
                "x",
                "x",
                DataType::Float32,
                vec![3, 63],
                vec![3, 64]
            )
            .is_err()
    );
    let mut binding = session
        .allocate_device_binding_fixed_strides(
            "x",
            "x",
            DataType::Float32,
            vec![3, 128],
            vec![3, 64],
        )
        .unwrap();
    let current = banks(2, false);
    let current = [("weights", &current[0]), ("routes", &current[1])];
    assert!(matches!(
        session.prepare_with_device_bindings(&current, std::slice::from_mut(&mut binding)),
        Err(onnx_runtime_session::SessionError::SymbolConflict { .. })
    ));
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
    drop(session);
    pool.trim_idle(u64::MAX).unwrap();
}
#[test]
fn ordinary_logical_prefix_binding_uses_the_same_static_capacity_rule() {
    let (mut session, books, pool, manager) = setup(bytes(3), false, true);
    let b = banks(3, false);
    let inputs = [("weights", &b[0]), ("routes", &b[1])];
    let mut binding = session
        .allocate_device_binding("x", Some("x"), DataType::Float32, vec![3, 128], vec![3, 64])
        .unwrap();
    assert!(binding.exposes_logical_input_shape());
    binding
        .write_bytes(
            0,
            &vec![0.25f32.to_ne_bytes(); 192]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let report = session
        .prepare_with_device_bindings(&inputs, std::slice::from_mut(&mut binding))
        .unwrap();
    assert!(report.require_complete().is_err());
    let output = session
        .run_with_device_bindings(&inputs, std::slice::from_mut(&mut binding))
        .unwrap();
    check(output[0].as_ref().unwrap(), 3);
    assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
    drop(binding);
    drop(session);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn transposed_snapshot_rows_receive_minimum_partial_or_preferred_operation_capacity() {
    let (tokens, depth) = (3, 64);
    let minimum = (4 * tokens * 4 + depth * 4 + 2 * tokens * size_of::<usize>()) as u64;
    let capacity = |rows: usize| {
        (4 * tokens * 4 + rows * depth * 4 + (2 * tokens + 2 * rows) * size_of::<usize>()) as u64
    };
    for budget in [minimum, capacity(2), capacity(3)] {
        let (mut session, books, pool, manager) = setup_with_transpose(budget, false, false, true);
        let values = (0..depth * tokens)
            .map(|i| (i % tokens + 1) as f32 * 0.125)
            .collect::<Vec<_>>();
        let x = Tensor::from_f32(&[depth, tokens], &values).unwrap();
        let expected = (0..tokens)
            .flat_map(|token| [8. * (token + 1) as f32; 4])
            .flat_map(f32::to_ne_bytes)
            .collect::<Vec<_>>();
        let b = banks(tokens, false);
        let inputs = [("x", &x), ("weights", &b[0]), ("routes", &b[1])];
        let mut identity = None;
        for _ in 0..8 {
            let output = session.run(&inputs).unwrap();
            assert_eq!(output[0].shape, [tokens, 2, 2]);
            assert_eq!(output[0].as_bytes(), expected);
            assert_eq!(books.used(Tier::Host), budget);
            assert_eq!(manager.process_used(Tier::Host), budget);
            let snapshot = manager.snapshot().unwrap();
            assert_eq!(
                snapshot.allocations.len(),
                1,
                "one operation owner, without a dense activation snapshot allocation"
            );
            assert_eq!(
                snapshot.allocations[0].identity,
                *identity.get_or_insert(snapshot.allocations[0].identity),
                "warm native dispatch reuses the same funded owner"
            );
            assert_eq!(
                snapshot.allocations[0].role,
                onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: true }
            );
        }
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}
