use super::*;
use crate::{DeviceBindingOutputs, HostTensorRef};
use onnx_runtime_ir::{Attribute, TensorData, ValueId, WeightRef, static_shape};

const CAPACITY: usize = 8;
const HEADS: usize = 2;
const WIDTH: usize = 64;

fn graph(kernel_sized: bool) -> Graph {
    let mut g = Graph::new();
    g.ir_version = Some(11);
    g.opset_imports.insert(String::new(), 29);
    let rows = Dim::Symbolic(g.intern_symbol("draft"));
    let history = static_shape([1, HEADS, CAPACITY, WIDTH]);
    let update = vec![1.into(), HEADS.into(), rows, WIDTH.into()];
    let q_shape = vec![1.into(), HEADS.into(), rows, WIDTH.into()];
    let mask_shape = vec![1.into(), HEADS.into(), rows, CAPACITY.into()];
    let mut input = |name, dtype, shape| {
        let id = g.create_named_value(name, dtype, shape);
        g.add_input(id);
        id
    };
    let past_k = input("past_k", DataType::Float16, history.clone());
    let past_v = input("past_v", DataType::Float16, history.clone());
    let new_k = input("new_k", DataType::Float16, update.clone());
    let new_v = input("new_v", DataType::Float16, update.clone());
    let positions = input("positions", DataType::Int64, vec![1.into(), rows]);
    let q = input("q", DataType::Float32, q_shape.clone());
    let mask = input("mask", DataType::Bool, mask_shape.clone());
    let axes = g.create_named_value("axes", DataType::Int64, static_shape([2]));
    g.set_initializer(
        axes,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![2],
            [1i64, 3].into_iter().flat_map(i64::to_le_bytes).collect(),
        ))),
    );
    let mut node_id = 0;
    let mut add = |g: &mut Graph, op, inputs: &[ValueId], out, attr| {
        let mut node = Node::new(
            NodeId(node_id),
            op,
            inputs.iter().copied().map(Some).collect(),
            vec![out],
        );
        node_id += 1;
        if let Some((name, value)) = attr {
            node.attributes.insert(name, Attribute::Int(value));
        }
        g.insert_node(node);
    };
    let mut internal = |g: &mut Graph, port, name, dtype, shape: &Vec<Dim>, op| {
        let intermediate = g.create_named_value(format!("{name}_op"), dtype, shape.clone());
        let result = g.create_named_value(name, dtype, shape.clone());
        add(g, op, &[port], intermediate, None);
        add(g, op, &[intermediate], result, None);
        result
    };
    let (new_k, new_v, q, mask) = if kernel_sized {
        (new_k, new_v, q, mask)
    } else {
        (
            internal(
                &mut g,
                new_k,
                "internal_k",
                DataType::Float16,
                &update,
                "Neg",
            ),
            internal(
                &mut g,
                new_v,
                "internal_v",
                DataType::Float16,
                &update,
                "Neg",
            ),
            internal(&mut g, q, "internal_q", DataType::Float32, &q_shape, "Neg"),
            internal(
                &mut g,
                mask,
                "internal_mask",
                DataType::Bool,
                &mask_shape,
                "Not",
            ),
        )
    };
    let view = g.create_named_value(
        "positions_view",
        DataType::Int64,
        vec![1.into(), 1.into(), rows, 1.into()],
    );
    add(&mut g, "Unsqueeze", &[positions, axes], view, None);
    let mut casts = Vec::new();
    for (suffix, past, new) in [("k", past_k, new_k), ("v", past_v, new_v)] {
        let shape = g.create_named_value(
            format!("shape_{suffix}"),
            DataType::Int64,
            static_shape([4]),
        );
        let indices =
            g.create_named_value(format!("indices_{suffix}"), DataType::Int64, update.clone());
        let present = g.create_named_value(
            format!("present_{suffix}"),
            DataType::Float16,
            history.clone(),
        );
        let cast =
            g.create_named_value(format!("cast_{suffix}"), DataType::Float32, history.clone());
        add(
            &mut g,
            "Shape",
            &[if kernel_sized { new } else { new_k }],
            shape,
            None,
        );
        add(&mut g, "Expand", &[view, shape], indices, None);
        add(
            &mut g,
            "ScatterElements",
            &[past, indices, new],
            present,
            Some(("axis".into(), 2)),
        );
        add(&mut g, "Cast", &[present], cast, Some(("to".into(), 1)));
        g.add_output(present);
        casts.push(cast);
    }
    let logits = g.create_named_value("logits", DataType::Float32, q_shape.clone());
    let attention = if kernel_sized {
        logits
    } else {
        g.create_named_value("internal_attention", DataType::Float32, q_shape.clone())
    };
    add(
        &mut g,
        "Attention",
        &[q, casts[0], casts[1], mask],
        attention,
        None,
    );
    if kernel_sized {
        // Unknown output geometry selects Native's kernel-sized allocation protocol.
        g.mark_value_shape_unknown(logits);
    } else {
        let neg = g.create_named_value("negated_attention", DataType::Float32, q_shape);
        add(&mut g, "Neg", &[attention], neg, None);
        add(&mut g, "Neg", &[neg], logits, None);
    }
    g.add_output(logits);
    g
}

fn half_rows(rows: usize, value: impl Fn(usize, usize) -> f32) -> Vec<u8> {
    (0..HEADS * rows * WIDTH)
        .flat_map(|i| {
            half::f16::from_f32(value(i / (rows * WIDTH), (i / WIDTH) % rows)).to_le_bytes()
        })
        .collect()
}

fn input<'a>(dtype: DataType, shape: &'a [usize], bytes: &'a [u8]) -> HostTensorRef<'a> {
    HostTensorRef::new(dtype, shape, bytes).unwrap()
}

const PAIRS: &[(&str, &str)] = &[("past_k", "present_k"), ("past_v", "present_v")];

fn run_with_pairs(
    session: &mut crate::InferenceSession,
    history: &[Vec<u8>; 2],
    base: usize,
    values: &[f32],
    bindings: &mut [DeviceIoBinding],
    pairs: Option<&[(&str, &str)]>,
) -> crate::Result<DeviceBindingOutputs> {
    let hs = [1, HEADS, CAPACITY, WIDTH];
    run_with_loans(
        session,
        history
            .each_ref()
            .map(|bytes| input(DataType::Float16, &hs, bytes)),
        base,
        values,
        bindings,
        pairs,
    )
}

fn run_with_loans(
    session: &mut crate::InferenceSession,
    history: [HostTensorRef<'_>; 2],
    base: usize,
    values: &[f32],
    bindings: &mut [DeviceIoBinding],
    pairs: Option<&[(&str, &str)]>,
) -> crate::Result<DeviceBindingOutputs> {
    let rows = values.len();
    let keys = half_rows(rows, |h, r| h as f32 + values[r]);
    let vals = half_rows(rows, |h, r| (h * 8) as f32 + values[r]);
    let positions = (base..base + rows)
        .flat_map(|p| (p as i64).to_le_bytes())
        .collect::<Vec<_>>();
    let mask = (0..HEADS * rows * CAPACITY)
        .map(|i| {
            let visible = if i / (rows * CAPACITY) == 0 {
                base - 1
            } else {
                base + i / CAPACITY % rows
            };
            u8::from(i % CAPACITY == visible)
        })
        .collect::<Vec<_>>();
    let query = vec![0; HEADS * rows * WIDTH * 4];
    let ts = [1, HEADS, rows, WIDTH];
    let ps = [1, rows];
    let ms = [1, HEADS, rows, CAPACITY];
    let inputs = [
        ("past_k", history[0]),
        ("past_v", history[1]),
        ("new_k", input(DataType::Float16, &ts, &keys)),
        ("new_v", input(DataType::Float16, &ts, &vals)),
        ("positions", input(DataType::Int64, &ps, &positions)),
        ("q", input(DataType::Float32, &ts, &query)),
        ("mask", input(DataType::Bool, &ms, &mask)),
    ];
    if let Some(pairs) = pairs {
        session.run_host_inputs_with_caller_sized_kv_tails_for_test(
            &inputs,
            bindings,
            pairs,
            "positions",
        )
    } else {
        session.run_host_inputs_with_device_bindings(&inputs, bindings)
    }
}

fn run(
    session: &mut crate::InferenceSession,
    history: &[Vec<u8>; 2],
    base: usize,
    values: &[f32],
    bindings: &mut [DeviceIoBinding],
) -> crate::Result<DeviceBindingOutputs> {
    run_with_pairs(session, history, base, values, bindings, None)
}

#[test]
#[ignore = "requires staged test MLX dylib, explicit probe opt-in, fresh trace, and Metal"]
fn mlx_staged_kv_tail_through_native() {
    assert_eq!(
        std::env::var("NXRT_STAGED_KV_TAIL_TEST_PROBE").as_deref(),
        Ok("1")
    );
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
    let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").unwrap();
    // SAFETY: this test loads the same explicitly selected plugin image as the session.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    assert!(unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"nxrt_query_host_kv_tail_v1\0")
            .is_err()
    });
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        64 << 20,
        0,
    )));
    let memory = CpuBufferMemory::governed(&manager, books).unwrap();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(memory)
                .unwrap(),
        )
        .unwrap(),
    );
    let factory = NativeArenaFactory::load(&path).unwrap();
    let domain = cpu.resource_domain().unwrap().clone();
    let funding = domain.funding(DeviceKey::HOST).unwrap();
    let build = |include_step, kernel_sized| {
        let resources = [
            ResourceClass::Weights,
            ResourceClass::SessionWorkspace,
            ResourceClass::StepWorkspace,
        ]
        .into_iter()
        .filter(|class| include_step || *class != ResourceClass::StepWorkspace)
        .map(|class| {
            factory
                .prepare_scope(
                    &funding,
                    class,
                    onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
                )
                .unwrap()
        })
        .collect();
        let plugin = Arc::new(
            crate::PluginExecutionProvider::new(
                path.clone().into(),
                None,
                "mlx_staged_tail_fixture",
                "mlx",
                cpu.clone(),
                Default::default(),
            )
            .unwrap()
            .without_cpu_fallback(),
        );
        let session = crate::InferenceSession::builder()
            .model_graph(graph(kernel_sized), Arc::new(WeightStore::new()))
            .execution_provider(plugin)
            .execution_resources(Arc::new(
                ExecutionResources::new(domain.clone(), resources).unwrap(),
            ))
            .option("optimization", "none")
            .build()
            .unwrap();
        assert_eq!(
            session.graph().nodes.len(),
            1,
            "{:?}",
            session.graph().nodes
        );
        let partition = session.graph().nodes.values().next().unwrap();
        assert_eq!(
            crate::plugin_shape_graph(partition).unwrap().nodes.len(),
            if kernel_sized { 10 } else { 20 }
        );
        assert_eq!(
            crate::plugin_uses_kernel_sized_outputs_for_test(partition),
            Some(kernel_sized)
        );
        for (past, present) in [("past_k", "present_k"), ("past_v", "present_v")] {
            assert_eq!(
                crate::plugin_staged_caller_sized_kv_tail_rows_for_test(
                    partition,
                    past,
                    present,
                    "positions",
                ),
                (!kernel_sized).then_some(2)
            );
            assert_eq!(
                crate::plugin_host_kv_tail_rows(partition, past, present, "positions"),
                kernel_sized.then_some(2)
            );
            assert_eq!(
                crate::plugin_host_kv_tail_rows(partition, past, present, "mask"),
                None
            );
        }
        session
    };
    let bind_outputs = |session: &crate::InferenceSession, rows| {
        ["present_k", "present_v"].map(|name| {
            let shape = vec![1, HEADS, rows, WIDTH];
            let mut out = session
                .allocate_device_output_binding(name, DataType::Float16, shape.clone(), shape)
                .unwrap();
            out.write_bytes(0, &vec![0xa5; HEADS * rows * WIDTH * 2])
                .unwrap();
            out
        })
    };
    let history = [
        half_rows(CAPACITY, |h, r| (h * 8 + r) as f32),
        half_rows(CAPACITY, |h, r| (h * 16 + r) as f32),
    ];
    let host_allocator = crate::HostTensorAllocator::new(cpu.clone()).unwrap();
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
    let make_retained = || {
        history.each_ref().map(|bytes| {
            let source =
                Tensor::from_raw(DataType::Float16, vec![1, HEADS, CAPACITY, WIDTH], bytes)
                    .unwrap();
            host_allocator
                .prepare_retained_host_cache(source, page)
                .unwrap()
        })
    };
    let retained_history = make_retained();
    let exact = std::env::var("NXRT_STAGED_KV_TAIL_EXACT_METAL_PROBE");
    if matches!(exact.as_deref(), Ok("1" | "fail" | "lost")) {
        let mut session = build(true, false);
        let mut buffers = Vec::from(bind_outputs(&session, 2));
        let shape = vec![1, HEADS, 2, WIDTH];
        let mut logits = session
            .allocate_device_output_binding("logits", DataType::Float32, shape.clone(), shape)
            .unwrap();
        logits
            .write_bytes(0, &vec![0xa5; HEADS * 2 * WIDTH * 4])
            .unwrap();
        buffers.push(logits);
        let assert_sentinels = |outputs: &mut [DeviceIoBinding]| {
            for (out, element_bytes) in outputs.iter_mut().zip([2, 2, 4]) {
                assert_eq!(
                    out.read_bytes().unwrap(),
                    vec![0xa5; HEADS * 2 * WIDTH * element_bytes]
                );
            }
        };
        let err = run_with_pairs(
            &mut session,
            &history,
            2,
            &[3., 5.],
            &mut buffers,
            Some(PAIRS),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("requires original retained input"),
            "{err}"
        );
        assert_sentinels(&mut buffers);
        let loans = retained_history
            .each_ref()
            .map(|tensor| HostTensorRef::from_tensor(tensor).unwrap());
        let result = run_with_loans(&mut session, loans, 2, &[3., 5.], &mut buffers, Some(PAIRS));
        if exact.as_deref() == Ok("1") {
            let result = result.unwrap();
            assert!(result.iter().all(Option::is_none));
            assert_eq!(
                buffers[0].read_bytes().unwrap(),
                half_rows(2, |h, r| h as f32 + [3., 5.][r])
            );
            assert_eq!(
                buffers[1].read_bytes().unwrap(),
                half_rows(2, |h, r| (h * 8) as f32 + [3., 5.][r])
            );
        } else {
            let error = result.unwrap_err();
            let lost = exact.as_deref() == Ok("lost");
            let expected = if lost {
                "injected lost exact retained-tail receipt after Metal commit"
            } else {
                "injected exact retained-tail failure after Metal commit"
            };
            assert!(error.to_string().contains(expected), "{error}");
            assert_sentinels(&mut buffers);
            if lost {
                for (tensor, loan) in retained_history.iter().zip(loans) {
                    let error = tensor.try_as_host_bytes().unwrap_err().to_string();
                    assert!(error.contains("quarantined"), "{error}");
                    assert!(!loan.has_live_retained_backing());
                    assert!(loan.try_as_bytes().is_err());
                }
                let fresh = make_retained();
                let loans = fresh
                    .each_ref()
                    .map(|tensor| HostTensorRef::from_tensor(tensor).unwrap());
                let error =
                    run_with_loans(&mut session, loans, 2, &[3., 5.], &mut buffers, Some(PAIRS))
                        .unwrap_err();
                assert!(
                    error.to_string().contains("compiled state is quarantined"),
                    "{error}"
                );
                assert!(loans.iter().all(HostTensorRef::has_live_retained_backing));
                assert_sentinels(&mut buffers);
            } else {
                for (tensor, expected) in retained_history.iter().zip(&history) {
                    assert_eq!(tensor.try_as_host_bytes().unwrap(), expected);
                }
            }
        }
        drop(session);
        let events: Vec<serde_json::Value> =
            serde_json::from_slice(&std::fs::read(&trace).unwrap()).unwrap();
        let count = |name| events.iter().filter(|e| e["name"] == name).count();
        assert_eq!(count("mlx.test_staged_kv_tail_exact_submit"), 1);
        assert_eq!(count("mlx.test_staged_kv_tail_attention"), 1);
        assert_eq!(
            count("mlx.test_staged_kv_tail_publication"),
            usize::from(exact.as_deref() == Ok("1"))
        );
        return;
    }
    for kernel_sized in [true, false] {
        let pairs = (!kernel_sized).then_some(PAIRS);
        let mut session = build(true, kernel_sized);
        let mut buffers = bind_outputs(&session, 2);
        if !kernel_sized {
            let error = run(&mut session, &history, 2, &[3., 5.], &mut buffers).unwrap_err();
            assert!(error.to_string().contains("present_"), "{error}");
            for invalid in [&PAIRS[..1], &[("past_k", "present_v"), PAIRS[1]][..]] {
                run_with_pairs(
                    &mut session,
                    &history,
                    2,
                    &[3., 5.],
                    &mut buffers,
                    Some(invalid),
                )
                .unwrap_err();
                for out in &mut buffers {
                    assert_eq!(out.read_bytes().unwrap(), vec![0xa5; HEADS * 2 * WIDTH * 2]);
                }
            }
            let [compact_k, _] = bind_outputs(&session, 2);
            let [_, full_v] = bind_outputs(&session, CAPACITY);
            let mut mixed = [compact_k, full_v];
            let error = run_with_pairs(
                &mut session,
                &history,
                2,
                &[3., 5.],
                &mut mixed,
                Some(&PAIRS[..1]),
            )
            .unwrap_err();
            assert!(error.to_string().contains("both FP16 K/V"), "{error}");
            for (out, rows) in mixed.iter_mut().zip([2, CAPACITY]) {
                assert_eq!(
                    out.read_bytes().unwrap(),
                    vec![0xa5; HEADS * rows * WIDTH * 2]
                );
            }
            let error = run_with_pairs(
                &mut session,
                &history,
                CAPACITY - 1,
                &[3., 5.],
                &mut buffers,
                pairs,
            )
            .unwrap_err();
            assert!(error.to_string().contains("within capacity"), "{error}");
            for out in &mut buffers {
                assert_eq!(out.read_bytes().unwrap(), vec![0xa5; HEADS * 2 * WIDTH * 2]);
            }
            let shape = vec![1, HEADS, 1, WIDTH];
            let logits = session
                .allocate_device_output_binding("logits", DataType::Float32, shape.clone(), shape)
                .unwrap();
            let mut bad = Vec::from(bind_outputs(&session, 2));
            bad.push(logits);
            let error =
                run_with_pairs(&mut session, &history, 2, &[3., 5.], &mut bad, pairs).unwrap_err();
            assert!(error.to_string().contains("logits"), "{error}");
            for out in &mut bad[..2] {
                assert_eq!(out.read_bytes().unwrap(), vec![0xa5; HEADS * 2 * WIDTH * 2]);
            }
        }
        let staged = if kernel_sized {
            run(&mut session, &history, 2, &[3., 5.], &mut buffers)
        } else {
            let loans = retained_history.each_ref().map(|tensor| {
                let loan = HostTensorRef::from_tensor(tensor).unwrap();
                assert_eq!(loan.as_bytes().as_ptr(), tensor.as_bytes().as_ptr());
                assert!(loan.retained_backing().is_some());
                loan
            });
            run_with_loans(&mut session, loans, 2, &[3., 5.], &mut buffers, pairs)
        }
        .unwrap();
        for (tensor, expected) in retained_history.iter().zip(&history) {
            assert_eq!(tensor.try_as_host_bytes().unwrap(), expected);
        }
        assert!(staged[0].is_none() && staged[1].is_none());
        let tail = buffers.each_mut().map(|b| b.read_bytes().unwrap());
        assert_eq!(tail[0], half_rows(2, |h, r| h as f32 + [3., 5.][r]));
        assert_eq!(tail[1], half_rows(2, |h, r| (h * 8) as f32 + [3., 5.][r]));
        let draft_logits = staged[2].as_ref().unwrap();
        assert_eq!(
            draft_logits.to_vec_f32(),
            [1.0, 1.0, 11.0, 13.0]
                .into_iter()
                .flat_map(|value| std::iter::repeat_n(value, WIDTH))
                .collect::<Vec<_>>()
        );
        let mut dense = bind_outputs(&session, CAPACITY);
        let full = run(&mut session, &history, 2, &[3., 5.], &mut dense).unwrap();
        assert_eq!(
            draft_logits.as_bytes(),
            full[2].as_ref().unwrap().as_bytes()
        );
        let first = run(&mut session, &history, 2, &[3.], &mut []).unwrap();
        for h in 0..HEADS {
            let row = WIDTH * 4;
            assert_eq!(
                &draft_logits.as_bytes()[h * 2 * row..h * 2 * row + row],
                &first[2].as_ref().unwrap().as_bytes()[h * row..(h + 1) * row]
            );
        }
        for accepted in [0, 1] {
            let mut committed = history.clone();
            for state in 0..2 {
                for h in 0..HEADS {
                    let row = WIDTH * 2;
                    let dst = (h * CAPACITY + 2) * row;
                    let src = h * 2 * row;
                    committed[state][dst..dst + accepted * row]
                        .copy_from_slice(&tail[state][src..src + accepted * row]);
                }
            }
            let replay = if accepted == 0 {
                history.clone()
            } else {
                [0, 1].map(|i| first[i].as_ref().unwrap().as_bytes().to_vec())
            };
            assert_eq!(committed, replay);
            let actual = run(&mut session, &committed, 2 + accepted, &[7.], &mut []).unwrap();
            let expected = run(&mut session, &replay, 2 + accepted, &[7.], &mut []).unwrap();
            assert_eq!(
                actual[2].as_ref().unwrap().as_bytes(),
                expected[2].as_ref().unwrap().as_bytes()
            );
        }

        let mut denied = build(false, kernel_sized);
        let mut buffers = bind_outputs(&denied, 2);
        let error =
            run_with_pairs(&mut denied, &history, 2, &[3., 5.], &mut buffers, pairs).unwrap_err();
        assert!(error.to_string().contains("StepWorkspace"), "{error}");
        for out in &mut buffers {
            assert_eq!(out.read_bytes().unwrap(), vec![0xa5; HEADS * 2 * WIDTH * 2]);
        }
        drop(denied);
        drop(session);
        let events: Vec<serde_json::Value> =
            serde_json::from_slice(&std::fs::read(&trace).unwrap()).unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|e| e["name"] == "mlx.test_staged_kv_tail_publication")
                .count(),
            if kernel_sized { 1 } else { 2 },
            "exactly one compact Compute per allocation protocol may publish"
        );
    }
}
