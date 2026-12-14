use super::*;
use crate::{DeviceBindingOutputs, HostTensorRef};
use onnx_runtime_ir::{Attribute, TensorData, ValueId, WeightRef, static_shape};

const CAPACITY: usize = 8;
const HEADS: usize = 2;
const WIDTH: usize = 64;

fn graph(kernel_sized: bool) -> Graph {
    graph_impl(kernel_sized, None)
}

fn graph_impl(kernel_sized: bool, canonical_keys: Option<bool>) -> Graph {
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
    let mask = canonical_keys
        .is_none()
        .then(|| input("mask", DataType::Bool, mask_shape.clone()));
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
            mask.map(|mask| {
                internal(
                    &mut g,
                    mask,
                    "internal_mask",
                    DataType::Bool,
                    &mask_shape,
                    "Not",
                )
            }),
        )
    };
    let view = g.create_named_value(
        "positions_view",
        DataType::Int64,
        vec![1.into(), 1.into(), rows, 1.into()],
    );
    add(&mut g, "Unsqueeze", &[positions, axes], view, None);
    let mask = mask.unwrap_or_else(|| {
        let shape = [1, 1, 1, CAPACITY];
        let keys = g.create_named_value("key_positions", DataType::Int64, static_shape(shape));
        g.set_initializer(
            keys,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                shape.to_vec(),
                (0..CAPACITY)
                    .flat_map(|i| {
                        let key = if canonical_keys == Some(false) && i == 0 {
                            1
                        } else {
                            i
                        };
                        (key as i64).to_le_bytes()
                    })
                    .collect(),
            ))),
        );
        let mask = g.create_named_value(
            "canonical_mask",
            DataType::Bool,
            vec![1.into(), 1.into(), rows, CAPACITY.into()],
        );
        add(&mut g, "LessOrEqual", &[keys, view], mask, None);
        mask
    });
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

fn token_decoder_graph() -> Graph {
    let mut graph = graph_impl(false, Some(true));
    let named = |name| {
        graph
            .values
            .iter()
            .find_map(|(id, v)| (v.name.as_deref() == Some(name)).then_some(id))
            .unwrap()
    };
    let [query, new_k, new_v, axes, attention] =
        ["q", "new_k", "new_v", "axes", "logits"].map(named);
    let rows = graph.value(query).shape[2];
    graph.set_inputs(
        graph
            .inputs
            .iter()
            .copied()
            .filter(|id| ![query, new_k, new_v].contains(id))
            .collect(),
    );
    graph.set_outputs(
        graph
            .outputs
            .iter()
            .copied()
            .filter(|&id| id != attention)
            .collect(),
    );
    let tokens = graph.create_named_value("input_ids", DataType::Int64, vec![1.into(), rows]);
    graph.add_input(tokens);
    let mut next = graph.nodes.keys().map(|n| n.0).max().unwrap() + 1;
    let mut add = |graph: &mut Graph, name, ins: &[ValueId], out, cast: Option<DataType>| {
        let mut node = Node::new(
            NodeId(next),
            name,
            ins.iter().copied().map(Some).collect(),
            vec![out],
        );
        next += 1;
        if let Some(dtype) = cast {
            node.attributes
                .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
        }
        graph.insert_node(node);
    };
    // Float64 uses the provider's ordinary CPU-stream partition class. This
    // discovers the real boundary without manually marking any node or port.
    let token_float =
        graph.create_named_value("token_float", DataType::Float64, vec![1.into(), rows]);
    let token_view = graph.create_named_value(
        "token_view",
        DataType::Float64,
        vec![1.into(), 1.into(), rows, 1.into()],
    );
    add(
        &mut graph,
        "Cast",
        &[tokens],
        token_float,
        Some(DataType::Float64),
    );
    add(
        &mut graph,
        "Unsqueeze",
        &[token_float, axes],
        token_view,
        None,
    );
    let coefficients = graph.create_named_value(
        "token_coefficients",
        DataType::Float64,
        static_shape([1, HEADS, 1, WIDTH]),
    );
    graph.set_initializer(
        coefficients,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float64,
            vec![1, HEADS, 1, WIDTH],
            (0..HEADS * WIDTH)
                .flat_map(|i| (f64::from(u8::from(i % 3 != 0)) / 64.).to_le_bytes())
                .collect(),
        ))),
    );
    let wide_shape = vec![1.into(), HEADS.into(), rows, WIDTH.into()];
    let token_heads =
        graph.create_named_value("token_heads", DataType::Float64, wide_shape.clone());
    add(
        &mut graph,
        "Mul",
        &[token_view, coefficients],
        token_heads,
        None,
    );
    for (out, dtype) in [
        (query, DataType::Float32),
        (new_k, DataType::Float16),
        (new_v, DataType::Float16),
    ] {
        add(&mut graph, "Cast", &[token_heads], out, Some(dtype));
    }

    let wide_attention = graph.create_named_value("wide_attention", DataType::Float64, wide_shape);
    add(
        &mut graph,
        "Cast",
        &[attention],
        wide_attention,
        Some(DataType::Float64),
    );
    let head_axis = graph.create_named_value("head_axis", DataType::Int64, static_shape([1]));
    graph.set_initializer(
        head_axis,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![1],
            1_i64.to_le_bytes().to_vec(),
        ))),
    );
    let counter = graph.create_named_value("counter", DataType::Int64, static_shape([1]));
    let wide_counter =
        graph.create_named_value("wide_counter", DataType::Float64, static_shape([1]));
    let token_sum = graph.create_named_value("token_sum", DataType::Float64, static_shape([1]));
    let updated = graph.create_named_value("updated_counter", DataType::Float64, static_shape([1]));
    let next_counter = graph.create_named_value("next_counter", DataType::Int64, static_shape([1]));
    graph.add_input(counter);
    add(
        &mut graph,
        "Cast",
        &[counter],
        wide_counter,
        Some(DataType::Float64),
    );
    add(
        &mut graph,
        "ReduceSum",
        &[token_float, head_axis],
        token_sum,
        None,
    );
    let sum_node = graph.value(token_sum).producer.unwrap();
    graph
        .node_mut(sum_node)
        .attributes
        .insert("keepdims".into(), Attribute::Int(0));
    add(&mut graph, "Add", &[wide_counter, token_sum], updated, None);
    add(
        &mut graph,
        "Cast",
        &[updated],
        next_counter,
        Some(DataType::Int64),
    );
    graph.add_output(next_counter);
    let vocab_shape = vec![1.into(), rows, WIDTH.into()];
    let summed = graph.create_named_value("summed_heads", DataType::Float64, vocab_shape.clone());
    add(
        &mut graph,
        "ReduceSum",
        &[wide_attention, head_axis],
        summed,
        None,
    );
    let sum_node = graph.value(summed).producer.unwrap();
    graph
        .node_mut(sum_node)
        .attributes
        .insert("keepdims".into(), Attribute::Int(0));
    let bias = graph.create_named_value("vocab_bias", DataType::Float64, static_shape([WIDTH]));
    graph.set_initializer(
        bias,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float64,
            vec![WIDTH],
            (0..WIDTH)
                .flat_map(|i| (if i == WIDTH - 1 { 16.0_f64 } else { 0.0 }).to_le_bytes())
                .collect(),
        ))),
    );
    let scores = graph.create_named_value("vocab_scores", DataType::Float64, vocab_shape.clone());
    add(&mut graph, "Add", &[summed, bias], scores, None);
    let logits = graph.create_named_value("vocab_logits", DataType::Float32, vocab_shape);
    add(
        &mut graph,
        "Cast",
        &[scores],
        logits,
        Some(DataType::Float32),
    );
    graph.add_output(logits);
    graph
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

fn assert_caller_sized_ir(graph: &Graph) {
    let value = |name| {
        graph
            .values
            .iter()
            .find_map(|(_, v)| (v.name.as_deref() == Some(name)).then_some(v))
            .unwrap_or_else(|| panic!("compiled fixture lost value '{name}'"))
    };
    let check = |name, dtype, shape: &[Dim]| {
        let value = value(name);
        assert_eq!(value.tensor_dtype(), Some(dtype), "{name}");
        assert_eq!(
            value.tensor_shape().map(|s| s.as_slice()),
            Some(shape),
            "{name}"
        );
        value
    };
    let positions = value("positions");
    let rows = positions.tensor_shape().unwrap()[1];
    assert!(matches!(rows, Dim::Symbolic(_)));
    check("positions", DataType::Int64, &[1.into(), rows]);
    let tail = [1.into(), HEADS.into(), rows, WIDTH.into()];
    let history = static_shape([1, HEADS, CAPACITY, WIDTH]);
    for (past, candidate, cast, present) in [
        ("past_k", "internal_k", "cast_k", "present_k"),
        ("past_v", "internal_v", "cast_v", "present_v"),
    ] {
        let past = check(past, DataType::Float16, &history);
        assert!(past.is_graph_input && graph.num_uses(past.id) == 1);
        let candidate = check(candidate, DataType::Float16, &tail);
        assert!(candidate.producer.is_some() && !candidate.is_graph_output);
        let present = check(present, DataType::Float16, &history);
        assert!(present.is_graph_output && graph.num_uses(present.id) == 1);
        let cast = check(cast, DataType::Float32, &history);
        assert!(!cast.is_graph_output && graph.num_uses(cast.id) == 1);
    }
    check("internal_q", DataType::Float32, &tail);
    check("internal_attention", DataType::Float32, &tail);
    assert!(check("logits", DataType::Float32, &tail).is_graph_output);
    let mask_shape = [1.into(), HEADS.into(), rows, CAPACITY.into()];
    let boundary_mask = check("mask", DataType::Bool, &mask_shape);
    let exact_mask = check("internal_mask", DataType::Bool, &mask_shape);
    let mut source = exact_mask;
    for _ in 0..2 {
        let node = graph.node(source.producer.unwrap());
        assert_eq!(node.inputs.len(), 1);
        source = graph.value(node.inputs[0].unwrap());
    }
    assert_eq!(source.id, boundary_mask.id);
    assert!(boundary_mask.is_graph_input);
}

enum TailRoute<'a> {
    Ordinary,
    Probe(&'a [(&'a str, &'a str)]),
    ProbeExposeUnused,
    Retained,
    Canonical,
}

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
    run_tail(
        session,
        history,
        base,
        values,
        bindings,
        pairs.map_or(TailRoute::Ordinary, TailRoute::Probe),
    )
}

fn run_tail(
    session: &mut crate::InferenceSession,
    history: [HostTensorRef<'_>; 2],
    base: usize,
    values: &[f32],
    bindings: &mut [DeviceIoBinding],
    route: TailRoute<'_>,
) -> crate::Result<DeviceBindingOutputs> {
    let rows = values.len();
    let keys = half_rows(rows, |h, r| h as f32 + values[r]);
    let vals = half_rows(rows, |h, r| (h * 8) as f32 + values[r]);
    let positions = (base..base + rows)
        .flat_map(|p| (p as i64).to_le_bytes())
        .collect::<Vec<_>>();
    let mut mask = (0..HEADS * rows * CAPACITY)
        .map(|i| {
            let visible = if i / (rows * CAPACITY) == 0 {
                base.saturating_sub(1)
            } else {
                base + i / CAPACITY % rows
            };
            u8::from(i % CAPACITY == visible)
        })
        .collect::<Vec<_>>();
    if matches!(route, TailRoute::ProbeExposeUnused) {
        assert!(base + rows < CAPACITY);
        mask[CAPACITY - 1] = 1;
    }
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
    match route {
        TailRoute::Ordinary => session.run_host_inputs_with_device_bindings(&inputs, bindings),
        TailRoute::Probe(pairs) => session.run_host_inputs_with_caller_sized_kv_tails_for_test(
            &inputs,
            bindings,
            pairs,
            "positions",
        ),
        TailRoute::ProbeExposeUnused => session
            .run_host_inputs_with_caller_sized_kv_tails_for_test(
                &inputs,
                bindings,
                PAIRS,
                "positions",
            ),
        TailRoute::Retained => {
            session.run_host_inputs_with_retained_kv_tails(&inputs, bindings, PAIRS, "positions")
        }
        TailRoute::Canonical => session.run_host_inputs_with_retained_kv_tails(
            &inputs[..inputs.len() - 1],
            bindings,
            PAIRS,
            "positions",
        ),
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
    let clean = std::env::var("NXRT_MLX_CANONICAL_TAIL_CLEAN_TEST").as_deref() == Ok("1");
    let enabled = std::env::var("NXRT_MLX_CANONICAL_RETAINED_TAIL").as_deref() == Ok("1");
    let canonical = enabled || clean;
    let token_decoder =
        std::env::var("NXRT_MLX_TOKEN_DECODER_PARTITION_TEST").as_deref() == Ok("1");
    let bad_keys = canonical && std::env::var_os("NXRT_CANONICAL_TAIL_BAD_KEYS_TEST").is_some();
    // SAFETY: this test loads the same explicitly selected plugin image as the session.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    assert!(unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"nxrt_query_host_kv_tail_v1\0")
            .is_err()
    });
    if canonical {
        assert!(unsafe {
            image
                .get::<unsafe extern "C" fn()>(b"nxrt_query_host_retained_kv_tail_v1\0")
                .is_ok()
        });
    }
    if clean {
        for symbol in [
            &b"nxrt_test_query_staged_kv_tail_v1\0"[..],
            &b"nxrt_mlx_completion_probe_install\0"[..],
        ] {
            assert!(unsafe { image.get::<unsafe extern "C" fn()>(symbol) }.is_err());
        }
    }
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
                crate::plugin_interop::NativePluginSpec::host(
                    path.clone().into(),
                    None,
                    "mlx_staged_tail_fixture",
                    "mlx",
                    Default::default(),
                    crate::plugin_interop::HostPluginPlacement::Exclusive,
                )
                .unwrap(),
                cpu.clone(),
            )
            .unwrap(),
        );
        let session = crate::InferenceSession::builder()
            .model_graph(
                if token_decoder {
                    token_decoder_graph()
                } else if canonical {
                    graph_impl(false, Some(!bad_keys))
                } else {
                    graph(kernel_sized)
                },
                Arc::new(WeightStore::new()),
            )
            .execution_provider(plugin)
            .execution_resources(Arc::new(
                ExecutionResources::new(domain.clone(), resources).unwrap(),
            ))
            .option("optimization", "none")
            .build()
            .unwrap();
        if token_decoder {
            return session;
        }
        assert_eq!(
            session.graph().nodes.len(),
            1,
            "{:?}",
            session.graph().nodes
        );
        let partition = session.graph().nodes.values().next().unwrap();
        let compiled_graph = crate::plugin_interop::plugin_shape_graph(partition).unwrap();
        assert_eq!(
            compiled_graph.nodes.len(),
            if canonical {
                19
            } else if kernel_sized {
                10
            } else {
                20
            }
        );
        if !kernel_sized && !canonical {
            assert_caller_sized_ir(compiled_graph);
        }
        assert_eq!(
            crate::plugin_interop::plugin_uses_kernel_sized_outputs_for_test(partition),
            Some(kernel_sized)
        );
        for (past, present) in [("past_k", "present_k"), ("past_v", "present_v")] {
            if canonical {
                assert_eq!(
                    crate::plugin_interop::plugin_host_retained_kv_tail_rows(
                        partition,
                        past,
                        present,
                        "positions"
                    ),
                    (enabled && !bad_keys).then_some(2)
                );
                continue;
            }
            assert_eq!(
                crate::plugin_interop::plugin_host_retained_kv_tail_rows(
                    partition,
                    past,
                    present,
                    "positions"
                ),
                None
            );
            assert_eq!(
                crate::plugin_interop::plugin_staged_caller_sized_kv_tail_rows_for_test(
                    partition,
                    past,
                    present,
                    "positions",
                ),
                (!kernel_sized).then_some(2)
            );
            assert_eq!(
                crate::plugin_interop::plugin_host_kv_tail_rows(
                    partition,
                    past,
                    present,
                    "positions"
                ),
                kernel_sized.then_some(2)
            );
            assert_eq!(
                crate::plugin_interop::plugin_host_kv_tail_rows(partition, past, present, "mask"),
                None
            );
        }
        session
    };
    if token_decoder {
        assert!(canonical && clean && enabled);
        if let Some(path) = std::env::var_os("NXRT_MLX_TOKEN_DECODER_ONNX") {
            use onnx_runtime_loader::encoder::{Model, write_model};
            write_model(&Model::new(&token_decoder_graph()), path).unwrap();
        }
        let session = build(true, false);
        let outer = session.graph();
        let body = outer
            .nodes
            .values()
            .find(|node| {
                crate::plugin_interop::plugin_shape_graph(node)
                    .is_some_and(|body| body.nodes.values().any(|op| op.op_type == "Attention"))
            })
            .expect("normal MLX partitioning must claim the token decoder Attention");
        let region = crate::plugin_interop::plugin_shape_graph(body).unwrap();
        let names = |graph: &Graph| {
            graph
                .nodes
                .values()
                .map(|n| n.op_type.as_str())
                .collect::<Vec<_>>()
                .join(",")
        };
        for (past, present) in PAIRS {
            assert_eq!(
                crate::plugin_interop::plugin_host_retained_kv_tail_rows(
                    body,
                    past,
                    present,
                    "positions"
                ),
                Some(2),
                "ordinary token decoder retained region refused: outer [{}], Attention region [{}]",
                names(outer),
                names(region)
            );
        }
        return;
    }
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
    if canonical {
        let mut session = build(true, false);
        if bad_keys || !enabled {
            return;
        }
        let loans = retained_history
            .each_ref()
            .map(|t| HostTensorRef::from_tensor(t).unwrap());
        let lost = !clean && exact.as_deref() == Ok("lost");
        let mut batch_logits = Vec::new();
        for &(base, rows) in if lost {
            &[(2, 2)][..]
        } else {
            &[(2, 2), (2, 1), (0, 1)][..]
        } {
            let mut buffers = Vec::from(bind_outputs(&session, rows));
            let shape = vec![1, HEADS, rows, WIDTH];
            let mut logits = session
                .allocate_device_output_binding("logits", DataType::Float32, shape.clone(), shape)
                .unwrap();
            logits
                .write_bytes(0, &vec![0xa5; HEADS * rows * WIDTH * 4])
                .unwrap();
            buffers.push(logits);
            let values = &[3., 5.][..rows];
            let error = run_tail(
                &mut session,
                loans,
                CAPACITY,
                values,
                &mut buffers,
                TailRoute::Canonical,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains("within capacity"), "{error}");
            assert!(loans.iter().all(HostTensorRef::has_live_retained_backing));
            for (out, element_bytes) in buffers.iter_mut().zip([2, 2, 4]) {
                assert_eq!(
                    out.read_bytes().unwrap(),
                    vec![0xa5; HEADS * rows * WIDTH * element_bytes]
                );
            }
            let result = run_tail(
                &mut session,
                loans,
                base,
                values,
                &mut buffers,
                TailRoute::Canonical,
            );
            if lost {
                let error = result.unwrap_err().to_string();
                assert!(
                    error.contains("injected lost exact retained-tail receipt after Metal commit"),
                    "{error}"
                );
                assert!(loans.iter().all(|loan| !loan.has_live_retained_backing()));
                let fresh = make_retained();
                let loans = fresh
                    .each_ref()
                    .map(|t| HostTensorRef::from_tensor(t).unwrap());
                let error = run_tail(
                    &mut session,
                    loans,
                    2,
                    values,
                    &mut buffers,
                    TailRoute::Canonical,
                )
                .unwrap_err()
                .to_string();
                assert!(error.contains("compiled state is quarantined"), "{error}");
                for (out, element_bytes) in buffers.iter_mut().zip([2, 2, 4]) {
                    assert_eq!(
                        out.read_bytes().unwrap(),
                        vec![0xa5; HEADS * rows * WIDTH * element_bytes]
                    );
                }
            } else {
                assert!(result.unwrap().iter().all(Option::is_none));
                assert_eq!(
                    buffers[0].read_bytes().unwrap(),
                    half_rows(rows, |h, r| h as f32 + values[r])
                );
                assert_eq!(
                    buffers[1].read_bytes().unwrap(),
                    half_rows(rows, |h, r| (h * 8) as f32 + values[r])
                );
                let logits = buffers[2].read_bytes().unwrap();
                for (i, element) in logits.chunks_exact(4).enumerate() {
                    let h = i / (rows * WIDTH);
                    let r = i / WIDTH % rows;
                    let retained = (0..base).map(|p| (h * 16 + p) as f32).sum::<f32>();
                    let expected = (retained
                        + values[..=r].iter().map(|v| (h * 8) as f32 + v).sum::<f32>())
                        / (base + r + 1) as f32;
                    assert!(
                        (f32::from_le_bytes(element.try_into().unwrap()) - expected).abs() < 1e-5
                    );
                }
                if rows == 2 {
                    batch_logits = logits;
                } else if base != 0 {
                    let row_bytes = WIDTH * 4;
                    for (single, pair) in logits
                        .chunks_exact(row_bytes)
                        .zip(batch_logits.chunks_exact(2 * row_bytes))
                    {
                        assert_eq!(single, &pair[..row_bytes]);
                    }
                }
            }
        }
        drop(session);
        let events: Vec<serde_json::Value> =
            serde_json::from_slice(&std::fs::read(&trace).unwrap()).unwrap();
        let count = |name| events.iter().filter(|e| e["name"] == name).count();
        assert_eq!(
            count("mlx.test_staged_kv_tail_exact_submit"),
            if lost { 1 } else { 3 }
        );
        assert_eq!(
            count("mlx.test_staged_kv_tail_attention"),
            if lost { 1 } else { 3 }
        );
        assert_eq!(
            count("mlx.test_staged_kv_tail_publication"),
            if lost { 0 } else { 3 }
        );
        return;
    }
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
        let error = run_tail(
            &mut session,
            loans,
            2,
            &[3., 5.],
            &mut buffers,
            TailRoute::Retained,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("no caller-sized compact declaration"),
            "{error}"
        );
        assert_sentinels(&mut buffers);
        let error = run_tail(
            &mut session,
            loans,
            2,
            &[3., 5.],
            &mut buffers,
            TailRoute::ProbeExposeUnused,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("mask must hide future rows and unused history lanes"),
            "{error}"
        );
        assert_sentinels(&mut buffers);
        assert!(loans.iter().all(HostTensorRef::has_live_retained_backing));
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
        assert_eq!(count("mlx.test_staged_kv_tail_attention"), 2);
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
