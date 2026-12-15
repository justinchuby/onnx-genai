/// Dropping an executor must return every buffer it owns to the allocator,
/// including one parked while a zero-copy input alias stood in its slot.
///
/// `unbind_borrowed_inputs` restores parked buffers on the normal and error
/// paths, but a panic unwinding out of a run drops the `Executor` with them
/// still parked, and `Drop` only drained `self.buffers`. A counting allocator
/// makes the leak observable: `live` must return to its pre-run value.
///
/// Falsifier: delete the `parked_input_buffers` drain in `Drop for Executor`
/// and the final assertion fails with `live=1`.
#[test]
fn dropping_an_executor_with_a_parked_input_buffer_leaks_nothing() {
    use onnx_runtime_memory_api::{DeviceAllocator, DeviceKey, HostAllocator, MemoryError};
    use std::ptr::NonNull;

    #[derive(Debug, Default)]
    struct CountingAllocator {
        inner: HostAllocator,
        live: AtomicUsize,
        allocated: AtomicUsize,
    }

    impl DeviceAllocator for CountingAllocator {
        fn device(&self) -> DeviceKey {
            self.inner.device()
        }

        fn allocate(
            &self,
            bytes: usize,
            align: usize,
        ) -> std::result::Result<NonNull<u8>, MemoryError> {
            let ptr = self.inner.allocate(bytes, align)?;
            self.live.fetch_add(1, Ordering::SeqCst);
            self.allocated.fetch_add(1, Ordering::SeqCst);
            Ok(ptr)
        }

        unsafe fn release(
            &self,
            ptr: NonNull<u8>,
            bytes: usize,
            align: usize,
        ) -> onnx_runtime_memory_api::AllocationReleaseOutcome {
            self.live.fetch_sub(1, Ordering::SeqCst);
            // SAFETY: forwarded under this method's contract — `ptr`/`bytes`/
            // `align` are the triple `allocate` above returned from `inner`.
            unsafe { self.inner.release(ptr, bytes, align) }
        }
    }

    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([64]));
    graph.add_input(input);
    let out = graph.create_named_value("out", DataType::Float32, static_shape([64]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(input)], vec![out]));
    graph.add_output(out);

    let counting = Arc::new(CountingAllocator::default());
    let mut ep = CpuExecutionProvider::new()
        .unwrap()
        .with_memory(counting.clone())
        .unwrap();
    ep.initialize(&Default::default()).unwrap();

    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let vid = executor.input_index["input"];

    let tensor = Tensor::from_f32(&[64], &vec![1.0f32; 64]).unwrap();
    executor.run(&[("input", &tensor)]).unwrap();
    assert!(
        counting.allocated.load(Ordering::SeqCst) > 0,
        "the run allocated nothing through the counting allocator, so this \
         test could not observe a leak"
    );

    // Park the input's owned buffer exactly as `prepare_run_buffers` does when
    // it installs a zero-copy alias, then drop the executor mid-run. Nothing
    // else may reach `unbind_borrowed_inputs`.
    let bytes = tensor.as_bytes();
    let device = executor.buffers[&vid].device();
    // SAFETY: `tensor` outlives `executor`, and the handle is never written or
    // deallocated — it is dropped by `Drop for Executor`, where a borrowed
    // handle is a no-op free.
    let borrowed = unsafe {
        DeviceBuffer::from_borrowed_parts(
            bytes.as_ptr() as *mut std::ffi::c_void,
            device,
            bytes.len(),
            TensorLayout::contiguous().alignment,
        )
    };
    let owned = std::mem::replace(executor.buffers.get_mut(&vid).unwrap(), borrowed);
    executor.parked_input_buffers.push((vid, owned));

    drop(executor);
    assert_eq!(
        counting.live.load(Ordering::SeqCst),
        0,
        "dropping the executor leaked the parked input buffer"
    );
}

fn int64_initializer(graph: &mut Graph, name: &str, dims: Vec<usize>, values: &[i64]) -> ValueId {
    use onnx_runtime_ir::{TensorData, WeightRef};

    let value = graph.create_named_value(name, DataType::Int64, static_shape(dims.clone()));
    graph.set_initializer(
        value,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                dims,
                values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            )
            .into(),
        ),
    );
    value
}

fn f32_scalar_initializer(graph: &mut Graph, name: &str, value: f32) -> ValueId {
    use onnx_runtime_ir::{TensorData, WeightRef};

    let tensor = graph.create_named_value(name, DataType::Float32, static_shape([]));
    graph.set_initializer(
        tensor,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![], value.to_le_bytes().to_vec()).into(),
        ),
    );
    tensor
}

// DeepSeek-V2-Lite's graph-capture additive mask builds a query x key bias via
// CumSum/Unsqueeze/.../Where->Cast->Unsqueeze. ONNX shape inference leaves the
// query axis as a fresh internal `_d1` symbol, but its extent is exactly the
// current `input_ids` sequence length: Slice(CumSum(attention_mask),
// Shape(attention_mask)[1] - Shape(input_ids)[1], Shape(attention_mask)[1]).
// Capture prepare must recover that exact query axis rather than treating it as
// data-dependent or reserving a max-sequence-sized guess.
#[test]
fn prepare_workspace_resolves_deepseek_additive_mask_query_axis_exactly() {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let batch = graph.create_symbol(Some("batch".into()));
    let total = graph.create_symbol(Some("past_seq_len + seq_len".into()));
    let seq = graph.create_symbol(Some("sequence_len".into()));
    let query = graph.create_symbol(Some("_d1".into()));

    let input_ids = graph.create_named_value(
        "input_ids",
        DataType::Int64,
        vec![Dim::Symbolic(batch), Dim::Symbolic(seq)],
    );
    graph.add_input(input_ids);
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        vec![Dim::Symbolic(batch), Dim::Symbolic(total)],
    );
    graph.add_input(attention_mask);
    let axis_1 = int64_initializer(&mut graph, "const_1d_1", vec![1], &[1]);
    let axis_2 = int64_initializer(&mut graph, "const_1d_2", vec![1], &[2]);
    let one = int64_initializer(&mut graph, "const_1_i64", vec![], &[1]);

    let cumsum = graph.create_named_value(
        "v_model.CumSum_5",
        DataType::Int64,
        vec![Dim::Symbolic(batch), Dim::Symbolic(total)],
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "CumSum",
        vec![Some(attention_mask), Some(one)],
        vec![cumsum],
    ));
    let unsqueeze_6 = graph.create_named_value(
        "v_model.Unsqueeze_6",
        DataType::Int64,
        vec![Dim::Symbolic(batch), Dim::Static(1), Dim::Symbolic(total)],
    );
    graph.insert_node(Node::new(
        NodeId(1),
        "Unsqueeze",
        vec![Some(cumsum), Some(axis_1)],
        vec![unsqueeze_6],
    ));
    let input_len = graph.create_named_value("v_model.Shape_7", DataType::Int64, static_shape([1]));
    let mut shape_input = Node::new(NodeId(2), "Shape", vec![Some(input_ids)], vec![input_len]);
    shape_input
        .attributes
        .insert("start".into(), Attribute::Int(1));
    shape_input
        .attributes
        .insert("end".into(), Attribute::Int(2));
    graph.insert_node(shape_input);
    let mask_len = graph.create_named_value("v_model.Shape_8", DataType::Int64, static_shape([1]));
    let mut shape_mask = Node::new(
        NodeId(3),
        "Shape",
        vec![Some(attention_mask)],
        vec![mask_len],
    );
    shape_mask
        .attributes
        .insert("start".into(), Attribute::Int(1));
    shape_mask
        .attributes
        .insert("end".into(), Attribute::Int(2));
    graph.insert_node(shape_mask);
    let start = graph.create_named_value("v_model.Sub_9", DataType::Int64, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(4),
        "Sub",
        vec![Some(mask_len), Some(input_len)],
        vec![start],
    ));
    let sliced = graph.create_named_value(
        "v_model.Slice_10",
        DataType::Int64,
        vec![Dim::Symbolic(batch), Dim::Symbolic(query)],
    );
    graph.insert_node(Node::new(
        NodeId(5),
        "Slice",
        vec![Some(cumsum), Some(start), Some(mask_len), Some(axis_1)],
        vec![sliced],
    ));
    let unsqueeze_11 = graph.create_named_value(
        "v_model.Unsqueeze_11",
        DataType::Int64,
        vec![Dim::Symbolic(batch), Dim::Symbolic(query), Dim::Static(1)],
    );
    graph.insert_node(Node::new(
        NodeId(6),
        "Unsqueeze",
        vec![Some(sliced), Some(axis_2)],
        vec![unsqueeze_11],
    ));
    let ge = graph.create_named_value(
        "v_model.GreaterOrEqual_12",
        DataType::Bool,
        vec![
            Dim::Symbolic(batch),
            Dim::Symbolic(query),
            Dim::Symbolic(total),
        ],
    );
    graph.insert_node(Node::new(
        NodeId(7),
        "GreaterOrEqual",
        vec![Some(unsqueeze_11), Some(unsqueeze_6)],
        vec![ge],
    ));
    let unsqueeze_13 = graph.create_named_value(
        "v_model.Unsqueeze_13",
        DataType::Int64,
        vec![Dim::Symbolic(batch), Dim::Static(1), Dim::Symbolic(total)],
    );
    graph.insert_node(Node::new(
        NodeId(8),
        "Unsqueeze",
        vec![Some(attention_mask), Some(axis_1)],
        vec![unsqueeze_13],
    ));
    let cast_14 = graph.create_named_value(
        "v_model.Cast_14",
        DataType::Bool,
        vec![Dim::Symbolic(batch), Dim::Static(1), Dim::Symbolic(total)],
    );
    graph.insert_node(Node::new(
        NodeId(9),
        "Cast",
        vec![Some(unsqueeze_13)],
        vec![cast_14],
    ));
    let and = graph.create_named_value(
        "v_model.And_15",
        DataType::Bool,
        vec![
            Dim::Symbolic(batch),
            Dim::Symbolic(query),
            Dim::Symbolic(total),
        ],
    );
    graph.insert_node(Node::new(
        NodeId(10),
        "And",
        vec![Some(cast_14), Some(ge)],
        vec![and],
    ));
    let zero = f32_scalar_initializer(&mut graph, "const_0.0_f32", 0.0);
    let neg = f32_scalar_initializer(&mut graph, "const_-65504.0_f32", -65504.0);
    let where_out = graph.create_named_value(
        "v_model.Where_16",
        DataType::Float32,
        vec![
            Dim::Symbolic(batch),
            Dim::Symbolic(query),
            Dim::Symbolic(total),
        ],
    );
    graph.insert_node(Node::new(
        NodeId(11),
        "Where",
        vec![Some(and), Some(zero), Some(neg)],
        vec![where_out],
    ));
    let cast_17 = graph.create_named_value(
        "v_model.Cast_17",
        DataType::Float16,
        vec![
            Dim::Symbolic(batch),
            Dim::Symbolic(query),
            Dim::Symbolic(total),
        ],
    );
    graph.insert_node(Node::new(
        NodeId(12),
        "Cast",
        vec![Some(where_out)],
        vec![cast_17],
    ));
    let mask = graph.create_named_value(
        "v_model.Unsqueeze_18",
        DataType::Float16,
        vec![
            Dim::Symbolic(batch),
            Dim::Static(1),
            Dim::Symbolic(query),
            Dim::Symbolic(total),
        ],
    );
    graph.insert_node(Node::new(
        NodeId(13),
        "Unsqueeze",
        vec![Some(cast_17), Some(axis_1)],
        vec![mask],
    ));
    let attention = Node::new(
        NodeId(14),
        "Attention",
        vec![None, None, None, Some(mask)],
        vec![],
    );
    graph.insert_node(attention.clone());

    let mut exec = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    for value in [
        input_ids,
        attention_mask,
        cumsum,
        unsqueeze_6,
        input_len,
        mask_len,
        start,
        sliced,
        unsqueeze_11,
        ge,
        unsqueeze_13,
        cast_14,
        and,
        zero,
        neg,
        where_out,
        cast_17,
        mask,
    ] {
        exec.value_shapes
            .insert(value, exec.graph.value(value).tensor_shape().cloned());
    }
    let mut symbols = HashMap::new();
    symbols.insert(batch, 1);
    symbols.insert(seq, 1);
    symbols.insert(total, 2048);

    let resolved = exec
        .resolve_workspace_input_shape(
            mask,
            &symbols,
            NodeId(14),
            &attention,
            3,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    assert_eq!(resolved, PlannedInputShape::Exact(vec![1, 1, 1, 2048]));
}

/// Weight-derived caches must be drained before the buffers they are keyed on
/// are freed (#1726, #1735).
///
/// Both caches key entries on a weight's address and hold no claim on the memory
/// there, so an entry that outlives its buffer can be served to whatever lands on
/// that address next -- the right route, another model's numbers. Per-owner
/// eviction closes the within-executor case; this ordering is what closes the
/// cross-executor one, and it is invisible at runtime: reversing it produces no
/// error, just a window in which a recycled address inherits stale entries.
///
/// Asserted over the source because the failure has no observable signal to
/// probe for. Reversing the order in `Executor::drop` fails this test.
#[test]
fn weight_derived_cache_owners_are_released_before_their_buffers_are_freed() {
    let source = include_str!("../mod.rs");
    let drop_body = source
        .split_once("fn release_owned_resources(&mut self)")
        .expect("Executor has a Drop impl")
        .1;
    let free = drop_body
        .find("self.buffers.drain()")
        .expect("the drop body frees the executor's buffers");
    for clear in [
        "self.cache.entries.clear()",
        "self.cache.constant_states.clear()",
    ] {
        let at = drop_body
            .find(clear)
            .unwrap_or_else(|| panic!("the drop body must call {clear}"));
        assert!(
            at < free,
            "{clear} runs after the buffers it protects are freed, leaving \
             entries keyed on addresses the allocator may hand to the next model"
        );
    }
}

#[test]
fn qmoe_residency_plan_default_policy_matches_whole_bank_resident_for_pageable_candidates() {
    let (graph, weights) = complete_qmoe_weight_delivery_fixture();
    let bank_count = graph.initializers().len();
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ep = WeightDeliveryEp::new(true, deliveries);
    let executor = Executor::build(
        graph,
        weights,
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let plan = executor.residency_plan();
    let candidates = executor.expert_region_candidates();
    assert_eq!(plan.policy_name(), "whole_bank_resident");
    // Same cardinality as the expert region candidates: the plan covers
    // exactly the values that have a QMoE catalog, no more, no fewer.
    assert_eq!(plan.len(), candidates.len());
    assert_eq!(plan.resident_count(), plan.len());
    assert_eq!(plan.degraded_count(), 0);
    for value in candidates.keys() {
        assert_eq!(
            plan.decision(*value),
            Some(&onnx_runtime_ep_api::ResidencyDecision::WholeBankResident { reason: None })
        );
    }

    // Existing behavior fully unchanged: still one lazy handle per
    // initializer, each with exactly one region.
    assert_eq!(executor.weight_handles.len(), bank_count);
}

#[test]
fn qmoe_non_pageable_diagnostic_keeps_complete_bank_resident_without_lazy_handles() {
    let (mut graph, weights, path) = qmoe_expert_region_diagnostic_fixture();
    let packed_value = graph
        .initializers()
        .keys()
        .copied()
        .find(|value| graph.value(*value).name.as_deref() == Some("fc1_packed"))
        .expect("fc1_packed initializer must exist");
    graph.set_initializer(
        packed_value,
        WeightRef::External {
            path: path.clone(),
            offset: 0,
            length: 23,
            dtype: DataType::Uint8,
            dims: vec![2, 3, 4],
        },
    );

    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ep = WeightDeliveryEp::new(true, deliveries);
    let executor = Executor::build(
        graph,
        weights,
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let catalog = &executor.expert_region_candidates()[&packed_value];
    assert_eq!(
        catalog.pageability(),
        &onnx_runtime_ir::weight_layout::Pageability::NonPageable(
            onnx_runtime_ir::weight_layout::NonPageableReason::ExternalLengthMismatch {
                expected: 24,
                actual: 23
            }
        )
    );
    assert!(
        executor.residency_plan().is_empty(),
        "geometry diagnostics do not authorize a partial atomic bank"
    );
    assert!(executor.weight_handles.is_empty());
}

#[test]
fn qmoe_residency_plan_seam_is_substitutable_with_an_alternate_policy() {
    use onnx_runtime_ep_api::{ResidencyDecision, ResidencyPolicy, ResidencyPolicyInput};

    struct AlwaysSplit;
    impl ResidencyPolicy for AlwaysSplit {
        fn name(&self) -> &'static str {
            "test_always_split"
        }
        fn decide(&self, input: &ResidencyPolicyInput<'_>) -> ResidencyDecision {
            if input.catalog.is_pageable() {
                ResidencyDecision::PerExpertCandidate {
                    experts: (0..input.catalog.layout().experts).collect(),
                }
            } else {
                ResidencyDecision::WholeBankResident { reason: None }
            }
        }
    }

    let (graph, weights) = complete_qmoe_weight_delivery_fixture();
    let bank_count = graph.initializers().len();
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ep = WeightDeliveryEp::new(true, deliveries);
    let executor = Executor::build(
        graph,
        weights,
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let candidates = executor.expert_region_candidates();
    let plan = crate::executor::build::plan_residency_with(
        candidates,
        &executor.weight_handles,
        &AlwaysSplit,
    );
    assert_eq!(plan.policy_name(), "test_always_split");
    assert!(!plan.is_empty());
    for value in candidates.keys() {
        assert!(matches!(
            plan.decision(*value),
            Some(ResidencyDecision::PerExpertCandidate { .. })
        ));
    }

    // Substituting the policy must not touch the default plan stored on the
    // executor, nor the weight-handle/binding output.
    assert_eq!(
        executor.residency_plan().policy_name(),
        "whole_bank_resident"
    );
    assert_eq!(executor.weight_handles.len(), bank_count);
}

#[test]
fn execution_trims_absent_trailing_outputs_without_changing_the_source() {
    let mut graph = Graph::new();
    let input = graph.create_named_value("x", DataType::Float32, vec![2.into()]);
    let output = graph.create_named_value("y", DataType::Float32, vec![2.into()]);
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new_with_output_slots(
        NodeId(0),
        "Dropout",
        vec![Some(input)],
        vec![Some(output), None],
    ));

    let source = graph.clone();
    prepare_execution(&mut graph).unwrap();
    assert_eq!(graph.node(NodeId(0)).outputs, vec![Some(output)]);
    assert_eq!(source.node(NodeId(0)).outputs, vec![Some(output), None]);
}

#[test]
fn qlinear_native_shape_variants_use_only_governed_operation_workspace() {
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 21);
    let rows = graph.create_symbol(None);
    let a = graph.create_named_value(
        "a",
        DataType::Uint8,
        vec![Dim::Symbolic(rows), Dim::Static(64)],
    );
    let y = graph.create_named_value(
        "y",
        DataType::Uint8,
        vec![Dim::Symbolic(rows), Dim::Static(96)],
    );
    let mut init = |name: &str, dtype, dims: Vec<usize>, bytes| {
        let value = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(onnx_runtime_ir::TensorData::from_raw(dtype, dims, bytes).into()),
        );
        value
    };
    let a_scale = init("as", DataType::Float32, vec![], 1f32.to_le_bytes().to_vec());
    let a_zero = init("az", DataType::Uint8, vec![], vec![128]);
    let b = init("b", DataType::Uint8, vec![64, 96], vec![129; 64 * 96]);
    let b_scale = init("bs", DataType::Float32, vec![], 1f32.to_le_bytes().to_vec());
    let b_zero = init("bz", DataType::Uint8, vec![], vec![128]);
    let y_scale = init(
        "ys",
        DataType::Float32,
        vec![],
        64f32.to_le_bytes().to_vec(),
    );
    let y_zero = init("yz", DataType::Uint8, vec![], vec![128]);
    graph.add_input(a);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "QLinearMatMul",
        vec![a, a_scale, a_zero, b, b_scale, b_zero, y_scale, y_zero]
            .into_iter()
            .map(Some)
            .collect(),
        vec![y],
    ));
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, governor.clone()).unwrap();
    let memory =
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(governor.as_ref(), HolderId::new(13))
            .unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(memory, Default::default())
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
    let cpu: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = Executor::build(
        graph.clone(),
        Arc::new(WeightStore::new()),
        cpu.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(governor.used(Tier::Host), 0);
    for rows in [3, 1, 5, 1] {
        let input =
            Tensor::from_raw(DataType::Uint8, vec![rows, 64], &vec![129; rows * 64]).unwrap();
        let output = executor.run(&[("a", &input)]).unwrap();
        assert_eq!(output[0].as_bytes(), &vec![129; rows * 96]);
        assert!(
            manager.process_used(Tier::Host) > 0,
            "execution must exercise real governed workspace"
        );
        assert_eq!(
            governor.used(Tier::Host),
            manager.process_used(Tier::Host),
            "native QLinearMatMul must not retain a separate derived B pack across shapes"
        );
    }
    assert!(
        executor.cache.stats().entries >= 2,
        "the test must create distinct shape-specialized kernels"
    );
    let mut peer = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_raw(DataType::Uint8, vec![1, 64], &[129; 64]).unwrap();
    assert_eq!(
        peer.run(&[("a", &input)]).unwrap()[0].as_bytes(),
        &[129; 96]
    );
    assert_eq!(
        governor.used(Tier::Host),
        manager.process_used(Tier::Host),
        "separate sessions must not create retained native B packs"
    );
    drop(executor);
    assert_eq!(governor.used(Tier::Host), manager.process_used(Tier::Host));
    drop(peer);
    assert_eq!(governor.used(Tier::Host), manager.process_used(Tier::Host));
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn nbits_shape_variants_share_one_native_pack_within_the_session_node() {
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    graph.opset_imports.insert("com.microsoft".into(), 1);
    let rows = graph.create_symbol(None);
    let a = graph.create_named_value(
        "a",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(33)],
    );
    let y = graph.create_named_value(
        "y",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(3)],
    );
    let mut init = |name: &str, dtype, dims: Vec<usize>, bytes| {
        let value = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(onnx_runtime_ir::TensorData::from_raw(dtype, dims, bytes).into()),
        );
        value
    };
    let b = init("b", DataType::Uint8, vec![3, 3, 4], vec![0x39; 36]);
    // Half scales require native preparation; f32 contiguous wire scales borrow.
    let scales = init(
        "scales",
        DataType::Float16,
        vec![3, 3],
        [0x3000u16.to_le_bytes(); 9].concat(),
    );
    let mut node = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(a), Some(b), Some(scales)],
        vec![y],
    );
    node.domain = "com.microsoft".into();
    for (name, value) in [("K", 33), ("N", 3), ("bits", 2), ("block_size", 16)] {
        node.attributes
            .insert(name.into(), onnx_runtime_ir::Attribute::Int(value));
    }
    graph.add_input(a);
    graph.add_output(y);
    graph.insert_node(node);
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, governor.clone()).unwrap();
    let memory =
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(governor.as_ref(), HolderId::new(13))
            .unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(memory, Default::default())
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
    let cpu: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = Executor::build(
        graph.clone(),
        Arc::new(WeightStore::new()),
        cpu.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(governor.used(Tier::Host), 0);
    for rows in [3, 1, 5, 1] {
        let input = Tensor::from_raw(
            DataType::Float32,
            vec![rows, 33],
            &[0.25f32.to_le_bytes(); 165][..rows * 33].concat(),
        )
        .unwrap();
        let output = executor.run(&[("a", &input)]).unwrap();
        // Repeated 2-bit values 1,2,3,0 with implicit zero 2 sum to -17 over K.
        assert_eq!(
            output[0].as_bytes(),
            &[(-0.53125f32).to_le_bytes(); 15][..rows * 3].concat()
        );
        assert_eq!(
            governor.used(Tier::Host),
            72 + manager.process_used(Tier::Host),
            "activation shape variants must share 36 wire bytes and 9 f32 scales"
        );
    }
    assert!(
        executor.cache.stats().entries >= 3,
        "the test must construct distinct shape-specialized kernels"
    );
    let mut peer = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_raw(
        DataType::Float32,
        vec![1, 33],
        &[0.25f32.to_le_bytes(); 33].concat(),
    )
    .unwrap();
    assert_eq!(
        peer.run(&[("a", &input)]).unwrap()[0].as_bytes(),
        &[(-0.53125f32).to_le_bytes(); 3].concat()
    );
    assert_eq!(
        governor.used(Tier::Host),
        144 + manager.process_used(Tier::Host),
        "separate sessions own separate node state"
    );
    drop(executor);
    assert_eq!(
        governor.used(Tier::Host),
        72 + manager.process_used(Tier::Host)
    );
    drop(peer);
    assert_eq!(governor.used(Tier::Host), manager.process_used(Tier::Host));
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn matmul_shape_variants_share_node_weights_without_crossing_nodes_or_sessions() {
    use onnx_runtime_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryAuthorityId,
        MemoryGovernor, MemoryLease, ProcessMemoryManager,
    };
    struct FixedBooks(LedgerGovernor);
    impl MemoryGovernor for FixedBooks {
        fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
            self.0.authority_id(tier)
        }
        fn reserve(
            &self,
            tier: Tier,
            bytes: u64,
            role: MemoryRole,
            holder: HolderId,
        ) -> std::result::Result<MemoryLease, MemoryError> {
            self.0.reserve(tier, bytes, role, holder)
        }
        fn try_reserve_range(
            &self,
            tier: Tier,
            capacity: onnx_runtime_memory_governor::CapacityRange,
            role: MemoryRole,
            holder: HolderId,
        ) -> std::result::Result<Option<MemoryLease>, MemoryError> {
            self.0.try_reserve_range(tier, capacity, role, holder)
        }
        fn used(&self, tier: Tier) -> u64 {
            self.0.used(tier)
        }
        fn available(&self, tier: Tier) -> u64 {
            self.0.available(tier)
        }
    }
    // Half conversions retain the original exact per-node/peer budgets. F64
    // must instead execute all shapes under zero narrowed-weight capacity.
    for weight_dtype in [DataType::BFloat16, DataType::Float64] {
        let activation_dtype = if weight_dtype == DataType::Float64 {
            DataType::Float64
        } else {
            DataType::Float32
        };
        for nodes in [1usize, 2] {
            let mut graph = Graph::new();
            graph.opset_imports.insert(String::new(), 24);
            let a = graph.create_named_value("a", activation_dtype, vec![]);
            graph.mark_value_shape_unknown(a);
            graph.add_input(a);
            let b = graph.create_named_value("b", weight_dtype, static_shape([3, 2]));
            graph.set_initializer(
                b,
                WeightRef::Inline(
                    onnx_runtime_ir::TensorData::from_raw(
                        weight_dtype,
                        vec![3, 2],
                        if weight_dtype == DataType::Float64 {
                            [0.5f64.to_le_bytes(); 6].concat()
                        } else {
                            [half::bf16::from_f32(0.5).to_le_bytes(); 6].concat()
                        },
                    )
                    .into(),
                ),
            );
            for index in 0..nodes {
                let y = graph.create_named_value(format!("y{index}"), activation_dtype, vec![]);
                graph.mark_value_shape_unknown(y);
                graph.add_output(y);
                graph.insert_node(Node::new(
                    NodeId(index as u32),
                    "MatMul",
                    vec![Some(a), Some(b)],
                    vec![y],
                ));
            }
            let expected = if weight_dtype == DataType::Float64 {
                0
            } else {
                24 * nodes as u64
            };
            assert_eq!(
                onnx_runtime_ep_cpu::matmul_dense_cache_predicted_bytes(&graph),
                expected
            );
            // Enough for four node/session owners, too small for an optional native
            // SGEMM panel. No pressure registration can hide duplicate preparation
            // or let a denied optional pack evict another node's idle dense payload.
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            let retains_transpose = weight_dtype != DataType::Float64
                && onnx_runtime_ep_cpu::backend::CpuBackend::from_env()
                    .expect("resolve CPU GEMM backend")
                    == onnx_runtime_ep_cpu::backend::CpuBackend::Accelerate;
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            let retains_transpose = false;
            let weight_budget = if weight_dtype == DataType::Float64 {
                0
            } else if retains_transpose {
                192
            } else {
                96
            };
            let weight = Tensor::from_raw(
                weight_dtype,
                vec![3, 2],
                &if weight_dtype == DataType::Float64 {
                    [0.5f64.to_le_bytes(); 6].concat()
                } else {
                    [half::bf16::from_f32(0.5).to_le_bytes(); 6].concat()
                },
            )
            .unwrap();
            let sizing = CpuExecutionProvider::new().unwrap();
            let mut workspace = WorkspaceRequirement::NONE;
            for m in [3, 1, 5, 2, 4, 1] {
                let input = Tensor::from_raw(
                    activation_dtype,
                    vec![m, 3],
                    &if activation_dtype == DataType::Float64 {
                        vec![0.25f64.to_le_bytes(); m * 3].concat()
                    } else {
                        vec![0.25f32.to_le_bytes(); m * 3].concat()
                    },
                )
                .unwrap();
                super::bindings::merge_workspace_peak(
                    &mut workspace,
                    cpu_fixture_workspace(&sizing, &graph, NodeId(0), &[&input, &weight], &[m, 2]),
                );
            }
            let books = Arc::new(FixedBooks(LedgerGovernor::new(
                LeaseLedger::new_for_device(
                    DeviceKey::HOST,
                    0,
                    weight_budget + workspace.capacity.preferred(),
                    0,
                ),
            )));
            let manager = ProcessMemoryManager::new().unwrap();
            let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
            let memory = onnx_runtime_ep_cpu::DerivedWeightMemory::governed(
                books.as_ref(),
                HolderId::new(13),
            )
            .unwrap();
            let resources =
                onnx_runtime_ep_cpu::CpuMemoryResources::new(memory, Default::default())
                    .unwrap()
                    .with_workspace_pool(pool.clone())
                    .unwrap();
            let cpu: Arc<dyn ExecutionProvider> =
                Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
            let mut executor = Executor::build(
                graph.clone(),
                Arc::new(WeightStore::new()),
                cpu.clone(),
                None,
                None,
                &Default::default(),
            )
            .unwrap();
            assert_eq!(books.used(Tier::Host), 0);
            let mut resident_expected = expected;
            for m in [3, 1, 5, 2, 4, 1] {
                if retains_transpose && m == 1 {
                    resident_expected = 2 * expected;
                }
                let input = Tensor::from_raw(
                    activation_dtype,
                    vec![m, 3],
                    &if activation_dtype == DataType::Float64 {
                        vec![0.25f64.to_le_bytes(); m * 3].concat()
                    } else {
                        vec![0.25f32.to_le_bytes(); m * 3].concat()
                    },
                )
                .unwrap();
                let live = cpu_fixture_workspace(
                    &sizing,
                    &executor.graph,
                    NodeId(0),
                    &[&input, &weight],
                    &[m, 2],
                );
                let outputs = executor.run(&[("a", &input)]).unwrap();
                assert_eq!(outputs.len(), nodes);
                for output in &outputs {
                    assert_eq!(output.shape, [m, 2]);
                    assert_eq!(
                        output.as_bytes(),
                        if activation_dtype == DataType::Float64 {
                            vec![0.375f64.to_le_bytes(); m * 2].concat()
                        } else {
                            vec![0.375f32.to_le_bytes(); m * 2].concat()
                        }
                    );
                }
                drop(outputs);
                assert_eq!(
                    manager.process_used(Tier::Host),
                    live.capacity.preferred(),
                    "the selected workspace phase must be physically funded independently of retained weights"
                );
                pool.trim_idle(u64::MAX).unwrap();
                assert_eq!(manager.process_used(Tier::Host), 0);
                assert_eq!(
                    books.used(Tier::Host),
                    resident_expected,
                    "activation shape changes cannot multiply node-owned weights"
                );
            }
            assert!(
                executor.cache.stats().entries >= 2 * nodes,
                "the fixture must compile multiple shape variants per node"
            );
            let mut peer = Executor::build(
                graph,
                Arc::new(WeightStore::new()),
                cpu,
                None,
                None,
                &Default::default(),
            )
            .unwrap();
            let input = Tensor::from_raw(
                activation_dtype,
                vec![1, 3],
                &if activation_dtype == DataType::Float64 {
                    [0.25f64.to_le_bytes(); 3].concat()
                } else {
                    [0.25f32.to_le_bytes(); 3].concat()
                },
            )
            .unwrap();
            assert_eq!(peer.run(&[("a", &input)]).unwrap().len(), nodes);
            pool.trim_idle(u64::MAX).unwrap();
            assert_eq!(manager.process_used(Tier::Host), 0);
            assert_eq!(
                books.used(Tier::Host),
                resident_expected + expected,
                "the decode-only peer owns one independent final B representation"
            );
            drop(executor);
            assert_eq!(books.used(Tier::Host), expected);
            drop(peer);
            assert_eq!(books.used(Tier::Host), 0);
        }
    }
}

#[test]
fn nbits_shape_variants_share_one_dense_weight_within_the_session_node() {
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    graph.opset_imports.insert("com.microsoft".into(), 1);
    let a = graph.create_named_value("a", DataType::Float32, vec![]);
    let y = graph.create_named_value("y", DataType::Float32, vec![]);
    // Unknown-rank ONNX inputs allow vector/matrix/batched-vector shapes. All
    // have one row, so every backend exercises the resident NK dense route.
    graph.mark_value_shape_unknown(a);
    graph.mark_value_shape_unknown(y);
    let mut init = |name: &str, dtype, dims: Vec<usize>, bytes| {
        let value = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(onnx_runtime_ir::TensorData::from_raw(dtype, dims, bytes).into()),
        );
        value
    };
    let b = init("b", DataType::Uint8, vec![3, 3, 8], vec![0x98; 72]);
    let scales = init(
        "scales",
        DataType::Float32,
        vec![3, 3],
        [0.125f32.to_le_bytes(); 9].concat(),
    );
    let groups = init(
        "groups",
        DataType::Int32,
        vec![33],
        (0..33i32).flat_map(|i| (i / 16).to_le_bytes()).collect(),
    );
    let mut node = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(a), Some(b), Some(scales), None, Some(groups)],
        vec![y],
    );
    node.domain = "com.microsoft".into();
    for (name, value) in [("K", 33), ("N", 3), ("bits", 4), ("block_size", 16)] {
        node.attributes
            .insert(name.into(), onnx_runtime_ir::Attribute::Int(value));
    }
    graph.add_input(a);
    graph.add_output(y);
    graph.insert_node(node);
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let memory =
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(memory, Default::default())
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
    let cpu: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = Executor::build(
        graph.clone(),
        Arc::new(WeightStore::new()),
        cpu.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    for shape in [vec![33], vec![1, 33], vec![1, 1, 33], vec![1, 33]] {
        let mut expected_shape = shape[..shape.len() - 1].to_vec();
        expected_shape.push(3);
        let input = Tensor::from_raw(
            DataType::Float32,
            shape,
            &[0.25f32.to_le_bytes(); 33].concat(),
        )
        .unwrap();
        let output = executor.run(&[("a", &input)]).unwrap();
        assert_eq!(output[0].shape, expected_shape);
        // Nibbles 8,9 with implicit zero 8 give sixteen ones over K=33.
        assert_eq!(output[0].as_bytes(), &[0.5f32.to_le_bytes(); 3].concat());
        assert_eq!(
            books.used(Tier::Host),
            396 + manager.process_used(Tier::Host),
            "all activation ranks must share one 33*3 f32 expansion"
        );
    }
    assert!(
        executor.cache.stats().entries >= 3,
        "distinct resolved activation ranks must build separate kernels"
    );
    let mut peer = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_raw(
        DataType::Float32,
        vec![33],
        &[0.25f32.to_le_bytes(); 33].concat(),
    )
    .unwrap();
    assert_eq!(
        peer.run(&[("a", &input)]).unwrap()[0].as_bytes(),
        &[0.5f32.to_le_bytes(); 3].concat()
    );
    assert_eq!(
        books.used(Tier::Host),
        792 + manager.process_used(Tier::Host),
        "sessions must own distinct expansions"
    );
    drop(executor);
    assert_eq!(
        books.used(Tier::Host),
        396 + manager.process_used(Tier::Host)
    );
    drop(peer);
    assert_eq!(books.used(Tier::Host), manager.process_used(Tier::Host));
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn nbits_native_shape_variants_borrow_wire_weights_without_retained_packs() {
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    graph.opset_imports.insert("com.microsoft".into(), 1);
    let a = graph.create_named_value("a", DataType::Float32, vec![]);
    let y = graph.create_named_value("y", DataType::Float32, vec![]);
    // Dynamic rows compile distinct shape variants of one native wire-weight node.
    graph.mark_value_shape_unknown(a);
    graph.mark_value_shape_unknown(y);
    let mut init = |name: &str, dtype, dims: Vec<usize>, bytes| {
        let value = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(onnx_runtime_ir::TensorData::from_raw(dtype, dims, bytes).into()),
        );
        value
    };
    let b = init("b", DataType::Uint8, vec![16, 4, 16], vec![0x98; 1024]);
    let scales = init(
        "scales",
        DataType::Float32,
        vec![16, 4],
        [0.125f32.to_le_bytes(); 64].concat(),
    );
    let mut node = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(a), Some(b), Some(scales)],
        vec![y],
    );
    node.domain = "com.microsoft".into();
    for (name, value) in [("K", 128), ("N", 16), ("bits", 4), ("block_size", 32)] {
        node.attributes
            .insert(name.into(), onnx_runtime_ir::Attribute::Int(value));
    }
    graph.add_input(a);
    graph.add_output(y);
    graph.insert_node(node);
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let memory =
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(memory, Default::default())
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
    let cpu: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = Executor::build(
        graph.clone(),
        Arc::new(WeightStore::new()),
        cpu.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    for shape in [vec![3, 128], vec![4, 128], vec![5, 128], vec![3, 128]] {
        let rows = shape[0];
        let input = Tensor::from_raw(
            DataType::Float32,
            shape,
            &[0.25f32.to_le_bytes(); 128].repeat(rows).concat(),
        )
        .unwrap();
        let output = executor.run(&[("a", &input)]).unwrap();
        assert_eq!(output[0].shape, [rows, 16]);
        assert_eq!(
            output[0].as_bytes(),
            &[2.0f32.to_le_bytes(); 16].repeat(rows).concat()
        );
        assert!(
            manager.process_used(Tier::Host) > 0,
            "execution must exercise real governed workspace"
        );
        assert_eq!(
            books.used(Tier::Host),
            manager.process_used(Tier::Host),
            "native wire weights must not create a retained reference pack or f32 expansion"
        );
    }
    assert!(
        executor.cache.stats().entries >= 3,
        "distinct resolved activation shapes must build separate kernels"
    );
    let mut peer = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_raw(
        DataType::Float32,
        vec![3, 128],
        &[0.25f32.to_le_bytes(); 384].concat(),
    )
    .unwrap();
    assert_eq!(
        peer.run(&[("a", &input)]).unwrap()[0].as_bytes(),
        &[2.0f32.to_le_bytes(); 48].concat()
    );
    assert_eq!(
        books.used(Tier::Host),
        manager.process_used(Tier::Host),
        "separate sessions borrow wire weights without retained reference packs"
    );
    drop(executor);
    assert_eq!(books.used(Tier::Host), manager.process_used(Tier::Host));
    assert_eq!(
        peer.run(&[("a", &input)]).unwrap()[0].as_bytes(),
        &[2.0f32.to_le_bytes(); 48].concat()
    );
    assert_eq!(
        books.used(Tier::Host),
        manager.process_used(Tier::Host),
        "other session teardown preserves native numerical execution and workspace ownership"
    );
    drop(peer);
    assert_eq!(books.used(Tier::Host), manager.process_used(Tier::Host));
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn apple_nbits_prefill_and_decode_share_one_dense_expansion() {
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    graph.opset_imports.insert("com.microsoft".into(), 1);
    let rows = graph.create_symbol(None);
    let a = graph.create_named_value(
        "a",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(33)],
    );
    let y = graph.create_named_value(
        "y",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(3)],
    );
    let mut init = |name: &str, dtype, dims: Vec<usize>, bytes| {
        let value = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(onnx_runtime_ir::TensorData::from_raw(dtype, dims, bytes).into()),
        );
        value
    };
    let b = init("b", DataType::Uint8, vec![3, 3, 8], vec![0x98; 72]);
    let scales = init(
        "scales",
        DataType::Float32,
        vec![3, 3],
        [0.125f32.to_le_bytes(); 9].concat(),
    );
    let groups = init(
        "groups",
        DataType::Int32,
        vec![33],
        (0..33i32).flat_map(|i| (i / 16).to_le_bytes()).collect(),
    );
    let mut node = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(a), Some(b), Some(scales), None, Some(groups)],
        vec![y],
    );
    node.domain = "com.microsoft".into();
    for (name, value) in [("K", 33), ("N", 3), ("bits", 4), ("block_size", 16)] {
        node.attributes
            .insert(name.into(), onnx_runtime_ir::Attribute::Int(value));
    }
    graph.add_input(a);
    graph.add_output(y);
    graph.insert_node(node);
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let memory =
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(memory, Default::default())
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
    let cpu: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = Executor::build(
        graph.clone(),
        Arc::new(WeightStore::new()),
        cpu.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    for rows in [3usize, 1, 5, 3] {
        let shape = vec![rows, 33];
        let mut expected_shape = shape[..shape.len() - 1].to_vec();
        expected_shape.push(3);
        let input = Tensor::from_raw(
            DataType::Float32,
            shape,
            &vec![0.25f32.to_le_bytes(); rows * 33].concat(),
        )
        .unwrap();
        let output = executor.run(&[("a", &input)]).unwrap();
        assert_eq!(output[0].shape, expected_shape);
        // Nibbles 8,9 with implicit zero 8 give sixteen ones over K=33.
        assert_eq!(
            output[0].as_bytes(),
            &vec![0.5f32.to_le_bytes(); rows * 3].concat()
        );
        assert_eq!(
            books.used(Tier::Host),
            396 + manager.process_used(Tier::Host),
            "prefill and decode must share one 33*3 f32 expansion"
        );
    }
    assert!(
        executor.cache.stats().entries >= 3,
        "distinct prefill/decode rows must build separate kernels"
    );
    let mut peer = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_raw(
        DataType::Float32,
        vec![1, 33],
        &[0.25f32.to_le_bytes(); 33].concat(),
    )
    .unwrap();
    assert_eq!(
        peer.run(&[("a", &input)]).unwrap()[0].as_bytes(),
        &[0.5f32.to_le_bytes(); 3].concat()
    );
    assert_eq!(
        books.used(Tier::Host),
        792 + manager.process_used(Tier::Host),
        "sessions must own distinct expansions"
    );
    drop(executor);
    assert_eq!(
        books.used(Tier::Host),
        396 + manager.process_used(Tier::Host)
    );
    drop(peer);
    assert_eq!(books.used(Tier::Host), manager.process_used(Tier::Host));
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

/// Shape-specialized kernels must be planned from their implementation promise,
/// including compressed projections absent from the old runtime op inventory.
fn streamed_workspace_graph() -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    graph
        .opset_imports
        .insert(onnx_runtime_ir::RUNTIME_DOMAIN.into(), 1);
    let rows = graph.create_symbol(None);
    let a = graph.create_named_value(
        "a",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(35)],
    );
    let y = graph.create_named_value(
        "y",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(13)],
    );
    let b = graph.create_named_value("b", DataType::Uint8, static_shape([13, 2, 17]));
    let mut packed = vec![0x22; 13 * 2 * 17];
    for block in packed.chunks_exact_mut(17) {
        block[0] = 127;
    }
    graph.set_initializer(
        b,
        WeightRef::Inline(
            onnx_runtime_ir::TensorData::from_raw(DataType::Uint8, vec![13, 2, 17], packed).into(),
        ),
    );
    let mut node = Node::new(
        NodeId(0),
        "BlockQuantizedMatMul",
        vec![Some(a), Some(b)],
        vec![y],
    );
    node.domain = onnx_runtime_ir::RUNTIME_DOMAIN.into();
    node.attributes
        .insert("K".into(), onnx_runtime_ir::Attribute::Int(35));
    node.attributes
        .insert("N".into(), onnx_runtime_ir::Attribute::Int(13));
    node.attributes.insert(
        "format".into(),
        onnx_runtime_ir::Attribute::String(b"mxfp4".to_vec()),
    );
    graph.add_input(a);
    graph.add_output(y);
    graph.insert_node(node);
    graph
}

fn zero_retention_cpu() -> CpuExecutionProvider {
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
        Default::default(),
        onnx_runtime_ep_cpu::CpuWeightCacheLimits {
            dense_bytes: 0,
            expert_bytes: 0,
        },
    )
    .unwrap();
    CpuExecutionProvider::initialized_with_resources(resources).unwrap()
}

#[test]
fn streamed_projection_deferred_prepare_and_run_use_the_declared_step_workspace() {
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let memory =
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
        memory,
        onnx_runtime_ep_cpu::CpuWeightCacheLimits {
            dense_bytes: 0,
            expert_bytes: 0,
        },
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = Executor::build(
        streamed_workspace_graph(),
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        executor.plan[0].workspace_planning,
        onnx_runtime_ep_api::WorkspacePlanning::Metadata
    );
    assert!(
        executor
            .workspace_node_locations()
            .iter()
            .any(|location| location.contains("BlockQuantizedMatMul"))
    );
    for rows in [1, 3, 1, 3] {
        let input = Tensor::from_raw(
            DataType::Float32,
            vec![rows, 35],
            &[0.25f32.to_le_bytes(); 35].repeat(rows).concat(),
        )
        .unwrap();
        let report = executor
            .prepare_with_device_bindings(&[("a", &input)], &mut [])
            .unwrap();
        assert!(
            report.require_complete().is_err(),
            "packed strides require live refinement"
        );
        let output = executor.run(&[("a", &input)]).unwrap();
        assert_eq!(output[0].shape, [rows, 13]);
        assert_eq!(
            output[0].as_bytes(),
            &[8.75f32.to_le_bytes(); 13].repeat(rows).concat()
        );
        assert_eq!(
            books.used(Tier::Host),
            manager.process_used(Tier::Host),
            "zero retention must fund only physical workspace backing"
        );
        assert!(
            manager.process_used(Tier::Host) > 0,
            "live refinement must admit real workspace"
        );
    }
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn streamed_moe_deferred_prepare_and_live_admission_reuse_workspace_across_shapes() {
    use onnx_runtime_ir::{Attribute, TensorData};
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    graph
        .opset_imports
        .insert(onnx_runtime_ir::RUNTIME_DOMAIN.into(), 1);
    let rows = graph.create_symbol(None);
    let a = graph.create_named_value(
        "a",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(32)],
    );
    let router = graph.create_named_value(
        "router",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(4)],
    );
    let y = graph.create_named_value(
        "y",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(32)],
    );
    let mut weight = |name: &str| {
        let id = graph.create_named_value(name, DataType::Uint8, static_shape([4, 32, 1, 17]));
        let mut bytes = vec![0x22; 4 * 32 * 17];
        for block in bytes.chunks_exact_mut(17) {
            block[0] = 127;
        }
        graph.set_initializer(
            id,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Uint8, vec![4, 32, 1, 17], bytes).into(),
            ),
        );
        id
    };
    let fc1 = weight("fc1");
    let fc2 = weight("fc2");
    let mut node = Node::new(
        NodeId(0),
        "BlockQuantizedMoE",
        vec![Some(a), Some(router), Some(fc1), None, Some(fc2)],
        vec![y],
    );
    node.domain = onnx_runtime_ir::RUNTIME_DOMAIN.into();
    for (name, value) in [
        ("fc1_format", Attribute::String(b"mxfp4".to_vec())),
        ("fc2_format", Attribute::String(b"mxfp4".to_vec())),
        ("block_layout_version", Attribute::Int(1)),
        ("activation_type", Attribute::String(b"identity".to_vec())),
        ("k", Attribute::Int(2)),
        ("normalize_routing_weights", Attribute::Int(1)),
    ] {
        node.attributes.insert(name.into(), value);
    }
    graph.add_input(a);
    graph.add_input(router);
    graph.add_output(y);
    graph.insert_node(node);
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let memory =
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
        memory,
        onnx_runtime_ep_cpu::CpuWeightCacheLimits {
            dense_bytes: 0,
            expert_bytes: 0,
        },
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        executor.plan[0].workspace_planning,
        onnx_runtime_ep_api::WorkspacePlanning::Metadata
    );
    assert!(
        executor
            .workspace_node_locations()
            .iter()
            .any(|location| location.contains("BlockQuantizedMoE"))
    );
    for rows in [1, 3, 1, 3] {
        let input = Tensor::from_f32(&[rows, 32], &vec![0.25; rows * 32]).unwrap();
        // Both chosen experts receive every row. Equal top-two logits make the
        // normalized route weights exactly 0.5, preserving an exact oracle.
        let router = Tensor::from_f32(&[rows, 4], &[4., 4., -4., -5.].repeat(rows)).unwrap();
        let inputs = [("a", &input), ("router", &router)];
        let before_prepare = books.used(Tier::Host);
        let report = executor
            .prepare_with_device_bindings(&inputs, &mut [])
            .unwrap();
        assert!(matches!(
            report,
            crate::WorkspacePreparationReport::Deferred { .. }
        ));
        assert_eq!(
            books.used(Tier::Host),
            before_prepare,
            "metadata-only preparation must not charge guessed packed storage"
        );
        let mut funded = None;
        let mut owner = None;
        for _ in 0..8 {
            let output = executor.run(&inputs).unwrap();
            assert_eq!(output[0].shape, [rows, 32]);
            assert_eq!(
                output[0].as_bytes(),
                &[256.0f32.to_le_bytes(); 32].repeat(rows).concat()
            );
            let used = books.used(Tier::Host);
            assert!(used > 0, "live execution must admit its complete workspace");
            assert_eq!(used, *funded.get_or_insert(used));
            let allocations = manager.snapshot().unwrap().allocations;
            assert_eq!(allocations.len(), 1);
            assert_eq!(
                allocations[0].identity,
                *owner.get_or_insert(allocations[0].identity)
            );
            assert_eq!(
                books.used(Tier::Host),
                manager.process_used(Tier::Host),
                "zero retention funds only workspace backing"
            );
        }
    }
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

struct WorkspaceDeclarationEp {
    capability_queries: AtomicUsize,
    cpu: CpuExecutionProvider,
    declares_none: bool,
}
impl ExecutionProvider for WorkspaceDeclarationEp {
    fn name(&self) -> &str {
        "workspace_declaration_test_ep"
    }
    fn device_type(&self) -> onnx_runtime_ir::DeviceType {
        onnx_runtime_ir::DeviceType::Cpu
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
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        self.capability_queries.fetch_add(1, Ordering::Relaxed);
        if !self.declares_none
            && shapes
                .iter()
                .flatten()
                .any(|dim| matches!(dim, Dim::Symbolic(_)))
        {
            return KernelMatch::unsupported(
                "test EP requires concrete shape for this claim; prepare a specialization",
            );
        }
        let mut result = self.cpu.supports_op(op, opset, shapes, dtypes, layouts);
        if self.declares_none
            && let KernelMatch::Supported {
                workspace_planning, ..
            } = &mut result
        {
            *workspace_planning = onnx_runtime_ep_api::WorkspacePlanning::None;
        }
        result
    }
    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        self.cpu.get_kernel(op, shapes, opset)
    }
    fn copy(
        &self,
        source: &DeviceBuffer,
        target: &mut DeviceBuffer,
        bytes: usize,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.copy(source, target, bytes)
    }
    fn copy_async(
        &self,
        source: &DeviceBuffer,
        target: &mut DeviceBuffer,
        bytes: usize,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::Fence> {
        self.cpu.copy_async(source, target, bytes)
    }
    fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.sync()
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
}

#[test]
fn symbolic_capability_decline_cannot_become_a_no_workspace_promise() {
    let ep = Arc::new(WorkspaceDeclarationEp {
        capability_queries: AtomicUsize::new(0),
        cpu: zero_retention_cpu(),
        declares_none: false,
    });
    let mut executor = Executor::build(
        streamed_workspace_graph(),
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        executor.plan[0].workspace_planning,
        onnx_runtime_ep_api::WorkspacePlanning::Metadata
    );
    let queries = ep.capability_queries.load(Ordering::Relaxed);
    assert!(
        queries > 0,
        "positive control: construction must query the EP"
    );
    assert!(!executor.workspace_node_locations().is_empty());
    let (positive, positive_allocations) = count_host_allocations(|| Box::new([1u8; 64]));
    std::hint::black_box(positive);
    assert!(
        positive_allocations > 0,
        "allocation probe must observe its positive control"
    );
    let (_, allocations) = count_host_allocations(|| {
        for _ in 0..4096 {
            std::hint::black_box(executor.workspace_node_locations());
        }
    });
    assert_eq!(
        allocations, 0,
        "decode's location gate must borrow the existing plan without allocation"
    );
    assert_eq!(
        ep.capability_queries.load(Ordering::Relaxed),
        queries,
        "location reads must not repeat capability work"
    );
    let input = Tensor::from_raw(
        DataType::Float32,
        vec![3, 35],
        &[0.25f32.to_le_bytes(); 105].concat(),
    )
    .unwrap();
    let report = executor
        .prepare_with_device_bindings(&[("a", &input)], &mut [])
        .unwrap();
    assert!(
        report.require_complete().is_err(),
        "a metadata declaration may defer live demand, never promise zero workspace"
    );
    assert_eq!(
        executor.run(&[("a", &input)]).unwrap()[0].to_vec_f32(),
        vec![8.75; 39]
    );
}

#[test]
fn a_false_no_workspace_declaration_is_rejected_before_late_allocation() {
    let ep = Arc::new(WorkspaceDeclarationEp {
        capability_queries: AtomicUsize::new(0),
        cpu: zero_retention_cpu(),
        declares_none: true,
    });
    let mut executor = Executor::build(
        streamed_workspace_graph(),
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_raw(
        DataType::Float32,
        vec![3, 35],
        &[0.25f32.to_le_bytes(); 105].concat(),
    )
    .unwrap();
    assert_eq!(
        executor
            .prepare_with_device_bindings(&[("a", &input)], &mut [])
            .unwrap()
            .require_complete()
            .unwrap()
            .step()
            .capacity
            .minimum(),
        0
    );
    let error = executor.run(&[("a", &input)]).unwrap_err().to_string();
    assert!(
        error.contains("declared no executor workspace")
            && error.contains("declare Metadata workspace planning"),
        "{error}"
    );
    assert!(executor.workspaces.active_mut().step.is_none());
}

#[derive(Debug)]
struct WorkspaceAccounting {
    inner: onnx_runtime_memory_governor::LedgerGovernor,
    claims: AtomicUsize,
    returns: AtomicUsize,
}

#[derive(Debug)]
struct WorkspaceCountingAuthority(Arc<WorkspaceAccounting>);

impl WorkspaceCountingAuthority {
    fn callbacks(&self) -> (usize, usize) {
        (
            self.0.claims.load(Ordering::Relaxed),
            self.0.returns.load(Ordering::Relaxed),
        )
    }
}

impl onnx_runtime_memory_governor::LeaseAccounting for WorkspaceAccounting {
    fn authority_id(&self) -> Option<onnx_runtime_memory_governor::MemoryAuthorityId> {
        Some(self.inner.authority_id(Tier::Host))
    }
    fn try_claim(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
    ) -> std::result::Result<(), onnx_runtime_memory_api::MemoryError> {
        self.claims.fetch_add(1, Ordering::Relaxed);
        onnx_runtime_memory_governor::LeaseAccounting::try_claim(
            self.inner.ledger().as_ref(),
            tier,
            bytes,
            role,
        )
    }
    fn release(&self, tier: Tier, bytes: u64) {
        self.returns.fetch_add(1, Ordering::Relaxed);
        onnx_runtime_memory_governor::LeaseAccounting::release(
            self.inner.ledger().as_ref(),
            tier,
            bytes,
        );
    }
}

/// Test-only observer around the real lease, without a second claim or a
/// forgotten inner owner. Warm assertions must observe range releases too.
#[derive(Debug)]
struct CountedWorkspaceRange {
    granted: std::sync::Mutex<onnx_runtime_memory_governor::MemoryLease>,
    books: Arc<WorkspaceAccounting>,
}
impl onnx_runtime_memory_governor::LeaseAccounting for CountedWorkspaceRange {
    fn authority_id(&self) -> Option<onnx_runtime_memory_governor::MemoryAuthorityId> {
        Some(self.books.inner.authority_id(Tier::Host))
    }
    fn try_claim(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
    ) -> std::result::Result<(), onnx_runtime_memory_api::MemoryError> {
        self.books.claims.fetch_add(1, Ordering::Relaxed);
        let mut granted = self.granted.lock().unwrap();
        assert_eq!(granted.tier(), tier);
        assert_eq!(granted.role(), role);
        granted.grow(bytes)
    }
    fn release(&self, tier: Tier, bytes: u64) {
        self.books.returns.fetch_add(1, Ordering::Relaxed);
        let mut granted = self.granted.lock().unwrap();
        assert_eq!(granted.tier(), tier);
        assert_eq!(granted.shrink(bytes), bytes);
    }
}

impl MemoryGovernor for WorkspaceCountingAuthority {
    fn authority_id(&self, tier: Tier) -> onnx_runtime_memory_governor::MemoryAuthorityId {
        self.0.inner.authority_id(tier)
    }
    fn pressure_registry(
        &self,
        tier: Tier,
    ) -> Option<onnx_runtime_memory_governor::PressureRegistry> {
        self.0.inner.pressure_registry(tier)
    }
    fn reserve(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: onnx_runtime_memory_governor::HolderId,
    ) -> std::result::Result<
        onnx_runtime_memory_governor::MemoryLease,
        onnx_runtime_memory_api::MemoryError,
    > {
        onnx_runtime_memory_governor::LeaseAccounting::try_claim(
            self.0.as_ref(),
            tier,
            bytes,
            role,
        )?;
        Ok(onnx_runtime_memory_governor::MemoryLease::new(
            tier,
            bytes,
            role,
            holder,
            self.0.clone(),
        ))
    }
    fn try_reserve_range(
        &self,
        tier: Tier,
        capacity: onnx_runtime_memory_governor::CapacityRange,
        role: MemoryRole,
        holder: onnx_runtime_memory_governor::HolderId,
    ) -> std::result::Result<
        Option<onnx_runtime_memory_governor::MemoryLease>,
        onnx_runtime_memory_api::MemoryError,
    > {
        self.0.claims.fetch_add(1, Ordering::Relaxed);
        let granted = self
            .0
            .inner
            .try_reserve_range(tier, capacity, role, holder)?
            .expect("reference ledger supports atomic ranges");
        let bytes = granted.bytes();
        Ok(Some(onnx_runtime_memory_governor::MemoryLease::new(
            tier,
            bytes,
            role,
            holder,
            Arc::new(CountedWorkspaceRange {
                granted: std::sync::Mutex::new(granted),
                books: self.0.clone(),
            }),
        )))
    }
    fn available(&self, tier: Tier) -> u64 {
        self.0.inner.available(tier)
    }
    fn used(&self, tier: Tier) -> u64 {
        self.0.inner.used(tier)
    }
}

fn completed_workspace_fixture(
    expose_registry: bool,
) -> (
    Executor,
    Arc<DeferredValidationEp>,
    Arc<WorkspaceCountingAuthority>,
    onnx_runtime_memory_governor::ProcessMemoryManager,
) {
    completed_workspace_fixture_with_demand(expose_registry, false)
}
fn completed_dynamic_workspace_fixture(
    expose_registry: bool,
) -> (
    Executor,
    Arc<DeferredValidationEp>,
    Arc<WorkspaceCountingAuthority>,
    onnx_runtime_memory_governor::ProcessMemoryManager,
) {
    completed_workspace_fixture_with_demand(expose_registry, true)
}
fn completed_workspace_fixture_with_demand(
    expose_registry: bool,
    runtime_workspace_demand: bool,
) -> (
    Executor,
    Arc<DeferredValidationEp>,
    Arc<WorkspaceCountingAuthority>,
    onnx_runtime_memory_governor::ProcessMemoryManager,
) {
    use onnx_runtime_memory_api::DeviceKey;
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 4096, 0)),
        claims: AtomicUsize::new(0),
        returns: AtomicUsize::new(0),
    })));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(19))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool)
    .unwrap();
    let mut ep = DeferredValidationEp::new();
    ep.runtime_workspace_demand = runtime_workspace_demand;
    ep.cpu = CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    ep.workspace_bytes.store(32, Ordering::Relaxed);
    ep.workspace_registry = expose_registry.then(|| books.pressure_registry(Tier::Host).unwrap());
    ep.fail_next.store(false, Ordering::Relaxed);
    let ep = Arc::new(ep);
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let elements = graph.create_symbol(None);
    let input = graph.create_named_value("input", DataType::Float32, vec![Dim::Symbolic(elements)]);
    let output =
        graph.create_named_value("output", DataType::Float32, vec![Dim::Symbolic(elements)]);
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "DeferredValidation",
        vec![Some(input)],
        vec![output],
    ));
    let executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    (executor, ep, books, manager)
}

fn completed_workspace_input(elements: usize) -> Tensor {
    Tensor::from_raw(
        DataType::Float32,
        vec![elements],
        &vec![3.0f32; elements]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

#[test]
fn completed_workspace_warm_runs_retain_original_owner_and_charge() {
    let (mut executor, ep, books, manager) = completed_workspace_fixture(true);
    let input = completed_workspace_input(2);
    let mut identity = None;
    let before = books.callbacks();
    for iteration in 0..8 {
        let before_sync = ep.sync_calls.load(Ordering::Relaxed);
        assert_eq!(
            executor.run(&[("input", &input)]).unwrap()[0].as_bytes(),
            input.as_bytes()
        );
        let used_syncs = ep.sync_calls.load(Ordering::Relaxed) - before_sync;
        if iteration > 0 {
            assert_eq!(
                used_syncs, 1,
                "only the existing request completion boundary"
            );
        }
        let allocations = manager.snapshot().unwrap().allocations;
        assert_eq!(allocations.len(), 1);
        assert_eq!(
            *identity.get_or_insert(allocations[0].identity),
            allocations[0].identity
        );
        assert_eq!(books.used(Tier::Host), 64);
        assert_eq!(manager.process_used(Tier::Host), 64);
        assert_eq!(
            ep.workspace_allocations.load(Ordering::Relaxed),
            1,
            "iteration {iteration}"
        );
        assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 0);
        assert_eq!(ep.workspace_registry_calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            books.callbacks(),
            (before.0 + 1, before.1),
            "warm fitting runs must make zero issuer callbacks, including zero-byte calls"
        );
    }
    drop(executor);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn completed_workspace_pressure_releases_idle_but_cannot_take_active_owner() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    let input = completed_workspace_input(2);
    executor.run(&[("input", &input)]).unwrap();
    let registry = ep.workspace_registry.as_ref().unwrap();
    assert_eq!(registry.reclaim(0).unwrap(), 0);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 0);
    executor.restore_completed_workspaces();
    assert_eq!(registry.reclaim(1).unwrap(), 0);
    assert_eq!(books.used(Tier::Host), 64);
    executor.release_workspaces().unwrap();
    assert_eq!(registry.reclaim(1).unwrap(), 64);
    assert_eq!(books.used(Tier::Host), 0);
    executor.run(&[("input", &input)]).unwrap();
    assert_eq!(ep.workspace_allocations.load(Ordering::Relaxed), 2);
    assert_eq!(books.used(Tier::Host), 64);
    drop(executor);
    assert_eq!(registry.reclaim(1).unwrap(), 0);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn completed_workspace_growth_replaces_only_the_lane_capacity() {
    let (mut executor, ep, books, manager) = completed_workspace_fixture(true);
    for (elements, expected_capacity, allocations) in [(2, 64, 1), (4, 128, 2), (1, 128, 2)] {
        let input = completed_workspace_input(elements);
        executor.run(&[("input", &input)]).unwrap();
        assert_eq!(books.used(Tier::Host), expected_capacity);
        assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
        assert_eq!(
            ep.workspace_allocations.load(Ordering::Relaxed),
            allocations
        );
    }
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    drop(executor);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn completed_workspace_deferred_binding_run_retires_without_new_sync() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    let mut bindings = vec![
        executor
            .allocate_device_binding("input".into(), None, DataType::Float32, vec![2], vec![2])
            .unwrap(),
        executor
            .allocate_device_output_binding("output".into(), DataType::Float32, vec![2], vec![2])
            .unwrap(),
    ];
    bindings[0]
        .write_bytes(0, completed_workspace_input(2).as_bytes())
        .unwrap();
    executor
        .prepare_with_device_bindings(&[], &mut bindings)
        .unwrap()
        .require_complete()
        .unwrap();
    let syncs = ep.sync_calls.load(Ordering::Relaxed);
    executor
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();
    assert_eq!(ep.sync_calls.load(Ordering::Relaxed), syncs);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    assert_eq!(books.used(Tier::Host), 0);
    assert!(matches!(
        executor.workspaces.reuse,
        WorkspaceReuse::Uninitialized
    ));
}

#[test]
fn completed_workspace_failed_validation_cannot_publish_idle_owner() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    ep.fail_next.store(true, Ordering::Relaxed);
    let error = executor
        .run(&[("input", &completed_workspace_input(2))])
        .unwrap_err();
    assert!(error.to_string().contains("0x40"), "{error}");
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    assert_eq!(books.used(Tier::Host), 0);
    assert!(executor.workspaces.reuse.take().is_none());
}

#[test]
fn completed_workspace_installed_capture_is_never_pressure_idle() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    executor
        .run(&[("input", &completed_workspace_input(2))])
        .unwrap();
    executor.restore_completed_workspaces();
    executor.slot_capture[0].device_graph_token = Some(DeviceGraphToken::new(
        executor.graph_owner,
        DeviceGraphSlot::Primary,
        1,
    ));
    executor.release_workspaces().unwrap();
    assert!(executor.workspaces.active_mut().step.is_some());
    assert_eq!(
        ep.workspace_registry.as_ref().unwrap().reclaim(1).unwrap(),
        0
    );
    assert_eq!(books.used(Tier::Host), 64);
    executor.slot_capture[0].device_graph_token = None;
    executor.release_workspaces().unwrap();
    assert_eq!(
        ep.workspace_registry.as_ref().unwrap().reclaim(1).unwrap(),
        64
    );
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn completed_workspace_restore_and_pressure_have_one_owner() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    let input = completed_workspace_input(2);
    for _ in 0..16 {
        executor.run(&[("input", &input)]).unwrap();
        let reuse = &executor.workspaces.reuse;
        let registry = ep.workspace_registry.as_ref().unwrap();
        let (owner, reclaimed) = std::thread::scope(|scope| {
            let take = scope.spawn(|| reuse.take());
            let pressure = scope.spawn(|| registry.reclaim(1).unwrap());
            (take.join().unwrap(), pressure.join().unwrap())
        });
        if let Some(owner) = owner {
            assert_eq!(reclaimed, 0);
            assert_eq!(books.used(Tier::Host), 64);
            ep.deallocate_workspace(owner.step.unwrap().buffer).unwrap();
        } else {
            assert_eq!(reclaimed, 64);
        }
        assert_eq!(books.used(Tier::Host), 0);
    }
}

#[test]
fn completed_workspace_no_pressure_capability_keeps_original_retirement() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(false);
    let input = completed_workspace_input(2);
    for _ in 0..3 {
        executor.run(&[("input", &input)]).unwrap();
    }
    assert_eq!(ep.workspace_registry_calls.load(Ordering::Relaxed), 1);
    assert_eq!(ep.workspace_allocations.load(Ordering::Relaxed), 3);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 3);
    assert!(matches!(
        executor.workspaces.reuse,
        WorkspaceReuse::Disabled
    ));
    // The underlying CPU pool, rather than the executor, still retains charge.
    assert_eq!(books.used(Tier::Host), 64);
}

#[test]
fn completed_workspace_zero_requirement_never_enrolls_or_allocates() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    ep.workspace_bytes.store(0, Ordering::Relaxed);
    let before = books.callbacks();
    executor
        .run(&[("input", &completed_workspace_input(2))])
        .unwrap();
    assert_eq!(ep.workspace_registry_calls.load(Ordering::Relaxed), 0);
    assert_eq!(books.callbacks(), before);
    assert_eq!(ep.workspace_allocations.load(Ordering::Relaxed), 0);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 0);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn completed_workspace_failed_release_is_not_retried_or_refunded() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    executor
        .run(&[("input", &completed_workspace_input(2))])
        .unwrap();
    ep.fail_workspace_release.store(true, Ordering::Relaxed);
    let registry = ep.workspace_registry.as_ref().unwrap();
    let error = registry.reclaim(1).unwrap_err();
    assert!(
        error.to_string().contains("workspace release failure"),
        "{error}"
    );
    assert_eq!(books.used(Tier::Host), 64);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    assert_eq!(registry.reclaim(1).unwrap(), 0);
    drop(executor);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    assert_eq!(books.used(Tier::Host), 64);
}

#[test]
fn completed_workspace_preparation_without_execution_stays_active_until_drop() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    executor
        .prepare_with_device_bindings(&[("input", &completed_workspace_input(2))], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    assert!(executor.workspaces.active_mut().step.is_some());
    assert_eq!(
        ep.workspace_registry.as_ref().unwrap().reclaim(1).unwrap(),
        0
    );
    assert_eq!(books.used(Tier::Host), 64);
    drop(executor);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn completed_workspace_capture_refuses_prepare_growth_until_all_slots_retire() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    executor
        .run(&[("input", &completed_workspace_input(2))])
        .unwrap();
    executor.restore_completed_workspaces();
    let original = executor
        .workspaces
        .active_mut()
        .step
        .as_ref()
        .unwrap()
        .buffer
        .as_ptr();
    executor.slot_capture[1].device_graph_token = Some(DeviceGraphToken::new(
        executor.graph_owner,
        DeviceGraphSlot::Verify,
        1,
    ));
    let bigger = completed_workspace_input(4);
    let error = executor
        .prepare_with_device_bindings(&[("input", &bigger)], &mut [])
        .unwrap_err();
    assert!(error.to_string().contains("reset_device_graph"), "{error}");
    assert_eq!(
        executor
            .workspaces
            .active_mut()
            .step
            .as_ref()
            .unwrap()
            .buffer
            .as_ptr(),
        original
    );
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 0);
    assert_eq!(books.used(Tier::Host), 64);
    executor.slot_capture[1].device_graph_token = None;
    assert_eq!(
        executor
            .prepare_with_device_bindings(&[("input", &bigger)], &mut [])
            .unwrap()
            .require_complete()
            .unwrap()
            .step()
            .capacity
            .minimum(),
        128
    );
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    assert_eq!(books.used(Tier::Host), 128);
}

#[test]
fn completed_workspace_capture_refuses_eager_growth_and_alignment_changes() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    executor
        .run(&[("input", &completed_workspace_input(2))])
        .unwrap();
    executor.restore_completed_workspaces();
    let original = executor
        .workspaces
        .active_mut()
        .step
        .as_ref()
        .unwrap()
        .buffer
        .as_ptr();
    executor.slot_capture[0].device_graph_token = Some(DeviceGraphToken::new(
        executor.graph_owner,
        DeviceGraphSlot::Primary,
        1,
    ));
    let error = executor
        .run(&[("input", &completed_workspace_input(4))])
        .unwrap_err();
    assert!(
        error.to_string().contains("installed device graph"),
        "{error}"
    );
    assert_eq!(
        executor
            .workspaces
            .active_mut()
            .step
            .as_ref()
            .unwrap()
            .buffer
            .as_ptr(),
        original
    );
    let alignment = executor
        .workspaces
        .active_mut()
        .step
        .as_ref()
        .unwrap()
        .alignment
        * 2;
    let error = WorkspaceReplacement::for_captures(&executor.slot_capture)
        .check(
            executor.workspaces.active_mut().step.as_ref(),
            WorkspaceRequirement {
                capacity: onnx_runtime_ep_api::CapacityRange::exact(64),
                alignment,
                lifetime: WorkspaceLifetime::StepScoped,
            },
        )
        .unwrap_err();
    assert!(error.to_string().contains("aligned to"), "{error}");
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 0);
    assert_eq!(books.used(Tier::Host), 64);
    executor.slot_capture[0].device_graph_token = None;
    executor
        .run(&[("input", &completed_workspace_input(4))])
        .unwrap();
    assert_eq!(books.used(Tier::Host), 128);
}

struct OutputWorkspaceProbeEp {
    deferred: bool,
    failure: Arc<AtomicU8>,
    cpu: CpuExecutionProvider,
    plans: Arc<std::sync::Mutex<Vec<Vec<OutputMetadata<'static>>>>>,
}
struct OutputWorkspaceProbeKernel {
    deferred: bool,
    failure: Arc<AtomicU8>,
    origin: AtomicUsize,
    slots: Vec<bool>,
    plans: Arc<std::sync::Mutex<Vec<Vec<OutputMetadata<'static>>>>>,
}
impl OutputWorkspaceProbeKernel {
    fn bytes(&self, outputs: &[OutputMetadata<'_>]) -> onnx_runtime_ep_api::Result<u64> {
        if outputs.len() != self.slots.len() {
            return Err(EpError::KernelFailed(
                "workspace output positions were compressed".into(),
            ));
        }
        let mut bytes = 0;
        for (index, (present, output)) in self.slots.iter().zip(outputs).enumerate() {
            match (present, output) {
                (false, OutputMetadata::Absent) => {}
                (true, OutputMetadata::Tensor { shape, .. }) => {
                    bytes += shape.iter().product::<usize>() as u64 * 8
                }
                _ => {
                    return Err(EpError::KernelFailed(format!(
                        "workspace output #{index}: expected presence {present}, received {output:?}; slots={:?}; bind an exact output extent before preparation",
                        self.slots
                    )));
                }
            }
        }
        Ok(bytes)
    }
}
impl Kernel for OutputWorkspaceProbeKernel {
    fn workspace_requirement(
        &self,
        _: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspacePreparation> {
        if self.deferred {
            return Ok(onnx_runtime_ep_api::WorkspacePreparation::Deferred);
        }
        let bytes = self.bytes(outputs)?;
        self.plans.lock().unwrap().push(
            outputs
                .iter()
                .cloned()
                .map(OutputMetadata::into_owned)
                .collect(),
        );
        Ok(onnx_runtime_ep_api::WorkspacePreparation::Ready(
            WorkspaceRequirement {
                capacity: onnx_runtime_ep_api::CapacityRange::exact(bytes),
                alignment: 8,
                ..WorkspaceRequirement::NONE
            },
        ))
    }
    fn workspace_requirement_for_execution(
        &self,
        _: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        facts: &[OutputMetadata<'_>],
        cached: Option<onnx_runtime_ep_api::WorkspacePreparation>,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceExecutionPreparation> {
        if self
            .failure
            .compare_exchange(1, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Err(EpError::KernelFailed(
                "forced output workspace planning failure; retry with valid bindings".into(),
            ));
        }
        if !self.deferred {
            return match cached {
                Some(preparation) => preparation,
                None => self.workspace_requirement(metadata, facts)?,
            }
            .require_ready()
            .map(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready);
        }
        assert!(
            !outputs.is_empty(),
            "deferred native planner must receive actual output storage"
        );
        let actual = outputs
            .iter()
            .map(OutputMetadata::from_view)
            .collect::<Vec<_>>();
        assert_eq!(actual, facts);
        let output = outputs.iter().find(|output| !output.is_absent()).unwrap();
        self.origin.store(
            output.data.0 as usize + output.byte_offset,
            Ordering::Relaxed,
        );
        self.plans.lock().unwrap().push(
            actual
                .iter()
                .cloned()
                .map(OutputMetadata::into_owned)
                .collect(),
        );
        Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(
            WorkspaceRequirement {
                capacity: onnx_runtime_ep_api::CapacityRange::exact(self.bytes(&actual)?),
                alignment: 8,
                ..WorkspaceRequirement::NONE
            },
        ))
    }
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> onnx_runtime_ep_api::Result<()> {
        Err(EpError::KernelFailed(
            "output-bound probe requires prepared workspace".into(),
        ))
    }
    fn execute_in_context(
        &self,
        _: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> onnx_runtime_ep_api::Result<()> {
        let workspace = kernel_execution_context.workspace();

        if self
            .failure
            .compare_exchange(2, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Err(EpError::KernelFailed(
                "forced output kernel execution failure; retry the request".into(),
            ));
        }
        if self
            .failure
            .compare_exchange(3, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            panic!("forced output kernel panic");
        }
        if self.deferred {
            let output = outputs.iter().find(|output| !output.is_absent()).unwrap();
            assert_eq!(
                self.origin.load(Ordering::Relaxed),
                output.data.0 as usize + output.byte_offset
            );
        }
        let facts = outputs
            .iter()
            .map(OutputMetadata::from_view)
            .collect::<Vec<_>>();
        let bytes = self.bytes(&facts)?;
        assert!(workspace.is_some_and(|workspace| workspace.bytes() as u64 >= bytes));
        for output in outputs.iter_mut().filter(|output| !output.is_absent()) {
            let bytes = output.byte_size();
            // SAFETY: this fixture receives exclusive, contiguous Host outputs.
            unsafe { std::ptr::write_bytes(output.data_ptr_mut::<u8>(), 0x5A, bytes) };
        }
        Ok(())
    }
}
struct PrefixBoundOutputKernel {
    inner: OutputWorkspaceProbeKernel,
    final_requirement: std::sync::Mutex<Option<WorkspaceRequirement>>,
    warmed: AtomicBool,
}
impl Kernel for PrefixBoundOutputKernel {
    fn workspace_requirement(
        &self,
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspacePreparation> {
        Ok(onnx_runtime_ep_api::WorkspacePreparation::Deferred)
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        facts: &[OutputMetadata<'_>],
        cached: Option<onnx_runtime_ep_api::WorkspacePreparation>,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceExecutionPreparation> {
        let requirement = self
            .inner
            .workspace_requirement_for_execution(inputs, outputs, metadata, facts, cached)?
            .require_ready()?;
        if self.warmed.load(Ordering::Relaxed) {
            return Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(
                requirement,
            ));
        }
        *self.final_requirement.lock().unwrap() = Some(requirement);
        Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Bind(
            WorkspaceRequirement {
                capacity: onnx_runtime_ep_api::CapacityRange::exact(
                    requirement.capacity.minimum() / 2,
                ),
                ..requirement
            },
        ))
    }
    fn workspace_requirement_for_bound_execution(
        &self,
        binding: Option<WorkspaceView>,
    ) -> onnx_runtime_ep_api::Result<WorkspaceRequirement> {
        let final_requirement = self.final_requirement.lock().unwrap().unwrap();
        assert!(binding.is_some_and(|view| view.bytes() as u64 >= final_requirement.capacity.minimum() / 2));
        if self
            .inner
            .failure
            .compare_exchange(7, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Err(EpError::KernelFailed(
                "forced bound workspace planning failure; retry preparation".into(),
            ));
        }
        // Ask the existing allocator injection to reject the second admission.
        let _ = self
            .inner
            .failure
            .compare_exchange(8, 4, Ordering::SeqCst, Ordering::SeqCst);
        Ok(final_requirement)
    }
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> onnx_runtime_ep_api::Result<()> {
        panic!("bound probe requires caller workspace")
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> onnx_runtime_ep_api::Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.inner.execute_in_context(
            inputs,
            outputs,
            kernel_execution_context.for_workspace(workspace),
        )?;
        self.warmed.store(true, Ordering::Relaxed);
        Ok(())
    }
}

#[test]
fn bound_workspace_session_retries_failures_and_reuses_final_root_capacity() {
    use onnx_runtime_memory_api::DeviceKey;
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 4096, 0)),
        claims: AtomicUsize::new(0),
        returns: AtomicUsize::new(0),
    })));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(19))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let ep = Arc::new(OutputWorkspaceProbeEp {
        failure: Default::default(),
        deferred: true,
        cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([3]));
    graph.add_output(output);
    let mut node = Node::new(NodeId(0), "OutputWorkspaceProbe", vec![], vec![output]);
    node.attributes
        .insert("bound_workspace".into(), Attribute::Int(1));
    graph.insert_node(node);
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    for (failure, expected) in [
        (7, "bound workspace planning failure"),
        (8, "workspace admission failure"),
    ] {
        ep.failure.store(failure, Ordering::SeqCst);
        let message = executor.run(&[]).unwrap_err().to_string();
        assert!(message.contains(expected), "{message}");
    }
    assert_eq!(executor.run(&[]).unwrap()[0].as_bytes(), &[0x5A; 12]);
    let callbacks = books.callbacks();
    ep.failure.store(7, Ordering::SeqCst);
    for _ in 0..8 {
        assert_eq!(executor.run(&[]).unwrap()[0].as_bytes(), &[0x5A; 12]);
    }
    assert_eq!(
        ep.failure.load(Ordering::SeqCst),
        7,
        "warm Ready must skip the bound hook"
    );
    assert_eq!(books.callbacks(), callbacks);
    drop(executor);
    pool.trim_idle(4096).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

impl ExecutionProvider for OutputWorkspaceProbeEp {
    fn name(&self) -> &str {
        "output_workspace_probe"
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
        if matches!(node.op_type.as_str(), "Attention" | "OutputWorkspaceProbe") {
            KernelMatch::Supported {
                workspace_planning: onnx_runtime_ep_api::WorkspacePlanning::Metadata,
                cost: Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous(); node.output_values().count()],
            }
        } else {
            self.cpu.supports_op(node, opset, shapes, dtypes, layouts)
        }
    }
    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        if matches!(node.op_type.as_str(), "Attention" | "OutputWorkspaceProbe") {
            let kernel = OutputWorkspaceProbeKernel {
                deferred: self.deferred
                    && node.attr("workspace_known").and_then(Attribute::as_int) != Some(1),
                failure: self.failure.clone(),
                origin: AtomicUsize::new(0),
                slots: node.outputs.iter().map(Option::is_some).collect(),
                plans: self.plans.clone(),
            };
            if node.attr("bound_workspace").and_then(Attribute::as_int) == Some(1) {
                Ok(Box::new(PrefixBoundOutputKernel {
                    inner: kernel,
                    final_requirement: Default::default(),
                    warmed: AtomicBool::new(false),
                }))
            } else {
                Ok(Box::new(kernel))
            }
        } else {
            self.cpu.get_kernel(node, shapes, opset)
        }
    }
    fn allocate(
        &self,
        bytes: usize,
        alignment: usize,
    ) -> onnx_runtime_ep_api::Result<DeviceBuffer> {
        self.cpu.allocate(bytes, alignment)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.deallocate(buffer)?;
        if self
            .failure
            .compare_exchange(9, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Err(EpError::KernelFailed(
                "forced parked buffer deallocation error".into(),
            ));
        }
        Ok(())
    }
    fn allocate_workspace(
        &self,
        capacity: onnx_runtime_ep_api::CapacityRange,
        alignment: usize,
        role: MemoryRole,
    ) -> onnx_runtime_ep_api::Result<WorkspaceAllocation> {
        if self
            .failure
            .compare_exchange(4, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Err(EpError::KernelFailed(
                "forced output workspace admission failure; retry with available capacity".into(),
            ));
        }
        self.cpu.allocate_workspace(capacity, alignment, role)
    }
    fn deallocate_workspace(&self, owner: WorkspaceAllocation) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.deallocate_workspace(owner)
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
    ) -> onnx_runtime_ep_api::Result<Fence> {
        self.cpu.copy_async(src, dst, bytes)
    }
    fn copy_from_host(
        &self,
        src: &[u8],
        dst: &mut DeviceBuffer,
    ) -> onnx_runtime_ep_api::Result<()> {
        if self
            .failure
            .compare_exchange(5, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Err(EpError::KernelFailed(
                "forced input upload failure; retry the request".into(),
            ));
        }
        if self
            .failure
            .compare_exchange(6, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            panic!("forced input upload panic");
        }
        self.cpu.copy_from_host(src, dst)
    }
    fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
        self.cpu.sync()
    }
}

#[test]
fn deferred_workspace_strict_prepare_keeps_partial_collection_without_poisoning_eager_execution() {
    let ep = Arc::new(OutputWorkspaceProbeEp {
        failure: Default::default(),
        deferred: true,
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([3]));
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "OutputWorkspaceProbe",
        vec![],
        vec![output],
    ));
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let error = executor
        .prepare_with_device_bindings(&[], &mut [])
        .unwrap()
        .require_complete()
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("node #0") && error.contains("live tensor bindings"),
        "{error}"
    );
    assert_deferred_collection(&executor);
    assert!(executor.workspaces.active_mut().step.is_none());
    assert!(executor.workspaces.active_mut().persistent.is_none());
    for _ in 0..3 {
        assert_eq!(executor.run(&[]).unwrap()[0].as_bytes(), &[0x5A; 12]);
    }
    assert_eq!(ep.plans.lock().unwrap().len(), 3);
    assert_deferred_collection(&executor);
}

#[test]
fn output_workspace_metadata_tracks_physical_bindings_and_memo() {
    let ep = Arc::new(OutputWorkspaceProbeEp {
        failure: Default::default(),
        deferred: false,
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1]));
    let cache = graph.create_named_value("cache", DataType::Float32, static_shape([1, 1, 2, 4]));
    graph.add_input(input);
    graph.add_output(y);
    graph.add_output(cache);
    graph.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(input)],
        vec![y, cache],
    ));
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        executor.graph.node(NodeId(0)).outputs,
        vec![Some(y), Some(cache)]
    );
    let input = Tensor::from_f32(&[2], &[1., 2.]).unwrap();
    for capacity in [4, 8, 4] {
        let mut bindings = vec![
            executor
                .allocate_device_output_binding(
                    "cache".into(),
                    DataType::Float32,
                    vec![1, 1, capacity, 4],
                    vec![1, 1, 2, 4],
                )
                .unwrap(),
        ];
        let requirement = executor
            .prepare_with_device_bindings(&[("input", &input)], &mut bindings)
            .unwrap()
            .require_complete()
            .unwrap();
        assert_eq!(
            requirement.step().capacity.minimum(),
            8 + capacity as u64 * 32
        );
        let plans = ep.plans.lock().unwrap().len();
        assert_eq!(
            executor
                .prepare_with_device_bindings(&[("input", &input)], &mut bindings)
                .unwrap()
                .require_complete()
                .unwrap()
                .step()
                .capacity
                .minimum(),
            requirement.step().capacity.minimum()
        );
        assert_eq!(
            ep.plans.lock().unwrap().len(),
            plans,
            "unchanged output facts must hit the preparation memo"
        );
        executor
            .run_with_device_bindings(&[("input", &input)], &mut bindings)
            .unwrap();
        assert!(
            bindings[0]
                .read_bytes()
                .unwrap()
                .iter()
                .all(|byte| *byte == 0x5A)
        );
        let expected = vec![
            OutputMetadata::tensor(DataType::Float32, &[1]).into_owned(),
            OutputMetadata::tensor(DataType::Float32, &[1, 1, capacity, 4]).into_owned(),
        ];
        assert_eq!(ep.plans.lock().unwrap().last(), Some(&expected));
    }
}

#[test]
fn output_workspace_metadata_matches_lowered_trailing_outputs() {
    let ep = Arc::new(OutputWorkspaceProbeEp {
        failure: Default::default(),
        deferred: false,
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3]));
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "OutputWorkspaceProbe", vec![], vec![y]);
    node.outputs = vec![Some(y), None, None];
    graph.insert_node(node);
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        executor
            .prepare_with_device_bindings(&[], &mut [])
            .unwrap()
            .require_complete()
            .unwrap()
            .step()
            .capacity
            .minimum(),
        24
    );
    assert_eq!(executor.run(&[]).unwrap()[0].as_bytes(), &[0x5A; 12]);
    assert_eq!(
        ep.plans.lock().unwrap().last().unwrap().as_slice(),
        &[OutputMetadata::tensor(DataType::Float32, &[3])]
    );
}

#[test]
fn output_workspace_metadata_reaches_nested_control_flow_preparation() {
    let ep = Arc::new(OutputWorkspaceProbeEp {
        failure: Default::default(),
        deferred: false,
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        plans: Default::default(),
    });
    let mut child = Graph::new();
    let value = child.create_named_value("child_output", DataType::Float32, static_shape([3]));
    child.add_output(value);
    let mut node = Node::new(NodeId(0), "OutputWorkspaceProbe", vec![], vec![value]);
    node.outputs = vec![Some(value), None];
    child.insert_node(node);
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([3]));
    graph.add_input(condition);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    graph
        .subgraphs
        .insert((NodeId(0), "then_branch".into()), child.clone());
    graph
        .subgraphs
        .insert((NodeId(0), "else_branch".into()), child);
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    for condition in [0, 1] {
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[condition]).unwrap();
        assert_eq!(
            executor
                .prepare_with_device_bindings(&[("condition", &condition)], &mut [])
                .unwrap()
                .require_complete()
                .unwrap()
                .step()
                .capacity
                .minimum(),
            24
        );
        assert_eq!(
            executor.run(&[("condition", &condition)]).unwrap()[0].as_bytes(),
            &[0x5A; 12]
        );
    }
    assert!(
        ep.plans
            .lock()
            .unwrap()
            .iter()
            .all(|facts| facts == &[OutputMetadata::tensor(DataType::Float32, &[3])])
    );
}

#[test]
fn workspace_capture_pins_use_existing_lane_without_issuer_callbacks() {
    let (mut executor, _ep, books, _manager) = completed_workspace_fixture(true);
    let input = completed_workspace_input(2);
    executor
        .prepare_with_device_bindings(&[("input", &input)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    let callbacks = books.callbacks();
    let first = executor.workspace_capture_resources().unwrap();
    assert_eq!(first.len(), 1);
    let prepared = executor.workspaces.active_mut().step.as_ref().unwrap();
    assert!(
        first[0]
            .workspace_span()
            .unwrap()
            .covers(prepared.buffer.as_ptr() as usize, prepared.bytes)
    );
    let installed = first.clone();
    let provisional = executor.workspace_capture_resources().unwrap();
    let prepared = executor.workspaces.active_mut().step.as_ref().unwrap();
    assert_eq!(
        prepared.buffer.bound_owner().unwrap().outstanding_views(),
        2
    );
    drop(first);
    drop(provisional);
    assert_eq!(
        prepared.buffer.bound_owner().unwrap().outstanding_views(),
        1
    );
    drop(installed);
    assert_eq!(
        prepared.buffer.bound_owner().unwrap().outstanding_views(),
        0
    );
    assert_eq!(books.callbacks(), callbacks);
    assert_eq!(books.used(Tier::Host), 64);
    drop(executor);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn workspace_capture_default_cannot_silently_discard_real_pins() {
    let (mut executor, ep, _books, _manager) = completed_workspace_fixture(true);
    executor
        .prepare_with_device_bindings(&[("input", &completed_workspace_input(2))], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    let resources = executor.workspace_capture_resources().unwrap();
    let error = ep
        .begin_owned_device_graph_capture(
            executor.graph_owner,
            DeviceGraphSlot::Primary,
            None,
            &[],
            resources,
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("implement begin_owned_device_graph_capture"),
        "{error}"
    );
    assert_eq!(
        executor
            .workspaces
            .active_mut()
            .step
            .as_ref()
            .unwrap()
            .buffer
            .bound_owner()
            .unwrap()
            .outstanding_views(),
        0
    );
}

#[test]
fn workspace_capture_cannot_claim_a_loaned_parent_owner() {
    let (mut executor, _ep, _books, _manager) = completed_workspace_fixture(true);
    executor.parent_workspace_policy = Some(ParentWorkspacePolicy {
        replacement: WorkspaceReplacement::Allowed,
        floors: Default::default(),
    });
    let error = executor.workspace_capture_resources().err().unwrap();
    assert!(error.to_string().contains("parent executor"));
    executor.parent_workspace_policy = None;
}

#[test]
fn workspace_capture_cannot_silently_skip_unpinned_raw_backing() {
    let (mut executor, _ep, _books, _manager) = completed_workspace_fixture(true);
    let mut backing = [0u8; 64];
    // SAFETY: this scoped backing remains live and exclusive until the test
    // removes the borrowed lane; it is never handed to provider deallocation.
    let buffer = unsafe {
        DeviceBuffer::from_borrowed_mut_parts(
            backing.as_mut_ptr().cast(),
            onnx_runtime_ir::DeviceId::cpu(),
            backing.len(),
            1,
        )
    }
    .unwrap();
    executor.workspaces.active_mut().step = Some(PreparedWorkspace {
        buffer: WorkspaceAllocation::new(buffer),
        bytes: 64,
        alignment: 1,
    });
    let error = executor.workspace_capture_resources().err().unwrap();
    assert!(error.to_string().contains("binding-owned workspace"));
    drop(executor.workspaces.active_mut().step.take());
}

#[test]
fn output_backings_survive_workspace_planning_admission_execution_errors_and_unwinding() {
    use onnx_runtime_memory_api::{DeviceAllocator, DeviceKey, HostAllocator, MemoryError};
    use std::ptr::NonNull;

    #[derive(Debug, Default)]
    struct Allocations {
        inner: HostAllocator,
        live: AtomicUsize,
        allocated: AtomicUsize,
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
            let pointer = self.inner.allocate(bytes, align)?;
            self.live.fetch_add(1, Ordering::SeqCst);
            self.allocated.fetch_add(1, Ordering::SeqCst);
            Ok(pointer)
        }
        unsafe fn release(
            &self,
            pointer: NonNull<u8>,
            bytes: usize,
            align: usize,
        ) -> onnx_runtime_memory_api::AllocationReleaseOutcome {
            self.live.fetch_sub(1, Ordering::SeqCst);
            unsafe { self.inner.release(pointer, bytes, align) }
        }
    }
    for stage in 1..=4 {
        let allocations = Arc::new(Allocations::default());
        let mut cpu = CpuExecutionProvider::new()
            .unwrap()
            .with_memory(allocations.clone())
            .unwrap();
        cpu.initialize(&EpConfig::default()).unwrap();
        let ep = Arc::new(OutputWorkspaceProbeEp {
            deferred: true,
            failure: Arc::new(AtomicU8::new(stage)),
            cpu,
            plans: Default::default(),
        });
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 17);
        let outputs = ["left", "right"].map(|name| {
            let value = graph.create_named_value(name, DataType::Float32, static_shape([3]));
            graph.add_output(value);
            value
        });
        graph.insert_node(Node::new(
            NodeId(0),
            "OutputWorkspaceProbe",
            vec![],
            outputs.to_vec(),
        ));
        let mut executor = Executor::build(
            graph,
            Arc::new(WeightStore::new()),
            ep.clone(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        executor
            .size_buffers(&executor.resolve_all(&HashMap::new()).unwrap())
            .unwrap();
        let origins = outputs.map(|value| executor.buffers[&value].as_ptr() as usize);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| executor.run(&[])));
        if stage == 3 {
            assert!(outcome.is_err(), "the unwind positive control must panic");
        } else {
            let error = outcome.unwrap().unwrap_err().to_string();
            assert!(error.contains("forced output"), "stage {stage}: {error}");
        }
        for (value, origin) in outputs.into_iter().zip(origins) {
            assert_eq!(
                executor
                    .buffers
                    .get(&value)
                    .map(|buffer| buffer.as_ptr() as usize),
                Some(origin),
                "stage {stage} must preserve the real output allocation owner"
            );
        }
        assert!(
            allocations.allocated.load(Ordering::SeqCst) >= 2,
            "the leak positive control allocated nothing"
        );
        if stage != 3 {
            let recovered = executor.run(&[]).unwrap();
            assert_eq!(recovered.len(), 2);
            for output in recovered {
                assert_eq!(output.as_bytes(), &[0x5a; 12]);
            }
        }
        drop(executor);
        drop(ep);
        assert_eq!(
            allocations.live.load(Ordering::SeqCst),
            0,
            "stage {stage} leaked allocation ownership"
        );
    }
}

fn run_storage_fixture(stage: u8) -> (Executor, Arc<OutputWorkspaceProbeEp>, ValueId, ValueId) {
    let ep = Arc::new(OutputWorkspaceProbeEp {
        deferred: false,
        failure: Arc::new(AtomicU8::new(stage)),
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let first = graph.create_named_value("first", DataType::Float32, static_shape([64]));
    let second = graph.create_named_value("second", DataType::Float32, static_shape([64]));
    graph.add_input(first);
    graph.add_input(second);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([3]));
    graph.insert_node(Node::new(
        NodeId(0),
        "OutputWorkspaceProbe",
        vec![Some(first)],
        vec![output],
    ));
    graph.add_output(output);
    // Graph outputs cannot borrow read-only caller storage, so this input must
    // take the upload path after `first` qualified for zero-copy borrowing.
    graph.add_output(second);
    let executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    (executor, ep, first, second)
}

#[test]
fn input_upload_failure_or_panic_never_publishes_partial_borrowed_handles() {
    for stage in [5, 6] {
        let (mut executor, _, first, second) = run_storage_fixture(stage);
        let a = Tensor::from_f32(&[64], &[1.; 64]).unwrap();
        let b = Tensor::from_f32(&[64], &[2.; 64]).unwrap();
        assert!(
            (a.as_bytes().as_ptr() as usize).is_multiple_of(TensorLayout::contiguous().alignment),
            "the positive control must qualify for zero-copy borrowing"
        );
        let inputs = [("first", &a), ("second", &b)];
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| executor.run(&inputs)));
        if stage == 5 {
            assert!(
                result
                    .unwrap()
                    .unwrap_err()
                    .to_string()
                    .contains("forced input upload failure")
            );
        } else {
            assert!(result.is_err(), "the unwind positive control must panic");
        }
        assert!(
            executor.parked_input_buffers.is_empty(),
            "a later upload failure left an earlier input loan installed"
        );
        for value in [first, second] {
            assert!(!executor.buffers[&value].is_borrowed());
        }
        assert_ne!(
            executor.buffers[&first].as_ptr().cast::<u8>(),
            a.as_bytes().as_ptr()
        );
        if stage == 5 {
            let recovered = executor.run(&inputs).unwrap();
            assert_eq!(recovered[0].as_bytes(), &[0x5a; 12]);
            assert_eq!(recovered[1].as_bytes(), b.as_bytes());
            assert!(executor.parked_input_buffers.is_empty());
        }
    }
}

#[test]
fn run_storage_preparation_preserves_backing_without_uploading_inputs_or_running_kernels() {
    let (mut executor, ep, first, second) = run_storage_fixture(5);
    let resolved = executor.resolve_all(&HashMap::new()).unwrap();
    executor.size_buffers(&resolved).unwrap();
    ep.cpu
        .copy_from_host(&[0xa5; 256], executor.buffers.get_mut(&first).unwrap())
        .unwrap();
    let origins = [first, second].map(|value| executor.buffers[&value].as_ptr() as usize);
    for _ in 0..3 {
        executor
            .prepare_run_storage(&ExternalBindings::default(), &resolved, None)
            .unwrap();
        assert_eq!(
            [first, second].map(|value| executor.buffers[&value].as_ptr() as usize),
            origins
        );
        assert!(executor.parked_input_buffers.is_empty());
        assert_eq!(
            ep.failure.load(Ordering::SeqCst),
            5,
            "storage-only prep unexpectedly attempted upload"
        );
        assert!(ep.plans.lock().unwrap().is_empty());
    }
    let mut bytes = [0u8; 256];
    ep.cpu
        .copy_to_host(&executor.buffers[&first], &mut bytes)
        .unwrap();
    assert_eq!(bytes, [0xa5; 256]);
}

#[test]
fn run_storage_preparation_excludes_real_external_input_backing() {
    let (mut executor, ep, first, second) = run_storage_fixture(5);
    let resolved = executor.resolve_all(&HashMap::new()).unwrap();
    executor.size_buffers(&resolved).unwrap();
    let second_origin = executor.buffers[&second].as_ptr() as usize;
    let mut backing = [9f32; 64];
    let mut external = ExternalBindings::default();
    external.inputs.insert(
        first,
        ExternalValue {
            backing_source: None,
            dtype: DataType::Float32,
            shape: vec![64],
            accepts_subshape: false,
            strides: None,
            fixed_stride_shape: None,
            ptr: backing.as_mut_ptr() as usize,
            len: size_of_val(&backing),
            alignment: align_of::<f32>(),
            device: onnx_runtime_ir::DeviceId::cpu(),
        },
    );
    executor
        .prepare_run_storage(&external, &resolved, None)
        .unwrap();
    assert!(
        !executor.buffers.contains_key(&first),
        "an externally bound input must not acquire a shadow allocation"
    );
    assert_eq!(executor.buffers[&second].as_ptr() as usize, second_origin);
    assert_eq!(external.inputs[&first].ptr, backing.as_mut_ptr() as usize);
    assert_eq!(backing, [9.; 64]);
    assert_eq!(ep.failure.load(Ordering::SeqCst), 5);
    assert!(executor.parked_input_buffers.is_empty());
}

#[path = "../workspace_loan_tests.rs"]
mod workspace_loan_tests;

#[path = "../workspace_report_tests.rs"]
mod workspace_report_tests;

#[path = "../workspace_completion_tests.rs"]
mod workspace_completion_tests;

#[path = "../workspace_lane_tests.rs"]
mod workspace_lane_tests;

#[test]
fn shape_evolution_separates_positive_growth_from_unknown_capture_policy() {
    let mut graph = Graph::new();
    let growing = graph.create_symbol(None);
    let declared = graph.create_symbol(None);
    graph.inference_symbol_floor = Some(2);
    let opaque = graph.create_symbol(None);
    graph.symbol_opaque.push(opaque);
    let untraced = graph.create_symbol(None);
    let derived = graph.create_symbol(None);
    graph.symbol_derivations.push((derived, growing));
    let alias = graph.create_symbol(None);
    graph.symbol_unifications.push((alias, derived));
    let past = graph.create_named_value(
        "past_key",
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(1),
            Dim::Symbolic(growing),
            Dim::Static(8),
        ],
    );
    graph.add_input(past);
    let input = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(1)]);
    let output = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(1)]);
    let node = Node::new(NodeId(0), "Relu", vec![Some(input)], vec![output]);
    let classifier = ShapeEvolutionClassifier::new(&graph, &HashSet::new());
    let denylist = compute_capture_growing_symbols(&graph);
    let failsafe = compute_not_pinned_symbols(&graph);
    assert_eq!(
        classifier.facts(&graph, &node, &failsafe).evolution,
        ShapeEvolution::Stable
    );
    for symbol in [growing, derived, alias] {
        graph.value_mut(input).set_shape(vec![Dim::Symbolic(symbol)]);
        assert_eq!(
            classifier.facts(&graph, &node, &denylist).evolution,
            ShapeEvolution::Growing
        );
        graph.value_mut(input).set_shape(vec![Dim::Static(1)]);
        graph.value_mut(output).set_shape(vec![Dim::Symbolic(symbol)]);
        assert_eq!(
            classifier.facts(&graph, &node, &failsafe).evolution,
            ShapeEvolution::Growing
        );
        graph.value_mut(output).set_shape(vec![Dim::Static(1)]);
    }
    for symbol in [opaque, untraced] {
        graph.value_mut(input).set_shape(vec![Dim::Symbolic(symbol)]);
        assert_eq!(
            classifier.facts(&graph, &node, &denylist).evolution,
            ShapeEvolution::Unknown
        );
        assert!(!classifier.facts(&graph, &node, &failsafe).capture_eligible);
    }
    graph.value_mut(input).set_shape(vec![Dim::Symbolic(untraced)]);
    assert!(
        classifier.facts(&graph, &node, &denylist).capture_eligible,
        "Denylist capture policy must not become a positive growth proof"
    );
    graph.value_mut(input).set_shape(vec![Dim::Symbolic(declared)]);
    assert_eq!(
        classifier.facts(&graph, &node, &failsafe).evolution,
        ShapeEvolution::Stable
    );
    graph.mark_value_shape_unknown(input);
    assert_eq!(
        classifier.facts(&graph, &node, &denylist).evolution,
        ShapeEvolution::Unknown
    );
}

#[test]
fn capacity_pinning_changes_shape_facts_without_changing_concrete_shapes() {
    let mut graph = Graph::new();
    let growing = graph.create_symbol(None);
    let past = graph.create_named_value(
        "past_key",
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(1),
            Dim::Symbolic(growing),
            Dim::Static(8),
        ],
    );
    graph.add_input(past);
    let output = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(1)]);
    let node = Node::new(NodeId(0), "Shape", vec![Some(past)], vec![output]);
    let before = ShapeEvolutionClassifier::new(&graph, &HashSet::new()).facts(
        &graph,
        &node,
        &compute_not_pinned_symbols(&graph),
    );
    assert_eq!(before.evolution, ShapeEvolution::Growing);
    assert!(!before.capture_eligible);
    let pinned = HashSet::from([growing]);
    let after = ShapeEvolutionClassifier::new(&graph, &pinned).facts(
        &graph,
        &node,
        &compute_not_pinned_symbols_excluding(&graph, &pinned),
    );
    assert_eq!(after.evolution, ShapeEvolution::Stable);
    assert!(after.capture_eligible);
    let shape = vec![vec![1, 1, 16, 8]];
    let before_key = KernelKey::new(0, shape.clone(), before);
    let after_key = KernelKey::new(0, shape, after);
    assert_ne!(before_key, after_key);
}

#[test]
fn kernel_cache_and_prebinding_require_exact_cold_shape_facts() {
    let ep = CpuExecutionProvider::new().unwrap();
    let config = ExecutorArtifactConfig::issue(
        ep.executor_artifact_policy().unwrap(),
        issue_executor_instance_id().unwrap(),
    )
    .unwrap();
    let mut readiness = ProviderArtifactReadiness::at_epoch_for_test(0);
    let mut cache = KernelCache::default();
    let node = Node::new(NodeId(0), "Relu", vec![Some(ValueId(0))], vec![ValueId(1)]);
    let shapes = [vec![1]];
    let compile = |cache: &mut KernelCache, readiness: &mut ProviderArtifactReadiness, facts| {
        cache
            .get_or_create(
                NodeId(0),
                &node,
                &shapes,
                &[DataType::Float32],
                &[false],
                &[None],
                17,
                facts,
                config,
                readiness,
                &ep,
                [None; DeviceGraphSlot::COUNT],
                None,
            )
            .unwrap()
            .1
    };
    let stable = KernelShapeFacts {
        evolution: ShapeEvolution::Stable,
        capture_eligible: true,
    };
    let growing = KernelShapeFacts {
        evolution: ShapeEvolution::Growing,
        capture_eligible: false,
    };
    let first = compile(&mut cache, &mut readiness, stable);
    assert!(cache.get_prebound(&first, &shapes, stable).is_some());
    assert!(!cache.has_prebound(&first, &shapes, growing));
    assert!(cache.get_prebound(&first, &shapes, growing).is_none());
    let second = compile(&mut cache, &mut readiness, growing);
    assert_ne!(first, second);
    assert!(cache.has_prebound(&second, &shapes, growing));
    let unknown = KernelShapeFacts::default();
    assert!(!cache.has_prebound(&second, &shapes, unknown));
    let third = compile(&mut cache, &mut readiness, unknown);
    assert_ne!(second, third);
    assert!(cache.get_prebound(&third, &shapes, unknown).is_some());
    let changed_policy = KernelShapeFacts {
        capture_eligible: true,
        ..unknown
    };
    assert!(!cache.has_prebound(&third, &shapes, changed_policy));
    let fourth = compile(&mut cache, &mut readiness, changed_policy);
    assert_ne!(third, fourth);
    assert_eq!(cache.stats().misses, 4);
}

#[path = "../workspace_context_tests.rs"]
mod workspace_context_tests;

#[test]
fn stft_frames_share_one_prepared_peak_and_scalar_lengths_refine_before_dispatch() {
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    for scalar_only in [false, true] {
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64,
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
        let ep = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 17);
        let signal = graph.create_named_value("signal", DataType::Float32, static_shape([1, 8, 1]));
        let step = graph.create_named_value("step", DataType::Int64, static_shape([]));
        graph.add_input(signal);
        graph.add_input(step);
        if scalar_only {
            let length = graph.create_named_value("length", DataType::Int64, static_shape([]));
            graph.add_input(length);
            let output = graph.create_named_value("spectrum", DataType::Float32, vec![]);
            graph.add_output(output);
            let mut node = Node::new(
                NodeId(0),
                "STFT",
                vec![Some(signal), Some(step), None, Some(length)],
                vec![output],
            );
            node.attributes
                .insert("onesided".into(), onnx_runtime_ir::Attribute::Int(0));
            graph.insert_node(node);
        } else {
            for (id, n) in [(0, 3), (1, 4)] {
                let window = graph.create_named_value(
                    format!("window{n}"),
                    DataType::Float32,
                    static_shape([n]),
                );
                let output = graph.create_named_value(
                    format!("spectrum{n}"),
                    DataType::Float32,
                    static_shape([1, 3, n, 2]),
                );
                graph.add_input(window);
                graph.add_output(output);
                let mut node = Node::new(
                    NodeId(id),
                    "STFT",
                    vec![Some(signal), Some(step), Some(window)],
                    vec![output],
                );
                node.attributes
                    .insert("onesided".into(), onnx_runtime_ir::Attribute::Int(0));
                graph.insert_node(node);
            }
        }
        let mut executor = Executor::build(
            graph,
            Arc::new(WeightStore::new()),
            ep,
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let floats = |shape, count| {
            Tensor::from_raw(
                DataType::Float32,
                shape,
                &[1f32.to_le_bytes(); 8][..count].concat(),
            )
            .unwrap()
        };
        let signal = floats(vec![1, 8, 1], 8);
        let step = Tensor::from_raw(DataType::Int64, vec![], &2i64.to_le_bytes()).unwrap();
        let w3 = floats(vec![3], 3);
        let w4 = floats(vec![4], 4);
        let mut identity = None;
        for n in [3i64, 4, 3, 4] {
            let length = Tensor::from_raw(DataType::Int64, vec![], &n.to_le_bytes()).unwrap();
            let mut inputs = vec![("signal", &signal), ("step", &step)];
            if scalar_only {
                inputs.push(("length", &length));
                assert!(
                    executor
                        .prepare_with_device_bindings(&inputs, &mut [])
                        .unwrap()
                        .require_complete()
                        .is_err(),
                    "runtime scalar must not enter the metadata-only plan"
                );
            } else {
                inputs.extend([("window3", &w3), ("window4", &w4)]);
                let peak = executor
                    .prepare_with_device_bindings(&inputs, &mut [])
                    .unwrap()
                    .require_complete()
                    .unwrap();
                assert_eq!(
                    peak.step().capacity.minimum(),
                    64,
                    "max(48,64), not sum or signal length"
                );
            }
            let outputs = executor.run(&inputs).unwrap();
            assert_eq!(outputs.len(), if scalar_only { 1 } else { 2 });
            for (index, output) in outputs.iter().enumerate() {
                let width = if scalar_only { n as usize } else { index + 3 };
                assert_eq!(output.shape, [1, 3, width, 2]);
                for frame in output.try_as_slice_f32().unwrap().chunks_exact(width * 2) {
                    assert!((frame[0] - width as f32).abs() < 1e-4);
                    assert!(frame[1..].iter().all(|v| v.abs() < 1e-4));
                }
            }
            let snapshot = manager.snapshot().unwrap();
            assert_eq!(snapshot.allocations.len(), 1);
            // Scalar 3 -> 4 grows once; thereafter both lengths reuse the peak.
            if !scalar_only || n == 4 {
                let expected = identity.get_or_insert(snapshot.allocations[0].identity);
                assert_eq!(snapshot.allocations[0].identity, *expected);
                assert_eq!(books.used(Tier::Host), 64);
            }
        }
        drop(executor);
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[test]
fn captured_external_initializer_skips_materialization_from_the_first_branch_run() {
    let path = weightstream_tmp_dir().join("control_flow_shared_bank.bin");
    let values: Vec<f32> = (0..129).map(|index| index as f32 - 32.).collect();
    std::fs::write(&path, f32_le(&values)).unwrap();
    let mut weights = WeightStore::new();
    weights.map_external(&path).unwrap();
    let weights = Arc::new(weights);
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let bank = graph.create_named_value("bank", DataType::Float32, static_shape([values.len()]));
    graph.set_initializer(
        bank,
        WeightRef::External {
            path: path.clone(),
            offset: 0,
            length: values.len() * 4,
            dtype: DataType::Float32,
            dims: vec![values.len()],
        },
    );
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    graph.add_input(condition);
    let output =
        graph.create_named_value("output", DataType::Float32, static_shape([values.len()]));
    graph.add_output(output);
    let node = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    for name in ["then_branch", "else_branch"] {
        let mut body = Graph::new();
        let captured =
            body.create_named_value("bank", DataType::Float32, static_shape([values.len()]));
        let out = body.create_named_value(
            "child_output",
            DataType::Float32,
            static_shape([values.len()]),
        );
        body.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(captured)],
            vec![out],
        ));
        body.add_output(out);
        graph.subgraphs.insert((node, name.into()), body);
    }
    let ep = auto_detect_cpu_ep().unwrap();
    let mut executor = Executor::build(
        graph,
        weights.clone(),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let resolved: FastMap<_, _> = [(bank, vec![values.len()])].into_iter().collect();
    let external = ExternalBindings::default();
    // Positive control: the former capture-materialization path really copies
    // this bank; pointer checks below would catch retaining that path.
    let copied = executor.value_tensor(bank, &resolved, &external).unwrap();
    let source = weights
        .bytes(&executor.graph.initializers()[&bank])
        .unwrap()
        .as_ptr();
    assert_ne!(copied.as_bytes().as_ptr(), source);
    assert_eq!(copied.as_bytes().len(), values.len() * 4);
    for name in ["then_branch", "else_branch"] {
        let prepared = executor
            .prepare_subgraph(node, name, &resolved, &HashMap::new(), &external)
            .unwrap();
        assert!(
            prepared.captures.is_empty(),
            "immutable bank never enters the copying path, including the first call"
        );
        let child = &executor.subgraph_execs[&prepared.key];
        assert!(Arc::ptr_eq(&child.weights, &weights));
        assert!(Arc::ptr_eq(&child.ep, &ep));
    }
    let expected: Vec<f32> = values.iter().map(|value| value.max(0.)).collect();
    for predicate in [1, 0, 1, 0] {
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[predicate]).unwrap();
        assert_eq!(
            executor.run(&[("condition", &condition)]).unwrap()[0].to_vec_f32(),
            expected
        );
        for child in executor.subgraph_execs.values() {
            for plan in &child.compiled {
                let (id, weight) = plan
                    .exec
                    .graph
                    .initializers()
                    .iter()
                    .find(|(id, _)| plan.exec.graph.value(**id).name.as_deref() == Some("bank"))
                    .unwrap();
                assert_eq!(plan.exec.weights.bytes(weight).unwrap().as_ptr(), source);
                assert!(plan.exec.buffers[id].is_borrowed());
                assert_eq!(plan.exec.buffers[id].as_ptr() as *const u8, source);
            }
        }
    }
    assert_eq!(
        executor.control_flow_stats.subgraph_runs, 4,
        "do not broaden If memoization"
    );
    drop(executor);
    drop(weights);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn captured_external_initializer_is_shared_in_loop_and_scan() {
    let path = weightstream_tmp_dir().join("control_flow_loop_scan_bank.bin");
    std::fs::write(&path, f32_le(&[1., 2.])).unwrap();
    let mut store = WeightStore::new();
    store.map_external(&path).unwrap();
    let weights = Arc::new(store);
    for op in ["Loop", "Scan"] {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 24);
        let bank = graph.create_named_value("bank", DataType::Float32, static_shape([2]));
        graph.set_initializer(
            bank,
            WeightRef::External {
                path: path.clone(),
                offset: 0,
                length: 8,
                dtype: DataType::Float32,
                dims: vec![2],
            },
        );
        let mut body = Graph::new();
        if op == "Loop" {
            for (name, dtype) in [("iteration", DataType::Int64), ("continue", DataType::Bool)] {
                let input = body.create_named_value(name, dtype, static_shape([]));
                body.add_input(input);
            }
            body.add_output(body.inputs()[1]);
        }
        let value = body.create_named_value("value", DataType::Float32, static_shape([2]));
        body.add_input(value);
        let capture = body.create_named_value("bank", DataType::Float32, static_shape([2]));
        let sum = body.create_named_value("sum", DataType::Float32, static_shape([2]));
        body.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(value), Some(capture)],
            vec![sum],
        ));
        body.add_output(sum);
        let input_shape = if op == "Loop" { vec![2] } else { vec![3, 2] };
        let input = graph.create_named_value(
            "input",
            DataType::Float32,
            static_shape(input_shape.clone()),
        );
        graph.add_input(input);
        let mut inputs = Vec::new();
        if op == "Loop" {
            for (name, dtype, bytes) in [
                ("trip_count", DataType::Int64, 3i64.to_le_bytes().to_vec()),
                ("condition", DataType::Bool, vec![1]),
            ] {
                let id = graph.create_named_value(name, dtype, static_shape([]));
                graph.set_initializer(
                    id,
                    WeightRef::Inline(
                        onnx_runtime_ir::TensorData::from_raw(dtype, vec![], bytes).into(),
                    ),
                );
                inputs.push(Some(id));
            }
        }
        inputs.push(Some(input));
        let output = graph.create_named_value(
            "output",
            DataType::Float32,
            static_shape(input_shape.clone()),
        );
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), op, inputs, vec![output]);
        if op == "Scan" {
            node.attributes
                .insert("num_scan_inputs".into(), Attribute::Int(1));
        }
        let node = graph.insert_node(node);
        graph.subgraphs.insert((node, "body".into()), body);
        let ep = auto_detect_cpu_ep().unwrap();
        let mut executor = Executor::build(
            graph,
            weights.clone(),
            ep.clone(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let source = weights
            .bytes(&executor.graph.initializers()[&bank])
            .unwrap()
            .as_ptr();
        let input =
            Tensor::from_f32(&input_shape, &vec![0.; input_shape.iter().product()]).unwrap();
        let expected = if op == "Loop" {
            vec![3., 6.]
        } else {
            vec![1., 2., 1., 2., 1., 2.]
        };
        for run in 1..=2 {
            assert_eq!(
                executor.run(&[("input", &input)]).unwrap()[0].to_vec_f32(),
                expected,
                "{op}"
            );
            let child = &executor.subgraph_execs[&(node, "body".into())];
            assert!(
                child.capture_names.is_empty(),
                "{op} bank is not a run-scoped capture"
            );
            assert!(Arc::ptr_eq(&child.weights, &weights));
            assert!(Arc::ptr_eq(&child.ep, &ep));
            assert_eq!(child.stats().runs, run * 3, "{op} executes every iteration");
            for plan in &child.compiled {
                let (id, weight) = plan
                    .exec
                    .graph
                    .initializers()
                    .iter()
                    .find(|(id, _)| plan.exec.graph.value(**id).name.as_deref() == Some("bank"))
                    .unwrap();
                assert_eq!(plan.exec.weights.bytes(weight).unwrap().as_ptr(), source);
                assert!(plan.exec.buffers[id].is_borrowed());
                assert_eq!(plan.exec.buffers[id].as_ptr() as *const u8, source);
            }
        }
    }
    drop(weights);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn run_input_scope_restores_borrowed_storage_after_kernel_error_or_unwind() {
    for stage in [2, 3] {
        let (mut executor, _, first, second) = run_storage_fixture(stage);
        let a = Tensor::from_f32(&[64], &[1.; 64]).unwrap();
        let b = Tensor::from_f32(&[64], &[2.; 64]).unwrap();
        assert!(
            (a.as_bytes().as_ptr() as usize).is_multiple_of(TensorLayout::contiguous().alignment)
        );
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            executor.run(&[("first", &a), ("second", &b)])
        }));
        if stage == 3 {
            let panic = outcome.expect_err("injected kernel panic must unwind");
            assert_eq!(
                panic.downcast_ref::<&str>(),
                Some(&"forced output kernel panic")
            );
        } else {
            assert!(
                outcome
                    .unwrap()
                    .unwrap_err()
                    .to_string()
                    .contains("forced output kernel execution failure")
            );
        }
        assert!(
            executor.parked_input_buffers.is_empty(),
            "stage {stage}: every caller-backed loan must end before unwinding reaches the caller"
        );
        for value in [first, second] {
            assert!(!executor.buffers[&value].is_borrowed());
        }
        assert_ne!(
            executor.buffers[&first].as_ptr().cast::<u8>(),
            a.as_bytes().as_ptr()
        );
        assert!(matches!(
            executor.workspace_completion,
            WorkspaceCompletion::Pending
        ));
        drop(a);
        drop(b);
        let a = Tensor::from_f32(&[64], &[3.; 64]).unwrap();
        let b = Tensor::from_f32(&[64], &[4.; 64]).unwrap();
        let outputs = executor.run(&[("first", &a), ("second", &b)]).unwrap();
        assert_eq!(outputs[0].as_bytes(), &[0x5a; 12]);
        assert_eq!(outputs[1].as_bytes(), b.as_bytes());
        assert!(executor.parked_input_buffers.is_empty());
    }
}

#[test]
fn nested_kernel_unwind_restores_parent_and_child_input_loans() {
    let ep = Arc::new(OutputWorkspaceProbeEp {
        deferred: false,
        failure: Arc::new(AtomicU8::new(3)),
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([64]));
    graph.add_input(input);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    graph.set_initializer(
        condition,
        WeightRef::Inline(
            onnx_runtime_ir::TensorData::from_raw(DataType::Bool, vec![], vec![1]).into(),
        ),
    );
    let output = graph.create_named_value("output", DataType::Float32, static_shape([3]));
    graph.add_output(output);
    let node = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    for name in ["then_branch", "else_branch"] {
        let mut body = Graph::new();
        let capture = body.create_named_value("input", DataType::Float32, static_shape([64]));
        let out = body.create_named_value("child_output", DataType::Float32, static_shape([3]));
        body.insert_node(Node::new(
            NodeId(0),
            "OutputWorkspaceProbe",
            vec![Some(capture)],
            vec![out],
        ));
        body.add_output(out);
        graph.subgraphs.insert((node, name.into()), body);
    }
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let tensor = Tensor::from_f32(&[64], &[1.; 64]).unwrap();
    assert!(
        (tensor.as_bytes().as_ptr() as usize).is_multiple_of(TensorLayout::contiguous().alignment)
    );
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        executor.run(&[("input", &tensor)])
    }));
    assert!(outcome.is_err(), "nested kernel must execute and unwind");
    assert!(executor.parked_input_buffers.is_empty());
    assert!(!executor.buffers[&input].is_borrowed());
    let child = &executor.subgraph_execs[&(node, "then_branch".into())];
    assert_eq!(
        child.compiled.len(),
        1,
        "must reach the actual child executor"
    );
    let nested = &child.compiled[0].exec;
    assert!(nested.parked_input_buffers.is_empty());
    assert!(!nested.buffers[&nested.input_index["input"]].is_borrowed());
    assert!(nested.parent_workspace_policy.is_none());
    assert!(matches!(
        nested.workspace_completion,
        WorkspaceCompletion::Pending
    ));
    drop(tensor);
    let next = Tensor::from_f32(&[64], &[2.; 64]).unwrap();
    assert_eq!(
        executor.run(&[("input", &next)]).unwrap()[0].as_bytes(),
        &[0x5a; 12]
    );
}

#[test]
fn input_loan_cleanup_drains_all_aliases_even_after_provider_deallocation_error() {
    let (mut executor, ep, first, second) = run_storage_fixture(0);
    let resolved = executor.resolve_all(&HashMap::new()).unwrap();
    executor.size_buffers(&resolved).unwrap();
    let a = Tensor::from_f32(&[64], &[1.; 64]).unwrap();
    let b = Tensor::from_f32(&[64], &[2.; 64]).unwrap();
    let mut originals = HashMap::new();
    for (vid, tensor) in [(first, &a), (second, &b)] {
        let slot = executor.buffers.get_mut(&vid).unwrap();
        originals.insert(vid, slot.as_ptr());
        // SAFETY: both caller tensors outlive cleanup, these handles are
        // read-only and non-owning, and their owned buffers are parked below.
        let borrowed = unsafe {
            DeviceBuffer::from_borrowed_parts(
                tensor.as_bytes().as_ptr() as *mut std::ffi::c_void,
                slot.device(),
                tensor.as_bytes().len(),
                TensorLayout::contiguous().alignment,
            )
        };
        let owned = std::mem::replace(slot, borrowed);
        executor.parked_input_buffers.push((vid, owned));
    }
    // A sequence operation may replace a borrowed slot with a new owned buffer.
    // Cleanup must preserve the replacement and free the parked original.
    let replacement = ep
        .allocate(b.as_bytes().len(), TensorLayout::contiguous().alignment)
        .unwrap();
    let replacement_ptr = replacement.as_ptr();
    let borrowed = executor.buffers.insert(second, replacement).unwrap();
    assert!(borrowed.is_borrowed());
    ep.failure.store(9, Ordering::SeqCst);
    let error = executor.unbind_borrowed_inputs().unwrap_err().to_string();
    assert!(
        error.contains("forced parked buffer deallocation error")
            && error.contains("second")
            && error.contains("output_workspace_probe")
            && error.contains("inspect the provider allocator"),
        "{error}"
    );
    assert_eq!(
        ep.failure.load(Ordering::SeqCst),
        0,
        "the fallible provider callback must actually execute"
    );
    assert!(
        executor.parked_input_buffers.is_empty(),
        "a callback error must not leave later loans installed"
    );
    assert_eq!(executor.buffers[&first].as_ptr(), originals[&first]);
    assert_eq!(executor.buffers[&second].as_ptr(), replacement_ptr);
    for vid in [first, second] {
        assert!(!executor.buffers[&vid].is_borrowed());
    }
    executor.unbind_borrowed_inputs().unwrap();
}

#[test]
fn temporary_external_inputs_forget_addresses_after_planning_execution_errors_and_panic() {
    for stage in [1, 2, 3, 4] {
        let mut cpu = CpuExecutionProvider::new().unwrap();
        cpu.initialize(&EpConfig::default()).unwrap();
        let failure = Arc::new(AtomicU8::new(stage));
        let ep = Arc::new(OutputWorkspaceProbeEp {
            deferred: true,
            failure: failure.clone(),
            cpu,
            plans: Default::default(),
        });
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 17);
        let input = graph.create_named_value("borrowed", DataType::Float32, static_shape([3]));
        graph.add_input(input);
        let output = graph.create_named_value("result", DataType::Float32, static_shape([3]));
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "OutputWorkspaceProbe",
            vec![Some(input)],
            vec![output],
        ));
        let mut executor = Executor::build(
            graph,
            Arc::new(WeightStore::new()),
            ep,
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let tensor = Tensor::from_f32(&[3], &[1., 2., 3.]).unwrap();
        let inputs = [(
            "borrowed",
            crate::HostTensorRef::new(DataType::Float32, &[3], tensor.as_bytes()).unwrap(),
        )];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            executor.run_scoped_host_inputs(&inputs)
        }));
        if stage == 3 {
            assert!(result.is_err(), "panic control must run");
        } else {
            let error = result.unwrap().unwrap_err().to_string();
            assert!(error.contains("forced output"), "stage {stage}: {error}");
        }
        assert!(
            executor
                .scratch_external_bindings
                .inputs
                .values()
                .all(|value| value.ptr == 0)
        );
        assert!(
            executor
                .scratch_input_infos
                .iter()
                .all(|value| value.base_ptr == 0 && !value.present)
        );
        assert!(executor.decode_view_plan.is_none());
        assert!(executor.cap().capture_warm_signature.is_none());
        assert!(executor.parked_input_buffers.is_empty());
        drop(tensor);
        failure.store(0, Ordering::SeqCst);
        let fresh = Tensor::from_f32(&[3], &[4., 5., 6.]).unwrap();
        // A subsequent ordinary run must rebuild valid bindings after cleanup.
        executor.run(&[("borrowed", &fresh)]).unwrap();
    }
}

#[test]
fn child_plan_lookup_borrows_owned_and_scoped_capture_geometry_without_allocating() {
    let mut child = captured_add_child("borrowed-signatures");
    let input = Tensor::from_f32(&[1], &[1.]).unwrap();
    let capture = Tensor::from_f32(&[1], &[2.]).unwrap();
    let mut owned = HashMap::from([("captured".to_string(), capture)]);
    child.run(&[&input], &owned).unwrap();
    let source = ExternalBindings::default();
    let empty_scoped = HashMap::new();
    let scope = ChildCaptureScope {
        owned: &owned,
        scoped: &empty_scoped,
        source: &source,
    };
    let (hit, allocations) = count_host_allocations(|| child.cached_plan_index(&[&input], &scope));
    assert_eq!(hit.unwrap(), Some(0));
    assert_eq!(
        allocations, 0,
        "a cached lookup must not allocate a signature or clone any shape"
    );
    let wider = Tensor::from_f32(&[2], &[1., 2.]).unwrap();
    let (miss, allocations) = count_host_allocations(|| child.cached_plan_index(&[&wider], &scope));
    assert_eq!(miss.unwrap(), None);
    assert_eq!(
        allocations, 0,
        "a miss compares borrowed metadata before compiling a new signature"
    );
    let changed_dtype = Tensor::from_raw(DataType::Int32, vec![1], &1i32.to_le_bytes()).unwrap();
    assert_eq!(
        child.cached_plan_index(&[&changed_dtype], &scope).unwrap(),
        None
    );

    let borrowed = &owned["captured"];
    let scoped = HashMap::from([(
        "captured".to_string(),
        ExternalValue {
            backing_source: None,
            dtype: borrowed.dtype,
            shape: borrowed.shape.clone(),
            ptr: borrowed.as_bytes().as_ptr() as usize,
            len: borrowed.as_bytes().len(),
            alignment: 4,
            device: borrowed.device(),
            accepts_subshape: false,
            strides: None,
            fixed_stride_shape: None,
        },
    )]);
    let no_owned = HashMap::new();
    let source = ExternalBindings {
        lifetime: RunBindingLifetime::Scoped,
        ..Default::default()
    };
    let scope = ChildCaptureScope {
        owned: &no_owned,
        scoped: &scoped,
        source: &source,
    };
    let (hit, allocations) = count_host_allocations(|| child.cached_plan_index(&[&input], &scope));
    assert_eq!(hit.unwrap(), Some(0));
    assert_eq!(
        allocations, 0,
        "temporary captures must use the same metadata comparison without owning shape copies"
    );

    owned.clear();
    let scope = ChildCaptureScope {
        owned: &owned,
        scoped: &empty_scoped,
        source: &source,
    };
    let error = child
        .cached_plan_index(&[&wider], &scope)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("captured") && error.contains("borrowed-signatures"),
        "{error}"
    );
}

#[path = "../half_projection_workspace_tests.rs"]
mod half_projection_workspace_tests;

#[path = "../optional_workspace_tests.rs"]
mod optional_workspace_tests;

#[path = "../block_constant_state_tests.rs"]
mod block_constant_state_tests;

#[test]
fn checked_storage_bytes_undefined_is_an_actionable_type_error_not_overflow() {
    let error = checked_storage_bytes(DataType::Undefined, 1, || "portable_condition".into(), &[])
        .unwrap_err();
    assert!(
        !matches!(error, SessionError::ShapeOverflow { .. }),
        "{error}"
    );
    let message = error.to_string();
    for expected in [
        "portable_condition",
        "Undefined",
        "dims []",
        "type inference",
    ] {
        assert!(
            message.contains(expected),
            "missing {expected:?}: {message}"
        );
    }
}

#[test]
fn ensure_buffer_names_unresolved_dtype_without_claiming_shape_overflow() {
    let mut graph = Graph::new();
    let value = graph.create_named_value(
        "unresolved_condition",
        DataType::Float32,
        onnx_runtime_ir::static_shape([]),
    );
    graph.add_input(value);
    graph.add_output(value);
    let mut session = crate::InferenceSession::from_graph(graph).unwrap();
    let error = session
        .exec
        .ensure_buffer(value, DataType::Undefined, &[])
        .unwrap_err();
    assert!(
        matches!(&error, SessionError::UnresolvedTensorType { value, dims } if value == "unresolved_condition" && dims.is_empty()),
        "{error}"
    );
    let message = error.to_string();
    assert!(
        message.contains("Undefined") && message.contains("type inference"),
        "{message}"
    );
}

#[test]
fn streaming_transient_run_reclaims_view_roots_and_preserves_output() {
    use onnx_runtime_ir::{TensorData, WeightRef};

    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    let bias = graph.create_named_value("bias", DataType::Float32, static_shape([2, 4]));
    let shape_id = graph.create_named_value("shape", DataType::Int64, static_shape([2]));
    let added = graph.create_value(DataType::Float32, static_shape([2, 4]));
    let reshaped = graph.create_value(DataType::Float32, static_shape([4, 2]));
    let out = graph.create_named_value("y", DataType::Float32, static_shape([4, 2]));
    graph.add_input(x);
    graph.add_input(bias);
    graph.add_output(out);
    let shape_bytes: Vec<u8> = [4i64, 2i64].iter().flat_map(|v| v.to_le_bytes()).collect();
    graph.set_initializer(
        shape_id,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![2],
            shape_bytes,
        ))),
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(bias)],
        vec![added],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(added), Some(shape_id)],
        vec![reshaped],
    ));
    graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(reshaped), Some(reshaped)],
        vec![out],
    ));

    let mut session = crate::InferenceSession::from_graph(graph).unwrap();
    session.set_release_dead_values(true);
    let tx = Tensor::from_f32(&[2, 4], &[1., 2., 3., 4., 5., 6., 7., 8.]).unwrap();
    let tb = Tensor::from_f32(&[2, 4], &[10.; 8]).unwrap();
    let outputs = session.run(&[("x", &tx), ("bias", &tb)]).unwrap();
    let got: Vec<f32> = outputs[0]
        .as_bytes()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(got, vec![22., 24., 26., 28., 30., 32., 34., 36.]);
    // Verify `added` (the view root of `reshaped`) was released once `reshaped`
    // died, rather than staying pinned in `buffers`.
    assert!(
        !session.exec.buffers.contains_key(&added),
        "view root `added` should be released once its last view dies"
    );
    assert!(session.exec.streaming_view_refcounts.is_empty());
    assert!(session.exec.streaming_dead_view_roots.is_empty());
}
