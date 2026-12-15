use super::*;
use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
use onnx_runtime_memory_api::{DeviceKey, Tier};
use onnx_runtime_memory_governor::{
    LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};
use std::sync::Arc;

fn resources(
    limit: u64,
) -> (
    Arc<CpuExecutionProvider>,
    ProcessMemoryManager,
    Arc<LedgerGovernor>,
) {
    let (cpu, manager, books, _) = resources_with_memory(limit);
    (cpu, manager, books)
}
fn resources_with_memory(
    limit: u64,
) -> (
    Arc<CpuExecutionProvider>,
    ProcessMemoryManager,
    Arc<LedgerGovernor>,
    CpuBufferMemory,
) {
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        limit,
        0,
    )));
    let memory = CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(memory.clone())
                .unwrap(),
        )
        .unwrap(),
    );
    (cpu, manager, books, memory)
}
fn managed_tiny(
    limit: u64,
) -> (
    NativeDecodeSession,
    ProcessMemoryManager,
    Arc<LedgerGovernor>,
) {
    let (native, manager, books, _) = managed_tiny_with_memory(limit);
    (native, manager, books)
}
fn managed_tiny_with_memory(
    limit: u64,
) -> (
    NativeDecodeSession,
    ProcessMemoryManager,
    Arc<LedgerGovernor>,
    CpuBufferMemory,
) {
    let (cpu, manager, books, memory) = resources_with_memory(limit);
    let original = tests::tiny_decoder(false);
    let graph = original.graph().clone();
    drop(original);
    let session = InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(onnx_runtime_loader::WeightStore::new()),
        std::path::Path::new("."),
        cpu,
        None,
    )
    .unwrap();
    let native =
        NativeDecodeSession::from_session_with_io(session, &tests::tiny_decoder_io()).unwrap();
    (native, manager, books, memory)
}
#[test]
fn real_native_input_denial_keeps_empty_state_and_retry_executes_numeric_decoder() {
    let (mut native, manager, books) = managed_tiny(4096);
    let context = native.session.host_tensor_allocator().unwrap();
    let used = books.used(Tier::Host);
    let blocker = context
        .array::<u8>(usize::try_from(4096 - used - 8).unwrap())
        .unwrap();
    let error = native.decode(&[2, 3], 0).unwrap_err();
    assert!(format!("{error:#}").contains("ordinary Host"), "{error:#}");
    assert_eq!(native.current_len(), 0);
    assert!(native.past.is_empty());
    drop(blocker);
    let rows = native.decode(&[2, 3], 0).unwrap();
    assert_eq!(
        rows,
        LogitsBatch::from_host_rows(vec![vec![2.0], vec![3.0]])
    );
    assert_eq!(native.current_len(), 2);
    drop(rows);
    drop(context);
    drop(native);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
}
#[test]
fn kv_prefix_candidate_denial_preserves_source_and_retries_with_independent_geometry() {
    let (native, manager, books) = managed_tiny(4096);
    let context = native.session.host_tensor_allocator().unwrap();
    let values = (0..24).map(|value| value as f32).collect::<Vec<_>>();
    let source = context.from_f32(&[1, 2, 4, 3], &values).unwrap();
    let small = tensor::prefix_slice(&context, &source, 2, 2).unwrap();
    assert_eq!(
        small.to_vec_f32(),
        vec![0., 1., 2., 3., 4., 5., 12., 13., 14., 15., 16., 17.]
    );
    let used = books.used(Tier::Host);
    let blocker = context
        .array::<u8>(usize::try_from(4096 - used - 32).unwrap())
        .unwrap();
    assert!(tensor::prefix_slice(&context, &source, 2, 3).is_err());
    assert_eq!(source.to_vec_f32(), values);
    assert_eq!(small.shape, [1, 2, 2, 3]);
    drop(blocker);
    drop(small);
    let large = tensor::prefix_slice(&context, &source, 2, 3).unwrap();
    assert_eq!(
        large.to_vec_f32(),
        vec![
            0., 1., 2., 3., 4., 5., 6., 7., 8., 12., 13., 14., 15., 16., 17., 18., 19., 20.
        ]
    );
    drop(large);
    drop(source);
    drop(context);
    drop(native);
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
}
#[test]
fn multi_binding_prefix_staging_denial_publishes_no_partial_candidate() {
    let (native, manager, books) = managed_tiny(4096);
    let context = native.session.host_tensor_allocator().unwrap();
    let mut past = HashMap::new();
    past.insert(
        "first".to_string(),
        context.from_f32(&[1, 1, 4, 1], &[1., 2., 3., 4.]).unwrap(),
    );
    past.insert(
        "second".to_string(),
        context
            .from_f32(&[1, 1, 4, 1], &[10., 20., 30., 40.])
            .unwrap(),
    );
    let used = books.used(Tier::Host);
    let blocker = context
        .array::<u8>(usize::try_from(4096 - used - 16).unwrap())
        .unwrap();
    assert!(backend::stage_host_prefix_rewind(&past, &HashSet::new(), 3, &context).is_err());
    assert_eq!(books.used(Tier::Host), used + blocker.len() as u64);
    assert_eq!(past["first"].to_vec_f32(), [1., 2., 3., 4.]);
    assert_eq!(past["second"].to_vec_f32(), [10., 20., 30., 40.]);
    drop(blocker);
    let staged = backend::stage_host_prefix_rewind(&past, &HashSet::new(), 3, &context).unwrap();
    assert_eq!(staged.len(), 2);
    for (name, tensor) in &staged {
        assert_eq!(tensor.to_vec_f32(), past[name].to_vec_f32()[..3]);
    }
    drop(staged);
    drop(past);
    drop(context);
    drop(native);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn actual_routed_numeric_views_preserve_transposed_and_padded_layouts_under_admission() {
    use onnx_runtime_ep_api::DeviceBuffer;
    use onnx_runtime_ir::{Dim, TensorLayout};
    for (physical, strides, expected) in [
        (
            vec![10_f32, 20., 30., 40.],
            vec![4, 1, 2],
            vec![vec![11., 32.], vec![23., 44.]],
        ),
        (
            vec![10_f32, 20., 999., 30., 40., 888.],
            vec![6, 3, 1],
            vec![vec![11., 22.], vec![33., 44.]],
        ),
    ] {
        let (cpu, manager, books) = resources(4096);
        let original = tests::tiny_embedding_target(true);
        let mut graph = original.graph().clone();
        drop(original);
        let ports = graph
            .values()
            .iter()
            .filter_map(|(id, value)| {
                matches!(
                    value.name.as_deref(),
                    Some("embedded_sequence" | "routed_features" | "logits")
                )
                .then_some(id)
            })
            .collect::<Vec<_>>();
        for port in ports {
            let last = graph.value(port).shape().len() - 1;
            graph.value_mut(port).set_dim(last, Dim::Static(2));
        }
        let session = InferenceSession::from_graph_with_provider(
            graph,
            Arc::new(onnx_runtime_loader::WeightStore::new()),
            std::path::Path::new("."),
            cpu,
            None,
        )
        .unwrap();
        let mut target = NativeDecodeSession::from_session_with_io(
            session,
            &tests::target_io(onnx_genai_metadata::SequenceInputKind::InputsEmbeds),
        )
        .unwrap();
        let context = target.session.host_tensor_allocator().unwrap();
        // SAFETY: Vec's stable live allocation is transferred into the import
        // guard; the full physical span is initialized and outlives every view.
        let buffer = unsafe {
            DeviceBuffer::from_borrowed_parts(
                physical.as_ptr() as *mut std::ffi::c_void,
                onnx_runtime_ir::DeviceId::cpu(),
                physical.len() * 4,
                4,
            )
        };
        let routed = Tensor::from_borrowed_parts_with_guard(
            onnx_runtime_session::cpu_allocator(),
            DataType::Float32,
            vec![1, 2, 2],
            TensorLayout::strided(strides),
            buffer,
            Box::new(physical),
        );
        let embeddings = Tensor::from_f32(&[1, 2, 2], &[1., 2., 3., 4.]).unwrap();
        let inputs = vec![
            ("embedded_sequence".to_string(), embeddings),
            ("routed_features".to_string(), routed),
        ];
        let used = books.used(Tier::Host);
        let blocker = context
            .array::<u8>(usize::try_from(4096 - used - 8).unwrap())
            .unwrap();
        assert!(target.decode_with_step_inputs(&[7, 8], 0, &inputs).is_err());
        assert_eq!(target.current_len(), 0);
        drop(blocker);
        let actual = target.decode_with_step_inputs(&[7, 8], 0, &inputs).unwrap();
        assert_eq!(
            actual,
            LogitsBatch::from_host_rows(expected),
            "logical matrix addition must respect the source layout, not physical byte order"
        );
        drop(actual);
        drop(inputs);
        drop(context);
        drop(target);
        assert_eq!(books.used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().allocations.is_empty());
    }
}

#[test]
fn owned_half_logits_admit_before_widen_and_preserve_independent_bit_oracles() {
    let (native, manager, books, memory) = managed_tiny_with_memory(4096);
    let context = native.session.host_tensor_allocator().unwrap();
    for (dtype, bits) in [
        (
            DataType::Float16,
            [0xc000_u16, 0x3400, 0x3e00, 0x4200, 0xc400, 0x4000],
        ),
        (
            DataType::BFloat16,
            [0xc000_u16, 0x3e80, 0x3fc0, 0x4040, 0xc080, 0x4000],
        ),
    ] {
        let bytes = bits
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        let baseline = books.used(Tier::Host);
        let process_baseline = manager.process_used(Tier::Host);
        let invalid = context.from_raw(dtype, vec![1, 1, 1, 6], &bytes).unwrap();
        assert!(tensor::extract_owned_logits(invalid, &context).is_err());
        assert_eq!(books.used(Tier::Host), baseline);
        assert_eq!(manager.process_used(Tier::Host), process_baseline);
        assert_eq!(memory.retained_bytes(), 0);
        let source = context.from_raw(dtype, vec![1, 2, 3], &bytes).unwrap();
        let occupied = books.used(Tier::Host);
        let blocker = context
            .array::<u8>(usize::try_from(4096 - occupied - 23).unwrap())
            .unwrap();
        assert!(tensor::extract_owned_logits(source, &context).is_err());
        assert_eq!(
            books.used(Tier::Host),
            baseline + blocker.len() as u64,
            "consumed source must release and denied wider target must not publish"
        );
        assert_eq!(
            manager.process_used(Tier::Host),
            process_baseline + blocker.len() as u64
        );
        assert_eq!(memory.retained_bytes(), 0);
        drop(blocker);
        // Blocker was an ordinary published control; retire only its proven idle bytes.
        let retained = memory.retained_bytes();
        assert!(retained > 0);
        assert_eq!(memory.trim_idle(u64::MAX).unwrap(), retained);
        assert_eq!(books.used(Tier::Host), baseline);
        assert_eq!(manager.process_used(Tier::Host), process_baseline);
        let source = context.from_raw(dtype, vec![1, 2, 3], &bytes).unwrap();
        let rows = tensor::extract_owned_logits(source, &context).unwrap();
        assert_eq!(
            rows,
            LogitsBatch::from_host_rows(vec![vec![-2., 0.25, 1.5], vec![3., -4., 2.]])
        );
        assert_eq!(books.used(Tier::Host), baseline + 24);
        assert_eq!(
            memory.retained_bytes(),
            0,
            "consumed conversion source is not published idle"
        );
        drop(rows);
        assert_eq!(books.used(Tier::Host), baseline + 24);
        assert_eq!(manager.process_used(Tier::Host), process_baseline + 24);
        assert_eq!(
            memory.retained_bytes(),
            24,
            "only the successful returned rows are reusable"
        );
        assert_eq!(memory.trim_idle(u64::MAX).unwrap(), 24);
        assert_eq!(books.used(Tier::Host), baseline);
        assert_eq!(manager.process_used(Tier::Host), process_baseline);
    }
    drop(context);
    drop(native);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
}

#[test]
fn hidden_final_row_conversion_keeps_only_selected_row_geometry_and_values() {
    let (native, manager, books) = managed_tiny(4096);
    let context = native.session.host_tensor_allocator().unwrap();
    let source = context
        .from_f32(
            &[1, 2, 3],
            &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 3., -4., 2.],
        )
        .unwrap();
    assert_eq!(tensor::extract_last_row(&source).unwrap(), [3., -4., 2.]);
    for (dtype, bits) in [
        (
            DataType::Float16,
            [0x7e00_u16, 0x7c00, 0xfc00, 0x4200, 0xc400, 0x4000],
        ),
        (
            DataType::BFloat16,
            [0x7fc0_u16, 0x7f80, 0xff80, 0x4040, 0xc080, 0x4000],
        ),
    ] {
        let bytes = bits
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        let half = context.from_raw(dtype, vec![1, 2, 3], &bytes).unwrap();
        assert_eq!(tensor::extract_last_row(&half).unwrap(), [3., -4., 2.]);
    }
    drop(source);
    drop(context);
    drop(native);
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
}

#[test]
fn cpu_binding_partial_growth_retains_exact_owners_and_retry_does_not_regrow_successes()
-> anyhow::Result<()> {
    const LIMIT: u64 = 64 * 1024;
    let (native, manager, books, memory) = managed_tiny_with_memory(LIMIT);
    let session = &native.session;
    let baseline = books.used(Tier::Host);
    let scope = crate::ProcessorAllocationScope::external_host(books.clone(), &manager)?;
    let pairs = vec![
        ("present.a".to_owned(), "past.a".to_owned()),
        ("present.b".to_owned(), "past.b".to_owned()),
    ];
    let (capacity, live) = (4usize, 4usize);
    let mut bindings = Vec::new();
    for (salt, (present, past)) in pairs.iter().enumerate() {
        let mut binding = session.allocate_device_binding(
            past.clone(),
            Some(present.clone()),
            DataType::Float32,
            vec![1, 1, capacity, 2],
            vec![1, 1, live, 2],
        )?;
        let data = (0..capacity * 2)
            .map(|index| (index + salt * 100) as f32)
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        binding.write_bytes(0, &data)?;
        bindings.push(binding);
    }
    let descriptors = u64::try_from(
        bindings[0]
            .descriptor_capacity_bytes()
            .context("fixture descriptor capacity")?,
    )?;
    let payload = u64::try_from(capacity * 2 * DataType::Float32.byte_size())?;
    let mut state = cpu::DecodeCpuKvState::from_parts_for_test(bindings, pairs, capacity, live);
    state.bind_metadata_scope(&scope)?;
    let first_owner = state.binding_for_test(0).device_ptr();
    let second_owner = state.binding_for_test(1).device_ptr();
    let first_rows = state.binding_for_test(0).read_bytes()?;
    let second_rows = state.binding_for_test(1).read_bytes()?;
    let before = books.used(Tier::Host);
    let process_before = manager.process_used(Tier::Host);
    let process_limit = manager.process_limit(Tier::Host);
    // Staging keeps the first replacement alive while the second grows, so
    // capping at one growth peak makes the second allocation fail cleanly and
    // roll back without publishing mismatched K/V capacities.
    manager.set_process_limit(
        Tier::Host,
        process_before + 3 * payload + descriptors + std::mem::size_of::<usize>() as u64,
    )?;
    let failed = state.grow_to(session, capacity + 1, live);
    manager.set_process_limit(Tier::Host, process_limit)?;
    let error = failed.expect_err("second real allocation must exceed the exact first-growth peak");
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<onnx_runtime_memory_api::MemoryError>()),
        "{error:#}"
    );
    assert_eq!(state.max_len, capacity);
    assert_eq!(state.binding_for_test(0).physical_shape()[2], capacity);
    assert_eq!(state.binding_for_test(1).physical_shape()[2], capacity);
    assert_eq!(state.binding_for_test(0).device_ptr(), first_owner);
    assert_eq!(state.binding_for_test(1).device_ptr(), second_owner);
    assert_eq!(state.binding_for_test(0).read_bytes()?, first_rows);
    assert_eq!(state.binding_for_test(1).read_bytes()?, second_rows);
    // The dropped staged replacement (2 * payload) may sit idle in the host
    // payload cache until trimmed; no active grant remains leaked.
    assert_eq!(memory.retained_bytes(), 2 * payload);
    assert_eq!(books.used(Tier::Host), before + 2 * payload);
    assert_eq!(
        manager.process_used(Tier::Host),
        process_before + 2 * payload
    );
    assert_eq!(memory.trim_idle(u64::MAX)?, 2 * payload);
    assert_eq!(
        books.used(Tier::Host),
        before,
        "failed atomic growth must release all staged allocations once idle cache is trimmed"
    );
    assert_eq!(manager.process_used(Tier::Host), process_before);
    let first_shape = state.binding_for_test(0).logical_shape().to_vec();
    let second_shape = state.binding_for_test(1).logical_shape().to_vec();
    assert!(state.set_logical_len(capacity + 1).is_err());
    assert_eq!(
        state.binding_for_test(0).logical_shape(),
        first_shape,
        "a later invalid binding must not change an earlier logical dimension"
    );
    assert_eq!(state.binding_for_test(1).logical_shape(), second_shape);
    assert_eq!(
        books.used(Tier::Host),
        before,
        "logical validation never allocates replacement shapes"
    );
    state.grow_to(session, capacity + 1, live)?;
    assert_eq!(state.max_len, capacity * 2);
    assert_eq!(state.binding_for_test(0).physical_shape()[2], capacity * 2);
    assert_eq!(state.binding_for_test(1).physical_shape()[2], capacity * 2);
    let first = state.binding_for_test(0).read_bytes()?;
    assert_eq!(&first[..first_rows.len()], &first_rows);
    let second = state.binding_for_test(1).read_bytes()?;
    assert_eq!(&second[..second_rows.len()], &second_rows);
    // Retry has now fully succeeded. Both replaced, formerly published bindings
    // (2 * payload) may be reusable; private carried rows were retired above.
    assert_eq!(memory.retained_bytes(), 2 * payload);
    assert_eq!(books.used(Tier::Host), before + 4 * payload);
    assert_eq!(
        manager.process_used(Tier::Host),
        process_before + 4 * payload
    );
    assert_eq!(memory.trim_idle(u64::MAX)?, 2 * payload);
    assert_eq!(
        &state.binding_for_test(0).read_bytes()?[..first_rows.len()],
        &first_rows
    );
    assert_eq!(
        &state.binding_for_test(1).read_bytes()?[..second_rows.len()],
        &second_rows
    );
    assert_eq!(books.used(Tier::Host), before + 2 * payload);
    assert_eq!(
        manager.process_used(Tier::Host),
        process_before + 2 * payload
    );
    drop(state);
    let idle = memory.retained_bytes();
    assert_eq!(idle, 4 * payload);
    assert_eq!(books.used(Tier::Host), baseline + idle);
    assert_eq!(memory.trim_idle(u64::MAX)?, idle);
    assert_eq!(
        books.used(Tier::Host),
        baseline,
        "last binding/header/name/shape owner releases every actual grant"
    );
    drop(scope);
    drop(native);
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot()?.allocations.is_empty());
    Ok(())
}

#[test]
fn pending_past_late_capacity_audit_retires_only_new_candidates_and_preserves_old_aliases() {
    let (native, manager, books) = managed_tiny(4096);
    let allocator = native.session.host_tensor_allocator().unwrap();
    let mut initial = past_state::PendingPastMap::new(None, [Ok(("old", 1, true))]).unwrap();
    initial
        .insert_owned("old", allocator.from_f32(&[2], &[11., 22.]).unwrap(), 1)
        .unwrap();
    let old = initial.finish().unwrap();
    let alias = Arc::clone(&old["old"]);
    let before = (books.used(Tier::Host), manager.process_used(Tier::Host));
    let records = || {
        let mut rows = manager
            .snapshot()
            .unwrap()
            .allocations
            .into_iter()
            .map(|row| format!("{row:?}"))
            .collect::<Vec<_>>();
        rows.sort();
        rows
    };
    let before_records = records();
    let mut pending = past_state::PendingPastMap::new(None, [Ok(("old", 1, false))]).unwrap();
    pending.insert_shared("old", Arc::clone(&alias));
    for name in ["new-a", "new-b", "new-c", "new-d"] {
        pending
            .insert_owned(name, allocator.from_f32(&[3], &[1., 2., 3.]).unwrap(), 1)
            .unwrap();
    }
    let error = pending
        .finish()
        .err()
        .expect("later complete-map capacity audit must reject undeclared entries");
    assert!(
        format!("{error:#}").contains("exceeds admitted"),
        "{error:#}"
    );
    assert_eq!(
        (books.used(Tier::Host), manager.process_used(Tier::Host)),
        before
    );
    assert_eq!(records(), before_records);
    assert!(Arc::ptr_eq(&alias, &old["old"]));
    assert_eq!(alias.to_vec_f32(), [11., 22.]);
    drop(alias);
    drop(old);
    drop(allocator);
    drop(native);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}
