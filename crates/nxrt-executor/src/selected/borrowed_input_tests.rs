use super::*;
use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
use nxrt_ir::DeviceId;
use nxrt_memory_api::{AllocationIdentity, DeviceKey, Tier};
use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager};

struct Fixture {
    executor: Executor,
    bindings: Vec<DeviceIoBinding>,
    memory: CpuBufferMemory,
    manager: ProcessMemoryManager,
    books: Arc<LedgerGovernor>,
    identities: [AllocationIdentity; 2],
    values: [ValueId; 2],
}
fn fixture() -> Fixture {
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        4096,
        0,
    )));
    let memory = CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let provider: Arc<dyn ExecutionProvider> = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(memory.clone())
                .unwrap(),
        )
        .unwrap(),
    );
    let mut bindings = Vec::new();
    for name in ["state", "other"] {
        let mut binding = DeviceIoBinding::allocate(
            provider.clone(),
            crate::tensor::DeviceBindingSpec {
                input_name: name.into(),
                bind_input: true,
                output_name: None,
                dtype: DataType::Uint8,
                physical_shape: vec![8, 8],
                logical_shape: vec![8, 8],
                expose_logical_input_shape: false,
                decode_freeze_safe_mask: false,
                fixed_physical_strides: false,
                allocation_bytes: None,
                committed_ranges: None,
            },
        )
        .unwrap();
        binding
            .write_bytes(0, &(0..64u8).collect::<Vec<_>>())
            .unwrap();
        drop(binding.retain_input_backing().unwrap());
        bindings.push(binding);
    }
    let identities = [
        bindings[0].borrowed_input_backing().unwrap().identity(),
        bindings[1].borrowed_input_backing().unwrap().identity(),
    ];
    let mut graph = Graph::new();
    graph.ir_version = Some(11);
    graph.set_opset_import(String::new(), 24);
    let a = graph.create_named_value("state", DataType::Uint8, nxrt_ir::static_shape([8, 8]));
    let b = graph.create_named_value("other", DataType::Uint8, nxrt_ir::static_shape([8, 8]));
    let output = graph.create_named_value("out", DataType::Uint8, nxrt_ir::static_shape([8, 8]));
    graph.set_inputs(vec![a, b]);
    graph.set_outputs(vec![output]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![output],
    ));
    let executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        provider,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    Fixture {
        executor,
        bindings,
        memory,
        manager,
        books,
        identities,
        values: [a, b],
    }
}

#[test]
fn rebinding_swapped_slots_resolves_current_owners_and_scratch_does_not_pin_them() {
    let Fixture {
        mut executor,
        mut bindings,
        memory,
        manager,
        books,
        identities,
        values,
    } = fixture();
    for _ in 0..4 {
        let external = executor.prepare_external_bindings(&mut bindings).unwrap();
        assert_eq!(
            external.input_backing(values[0]).unwrap().identity(),
            identities[0]
        );
        assert_eq!(
            external.input_backing(values[1]).unwrap().identity(),
            identities[1]
        );
        let scratch = external.into_scratch();
        assert!(scratch.device_bindings.is_empty());
        assert!(scratch.host_inputs.is_empty());
        assert!(scratch.parent_sources.is_none());
        assert!(
            scratch
                .inputs
                .values()
                .all(|value| value.backing_source.is_none())
        );
        executor.scratch_external_bindings = scratch;
        bindings.swap(0, 1);
    }
    drop(bindings);
    memory.trim_idle(u64::MAX).unwrap();
    // The executor and its reused maps are deliberately still alive.
    let snapshot = manager.snapshot().unwrap();
    assert!(
        snapshot
            .allocations
            .iter()
            .all(|allocation| !identities.contains(&allocation.identity))
    );
    drop(executor);
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

struct MetadataKernel;
impl Kernel for MetadataKernel {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        panic!("metadata fixture must not execute");
    }
}
#[test]
fn materialized_strided_input_does_not_inherit_the_original_backing() {
    let Fixture {
        mut executor,
        mut bindings,
        values,
        ..
    } = fixture();
    let external = executor.prepare_external_bindings(&mut bindings).unwrap();
    let metadata = external.inputs.get(&values[0]).unwrap();
    let info = InInfo {
        backing_source_value: Some(values[0]),
        present: true,
        dtype: DataType::Uint8,
        shape: vec![8, 8],
        strides: vec![1, 8],
        byte_offset: 0,
        base_ptr: metadata.ptr,
        device: metadata.device,
        backing: TensorBacking::Opaque,
        root_len: metadata.len,
        lazy_unresolved: false,
        prepared_unresolved: false,
    };
    let node = Node::new(NodeId(0), "Add", vec![Some(values[0])], vec![ValueId(2)]);
    let infos = [info];
    let (materialized, any_materialized) = materialize_strided_inputs(
        &MetadataKernel,
        &infos,
        &node,
        MaterializedInputs::default(),
    )
    .unwrap();
    assert!(any_materialized);
    assert!(materialized[0].is_some());
    let views =
        kernel_input_views(&MetadataKernel, &infos, &materialized, &node, &external).unwrap();
    assert!(views[0].retained_backing().is_none());
    // SAFETY: the materialized buffer owns exactly this live 64-byte range.
    let first_row = unsafe { std::slice::from_raw_parts(views[0].data_ptr::<u8>(), 8) };
    assert_eq!(first_row, &[0, 8, 16, 24, 32, 40, 48, 56]);
}

#[test]
fn a_previously_created_host_loan_cannot_run_again_after_quarantine() {
    let Fixture {
        mut executor,
        mut bindings,
        ..
    } = fixture();
    let allocator = crate::HostTensorAllocator::new(executor.ep.clone()).unwrap();
    let source = Tensor::from_raw(DataType::Uint8, vec![8, 8], &[7; 64]).unwrap();
    let state = allocator.prepare_retained_host_cache(source, 64).unwrap();
    let inputs = [
        ("state", state.borrow_host().unwrap()),
        (
            "other",
            crate::HostTensorRef::new(DataType::Uint8, &[8, 8], &[1; 64]).unwrap(),
        ),
    ];
    let outputs = executor.run_scoped_host_inputs(&inputs).unwrap();
    assert_eq!(outputs[0].as_bytes(), &[8; 64]);

    state.retained_host_owner().unwrap().invalidate_completion();
    assert!(inputs[0].1.try_as_bytes().is_err());
    let plain_failure = executor.run_scoped_host_inputs(&inputs).err().unwrap();
    let bound_failure = executor
        .run_scoped_host_inputs_with_device_bindings(&inputs[..1], &mut bindings[1..])
        .err()
        .unwrap();
    for error in [plain_failure, bound_failure] {
        let message = error.to_string();
        assert!(
            message.contains("'state'") && message.contains("quarantined"),
            "{message}"
        );
    }
}

#[test]
fn nested_borrowed_capture_preserves_parent_source_and_plain_host_copy_has_none() {
    let Fixture {
        bindings,
        identities,
        values,
        ..
    } = fixture();
    let owner = bindings[0].borrowed_input_backing().unwrap();
    let host = crate::HostTensorRef::new(
        DataType::Uint8,
        &[8, 8],
        // SAFETY: the live Host binding's 64 bytes were initialized by the
        // fixture and are borrowed immutably throughout this test.
        unsafe { std::slice::from_raw_parts(bindings[0].device_ptr().cast(), 64) },
    )
    .unwrap()
    .with_retained_backing(owner)
    .unwrap();
    let inputs = [("state", host)];
    let metadata = ExternalValue {
        backing_source: Some(RunBackingSource::HostInput(0)),
        dtype: DataType::Uint8,
        shape: vec![8, 8],
        accepts_subshape: false,
        strides: None,
        fixed_stride_shape: None,
        ptr: host.as_bytes().as_ptr() as usize,
        len: 64,
        alignment: 1,
        device: DeviceId::cpu(),
    };
    let parent = ExternalBindings {
        host_inputs: &inputs,
        inputs: FastMap::from_iter([(values[0], metadata.clone())]),
        ..Default::default()
    };
    let child_value = ValueId(77);
    let mut captured = metadata.clone();
    captured.backing_source = Some(RunBackingSource::ParentValue(values[0]));
    let child = ExternalBindings {
        parent_sources: Some(&parent),
        inputs: FastMap::from_iter([(child_value, captured)]),
        ..Default::default()
    };
    let grandchild_value = ValueId(89);
    let mut captured_again = metadata.clone();
    captured_again.backing_source = Some(RunBackingSource::ParentValue(child_value));
    let grandchild = ExternalBindings {
        parent_sources: Some(&child),
        inputs: FastMap::from_iter([(grandchild_value, captured_again)]),
        ..Default::default()
    };
    assert_eq!(
        grandchild
            .input_backing(grandchild_value)
            .unwrap()
            .identity(),
        identities[0]
    );
    let copied_bytes = host.as_bytes().to_vec();
    let copied = crate::HostTensorRef::new(DataType::Uint8, &[8, 8], &copied_bytes).unwrap();
    let copied_inputs = [("state", copied)];
    let copy_scope = ExternalBindings {
        host_inputs: &copied_inputs,
        inputs: FastMap::from_iter([(values[0], metadata)]),
        ..Default::default()
    };
    assert!(copy_scope.input_backing(values[0]).is_none());
}

#[test]
fn failed_binding_preparation_does_not_keep_a_source_owner_in_scratch() {
    let Fixture {
        mut executor,
        mut bindings,
        memory,
        manager,
        identities,
        ..
    } = fixture();
    // This shape would need 256 bytes, beyond the original 64-byte allocation.
    bindings[0].dtype = DataType::Float32;
    let error = match executor.prepare_external_bindings(&mut bindings) {
        Ok(_) => panic!("oversized reinterpretation must be rejected"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("allocation"));
    drop(bindings);
    memory.trim_idle(u64::MAX).unwrap();
    assert!(
        manager
            .snapshot()
            .unwrap()
            .allocations
            .iter()
            .all(|allocation| !identities.contains(&allocation.identity))
    );
    assert!(
        executor
            .scratch_external_bindings
            .device_bindings
            .is_empty()
    );
    assert!(executor.scratch_external_bindings.host_inputs.is_empty());
}

#[test]
fn managed_primary_buffer_visitor_reports_exact_value_owners_without_borrowed_inference() {
    let mut fixture = fixture();
    let resident = fixture.executor.ep.allocate(64, 64).unwrap();
    let resident_id = resident.managed_owner().unwrap().identity();
    let shared_buffer = fixture.executor.ep.allocate(64, 64).unwrap();
    let shared_id = shared_buffer.managed_owner().unwrap().identity();
    // SAFETY: the fixture's EP allocated shared_buffer and retains its owner.
    let shared = unsafe {
        crate::tensor::TensorBackingOwner::new(fixture.executor.ep.clone(), shared_buffer)
    };
    let output = fixture.executor.graph.outputs()[0];
    if let Some(previous) = fixture.executor.buffers.insert(fixture.values[0], resident) {
        fixture.executor.ep.deallocate(previous).unwrap();
    }
    if let Some(previous) = fixture
        .executor
        .buffers
        .insert(output, unsafe { shared.read_only_alias() })
    {
        fixture.executor.ep.deallocate(previous).unwrap();
    }
    fixture
        .executor
        .shared_buffers
        .insert(fixture.values[1], shared.clone());
    let before = (
        fixture.books.used(Tier::Host),
        fixture.manager.process_used(Tier::Host),
    );
    let mut rows = Vec::new();
    fixture.executor.visit_primary_managed_buffers(&mut |row| {
        rows.push((
            row.value,
            row.name.map(str::to_owned),
            row.allocation,
            row.buffer_bytes,
            row.storage,
        ))
    });
    assert_eq!(
        rows.len(),
        2,
        "borrowed output aliases do not mint or infer another managed owner"
    );
    assert!(rows.contains(&(
        fixture.values[0],
        Some("state".to_owned()),
        resident_id,
        64,
        crate::SessionBufferStorage::Resident
    )));
    assert!(rows.contains(&(
        fixture.values[1],
        Some("other".to_owned()),
        shared_id,
        64,
        crate::SessionBufferStorage::Shared
    )));
    assert_eq!(
        (
            fixture.books.used(Tier::Host),
            fixture.manager.process_used(Tier::Host)
        ),
        before
    );
    let all = fixture.manager.snapshot().unwrap().allocations;
    assert!(all.iter().any(|row| row.identity == resident_id));
    assert!(all.iter().any(|row| row.identity == shared_id));
    assert!(
        all.len() > rows.len(),
        "the visitor is deliberately not a complete process inventory"
    );
    drop(fixture.executor);
    drop(fixture.bindings);
    drop(shared);
    fixture.memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(fixture.books.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
}
