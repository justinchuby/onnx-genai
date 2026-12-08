//! Real Host payload loans, nested captures, persistent in-place state and retry.
use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};
use onnx_runtime_memory_api::{DeviceKey, MemoryRole, Tier};
use onnx_runtime_memory_governor::{
    HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};
use onnx_runtime_session::{DeviceIoBinding, HostTensorRef, InferenceSession, Tensor};
use std::{path::Path, sync::Arc};

fn graph() -> Graph {
    let mut graph = Graph::new();
    graph.ir_version = Some(10);
    graph.opset_imports.insert(String::new(), 11);
    let n = graph.intern_symbol("n");
    let weights = graph.create_named_value("weights", DataType::Float32, vec![n.into()]);
    graph.add_input(weights);
    let active = graph.create_named_value("active", DataType::Bool, static_shape([]));
    graph.add_input(active);
    let index = graph.create_named_value("index", DataType::Int64, static_shape([]));
    graph.add_input(index);
    let state = graph.create_named_value("state", DataType::Float32, static_shape([]));
    graph.add_input(state);
    let present = graph.create_named_value("present", DataType::Float32, static_shape([]));
    graph.add_output(present);
    let conditional = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(active)],
        vec![present],
    ));
    let mut body = Graph::new();
    let n = body.intern_symbol("n");
    let weights = body.create_named_value("weights", DataType::Float32, vec![n.into()]);
    let index = body.create_named_value("index", DataType::Int64, static_shape([]));
    let state = body.create_named_value("state", DataType::Float32, static_shape([]));
    let selected = body.create_value(DataType::Float32, static_shape([]));
    let mut gather = Node::new(
        NodeId(0),
        "Gather",
        vec![Some(weights), Some(index)],
        vec![selected],
    );
    gather.attributes.insert("axis".into(), Attribute::Int(0));
    body.insert_node(gather);
    let sum = body.create_value(DataType::Float32, static_shape([]));
    body.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(state), Some(selected)],
        vec![sum],
    ));
    body.add_output(sum);
    graph
        .subgraphs
        .insert((conditional, "then_branch".into()), body);
    let mut body = Graph::new();
    let state = body.create_named_value("state", DataType::Float32, static_shape([]));
    let output = body.create_value(DataType::Float32, static_shape([]));
    body.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(state)],
        vec![output],
    ));
    body.add_output(output);
    graph
        .subgraphs
        .insert((conditional, "else_branch".into()), body);
    graph
}
struct Harness {
    session: InferenceSession,
    governor: Arc<LedgerGovernor>,
    buffer_memory: CpuBufferMemory,
    _manager: ProcessMemoryManager,
}
fn harness() -> Harness {
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        4 * 1024 * 1024,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let buffer_memory = CpuBufferMemory::governed(&manager, governor.clone()).unwrap();
    let resources = CpuMemoryResources::default()
        .with_buffer_memory(buffer_memory.clone())
        .unwrap();
    let provider = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let session = InferenceSession::from_graph_with_provider(
        graph(),
        Arc::new(onnx_runtime_loader::WeightStore::new()),
        Path::new("."),
        provider,
        None,
    )
    .unwrap();
    Harness {
        session,
        governor,
        buffer_memory,
        _manager: manager,
    }
}
fn state(session: &InferenceSession) -> Vec<DeviceIoBinding> {
    let mut binding = session
        .allocate_device_binding("state", Some("present"), DataType::Float32, vec![], vec![])
        .unwrap();
    binding.write_bytes(0, &0f32.to_le_bytes()).unwrap();
    vec![binding]
}
fn state_value(state: &mut [DeviceIoBinding]) -> f32 {
    f32::from_le_bytes(state[0].read_bytes().unwrap().try_into().unwrap())
}
fn weights(session: &InferenceSession, n: usize, value: f32) -> Tensor {
    session
        .host_tensor_allocator()
        .unwrap()
        .fill(DataType::Float32, vec![n], |bytes| {
            for chunk in bytes.chunks_exact_mut(4) {
                chunk.copy_from_slice(&value.to_le_bytes());
            }
            Ok(())
        })
        .unwrap()
}
fn refs<'a>(
    weights: &'a Tensor,
    active: &'a [u8; 1],
    index: &'a [u8; 8],
) -> [(&'static str, HostTensorRef<'a>); 3] {
    [
        (
            "weights",
            HostTensorRef::new(DataType::Float32, &weights.shape, weights.as_bytes()).unwrap(),
        ),
        (
            "active",
            HostTensorRef::new(DataType::Bool, &[], active).unwrap(),
        ),
        (
            "index",
            HostTensorRef::new(DataType::Int64, &[], index).unwrap(),
        ),
    ]
}

#[test]
fn scoped_host_device_binding_borrows_large_child_capture_and_rebinds_after_owner_drop() {
    let mut h = harness();
    let mut state = state(&h.session);
    let n = 256 * 1024;
    let first = weights(&h.session, n, 1.);
    let first_ptr = first.as_bytes().as_ptr();
    let active = [1u8];
    let index = ((n - 1) as i64).to_le_bytes();
    let available = h.governor.available(Tier::Host);
    assert!(available > 16 * 1024);
    let pressure = h
        .governor
        .reserve(
            Tier::Host,
            available - 16 * 1024,
            MemoryRole::Activation,
            HolderId::new(993),
        )
        .unwrap();
    assert_eq!(h.governor.available(Tier::Host), 16 * 1024);
    // Both ordinary input staging and materializing this If capture would need
    // 1 MiB, far above the real remaining budget. The source backing is funded.
    let output = h
        .session
        .run_host_inputs_with_device_bindings(&refs(&first, &active, &index), &mut state)
        .unwrap();
    assert!(matches!(output.as_slice(), [None]));
    assert_eq!(state_value(&mut state), 1.);
    drop(pressure);
    // Allocate while the original owner is alive, guaranteeing a different
    // backing. A child may retain neither the old payload nor its old address.
    let second = weights(&h.session, n, -2.);
    assert_ne!(second.as_bytes().as_ptr(), first_ptr);
    // Completed CPU payloads can stay funded in the idle cache. Trim it
    // before and after dropping each owner to measure only live backing.
    h.buffer_memory.trim_idle(u64::MAX).unwrap();
    let before = h.governor.used(Tier::Host);
    drop(first);
    h.buffer_memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(before - h.governor.used(Tier::Host), (n * 4) as u64);
    let available = h.governor.available(Tier::Host);
    assert!(available > 16 * 1024);
    let pressure = h
        .governor
        .reserve(
            Tier::Host,
            available - 16 * 1024,
            MemoryRole::Activation,
            HolderId::new(994),
        )
        .unwrap();
    h.session
        .run_host_inputs_with_device_bindings(&refs(&second, &active, &index), &mut state)
        .unwrap();
    assert_eq!(state_value(&mut state), -1.);
    let inactive = [0u8];
    h.session
        .run_host_inputs_with_device_bindings(&refs(&second, &inactive, &index), &mut state)
        .unwrap();
    assert_eq!(state_value(&mut state), -1.);
    drop(pressure);
    h.buffer_memory.trim_idle(u64::MAX).unwrap();
    let before = h.governor.used(Tier::Host);
    drop(second);
    h.buffer_memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(before - h.governor.used(Tier::Host), (n * 4) as u64);
}

#[test]
fn scoped_host_device_binding_rejects_duplicate_owners_and_recovers_after_child_error() {
    let mut h = harness();
    let mut state = state(&h.session);
    let weights = weights(&h.session, 4, 3.);
    let active = [1u8];
    let index = 0i64.to_le_bytes();
    let args = refs(&weights, &active, &index);
    let duplicate = [args[0], args[0], args[1], args[2]];
    let error = h
        .session
        .run_host_inputs_with_device_bindings(&duplicate, &mut state)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("weights") && error.to_string().contains("more than once"),
        "{error:#}"
    );
    let scalar = 0f32.to_le_bytes();
    let mut duplicate = args.to_vec();
    duplicate.push((
        "state",
        HostTensorRef::new(DataType::Float32, &[], &scalar).unwrap(),
    ));
    let error = h
        .session
        .run_host_inputs_with_device_bindings(&duplicate, &mut state)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("state")
            && error.to_string().contains("exactly one input owner"),
        "{error:#}"
    );
    assert_eq!(state_value(&mut state), 0.);
    let invalid = 9i64.to_le_bytes();
    let error = h
        .session
        .run_host_inputs_with_device_bindings(&refs(&weights, &active, &invalid), &mut state)
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("Gather"), "{error:#}");
    assert_eq!(state_value(&mut state), 0.);
    h.session
        .run_host_inputs_with_device_bindings(&args, &mut state)
        .unwrap();
    assert_eq!(state_value(&mut state), 3.);
}

#[test]
fn scoped_host_device_binding_keeps_owned_staging_for_misaligned_host_values() {
    let mut h = harness();
    let mut state = state(&h.session);
    let mut storage = [0u8; 20];
    let offset = (5 - (storage.as_ptr() as usize) % 4) % 4;
    for chunk in storage[offset..offset + 16].chunks_exact_mut(4) {
        chunk.copy_from_slice(&2f32.to_le_bytes());
    }
    let active = [1u8];
    let index = 2i64.to_le_bytes();
    let args = [
        (
            "weights",
            HostTensorRef::new(DataType::Float32, &[4], &storage[offset..offset + 16]).unwrap(),
        ),
        (
            "active",
            HostTensorRef::new(DataType::Bool, &[], &active).unwrap(),
        ),
        (
            "index",
            HostTensorRef::new(DataType::Int64, &[], &index).unwrap(),
        ),
    ];
    h.session
        .run_host_inputs_with_device_bindings(&args, &mut state)
        .unwrap();
    assert_eq!(state_value(&mut state), 2.);
    // The next ordinary API remains usable; no temporary loan was promoted to
    // persistent input state or substituted for the real device binding owner.
    let replacement = Tensor::from_f32(&[4], &[5.; 4]).unwrap();
    let flag = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let index = Tensor::from_raw(DataType::Int64, vec![], &0i64.to_le_bytes()).unwrap();
    h.session
        .run_with_device_bindings(
            &[
                ("weights", &replacement),
                ("active", &flag),
                ("index", &index),
            ],
            &mut state,
        )
        .unwrap();
    assert_eq!(state_value(&mut state), 7.);
}
