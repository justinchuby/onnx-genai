use super::*;
use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
use onnx_runtime_memory_api::{DeviceKey, Tier};
use onnx_runtime_memory_governor::{
    LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};
use onnx_runtime_session::{HostTensorAllocator, OwnedHostArray};
use std::io::{Cursor, Read};
use std::sync::Mutex;

const LIMIT: u64 = 1024 * 1024;
fn decoder() -> (
    NativeDecodeSession,
    ProcessMemoryManager,
    Arc<LedgerGovernor>,
) {
    let (native, manager, books, _) = decoder_with_memory();
    (native, manager, books)
}
fn decoder_with_memory() -> (
    NativeDecodeSession,
    ProcessMemoryManager,
    Arc<LedgerGovernor>,
    CpuBufferMemory,
) {
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        LIMIT,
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
    let original = tests::tiny_decoder(false);
    let mut graph = original.graph().clone();
    drop(original);
    let logits = *graph
        .outputs
        .iter()
        .find(|&&id| graph.value(id).name.as_deref() == Some("logits"))
        .unwrap();
    let shape = graph.value(logits).shape.clone();
    let hidden = graph.create_named_value("hidden", DataType::Float32, shape);
    graph.insert_node(onnx_runtime_ir::Node::new(
        onnx_runtime_ir::NodeId(0),
        "Identity",
        vec![Some(logits)],
        vec![hidden],
    ));
    graph.add_output(hidden);
    let extra = graph.create_named_value("feature.extra", DataType::Float32, vec![2.into()]);
    let mut constant =
        onnx_runtime_ir::Node::new(onnx_runtime_ir::NodeId(0), "Constant", vec![], vec![extra]);
    constant.attributes.insert(
        "value".into(),
        onnx_runtime_ir::Attribute::Tensor(onnx_runtime_ir::TensorData::from_raw(
            DataType::Float32,
            vec![2],
            [7.0f32, 8.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        )),
    );
    graph.insert_node(constant);
    graph.add_output(extra);

    let session = InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(onnx_runtime_loader::WeightStore::new()),
        Path::new("."),
        cpu,
        None,
    )
    .unwrap();
    let mut io = tests::tiny_decoder_io();
    io.hidden_output = Some("hidden".into());
    let mut native = NativeDecodeSession::from_session_with_io(session, &io).unwrap();
    native
        .bind_semantic_payload_scope(
            crate::ProcessorAllocationScope::external_host(books.clone(), &manager).unwrap(),
        )
        .unwrap();
    native.state_identity = Some([7; 32]);
    (native, manager, books, memory)
}

#[test]
fn hidden_final_row_admits_before_copy_and_retries_with_independent_half_oracles() {
    let (native, manager, books, memory) = decoder_with_memory();
    let context = native.session.host_tensor_allocator().unwrap();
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
        let source = context.from_raw(dtype, vec![1, 2, 3], &bytes).unwrap();
        memory.trim_idle(u64::MAX).unwrap();
        assert_eq!(memory.retained_bytes(), 0);
        let blocker = context
            .array::<u8>(usize::try_from(books.available(Tier::Host) - 11).unwrap())
            .unwrap();
        let before = books.used(Tier::Host);
        let error = tensor::extract_owned_last_row(&source, &context).unwrap_err();
        assert!(format!("{error:#}").contains("admit Native hidden final row"));
        assert_eq!(books.used(Tier::Host), before);
        assert_eq!(manager.process_used(Tier::Host), before);
        assert_eq!(memory.retained_bytes(), 0);
        drop(blocker);
        let row = tensor::extract_owned_last_row(&source, &context).unwrap();
        assert_eq!(row.as_slice(), &[3., -4., 2.]);
    }
    drop(context);
    drop(native);
    let idle = memory.retained_bytes();
    assert_eq!(books.used(Tier::Host), idle);
    assert_eq!(manager.process_used(Tier::Host), idle);
    assert_eq!(memory.trim_idle(u64::MAX).unwrap(), idle);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
}

#[test]
fn real_forward_hidden_snapshots_share_funding_and_survive_replacement_and_source_drop() {
    let (mut native, manager, books, memory) = decoder_with_memory();
    let first_logits = native.decode(&[2, 3], 0).unwrap();
    assert_eq!(first_logits[0], [2.]);
    assert_eq!(first_logits[1], [3.]);
    let expected = vec![3.];
    assert_eq!(native.primary_conditioning().unwrap(), expected);
    let pointer = native.primary_conditioning().unwrap().as_ptr();
    let context = native.session.host_tensor_allocator().unwrap();
    let snapshot = native.snapshot_past().unwrap();
    assert_eq!(
        snapshot
            .last_conditioning
            .as_ref()
            .unwrap()
            .get("hidden")
            .unwrap()
            .as_ptr(),
        pointer
    );
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(memory.retained_bytes(), 0);
    let blocker = context
        .array::<u8>(usize::try_from(books.available(Tier::Host)).unwrap())
        .unwrap();
    let before = books.used(Tier::Host);
    let retained = snapshot.last_conditioning.clone().unwrap();
    assert_eq!(retained.get("hidden").unwrap().as_ptr(), pointer);
    assert_eq!(
        books.used(Tier::Host),
        before,
        "immutable clone needs no duplicate physical hidden allocation"
    );
    assert!(
        native.snapshot_past().is_err(),
        "real KV snapshot copies remain subject to admission"
    );
    assert_eq!(native.current_len(), 2);
    assert_eq!(native.primary_conditioning().unwrap(), expected);
    assert_eq!(books.used(Tier::Host), before);
    assert_eq!(manager.process_used(Tier::Host), before);
    assert_eq!(memory.retained_bytes(), 0);
    drop(blocker);
    drop(native.decode(&[5], 2).unwrap());
    assert_eq!(native.primary_conditioning().unwrap(), &[5.]);
    assert_eq!(
        first_logits[0],
        [2.],
        "retained first logits must survive a real subsequent forward"
    );
    assert_eq!(first_logits[1], [3.]);
    assert_eq!(retained.get("hidden").unwrap(), expected);
    native.restore_past_snapshot(&snapshot).unwrap();
    assert_eq!(native.primary_conditioning().unwrap().as_ptr(), pointer);
    drop(snapshot);
    drop(first_logits);
    drop(context);
    drop(native);
    assert_eq!(retained.get("hidden").unwrap(), expected);
    let live = (expected.len() * 4 + 16) as u64;
    let idle = memory.retained_bytes();
    assert_eq!(books.used(Tier::Host), live + idle);
    assert_eq!(manager.process_used(Tier::Host), live + idle);
    assert_eq!(memory.trim_idle(u64::MAX).unwrap(), idle);
    assert_eq!(retained.get("hidden").unwrap(), expected);
    assert_eq!(books.used(Tier::Host), live);
    assert_eq!(manager.process_used(Tier::Host), live);
    drop(retained);
    assert_eq!(memory.retained_bytes(), live);
    assert_eq!(books.used(Tier::Host), live);
    assert_eq!(manager.process_used(Tier::Host), live);
    assert_eq!(memory.trim_idle(u64::MAX).unwrap(), live);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
}

struct PressureReader<'a> {
    inner: Cursor<&'a [u8]>,
    trigger: u64,
    context: HostTensorAllocator,
    books: Arc<LedgerGovernor>,
    memory: CpuBufferMemory,
    blocker: Arc<Mutex<Option<OwnedHostArray<u8>>>>,
}
impl Read for PressureReader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let count = self.inner.read(buffer)?;
        if self.inner.position() == self.trigger && self.blocker.lock().unwrap().is_none() {
            self.memory
                .trim_idle(u64::MAX)
                .map_err(std::io::Error::other)?;
            let blocker = self
                .context
                .array::<u8>(usize::try_from(self.books.available(Tier::Host)).unwrap())
                .map_err(std::io::Error::other)?;
            *self.blocker.lock().unwrap() = Some(blocker);
        }
        Ok(count)
    }
}

#[test]
fn real_hidden_file_payload_denial_truncation_and_retry_keep_owned_values_and_source_state() {
    let (mut native, manager, books, memory) = decoder_with_memory();
    drop(native.decode(&[2, 3], 0).unwrap());
    let expected = vec![3.];
    assert_eq!(native.primary_conditioning().unwrap(), expected);
    let snapshot = native.snapshot_past().unwrap();
    let context = native.session.host_tensor_allocator().unwrap();
    let mut file = Vec::new();
    let layout = snapshot
        .portable_layout(NativeStateFileLimits::default(), books.as_ref())
        .unwrap();
    snapshot.write_portable_payload(&layout, &mut file).unwrap();
    drop(layout);
    let hidden_start = file.len() - expected.len() * 4;
    memory.trim_idle(u64::MAX).unwrap();
    let initial_used = books.used(Tier::Host);
    let initial_process = manager.process_used(Tier::Host);
    let blocker = Arc::new(Mutex::new(None));
    let mut pressured = PressureReader {
        inner: Cursor::new(&file),
        trigger: hidden_start as u64,
        context: context.clone(),
        books: books.clone(),
        memory: memory.clone(),
        blocker: blocker.clone(),
    };
    let error = read_target_payload(&native, &snapshot, &mut pressured, books.as_ref())
        .err()
        .expect("hidden payload must be denied before reading");
    assert!(
        format!("{error:#}").contains("admit Native conditioning file payload"),
        "{error:#}"
    );
    let blocked = blocker
        .lock()
        .unwrap()
        .as_ref()
        .expect("pressure must arm")
        .len() as u64;
    assert_eq!(books.used(Tier::Host), initial_used + blocked);
    assert_eq!(manager.process_used(Tier::Host), initial_process + blocked);
    assert_eq!(
        memory.retained_bytes(),
        0,
        "failed file candidate never becomes idle"
    );
    assert_eq!(native.current_len(), 2);
    assert_eq!(native.primary_conditioning().unwrap(), expected);
    drop(pressured);
    if let Some(blocker) = blocker.lock().unwrap().take() {
        blocker.require_backing_release();
        drop(blocker);
    }
    assert_eq!(books.used(Tier::Host), initial_used);
    assert_eq!(manager.process_used(Tier::Host), initial_process);
    assert!(
        read_target_payload(
            &native,
            &snapshot,
            &mut &file[..hidden_start + 1],
            books.as_ref()
        )
        .is_err()
    );
    assert_eq!(
        books.used(Tier::Host),
        initial_used,
        "truncated read must release every new candidate"
    );
    assert_eq!(manager.process_used(Tier::Host), initial_process);
    assert_eq!(memory.retained_bytes(), 0);
    let decoded =
        read_target_payload(&native, &snapshot, &mut file.as_slice(), books.as_ref()).unwrap();
    let restored = decoded.state.last_conditioning.clone().unwrap();
    assert_eq!(restored.get("hidden").unwrap(), expected);
    drop(decoded);
    drop(snapshot);
    drop(context);
    drop(native);
    assert_eq!(restored.get("hidden").unwrap(), expected);
    let live = (expected.len() * 4 + 16) as u64;
    let metadata = restored.imported_owner_metadata_bytes().unwrap();
    assert!(
        metadata > 0,
        "actual imported wrapper and shared publication admissions remain with the escaped alias"
    );
    let idle = memory.retained_bytes();
    assert_eq!(books.used(Tier::Host), live + metadata + idle);
    assert_eq!(manager.process_used(Tier::Host), live + metadata + idle);
    assert_eq!(memory.trim_idle(u64::MAX).unwrap(), idle);
    assert_eq!(restored.get("hidden").unwrap(), expected);
    assert_eq!(books.used(Tier::Host), live + metadata);
    assert_eq!(manager.process_used(Tier::Host), live + metadata);
    drop(restored);
    assert_eq!(memory.retained_bytes(), live);
    assert_eq!(books.used(Tier::Host), live);
    assert_eq!(manager.process_used(Tier::Host), live);
    assert_eq!(memory.trim_idle(u64::MAX).unwrap(), live);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
}

#[test]
fn named_conditioning_real_forward_snapshot_and_file_preserve_unequal_widths() -> anyhow::Result<()>
{
    let (mut native, manager, books, memory) = decoder_with_memory();
    native.declare_conditioning_outputs(&["feature.extra".into(), "hidden".into()])?;
    drop(native.decode(&[2, 3], 0)?);
    assert_eq!(native.conditioning_output("hidden"), Some([3.].as_slice()));
    assert_eq!(
        native.conditioning_output("feature.extra"),
        Some([7., 8.].as_slice())
    );
    assert!(native.conditioning_output("absent").is_none());
    let snapshot = native.snapshot_past()?;
    let before = books.used(Tier::Host);
    let retained = snapshot.last_conditioning.clone().unwrap();
    assert_eq!(retained.bytes()?, 3 * 4 + 3 * 8);
    assert_eq!(books.used(Tier::Host), before);
    drop(native.decode(&[5], 2)?);
    native.restore_past_snapshot(&snapshot)?;
    assert_eq!(native.primary_conditioning(), Some([3.].as_slice()));
    assert_eq!(
        native.conditioning_output("feature.extra"),
        Some([7., 8.].as_slice())
    );
    let (mut other, _, _) = decoder();
    drop(other.decode(&[9], 0)?);
    let error = other.restore_past_snapshot(&snapshot).unwrap_err();
    assert!(format!("{error:#}").contains("binding inventory differs"));
    assert_eq!(
        other.primary_conditioning(),
        Some([9.].as_slice()),
        "inventory failure makes no state writes"
    );
    let allocator = native.session.host_tensor_allocator()?;
    let mut file = Vec::new();
    let layout = snapshot.portable_layout(NativeStateFileLimits::default(), books.as_ref())?;
    snapshot.write_portable_payload(&layout, &mut file)?;
    drop(layout);
    let decoded = read_target_payload(&native, &snapshot, &mut file.as_slice(), books.as_ref())?;
    assert_eq!(decoded.state.last_conditioning.as_ref().unwrap(), &retained);
    drop(decoded);
    drop(snapshot);
    drop(native);
    drop(allocator);
    let live = retained.bytes()?;
    let idle = memory.retained_bytes();
    assert_eq!(books.used(Tier::Host), live + idle);
    assert_eq!(manager.process_used(Tier::Host), live + idle);
    assert_eq!(memory.trim_idle(u64::MAX)?, idle);
    assert_eq!(books.used(Tier::Host), live);
    assert_eq!(manager.process_used(Tier::Host), live);
    assert_eq!(retained.get("hidden"), Some([3.].as_slice()));
    assert_eq!(retained.get("feature.extra"), Some([7., 8.].as_slice()));
    drop(retained);
    assert_eq!(memory.retained_bytes(), live);
    assert_eq!(books.used(Tier::Host), live);
    assert_eq!(manager.process_used(Tier::Host), live);
    assert_eq!(memory.trim_idle(u64::MAX)?, live);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert!(manager.snapshot()?.allocations.is_empty());
    Ok(())
}

#[test]
fn named_conditioning_partial_admission_refunds_offsets_and_retries() -> anyhow::Result<()> {
    let (native, manager, books) = decoder();
    let allocator = native.session.host_tensor_allocator()?;
    let names: Arc<[String]> = vec!["opaque.first".into(), "opaque.second".into()].into();
    let tensors = [
        Tensor::from_f32(&[1], &[3.])?,
        Tensor::from_f32(&[2], &[7., 8.])?,
    ];
    let blocker = allocator.array::<u8>(usize::try_from(books.available(Tier::Host) - 35)?)?;
    let used = books.used(Tier::Host);
    let error = NativeConditioningOutputs::from_cpu_tensors(names.clone(), &tensors, &allocator)
        .unwrap_err();
    assert!(format!("{error:#}").contains("admit all Native conditioning values"));
    assert_eq!(
        books.used(Tier::Host),
        used,
        "failed values admission refunds already admitted offsets"
    );
    drop(blocker);
    let outputs = NativeConditioningOutputs::from_cpu_tensors(names, &tensors, &allocator)?;
    assert_eq!(outputs.get("opaque.first"), Some([3.].as_slice()));
    assert_eq!(outputs.get("opaque.second"), Some([7., 8.].as_slice()));
    let shared = outputs.clone();
    drop(outputs);
    drop(allocator);
    drop(native);
    assert_eq!(books.used(Tier::Host), shared.bytes()?);
    drop(shared);
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot()?.allocations.is_empty());
    Ok(())
}

#[test]
fn conditioning_binding_admission_is_complete_and_does_not_mutate_on_error() -> anyhow::Result<()> {
    let (mut native, _, _) = decoder();
    for (names, message) in [
        (
            vec!["feature.extra".into(), "feature.extra".into()],
            "duplicated",
        ),
        (vec!["missing".into()], "not a declared graph output"),
        (vec!["logits".into()], "overlaps logits or mutable state"),
    ] {
        let error = native.declare_conditioning_outputs(&names).unwrap_err();
        assert!(format!("{error:#}").contains(message), "{error:#}");
        assert_eq!(native.conditioning_outputs.as_ref(), &["hidden"]);
        assert_eq!(native.current_len(), 0);
    }
    native.declare_conditioning_outputs(&["feature.extra".into()])?;
    drop(native.decode(&[2], 0)?);
    let error = native.declare_conditioning_outputs(&[]).unwrap_err();
    assert!(format!("{error:#}").contains("cannot change after a forward"));
    assert_eq!(
        native.conditioning_output("feature.extra"),
        Some([7., 8.].as_slice())
    );
    assert_eq!(native.current_len(), 1);
    Ok(())
}

struct TargetPayload {
    state: NativePastSnapshot,
}
fn read_target_payload(
    native: &NativeDecodeSession,
    source: &NativePastSnapshot,
    reader: &mut impl std::io::Read,
    memory: &dyn onnx_runtime_memory_governor::MemoryGovernor,
) -> anyhow::Result<TargetPayload> {
    let limits = NativeStateFileLimits::default();
    let layout = source.portable_layout(limits, memory)?;
    let proof = native.validate_portable_layout(layout, limits, memory)?;
    let raw_metadata = Arc::new(memory.reserve(
        onnx_runtime_memory_api::Tier::Host,
        0,
        crate::engine::Holder::NativeSessionSnapshot.role(),
        crate::engine::Holder::NativeSessionSnapshot.id(),
    )?);
    let publication = crate::native_file_publication::NativeFilePublication::new(
        native.semantic_payload_scope()?,
    )?;
    let state = native.read_portable_payload(
        proof,
        reader,
        memory,
        raw_metadata,
        publication.read_lease(),
    )?;
    publication.commit();
    Ok(TargetPayload { state })
}
