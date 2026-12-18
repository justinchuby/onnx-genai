use super::*;
use std::time::Duration;

use nxrt_ep_api::{
    ExecutionProvider, ExternalMmapRegion, LazyWeight, MmapRegionSource, ResidentWeight,
    WeightHandleError,
};
use nxrt_memory_api::Tier;
use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};

use crate::error::driver_err;
use crate::test_support::EnvVarGuard;

#[cfg(feature = "gpu-tests")]
#[test]
fn authored_storage_attention_cannot_claim_capacity_with_a_holey_mask() {
    use nxrt_ir::storage_attention::{MASK_CAPACITY, OP, SOURCE_OPSET};
    use nxrt_ir::{Attribute, TensorData, WeightRef, static_shape};

    let provider = CudaExecutionProvider::initialized(0)
        .expect("StorageAttention provenance regression requires a working CUDA device")
        .with_generated_prefix_mask("generated_prefix_mask".into());
    let mut graph = Graph::new();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let dims = [
            [1, 1, 1, 2],
            [1, 1, 1, 2],
            [1, 1, 1, 2],
            [1, 1, 1, 3],
            [1, 1, 3, 2],
            [1, 1, 3, 2],
        ];
        let shapes = dims.map(static_shape);
        let types = [
            DataType::Float32,
            dtype,
            dtype,
            DataType::Bool,
            dtype,
            dtype,
        ];
        let inputs = std::array::from_fn::<_, 6, _>(|slot| {
            graph.create_value(types[slot], shapes[slot].clone())
        });
        graph.set_initializer(
            inputs[3],
            WeightRef::Inline(
                TensorData::from_raw(DataType::Bool, dims[3].to_vec(), vec![1, 0, 1]).into(),
            ),
        );
        let y = graph.create_value(DataType::Float32, shapes[0].clone());
        let present_k = graph.create_value(dtype, shapes[4].clone());
        let present_v = graph.create_value(dtype, shapes[5].clone());
        let mut authored = Node::new(
            NodeId(0),
            OP,
            inputs.map(Some).to_vec(),
            vec![y, present_k, present_v],
        );
        authored.set_domain(nxrt_ir::RUNTIME_DOMAIN);
        for (attr, value) in [(MASK_CAPACITY, 1), (SOURCE_OPSET, 25), ("is_causal", 1)] {
            authored
                .attributes
                .insert(attr.into(), Attribute::Int(value));
        }
        let id = graph.insert_node(authored);
        let authored = graph.node(id);
        let layout = vec![TensorLayout::contiguous(); inputs.len()];
        assert!(
            !provider
                .supports_op(authored, 1, &shapes, &types, &layout)
                .is_supported()
        );
        let concrete = dims.map(|shape| shape.to_vec());
        match provider.get_kernel(authored, &concrete, 1) {
            Err(error) => assert!(error.to_string().contains("rewrite proof"), "{error}"),
            Ok(_) => panic!(
                "a directly authored op could append into KV using the first false in [1,0,1]"
            ),
        }
    }
}

#[cfg(feature = "gpu-tests")]
#[test]
fn semantic_state_uses_cuda_factory_for_verified_gguf_and_random_nodes() {
    use nxrt_ir::dequantize_packed::Format;
    use nxrt_ir::gguf_functions::{DOMAIN, PACKED_GET_ROWS, PackedGetRows, verify_tag};

    let provider = CudaExecutionProvider::initialized(0)
        .expect("CUDA semantic state regression requires CUDA");
    let counts = provider.runtime().transfer_counts();
    let function = PackedGetRows {
        format: Format::Q8_0,
        shape: vec![16, 64],
        batch_dims: 0,
        output_dtype: DataType::Float32,
    }
    .function()
    .unwrap();
    let mut gather = Node::new(
        NodeId(0),
        PACKED_GET_ROWS,
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    gather.set_domain(DOMAIN);
    gather.overload = function.overload.clone();
    assert!(matches!(
        provider.create_node_run_state(&gather, 1),
        Err(EpError::NoEpForOp { .. })
    ));
    gather.set_verified_function_specialization(std::num::NonZeroU8::new(
        verify_tag(&function).expect("packed GetRows function must verify"),
    ));
    assert!(
        provider
            .create_node_run_state(&gather, 1)
            .unwrap()
            .is_none()
    );

    let mut random = Node::new(NodeId(1), "RandomUniform", vec![], vec![ValueId(3)]);
    random
        .attributes
        .insert("shape".into(), nxrt_ir::Attribute::Ints(vec![1]));
    let state = provider
        .create_node_run_state(&random, 29)
        .unwrap()
        .unwrap();
    let reference = nxrt_ep_api::random::Generator::initial_node_run_state();
    assert_eq!(state.portable_schema(), reference.portable_schema());
    assert_eq!(state.portable_len(), reference.portable_len());
    let mut bytes = vec![0; state.portable_len()];
    state.write_portable(&mut bytes).unwrap();
    reference.validate_portable(&bytes).unwrap();
    assert_eq!(provider.runtime().transfer_counts(), counts);
}

#[test]
fn sealed_upload_failure_keeps_typed_upload_and_retirement_causes() {
    let upload = EpError::Backend {
        operation: "test upload",
        source: Box::new(std::io::Error::other("DMA unavailable")),
    };
    let error = sealed_upload_failure(upload, Some(EpError::AlignmentError));
    let text = error.to_string();
    assert!(
        text.contains("DMA unavailable") && text.contains("retained-release diagnostics"),
        "{text}"
    );
    let mut cause: &dyn std::error::Error = &error;
    let mut found_pair = false;
    let mut found_io = false;
    loop {
        if let Some(pair) = cause.downcast_ref::<SealedUploadRetirementError>() {
            assert!(matches!(pair.retirement, EpError::AlignmentError));
            found_pair = true;
        }
        if let Some(io) = cause.downcast_ref::<std::io::Error>() {
            assert_eq!(io.kind(), std::io::ErrorKind::Other);
            found_io = true;
        }
        match cause.source() {
            Some(source) => cause = source,
            None => break,
        }
    }
    assert!(found_pair && found_io);
}

#[cfg(feature = "gpu-tests")]
#[test]
fn sealed_weights_share_native_admission_and_refuse_capture_before_allocation() {
    use nxrt_memory_api::Tier;
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new(64 << 20, 0, 0)));
    let provider = CudaExecutionProvider::new_with_offload_policy_and_governor(
        0,
        DeviceOffloadPolicy {
            managed_no_spill: true,
            managed_limit_bytes: Some(64 << 20),
            ..DeviceOffloadPolicy::default()
        },
        governor,
    )
    .expect("sealed native admission regression requires CUDA");
    let runtime = provider.runtime();
    let manager = provider.process_memory_manager();
    let bytes = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let before = manager.snapshot().unwrap().allocations.len();
    let counts = provider.device_allocation_counts().unwrap();
    let transfers = runtime.transfer_counts();
    provider
        .allocation_domain
        .fail_next_allocation
        .store(true, Ordering::Release);
    let exclusion = nxrt_cuda_memory::capture_gate::CaptureExclusion::acquire();
    runtime
        .stream()
        .begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .unwrap();
    for through_trait in [false, true] {
        let error = if through_trait {
            provider.upload_sealed_constant(&bytes, 256).err().unwrap()
        } else {
            provider.upload_sealed(&bytes, 256).err().unwrap()
        };
        assert!(error.to_string().contains("capture"), "{error}");
    }
    assert!(
        provider
            .allocation_domain
            .fail_next_allocation
            .load(Ordering::Acquire),
        "capture refusal cannot consume the next real allocation's injected failure"
    );
    assert_eq!(manager.snapshot().unwrap().allocations.len(), before);
    assert_eq!(provider.device_allocation_counts().unwrap(), counts);
    assert_eq!(runtime.transfer_counts(), transfers);
    assert_eq!(
        runtime.stream_capture_status().unwrap(),
        cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE
    );
    runtime.test_end_unregistered_graph_capture().unwrap();
    drop(exclusion);
    assert!(matches!(
        provider.upload_sealed(&bytes, 256).err().unwrap(),
        EpError::OutOfMemory { .. }
    ));
    assert!(
        !provider
            .allocation_domain
            .fail_next_allocation
            .load(Ordering::Acquire)
    );
    assert_eq!(manager.snapshot().unwrap().allocations.len(), before);

    let owner = provider.upload_sealed(&bytes, 256).unwrap();
    let settlement = owner
        .buffer
        .as_ref()
        .unwrap()
        .managed_settlement_wait()
        .unwrap();
    let snapshot = manager.snapshot().unwrap();
    let record = snapshot
        .allocations
        .iter()
        .find(|a| a.identity == owner.identity)
        .unwrap();
    assert_eq!(record.role, MemoryRole::Weights);
    assert_eq!(record.tier, Tier::Device);
    assert_eq!(record.charge_mode, AllocationChargeMode::AuthorityManaged);
    assert_eq!(record.unattributed_bytes, 0);
    assert_eq!(
        record.process_reserved_bytes, 0,
        "shared mapped authority cannot be reserved a second time at process level"
    );
    let mut actual = [0u8; 8];
    unsafe {
        runtime
            .dtoh(
                &mut actual,
                owner.buffer.as_ref().unwrap().as_ptr() as usize as u64,
            )
            .unwrap();
    }
    assert_eq!(actual, bytes);
    drop(owner);
    assert_eq!(
        settlement.wait(Duration::from_secs(30)),
        AllocationSettlementStatus::Released
    );
    assert_eq!(settlement.charged_bytes(), 0);
    provider.wait_for_deferred_releases().unwrap();

    let counts = provider.device_allocation_counts().unwrap();
    let completed = provider.deferred_release_stats().completed;
    runtime.fail_warm_transaction_at_for_test(1);
    let error = provider.upload_sealed(&bytes, 256).err().unwrap();
    assert!(
        error
            .to_string()
            .contains("injected staged warm-cache failure"),
        "{error}"
    );
    provider.wait_for_deferred_releases().unwrap();
    let after = provider.device_allocation_counts().unwrap();
    assert_eq!(after.0, counts.0 + 1);
    assert_eq!(after.1, counts.1 + 1);
    assert_eq!(provider.deferred_release_stats().completed, completed + 1);
    assert_eq!(provider.deferred_release_stats().quarantined, 0);
}

#[test]
fn paused_finalizer_cannot_publish_after_retirement_or_admission_replacement() {
    let admission = RouteFinalizationAdmission {
        token: 7,
        readiness: ExecutorArtifactReadinessEpoch::new(3),
    };
    let mut state = ExecutorRouteResidencyState {
        finalization_admission: Some(admission),
        ..Default::default()
    };
    assert!(route_finalization_commit_is_live(
        Some(&state),
        admission,
        false
    ));

    state.drained = true;
    assert!(!route_finalization_commit_is_live(
        Some(&state),
        admission,
        false
    ));
    state.drained = false;
    state.finalization_admission = Some(RouteFinalizationAdmission {
        token: 8,
        readiness: admission.readiness,
    });
    assert!(!route_finalization_commit_is_live(
        Some(&state),
        admission,
        false
    ));
    state.finalization_admission = Some(admission);
    assert!(!route_finalization_commit_is_live(
        Some(&state),
        admission,
        true
    ));
    assert!(!route_finalization_commit_is_live(None, admission, false));
}

#[test]
fn known_unsafe_byte_aware_residency_is_rejected_before_cuda_initialization() {
    let error = validate_offload_policy(&DeviceOffloadPolicy {
        byte_aware_residency: true,
        ..DeviceOffloadPolicy::default()
    })
    .expect_err("known-corrupting residency policy must fail closed");

    assert!(error.to_string().contains("token-identity corruption"));
}

struct HostMmap {
    mapping_id: usize,
    bytes: Vec<u8>,
}

impl MmapRegionSource for HostMmap {
    fn region_bytes(
        &self,
        region: &ExternalMmapRegion,
    ) -> std::result::Result<&[u8], WeightHandleError> {
        if region.mapping_id != self.mapping_id {
            return Err(WeightHandleError::DeviceBinding(format!(
                "unknown mapping {}",
                region.mapping_id
            )));
        }
        let end = region
            .offset
            .checked_add(region.len)
            .ok_or_else(|| WeightHandleError::DeviceBinding("region overflow".into()))?;
        self.bytes
            .get(region.offset..end)
            .ok_or_else(|| WeightHandleError::DeviceBinding("region out of bounds".into()))
    }

    fn full_mapping_bytes(&self, mapping_id: usize) -> Option<&[u8]> {
        (mapping_id == self.mapping_id).then_some(self.bytes.as_slice())
    }
}

fn lazy_weight_bytes(bytes: &[u8], offset: usize) -> (LazyWeight, HostMmap) {
    let mapping_id = 71;
    let len = bytes.len();
    let mut backing = vec![0xAB; offset];
    backing.extend_from_slice(bytes);
    let host = HostMmap {
        mapping_id,
        bytes: backing,
    };
    let region = ExternalMmapRegion {
        mapping_id,
        offset,
        len,
    };
    let shape = vec![len];
    let resident = bytes.to_vec();
    let lazy = LazyWeight::block_quantized_moe(DataType::Uint8, shape.clone(), vec![region], {
        let shape = shape.clone();
        move || ResidentWeight::new(DataType::Uint8, shape.clone(), resident.clone())
    })
    .expect("lazy weight");
    (lazy, host)
}

/// The bug behind #1288/#1514 was a fixed 64 GiB reservation on a card
/// whose VRAM is 80 GiB, so the arena could not even span the device it
/// served. Whatever else the ladder does, its first rung must leave room
/// for the metadata-less KV carve's ~1.2x *device free*.
#[test]
fn reservation_ladder_leads_with_a_large_multiple_of_device_vram() {
    let a100_80gb = 85_094_825_984usize;
    let ladder = reservation_ladder_from_total(Some(a100_80gb));
    assert_eq!(ladder[0], a100_80gb * RESERVATION_VRAM_MULTIPLE);
    assert!(
        ladder[0] > a100_80gb * 2,
        "an arena must span far more than the card it serves, got {} for {a100_80gb} bytes of \
         VRAM",
        ladder[0]
    );
}

/// A card small enough that a multiple of its VRAM would be *less* headroom
/// than the floor must still get the floor: address space is close to free,
/// so there is no reason to hand a small card a small arena.
#[test]
fn reservation_ladder_floors_small_cards_and_unknown_vram() {
    let rtx_4060_8gb = 8usize << 30;
    assert_eq!(
        reservation_ladder_from_total(Some(rtx_4060_8gb))[0],
        RESERVATION_FLOOR_BYTES
    );
    assert_eq!(
        reservation_ladder_from_total(None)[0],
        RESERVATION_FLOOR_BYTES,
        "a driver that will not report VRAM must not collapse the arena"
    );
}

/// The ladder exists so a platform with a tighter address space still lands
/// on a *ledgered* arena rather than the unaccounted `cuMemAlloc` fallback,
/// which means it has to descend and it has to terminate.
#[test]
fn reservation_ladder_descends_by_halves_to_the_minimum() {
    let ladder = reservation_ladder_from_total(Some(85_094_825_984));
    assert!(
        ladder.windows(2).all(|pair| pair[0] > pair[1]),
        "ladder must be strictly descending: {ladder:?}"
    );
    assert_eq!(*ladder.last().unwrap(), RESERVATION_MIN_BYTES);
    assert!(
        ladder.iter().all(|&size| size >= RESERVATION_MIN_BYTES),
        "no rung may drop below the minimum: {ladder:?}"
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn explicit_ep_sync_drains_compute_and_copy_streams_when_eager_sync_is_deferred() {
    use cudarc::driver::{LaunchConfig, PushKernelArg};

    let Ok(ep) = CudaExecutionProvider::initialized(0) else {
        eprintln!("skipping explicit sync test: CUDA EP unavailable");
        return;
    };
    let runtime = ep.runtime();
    runtime.set_defer_eager_sync(true);
    let spin_delay = runtime
        .nvrtc_function(
            "cuda_ep_explicit_sync_test",
            r#"
extern "C" __global__ void spin_delay(long long spin) {
long long start = clock64();
while (clock64() - start < spin) { }
}
"#,
            "spin_delay",
        )
        .unwrap();

    let spin: i64 = 100_000_000;
    let mut compute = runtime.stream().launch_builder(&spin_delay);
    compute.arg(&spin);
    unsafe { compute.launch(LaunchConfig::for_num_elems(1)).unwrap() };
    let mut copy = runtime.copy_stream().launch_builder(&spin_delay);
    copy.arg(&spin);
    unsafe { copy.launch(LaunchConfig::for_num_elems(1)).unwrap() };

    let context = runtime.cuda_context();
    let compute_done = context.new_event(None).unwrap();
    compute_done.record(runtime.stream()).unwrap();
    let copy_done = context.new_event(None).unwrap();
    copy_done.record(runtime.copy_stream()).unwrap();
    assert!(
        !compute_done.is_complete() || !copy_done.is_complete(),
        "the delayed work must still be pending before the explicit boundary"
    );

    ExecutionProvider::sync(&ep).unwrap();
    assert!(
        compute_done.is_complete() && copy_done.is_complete(),
        "ExecutionProvider::sync must block until both CUDA streams complete"
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn governed_provider_lazy_weight_page_in_refuses_silent_alloc_raw_fallback_without_a_mapped_allowance()
 {
    let mut env = EnvVarGuard::acquire();
    env.set(
        crate::vmm_allocator::CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV,
        "0",
    );

    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new(8 << 30, 0, 0)));
    let provider = match CudaExecutionProvider::initialized_with_offload_policy_and_governor(
        0,
        DeviceOffloadPolicy {
            enabled: true,
            device_budget_bytes: Some((2usize << 20) as u64),
            ..DeviceOffloadPolicy::default()
        },
        governor,
    ) {
        Ok(provider) => provider,
        Err(error) => {
            eprintln!("skipping governed lazy-weight fallback test: CUDA EP unavailable ({error})");
            return;
        }
    };
    let residency = provider.residency().expect("weight offload residency");
    assert!(
        residency.stable_va_paging_active(),
        "the governed no-pool VMM path must still install stable-VA weight paging"
    );
    let arena = provider
        .allocation_domain
        .memory
        .vmm()
        .expect("built-in VMM allocator");
    assert!(
        arena.physical_pool_stats().is_none(),
        "premise: this covers the no-pool governed VMM path"
    );

    let payload = vec![0x5Au8; 4096];
    let (lazy, host) = lazy_weight_bytes(&payload, 128);
    let before = provider.runtime().allocation_counts();
    let error = ExecutionProvider::page_lazy_weight(&provider, 1, &lazy, &host)
        .expect_err("page-in must fail closed until the mapped allowance is adopted");
    assert!(
        error.to_string().contains("mapped-byte allowance"),
        "the refusal must explain the missing governed allowance: {error}"
    );
    assert_eq!(
        provider.runtime().allocation_counts(),
        before,
        "a refused governed page-in must not silently fall back to alloc_raw"
    );
    assert_eq!(
        residency.stats().page_ins,
        0,
        "a pre-admission refusal must not mutate residency state"
    );
    assert_eq!(
        arena.committed_and_reserved().0,
        0,
        "a refused page-in must not commit any VMM bytes"
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn governed_provider_lazy_weight_paging_uses_vmm_without_raw_alloc_even_without_a_physical_pool() {
    let mut env = EnvVarGuard::acquire();
    env.set(
        crate::vmm_allocator::CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV,
        "0",
    );

    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new(8 << 30, 0, 0)));
    let provider_governor: Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync> =
        governor.clone();
    let provider = match CudaExecutionProvider::initialized_with_offload_policy_and_governor(
        0,
        DeviceOffloadPolicy {
            enabled: true,
            device_budget_bytes: Some((2usize << 20) as u64),
            ..DeviceOffloadPolicy::default()
        },
        provider_governor,
    ) {
        Ok(provider) => provider,
        Err(error) => {
            eprintln!("skipping governed lazy-weight VMM test: CUDA EP unavailable ({error})");
            return;
        }
    };
    let residency = provider.residency().expect("weight offload residency");
    assert!(
        residency.stable_va_paging_active(),
        "the governed no-pool VMM path must still install stable-VA weight paging"
    );
    let arena = Arc::clone(
        provider
            .allocation_domain
            .memory
            .vmm()
            .expect("built-in VMM allocator"),
    );
    assert!(
        arena.physical_pool_stats().is_none(),
        "premise: this covers the no-pool governed VMM path"
    );
    provider
        .adopt_memory_governor(governor.as_ref(), Tier::Device, HolderId::new(915))
        .expect("adopt mapped weight allowance");

    let runtime = Arc::clone(provider.runtime());
    let before = runtime.allocation_counts();
    let payload = vec![0x41u8; 4096];
    let (lazy, host) = lazy_weight_bytes(&payload, 256);
    let paged = ExecutionProvider::page_lazy_weight(&provider, 7, &lazy, &host)
        .expect("page-in succeeds")
        .expect("offload enabled");
    assert_eq!(paged.len(), payload.len());
    assert_eq!(
        runtime.allocation_counts(),
        before,
        "governed VMM weight pages must not allocate through alloc_raw"
    );
    assert!(
        arena.committed_and_reserved().0 > 0,
        "the VMM allocator must own committed bytes for the paged weight"
    );
    let stats = residency.stats();
    assert_eq!(stats.page_ins, 1);
    assert_eq!(stats.evictions, 0);
    assert!(
        stats.mapped_physical_bytes > 0,
        "the governed path must account mapped bytes through the weight allowance"
    );

    let queue = Arc::clone(provider.release_queue());
    drop(paged);
    drop(provider);
    assert!(
        queue.wait_until_idle(Duration::from_secs(30)),
        "provider teardown must flush deferred VMM weight releases: {:?}",
        queue.stats()
    );
    assert_eq!(
        runtime.allocation_counts(),
        before,
        "teardown of a governed VMM weight page must not free through free_raw"
    );
    assert_eq!(
        arena.committed_and_reserved().0,
        0,
        "teardown must release the committed VMM bytes after the deferred queue drains"
    );
    assert_eq!(
        queue.stats().quarantined,
        0,
        "teardown must not retain ownership on the success path"
    );
}

#[derive(Debug)]
struct WorkspaceTestPin;

fn managed_host_workspace_with_funding(
    bytes: usize,
) -> (
    WorkspaceAllocation,
    nxrt_memory_governor::ProcessMemoryManager,
    Arc<nxrt_memory_governor::LedgerGovernor>,
) {
    use nxrt_memory_api::{DeviceKey, HostAllocator, MemoryRole, Tier};
    use nxrt_memory_governor::{
        AllocationPublication, AllocationRequest, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };

    let manager = ProcessMemoryManager::new().unwrap();
    let context = manager
        .register_provider_context(DeviceKey::HOST, "test context", Arc::new(WorkspaceTestPin))
        .unwrap();
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        4096,
        0,
    )));
    let authority = manager
        .register_authority(
            DeviceKey::HOST,
            "test authority",
            Arc::new(WorkspaceTestPin),
            governor.clone() as Arc<dyn MemoryGovernor + Send + Sync>,
        )
        .unwrap();
    let holder = manager
        .register_holder(&authority, "test workspace", None)
        .unwrap();
    let mechanism = manager
        .register_allocator(
            &context,
            &authority,
            "host allocator",
            Arc::new(HostAllocator),
        )
        .unwrap();
    let owner = manager
        .bind_registered(&mechanism)
        .unwrap()
        .allocate(
            AllocationRequest::managed(
                bytes,
                16,
                Tier::Host,
                MemoryRole::Workspace { step_scoped: true },
                holder,
                bytes as u64,
            ),
            AllocationPublication::exclusive(bytes as u64, bytes as u64, bytes as u64),
        )
        .unwrap();
    (
        WorkspaceAllocation::new(DeviceBuffer::from_managed_allocation(
            Box::new(owner),
            DeviceId::cpu(),
        )),
        manager,
        governor,
    )
}

fn managed_host_workspace(bytes: usize) -> WorkspaceAllocation {
    managed_host_workspace_with_funding(bytes).0
}

#[test]
fn unsupported_nonretaining_retirement_preserves_host_fixture_funding_in_quarantine() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{ManagedAllocationState, MemoryGovernor};
    let (workspace, manager, books) = managed_host_workspace_with_funding(64);
    let buffer = workspace.into_buffer();
    let owner = buffer.into_bound_ownership().unwrap();
    let owner = require_supported_retirement(owner, false).unwrap();
    let BoundBufferOwnership::Managed(owner) = owner else {
        panic!("fixture lost actual managed owner");
    };
    assert!(owner.release_now().unwrap().is_complete());
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);

    let (mut workspace, manager, books) = managed_host_workspace_with_funding(64);
    workspace.buffer_mut().require_backing_release();
    let buffer = workspace.into_buffer();
    let required = buffer.requires_backing_release();
    let owner = buffer.into_bound_ownership().unwrap();
    let error = require_supported_retirement(owner, required).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("CUDA physical pool does not support ordered nonretaining retirement")
    );
    assert_eq!(books.used(Tier::Host), 64);
    assert_eq!(manager.process_used(Tier::Host), 64);
    let allocations = manager.snapshot().unwrap().allocations;
    assert_eq!(allocations.len(), 1);
    assert_eq!(allocations[0].state, ManagedAllocationState::Quarantined);
}

fn release_managed_workspace(workspace: WorkspaceAllocation) {
    let buffer = workspace.into_buffer();
    let BoundBufferOwnership::Managed(owner) = buffer.into_bound_ownership().unwrap() else {
        panic!("test workspace lost manager ownership");
    };
    assert!(owner.release_now().unwrap().is_complete());
}

#[derive(Debug)]
struct TestReleaseFence(bool);

impl nxrt_cuda_memory::deferred_release::ReleaseFence for TestReleaseFence {
    fn is_complete(&self) -> bool {
        self.0
    }
}

#[derive(Debug)]
struct SequencedFenceSource {
    recorded: std::sync::atomic::AtomicUsize,
}

impl nxrt_cuda_memory::deferred_release::ReleaseFenceSource for SequencedFenceSource {
    fn record(
        &self,
    ) -> std::result::Result<Vec<Box<dyn nxrt_cuda_memory::deferred_release::ReleaseFence>>, String>
    {
        let index = self
            .recorded
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(vec![Box::new(TestReleaseFence(index != 0))])
    }
}

#[derive(Debug)]
struct UnrelatedRelease;

impl DeferredReleaseAction for UnrelatedRelease {
    fn execute(self: Box<Self>) -> DeferredActionOutcome {
        DeferredActionOutcome::released(0)
    }

    fn label(&self) -> &'static str {
        "unrelated"
    }
}

#[derive(Debug, Default)]
struct NativeReleaseProbe {
    calls: std::sync::atomic::AtomicUsize,
    completed: std::sync::atomic::AtomicUsize,
}

impl ReleaseObserver for NativeReleaseProbe {
    fn released(&self, outcome: &AllocationReleaseOutcome) {
        self.calls.fetch_add(1, Ordering::AcqRel);
        if outcome.is_complete() {
            self.completed.fetch_add(1, Ordering::AcqRel);
        }
    }
}

fn enqueue_managed_workspace_release(
    queue: &CudaDeferredReleaseQueue,
    workspace: WorkspaceAllocation,
) {
    enqueue_native_release(
        queue,
        workspace.into_buffer().into_bound_ownership().unwrap(),
        Arc::new(NativeReleaseProbe::default()),
    )
    .unwrap();
}

#[derive(Debug)]
struct NativeReleaseFence(Arc<AtomicBool>);
impl nxrt_cuda_memory::deferred_release::ReleaseFence for NativeReleaseFence {
    fn is_complete(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

#[derive(Debug)]
struct NativeReleaseFences {
    ready: [Arc<AtomicBool>; 2],
    refuse_recording: bool,
}
impl nxrt_cuda_memory::deferred_release::ReleaseFenceSource for NativeReleaseFences {
    fn record(
        &self,
    ) -> std::result::Result<Vec<Box<dyn nxrt_cuda_memory::deferred_release::ReleaseFence>>, String>
    {
        if self.refuse_recording {
            return Err("test completion event unavailable".into());
        }
        Ok(self
            .ready
            .iter()
            .map(|ready| {
                Box::new(NativeReleaseFence(ready.clone()))
                    as Box<dyn nxrt_cuda_memory::deferred_release::ReleaseFence>
            })
            .collect())
    }
}

fn native_release_queue(
    refuse_recording: bool,
) -> (Arc<CudaDeferredReleaseQueue>, [Arc<AtomicBool>; 2]) {
    let ready = std::array::from_fn(|_| Arc::new(AtomicBool::new(false)));
    let queue = CudaDeferredReleaseQueue::manual(
        Box::new(NativeReleaseFences {
            ready: ready.clone(),
            refuse_recording,
        }),
        4,
    );
    (queue, ready)
}

/// Host backing with an explicit test-only Device identity. No CUDA call is
/// made; the real manager, domain, graph owner and settlement core are used.
#[derive(Debug)]
struct HostArtifactAllocator;
impl DeviceAllocator for HostArtifactAllocator {
    fn device(&self) -> nxrt_memory_api::DeviceKey {
        nxrt_memory_api::DeviceKey::device(0)
    }
    fn allocate(
        &self,
        bytes: usize,
        align: usize,
    ) -> std::result::Result<NonNull<u8>, nxrt_memory_api::MemoryError> {
        nxrt_memory_api::HostAllocator.allocate(bytes, align)
    }
    unsafe fn release(
        &self,
        ptr: NonNull<u8>,
        bytes: usize,
        align: usize,
    ) -> nxrt_memory_api::AllocationReleaseOutcome {
        // SAFETY: this allocator delegates each exact live layout to HostAllocator.
        unsafe { nxrt_memory_api::HostAllocator.release(ptr, bytes, align) }
    }
}

fn host_artifact_domain(queue: Arc<CudaDeferredReleaseQueue>) -> Arc<CudaAllocationDomain> {
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor};
    let key = DeviceKey::device(0);
    let manager = ProcessMemoryManager::new().unwrap();
    let context = manager
        .register_provider_context(key, "artifact test context", Arc::new(WorkspaceTestPin))
        .unwrap();
    let governor: Arc<dyn MemoryGovernor + Send + Sync> = Arc::new(LedgerGovernor::new(
        LeaseLedger::new_for_device(key, 4096, 0, 0),
    ));
    let authority = manager
        .register_authority(
            key,
            "artifact test authority",
            Arc::new(WorkspaceTestPin),
            Arc::clone(&governor),
        )
        .unwrap();
    let allocator: Arc<dyn DeviceAllocator> = Arc::new(HostArtifactAllocator);
    let binding = CudaExecutionProvider::bind_allocator(
        manager,
        context,
        authority,
        None,
        0,
        Arc::clone(&allocator),
    )
    .unwrap();
    Arc::new(CudaAllocationDomain::new(
        DeviceId::cuda(0),
        CudaMemory::Injected(allocator),
        binding,
        Some(governor),
        Arc::new(CudaMappedAttribution::default()),
        queue,
        true,
    ))
}

#[test]
fn graph_artifact_pins_domain_and_settles_only_after_its_last_graph_pin_and_both_fences() {
    let (queue, ready) = native_release_queue(false);
    let domain = host_artifact_domain(Arc::clone(&queue));
    let buffer = domain
        .allocate_transaction(
            128,
            16,
            std::slice::from_ref(&(0..128)),
            MemoryRole::Weights,
            true,
        )
        .unwrap();
    let wait = buffer.managed_settlement_wait().unwrap();
    let manager = domain.memory_binding.manager.clone();
    let counters = domain.counter_handles();
    assert_eq!(
        counters.0.load(Ordering::Relaxed),
        1,
        "cold native admission must be visible"
    );
    let weak = Arc::downgrade(&domain);
    let artifact = Arc::new(crate::runtime::NativeDeviceAllocation::from_owned(
        buffer,
        Arc::clone(&domain),
        Weak::new(),
        128,
    ));
    let resource = crate::runtime::NativeDeviceAllocation::device_graph_resource(&artifact);
    let identity = resource.identity();
    for _ in 0..4 {
        assert_eq!(
            crate::runtime::NativeDeviceAllocation::device_graph_resource(&artifact).identity(),
            identity
        );
    }
    assert_eq!(
        counters.0.load(Ordering::Relaxed),
        1,
        "warm graph pins cannot admit storage"
    );
    drop(artifact);
    drop(domain);
    assert!(
        weak.upgrade().is_some(),
        "the graph retains the actual allocation domain"
    );
    assert_eq!(queue.stats().accepted, 0);
    drop(resource);
    assert!(
        weak.upgrade().is_none(),
        "the release queue must not retain the domain or runtime"
    );
    assert_eq!(wait.status(), AllocationSettlementStatus::Pending);
    assert_eq!(
        manager.snapshot().unwrap().allocations[0].charged_bytes,
        128
    );
    queue.poll();
    assert_eq!(counters.1.load(Ordering::Relaxed), 0);
    ready[0].store(true, Ordering::Release);
    queue.poll();
    assert_eq!(counters.1.load(Ordering::Relaxed), 0);
    ready[1].store(true, Ordering::Release);
    queue.poll();
    assert_eq!(wait.status(), AllocationSettlementStatus::Released);
    assert_eq!(
        counters.0.load(Ordering::Relaxed),
        1,
        "retired domain counters remain cumulative"
    );
    assert_eq!(counters.1.load(Ordering::Relaxed), 1);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
    queue.poll();
    assert_eq!(counters.1.load(Ordering::Relaxed), 1);
}

#[test]
fn native_capacity_refusal_preserves_the_manager_error_type_and_context() {
    let (queue, _) = native_release_queue(false);
    let domain = host_artifact_domain(queue);
    let error = domain
        .allocate_transaction(
            8192,
            16,
            std::slice::from_ref(&(0..8192)),
            MemoryRole::Weights,
            true,
        )
        .unwrap_err();
    let mut cause: &dyn std::error::Error = &error;
    loop {
        if let Some(transaction) = cause.downcast_ref::<AllocationTransactionError>() {
            assert!(matches!(transaction, AllocationTransactionError::Memory(_)));
            break;
        }
        cause = cause
            .source()
            .expect("native allocation must retain its typed transaction cause");
    }
    assert!(
        error.to_string().contains("allocation transaction"),
        "{error}"
    );
    assert_eq!(domain.ep_allocations.load(Ordering::Relaxed), 0);
    assert!(
        domain
            .memory_binding
            .manager
            .snapshot()
            .unwrap()
            .allocations
            .is_empty()
    );
}

#[test]
fn native_explicit_quarantine_preserves_charge_without_enqueue_or_successful_free() {
    let (queue, _) = native_release_queue(false);
    let domain = host_artifact_domain(Arc::clone(&queue));
    let buffer = domain
        .allocate_transaction(
            128,
            16,
            std::slice::from_ref(&(0..128)),
            MemoryRole::Weights,
            true,
        )
        .unwrap();
    let wait = buffer.managed_settlement_wait().unwrap();
    let mut owner = crate::runtime::NativeDeviceAllocation::from_owned(
        buffer,
        Arc::clone(&domain),
        Weak::new(),
        128,
    );
    let outcome = owner
        .quarantine(nxrt_memory_api::QuarantineReason::CompletionUnknown)
        .unwrap()
        .unwrap();
    assert_eq!(
        outcome.residual().unwrap().reason,
        nxrt_memory_api::QuarantineReason::CompletionUnknown
    );
    assert!(matches!(
        wait.status(),
        AllocationSettlementStatus::Retained(_)
    ));
    assert_eq!(
        domain
            .memory_binding
            .manager
            .snapshot()
            .unwrap()
            .allocations[0]
            .charged_bytes,
        128
    );
    owner.release().unwrap();
    drop(owner);
    assert_eq!(domain.ep_frees.load(Ordering::Relaxed), 0);
    assert_eq!(queue.stats().accepted, 0);
}

#[test]
fn graph_artifact_retirement_failure_retains_charge_and_never_retries_consumed_owner() {
    for fail_recording in [false, true] {
        let (queue, _) = native_release_queue(fail_recording);
        let domain = host_artifact_domain(Arc::clone(&queue));
        let buffer = domain
            .allocate_transaction(
                128,
                16,
                std::slice::from_ref(&(0..128)),
                MemoryRole::Weights,
                true,
            )
            .unwrap();
        let wait = buffer.managed_settlement_wait().unwrap();
        if !fail_recording {
            queue.close();
        }
        let mut artifact = crate::runtime::NativeDeviceAllocation::from_owned(
            buffer,
            Arc::clone(&domain),
            Weak::new(),
            128,
        );
        let error = artifact
            .release()
            .expect_err("refused ownership must remain charged");
        assert!(error.to_string().contains("quarantined"), "{error}");
        assert!(matches!(
            wait.status(),
            AllocationSettlementStatus::Retained(_)
        ));
        assert_eq!(
            domain
                .memory_binding
                .manager
                .snapshot()
                .unwrap()
                .allocations[0]
                .charged_bytes,
            128
        );
        artifact.release().unwrap();
        drop(artifact);
        assert_eq!(domain.ep_frees.load(Ordering::Relaxed), 0);
        assert_eq!(queue.stats().accepted, 0);
    }
}

#[test]
fn native_retirement_refunds_only_after_both_fences_and_observes_once() {
    let workspace = managed_host_workspace(128);
    let wait = workspace.managed_settlement_wait().unwrap();
    let (queue, ready) = native_release_queue(false);
    let probe = Arc::new(NativeReleaseProbe::default());
    enqueue_native_release(
        &queue,
        workspace.into_buffer().into_bound_ownership().unwrap(),
        probe.clone(),
    )
    .unwrap();
    assert_eq!(
        wait.wait(Duration::ZERO),
        AllocationSettlementStatus::Pending
    );
    assert_eq!(wait.charged_bytes(), 128);
    assert_eq!(queue.poll(), 0);
    ready[0].store(true, Ordering::Release);
    assert_eq!(queue.poll(), 0);
    assert_eq!(wait.charged_bytes(), 128);
    assert_eq!(probe.calls.load(Ordering::Acquire), 0);
    ready[1].store(true, Ordering::Release);
    assert_eq!(queue.poll(), 1);
    assert_eq!(
        wait.wait(Duration::ZERO),
        AllocationSettlementStatus::Released
    );
    assert_eq!(wait.charged_bytes(), 0);
    assert_eq!(probe.calls.load(Ordering::Acquire), 1);
    assert_eq!(probe.completed.load(Ordering::Acquire), 1);
    assert_eq!(queue.poll(), 0);
    assert_eq!(probe.calls.load(Ordering::Acquire), 1);
}

#[test]
fn native_retirement_refusal_keeps_exact_owner_charged_without_success_observer() {
    for refuse_recording in [false, true] {
        let workspace = managed_host_workspace(128);
        let wait = workspace.managed_settlement_wait().unwrap();
        let (queue, _) = native_release_queue(refuse_recording);
        if !refuse_recording {
            queue.close();
        }
        let probe = Arc::new(NativeReleaseProbe::default());
        let error = enqueue_native_release(
            &queue,
            workspace.into_buffer().into_bound_ownership().unwrap(),
            probe.clone(),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("quarantined") && error.to_string().contains("do not retry"),
            "{error}"
        );
        assert!(matches!(
            wait.wait(Duration::ZERO),
            AllocationSettlementStatus::Retained(_)
        ));
        assert_eq!(wait.charged_bytes(), 128);
        assert_eq!(queue.pending(), 0);
        assert_eq!(queue.poll(), 0);
        assert_eq!(probe.calls.load(Ordering::Acquire), 0);
        assert_eq!(wait.charged_bytes(), 128);
    }
}

#[test]
fn native_retirement_outstanding_view_keeps_typed_failure_and_does_not_enqueue() {
    let workspace = managed_host_workspace(128);
    let wait = workspace.managed_settlement_wait().unwrap();
    let pin = workspace.device_graph_resource().unwrap().unwrap();
    let (queue, _) = native_release_queue(false);
    let probe = Arc::new(NativeReleaseProbe::default());
    let error = enqueue_native_release(
        &queue,
        workspace.into_buffer().into_bound_ownership().unwrap(),
        probe.clone(),
    )
    .unwrap_err();
    let EpError::Backend { source, .. } = &error else {
        panic!("prepare failure must preserve a typed source: {error}");
    };
    assert!(matches!(
        source.downcast_ref::<AllocationTransactionError>().unwrap(),
        AllocationTransactionError::Binding(BindingError::OutstandingViews { .. })
    ));
    assert_eq!(queue.stats().accepted, 0);
    assert_eq!(probe.calls.load(Ordering::Acquire), 0);
    assert!(matches!(
        wait.wait(Duration::ZERO),
        AllocationSettlementStatus::Retained(_)
    ));
    drop(pin);
    assert_eq!(queue.poll(), 0);
    assert_eq!(
        wait.charged_bytes(),
        128,
        "dropping the final view cannot retry a consumed owner"
    );
}

#[test]
fn native_retirement_binding_owner_uses_the_same_queue_without_managed_settlement() {
    use nxrt_memory_api::{BindingRegistry, DeviceKey, HostAllocator};
    let registry = BindingRegistry::new().unwrap();
    let context = registry
        .register_provider_context(DeviceKey::HOST, Arc::new(WorkspaceTestPin))
        .unwrap();
    let authority = registry
        .register_authority(DeviceKey::HOST, Arc::new(WorkspaceTestPin))
        .unwrap();
    registry
        .register_allocator(context, authority, Arc::new(HostAllocator))
        .unwrap();
    let owner = registry
        .bind(DeviceKey::HOST)
        .unwrap()
        .allocate_owning(128, 16)
        .unwrap();
    let (queue, ready) = native_release_queue(false);
    let probe = Arc::new(NativeReleaseProbe::default());
    enqueue_native_release(
        &queue,
        BoundBufferOwnership::Binding(Box::new(owner)),
        probe.clone(),
    )
    .unwrap();
    assert_eq!(queue.poll(), 0);
    for ready in &ready {
        ready.store(true, Ordering::Release);
    }
    assert_eq!(queue.poll(), 1);
    assert_eq!(probe.calls.load(Ordering::Acquire), 1);
    assert_eq!(probe.completed.load(Ordering::Acquire), 1);
    assert_eq!(queue.poll(), 0);
}

#[test]
fn workspace_barrier_ignores_unrelated_pending_queue_entries() {
    let queue = CudaDeferredReleaseQueue::manual(
        Box::new(SequencedFenceSource {
            recorded: std::sync::atomic::AtomicUsize::new(0),
        }),
        4,
    );
    queue.enqueue(UnrelatedRelease).unwrap();

    let barrier = WorkspaceReleaseBarrier::default();
    let workspace = managed_host_workspace(128);
    assert!(barrier.capture(&workspace));
    enqueue_managed_workspace_release(&queue, workspace);
    assert_eq!(queue.pending(), 2);
    assert_eq!(queue.poll(), 1, "only the workspace release is ready");

    CudaExecutionProvider::wait_for_workspace_release_barrier(
        &barrier,
        std::time::Duration::from_millis(10),
    )
    .unwrap();
    assert_eq!(
        queue.pending(),
        1,
        "the same queue still holds the unrelated deferred release"
    );
}

#[test]
fn workspace_barrier_timeout_is_retryable_after_specific_settlement() {
    let barrier = WorkspaceReleaseBarrier::default();
    let workspace = managed_host_workspace(128);
    assert!(barrier.capture(&workspace));

    assert!(
        CudaExecutionProvider::wait_for_workspace_release_barrier(
            &barrier,
            std::time::Duration::ZERO,
        )
        .is_err()
    );
    release_managed_workspace(workspace);
    CudaExecutionProvider::wait_for_workspace_release_barrier(
        &barrier,
        std::time::Duration::from_millis(10),
    )
    .expect("a later admission retries the same allocation-specific settlement");

    let later = managed_host_workspace(128);
    assert!(barrier.capture(&later));
    release_managed_workspace(later);
    CudaExecutionProvider::wait_for_workspace_release_barrier(
        &barrier,
        std::time::Duration::from_millis(10),
    )
    .expect("a transient timeout must not permanently disable later workspaces");
}

#[test]
fn workspace_barrier_keeps_every_concurrent_release_identity() {
    let barrier = WorkspaceReleaseBarrier::default();
    let first = managed_host_workspace(128);
    let second = managed_host_workspace(128);
    assert!(barrier.capture(&first));
    assert!(barrier.capture(&second));

    release_managed_workspace(second);
    assert_eq!(
        barrier.wait(std::time::Duration::ZERO),
        Some(AllocationSettlementStatus::Pending),
        "one released workspace must not erase another pending identity"
    );
    release_managed_workspace(first);
    assert_eq!(
        barrier.wait(std::time::Duration::from_millis(10)),
        Some(AllocationSettlementStatus::Released)
    );
}

#[test]
#[should_panic(expected = "refusing to commit a buffer from device")]
fn eager_batched_commit_still_rejects_a_foreign_device_buffer() {
    let foreign = unsafe {
        DeviceBuffer::from_raw_parts(
            std::ptr::NonNull::<u8>::dangling().as_ptr().cast(),
            DeviceId::cuda(1),
            64,
            16,
        )
    };
    assert_commit_buffer_devices(DeviceId::cuda(0), &[(&foreign, 0, 16)]);
}

#[test]
fn dynamic_lending_policy_defaults_to_enabled() {
    let policy = DeviceOffloadPolicy::default();
    assert!(policy.dynamic_kv_weight_lending);
    assert!(auto_dynamic_lending_for(
        true,
        &DeviceOffloadPolicy {
            managed_no_spill: true,
            ..policy
        },
        policy.dynamic_kv_weight_lending,
    ));
    assert!(!auto_dynamic_lending_for(
        true,
        &DeviceOffloadPolicy {
            managed_no_spill: true,
            dynamic_kv_weight_lending: false,
            ..policy
        },
        false,
    ));
}

#[test]
fn workspace_lifetimes_share_one_physical_mapping_zone() {
    let step_content = nxrt_memory_api::MemoryRole::Workspace { step_scoped: true };
    let persistent_content = nxrt_memory_api::MemoryRole::Workspace { step_scoped: false };
    assert_ne!(
        step_content, persistent_content,
        "content accounting keeps lifetime categories distinct"
    );
    let step = mapped_attribution_role(step_content);
    let persistent = mapped_attribution_role(persistent_content);
    assert_eq!(step, persistent);
    assert_eq!(
        step,
        mapped_attribution_role(nxrt_memory_api::MemoryRole::KvCache),
        "the current provider's KV and workspace suballocate one arena"
    );
}

/// Only an explicit managed no-spill policy selects the governed lending
/// strategy; everything else gets the plain arena.
///
/// This predicate used to decide whether VMM was used at all. It no longer
/// does -- the arena is unconditional since Phase 7 -- so what is asserted
/// here is narrower than the name it used to carry: it picks the retained
/// pool configuration, not the mechanism.
#[test]
fn only_explicit_managed_policy_selects_the_governed_lending_strategy() {
    let compatibility = DeviceOffloadPolicy {
        enabled: true,
        ..DeviceOffloadPolicy::default()
    };
    assert!(!auto_dynamic_lending_for(true, &compatibility, true));
    let managed = DeviceOffloadPolicy {
        managed_no_spill: true,
        ..compatibility
    };
    assert!(auto_dynamic_lending_for(true, &managed, true));
    assert!(!auto_dynamic_lending_for(true, &managed, false));
    assert!(!auto_dynamic_lending_for(false, &managed, true));
}

/// The built-in mechanism failing is fatal, and the diagnostic has to be
/// usable by the person holding the machine it failed on.
///
/// Before Phase 7 this was only fatal under a managed no-spill limit; every
/// other path logged a warning and silently ran on an eager `cuMemAlloc`
/// allocator whose allocations were never charged to the ledger. There is
/// no longer a second mechanism to degrade to, so "unsupported" has to be
/// said out loud, at the point it is discovered.
#[test]
fn built_in_vmm_failure_is_fatal_and_names_the_support_boundary() {
    let error = vmm_unavailable(3, None, "cuMemAddressReserve: CUDA_ERROR_NOT_SUPPORTED");
    let message = error.to_string();
    assert!(
        message.contains("CUDA device 3"),
        "the diagnostic must name the device it failed on: {message}"
    );
    assert!(
        message.contains("cuMemAddressReserve: CUDA_ERROR_NOT_SUPPORTED"),
        "the diagnostic must carry what the driver actually said: {message}"
    );
    assert!(
        message.contains("only built-in device memory mechanism"),
        "the diagnostic must say there is nothing to fall back to: {message}"
    );
    assert!(
        message.contains("Support boundary:")
            && message.contains("cuMemCreate")
            && message.contains("cuMemMap")
            && message.contains("cuMemSetAccess")
            && message.contains("granularity"),
        "the diagnostic must state the documented capability boundary: {message}"
    );
    assert!(
        message.contains("CudaProviderConfig::memory"),
        "the diagnostic must point at the supported way to run without the built-in \
         mechanism: {message}"
    );
}

/// A requested managed no-spill limit is still named, because that caller
/// asked for a guarantee the arena is the only way to keep.
#[test]
fn a_requested_managed_limit_is_named_in_the_unavailability_diagnostic() {
    let without = vmm_unavailable(0, None, "driver refused").to_string();
    assert!(
        !without.contains("6442450944"),
        "no limit was requested, so none may be invented: {without}"
    );
    let with = vmm_unavailable(0, Some(6 << 30), "driver refused").to_string();
    assert!(
        with.contains("6442450944 bytes"),
        "the requested VRAM limit must appear in the diagnostic: {with}"
    );
    assert!(
        with.contains("managed no-spill"),
        "the diagnostic must say which promise the limit belongs to: {with}"
    );
}

#[test]
fn construction_refuses_foreign_allocator_before_loading_cuda() {
    let error = CudaExecutionProvider::from_config(
        0,
        CudaProviderConfig {
            memory: Some(Arc::new(nxrt_memory_api::HostAllocator)),
            ..Default::default()
        },
    )
    .expect_err("host memory must fail before attempting CUDA initialization");
    assert!(error.to_string().contains("serves Host"), "{error}");
    assert!(error.to_string().contains("CUDA device 0"), "{error}");
}

/// Criterion 4, on the axes that do not need a GPU. An injected mechanism
/// is either selected authoritatively or refused *before* anything is
/// allocated through it — never accepted and then ignored.
#[test]
fn injection_is_refused_for_a_device_this_provider_does_not_serve() {
    let host = nxrt_memory_api::HostAllocator.device();
    assert_ne!(
        host,
        nxrt_memory_api::DeviceKey::device(0),
        "premise: the host allocator must not claim to serve CUDA device 0"
    );
    let refused = reject_foreign_device(0, host).expect("host memory is not CUDA device 0");
    let message = refused.to_string();
    assert!(
        message.contains("CUDA device 0"),
        "the refusal must name the device that was expected: {message}"
    );
    assert!(
        reject_foreign_device(0, nxrt_memory_api::DeviceKey::device(1)).is_some(),
        "another CUDA device's allocator is refused too, not just host memory"
    );
    assert!(
        reject_foreign_device(0, nxrt_memory_api::DeviceKey::device(0)).is_none(),
        "the matching device must be accepted, or injection is refused for everyone and \
         criterion 4 is met vacuously"
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn public_constructor_installs_configured_physical_pool() {
    use cudarc::driver::{LaunchConfig, PushKernelArg};

    let mut env = EnvVarGuard::acquire();
    env.set(
        crate::vmm_allocator::CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV,
        &(64usize << 20).to_string(),
    );
    let provider = CudaExecutionProvider::new(0).expect("public CUDA provider");
    assert!(
        provider
            .allocation_domain
            .memory
            .vmm()
            .is_some_and(|arena| arena.physical_pool_stats().is_some()),
        "public constructor must use the configured physical pool"
    );
    let stats = provider
        .allocation_domain
        .memory
        .vmm()
        .and_then(|arena| arena.physical_pool_stats())
        .expect("pool stats");

    let runtime = provider.runtime().clone();
    let write_after_delay = runtime
        .nvrtc_function(
            "cuda_ep_pool_reuse_sync_test",
            r#"
extern "C" __global__ void write_after_delay(unsigned int* out, long long spin) {
long long start = clock64();
while (clock64() - start < spin) { }
*out = 0x736u;
}
"#,
            "write_after_delay",
        )
        .expect("compile delayed writer");
    let first = provider.allocate(4, 256).expect("first allocation");
    let first_ptr = cuptr(first.as_ptr());
    let spin = 8_000_000_i64;
    let mut launch = runtime.stream().launch_builder(&write_after_delay);
    launch.arg(&first_ptr).arg(&spin);
    unsafe {
        launch
            .launch(LaunchConfig::for_num_elems(1))
            .expect("enqueue delayed write")
    };

    provider
        .deallocate(first)
        .expect("the pooled return is ordered behind the delayed writer");
    // `deallocate` enqueues; it does not free. The physical handle only
    // returns to the pool once the queue's completion events on both
    // streams have fired, which is also what makes the delayed kernel's
    // write below observable through the reused mapping. Reading
    // `pool_hits` -- or allocating again and expecting a hit -- before the
    // queue settles reads the pool one step too early.
    assert!(
        provider
            .release_queue()
            .wait_until_idle(std::time::Duration::from_secs(30)),
        "the deferred release queue must drain before the pool can hand the handle back: {:?}",
        provider.deferred_release_stats()
    );
    let second = provider.allocate(4, 256).expect("reused allocation");
    assert_eq!(
        stats.snapshot().pool_hits,
        1,
        "the drained release must have returned its handle to the pool"
    );
    let mut value = [0_u8; 4];
    unsafe { runtime.dtoh(&mut value, cuptr(second.as_ptr())) }.expect("read reused mapping");
    assert_eq!(u32::from_ne_bytes(value), 0x736);
    provider.deallocate(second).expect("final deallocation");
}

/// #956: the standalone (plugin, no-governor) VMM path serves repeated
/// same-size scratch requests from a retained physical-handle pool, so the
/// arena's physical allocation call (`cuMemCreate`, the analog of the
/// `cuMemAlloc` the default path makes per dispatch) does **not** scale with
/// the number of allocate/free cycles.
///
/// This constructs the *exact* arena the plugin path builds — `new_default`
/// takes the `None` governor branch of the constructor, which calls
/// `standalone_with_reservation_queue` with the provider's deferred release
/// queue and `DEFAULT_STANDALONE_PHYSICAL_POOL_BYTES` — directly, so the
/// measurement establishes its condition instead of depending on a
/// process-global env var (measurement-discipline #906).
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn standalone_vmm_scratch_reuse_pools_committed_memory_and_does_not_scale_cumemcreate() {
    use nxrt_memory_api::DeviceAllocator;

    let Ok(provider) = CudaExecutionProvider::new(0) else {
        eprintln!(
            "SKIPPED (no CUDA runtime): the #956 scratch-reuse proof did NOT run. A skip that \
             reads like a pass is exactly how a knob that never engaged produces a headline."
        );
        panic!("CUDA test path did not run; report as a failed GPU test, not a pass");
    };
    let runtime = provider.runtime().clone();
    // The production standalone path: reservation teardown is owned by the
    // provider's deferred queue, so no reservation `Drop` under this arena
    // synchronizes a stream.
    let reservation_queue: Arc<dyn crate::virtual_memory::DeferredReservationQueue> =
        Arc::clone(provider.release_queue())
            as Arc<dyn crate::virtual_memory::DeferredReservationQueue>;
    let arena = crate::vmm_allocator::CudaVmmAllocator::standalone_with_reservation_queue(
        runtime.cuda_context(),
        nxrt_memory_api::DeviceKey::device(0),
        0,
        64 << 30,
        nxrt_memory_governor::HolderId::new(64),
        nxrt_memory_api::MemoryRole::Workspace { step_scoped: false },
        reservation_queue,
        Some(DEFAULT_STANDALONE_PHYSICAL_POOL_BYTES),
    )
    .expect("standalone pooled arena");

    let stats = arena
        .physical_pool_stats()
        .expect("#956: the default installs a retained physical-handle pool");

    // A representative decode-scratch size. One 2 MiB granule backs it.
    const SCRATCH_BYTES: usize = 512 * 1024;
    // Written-and-verified header proving reused committed memory returns
    // exactly the bytes written this cycle — the numerics property a pooled
    // reuse could break (stale contents surviving a free/reuse). `n` tags
    // the cycle so a stale read from a previous cycle would mismatch.
    let cycle = |arena: &crate::vmm_allocator::CudaVmmAllocator, n: usize| {
        let ptr = arena.allocate(SCRATCH_BYTES, 256).expect("scratch alloc");
        let tag = ((n % 251) + 1) as u8;
        let header = vec![tag; 256];
        // SAFETY: `ptr` is this arena's live SCRATCH_BYTES allocation; the
        // 256-byte header is within it, and the copies are ordered by the
        // synchronous htod/dtoh.
        unsafe {
            runtime
                .htod(&header, cuptr(ptr.as_ptr().cast::<std::ffi::c_void>()))
                .expect("write scratch header");
            let mut read_back = vec![0u8; 256];
            runtime
                .dtoh(
                    &mut read_back,
                    cuptr(ptr.as_ptr().cast::<std::ffi::c_void>()),
                )
                .expect("read scratch header");
            assert_eq!(
                read_back, header,
                "reused committed memory must return exactly what was written this cycle"
            );
        }
        // SAFETY: `ptr` is this arena's live SCRATCH_BYTES/256 allocation,
        // freed exactly once here.
        unsafe { assert!((arena.release(ptr, SCRATCH_BYTES, 256)).is_complete()) };
    };

    // Warm up: the first cycle creates and maps the granule, then retains
    // it in the pool on free.
    cycle(&arena, 0);
    let warm = stats.snapshot();

    for n in 0..16 {
        cycle(&arena, n + 1);
    }
    let after16 = stats.snapshot();
    for n in 0..64 {
        cycle(&arena, n + 100);
    }
    let after64 = stats.snapshot();

    eprintln!(
        "#956 standalone scratch reuse: warm(creates={} hits={} owned={}B) \
         +16cyc(creates={} hits={} owned={}B) +64cyc(creates={} hits={} owned={}B)",
        warm.creates,
        warm.pool_hits,
        warm.total_owned_bytes,
        after16.creates,
        after16.pool_hits,
        after16.total_owned_bytes,
        after64.creates,
        after64.pool_hits,
        after64.total_owned_bytes,
    );

    // The arena's physical allocation call does not scale with steps: after
    // warmup no further `cuMemCreate` happens, at 16 or at 64 cycles.
    assert_eq!(
        after16.creates, warm.creates,
        "no new cuMemCreate across 16 reuse cycles"
    );
    assert_eq!(
        after64.creates, warm.creates,
        "no new cuMemCreate across 64 reuse cycles"
    );
    // Measured, not inferred: the pool actually served each request, so its
    // hit count grew one-for-one with the cycle count.
    assert!(
        after16.pool_hits >= warm.pool_hits + 16,
        "16 reuse cycles must be served from the retained pool (measured hits, not an absent \
         symptom): {} -> {}",
        warm.pool_hits,
        after16.pool_hits
    );
    assert!(
        after64.pool_hits >= after16.pool_hits + 64,
        "64 further reuse cycles must be served from the retained pool: {} -> {}",
        after16.pool_hits,
        after64.pool_hits
    );
    // No leak: retained physical bytes are identical at 16 and 64 cycles.
    assert_eq!(
        after64.total_owned_bytes, after16.total_owned_bytes,
        "committed physical bytes must be bounded across steps"
    );
    assert_eq!(
        after64.releases, warm.releases,
        "retained handles are reused, not released per cycle"
    );
}

/// Criterion 1 and 8, on the plugin construction path: the provider built
/// exactly as the CUDA plugin builds it (`CudaExecutionProvider::new_for_ort_plugin`)
/// routes every device allocation — including the ORT scratch
/// the plugin projects through `allocate`/`deallocate` — through the pooled
/// VMM arena.
///
/// No environment variable is set here, and that is the point. Before
/// Phase 7 this test had to opt in with the now-deleted
/// `ONNX_GENAI_CUDA_VMM=1` flag or it would have measured the eager
/// `cuMemAlloc` path instead (#956).
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn plugin_construction_path_routes_device_memory_through_pooled_vmm_arena() {
    let provider = CudaExecutionProvider::new_for_ort_plugin()
        .expect("plugin-path CUDA provider under VMM arena");
    assert!(
        provider.commits_on_demand(),
        "the VMM arena, not the cuMemAlloc path, must serve allocations on the plugin path"
    );
    let stats = provider
        .allocation_domain
        .memory
        .vmm()
        .and_then(|arena| arena.physical_pool_stats())
        .expect(
            "#956: the standalone plugin path installs a retained physical-handle pool by \
             default",
        );

    // The arena actually serves a real EP allocation (creates or reuses a
    // pooled granule) — not merely installed.
    let before = stats.snapshot();
    let buffer = provider
        .allocate(512 * 1024, 256)
        .expect("device allocation via the arena");
    provider.deallocate(buffer).expect("free via the arena");
    let after = stats.snapshot();
    assert!(
        (after.creates + after.pool_hits) > (before.creates + before.pool_hits),
        "the arena must have served the EP allocation (creates {}->{}, hits {}->{})",
        before.creates,
        after.creates,
        before.pool_hits,
        after.pool_hits
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn governed_plugin_allocator_charges_before_committing_device_backing() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};

    let ledger = LeaseLedger::new(0, 0, 0);
    let provider = CudaExecutionProvider::new_for_governed_plugin(
        0,
        Arc::new(LedgerGovernor::new(ledger.clone())),
    )
    .expect("governed CUDA plugin provider");
    assert_eq!(provider.runtime().allocation_counts().allocations, 0);
    assert!(provider.runtime().check_capture_error().is_err());
    assert!(provider.allocate(512 * 1024, 256).is_err());
    assert_eq!(ledger.used(Tier::Device), 0);
    ledger.set_limit(Tier::Device, 64 << 20);
    let buffer = provider
        .allocate(512 * 1024, 256)
        .expect("funded device allocation through the plugin adapter entry point");
    assert!(ledger.used(Tier::Device) >= 512 * 1024);
    provider.deallocate(buffer).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn general_deallocation_refunds_the_canonical_arena_zone() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};

    let governor_impl = Arc::new(LedgerGovernor::new(LeaseLedger::new(8 << 30, 0, 0)));
    let zone_role =
        mapped_attribution_role(nxrt_memory_api::MemoryRole::Workspace { step_scoped: true });
    let zone_allowance = governor_impl
        .reserve_mapped_allowance(Tier::Device, 4 << 20, zone_role, HolderId::new(736))
        .expect("canonical arena allowance");
    let governor: Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync> = governor_impl;
    let provider = CudaExecutionProvider::new_with_offload_policy_and_governor(
        0,
        DeviceOffloadPolicy {
            managed_no_spill: true,
            managed_limit_bytes: Some(8 << 30),
            ..DeviceOffloadPolicy::default()
        },
        governor,
    )
    .expect("governed VMM provider");
    provider
        .allocation_domain
        .attribution
        .requesters
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(zone_role, zone_allowance);

    // Deallocation is now deferred behind both stream tails, so the refund
    // arrives when the queue executes the release rather than when
    // `deallocate` returns. Every assertion below therefore *observes* the
    // queue instead of reading the legacy byte count, which is truthfully
    // zero: nothing is unmapped at the moment `deallocate` returns.
    let drain = || {
        assert!(
            provider
                .release_queue()
                .wait_until_idle(std::time::Duration::from_secs(30)),
            "the deferred release queue must drain: {:?}",
            provider.deferred_release_stats()
        );
    };

    let allocate_pair = || {
        let bytes = provider
            .mapped_bytes_for_allocation(4096, 256)
            .expect("workspace mapped size");
        let grant = provider
            .prepare_mapped_growth(
                bytes,
                nxrt_memory_api::MemoryRole::Workspace { step_scoped: true },
            )
            .expect("prepare workspace growth")
            .expect("governed grant");
        let governed = provider
            .allocate_with_mapped_growth(4096, 256, grant)
            .expect("governed workspace");
        let ordinary = provider.allocate(4096, 256).expect("ordinary neighbor");
        let requester = provider
            .allocation_domain
            .attribution
            .allowance(zone_role)
            .expect("canonical arena allowance");
        assert!(requester.mapped_bytes() > 0);
        (governed, ordinary, requester)
    };

    let (governed, ordinary, requester) = allocate_pair();
    let mapped = requester.mapped_bytes();
    assert_eq!(
        provider.deallocate_with_unmapped(governed).unwrap(),
        0,
        "nothing is unmapped before the deferred release runs"
    );
    drain();
    assert_eq!(
        requester.mapped_bytes(),
        mapped,
        "the ordinary neighbor still holds the shared granule"
    );
    assert_eq!(provider.deallocate_with_unmapped(ordinary).unwrap(), 0);
    drain();
    assert_eq!(requester.mapped_bytes(), 0);
    provider.release_mapped_growth(
        mapped,
        nxrt_memory_api::MemoryRole::Workspace { step_scoped: true },
    );
    assert_eq!(
        requester.mapped_bytes(),
        0,
        "specialized cleanup cannot double-refund the provider-owned zone"
    );

    let (governed, ordinary, requester) = allocate_pair();
    let mapped = requester.mapped_bytes();
    provider.deallocate(ordinary).expect("ordinary cleanup");
    drain();
    assert_eq!(requester.mapped_bytes(), mapped);
    provider.deallocate(governed).expect("governed cleanup");
    drain();
    assert_eq!(requester.mapped_bytes(), 0);

    // Once the arena zone exists, ordinary-only allocation is admitted,
    // charged, and refunded by the same provider-owned path.
    for _ in 0..3 {
        let ordinary = provider.allocate(4096, 256).expect("ordinary allocation");
        assert!(requester.mapped_bytes() > 0);
        provider.deallocate(ordinary).expect("ordinary cleanup");
        drain();
        assert_eq!(requester.mapped_bytes(), 0);
    }

    let granule = provider
        .mapped_bytes_for_allocation(4096, 256)
        .expect("allocation granule");
    for _ in 0..3 {
        let buffer = provider
            .allocate((granule * 2) as usize, 256)
            .expect("two-granule ordinary allocation");
        assert_eq!(requester.mapped_bytes(), granule * 2);
        // Explicit partial decommit still completes synchronously: it waits
        // on freshly recorded compute/copy completion events, not on the
        // device, and refunds exactly what it unmapped.
        assert_eq!(
            provider
                .decommit_allocation_range(&buffer, granule as usize, granule as usize,)
                .expect("partial decommit"),
            granule
        );
        assert_eq!(requester.mapped_bytes(), granule);
        assert_eq!(provider.deallocate_with_unmapped(buffer).unwrap(), 0);
        drain();
        assert_eq!(requester.mapped_bytes(), 0);
    }

    let (governed, ordinary, requester) = allocate_pair();
    let mapped = requester.mapped_bytes();
    assert_eq!(
        provider
            .decommit_allocation_range(&governed, 0, 4096)
            .expect("shared-range decommit"),
        0,
        "the ordinary neighbor retains the shared granule"
    );
    assert_eq!(requester.mapped_bytes(), mapped);
    provider.deallocate(ordinary).expect("ordinary cleanup");
    drain();
    assert_eq!(requester.mapped_bytes(), 0);
    provider.deallocate(governed).expect("governed cleanup");
    drain();
    let stats = provider.deferred_release_stats();
    assert_eq!(stats.pending, 0);
    assert_eq!(
        stats.quarantined, 0,
        "no release may end in retained ownership here: {stats:?}"
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn provider_drop_defers_handle_release_until_in_flight_work_completes() {
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};

    let mut env = EnvVarGuard::acquire();
    env.set(
        crate::vmm_allocator::CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV,
        &(64usize << 20).to_string(),
    );
    let governor: Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync> =
        Arc::new(LedgerGovernor::new(LeaseLedger::new(8 << 30, 0, 0)));
    let first = CudaExecutionProvider::new_with_offload_policy_and_governor(
        0,
        DeviceOffloadPolicy::default(),
        Arc::clone(&governor),
    )
    .expect("first provider");
    let runtime = first.runtime().clone();
    let stats = first
        .allocation_domain
        .memory
        .vmm()
        .and_then(|arena| arena.physical_pool_stats())
        .expect("pool stats");
    let write_after_delay = runtime
        .nvrtc_function(
            "cuda_ep_pool_drop_sync_test",
            r#"
extern "C" __global__ void write_after_delay(unsigned int* out, long long spin) {
long long start = clock64();
while (clock64() - start < spin) { }
*out = 0x736u;
}
"#,
            "write_after_delay",
        )
        .expect("compile delayed writer");
    // The queue outlives the provider, which is the whole point: it holds
    // the request, the allocator, and the CUDA context until the release is
    // ordered after the kernel below.
    let queue = Arc::clone(first.release_queue());
    let allocation = first.allocate(4, 256).expect("first allocation");
    let pointer = cuptr(allocation.as_ptr());
    let spin = 8_000_000_i64;
    let mut launch = runtime.stream().launch_builder(&write_after_delay);
    launch.arg(&pointer).arg(&spin);
    unsafe {
        launch
            .launch(LaunchConfig::for_num_elems(1))
            .expect("enqueue delayed write")
    };
    first
        .deallocate(allocation)
        .expect("the free is accepted while the kernel runs");
    // Teardown no longer drains the streams. The handle must not be reusable
    // yet, because the kernel writing through it has not finished.
    drop(first);
    assert_eq!(
        stats.snapshot().pool_hits,
        0,
        "no handle may be reused before the release is ordered after the kernel"
    );
    assert!(
        queue.wait_until_idle(std::time::Duration::from_secs(60)),
        "the deferred release completes once the kernel does: {:?}",
        queue.stats()
    );
    let after_teardown = stats.snapshot();
    assert_eq!(after_teardown.releases, 1);
    assert_eq!(after_teardown.pool_hits, 0);
    assert_eq!(after_teardown.total_owned_bytes, 0);

    let second = CudaExecutionProvider::new_with_offload_policy_and_governor(
        0,
        DeviceOffloadPolicy::default(),
        governor,
    )
    .expect("second provider");
    let later = second.allocate(4, 256).expect("later allocation");
    assert_eq!(
        stats.snapshot().pool_hits,
        0,
        "the old handle was released after the kernel, never reused early"
    );
    second.deallocate(later).expect("final deallocation");
    assert!(
        second
            .release_queue()
            .wait_until_idle(std::time::Duration::from_secs(60)),
        "the second provider's release completes: {:?}",
        second.deferred_release_stats()
    );
}

// A device ordinal that cannot exist must be reported unavailable. This
// pins one specific regression: an `is_available` that answers without
// probing at all, such as a stub returning `true`. Verified by
// falsification — replacing the body with `true` fails this test.
//
// Be precise about what this does NOT pin. It distinguishes "accepts every
// ordinal" from "rejects some ordinal", which is strictly weaker than the
// doc comment's claim that availability is probed against the driver,
// libraries, device and thread binding. A hardcoded ceiling such as
// `ordinal < 64` passes this test while still reporting `CUDA:0` usable on
// a machine with no GPU. Closing that would mean asserting the positive
// half (`is_available(0) == true`), which constructs a full provider —
// deliberately avoided here, because that construction is what made the
// previous version of this test flaky. The positive half is covered instead
// by the several hundred tests in this crate that build a real provider and
// fail loudly if construction stops working.
//
// This replaces an assertion that `is_available(0)` equalled
// `initialized(0).is_ok()`. Since `is_available` is defined as exactly that
// expression, the two sides could disagree only under a refactor that made
// it diverge from `initialized` — memoizing in a `OnceLock`, say, while
// `initialized` kept probing. Within a single run on a working GPU both
// sides simply returned `true`, so it caught nothing in practice while
// building two complete providers back to back. Each reserves a 64 GiB
// virtual address range for the VMM arena, so on a small card the first
// provider's deferred release had not always finished before the second
// reserved, and the test failed intermittently.
#[test]
fn availability_rejects_a_device_that_cannot_exist() {
    const IMPOSSIBLE_ORDINAL: u32 = u32::MAX;
    assert!(
        !CudaExecutionProvider::is_available(IMPOSSIBLE_ORDINAL),
        "is_available accepted CUDA:{IMPOSSIBLE_ORDINAL}, so it is not probing the device at all"
    );
}

// Phase-4 overlap through the public `ExecutionProvider` surface: a host→
// device `copy_async` returns an awaitable `Fence`, and `wait_fence` orders
// the compute stream after the transfer. The async copy is delayed behind a
// spin kernel on the transfer stream, so a consumer launched on the compute
// stream reads the correct payload only because `wait_fence` established the
// cross-stream dependency — an already-signalled placeholder fence would let
// it race ahead and read the pre-transfer poison.
#[test]
fn copy_async_fence_orders_h2d_prefetch_through_ep_api() {
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    use std::ffi::c_void;

    const MODULE: &str = "cuda_ep_copy_async_api_test";
    const SOURCE: &str = r#"
extern "C" __global__ void spin_delay(long long spin) {
long long start = clock64();
while (clock64() - start < spin) { }
}
extern "C" __global__ void copy_out(const float* in, float* out, unsigned long long n) {
unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (i >= n) return;
out[i] = in[i];
}
"#;
    let Ok(ep) = CudaExecutionProvider::initialized(0) else {
        eprintln!("skipping copy_async API test: CUDA EP unavailable");
        return;
    };
    let runtime = ep.runtime().clone();
    let spin_delay = runtime
        .nvrtc_function(MODULE, SOURCE, "spin_delay")
        .unwrap();
    let copy_out = runtime.nvrtc_function(MODULE, SOURCE, "copy_out").unwrap();

    let n = 4096usize;
    let bytes = n * std::mem::size_of::<f32>();
    let n_u64 = n as u64;

    // Pinned host staging holds the payload; wrap it as a borrowed,
    // host-accessible source buffer for `copy_async`.
    let mut staging = runtime.alloc_pinned(bytes).unwrap();
    let payload: Vec<f32> = (0..n).map(|i| 2.0 + (i % 11) as f32).collect();
    staging.as_mut_slice().copy_from_slice(unsafe {
        std::slice::from_raw_parts(payload.as_ptr().cast::<u8>(), bytes)
    });
    // SAFETY: the pinned staging outlives `src` and every use of it, and it
    // is only read (never written) through the borrowed handle.
    let src = unsafe {
        DeviceBuffer::from_borrowed_parts(
            staging.as_slice().as_ptr() as *mut c_void,
            DeviceId::cpu(),
            bytes,
            1,
        )
    };

    let mut dst = ep.allocate(bytes, 256).unwrap();
    let out = ep.allocate(bytes, 256).unwrap();
    let out_p = cuptr(out.as_ptr());

    for _ in 0..8 {
        // Poison the device destination so a premature read is detectable.
        let poison = vec![-321.0f32; n];
        let poison_bytes =
            unsafe { std::slice::from_raw_parts(poison.as_ptr().cast::<u8>(), bytes) };
        unsafe { runtime.htod(poison_bytes, cuptr(dst.as_ptr())) }.unwrap();
        runtime.synchronize().unwrap();

        // Occupy the transfer stream so the async copy cannot finish at once.
        let spin: i64 = 8_000_000;
        let mut delay = runtime.copy_stream().launch_builder(&spin_delay);
        delay.arg(&spin);
        unsafe { delay.launch(LaunchConfig::for_num_elems(1)).unwrap() };

        // Public EP surface: async prefetch, then await its fence.
        let fence = ep.copy_async(&src, &mut dst, bytes).unwrap();
        assert!(
            !fence.is_signalled(),
            "a real transfer must return an unsignalled fence"
        );
        ep.wait_fence(&fence).unwrap();

        // Consume the prefetched buffer on the compute stream.
        let dst_p = cuptr(dst.as_ptr());
        let mut consume = runtime.stream().launch_builder(&copy_out);
        consume.arg(&dst_p).arg(&out_p).arg(&n_u64);
        unsafe {
            consume
                .launch(LaunchConfig::for_num_elems(n as u32))
                .unwrap()
        };

        let mut host = vec![0.0f32; n];
        let host_bytes =
            unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr().cast::<u8>(), bytes) };
        unsafe { runtime.dtoh(host_bytes, out_p) }.unwrap();
        assert_eq!(
            host, payload,
            "copy_async consumer read poison — the fence did not order the \
             transfer before the compute-stream read"
        );
    }

    ep.deallocate(dst).unwrap();
    ep.deallocate(out).unwrap();
}

const PAGE_IN_COPY_RELEASE: usize = 0;
const PAGE_IN_CONSUMER_DONE: usize = 1;
const PAGE_IN_GATE_WORDS: usize = 2;
const PAGE_IN_ELEMENTS: usize = 64;
const PAGE_IN_MODULE: &str = "cuda_ep_async_pagein_test_issue_1896";
const PAGE_IN_SOURCE: &str = r#"
extern "C" __global__ void wait_for_release(const volatile unsigned int* release) {
while (*release == 0u) { }
__threadfence_system();
}
extern "C" __global__ void copy_out(
const float* in,
float* out,
unsigned long long n,
volatile unsigned int* done
) {
unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (i < n) out[i] = in[i];
__syncthreads();
if (blockIdx.x == 0u && threadIdx.x == 0u) {
    __threadfence_system();
    *done = 1u;
    __threadfence_system();
}
}
"#;

struct PageInMappedGate {
    host: *mut u32,
    device: cudarc::driver::sys::CUdeviceptr,
    runtime: Arc<CudaRuntime>,
}

impl PageInMappedGate {
    fn new(runtime: Arc<CudaRuntime>) -> Result<Self> {
        use std::ffi::c_void;

        use cudarc::driver::{result, sys};

        const CU_MEMHOSTALLOC_DEVICEMAP: u32 = 0x02;
        let bytes = (PAGE_IN_GATE_WORDS + PAGE_IN_ELEMENTS) * std::mem::size_of::<u32>();
        let host = unsafe { result::malloc_host(bytes, CU_MEMHOSTALLOC_DEVICEMAP) }
            .map_err(|error| driver_err("cuMemHostAlloc(page-in test gate)", error))?
            .cast::<u32>();
        let mut device = 0;
        // SAFETY: `host` is a live DEVICEMAP host allocation.
        if let Err(error) = unsafe {
            sys::cuMemHostGetDevicePointer_v2(&mut device, host.cast::<c_void>(), 0).result()
        } {
            // SAFETY: device mapping failed before any stream could use the allocation.
            let _ = unsafe { result::free_host(host.cast::<c_void>()) };
            return Err(driver_err(
                "cuMemHostGetDevicePointer(page-in test gate)",
                error,
            ));
        }
        let gate = Self {
            host,
            device,
            runtime,
        };
        gate.reset();
        Ok(gate)
    }

    fn word(&self, index: usize) -> *mut u32 {
        // SAFETY: callers use one of the two declared protocol-word indices.
        unsafe { self.host.add(index) }
    }

    fn device_word(&self, index: usize) -> Result<cudarc::driver::sys::CUdeviceptr> {
        self.device
            .checked_add((index * std::mem::size_of::<u32>()) as u64)
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "cuda page-in mapped protocol pointer overflow at word {index}"
                ))
            })
    }

    fn device_output(&self) -> Result<cudarc::driver::sys::CUdeviceptr> {
        self.device_word(PAGE_IN_GATE_WORDS)
    }

    fn reset(&self) {
        // Each reset follows explicit drains of both streams.
        unsafe {
            for index in 0..(PAGE_IN_GATE_WORDS + PAGE_IN_ELEMENTS) {
                std::ptr::write_volatile(self.word(index), 0);
            }
        }
        std::sync::atomic::fence(Ordering::SeqCst);
    }

    fn release_copy(&self) {
        // SAFETY: the host is the only writer of COPY_RELEASE.
        unsafe { std::ptr::write_volatile(self.word(PAGE_IN_COPY_RELEASE), 1) };
        std::sync::atomic::fence(Ordering::SeqCst);
    }

    fn consumer_done(&self) -> bool {
        std::sync::atomic::fence(Ordering::SeqCst);
        // SAFETY: the mapped allocation remains live and the consumer is the writer.
        unsafe { std::ptr::read_volatile(self.word(PAGE_IN_CONSUMER_DONE)) != 0 }
    }

    fn output(&self) -> Vec<f32> {
        std::sync::atomic::fence(Ordering::SeqCst);
        (0..PAGE_IN_ELEMENTS)
            .map(|index| {
                // SAFETY: the mapped output follows the protocol header and
                // DONE is read only after the consumer's system fence.
                unsafe {
                    std::ptr::read_volatile(self.word(PAGE_IN_GATE_WORDS + index).cast::<f32>())
                }
            })
            .collect()
    }

    fn settle(&self) -> Result<()> {
        self.release_copy();
        let copy = self.runtime.sync_copy_stream();
        let compute = self.runtime.drain_for_unmap();
        match (copy, compute) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(copy), Ok(())) => Err(EpError::KernelFailed(format!(
                "cuda page-in test cleanup could not drain the transfer stream: {copy}"
            ))),
            (Ok(()), Err(compute)) => Err(EpError::KernelFailed(format!(
                "cuda page-in test cleanup could not drain the compute stream: {compute}"
            ))),
            (Err(copy), Err(compute)) => Err(EpError::KernelFailed(format!(
                "cuda page-in test cleanup could not drain either CUDA stream; \
                 transfer: {copy}; compute: {compute}"
            ))),
        }
    }

    fn finish(mut self, primary: Result<()>) -> Result<()> {
        use std::ffi::c_void;

        let cleanup = self.settle().and_then(|()| {
            let host = std::mem::replace(&mut self.host, std::ptr::null_mut());
            // SAFETY: both streams are drained and this is the single free.
            unsafe { cudarc::driver::result::free_host(host.cast::<c_void>()) }
                .map_err(|error| driver_err("cuMemFreeHost(page-in test gate)", error))
        });
        merge_page_in_results(primary, cleanup, "mapped-gate cleanup")
    }
}

impl Drop for PageInMappedGate {
    fn drop(&mut self) {
        use std::ffi::c_void;

        use cudarc::driver::sys;

        if self.host.is_null() {
            return;
        }
        self.release_copy();
        // Drop must not format, log, allocate, assert, or panic. Raw calls
        // prove both users retired before freeing; otherwise backing leaks.
        let copy_done = unsafe {
            sys::cuStreamSynchronize(self.runtime.copy_stream().cu_stream())
                == sys::CUresult::CUDA_SUCCESS
        };
        let compute_done = unsafe {
            sys::cuStreamSynchronize(self.runtime.stream().cu_stream())
                == sys::CUresult::CUDA_SUCCESS
        };
        if copy_done && compute_done {
            let host = std::mem::replace(&mut self.host, std::ptr::null_mut());
            let _ = unsafe { sys::cuMemFreeHost(host.cast::<c_void>()) };
        } else {
            self.host = std::ptr::null_mut();
        }
    }
}

fn merge_page_in_results(
    primary: Result<()>,
    cleanup: Result<()>,
    cleanup_name: &str,
) -> Result<()> {
    match (primary, cleanup) {
        (Ok(()), cleanup) | (cleanup, Ok(())) => cleanup,
        (Err(primary), Err(cleanup)) => Err(EpError::KernelFailed(format!(
            "{primary}; additionally, CUDA page-in {cleanup_name} failed: {cleanup}"
        ))),
    }
}

struct PageInFenceFixture {
    // Drop order is deliberate: the mapped gate releases/drains before
    // pinned source or device destinations can be destroyed on unwind.
    gate: PageInMappedGate,
    staging: crate::runtime::PinnedStaging,
    dst: DeviceBuffer,
    ep: CudaExecutionProvider,
    runtime: Arc<CudaRuntime>,
    wait_for_release: cudarc::driver::CudaFunction,
    copy_out: cudarc::driver::CudaFunction,
    payload: Vec<f32>,
    poison: Vec<f32>,
    bytes: usize,
    n: usize,
}

impl PageInFenceFixture {
    fn new() -> Result<Self> {
        let ep = CudaExecutionProvider::initialized(0).map_err(|error| {
            EpError::KernelFailed(format!(
                "CUDA page-in gpu-tests path did not run on CUDA:0: {error}"
            ))
        })?;
        let runtime = ep.runtime().clone();
        let wait_for_release =
            runtime.nvrtc_function(PAGE_IN_MODULE, PAGE_IN_SOURCE, "wait_for_release")?;
        let copy_out = runtime.nvrtc_function(PAGE_IN_MODULE, PAGE_IN_SOURCE, "copy_out")?;
        let n = PAGE_IN_ELEMENTS;
        let bytes = n * std::mem::size_of::<f32>();
        let payload = (0..n)
            .map(|index| 5.0 + (index % 13) as f32)
            .collect::<Vec<_>>();
        let poison = vec![-777.0f32; n];
        let mut staging = runtime.alloc_pinned(bytes)?;
        staging.as_mut_slice().copy_from_slice(unsafe {
            std::slice::from_raw_parts(payload.as_ptr().cast::<u8>(), bytes)
        });
        let dst = ep.allocate(bytes, 256)?;
        let gate = PageInMappedGate::new(runtime.clone())?;
        Ok(Self {
            gate,
            staging,
            dst,
            ep,
            runtime,
            wait_for_release,
            copy_out,
            payload,
            poison,
            bytes,
            n,
        })
    }

    fn start_gated_h2d(&mut self) -> Result<Fence> {
        use std::ffi::c_void;

        use cudarc::driver::{LaunchConfig, PushKernelArg};

        let poison_bytes =
            unsafe { std::slice::from_raw_parts(self.poison.as_ptr().cast::<u8>(), self.bytes) };
        // The repaired synchronous-H2D contract constructs POISON before
        // this arm and retires any prior use of the destination.
        unsafe { self.runtime.htod(poison_bytes, cuptr(self.dst.as_ptr())) }?;
        self.gate.reset();

        let copy_release = self.gate.device_word(PAGE_IN_COPY_RELEASE)?;
        let mut gate = self
            .runtime
            .copy_stream()
            .launch_builder(&self.wait_for_release);
        gate.arg(&copy_release);
        // SAFETY: the mapped word remains live through explicit stream drains.
        unsafe { gate.launch(LaunchConfig::for_num_elems(1)) }
            .map_err(|error| driver_err("launch page-in transfer gate", error))?;

        // SAFETY: staging outlives the borrowed handle and every async copy.
        let src = unsafe {
            DeviceBuffer::from_borrowed_parts(
                self.staging.as_slice().as_ptr() as *mut c_void,
                DeviceId::cpu(),
                self.bytes,
                1,
            )
        };
        let fence = self.ep.copy_async(&src, &mut self.dst, self.bytes)?;
        if fence.is_signalled() {
            return Err(EpError::KernelFailed(
                "cuda page-in copy_async returned fence zero for a real transfer".into(),
            ));
        }
        Ok(fence)
    }

    fn enqueue_consumer(&self) -> Result<()> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};

        let dst = cuptr(self.dst.as_ptr());
        let out = self.gate.device_output()?;
        let n = self.n as u64;
        let done = self.gate.device_word(PAGE_IN_CONSUMER_DONE)?;
        let mut consume = self.runtime.stream().launch_builder(&self.copy_out);
        consume.arg(&dst).arg(&out).arg(&n).arg(&done);
        // SAFETY: buffers cover `n` f32 values and the mapped word stays live.
        unsafe {
            consume.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (self.n as u32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(|error| driver_err("launch page-in consumer", error))
    }

    fn read_buffer(&self, buffer: &DeviceBuffer) -> Result<Vec<f32>> {
        let mut values = vec![0.0f32; self.n];
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), self.bytes) };
        unsafe { self.runtime.dtoh(bytes, cuptr(buffer.as_ptr())) }?;
        Ok(values)
    }

    fn finish(self, primary: Result<()>) -> Result<()> {
        let Self {
            gate,
            staging,
            dst,
            ep,
            runtime: _,
            wait_for_release: _,
            copy_out: _,
            payload: _,
            poison: _,
            bytes: _,
            n: _,
        } = self;
        let after_gate = gate.finish(primary);
        drop(staging);
        let buffer_cleanup = ep.deallocate(dst).map_err(|error| {
            EpError::KernelFailed(format!("could not deallocate destination: {error}"))
        });
        merge_page_in_results(after_gate, buffer_cleanup, "device-buffer cleanup")
    }
}

/// Positive CUDA integration contract for production page-in ordering.
///
/// The H2D and its event, the real EP `wait_fence`, and the consumer are
/// all enqueued while the transfer gate is held. Releasing H2D then makes
/// the consumer observe PAYLOAD. This proves the normal path works and the
/// fresh fence is consumed; it deliberately does not claim that deleting
/// the wait must make this identical schedule observe POISON.
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn async_pagein_fence_orders_weight_page_in_consumer() -> Result<()> {
    let mut fixture = PageInFenceFixture::new()?;
    let primary = (|| -> Result<()> {
        let fence = fixture.start_gated_h2d()?;
        assert!(
            fixture.runtime.fence_is_registered(fence.id),
            "copy_async must register its fresh nonzero fence"
        );
        fixture.ep.wait_fence(&fence)?;
        assert!(
            !fixture.runtime.fence_is_registered(fence.id),
            "production wait_fence must consume the fresh fence exactly once"
        );
        fixture.enqueue_consumer()?;

        fixture.gate.release_copy();
        fixture.runtime.sync_copy_stream()?;
        fixture.runtime.drain_for_unmap()?;
        assert!(
            fixture.gate.consumer_done(),
            "consumer must publish DONE after the gated H2D is released"
        );
        assert_eq!(
            fixture.gate.output(),
            fixture.payload,
            "production wait did not order H2D before the consumer"
        );
        assert_eq!(
            fixture.read_buffer(&fixture.dst)?,
            fixture.payload,
            "gated H2D did not eventually land"
        );
        Ok(())
    })();
    fixture.finish(primary)
}

/// Negative apparatus validation, not a production-wait mutation test.
///
/// With no wait before the consumer, compute is drained to DONE while H2D
/// remains held, so the read must be POISON. After H2D release the
/// destination must become PAYLOAD. The converse control releases/drains
/// H2D before the same no-wait consumer and must read PAYLOAD.
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn async_pagein_no_wait_apparatus_validates_poison_and_early_copy_control() -> Result<()> {
    let mut fixture = PageInFenceFixture::new()?;
    let primary = (|| -> Result<()> {
        let held_fence = fixture.start_gated_h2d()?;
        fixture.enqueue_consumer()?;
        fixture.runtime.drain_for_unmap()?;
        assert!(
            fixture.gate.consumer_done(),
            "no-wait consumer must reach DONE while H2D remains held"
        );
        assert_eq!(
            fixture.gate.output(),
            fixture.poison,
            "apparatus did not force the no-wait consumer to read POISON"
        );

        fixture.gate.release_copy();
        fixture.runtime.sync_copy_stream()?;
        assert_eq!(
            fixture.read_buffer(&fixture.dst)?,
            fixture.payload,
            "held H2D did not land after release"
        );
        // Post-observation cleanup only: the consumer has already read and
        // the transfer has already completed, so this cannot cause POISON.
        fixture.ep.wait_fence(&held_fence)?;

        let early_fence = fixture.start_gated_h2d()?;
        fixture.gate.release_copy();
        fixture.runtime.sync_copy_stream()?;
        fixture.enqueue_consumer()?;
        fixture.runtime.drain_for_unmap()?;
        assert!(fixture.gate.consumer_done());
        assert_eq!(
            fixture.gate.output(),
            fixture.payload,
            "early-copy converse control must expose PAYLOAD to the no-wait consumer"
        );
        fixture.ep.wait_fence(&early_fence)?;
        Ok(())
    })();
    fixture.finish(primary)
}

/// Regression for the MTP dual-slot graph-replay crash: a kernel-variant
/// eviction resets BOTH the `Primary` (M=1 decode) and `Verify` (M=K
/// speculative) EP graph slots out-of-band while the executor's host-side
/// capture signature/schedule stay live. The next replay would then hit an
/// emptied slot and hard-error ("no executable is installed"). The executor's
/// pre-replay guard relies on [`ExecutionProvider::has_device_graph_in`]
/// reporting the real per-slot liveness so it can re-warm instead of crashing.
/// This locks that contract: after an out-of-band reset of both slots (exactly
/// what `evict_surplus_variants` does), the trait method reports no executable.
#[test]
fn has_device_graph_in_tracks_out_of_band_slot_eviction() {
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    use nxrt_ep_api::{CaptureSupport, Kernel, TensorMut, TensorView};

    const MODULE: &str = "cuda_ep_slot_eviction_test";
    const SOURCE: &str = r#"
extern "C" __global__ void add_one(const float* x, float* y, unsigned long long n) {
unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (i < n) y[i] = x[i] + 1.0f;
}
"#;

    struct CapturableKernel;
    impl Kernel for CapturableKernel {
        fn execute(&self, _inputs: &[TensorView], _outputs: &mut [TensorMut]) -> Result<()> {
            Ok(())
        }
        fn capture_support(&self) -> CaptureSupport {
            CaptureSupport::Supported
        }
    }

    let Ok(ep) = CudaExecutionProvider::initialized(0) else {
        eprintln!("skipping slot-eviction liveness test: CUDA EP unavailable");
        return;
    };
    let runtime = ep.runtime().clone();
    let add_one = runtime.nvrtc_function(MODULE, SOURCE, "add_one").unwrap();

    let n = 32usize;
    let size = n * std::mem::size_of::<f32>();
    let p_in = runtime.alloc_raw(size).unwrap();
    let p_out = runtime.alloc_raw(size).unwrap();
    let v_in = runtime.alloc_raw(size).unwrap();
    let v_out = runtime.alloc_raw(size).unwrap();

    let launch = |src, dst| {
        let n_u64 = n as u64;
        let mut builder = runtime.stream().launch_builder(&add_one);
        builder.arg(&src).arg(&dst).arg(&n_u64);
        // SAFETY: signature `(const float*, float*, u64)`; both pointers
        // cover `n` f32 elements and the launch bounds-checks `n`.
        unsafe {
            builder
                .launch(LaunchConfig::for_num_elems(n as u32))
                .unwrap();
        }
    };

    // Install a captured graph into each slot (as the M=1 base decode and the
    // M=K verify forward do).
    let kernels: [&dyn Kernel; 1] = [&CapturableKernel];
    ep.begin_device_graph_capture_in(DeviceGraphSlot::Primary, &kernels)
        .unwrap();
    launch(p_in, p_out);
    ep.end_device_graph_capture_in(DeviceGraphSlot::Primary)
        .unwrap();
    ep.begin_device_graph_capture_in(DeviceGraphSlot::Verify, &kernels)
        .unwrap();
    launch(v_in, v_out);
    ep.end_device_graph_capture_in(DeviceGraphSlot::Verify)
        .unwrap();

    // Both slots hold a replayable executable.
    assert!(
        ep.has_device_graph_in(DeviceGraphSlot::Primary).unwrap(),
        "Primary must report an installed graph after capture"
    );
    assert!(
        ep.has_device_graph_in(DeviceGraphSlot::Verify).unwrap(),
        "Verify must report an installed graph after capture"
    );

    // Kernel-variant eviction resets BOTH slots out-of-band (mirrors
    // `evict_surplus_variants`), without touching the executor's host state.
    ep.reset_device_graph_in(DeviceGraphSlot::Primary).unwrap();
    ep.reset_device_graph_in(DeviceGraphSlot::Verify).unwrap();

    // The liveness signal the executor's pre-replay guard reads must now show
    // both slots emptied, so it re-warms instead of replaying nothing.
    assert!(
        !ep.has_device_graph_in(DeviceGraphSlot::Primary).unwrap(),
        "Primary must report no executable after out-of-band eviction"
    );
    assert!(
        !ep.has_device_graph_in(DeviceGraphSlot::Verify).unwrap(),
        "Verify must report no executable after out-of-band eviction"
    );

    // SAFETY: both slots reset, dropping all graph ownership before frees.
    unsafe {
        runtime.free_raw(v_out).unwrap();
        runtime.free_raw(v_in).unwrap();
        runtime.free_raw(p_out).unwrap();
        runtime.free_raw(p_in).unwrap();
    }
}
