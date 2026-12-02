//! The published CPU library must expose the same complete source requirement
//! as its unit-test build. This also catches stale cross-worktree artifacts.
use onnx_runtime_ep_api::{
    DevicePtr, DevicePtrMut, ExecutionProvider, OutputMetadata, TensorMetadata, TensorMut,
    TensorView, WorkspaceView,
};
use onnx_runtime_ep_cpu::{
    CpuExecutionProvider, CpuMemoryResources, CpuWeightCacheLimits, DerivedWeightMemory,
};
use onnx_runtime_ir::{Attribute, DataType, DeviceId, Node, NodeId};
use onnx_runtime_memory_api::{DeviceKey, Tier};
use onnx_runtime_memory_governor::{
    HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};

#[test]
fn public_dense_cache_sources_share_one_admitted_lane_and_leave_warm_scratch_untouched() {
    let governor = LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 452, 0));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool =
        HostWorkspacePool::governed(&manager, std::sync::Arc::new(governor.clone())).unwrap();
    let resources = CpuMemoryResources::new(
        DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap(),
        CpuWeightCacheLimits {
            dense_bytes: 256,
            expert_bytes: 0,
        },
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let provider = CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let mut node = Node::new(NodeId(0), "MatMulNBits", vec![], vec![]);
    node.domain = "com.microsoft".into();
    for (name, value) in [("K", 16), ("N", 4), ("bits", 4), ("block_size", 16)] {
        node.attributes.insert(name.into(), Attribute::Int(value));
    }
    let mut kernel = provider.get_kernel(&node, &[vec![1, 16]], 1).unwrap();
    kernel.set_constant_inputs(&[false, true, true, true, true]);
    let mut activation = [0.5f32; 16];
    let packed: [u8; 64] = std::array::from_fn(|i| if i % 2 == 0 { 0x99 } else { 0xab });
    let scales = [half::f16::from_f32(1.); 4];
    let points: [u8; 8] = std::array::from_fn(|i| if i % 2 == 0 { 0x88 } else { 0xab });
    let groups: [i32; 32] = std::array::from_fn(|i| if i % 2 == 0 { 0 } else { 99 });
    let bias = [0.5f32, 1., 1.5, 2.];
    let inputs = [
        TensorView::new(
            DevicePtr(activation.as_ptr().cast()),
            DataType::Float32,
            &[1, 16],
            &[16, 1],
            DeviceId::cpu(),
        ),
        TensorView::new(
            DevicePtr(packed.as_ptr().cast()),
            DataType::Uint8,
            &[4, 1, 8],
            &[16, 16, 2],
            DeviceId::cpu(),
        ),
        TensorView::new(
            DevicePtr(scales.as_ptr().cast()),
            DataType::Float16,
            &[4, 1],
            &[1, 1],
            DeviceId::cpu(),
        ),
        TensorView::new(
            DevicePtr(points.as_ptr().cast()),
            DataType::Uint8,
            &[4, 1],
            &[2, 2],
            DeviceId::cpu(),
        ),
        TensorView::new(
            DevicePtr(groups.as_ptr().cast()),
            DataType::Int32,
            &[16],
            &[2],
            DeviceId::cpu(),
        ),
        TensorView::new(
            DevicePtr(bias.as_ptr().cast()),
            DataType::Float32,
            &[4],
            &[1],
            DeviceId::cpu(),
        ),
    ];
    let metadata: Vec<_> = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
        .collect();
    let mut values = [0f32; 4];
    let mut output = TensorMut::new(
        DevicePtrMut(values.as_mut_ptr().cast()),
        DataType::Float32,
        &[1, 4],
        &[4, 1],
        DeviceId::cpu(),
    );
    let output_metadata = [OutputMetadata::from_view(&output)];
    let cached = kernel
        .workspace_requirement(&metadata, &output_metadata)
        .unwrap();
    let mut identity = None;
    for iteration in 0..16 {
        let value = if iteration % 2 == 0 { 0.5 } else { 1. };
        activation.fill(value);
        let req = kernel
            .workspace_requirement_for_execution(
                &inputs,
                std::slice::from_ref(&output),
                &metadata,
                &output_metadata,
                Some(cached),
            )
            .unwrap()
            .require_ready()
            .unwrap();
        assert_eq!(
            req.capacity.minimum(),
            196,
            "normal library must admit all four source snapshots"
        );
        let mut allocation = provider
            .allocate_workspace(req.capacity, req.alignment, req.role())
            .unwrap();
        let owner = allocation.managed_owner().unwrap().identity();
        if let Some(identity) = identity {
            assert_eq!(owner, identity);
        } else {
            identity = Some(owner);
        }
        // SAFETY: active exclusive allocation contains the complete byte region.
        unsafe {
            std::ptr::write_bytes(allocation.as_mut_ptr().cast::<u8>(), 0xab, 196);
        }
        let view = WorkspaceView::new(DevicePtrMut(allocation.as_mut_ptr()), allocation.len());
        kernel
            .execute_in_context(
                &inputs,
                std::slice::from_mut(&mut output),
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(view), None),
            )
            .unwrap();
        assert_eq!(
            values,
            [
                16. * value + 0.5,
                16. * value + 1.,
                16. * value + 1.5,
                16. * value + 2.
            ]
        );
        if iteration != 0 {
            // SAFETY: execution has joined all workers; allocation remains live.
            let scratch =
                unsafe { std::slice::from_raw_parts(allocation.as_mut_ptr().cast::<u8>(), 196) };
            assert!(scratch.iter().all(|&v| v == 0xab));
        }
        provider.deallocate_workspace(allocation).unwrap();
        assert_eq!(governor.used(Tier::Host), 452);
    }
    drop(kernel);
    drop(provider);
    pool.trim_idle(196).unwrap();
    assert_eq!(governor.used(Tier::Host), 0);
}
