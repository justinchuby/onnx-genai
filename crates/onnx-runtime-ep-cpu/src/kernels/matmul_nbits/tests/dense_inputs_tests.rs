use super::*;
use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
use onnx_runtime_ir::DeviceId;

fn fixtures(strided: bool) -> [Owned; 6] {
    let mut b = [0xabu8; 64];
    let mut z = [0xabu8; 8];
    let mut g = [99i32; 32];
    for lane in b.iter_mut().step_by(2) {
        *lane = 0x99;
    }
    for lane in z.iter_mut().step_by(2) {
        *lane = 0x88;
    }
    for lane in g.iter_mut().step_by(2) {
        *lane = 0;
    }
    [
        Owned::f32(&[1, 16], &[0.5; 16]),
        if strided {
            Owned::u8(&[64], &b).with_view(&[4, 1, 8], &[16, 16, 2])
        } else {
            Owned::u8(&[4, 1, 8], &[0x99; 32])
        },
        if strided {
            Owned::f16(&[4, 1], &[1.; 4])
        } else {
            Owned::f32(&[4, 1], &[1.; 4])
        },
        if strided {
            Owned::u8(&[8], &z).with_view(&[4, 1], &[2, 2])
        } else {
            Owned::u8(&[4, 1], &[0x88; 4])
        },
        if strided {
            Owned::i32(&[32], &g).with_view(&[16], &[2])
        } else {
            Owned::i32(&[16], &[0; 16])
        },
        Owned::f32(&[4], &[0.5, 1., 1.5, 2.]),
    ]
}
fn requirement(
    kernel: &dyn Kernel,
    inputs: &[TensorView],
    output: &TensorMut,
) -> WorkspaceRequirement {
    let metadata: Vec<_> = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
        .collect();
    let outputs = [onnx_runtime_ep_api::OutputMetadata::from_view(output)];
    let cached = kernel.workspace_requirement(&metadata, &outputs).unwrap();
    kernel
        .workspace_requirement_for_execution(
            inputs,
            std::slice::from_ref(output),
            &metadata,
            &outputs,
            Some(cached),
        )
        .unwrap()
        .require_ready()
        .unwrap()
}

#[test]
fn every_dense_source_snapshot_has_exact_cost_and_correct_values() {
    let _probe = lock_dispatch_probe();
    let mut kernel = test_kernel(16, 4, 16);
    kernel.round_affine_weights = true;
    let dense = fixtures(false);
    let staged = fixtures(true);
    for mask in 0..16 {
        let actual: [_; 6] = std::array::from_fn(|i| {
            if (1..=4).contains(&i) && mask & (1 << (i - 1)) != 0 {
                staged[i].view()
            } else {
                dense[i].view()
            }
        });
        let mut output = Owned::zeros_f32(&[1, 4]);
        let req = requirement(&kernel, &actual, &output.view_mut());
        let expected: usize = 80
            + [32, 16, 4, 64]
                .into_iter()
                .enumerate()
                .filter_map(|(i, bytes)| (mask & (1 << i) != 0).then_some(bytes))
                .sum::<usize>();
        assert_eq!(req.capacity.minimum(), expected as u64, "mask {mask}");
        kernel
            .execute_prepared(&actual, &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_f32(), [8.5, 9., 9.5, 10.]);
    }
}

#[test]
fn staged_weight_sources_may_alias_y_on_dense_and_rounded_routes() {
    let _probe = lock_dispatch_probe();
    let original = fixtures(true);
    for rounded in [false, true] {
        let mut kernel = test_kernel(16, 4, 16);
        kernel.round_affine_weights = rounded;
        for index in 1..=4 {
            let shift = original[index].dtype.byte_size();
            for source_offset in [32, 32 + shift, 32 - shift] {
                let mut backing = [0xababababababababababababababababu128; 32];
                let base = backing.as_mut_ptr().cast::<u8>();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        original[index].bytes.as_ptr(),
                        base.add(source_offset),
                        original[index].bytes.len(),
                    );
                }
                let mut actual = original.each_ref().map(Owned::view);
                actual[index] = TensorView::new(
                    DevicePtr(base.cast()),
                    original[index].dtype,
                    &original[index].shape,
                    &original[index].strides,
                    DeviceId::cpu(),
                )
                .with_byte_offset(source_offset);
                let mut output = TensorMut::new(
                    DevicePtrMut(base.cast()),
                    DataType::Float32,
                    &[1, 4],
                    &[4, 1],
                    DeviceId::cpu(),
                );
                output.byte_offset = 32;
                assert_eq!(
                    requirement(&kernel, &actual, &output).capacity.minimum(),
                    212
                );
                let before =
                    unsafe { std::slice::from_raw_parts(base, std::mem::size_of_val(&backing)) }
                        .to_vec();
                kernel
                    .execute_prepared(&actual, std::slice::from_mut(&mut output))
                    .unwrap();
                let after =
                    unsafe { std::slice::from_raw_parts(base, std::mem::size_of_val(&backing)) };
                let values: Vec<f32> = after[32..48]
                    .chunks_exact(4)
                    .map(|v| f32::from_ne_bytes(v.try_into().unwrap()))
                    .collect();
                assert_eq!(
                    values,
                    [8.5, 9., 9.5, 10.],
                    "input #{index}, offset {source_offset}, rounded {rounded}"
                );
                assert_eq!(&after[..32], &before[..32]);
                assert_eq!(&after[48..], &before[48..]);
            }
        }
    }
}

#[test]
fn short_whole_loan_and_last_invalid_group_reject_before_weight_reads() {
    let _probe = lock_dispatch_probe();
    let mut kernel = test_kernel(16, 4, 16);
    kernel.round_affine_weights = true;
    let original = fixtures(false);
    let mut actual = original.each_ref().map(Owned::view);
    actual[1] = TensorView::new(
        DevicePtr(0x2000usize as *const _),
        DataType::Uint8,
        &[4, 1, 8],
        &[16, 16, 2],
        DeviceId::cpu(),
    );
    actual[2] = TensorView::new(
        DevicePtr(0x3000usize as *const _),
        DataType::Float16,
        &[4, 1],
        &[1, 1],
        DeviceId::cpu(),
    );
    actual[3] = TensorView::new(
        DevicePtr(0x4000usize as *const _),
        DataType::Uint8,
        &[4, 1],
        &[2, 2],
        DeviceId::cpu(),
    );
    actual[4] = TensorView::new(
        DevicePtr(0x5000usize as *const _),
        DataType::Int32,
        &[16],
        &[2],
        DeviceId::cpu(),
    );
    let mut output = Owned::f32(&[1, 4], &[73.; 4]);
    let req = requirement(&kernel, &actual, &output.view_mut());
    assert_eq!(req.capacity.minimum(), 196);
    let mut scratch = [0xababababababababababababababababu128; 13];
    let short = WorkspaceView::new(DevicePtrMut(scratch.as_mut_ptr().cast()), 195);
    let error = kernel
        .execute_in_context(
            &actual,
            &mut [output.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(short), None),
        )
        .unwrap_err();
    assert!(error.to_string().contains("workspace"), "{error}");
    assert!(
        scratch
            .iter()
            .all(|&v| v == 0xabababababababababababababababab)
    );
    let mut groups = [0i32; 32];
    groups[30] = 1;
    actual[4] = TensorView::new(
        DevicePtr(groups.as_ptr().cast()),
        DataType::Int32,
        &[16],
        &[2],
        DeviceId::cpu(),
    );
    let full = WorkspaceView::new(DevicePtrMut(scratch.as_mut_ptr().cast()), 196);
    let error = kernel
        .execute_in_context(
            &actual,
            &mut [output.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(full), None),
        )
        .unwrap_err();
    assert!(error.to_string().contains("g_idx[15]=1"), "{error}");
    let bytes = unsafe { std::slice::from_raw_parts(scratch.as_ptr().cast::<u8>(), 196) };
    assert!(bytes[..52].iter().all(|&v| v == 0xab));
    assert_eq!(output.to_f32(), [73.; 4]);
}

#[test]
fn governed_cache_hits_reuse_one_owner_without_snapshot_reads_or_warm_issuer_calls() {
    use crate::kernels::testutil::RecordingGovernor;
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
    };
    let _probe = lock_dispatch_probe();
    let books = Arc::new(RecordingGovernor::new_host(452));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = CpuMemoryResources::new(
        books.weight_memory(HolderId::new(13)),
        crate::CpuWeightCacheLimits {
            dense_bytes: 256,
            expert_bytes: 0,
        },
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let mut kernel = provider
        .get_kernel(&governed_dense_node(16, 4, 4, 16), &[vec![1, 16]], 1)
        .unwrap();
    kernel.set_constant_inputs(&[false, true, true, true, true]);
    let original = fixtures(true);
    let mut activation = [0.5f32; 16];
    let mut output = Owned::zeros_f32(&[1, 4]);
    let mut identity = None;
    let mut cold_issuer = None;
    for iteration in 0..32 {
        let value = if iteration % 2 == 0 { 0.5 } else { 1. };
        activation.fill(value);
        let mut actual = original.each_ref().map(Owned::view);
        actual[0] = TensorView::new(
            DevicePtr(activation.as_ptr().cast()),
            DataType::Float32,
            &[1, 16],
            &[16, 1],
            DeviceId::cpu(),
        );
        let req = requirement(kernel.as_ref(), &actual, &output.view_mut());
        assert_eq!(req.capacity.minimum(), 196);
        let mut allocation = provider
            .allocate_workspace(req.capacity, req.alignment, req.role())
            .unwrap();
        let owner = allocation.managed_owner().unwrap().identity();
        if let Some(identity) = identity {
            assert_eq!(owner, identity);
        } else {
            identity = Some(owner);
        }
        // Fresh execution borrows uninitialized scratch, so poison it to prove
        // warm cache hits never materialize source snapshots or clear backing.
        unsafe {
            std::ptr::write_bytes(allocation.as_mut_ptr(), 0xab, 196);
        }
        let view = WorkspaceView::new(DevicePtrMut(allocation.as_mut_ptr()), allocation.len());
        kernel
            .execute_in_context(
                &actual,
                &mut [output.view_mut()],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(view), None),
            )
            .unwrap();
        assert_eq!(
            output.to_f32(),
            [
                16. * value + 0.5,
                16. * value + 1.,
                16. * value + 1.5,
                16. * value + 2.
            ]
        );
        if iteration != 0 {
            let bytes =
                unsafe { std::slice::from_raw_parts(allocation.as_mut_ptr().cast::<u8>(), 196) };
            assert!(bytes.iter().all(|&v| v == 0xab));
        }
        provider.deallocate_workspace(allocation).unwrap();
        let issuer = (books.claims(), books.releases());
        if let Some(cold) = cold_issuer {
            assert_eq!(issuer, cold);
        } else {
            cold_issuer = Some(issuer);
        }
        assert_eq!(books.used(Tier::Host), 452);
    }
    let concrete = kernel.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
    assert_eq!(concrete.dense_weights.stats(), (1, 256));
    drop(kernel);
    drop(provider);
    pool.trim_idle(196).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn reversed_and_unaligned_groups_keep_logical_order_in_admitted_i32_storage() {
    let _probe = lock_dispatch_probe();
    let mut kernel = test_kernel(32, 4, 16);
    kernel.round_affine_weights = true;
    let activation: Vec<f32> = (0..32).map(|i| (i + 1) as f32 / 32.).collect();
    let groups: Vec<i32> = (0..32).map(|i| i32::from(i % 3 == 0)).collect();
    let scales: Vec<f32> = (0..4)
        .flat_map(|feature| [feature as f32 + 1., feature as f32 + 2.])
        .collect();
    let a = Owned::f32(&[1, 32], &activation);
    let b = Owned::u8(&[4, 2, 8], &[0x99; 64]);
    let scales = Owned::f32(&[4, 2], &scales);
    let bias = Owned::f32(&[4], &[0.5, 1., 1.5, 2.]);
    let reversed = Owned::i32(&[32], &groups.iter().rev().copied().collect::<Vec<_>>());
    let mut reversed_view = TensorView::new(
        reversed.view().data,
        DataType::Int32,
        &[32],
        &[-1],
        DeviceId::cpu(),
    );
    reversed_view.byte_offset = 124;
    let mut unaligned = [0xabu8; 130];
    for (i, group) in groups.iter().enumerate() {
        unaligned[1 + i * 4..5 + i * 4].copy_from_slice(&group.to_ne_bytes());
    }
    let unaligned_view = TensorView::new(
        DevicePtr(unsafe { unaligned.as_ptr().add(1).cast() }),
        DataType::Int32,
        &[32],
        &[1],
        DeviceId::cpu(),
    );
    for group_view in [reversed_view, unaligned_view] {
        let actual = [
            a.view(),
            b.view(),
            scales.view(),
            TensorView::absent(DataType::Uint8),
            group_view,
            bias.view(),
        ];
        let mut output = Owned::zeros_f32(&[1, 4]);
        assert_eq!(
            requirement(&kernel, &actual, &output.view_mut())
                .capacity
                .minimum(),
            272
        );
        kernel
            .execute_prepared(&actual, &mut [output.view_mut()])
            .unwrap();
        let expected: Vec<f32> = (0..4)
            .map(|feature| {
                activation
                    .iter()
                    .zip(&groups)
                    .map(|(&a, &group)| a * (feature as f32 + 1. + group as f32))
                    .sum::<f32>()
                    + [0.5, 1., 1.5, 2.][feature]
            })
            .collect();
        assert_eq!(output.to_f32(), expected);
    }
    assert_eq!(unaligned[0], 0xab);
    assert_eq!(unaligned[129], 0xab);
}
