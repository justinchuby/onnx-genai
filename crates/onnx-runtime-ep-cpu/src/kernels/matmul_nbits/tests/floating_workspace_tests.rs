use super::*;
use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
use onnx_runtime_ir::DeviceId;
use std::mem::size_of_val;

// Existing fixtures have M=2,K=16,N=4: one 8-float column matrix,
// and one 16-float decoded row for each actual Rayon shard.
fn prefill_bytes() -> u64 {
    let per_shard = 4usize.div_ceil(rayon::current_num_threads().max(1));
    (32 + (0..4).step_by(per_shard).count() * 64) as u64
}

fn inputs() -> [Owned; 6] {
    [
        Owned::f32(&[2, 16], &[0.5; 32]),
        Owned::u8(&[4, 1, 8], &[0x99; 32]),
        Owned::f32(&[4, 1], &[1.; 4]),
        Owned::u8(&[4, 1], &[0x88; 4]),
        Owned::i32(&[16], &[0; 16]),
        Owned::f32(&[4], &[0.5, 1., 1.5, 2.]),
    ]
}

fn request(
    kernel: &MatMulNBitsKernel,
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
fn floating_boundary_accounts_conversions_and_refines_same_metadata_layouts() {
    let _probe = lock_dispatch_probe();
    let kernel = test_kernel(16, 4, 16);
    let original = inputs();
    let mut output = Owned::zeros_f32(&[2, 4]);
    let dense = original.each_ref().map(Owned::view);
    let direct = request(&kernel, &dense, &output.view_mut());
    assert_eq!(direct.capacity.minimum(), prefill_bytes());
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let a = match dtype {
            DataType::Float16 => Owned::f16(&[2, 16], &[0.5; 32]),
            DataType::BFloat16 => Owned::bf16(&[2, 16], &[0.5; 32]),
            _ => Owned::f32(&[2, 16], &[0.5; 32]),
        };
        let bias = match dtype {
            DataType::Float16 => Owned::f16(&[4], &[0.5, 1., 1.5, 2.]),
            DataType::BFloat16 => Owned::bf16(&[4], &[0.5, 1., 1.5, 2.]),
            _ => Owned::f32(&[4], &[0.5, 1., 1.5, 2.]),
        };
        for strided in [false, true] {
            let mut a_strided = a.bytes.repeat(2);
            // Logical values stored in every second element, with poison holes.
            let bytes = dtype.byte_size();
            a_strided.fill(0xab);
            for (i, lane) in a.bytes.chunks_exact(bytes).enumerate() {
                a_strided[2 * i * bytes..(2 * i + 1) * bytes].copy_from_slice(lane);
            }
            let mut bias_strided = bias.bytes.repeat(2);
            bias_strided.fill(0xab);
            for (i, lane) in bias.bytes.chunks_exact(bytes).enumerate() {
                bias_strided[2 * i * bytes..(2 * i + 1) * bytes].copy_from_slice(lane);
            }
            let av = if strided {
                TensorView::new(
                    DevicePtr(a_strided.as_ptr().cast()),
                    dtype,
                    &[2, 16],
                    &[32, 2],
                    DeviceId::cpu(),
                )
            } else {
                a.view()
            };
            let bv = if strided {
                TensorView::new(
                    DevicePtr(bias_strided.as_ptr().cast()),
                    dtype,
                    &[4],
                    &[2],
                    DeviceId::cpu(),
                )
            } else {
                bias.view()
            };
            let actual = [av, dense[1], dense[2], dense[3], dense[4], bv];
            let req = request(&kernel, &actual, &output.view_mut());
            assert_eq!(
                req.capacity.minimum(),
                prefill_bytes()
                    + if strided || dtype != DataType::Float32 {
                        144
                    } else {
                        0
                    }
            );
            kernel
                .execute_prepared(&actual, &mut [output.view_mut()])
                .unwrap();
            assert_eq!(output.to_f32(), [8.5, 9., 9.5, 10., 8.5, 9., 9.5, 10.]);
        }
    }
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut output = if dtype == DataType::Float16 {
            Owned::f16(&[2, 4], &[0.; 8])
        } else {
            Owned::bf16(&[2, 4], &[0.; 8])
        };
        assert_eq!(
            request(&kernel, &dense, &output.view_mut())
                .capacity
                .minimum(),
            32 + prefill_bytes()
        );
        kernel
            .execute_prepared(&dense, &mut [output.view_mut()])
            .unwrap();
        let values: Vec<f32> = output
            .bytes
            .chunks_exact(2)
            .map(|lane| {
                if dtype == DataType::Float16 {
                    half::f16::from_ne_bytes(lane.try_into().unwrap()).to_f32()
                } else {
                    half::bf16::from_ne_bytes(lane.try_into().unwrap()).to_f32()
                }
            })
            .collect();
        assert_eq!(values, [8.5, 9., 9.5, 10., 8.5, 9., 9.5, 10.]);
    }
}

#[test]
fn output_aliases_every_original_source_on_dense_and_rounded_routes() {
    let _probe = lock_dispatch_probe();
    for round_affine in [false, true] {
        let mut kernel = test_kernel(16, 4, 16);
        kernel.round_affine_weights = round_affine;
        let original = inputs();
        for index in 0..6 {
            let offsets = if original[index].dtype == DataType::Uint8 {
                [(32, 32), (31, 32), (33, 32)]
            } else {
                [(32, 32), (32, 40), (40, 32)]
            };
            for (source_offset, output_offset) in offsets {
                let mut backing = [0xababababababababababababababababu128; 32];
                let base = backing.as_mut_ptr().cast::<u8>();
                let bytes = &original[index].bytes;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        base.add(source_offset),
                        bytes.len(),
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
                    &[2, 4],
                    &[4, 1],
                    DeviceId::cpu(),
                );
                output.byte_offset = output_offset;
                let req = request(&kernel, &actual, &output);
                assert_eq!(
                    req.capacity.minimum(),
                    32 + prefill_bytes(),
                    "source #{index}"
                );
                let before =
                    unsafe { std::slice::from_raw_parts(base, size_of_val(&backing)) }.to_vec();
                kernel
                    .execute_prepared(&actual, std::slice::from_mut(&mut output))
                    .unwrap();
                let after = unsafe { std::slice::from_raw_parts(base, size_of_val(&backing)) };
                let values: Vec<f32> = after[output_offset..output_offset + 32]
                    .chunks_exact(4)
                    .map(|lane| f32::from_ne_bytes(lane.try_into().unwrap()))
                    .collect();
                assert_eq!(
                    values,
                    [8.5, 9., 9.5, 10., 8.5, 9., 9.5, 10.],
                    "source #{index}, rounded={round_affine}"
                );
                assert_eq!(&after[..output_offset], &before[..output_offset]);
                assert_eq!(&after[output_offset + 32..], &before[output_offset + 32..]);
            }
        }
    }
}

#[test]
fn short_composite_loan_refuses_before_unreadable_sources_or_output_writes() {
    let _probe = lock_dispatch_probe();
    let kernel = test_kernel(16, 4, 16);
    let original = inputs();
    let mut actual = original.each_ref().map(Owned::view);
    actual[0] = TensorView::new(
        DevicePtr(0x1000usize as *const _),
        DataType::Float32,
        &[2, 16],
        &[32, 2],
        DeviceId::cpu(),
    );
    actual[1] = TensorView::new(
        DevicePtr(0x2000usize as *const _),
        DataType::Uint8,
        &[4, 1, 8],
        &[8, 8, 1],
        DeviceId::cpu(),
    );
    actual[5] = TensorView::new(
        DevicePtr(0x3000usize as *const _),
        DataType::Float16,
        &[4],
        &[1],
        DeviceId::cpu(),
    );
    let mut output = Owned::f16(&[2, 4], &[73.; 8]);
    let req = request(&kernel, &actual, &output.view_mut());
    assert_eq!(req.capacity.minimum(), 176 + prefill_bytes());
    let mut scratch = [0xababababababababababababababababu128; 12];
    let view = WorkspaceView::new(
        DevicePtrMut(scratch.as_mut_ptr().cast()),
        req.capacity.minimum() as usize - 1,
    );
    let before = output.bytes.clone();
    let error = kernel
        .execute_with_workspace(&actual, &mut [output.view_mut()], Some(view))
        .unwrap_err();
    assert!(
        error.to_string().contains("MatMulNBits float workspace"),
        "{error}"
    );
    assert_eq!(output.bytes, before);
    assert!(
        scratch
            .iter()
            .all(|&x| x == 0xabababababababababababababababab)
    );
}

#[test]
fn strided_and_unaligned_outputs_use_final_staging_and_preserve_guards() {
    let _probe = lock_dispatch_probe();
    let kernel = test_kernel(16, 4, 16);
    let original = inputs();
    let actual = original.each_ref().map(Owned::view);
    for unaligned in [false, true] {
        let mut backing = [0xabu8; 128];
        let (origin, strides, offset) = if unaligned {
            (1usize, [4, 1], 0usize)
        } else {
            (0usize, [8, -2], 24usize)
        };
        let base = unsafe { backing.as_mut_ptr().add(origin) };
        let mut output = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Float32,
            &[2, 4],
            &strides,
            DeviceId::cpu(),
        );
        output.byte_offset = offset;
        assert_eq!(
            request(&kernel, &actual, &output).capacity.minimum(),
            32 + prefill_bytes()
        );
        kernel
            .execute_prepared(&actual, std::slice::from_mut(&mut output))
            .unwrap();
        let expected = [8.5f32, 9., 9.5, 10.];
        let mut touched = [false; 128];
        for row in 0..2 {
            for (column, value) in expected.iter().enumerate() {
                let start = (origin + offset) as isize
                    + (row as isize * strides[0] as isize + column as isize * strides[1] as isize)
                        * 4;
                let start = start as usize;
                assert_eq!(&backing[start..start + 4], value.to_ne_bytes());
                touched[start..start + 4].fill(true);
            }
        }
        for (index, &byte) in backing.iter().enumerate() {
            if !touched[index] {
                assert_eq!(byte, 0xab);
            }
        }
    }
}

#[test]
fn composite_float_workspace_reuses_one_governed_owner_without_warm_issuer_calls() {
    use crate::kernels::testutil::RecordingGovernor;
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
    };
    let _probe = lock_dispatch_probe();
    let books = Arc::new(RecordingGovernor::new_host(176 + prefill_bytes()));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources =
        CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
    let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let mut kernel = test_kernel(16, 4, 16);
    // This route exercises conversion and publication without a separate
    // derived-weight admission; those grants are covered by their own tests.
    kernel.round_affine_weights = true;
    let original = inputs();
    let bias = Owned::f16(&[4], &[0.5, 1., 1.5, 2.]);
    let mut activation = [0.5f32; 64];
    let mut output = Owned::f16(&[2, 4], &[0.; 8]);
    let initial_issuer = (books.claims(), books.releases());
    let mut identity = None;
    let mut issuer = None;
    for iteration in 0..32 {
        let value = if iteration % 2 == 0 { 0.5 } else { 1. };
        for lane in activation.iter_mut().step_by(2) {
            *lane = value;
        }
        let actual = [
            TensorView::new(
                DevicePtr(activation.as_ptr().cast()),
                DataType::Float32,
                &[2, 16],
                &[32, 2],
                DeviceId::cpu(),
            ),
            original[1].view(),
            original[2].view(),
            original[3].view(),
            original[4].view(),
            bias.view(),
        ];
        let req = request(&kernel, &actual, &output.view_mut());
        assert_eq!(req.capacity.minimum(), 176 + prefill_bytes());
        let mut allocation = provider
            .allocate_workspace(req.capacity, req.alignment, req.role())
            .unwrap();
        let owner = allocation.managed_owner().unwrap().identity();
        if let Some(identity) = identity {
            assert_eq!(owner, identity);
        } else {
            identity = Some(owner);
        }
        let view = WorkspaceView::new(DevicePtrMut(allocation.as_mut_ptr()), allocation.len());
        kernel
            .execute_with_workspace(&actual, &mut [output.view_mut()], Some(view))
            .unwrap();
        for (i, lane) in output.bytes.chunks_exact(2).enumerate() {
            assert_eq!(
                half::f16::from_ne_bytes(lane.try_into().unwrap()).to_f32(),
                16. * value + [0.5, 1., 1.5, 2.][i % 4]
            );
        }
        provider.deallocate_workspace(allocation).unwrap();
        let calls = (books.claims(), books.releases());
        if let Some(issuer) = issuer {
            assert_eq!(calls, issuer);
        } else {
            issuer = Some(calls);
        }
    }
    assert_eq!(issuer, Some((initial_issuer.0 + 1, initial_issuer.1)));
    assert_eq!(books.used(Tier::Host), 176 + prefill_bytes());
    drop(provider);
    pool.trim_idle(176 + prefill_bytes()).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn empty_result_keeps_zero_requirement_and_never_reads_weight_or_bias_payloads() {
    let _probe = lock_dispatch_probe();
    let kernel = test_kernel(16, 4, 16);
    let original = inputs();
    let mut actual = original.each_ref().map(Owned::view);
    actual[0] = TensorView::new(
        DevicePtr(0x1000usize as *const _),
        DataType::Float16,
        &[0, 16],
        &[16, 1],
        DeviceId::cpu(),
    );
    actual[1] = TensorView::new(
        DevicePtr(0x2000usize as *const _),
        DataType::Uint8,
        &[4, 1, 8],
        &[8, 8, 1],
        DeviceId::cpu(),
    );
    actual[5] = TensorView::new(
        DevicePtr(0x3000usize as *const _),
        DataType::Float16,
        &[4],
        &[1],
        DeviceId::cpu(),
    );
    let mut output = Owned::f16(&[0, 4], &[]);
    assert_eq!(
        request(&kernel, &actual, &output.view_mut()),
        WorkspaceRequirement::NONE
    );
    kernel
        .execute_with_workspace(&actual, &mut [output.view_mut()], None)
        .unwrap();
}

#[test]
fn prefill_decoder_bound_tracks_real_rayon_shards_and_unit_n_publication() {
    let _probe = lock_dispatch_probe();
    // The same kernels move between pools; constructor-time ambient width
    // must never freeze the live scratch bound or the shard partition.
    let kernels = [1, 5].map(|n| {
        let mut kernel = test_kernel(16, n, 16);
        kernel.round_affine_weights = true;
        kernel
    });
    for (width, shards) in [(1, 1), (2, 2), (3, 3), (8, 5)] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(width)
            .build()
            .unwrap();
        pool.install(|| {
            for kernel in &kernels {
                let n = kernel.n;
                let a = Owned::f32(&[3, 16], &[0.25; 48]);
                let packed = Owned::u8(&[n, 1, 8], &vec![0x99; n * 8]);
                let scales = Owned::f32(&[n, 1], &(1..=n).map(|i| i as f32).collect::<Vec<_>>());
                let inputs = [a.view(), packed.view(), scales.view()];
                let mut output = Owned::f32(&[3, n], &vec![73.; 3 * n]);
                let req = request(kernel, &inputs, &output.view_mut());
                // One column matrix, or one independent unit-N destination;
                // each actual shard owns one K row, never an N*K weight bank.
                let expected = 4 * (3 * n + if n == 1 { 16 } else { shards * 16 });
                assert_eq!(
                    req.capacity.minimum(),
                    expected as u64,
                    "width={width}, N={n}"
                );
                let mut scratch =
                    vec![0xababababababababababababababababu128; expected.div_ceil(16) + 1];
                let before = scratch.clone();
                let short =
                    WorkspaceView::new(DevicePtrMut(scratch.as_mut_ptr().cast()), expected - 1);
                assert!(
                    kernel
                        .execute_with_workspace(&inputs, &mut [output.view_mut()], Some(short))
                        .is_err()
                );
                assert_eq!(scratch, before);
                assert_eq!(output.to_f32(), vec![73.; 3 * n]);
                let full = WorkspaceView::new(DevicePtrMut(scratch.as_mut_ptr().cast()), expected);
                kernel
                    .execute_with_workspace(&inputs, &mut [output.view_mut()], Some(full))
                    .unwrap();
                let expected_output: Vec<_> = (0..3)
                    .flat_map(|_| (1..=n).map(|i| i as f32 * 4.))
                    .collect();
                assert_eq!(output.to_f32(), expected_output);
                let bytes = unsafe {
                    std::slice::from_raw_parts(scratch.as_ptr().cast::<u8>(), scratch.len() * 16)
                };
                assert!(bytes[expected..].iter().all(|&v| v == 0xab));
            }
        });
    }
}

#[test]
fn prefill_workspace_and_retained_weights_compete_in_the_same_governed_budget() {
    use crate::kernels::testutil::RecordingGovernor;
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
    };
    let _probe = lock_dispatch_probe();
    let rayon = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    rayon.install(|| {
        // M=3,N=5: 15 column values + 3 decoded rows of K=16 = 252 bytes.
        for weight_room in [0u64, 320] {
            let books = Arc::new(RecordingGovernor::new_host(252 + weight_room));
            let manager = ProcessMemoryManager::new().unwrap();
            let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
            let resources = CpuMemoryResources::new(
                books.weight_memory(HolderId::new(13)),
                crate::CpuWeightCacheLimits { dense_bytes: 320, expert_bytes: 0 },
            ).unwrap().with_workspace_pool(pool.clone()).unwrap();
            let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
            let mut kernel = provider.get_kernel(&governed_dense_node(16, 5, 4, 16), &[vec![3, 16]], 1).unwrap();
            kernel.set_constant_inputs(&[false, true, true, false, true]);
            let packed = Owned::u8(&[5, 1, 8], &[0x99; 40]);
            let scales = Owned::f32(&[5, 1], &[1.; 5]);
            let groups = Owned::i32(&[16], &[0; 16]);
            let mut activation = [0.5f32; 48];
            let mut output = Owned::zeros_f32(&[3, 5]);
            let mut owner = None;
            let mut cold_issuer = None;
            let mut retained = 0;
            for iteration in 0..16 {
                let value = if iteration % 2 == 0 { 0.5 } else { 1. };
                activation.fill(value);
                let inputs = [
                    TensorView::new(DevicePtr(activation.as_ptr().cast()), DataType::Float32, &[3, 16], &[16, 1], DeviceId::cpu()),
                    packed.view(), scales.view(), TensorView::absent(DataType::Uint8), groups.view(),
                ];
                let req = request(kernel.as_ref().as_any().downcast_ref::<MatMulNBitsKernel>().unwrap(), &inputs, &output.view_mut());
                assert_eq!(req.capacity.minimum(), 252);
                let mut allocation = provider.allocate_workspace(req.capacity, req.alignment, req.role()).unwrap();
                let identity = allocation.managed_owner().unwrap().identity();
                if let Some(owner) = owner { assert_eq!(identity, owner); } else { owner = Some(identity); }
                unsafe { std::ptr::write_bytes(allocation.as_mut_ptr(), 0xab, 252); }
                let view = WorkspaceView::new(DevicePtrMut(allocation.as_mut_ptr()), allocation.len());
                kernel.execute_with_workspace(&inputs, &mut [output.view_mut()], Some(view)).unwrap();
                assert_eq!(output.to_f32(), vec![16. * value; 15]);
                retained = kernel.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap().dense_weights.stats().1;
                if retained > 0 && iteration > 0 {
                    let bytes = unsafe { std::slice::from_raw_parts(allocation.as_mut_ptr().cast::<u8>(), 252) };
                    assert!(bytes.iter().all(|&v| v == 0xab));
                }
                provider.deallocate_workspace(allocation).unwrap();
                let issuer = (books.claims(), books.releases());
                if retained > 0 {
                    if let Some(cold) = cold_issuer { assert_eq!(issuer, cold); } else { cold_issuer = Some(issuer); }
                }
                assert_eq!(books.used(Tier::Host), 252 + retained as u64);
                assert!(books.used(Tier::Host) <= 252 + weight_room);
            }
            if weight_room == 0 { assert_eq!(retained, 0); }
            if weight_room > 0 && crate::kernels::matmul::NtGemm::resolve(crate::backend::CpuBackend::auto_detect()).is_some() {
                assert_eq!(retained, 320);
            }
            drop(kernel);
            drop(provider);
            pool.trim_idle(252).unwrap();
            assert_eq!(books.used(Tier::Host), 0);
        }
    });
}
