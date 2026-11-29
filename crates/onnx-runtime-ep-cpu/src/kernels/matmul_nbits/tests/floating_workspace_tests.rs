use super::*;
use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
use onnx_runtime_ir::DeviceId;
use std::mem::size_of_val;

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
    assert_eq!(direct.capacity.minimum(), 0);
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
                if strided || dtype != DataType::Float32 {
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
            32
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
                assert_eq!(req.capacity.minimum(), 32, "source #{index}");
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
    assert_eq!(req.capacity.minimum(), 176);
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
        assert_eq!(request(&kernel, &actual, &output).capacity.minimum(), 32);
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
    let books = Arc::new(RecordingGovernor::new_host(176));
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
        assert_eq!(req.capacity.minimum(), 176);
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
    assert_eq!(books.used(Tier::Host), 176);
    drop(provider);
    pool.trim_idle(176).unwrap();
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
