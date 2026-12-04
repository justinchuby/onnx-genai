use super::*;
use crate::kernels::{
    fused_gemm::FusedGemmKernel, fused_matmul_bias::FusedMatMulBiasKernel, testutil::Owned,
};
use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut, TensorMetadata, WorkspaceView};

fn kernel(kind: usize) -> Box<dyn Kernel> {
    match kind {
        0 => Box::new(MatMulKernel::default()),
        1 => Box::new(FusedMatMulBiasKernel::new(
            Default::default(),
            crate::backend::CpuBackend::from_env().unwrap(),
        )),
        _ => Box::new(FusedGemmKernel::new(
            Default::default(),
            crate::backend::CpuBackend::from_env().unwrap(),
        )),
    }
}

#[test]
fn staged_results_protect_shifted_operand_and_bias_aliases_before_publication() {
    for kind in 0..3 {
        for alias in 0..if kind == 0 { 2 } else { 3 } {
            for output_offset in [0, 4, 8, 12] {
                let mut tensors = [
                    Owned::f32(&[2, 2], &[1., 2., 3., 4.]),
                    Owned::f32(&[2, 2], &[1., 2., 3., 4.]),
                    Owned::f32(&[2], &[0.5, 1.5]),
                ];
                let original = std::mem::take(&mut tensors[alias].bytes);
                tensors[alias].bytes = vec![0xa5; 8];
                tensors[alias].bytes.extend_from_slice(&original);
                tensors[alias].bytes.resize(64, 0xa5);
                let base = tensors[alias].bytes.as_mut_ptr();
                let mut inputs: Vec<_> = tensors[..if kind == 0 { 2 } else { 3 }]
                    .iter()
                    .map(Owned::view)
                    .collect();
                inputs[alias].byte_offset = 8;
                let shape = [2, 2];
                let strides = [2, 1];
                let make_output = || {
                    TensorMut::new(
                        DevicePtrMut(base.cast()),
                        DataType::Float32,
                        &shape,
                        &strides,
                        DeviceId::cpu(),
                    )
                    .with_byte_offset(output_offset)
                };
                let kernel = kernel(kind);
                let metadata: Vec<_> = inputs
                    .iter()
                    .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
                    .collect();
                let req = kernel
                    .workspace_requirement_for_execution(
                        &inputs,
                        &[make_output()],
                        &metadata,
                        &[],
                        None,
                    )
                    .unwrap()
                    .require_ready()
                    .unwrap();
                let minimum = req.capacity.minimum() as usize;
                assert!(minimum >= 16);
                let mut backing = vec![u128::MAX; (req.capacity.preferred() as usize).div_ceil(16)];
                let mut invalid = inputs.clone();
                for (index, input) in invalid.iter_mut().enumerate() {
                    if index != alias {
                        input.data = DevicePtr(4usize as *const std::ffi::c_void);
                    }
                }
                let before = tensors[alias].bytes.clone();
                for offer in [
                    None,
                    Some(WorkspaceView::new(
                        DevicePtrMut(backing.as_mut_ptr().cast()),
                        minimum - 1,
                    )),
                ] {
                    let error = kernel
                        .execute_in_context(
                            &invalid,
                            &mut [make_output()],
                            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                offer, None,
                            ),
                        )
                        .unwrap_err()
                        .to_string();
                    assert!(error.contains("workspace"), "{error}");
                    assert_eq!(tensors[alias].bytes, before);
                    assert!(backing.iter().all(|&v| v == u128::MAX));
                }
                for bytes in [minimum, req.capacity.preferred() as usize] {
                    // SAFETY: restore the complete live owner after every
                    // blocking execution and its readers have joined.
                    unsafe {
                        std::ptr::copy_nonoverlapping(before.as_ptr(), base, before.len());
                    }
                    backing.fill(u128::MAX);
                    kernel
                        .execute_in_context(
                            &inputs,
                            &mut [make_output()],
                            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                Some(WorkspaceView::new(
                                    DevicePtrMut(backing.as_mut_ptr().cast()),
                                    bytes,
                                )),
                                None,
                            ),
                        )
                        .unwrap();
                    let expected = if kind == 0 {
                        [7., 10., 15., 22.]
                    } else {
                        [7.5, 11.5, 15.5, 23.5]
                    };
                    for (index, value) in expected.into_iter().enumerate() {
                        // SAFETY: output publication initialized these live slots.
                        assert_eq!(
                            unsafe {
                                base.add(output_offset + index * 4)
                                    .cast::<f32>()
                                    .read_unaligned()
                            },
                            value
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn padded_and_reversed_half_weights_cannot_hide_an_output_overlap() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        for reversed in [false, true] {
            let a = if dtype == DataType::Float16 {
                Owned::f16(&[2, 2], &[1., 0., 0., 1.])
            } else {
                Owned::bf16(&[2, 2], &[1., 0., 0., 1.])
            };
            let mut storage = [0u128; 4];
            let base = storage.as_mut_ptr().cast::<u8>();
            let shape = [2, 2];
            let b_strides = [if reversed { -4 } else { 4 }, 1];
            let y_strides = [2, 1];
            let b = TensorView::new(
                DevicePtr(base.cast()),
                dtype,
                &shape,
                &b_strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(if reversed { 8 } else { 0 });
            let make_output = || {
                TensorMut::new(
                    DevicePtrMut(base.cast()),
                    DataType::Float32,
                    &shape,
                    &y_strides,
                    DeviceId::cpu(),
                )
                .with_byte_offset(if reversed { 0 } else { 8 })
            };
            assert!(!output_is_direct_f32_eligible(
                &a.view(),
                &b,
                &make_output()
            ));
            let mut kernel = MatMulKernel::default();
            kernel.set_constant_inputs(&[false, true]);
            let metadata = [TensorMetadata::new(dtype, &shape, true); 2];
            let req = kernel
                .workspace_requirement_for_execution(
                    &[a.view(), b],
                    &[make_output()],
                    &metadata,
                    &[],
                    None,
                )
                .unwrap()
                .require_ready()
                .unwrap();
            assert!(req.capacity.minimum() >= 16);
            let mut backing = vec![u128::MAX; (req.capacity.preferred() as usize).div_ceil(16)];
            for _ in 0..2 {
                for (row, values) in [[1f32, 2.], [3., 4.]].into_iter().enumerate() {
                    for (column, value) in values.into_iter().enumerate() {
                        let offset = if reversed { (1 - row) * 8 } else { row * 8 } + column * 2;
                        let bits = if dtype == DataType::Float16 {
                            half::f16::from_f32(value).to_bits()
                        } else {
                            half::bf16::from_f32(value).to_bits()
                        };
                        // SAFETY: each original half element fits the live owner.
                        unsafe {
                            base.add(offset).cast::<u16>().write_unaligned(bits);
                        }
                    }
                }
                kernel
                    .execute_in_context(
                        &[a.view(), b],
                        &mut [make_output()],
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(WorkspaceView::new(
                                DevicePtrMut(backing.as_mut_ptr().cast()),
                                req.capacity.preferred() as usize,
                            )),
                            None,
                        ),
                    )
                    .unwrap();
                let start = if reversed { 0 } else { 8 };
                for (index, value) in [1., 2., 3., 4.].into_iter().enumerate() {
                    // SAFETY: publication initialized four live f32 output slots.
                    assert_eq!(
                        unsafe { base.add(start + index * 4).cast::<f32>().read_unaligned() },
                        value
                    );
                }
            }
        }
    }
}

#[test]
fn zero_k_and_dynamic_result_extents_use_complete_staging_and_keep_direct_empty() {
    for kind in 0..3 {
        let kernel = kernel(kind);
        for rows in [0, 1, 3] {
            let a = Owned::f32(&[rows, 0], &[]);
            let b = Owned::f32(&[0, 2], &[]);
            let bias = Owned::f32(&[2], &[0.5, 1.5]);
            let mut output = Owned::f16(&[rows, 2], &vec![93.; rows * 2]);
            let tensors = [a.view(), b.view(), bias.view()];
            let inputs = &tensors[..if kind == 0 { 2 } else { 3 }];
            let metadata: Vec<_> = inputs
                .iter()
                .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
                .collect();
            let req = kernel
                .workspace_requirement_for_execution(
                    inputs,
                    &[output.view_mut()],
                    &metadata,
                    &[],
                    None,
                )
                .unwrap()
                .require_ready()
                .unwrap();
            assert_eq!(req.capacity.minimum(), (rows * 2 * 4) as u64);
            let mut backing = vec![u128::MAX; (req.capacity.preferred() as usize).div_ceil(16)];
            let offer = (!backing.is_empty()).then(|| {
                WorkspaceView::new(
                    DevicePtrMut(backing.as_mut_ptr().cast()),
                    req.capacity.preferred() as usize,
                )
            });
            kernel
                .execute_in_context(
                    inputs,
                    &mut [output.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(offer, None),
                )
                .unwrap();
            let expected: Vec<_> = (0..rows)
                .flat_map(|_| if kind == 0 { [0., 0.] } else { [0.5, 1.5] })
                .collect();
            assert_eq!(output.to_f16_as_f32(), expected);
        }
    }
    let a = Owned::f32(&[2, 2], &[1.; 4]);
    let b = Owned::f32(&[2, 2], &[1.; 4]);
    let mut output = Owned::zeros_f32(&[2, 2]);
    let plan = MatMulKernel::default()
        .result_plan(
            &[a.view(), b.view()],
            &[output.view_mut()],
            &matmul_geometry(&a.view(), &b.view()).unwrap(),
            CpuBackend::Generic,
        )
        .unwrap();
    assert_eq!(plan.requirement().capacity.minimum(), 0);
}

#[test]
fn governed_result_storage_reuses_one_owner_without_warm_issuer_callbacks() {
    use crate::kernels::{fused_gemm::FusedGemmFactory, testutil::RecordingGovernor};
    use onnx_runtime_ep_api::{CapacityRange, ExecutionProvider, KernelFactory};
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
    };
    use std::sync::Arc;
    let books = Arc::new(RecordingGovernor::new_host(16));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources =
        crate::CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
    let provider =
        crate::CpuExecutionProvider::initialized_with_resources(resources.clone()).unwrap();
    let node = Node::new(onnx_runtime_ir::NodeId(0), "FusedGemm", vec![], vec![]);
    let kernel = FusedGemmFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
        .create(&node, &[vec![2, 2], vec![2, 2], vec![2, 2]])
        .unwrap();
    let a = Owned::f32(&[2, 2], &[1.; 4]);
    let b = Owned::f32(&[2, 2], &[1.; 4]);
    let bias = Owned::f32(&[2, 2], &[1.; 4]);
    let mut output = Owned::zeros_f32(&[2, 2]);
    let inputs = [a.view(), b.view(), bias.view()];
    let metadata: Vec<_> = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
        .collect();
    let req = kernel
        .workspace_requirement_for_execution(&inputs, &[output.view_mut()], &metadata, &[], None)
        .unwrap()
        .require_ready()
        .unwrap();
    assert_eq!(req.capacity.minimum(), 16);
    let occupied = books
        .reserve(Tier::Host, 1, req.role(), HolderId::new(99))
        .unwrap();
    assert!(
        provider
            .allocate_workspace(CapacityRange::exact(16), req.alignment, req.role())
            .is_err()
    );
    drop(occupied);
    let first = provider
        .allocate_workspace(CapacityRange::exact(16), req.alignment, req.role())
        .unwrap();
    let identity = first.managed_owner().unwrap().identity();
    provider.deallocate_workspace(first).unwrap();
    let before = (books.claims(), books.releases());
    let zero = books
        .reserve(Tier::Host, 0, req.role(), HolderId::new(99))
        .unwrap();
    assert_eq!(books.claims(), before.0 + 1);
    drop(zero);
    books.probe_zero_release();
    assert_eq!(books.releases(), before.1 + 1);
    let calls = (books.claims(), books.releases());
    for _ in 0..4096 {
        let mut allocation = provider
            .allocate_workspace(CapacityRange::exact(16), req.alignment, req.role())
            .unwrap();
        assert_eq!(allocation.managed_owner().unwrap().identity(), identity);
        let view = WorkspaceView::new(DevicePtrMut(allocation.as_mut_ptr()), allocation.len());
        kernel
            .execute_in_context(
                &inputs,
                &mut [output.view_mut()],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(view), None),
            )
            .unwrap();
        provider.deallocate_workspace(allocation).unwrap();
    }
    assert_eq!(output.to_f32(), [3.; 4]);
    assert_eq!((books.claims(), books.releases()), calls);
    assert_eq!(books.used(Tier::Host), 16);
    assert_eq!(manager.process_used(Tier::Host), 16);
    pool.trim_idle(16).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn empty_half_batches_preserve_descriptors_without_building_constant_weights_or_issuing_quota() {
    use crate::kernels::{
        fused_gemm::FusedGemmFactory, fused_matmul_bias::FusedMatMulBiasFactory,
        testutil::RecordingGovernor,
    };
    use onnx_runtime_ep_api::KernelFactory;
    use onnx_runtime_memory_governor::HolderId;
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let make = |shape: &[usize], values: &[f32]| match dtype {
            DataType::Float16 => Owned::f16(shape, values),
            DataType::BFloat16 => Owned::bf16(shape, values),
            _ => Owned::f32(shape, values),
        };
        let a = make(&[0, 1, 2], &[]);
        let b = make(&[2, 3], &[1.; 6]);
        let bias = make(&[3], &[1.; 3]);
        for kind in 0..3 {
            let books = std::sync::Arc::new(RecordingGovernor::new_host(0));
            let resources = crate::CpuMemoryResources::new(
                books.weight_memory(HolderId::new(13)),
                Default::default(),
            )
            .unwrap();
            let node = Node::new(onnx_runtime_ir::NodeId(0), "projection", vec![], vec![]);
            let mut kernel: Box<dyn Kernel> = match kind {
                0 => Box::new(MatMulKernel::new(
                    resources,
                    None,
                    crate::backend::CpuBackend::from_env().unwrap(),
                )),
                1 => FusedMatMulBiasFactory::new(
                    resources,
                    crate::backend::CpuBackend::from_env().unwrap(),
                )
                .create(&node, &[])
                .unwrap(),
                _ => FusedGemmFactory::new(
                    resources,
                    crate::backend::CpuBackend::from_env().unwrap(),
                )
                .create(&node, &[])
                .unwrap(),
            };
            kernel.set_constant_inputs(&[true, true, true]);
            let tensors = [a.view(), b.view(), bias.view()];
            let inputs = &tensors[..if kind == 0 { 2 } else { 3 }];
            let metadata: Vec<_> = inputs
                .iter()
                .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
                .collect();
            let mut output = Owned::zeros_f32(&[0, 1, 3]);
            let before = (books.claims(), books.releases());
            let req = kernel
                .workspace_requirement_for_execution(
                    inputs,
                    &[output.view_mut()],
                    &metadata,
                    &[],
                    None,
                )
                .unwrap()
                .require_ready()
                .unwrap();
            assert_eq!(req.capacity.minimum(), 0);
            for _ in 0..2 {
                kernel
                    .execute_in_context(
                        inputs,
                        &mut [output.view_mut()],
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
                    )
                    .unwrap();
            }
            for slot in 0..inputs.len() {
                let mut invalid = inputs.to_vec();
                invalid[slot].device = DeviceId::cuda(0);
                invalid[slot].data = DevicePtr(4usize as *const std::ffi::c_void);
                let error = kernel
                    .execute_in_context(
                        &invalid,
                        &mut [output.view_mut()],
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
                    )
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains("Host-accessible") || error.contains("host-accessible"),
                    "{error}"
                );
            }
            assert_eq!(
                (books.claims(), books.releases()),
                before,
                "empty projection must not attempt even a zero-byte weight claim"
            );
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn fallible_constant_half_rescue_keeps_actual_output_unpublished_on_copy_refusal() {
    use crate::kernels::testutil::RecordingGovernor;
    use onnx_runtime_memory_governor::HolderId;
    let books = RecordingGovernor::new_host(0);
    let resources =
        crate::CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
            .unwrap();
    let mut kernel = MatMulKernel::new(
        resources,
        None,
        crate::backend::CpuBackend::from_env().unwrap(),
    );
    kernel.set_constant_inputs(&[false, true]);
    let a = Owned::f16(&[2, 2], &[1., 0., 0., 1.]);
    let source = Owned::f16(&[2, 4], &[1., 2., 0., 0., 3., 4., 0., 0.]);
    let shape = [2, 2];
    let strides = [4, 1];
    let mut b = source.view();
    b.shape = &shape;
    b.strides = &strides;
    let mut output = Owned::f32(&shape, &[93.; 4]);
    assert!(
        output_is_direct_f32_eligible(&a.view(), &b, &output.view_mut()),
        "disjoint f32 storage alone is insufficient for a fallible rescue"
    );
    let plan = kernel
        .result_plan(
            &[a.view(), b],
            &[output.view_mut()],
            &matmul_geometry(&a.view(), &b).unwrap(),
            CpuBackend::Generic,
        )
        .unwrap();
    let req = plan.requirement();
    assert!(req.capacity.minimum() >= 16);
    let mut backing = vec![u128::MAX; (req.capacity.preferred() as usize).div_ceil(16)];
    let error = kernel
        .run_with_backend(
            &[a.view(), b],
            &mut [output.view_mut()],
            CpuBackend::Generic,
            Some(WorkspaceView::new(
                DevicePtrMut(backing.as_mut_ptr().cast()),
                req.capacity.preferred() as usize,
            )),
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("MatMul constant f16 contiguous preparation admission"),
        "{error}"
    );
    assert_eq!(output.to_f32(), [93.; 4]);
}
