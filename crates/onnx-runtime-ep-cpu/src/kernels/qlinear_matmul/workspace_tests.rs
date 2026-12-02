use super::*;
use crate::kernels::testutil::Owned;
use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
use onnx_runtime_ir::DeviceId;

// Two-by-two scalar-quantized F32 result: accumulator 16, A zeros 8,
// A scale 4, B zeros/scales 8+8 and epilogue 8. MLAS adds two byte
// zero points; the final region needs no trailing alignment padding.
fn unsigned_direct_bytes() -> u64 {
    if cfg!(feature = "mlas") {
        return 54;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        return 68;
    }
    52
}

fn fixture() -> [Owned; 8] {
    [
        Owned::u8(&[2, 2, 3], &[1, 2, 3, 4, 5, 6, 2, 3, 4, 5, 6, 7]),
        Owned::f32(&[], &[1.]),
        Owned::u8(&[], &[0]),
        Owned::u8(&[3, 2], &[1, 0, 0, 1, 1, 1]),
        Owned::f32(&[], &[1.]),
        Owned::u8(&[], &[0]),
        Owned::f32(&[], &[1.]),
        Owned::u8(&[], &[0]),
    ]
}

fn request(
    k: &QLinearMatMulKernel,
    inputs: &[TensorView],
    out: &TensorMut,
) -> WorkspaceRequirement {
    k.workspace_requirement_for_execution(inputs, std::slice::from_ref(out), &[], &[], None)
        .unwrap()
        .require_ready()
        .unwrap()
}

fn lane(backing: &mut [u128], bytes: usize) -> WorkspaceView {
    WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), bytes)
}

#[test]
fn all_eight_source_spans_and_shifted_broadcast_aliases_stage_before_publication() {
    let k = QLinearMatMulKernel::default();
    for a_signed in [false, true] {
        for b_signed in [false, true] {
            for output_signed in [false, true] {
                let mut data = fixture();
                if a_signed {
                    data[0].dtype = DataType::Int8;
                    data[2].dtype = DataType::Int8;
                }
                if b_signed {
                    data[3].dtype = DataType::Int8;
                    data[5].dtype = DataType::Int8;
                }
                let output_dtype = if output_signed {
                    DataType::Int8
                } else {
                    DataType::Uint8
                };
                data[7].dtype = output_dtype;
                let expected = [4, 5, 10, 11, 6, 7, 12, 13];
                let mut direct = Owned::zeros(output_dtype, &[2, 2, 2]);
                let direct_req = request(&k, &data.each_ref().map(Owned::view), &direct.view_mut());
                if !a_signed && !b_signed {
                    assert_eq!(direct_req.capacity.minimum(), unsigned_direct_bytes());
                }

                for slot in 0..8 {
                    for shift in [-3isize, 0, 3] {
                        let mut backing = [0xa5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5u128; 64];
                        // SAFETY: every u128 bit pattern is valid; the byte view covers
                        // this initialized exclusive Host fixture and ends before launch.
                        let bytes = unsafe {
                            std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>(), 1024)
                        };
                        bytes[128..128 + data[slot].bytes.len()].copy_from_slice(&data[slot].bytes);
                        let before = bytes.to_vec();
                        let mut inputs = data.each_ref().map(Owned::view);
                        inputs[slot].data = DevicePtr(backing.as_ptr().cast());
                        inputs[slot].byte_offset = 128;
                        let start = 128usize.checked_add_signed(shift).unwrap();
                        let mut output = TensorMut::new(
                            DevicePtrMut(backing.as_mut_ptr().cast()),
                            output_dtype,
                            &[2, 2, 2],
                            &[4, 2, 1],
                            DeviceId::cpu(),
                        )
                        .with_byte_offset(start);
                        let overlaps = start < 128 + data[slot].bytes.len() && 128 < start + 8;
                        let req = request(&k, &inputs, &output);
                        assert_eq!(
                            req.capacity.minimum(),
                            direct_req.capacity.minimum() + if overlaps { 8 } else { 0 },
                            "slot={slot}, shift={shift}"
                        );
                        let mut scratch = [u128::MAX; 16];
                        let error = k
                            .execute_in_context(
                                &inputs,
                                std::slice::from_mut(&mut output),
                                onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                    Some(lane(&mut scratch, req.capacity.minimum() as usize - 1)),
                                    None,
                                ),
                            )
                            .unwrap_err();
                        assert!(error.to_string().contains("QLinearMatMul"), "{error}");
                        assert_eq!(
                            scratch,
                            [u128::MAX; 16],
                            "a short loan must not initialize any region"
                        );
                        // SAFETY: the refused call retained no fixture references.
                        assert_eq!(
                            unsafe {
                                std::slice::from_raw_parts(backing.as_ptr().cast::<u8>(), 1024)
                            },
                            before
                        );
                        k.execute_in_context(
                            &inputs,
                            &mut [output],
                            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                Some(lane(&mut scratch, req.capacity.minimum() as usize)),
                                None,
                            ),
                        )
                        .unwrap();
                        // SAFETY: the completed synchronous launch retained no source or
                        // output borrow; inspect the same initialized Host owner.
                        let bytes = unsafe {
                            std::slice::from_raw_parts(backing.as_ptr().cast::<u8>(), 1024)
                        };
                        assert_eq!(
                            &bytes[start..start + 8],
                            expected,
                            "slot={slot}, shift={shift}"
                        );
                        for i in 0..1024 {
                            if !(start..start + 8).contains(&i) {
                                assert_eq!(
                                    bytes[i], before[i],
                                    "slot={slot}, shift={shift}, byte={i}"
                                );
                            }
                        }
                        let used = req.capacity.minimum() as usize;
                        // SAFETY: byte inspection after launch, including the untouched
                        // suffix outside the exact advertised composite layout.
                        let bytes = unsafe {
                            std::slice::from_raw_parts(
                                scratch.as_ptr().cast::<u8>(),
                                std::mem::size_of_val(&scratch),
                            )
                        };
                        assert!(bytes[used..].iter().all(|&b| b == 255));
                    }
                }
            }
        }
    }
}

#[test]
fn full_strided_stage_is_required_before_any_parameter_payload_read() {
    let k = QLinearMatMulKernel::default();
    let data = fixture();
    let mut inputs = data.each_ref().map(Owned::view);
    for (i, input) in inputs.iter_mut().enumerate() {
        input.data = DevicePtr((0x1000 + i * 0x1000) as *const _);
    }
    let mut bytes = [0x73u8; 17];
    let mut output = TensorMut::new(
        DevicePtrMut(bytes.as_mut_ptr().cast()),
        DataType::Uint8,
        &[2, 2, 2],
        &[8, 4, 2],
        DeviceId::cpu(),
    );
    let req = request(&k, &inputs, &output);
    assert_eq!(req.capacity.minimum(), unsigned_direct_bytes() + 8);
    let minimum = req.capacity.minimum() as usize;
    let mut scratch = [u128::MAX; 16];
    for bad in [
        None,
        Some(lane(&mut scratch, minimum - 8)),
        Some(lane(&mut scratch, minimum - 1)),
    ] {
        let error = k
            .execute_in_context(
                &inputs,
                std::slice::from_mut(&mut output),
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(bad, None),
            )
            .unwrap_err();
        assert!(
            error.to_string().contains(&format!("{minimum} bytes")),
            "{error}"
        );
    }
    assert_eq!(bytes, [0x73; 17]);
    assert_eq!(scratch, [u128::MAX; 16]);
}

#[test]
fn reversed_sources_offsets_and_strided_output_publish_only_logical_bytes() {
    let k = QLinearMatMulKernel::default();
    let data = fixture();
    let packed = crate::kernels::testutil::Repacked::new(&data[0], 3);
    let mut inputs = data.each_ref().map(Owned::view);
    inputs[0] = packed.view();
    let mut bytes = [0xa7u8; 19];
    let mut output = TensorMut::new(
        DevicePtrMut(bytes.as_mut_ptr().cast()),
        DataType::Uint8,
        &[2, 2, 2],
        &[-8, 4, 2],
        DeviceId::cpu(),
    )
    .with_byte_offset(9);
    let req = request(&k, &inputs, &output);
    assert_eq!(req.capacity.minimum(), unsigned_direct_bytes() + 12 + 8);
    let mut scratch = [u128::MAX; 16];
    k.execute_in_context(
        &inputs,
        std::slice::from_mut(&mut output),
        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
            Some(lane(&mut scratch, req.capacity.minimum() as usize)),
            None,
        ),
    )
    .unwrap();
    let mut expected = [0xa7u8; 19];
    for (i, value) in [4, 5, 10, 11, 6, 7, 12, 13].into_iter().enumerate() {
        let offset =
            9isize + (i / 4) as isize * -8 + ((i / 2) % 2) as isize * 4 + (i % 2) as isize * 2;
        expected[offset as usize] = value;
    }
    assert_eq!(bytes, expected);
}

#[test]
fn deferred_metadata_resolves_each_direct_alias_and_strided_binding() {
    let k = QLinearMatMulKernel::default();
    let data = fixture();
    let facts = data
        .each_ref()
        .map(|x| TensorMetadata::new(x.dtype, &x.shape, true));
    let cached = k.workspace_requirement(&facts, &[]).unwrap();
    assert!(matches!(
        cached,
        onnx_runtime_ep_api::WorkspacePreparation::Deferred
    ));
    let mut scratch = [u128::MAX; 16];
    for mode in [0, 1, 0, 2, 0, 1] {
        let mut backing = [0xa5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5u128; 64];
        let mut inputs = data.each_ref().map(Owned::view);
        // SAFETY: initialized exclusive Host fixture; the temporary byte borrow
        // ends before any raw tensor view is used by the kernel.
        unsafe {
            std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>().add(128), 6)
                .copy_from_slice(&data[3].bytes);
        }
        if mode == 1 {
            inputs[3].data = DevicePtr(backing.as_ptr().cast());
            inputs[3].byte_offset = 128;
        }
        for (input, fact) in inputs.iter().zip(&facts) {
            assert_eq!((input.dtype, input.shape), (fact.dtype, fact.shape));
        }
        let strides = if mode == 2 { [8, 4, 2] } else { [4, 2, 1] };
        let origin = if mode == 1 { 128 } else { 256 };
        let mut out = TensorMut::new(
            DevicePtrMut(backing.as_mut_ptr().cast()),
            DataType::Uint8,
            &[2, 2, 2],
            &strides,
            DeviceId::cpu(),
        )
        .with_byte_offset(origin);
        let req = k
            .workspace_requirement_for_execution(
                &inputs,
                std::slice::from_ref(&out),
                &facts,
                &[],
                Some(cached),
            )
            .unwrap()
            .require_ready()
            .unwrap();
        assert_eq!(
            req.capacity.minimum(),
            unsigned_direct_bytes() + if mode == 0 { 0 } else { 8 }
        );
        k.execute_in_context(
            &inputs,
            std::slice::from_mut(&mut out),
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                Some(lane(&mut scratch, req.capacity.minimum() as usize)),
                None,
            ),
        )
        .unwrap();
        // SAFETY: the synchronous call retained no input/output references.
        let bytes = unsafe { std::slice::from_raw_parts(backing.as_ptr().cast::<u8>(), 1024) };
        let step = if mode == 2 { 2 } else { 1 };
        for (i, value) in [4, 5, 10, 11, 6, 7, 12, 13].into_iter().enumerate() {
            assert_eq!(
                bytes[origin + i * step],
                value,
                "binding mode {mode}, element {i}"
            );
        }
    }
}

#[test]
fn governed_publication_stage_reuses_one_owner_and_refunds_exact_bytes() {
    use crate::kernels::testutil::RecordingGovernor;
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
    };
    use std::sync::Arc;

    let required = unsigned_direct_bytes() + 8;
    for budget in [required - 8, required] {
        let books = Arc::new(RecordingGovernor::new_host(budget));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = crate::CpuMemoryResources::new(
            books.weight_memory(HolderId::new(13)),
            Default::default(),
        )
        .unwrap()
        .with_cache_retention(crate::CpuCacheRetention::new(false))
        .with_workspace_pool(pool.clone())
        .unwrap();
        let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
        let kernel = provider
            .get_kernel(
                &Node::new(onnx_runtime_ir::NodeId(0), "QLinearMatMul", vec![], vec![]),
                &[],
                10,
            )
            .unwrap();
        let data = fixture();
        let mut backing = [0xa5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5u128; 64];
        let mut identity = None;
        let mut calls = None;
        for iteration in 0..if budget < required { 2 } else { 32 } {
            // SAFETY: exclusive initialized fixture bytes; no kernel borrow is
            // live while the broadcast weight is restored between calls.
            unsafe {
                std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>().add(128), 6)
                    .copy_from_slice(&data[3].bytes);
            }
            let mut inputs = data.each_ref().map(Owned::view);
            let alias = iteration % 2 == 0;
            if alias {
                inputs[3].data = DevicePtr(backing.as_ptr().cast());
                inputs[3].byte_offset = 128;
            }
            let origin = if alias { 128 } else { 256 };
            let strides = if alias { [4, 2, 1] } else { [8, 4, 2] };
            let out = TensorMut::new(
                DevicePtrMut(backing.as_mut_ptr().cast()),
                DataType::Uint8,
                &[2, 2, 2],
                &strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(origin);
            let req = kernel
                .workspace_requirement_for_execution(
                    &inputs,
                    std::slice::from_ref(&out),
                    &[],
                    &[],
                    None,
                )
                .unwrap()
                .require_ready()
                .unwrap();
            assert_eq!(req.capacity.minimum(), required);
            let allocation = provider.allocate_workspace(req.capacity, req.alignment, req.role());
            if budget < required {
                assert!(
                    allocation.is_err(),
                    "the direct-only allowance cannot fund the required full publication stage"
                );
                assert_eq!(books.used(Tier::Host), 0);
                assert_eq!(manager.process_used(Tier::Host), 0);
                continue;
            }
            let mut allocation = allocation.unwrap();
            assert_eq!(allocation.len() as u64, required);
            let owner = allocation.managed_owner().unwrap().identity();
            if let Some(first) = identity {
                assert_eq!(owner, first);
            } else {
                identity = Some(owner);
            }
            let view = WorkspaceView::new(DevicePtrMut(allocation.as_mut_ptr()), allocation.len());
            kernel
                .execute_in_context(
                    &inputs,
                    &mut [out],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(view), None),
                )
                .unwrap();
            provider.deallocate_workspace(allocation).unwrap();
            let now = (books.claims(), books.releases());
            if let Some(first) = calls {
                assert_eq!(now, first);
            } else {
                calls = Some(now);
            }
            assert_eq!(books.used(Tier::Host), required);
            assert_eq!(manager.process_used(Tier::Host), required);
            // SAFETY: the synchronous kernel call retained no fixture borrows.
            let bytes = unsafe { std::slice::from_raw_parts(backing.as_ptr().cast::<u8>(), 1024) };
            let step = if alias { 1 } else { 2 };
            for (i, value) in [4, 5, 10, 11, 6, 7, 12, 13].into_iter().enumerate() {
                assert_eq!(bytes[origin + i * step], value);
            }
        }
        if budget == required {
            assert!(identity.is_some());
            assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
        }
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[test]
fn empty_and_late_quantization_errors_preserve_unpublished_output() {
    let k = QLinearMatMulKernel::default();
    for empty in [false, true] {
        for slot in [4, 6] {
            if empty && slot == 4 {
                continue;
            }
            for invalid in [0., -1., f32::NAN, f32::INFINITY] {
                let mut data = fixture();
                if empty {
                    data[0] = Owned::u8(&[0, 2, 3], &[]);
                }
                if slot == 4 {
                    // The invalid scale belongs to the last column of the last
                    // weight batch; validation must still precede publication.
                    data[3] = Owned::u8(&[2, 3, 2], &[1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1]);
                    data[4] = Owned::f32(&[2, 1, 2], &[1., 1., 1., invalid]);
                    data[5] = Owned::u8(&[2, 1, 2], &[0; 4]);
                } else {
                    data[6] = Owned::f32(&[], &[invalid]);
                }
                let inputs = data.each_ref().map(Owned::view);
                let facts = inputs.map(|x| TensorMetadata::new(x.dtype, x.shape, true));
                let cached = k.workspace_requirement(&facts, &[]).unwrap();
                if empty {
                    assert_eq!(
                        cached,
                        onnx_runtime_ep_api::WorkspacePreparation::Ready(
                            WorkspaceRequirement::NONE
                        )
                    );
                } else {
                    assert!(matches!(
                        cached,
                        onnx_runtime_ep_api::WorkspacePreparation::Deferred
                    ));
                }
                let shape = if empty { [0, 2, 2] } else { [2, 2, 2] };
                let mut bytes = [0x73u8; 17];
                let mut out = TensorMut::new(
                    DevicePtrMut(bytes.as_mut_ptr().cast()),
                    DataType::Uint8,
                    &shape,
                    &[8, 4, 2],
                    DeviceId::cpu(),
                );
                let req = request(&k, &inputs, &out);
                assert_eq!(
                    req.capacity.minimum(),
                    if empty {
                        0
                    } else {
                        unsigned_direct_bytes() + 8
                    }
                );
                let mut scratch = [u128::MAX; 16];
                let workspace = if empty {
                    None
                } else {
                    Some(lane(&mut scratch, req.capacity.minimum() as usize))
                };
                let error = k
                    .execute_in_context(
                        &inputs,
                        std::slice::from_mut(&mut out),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            workspace, None,
                        ),
                    )
                    .unwrap_err();
                assert!(
                    error
                        .to_string()
                        .contains("scales must be finite and positive"),
                    "{error}"
                );
                assert_eq!(bytes, [0x73; 17]);
                assert_eq!(
                    scratch,
                    [u128::MAX; 16],
                    "invalid parameter preflight must not initialize any payload region"
                );
            }
        }
    }
}

#[test]
fn promoted_vector_and_zero_k_results_use_the_live_parameter_lanes() {
    for scale in [
        Owned::f32 as fn(&[usize], &[f32]) -> Owned,
        Owned::f16,
        Owned::bf16,
    ] {
        for (a_shape, a, b_shape, b, y_shape, expected) in [
            (
                vec![3],
                vec![1, 2, 3],
                vec![3],
                vec![4, 5, 6],
                vec![],
                vec![39],
            ),
            (
                vec![2, 3],
                vec![1, 2, 3, 3, 2, 1],
                vec![3],
                vec![4, 5, 6],
                vec![2],
                vec![39, 35],
            ),
            (vec![2, 0], vec![], vec![0], vec![], vec![2], vec![7, 7]),
            (vec![0], vec![], vec![0], vec![], vec![], vec![7]),
        ] {
            let data = [
                Owned::u8(&a_shape, &a),
                scale(&[], &[0.5]),
                Owned::u8(&[], &[0]),
                Owned::u8(&b_shape, &b),
                scale(&[], &[0.25]),
                Owned::u8(&[], &[0]),
                scale(&[], &[0.125]),
                Owned::u8(&[], &[7]),
            ];
            let k = QLinearMatMulKernel {
                scale_support: ScaleSupport::FloatAndHalf,
                ..QLinearMatMulKernel::default()
            };
            let mut out = Owned::zeros(DataType::Uint8, &y_shape);
            k.execute_prepared(&data.each_ref().map(Owned::view), &mut [out.view_mut()])
                .unwrap();
            assert_eq!(
                out.bytes, expected,
                "A={a_shape:?}, B={b_shape:?}, scale={:?}",
                data[1].dtype
            );
        }
    }
}

#[cfg(feature = "mlas")]
#[test]
fn warm_immutable_pack_leaves_the_reserved_strided_b_snapshot_untouched() {
    let mut physical_b = vec![0xa5; 64 * 96 * 2];
    physical_b.iter_mut().step_by(2).for_each(|x| *x = 1);
    let data = [
        Owned::u8(&[3, 64], &[1; 3 * 64]),
        Owned::f32(&[], &[1.]),
        Owned::u8(&[], &[0]),
        Owned::u8(&[64, 192], &physical_b),
        Owned::f32(&[], &[1.]),
        Owned::u8(&[], &[0]),
        Owned::f32(&[], &[1.]),
        Owned::u8(&[], &[0]),
    ];
    let mut inputs = data.each_ref().map(Owned::view);
    inputs[3].shape = &[64, 96];
    inputs[3].strides = &[192, 2];
    let mut k = QLinearMatMulKernel::default();
    k.set_constant_inputs(&[false, false, false, true, false, false, false, false]);
    let mut out = Owned::zeros(DataType::Uint8, &[3, 96]);
    let g = Geometry::new(inputs[0].shape, inputs[3].shape).unwrap();
    let plan =
        workspace::Plan::new(&g, &inputs, &out.view_mut(), ScaleSupport::FloatAndHalf).unwrap();
    let required = plan.requirement().capacity.minimum() as usize;
    let mut scratch = vec![u128::MAX; required.div_ceil(16)];
    let workspace = lane(&mut scratch, required);
    let b_lane = plan.bind(Some(workspace)).unwrap()[3];
    assert_eq!(b_lane.bytes(), 64 * 96);
    k.execute_in_context(
        &inputs,
        &mut [out.view_mut()],
        onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
    )
    .unwrap();
    assert_eq!(out.bytes, vec![64; 3 * 96]);
    let packed = k
        .packed_b
        .state()
        .unwrap()
        .as_ref()
        .and_then(|slot| slot.packed.clone())
        .expect("this fixture must exercise a real retained MLAS pack");
    for _ in 0..8 {
        // SAFETY: layout binding proved this disjoint byte region belongs to
        // scratch; no kernel call or other region borrow is active here.
        unsafe { std::slice::from_raw_parts_mut(b_lane.ptr().0.cast::<u8>(), b_lane.bytes()) }
            .fill(0x6d);
        out.bytes.fill(0xa5);
        k.execute_in_context(
            &inputs,
            &mut [out.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
        )
        .unwrap();
        assert_eq!(out.bytes, vec![64; 3 * 96]);
        assert!(
            unsafe {
                std::slice::from_raw_parts(b_lane.ptr().0.cast::<u8>().cast_const(), b_lane.bytes())
            }
            .iter()
            .all(|&x| x == 0x6d)
        );
        let current = k
            .packed_b
            .state()
            .unwrap()
            .as_ref()
            .and_then(|slot| slot.packed.clone())
            .unwrap();
        assert!(Arc::ptr_eq(&packed, &current));
        assert_eq!(data[3].bytes, physical_b);
    }
}
