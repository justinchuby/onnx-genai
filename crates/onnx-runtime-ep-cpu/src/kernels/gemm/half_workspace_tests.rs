use super::*;
use crate::kernels::testutil::Owned;

fn kernel() -> GemmKernel {
    GemmKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        alpha: 1.0,
        beta: 0.0,
        trans_a: true,
        trans_b: false,
        nd: false,
        prepack: MatMulPrepack::default(),
    }
}
#[test]
fn half_panels_require_the_complete_operation_loan_before_publication() {
    let k = kernel();
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let make = |shape: &[usize], values: &[f32]| {
            if dtype == DataType::Float16 {
                Owned::f16(shape, values)
            } else {
                Owned::bf16(shape, values)
            }
        };
        let a = make(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
        let b = make(&[3, 2], &[1., 0., 0., 1., 1., 1.]);
        let inputs = [a.view(), b.view()];
        let metadata = [
            TensorMetadata::new(dtype, &a.shape, true),
            TensorMetadata::new(dtype, &b.shape, true),
        ];
        assert!(matches!(
            k.workspace_requirement(&metadata, &[]).unwrap(),
            onnx_runtime_ep_api::WorkspacePreparation::Deferred
        ));
        let req = k
            .workspace_requirement_for_execution(&inputs, &[], &metadata, &[], None)
            .unwrap()
            .require_ready()
            .unwrap();
        assert_eq!((req.capacity.minimum(), req.alignment), (64, 4));
        let mut out = Owned::f32(&[2, 2], &[73.; 4]);
        let mut storage = [std::mem::MaybeUninit::<f32>::uninit(); 16];
        let short = WorkspaceView::new(
            onnx_runtime_ep_api::DevicePtrMut(storage.as_mut_ptr().cast()),
            63,
        );
        for loan in [None, Some(short)] {
            let error = k
                .execute_in_context(
                    &inputs,
                    &mut [out.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(loan, None),
                )
                .unwrap_err()
                .to_string();
            assert!(error.contains("workspace needs 64 bytes"), "{error}");
            assert_eq!(out.to_f32(), [73.; 4]);
        }
        let region = WorkspaceView::new(
            onnx_runtime_ep_api::DevicePtrMut(storage.as_mut_ptr().cast()),
            64,
        );
        k.execute_in_context(
            &inputs,
            &mut [out.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(region), None),
        )
        .unwrap();
        assert_eq!(out.to_f32(), [6., 8., 8., 10.]);
        // Reuse the dirty lane with new source values, not a memoized payload.
        let a = make(&[3, 2], &[2., 4., 6., 8., 10., 12.]);
        out = Owned::f32(&[2, 2], &[f32::NAN; 4]);
        k.execute_in_context(
            &[a.view(), b.view()],
            &mut [out.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(region), None),
        )
        .unwrap();
        assert_eq!(out.to_f32(), [12., 16., 16., 20.]);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn proved_decode_route_has_no_blocked_panel_region() {
    let k = GemmKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        trans_a: false,
        ..kernel()
    };
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let make = |shape: &[usize], values: &[f32]| {
            if dtype == DataType::Float16 {
                Owned::f16(shape, values)
            } else {
                Owned::bf16(shape, values)
            }
        };
        let format = if dtype == DataType::Float16 {
            HalfFormat::F16
        } else {
            HalfFormat::Bf16
        };
        if !half_gemv::simd_available(format) {
            eprintln!("SKIPPED: {format:?} SIMD decode unavailable");
            continue;
        }
        let _scope = matmul::HalfDecodeGemvScope::new(true);
        let a = make(&[1, 3], &[1., 2., 3.]);
        let b = make(&[3, 2], &[1., 0., 0., 1., 1., 1.]);
        let inputs = [a.view(), b.view()];
        let metadata = [
            TensorMetadata::new(dtype, &a.shape, true),
            TensorMetadata::new(dtype, &b.shape, true),
        ];
        let p = k.layout_plan(&metadata, Some(&inputs)).unwrap();
        assert!(matches!(p.half, HalfExecution::Decode(_)));
        assert_eq!(p.layout.bytes(), 8);
        let mut out = Owned::zeros_f32(&[1, 2]);
        k.execute_prepared(&inputs, &mut [out.view_mut()]).unwrap();
        assert_eq!(out.to_f32(), [4., 5.]);
    }
}
#[test]
fn nd_transposed_half_batches_reuse_one_ragged_panel_lane() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let k = GemmKernel {
                backend: crate::backend::CpuBackend::from_env().unwrap(),
                nd: true,
                ..kernel()
            };
            let (m, depth, n) = (65usize, 129usize, 65usize);
            let mut backing = vec![std::mem::MaybeUninit::<f32>::uninit(); 65536 / 4 + 3 * m * n];
            let lane = WorkspaceView::new(
                onnx_runtime_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
                backing.len() * 4,
            );
            for dtype in [DataType::Float16, DataType::BFloat16] {
                for batches in [2usize, 3] {
                    let a_shape = [batches, depth, m];
                    let b_shape = [depth, n];
                    let y_shape = [batches, m, n];
                    let a_values: Vec<_> = (0..batches * depth * m)
                        .map(|index| {
                            let batch = index / (depth * m);
                            let row = index % m;
                            ((batch + 1) * (row % 5 + 1)) as f32
                        })
                        .collect();
                    let b_values: Vec<_> = (0..depth * n)
                        .map(|index| ((index % n) % 7 + 1) as f32 * 0.125)
                        .collect();
                    let make = |shape: &[usize], values: &[f32]| {
                        if dtype == DataType::Float16 {
                            Owned::f16(shape, values)
                        } else {
                            Owned::bf16(shape, values)
                        }
                    };
                    let a = make(&a_shape, &a_values);
                    let b = make(&b_shape, &b_values);
                    let inputs = [a.view(), b.view()];
                    let metadata = [
                        TensorMetadata::new(dtype, &a.shape, true),
                        TensorMetadata::new(dtype, &b.shape, true),
                    ];
                    let req = k
                        .workspace_requirement_for_execution(&inputs, &[], &metadata, &[], None)
                        .unwrap()
                        .require_ready()
                        .unwrap();
                    assert_eq!(
                        req.capacity.minimum(),
                        (65536 + batches * m * n * 4) as u64,
                        "sequential batches share one lane rather than summing panel capacity"
                    );
                    let mut out = make(&y_shape, &vec![f32::NAN; batches * m * n]);
                    k.execute_in_context(
                        &inputs,
                        &mut [out.view_mut()],
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(lane),
                            None,
                        ),
                    )
                    .unwrap();
                    let values = if dtype == DataType::Float16 {
                        out.to_f16_as_f32()
                    } else {
                        out.to_bf16_as_f32()
                    };
                    for batch in 0..batches {
                        for row in 0..m {
                            for col in 0..n {
                                let expected = (depth * (batch + 1) * (row % 5 + 1) * (col % 7 + 1))
                                    as f32
                                    * 0.125;
                                let expected = if dtype == DataType::Float16 {
                                    half::f16::from_f32(expected).to_f32()
                                } else {
                                    half::bf16::from_f32(expected).to_f32()
                                };
                                assert_eq!(
                                    values[(batch * m + row) * n + col].to_bits(),
                                    expected.to_bits(),
                                    "{dtype:?} batch={batch} row={row} col={col}"
                                );
                            }
                        }
                    }
                }
            }
        });
}
