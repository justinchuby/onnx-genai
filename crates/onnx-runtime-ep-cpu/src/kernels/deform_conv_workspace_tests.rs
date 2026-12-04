use super::*;
use crate::kernels::testutil::Owned;
use onnx_runtime_ep_api::{DevicePtrMut, TensorMetadata, WorkspaceView};
use onnx_runtime_ir::{Attribute, NodeId, ValueId};

fn kernel(group: i64, offset_group: i64) -> DeformConv {
    let mut n = Node::new(
        NodeId(0),
        OP,
        (0..5).map(|i| Some(ValueId(i))).collect(),
        vec![ValueId(5)],
    );
    n.attributes.insert("group".into(), Attribute::Int(group));
    n.attributes
        .insert("offset_group".into(), Attribute::Int(offset_group));
    DeformConv {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        attrs: Attributes::parse(&n).unwrap(),
        version: 22,
    }
}
#[test]
fn full_and_tail_tiles_keep_group_stencils_masks_and_dirty_minimum_reuse() {
    const CHILD: &str = "NXRT_DEFORM_LANE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let name = concat!(
            module_path!(),
            "::full_and_tail_tiles_keep_group_stencils_masks_and_dirty_minimum_reuse"
        )
        .split_once("::")
        .unwrap()
        .1;
        let mut backends = vec!["generic"];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if crate::backend::has_simd_x86() {
            backends.push("simd")
        }
        for backend in backends.drain(..) {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .env("NXRT_CPU_GEMM_BACKEND", backend)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(String::from_utf8_lossy(&out.stdout).contains("1 passed; 0 failed;"));
        }
        return;
    }
    for width in [3, 128, 131, 257] {
        let kernel = kernel(2, 3);
        let shapes = [
            vec![2, 6, 1, width],
            vec![4, 3, 1, 1],
            vec![2, 6, 1, width],
            vec![4],
            vec![2, 3, 1, width],
        ];
        let meta: Vec<_> = shapes
            .iter()
            .map(|s| TensorMetadata::new(DataType::Float32, s, true))
            .collect();
        let req = kernel
            .workspace_requirement(&meta, &[])
            .unwrap()
            .require_ready()
            .unwrap();
        let minimum = req.capacity.minimum() as usize;
        let preferred = req.capacity.preferred() as usize;
        assert!(minimum > 0);
        let mut backing = vec![u128::MAX; (preferred + 128).div_ceil(16)];
        let origin = backing.as_mut_ptr().cast::<u8>();
        for (iteration, available) in [
            minimum - 1,
            minimum,
            preferred,
            preferred.saturating_sub(1),
            minimum,
        ]
        .into_iter()
        .enumerate()
        {
            backing.fill(u128::MAX);
            let data: Vec<_> = (0..2 * 6 * width)
                .map(|i| ((i + iteration) % 13) as f32 * 0.25)
                .collect();
            let x = Owned::f32(&shapes[0], &data);
            let w = Owned::f32(&shapes[1], &[0.5; 12]);
            let offset = Owned::f32(&shapes[2], &vec![0.; 2 * 6 * width]);
            let b = Owned::f32(&shapes[3], &[-1., 0., 1., 2.]);
            let mask_data: Vec<_> = (0..2 * 3 * width)
                .map(|i| if i % 2 == 0 { 0.5 } else { 1. })
                .collect();
            let mask = Owned::f32(&shapes[4], &mask_data);
            let mut y = Owned::f32(&[2, 4, 1, width], &vec![-99.; 2 * 4 * width]);
            let result = kernel.execute_in_context(
                &[x.view(), w.view(), offset.view(), b.view(), mask.view()],
                &mut [y.view_mut()],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                    Some(WorkspaceView::new(DevicePtrMut(origin.cast()), available)),
                    None,
                ),
            );
            if available < minimum {
                assert!(result.is_err());
                assert!(y.to_f32().iter().all(|&v| v == -99.));
                assert!(backing.iter().all(|&v| v == u128::MAX));
            } else {
                result.unwrap();
                let mut expected = vec![];
                for batch in 0..2 {
                    for oc in 0..4 {
                        for p in 0..width {
                            let group = oc / 2;
                            let sum: f32 = (group * 3..group * 3 + 3)
                                .map(|c| {
                                    data[(batch * 6 + c) * width + p]
                                        * mask_data[(batch * 3 + c / 2) * width + p]
                                        * 0.5
                                })
                                .sum();
                            expected.push(sum + [-1., 0., 1., 2.][oc]);
                        }
                    }
                }
                assert_eq!(y.to_f32(), expected);
            }
            let bytes = unsafe { std::slice::from_raw_parts(origin, backing.len() * 16) };
            assert!(bytes[available..].iter().all(|&v| v == 255));
            if available >= minimum && available < preferred {
                assert!(bytes[minimum..].iter().all(|&v| v == 255));
            }
        }
    }
}

#[test]
fn f64_fractional_offsets_keep_precision_and_nonfinite_offsets_zero_sample() {
    let kernel = kernel(1, 1);
    let x = Owned::f64(
        &[1, 1, 4],
        &[
            1.000000000001,
            3.000000000001,
            5.000000000001,
            7.000000000001,
        ],
    );
    let w = Owned::f64(&[2, 1, 1], &[2., -1.]);
    let offset = Owned::f64(&[1, 1, 4], &[0.5, f64::NAN, f64::INFINITY, -0.5]);
    let mut y = Owned::f64(&[1, 2, 4], &[0.; 8]);
    let meta = [
        TensorMetadata::new(DataType::Float64, &[1, 1, 4], true),
        TensorMetadata::new(DataType::Float64, &[2, 1, 1], true),
        TensorMetadata::new(DataType::Float64, &[1, 1, 4], true),
    ];
    let req = kernel
        .workspace_requirement(&meta, &[])
        .unwrap()
        .require_ready()
        .unwrap();
    assert_eq!(req.capacity.minimum(), req.capacity.preferred());
    let mut bytes = vec![0u128; (req.capacity.minimum() as usize).div_ceil(16)];
    kernel
        .execute_in_context(
            &[x.view(), w.view(), offset.view()],
            &mut [y.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                Some(WorkspaceView::new(
                    DevicePtrMut(bytes.as_mut_ptr().cast()),
                    bytes.len() * 16,
                )),
                None,
            ),
        )
        .unwrap();
    let actual: Vec<_> = y
        .bytes
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let expected = [
        4.000000000002,
        0.,
        0.,
        12.000000000002,
        -2.000000000001,
        0.,
        0.,
        -6.000000000001,
    ];
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1e-13, "{actual:?}");
    }
}

#[test]
fn output_aliases_every_input_only_after_all_sampling_and_bias_reads() {
    let kernel = kernel(1, 1);
    let shape = [1, 1, 2];
    let strides = [2, 2, 1];
    let meta = [
        TensorMetadata::new(DataType::Float32, &shape, true),
        TensorMetadata::new(DataType::Float32, &[1, 1, 1], true),
        TensorMetadata::new(DataType::Float32, &shape, true),
        TensorMetadata::new(DataType::Float32, &[1], true),
        TensorMetadata::new(DataType::Float32, &shape, true),
    ];
    let req = kernel
        .workspace_requirement(&meta, &[])
        .unwrap()
        .require_ready()
        .unwrap();
    for target in 0..5 {
        // W/B have a padded physical owner so Y can alias two values while
        // their logical input spans still contain exactly one value.
        let x = Owned::f32(&shape, &[1., 2.]);
        let w = Owned::f32(&[1, 1, 1], &[2., -99.]);
        let offsets = Owned::f32(&shape, &[0., 0.]);
        let b = Owned::f32(&[1], &[1., -99.]);
        let mask = Owned::f32(&shape, &[2., 2.]);
        let inputs = [x.view(), w.view(), offsets.view(), b.view(), mask.view()];
        let mut out = TensorMut::new(
            DevicePtrMut(inputs[target].data.0.cast_mut()),
            DataType::Float32,
            &shape,
            &strides,
            onnx_runtime_ep_api::DeviceId::cpu(),
        );
        let mut bytes = vec![u128::MAX; (req.capacity.preferred() as usize).div_ceil(16)];
        kernel
            .execute_in_context(
                &inputs,
                std::slice::from_mut(&mut out),
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                    Some(WorkspaceView::new(
                        DevicePtrMut(bytes.as_mut_ptr().cast()),
                        bytes.len() * 16,
                    )),
                    None,
                ),
            )
            .unwrap();
        assert_eq!(
            crate::dtype::to_dense::<f32>(&TensorView::new(
                inputs[target].data,
                DataType::Float32,
                &shape,
                &strides,
                inputs[target].device
            ))
            .unwrap(),
            [5., 9.]
        );
    }
}

#[test]
fn zero_contraction_retains_bias_and_empty_output_needs_no_lane() {
    let kernel = kernel(1, 1);
    let x = Owned::f32(&[1, 0, 3], &[]);
    let w = Owned::f32(&[2, 0, 1], &[]);
    let offset = Owned::f32(&[1, 1, 3], &[0.; 3]);
    let bias = Owned::f32(&[2], &[-2., 3.]);
    let inputs = [x.view(), w.view(), offset.view(), bias.view()];
    let meta: Vec<_> = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
        .collect();
    let req = kernel
        .workspace_requirement(&meta, &[])
        .unwrap()
        .require_ready()
        .unwrap();
    let mut bytes = vec![u128::MAX; (req.capacity.minimum() as usize).div_ceil(16)];
    let mut y = Owned::zeros_f32(&[1, 2, 3]);
    kernel
        .execute_in_context(
            &inputs,
            &mut [y.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                Some(WorkspaceView::new(
                    DevicePtrMut(bytes.as_mut_ptr().cast()),
                    bytes.len() * 16,
                )),
                None,
            ),
        )
        .unwrap();
    assert_eq!(y.to_f32(), [-2., -2., -2., 3., 3., 3.]);
    let x = Owned::f32(&[0, 1, 3], &[]);
    let w = Owned::f32(&[1, 1, 1], &[2.]);
    let offset = Owned::f32(&[0, 1, 3], &[]);
    let inputs = [x.view(), w.view(), offset.view()];
    let meta: Vec<_> = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
        .collect();
    assert!(
        kernel
            .workspace_requirement(&meta, &[])
            .unwrap()
            .require_ready()
            .unwrap()
            .capacity
            .is_empty()
    );
    let mut y = Owned::zeros_f32(&[0, 1, 3]);
    kernel.execute(&inputs, &mut [y.view_mut()]).unwrap();
}

#[test]
fn f64_full_and_tail_panels_use_the_actual_n_stride() {
    let kernel = kernel(1, 1);
    for width in [131, 259] {
        let data: Vec<_> = (0..width).map(|i| i as f64 + 1. + 1e-12).collect();
        let mut shifts = vec![0.25; width];
        shifts[width - 1] = -0.25;
        let x = Owned::f64(&[1, 1, width], &data);
        let w = Owned::f64(&[2, 1, 1], &[1., -2.]);
        let offset = Owned::f64(&[1, 1, width], &shifts);
        let inputs = [x.view(), w.view(), offset.view()];
        let meta: Vec<_> = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
            .collect();
        let req = kernel
            .workspace_requirement(&meta, &[])
            .unwrap()
            .require_ready()
            .unwrap();
        let mut bytes = vec![u128::MAX; (req.capacity.minimum() as usize).div_ceil(16)];
        let mut y = Owned::f64(&[1, 2, width], &vec![0.; 2 * width]);
        kernel
            .execute_in_context(
                &inputs,
                &mut [y.view_mut()],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                    Some(WorkspaceView::new(
                        DevicePtrMut(bytes.as_mut_ptr().cast()),
                        bytes.len() * 16,
                    )),
                    None,
                ),
            )
            .unwrap();
        let actual = y.to_f64();
        for row in 0..2 {
            for p in 0..width {
                let expected = (p as f64 + 1. + shifts[p] + 1e-12) * [1., -2.][row];
                assert!(
                    (actual[row * width + p] - expected).abs() < 1e-12,
                    "width={width}, row={row}, p={p}: {} != {expected}",
                    actual[row * width + p]
                );
            }
        }
    }
}

#[test]
fn half_storage_uses_the_f32_lane_and_narrows_only_at_publication() {
    let kernel = kernel(1, 1);
    for bf16 in [false, true] {
        let make = |shape: &[usize], values: &[f32]| {
            if bf16 {
                Owned::bf16(shape, values)
            } else {
                Owned::f16(shape, values)
            }
        };
        let x = make(&[1, 1, 2], &[1., 2.]);
        let w = make(&[2, 1, 1], &[2., -1.]);
        let offset = make(&[1, 1, 2], &[0.; 2]);
        let inputs = [x.view(), w.view(), offset.view()];
        let meta: Vec<_> = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
            .collect();
        let req = kernel
            .workspace_requirement(&meta, &[])
            .unwrap()
            .require_ready()
            .unwrap();
        let mut bytes = vec![u128::MAX; (req.capacity.preferred() as usize).div_ceil(16)];
        let mut y = make(&[1, 2, 2], &[0.; 4]);
        kernel
            .execute_in_context(
                &inputs,
                &mut [y.view_mut()],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                    Some(WorkspaceView::new(
                        DevicePtrMut(bytes.as_mut_ptr().cast()),
                        bytes.len() * 16,
                    )),
                    None,
                ),
            )
            .unwrap();
        let actual = if bf16 {
            y.to_bf16_as_f32()
        } else {
            y.to_f16_as_f32()
        };
        assert_eq!(actual, [2., 4., -1., -2.]);
    }
}
