use super::*;
use crate::dispatch_ledger::{self, Isa, KernelFamily};
use crate::kernels::testutil::Owned;

#[test]
fn nn_capacity_tiers_keep_transposes_epilogue_and_same_origin_reuse() {
    const CHILD: &str = "NXRT_GEMM_NN_CAPACITY_CHILD";
    const NAME: &str = "kernels::gemm::dense_workspace_tests::nn_capacity_tiers_keep_transposes_epilogue_and_same_origin_reuse";
    if std::env::var_os(CHILD).is_none() {
        let mut backends = vec!["generic"];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if crate::backend::has_simd_x86() {
            backends.push("simd");
        }
        for backend in backends.drain(..) {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .env("NXRT_CPU_GEMM_BACKEND", backend)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success(),
                "{backend}: {stdout}\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                stdout.contains("test result: ok. 1 passed; 0 failed;"),
                "{stdout}"
            );
            println!("validated {backend} capacity tier: {stdout}");
        }
        return;
    }
    dispatch_ledger::enable();
    for workers in [1, 4] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                run_case();
            });
    }
    dispatch_ledger::disable();
}

fn run_case() {
    let (m, k, n) = (3usize, 257usize, 33usize);
    let kernel = GemmKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        alpha: 0.5,
        beta: -0.25,
        trans_a: true,
        trans_b: true,
        nd: false,
        prepack: MatMulPrepack::default(),
    };
    let mut a = Owned::f32(&[k, m], &vec![1.; k * m]);
    let b_values: Vec<f32> = (0..n * k).map(|i| (i % 11) as f32 / 16. - 0.25).collect();
    let b = Owned::f32(&[n, k], &b_values);
    let bias_values: Vec<f32> = (0..n).map(|i| i as f32 / 8.).collect();
    let bias = Owned::f32(&[n], &bias_values);
    let metadata = [
        TensorMetadata::new(a.dtype, &a.shape, true),
        TensorMetadata::new(b.dtype, &b.shape, true),
    ];
    let req = kernel
        .workspace_requirement_for_execution(&[a.view(), b.view()], &[], &metadata, &[], None)
        .unwrap()
        .require_ready()
        .unwrap();
    let minimum = req.capacity.minimum() as usize;
    let preferred = req.capacity.preferred() as usize;
    assert_eq!(
        minimum,
        (m * k + n * k + m * n) * 4,
        "the two transpose regions and complete result form the exact minimum"
    );
    if preferred > minimum {
        // Descriptor-only SIMD cases: real A/B and the minimum fit, while
        // packed-A padding or its sum with A transpose capacity cannot fit.
        for k in [
            (isize::MAX as usize / 16) & !15,
            (isize::MAX as usize / 28) & !15,
        ] {
            let sa = [k, 2];
            let sb = [1, k];
            let ta = [2i64, 1];
            let tb = [k as i64, 1];
            let origin = onnx_runtime_ep_api::DevicePtr(std::ptr::dangling::<u128>().cast());
            let views = [
                TensorView::new(
                    origin,
                    DataType::Float32,
                    &sa,
                    &ta,
                    onnx_runtime_ep_api::DeviceId::cpu(),
                ),
                TensorView::new(
                    origin,
                    DataType::Float32,
                    &sb,
                    &tb,
                    onnx_runtime_ep_api::DeviceId::cpu(),
                ),
            ];
            let metadata = [
                TensorMetadata::new(DataType::Float32, &sa, true),
                TensorMetadata::new(DataType::Float32, &sb, true),
            ];
            let plan = kernel.layout_plan(&metadata, Some(&views)).unwrap();
            assert!(plan.dense.is_none());
            assert_eq!(
                plan.requirement().capacity.minimum(),
                ((k * 2 + 2) * 4) as u64
            );
            assert_eq!(
                plan.requirement().capacity.minimum(),
                plan.requirement().capacity.preferred()
            );
        }
    }
    let mut backing = vec![0u128; preferred.div_ceil(16) + 1];
    let origin = backing.as_mut_ptr();
    for (round, available) in [minimum - 1, minimum, preferred, minimum + 4, minimum]
        .into_iter()
        .enumerate()
    {
        let a_values: Vec<f32> = (0..m * k)
            .map(|i| ((i + round) % 13) as f32 / 8. - 0.5)
            .collect();
        a = Owned::f32(&[k, m], &a_values);
        let mut output = Owned::f32(&[m, n], &vec![91.; m * n]);
        unsafe {
            std::ptr::write_bytes(backing.as_mut_ptr(), 0xab, backing.len());
        }
        assert_eq!(origin, backing.as_mut_ptr());
        dispatch_ledger::reset();
        let offer = WorkspaceView::new(onnx_runtime_ep_api::DevicePtrMut(origin.cast()), available);
        let result = kernel.execute_in_context(
            &[a.view(), b.view(), bias.view()],
            &mut [output.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(offer), None),
        );
        let bytes = unsafe { std::slice::from_raw_parts(origin.cast::<u8>(), backing.len() * 16) };
        if available < minimum {
            assert!(result.unwrap_err().to_string().contains("workspace"));
            assert_eq!(output.to_f32(), vec![91.; m * n]);
            assert!(bytes.iter().all(|&v| v == 0xab));
            assert!(dispatch_ledger::snapshot().is_empty());
            continue;
        }
        result.unwrap();
        let actual = output.to_f32();
        for row in 0..m {
            for col in 0..n {
                let dot: f64 = (0..k)
                    .map(|p| a_values[p * m + row] as f64 * b_values[col * k + p] as f64)
                    .sum();
                let expected = (0.5 * dot - 0.25 * bias_values[col] as f64) as f32;
                assert!(
                    (actual[row * n + col] - expected).abs() <= 2e-4,
                    "{row},{col}: {} != {expected}",
                    actual[row * n + col]
                );
            }
        }
        assert!(bytes[available..].iter().all(|&v| v == 0xab));
        let funded = preferred > minimum && available >= preferred;
        if funded {
            assert!(bytes[minimum..preferred].iter().any(|&v| v != 0xab));
        } else {
            assert!(bytes[minimum..].iter().all(|&v| v == 0xab));
        }
        let seen = dispatch_ledger::snapshot();
        let gemm: Vec<_> = seen
            .iter()
            .filter(|o| o.family == KernelFamily::MatMulF32)
            .collect();
        assert_eq!(gemm.len(), 1, "{seen:?}");
        assert_eq!(gemm[0].isa, if funded { Isa::Avx2Fma } else { Isa::Scalar });
    }
    // The owned result must also preserve input/output aliasing through the
    // transpose and epilogue phases; publish only after all input reads finish.
    a = Owned::f32(&[k, m], &vec![1.; k * m]);
    let out_shape = [m, n];
    let out_strides = [n as i64, 1];
    let alias = TensorMut::new(
        onnx_runtime_ep_api::DevicePtrMut(a.view().data.0.cast_mut()),
        DataType::Float32,
        &out_shape,
        &out_strides,
        onnx_runtime_ep_api::DeviceId::cpu(),
    );
    let offer = WorkspaceView::new(onnx_runtime_ep_api::DevicePtrMut(origin.cast()), preferred);
    kernel
        .execute_in_context(
            &[a.view(), b.view(), bias.view()],
            &mut [alias],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(offer), None),
        )
        .unwrap();
    let actual = a.to_f32();
    for row in 0..m {
        for col in 0..n {
            let expected = b_values[col * k..(col + 1) * k].iter().sum::<f32>() * 0.5
                - bias_values[col] * 0.25;
            assert!((actual[row * n + col] - expected).abs() <= 2e-4);
        }
    }
}
