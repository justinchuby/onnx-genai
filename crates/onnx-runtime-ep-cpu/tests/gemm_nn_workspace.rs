//! Count only original NN packed-A/B-sized owners, not total allocations or
//! latency. Explicit offers exercise both low-capacity and preferred execution.
#[path = "support/allocation_observer.rs"]
mod allocation_observer;
use allocation_observer::watched;
use onnx_runtime_ep_api::{
    DevicePtr, DevicePtrMut, ExecutionProvider, TensorMut, TensorView, WorkspaceView,
};
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{DataType, DeviceId, Node, NodeId};
use std::hint::black_box;

#[test]
fn gemm_nn_tiers_have_no_original_packing_owners() {
    owner_case("Gemm", "gemm_nn_tiers_have_no_original_packing_owners");
}
#[test]
fn matmul_nn_tiers_have_no_original_packing_owners() {
    owner_case("MatMul", "matmul_nn_tiers_have_no_original_packing_owners");
}
fn owner_case(op: &str, name: &str) {
    if std::env::var_os("NXRT_GEMM_NN_OWNER_CHILD").is_none() {
        let mut backends = vec!["generic"];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if onnx_runtime_ep_cpu::backend::has_simd_x86() {
            backends.push("simd");
        }
        for backend in backends.drain(..) {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture"])
                .env("NXRT_GEMM_NN_OWNER_CHILD", "1")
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
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let (m, k, n) = (65usize, 257usize, 65usize);
            let a = vec![1f32; m * k];
            let b = vec![1f32; k * n];
            let mut y = vec![91f32; m * n];
            let sa = [m, k];
            let sb = [k, n];
            let sy = [m, n];
            let ta = [k as i64, 1];
            let tb = [n as i64, 1];
            let inputs = [
                TensorView::new(
                    DevicePtr(a.as_ptr().cast()),
                    DataType::Float32,
                    &sa,
                    &ta,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(b.as_ptr().cast()),
                    DataType::Float32,
                    &sb,
                    &tb,
                    DeviceId::cpu(),
                ),
            ];
            let output = |p: *mut f32| {
                TensorMut::new(
                    DevicePtrMut(p.cast()),
                    DataType::Float32,
                    &sy,
                    &tb,
                    DeviceId::cpu(),
                )
            };
            let provider = CpuExecutionProvider::new().unwrap();
            let kernel = provider
                .get_kernel(&Node::new(NodeId(0), op, vec![], vec![]), &[], 13)
                .unwrap();
            let metadata =
                inputs.map(|v| onnx_runtime_ep_api::TensorMetadata::new(v.dtype, v.shape, true));
            let req = kernel
                .workspace_requirement_for_execution(
                    &inputs,
                    &[output(y.as_mut_ptr())],
                    &metadata,
                    &[],
                    None,
                )
                .unwrap()
                .require_ready()
                .unwrap();
            // Gemm stages its complete result until all sources have been
            // consumed; MatMul can write this disjoint output directly.
            let minimum = if op == "Gemm" {
                m * n * size_of::<f32>()
            } else {
                0
            };
            assert_eq!(req.capacity.minimum(), minimum as u64);
            assert!(req.capacity.preferred() >= req.capacity.minimum());
            if minimum != 0 {
                let error = kernel
                    .execute_in_context(
                        &inputs,
                        &mut [output(y.as_mut_ptr())],
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
                    )
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains(&format!("{minimum} bytes"))
                        && error.contains("prepare and pass"),
                    "{error}"
                );
                assert!(y.iter().all(|&v| v == 91.));
            }
            let mut scratch = vec![0u128; (req.capacity.preferred() as usize).div_ceil(16)];
            let sizes = [m.div_ceil(6) * k * 6 * 4, 256 * 16 * 4];
            let (_, positive) = watched(sizes, || {
                black_box(vec![0u8; black_box(sizes[0])]);
                black_box(vec![0u8; black_box(sizes[1])]);
            });
            assert_eq!(positive, [1, 1]);
            for offered in [minimum, req.capacity.preferred() as usize, minimum] {
                let view = (offered != 0).then(|| {
                    WorkspaceView::new(DevicePtrMut(scratch.as_mut_ptr().cast()), offered)
                });
                kernel
                    .execute_in_context(
                        &inputs,
                        &mut [output(y.as_mut_ptr())],
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(view, None),
                    )
                    .unwrap();
                for _ in 0..3 {
                    y.fill(91.);
                    let (result, counts) = watched(sizes, || {
                        kernel.execute_in_context(
                            &inputs,
                            &mut [output(y.as_mut_ptr())],
                            onnx_runtime_ep_api::resources::KernelExecutionContext::new(view, None),
                        )
                    });
                    result.unwrap();
                    assert_eq!(counts, [0, 0]);
                    assert!(y.iter().all(|&v| v == 257.));
                }
            }
        });
}
