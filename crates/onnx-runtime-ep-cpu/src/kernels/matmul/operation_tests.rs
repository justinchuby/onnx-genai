use super::*;
use crate::kernels::{
    einsum::EinsumFactory, fused_attention::FusedAttentionFactory, fused_gemm::FusedGemmKernel,
    fused_matmul_bias::FusedMatMulBiasKernel, testutil::Owned,
};
use onnx_runtime_ep_api::{DevicePtrMut, KernelFactory, TensorMetadata, WorkspaceView};
use onnx_runtime_ir::{Attribute, NodeId};

#[test]
fn shared_operation_tiers_preserve_batches_fusions_and_accumulators() {
    const CHILD: &str = "NXRT_SHARED_OPERATION_CHILD";
    const NAME: &str = "kernels::matmul::operation_tests::shared_operation_tiers_preserve_batches_fusions_and_accumulators";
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
            println!("{backend}: {stdout}");
        }
        return;
    }
    crate::dispatch_ledger::enable();
    for workers in [1, 4] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(run_cases);
    }
    crate::dispatch_ledger::disable();
}

fn tiers(
    kernel: &dyn Kernel,
    inputs: &[TensorView],
    shape: &[usize],
    dtype: DataType,
    expected: f32,
    requires_minimum: bool,
) {
    let metadata: Vec<_> = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
        .collect();
    let mut output = Owned::zeros(dtype, shape);
    let cached = kernel.workspace_requirement(&metadata, &[]).unwrap();
    let req = kernel
        .workspace_requirement_for_execution(
            inputs,
            &[output.view_mut()],
            &metadata,
            &[],
            Some(cached),
        )
        .unwrap()
        .require_ready()
        .unwrap();
    let minimum = req.capacity.minimum() as usize;
    let preferred = req.capacity.preferred() as usize;
    let mut backing = vec![0u128; preferred.div_ceil(16) + 2];
    let origin = backing.as_mut_ptr();
    let mut offers = vec![
        minimum,
        preferred,
        minimum + (preferred - minimum) / 2,
        minimum,
    ];
    if minimum > 0 && requires_minimum {
        offers.insert(0, minimum - 1);
    }
    for bytes in offers {
        backing.fill(u128::MAX);
        output = Owned::zeros(dtype, shape);
        let view = WorkspaceView::new(DevicePtrMut(origin.cast()), bytes);
        crate::dispatch_ledger::reset();
        let result = kernel.execute_in_context(
            inputs,
            &mut [output.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(view), None),
        );
        assert_eq!(origin, backing.as_mut_ptr());
        if bytes < minimum {
            assert!(result.unwrap_err().to_string().contains("workspace"));
            assert!(output.to_f32().iter().all(|&x| x == 0.));
        } else {
            result.unwrap();
            let seen = crate::dispatch_ledger::snapshot();
            let gemm: Vec<_> = seen
                .iter()
                .filter(|o| o.family == crate::dispatch_ledger::KernelFamily::MatMulF32)
                .collect();
            assert!(!gemm.is_empty(), "{seen:?}");
            let funded = preferred > minimum && bytes >= preferred;
            let isa = if funded {
                crate::dispatch_ledger::Isa::Avx2Fma
            } else {
                crate::dispatch_ledger::Isa::Scalar
            };
            assert!(
                gemm.iter().all(|o| o.isa == isa),
                "{seen:?}, offer {bytes}/{preferred}"
            );
            let values = match dtype {
                DataType::Float16 => output.to_f16_as_f32(),
                _ => output.to_f32(),
            };
            assert!(
                values.iter().all(|&v| (v - expected).abs() < 1e-4),
                "{values:?}, expected {expected}, offer {bytes}/{preferred}"
            );
        }
        // SAFETY: read-only byte observation of the complete fixture backing.
        let storage =
            unsafe { std::slice::from_raw_parts(origin.cast::<u8>(), backing.len() * 16) };
        assert!(
            storage[bytes..].iter().all(|&v| v == 0xff),
            "write beyond offered workspace"
        );
        if bytes >= minimum && bytes < preferred {
            assert!(
                storage[minimum..].iter().all(|&v| v == 0xff),
                "unfunded packing must not touch the optional phase"
            );
        }
    }
}

fn run_cases() {
    let a = Owned::f32(&[2, 1, 3, 17], &[1.; 102]);
    let b = Owned::f32(&[1, 4, 17, 9], &[1.; 612]);
    let bias = Owned::f32(&[9], &[2.; 9]);
    let matmul = MatMulKernel::new(
        Default::default(),
        None,
        crate::backend::CpuBackend::from_env().unwrap(),
    );
    for dtype in [DataType::Float32, DataType::Float16] {
        tiers(
            &matmul,
            &[a.view(), b.view()],
            &[2, 4, 3, 9],
            dtype,
            17.,
            true,
        );
        tiers(
            &FusedMatMulBiasKernel::new(
                Default::default(),
                crate::backend::CpuBackend::from_env().unwrap(),
            ),
            &[a.view(), b.view(), bias.view()],
            &[2, 4, 3, 9],
            dtype,
            19.,
            true,
        );
        tiers(
            &FusedGemmKernel::new(
                Default::default(),
                crate::backend::CpuBackend::from_env().unwrap(),
            ),
            &[a.view(), b.view(), bias.view()],
            &[2, 4, 3, 9],
            dtype,
            19.,
            true,
        );
    }
    let a = Owned::f32(&[3, 17], &[1.; 51]);
    let b = Owned::f32(&[17, 9], &[1.; 153]);
    for equation in ["ik,kj->ij", "ik,kj->ji"] {
        let mut node = Node::new(NodeId(0), "Einsum", vec![], vec![]);
        node.attributes.insert(
            "equation".into(),
            Attribute::String(equation.as_bytes().to_vec()),
        );
        let kernel = EinsumFactory::new(
            Default::default(),
            crate::backend::CpuBackend::from_env().unwrap(),
        )
        .create(&node, &[vec![3, 17], vec![17, 9]])
        .unwrap();
        let shape = if equation.ends_with("ji") {
            [9, 3]
        } else {
            [3, 9]
        };
        tiers(
            &*kernel,
            &[a.view(), b.view()],
            &shape,
            DataType::Float32,
            17.,
            false,
        );
    }
    // Reversing two right-free axes cannot collapse to one output matrix.
    let mut node = Node::new(NodeId(0), "Einsum", vec![], vec![]);
    node.attributes.insert(
        "equation".into(),
        Attribute::String(b"abxy,xycd->dcab".to_vec()),
    );
    let kernel = EinsumFactory::new(
        Default::default(),
        crate::backend::CpuBackend::from_env().unwrap(),
    )
    .create(&node, &[vec![3, 1, 3, 17], vec![3, 17, 3, 3]])
    .unwrap();
    let left = Owned::f32(&[3, 1, 3, 17], &[1.; 153]);
    let right = Owned::f32(&[3, 17, 3, 3], &[1.; 459]);
    tiers(
        &*kernel,
        &[left.view(), right.view()],
        &[3, 3, 3, 1],
        DataType::Float32,
        51.,
        true,
    );
    // Reversing K and V widths makes each attention stage dominate packing in
    // turn; both phases still share one joined operation lane.
    for (k, sk, dv) in [(257, 9, 3), (3, 9, 257)] {
        let q = Owned::f32(&[2, 3, k], &vec![1.; 6 * k]);
        let kt = Owned::f32(&[1, k, sk], &vec![1.; k * sk]);
        let values: Vec<_> = (0..2 * sk * dv).map(|i| (i / dv % sk + 1) as f32).collect();
        let v = Owned::f32(&[2, sk, dv], &values);
        let mut node = Node::new(NodeId(0), "FusedAttention", vec![], vec![]);
        node.attributes
            .insert("scale".into(), Attribute::Float(0.5));
        node.attributes
            .insert("k_transposed".into(), Attribute::Int(1));
        let kernel = FusedAttentionFactory::new(crate::backend::CpuBackend::from_env().unwrap())
            .create(&node, &[])
            .unwrap();
        tiers(
            &*kernel,
            &[q.view(), kt.view(), v.view()],
            &[2, 3, dv],
            DataType::Float32,
            5.,
            true,
        );
    } // QK keeps its required half tile while PV consumes mixed/f32 arithmetic
    // in the same phase only after all half readers and writers have retired.
    let q = Owned::bf16(&[2, 3, 17], &[1.; 102]);
    let kt = Owned::bf16(&[1, 17, 9], &[1.; 153]);
    let values: Vec<_> = (0..54).map(|i| (i / 3 % 9 + 1) as f32).collect();
    let v = Owned::bf16(&[2, 9, 3], &values);
    let mut node = Node::new(NodeId(0), "FusedAttention", vec![], vec![]);
    node.attributes
        .insert("scale".into(), Attribute::Float(0.5));
    node.attributes
        .insert("k_transposed".into(), Attribute::Int(1));
    let kernel = FusedAttentionFactory::new(crate::backend::CpuBackend::from_env().unwrap())
        .create(&node, &[])
        .unwrap();
    tiers(
        &*kernel,
        &[q.view(), kt.view(), v.view()],
        &[2, 3, 3],
        DataType::Float32,
        5.,
        true,
    );
}
