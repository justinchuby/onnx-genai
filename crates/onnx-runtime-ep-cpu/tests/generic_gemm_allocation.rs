//! Probe the real Generic MatMul boundary: warmed column-parallel execution
//! must not allocate weight-sized strip copies. Small geometry, row-reference
//! metadata and caller/result output allocations are deliberately outside this
//! claim. The counter includes the dispatching thread and every Rayon worker.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use onnx_runtime_ep_api::{
    DeviceId, DevicePtr, DevicePtrMut, Kernel, KernelFactory, TensorMut, TensorView,
};
use onnx_runtime_ep_cpu::{backend::CpuBackend, kernels::matmul::MatMulFactory};
use onnx_runtime_ir::{DataType, Node, NodeId};

const LARGE_ALLOCATION: usize = 64 * 1024;
static ARMED: AtomicBool = AtomicBool::new(false);
static LARGE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PARTICIPANTS: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    // Constant, drop-free TLS is safe to read inside the allocator: no lazy
    // initialization, destructor registration or recursive allocation.
    static PARTICIPANT: Cell<bool> = const { Cell::new(false) };
}

fn record(bytes: usize) {
    if bytes >= LARGE_ALLOCATION && ARMED.load(Ordering::Relaxed) && PARTICIPANT.with(Cell::get) {
        LARGE_BYTES.fetch_add(bytes, Ordering::Relaxed);
    }
}
struct ProbeAllocator;
// SAFETY: all allocation operations forward to System with unchanged layouts
// and pointers; observation only updates allocation-free TLS/atomic counters.
unsafe impl GlobalAlloc for ProbeAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: ProbeAllocator = ProbeAllocator;

fn observed_bytes(body: impl FnOnce()) -> usize {
    LARGE_BYTES.store(0, Ordering::Relaxed);
    ARMED.store(true, Ordering::SeqCst);
    body();
    ARMED.store(false, Ordering::SeqCst);
    LARGE_BYTES.load(Ordering::Relaxed)
}

#[test]
fn generic_matmul_borrows_weight_columns_without_large_allocations() {
    const TEST: &str = "generic_matmul_borrows_weight_columns_without_large_allocations";
    // Set the backend only on a child process, avoiding environment mutation
    // races with other libtest threads or the application's own default backend.
    if std::env::var_os("NXRT_GENERIC_GEMM_ALLOCATION_CHILD").is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST, "--nocapture"])
            .env("NXRT_GENERIC_GEMM_ALLOCATION_CHILD", "1")
            .env("NXRT_CPU_GEMM_BACKEND", "generic")
            .output()
            .expect("launch the isolated Generic MatMul allocation probe");
        assert!(
            output.status.success(),
            "Generic allocation child failed: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"));
        print!("{}", String::from_utf8_lossy(&output.stdout));
        return;
    }
    assert_eq!(
        CpuBackend::from_env().expect("resolve CPU GEMM backend"),
        CpuBackend::Generic
    );
    PARTICIPANT.with(|flag| flag.set(true));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .start_handler(|_| {
            PARTICIPANT.with(|flag| flag.set(true));
            PARTICIPANTS.fetch_add(1, Ordering::Relaxed);
        })
        .build()
        .unwrap();
    pool.broadcast(|_| assert!(PARTICIPANT.with(Cell::get)));
    assert_eq!(
        PARTICIPANTS.load(Ordering::Relaxed),
        4,
        "all measured workers must be registered"
    );

    let (m, k, n) = (3usize, 1025usize, 257usize);
    let a: Vec<f32> = (0..m * k).map(|i| [1.0, 2.0, -1.0][i / k]).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i % n) % 9) as f32 * 0.25).collect();
    let mut y = vec![0.0f32; m * n];
    let a_shape = [m, k];
    let b_shape = [k, n];
    let y_shape = [m, n];
    let a_strides = [k as i64, 1];
    let b_strides = [n as i64, 1];
    let mut kernel = MatMulFactory::new(
        Default::default(),
        CpuBackend::from_env().expect("resolve CPU GEMM backend"),
    )
    .create(
        &Node::new(NodeId(0), "MatMul", vec![], vec![]),
        &[a_shape.to_vec(), b_shape.to_vec()],
    )
    .unwrap();
    kernel.set_constant_inputs(&[false, true]);
    let mut run = || {
        // Kernel is Send, not Sync: lend it uniquely for this synchronous run
        // rather than sharing a trait object reference across the pool boundary.
        let kernel = &mut kernel;
        let a = &a;
        let b = &b;
        let y = &mut y;
        // The owned vectors outlive each view, and y is exclusively borrowed
        // until this synchronous execution (including every worker) returns.
        pool.install(move || {
            let inputs = [
                TensorView::new(
                    DevicePtr(a.as_ptr().cast()),
                    DataType::Float32,
                    &a_shape,
                    &a_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(b.as_ptr().cast()),
                    DataType::Float32,
                    &b_shape,
                    &b_strides,
                    DeviceId::cpu(),
                ),
            ];
            kernel
                .execute(
                    &inputs,
                    &mut [TensorMut::new(
                        DevicePtrMut(y.as_mut_ptr().cast()),
                        DataType::Float32,
                        &y_shape,
                        &b_strides,
                        DeviceId::cpu(),
                    )],
                )
                .unwrap()
        });
    };
    let weight_bytes = b.len() * std::mem::size_of::<f32>();
    assert!(
        weight_bytes / 4 > LARGE_ALLOCATION,
        "old per-worker B strips must exceed the probe threshold"
    );
    let control = observed_bytes(|| {
        pool.install(|| {
            std::hint::black_box(vec![0u8; weight_bytes]);
        })
    });
    assert!(
        control >= weight_bytes,
        "the armed allocator must observe a deliberate weight-sized worker allocation"
    );
    let cold = observed_bytes(&mut run);
    assert_eq!(
        cold, 0,
        "Generic column GEMM allocated {cold} large bytes on the first call; borrowing must not hide a retained weight copy"
    );
    for _ in 0..4 {
        run();
    }
    let measured = observed_bytes(|| {
        for _ in 0..4 {
            run();
        }
    });
    assert_eq!(
        measured, 0,
        "Generic column GEMM allocated {measured} large bytes; borrow B and output rows instead of copying matrix strips"
    );
    println!(
        "registered_workers=4 threshold={LARGE_ALLOCATION} positive_control_bytes={control} cold_large_bytes={cold} measured_large_bytes={measured}"
    );
    for row in 0..m {
        for col in 0..n {
            // The original accumulator starts at +0, including a negative
            // row multiplied by an all-zero weight column.
            let expected = 0.0 + k as f32 * [1.0, 2.0, -1.0][row] * (col % 9) as f32 * 0.25;
            assert_eq!(y[row * n + col].to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn gemm_uses_admitted_result_staging_without_tensor_sized_allocations() {
    const TEST: &str = "gemm_uses_admitted_result_staging_without_tensor_sized_allocations";
    if std::env::var_os("NXRT_GEMM_RESULT_ALLOCATION_CHILD").is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST, "--nocapture"])
            .env("NXRT_GEMM_RESULT_ALLOCATION_CHILD", "1")
            .env("NXRT_CPU_GEMM_BACKEND", "generic")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains(&format!("test {TEST} ... ok")));
        return;
    }
    use onnx_runtime_ep_api::{KernelFactory, OutputMetadata, TensorMetadata, WorkspaceView};
    use onnx_runtime_ep_cpu::kernels::gemm::GemmFactory;
    use onnx_runtime_ir::{Attribute, Node, NodeId};
    let (m, k, n) = (128usize, 3usize, 129usize);
    let shape_a = [m, k];
    let shape_b = [k, n];
    let shape_y = [m, n];
    let strides_a = [k as i64, 1];
    let strides_b = [n as i64, 1];
    let strides_y = [n as i64, 1];
    let mut output = vec![123f32; m * n];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .start_handler(|_| PARTICIPANT.with(|v| v.set(true)))
        .build()
        .unwrap();
    pool.install(|| {
        let positive = observed_bytes(|| {
            std::hint::black_box(vec![0u8; m * n * 4]);
        });
        assert!(
            positive >= m * n * 4,
            "allocator positive control must observe a tensor-sized allocation"
        );
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let a32 = vec![0.5f32; m * k];
            let b32 = vec![0.25f32; k * n];
            let a16 = vec![
                if dtype == DataType::Float16 {
                    half::f16::from_f32(0.5).to_bits()
                } else {
                    half::bf16::from_f32(0.5).to_bits()
                };
                m * k
            ];
            let b16 = vec![
                if dtype == DataType::Float16 {
                    half::f16::from_f32(0.25).to_bits()
                } else {
                    half::bf16::from_f32(0.25).to_bits()
                };
                k * n
            ];
            let a = if dtype == DataType::Float32 {
                a32.as_ptr().cast()
            } else {
                a16.as_ptr().cast()
            };
            let b = if dtype == DataType::Float32 {
                b32.as_ptr().cast()
            } else {
                b16.as_ptr().cast()
            };
            let views = [
                TensorView::new(DevicePtr(a), dtype, &shape_a, &strides_a, DeviceId::cpu()),
                TensorView::new(DevicePtr(b), dtype, &shape_b, &strides_b, DeviceId::cpu()),
            ];
            let metadata = [
                TensorMetadata::new(dtype, &shape_a, true),
                TensorMetadata::new(dtype, &shape_b, true),
            ];
            let mut node = Node::new(NodeId(0), "Gemm", vec![], vec![]);
            node.attributes.insert("beta".into(), Attribute::Float(0.));
            let kernel = GemmFactory::new(
                Default::default(),
                CpuBackend::from_env().expect("resolve CPU GEMM backend"),
            )
            .create(&node, &[shape_a.to_vec(), shape_b.to_vec()])
            .unwrap();
            let facts = [OutputMetadata::tensor(DataType::Float32, &shape_y)];
            let request = kernel
                .workspace_requirement_for_execution(&views, &[], &metadata, &facts, None)
                .unwrap()
                .require_ready()
                .unwrap();
            assert!(request.capacity.minimum() >= (m * n * 4) as u64);
            let mut backing = vec![0u128; (request.capacity.preferred() as usize).div_ceil(16)];
            let loan = WorkspaceView::new(
                DevicePtrMut(backing.as_mut_ptr().cast()),
                request.capacity.preferred() as usize,
            );
            for _ in 0..3 {
                output.fill(123.);
                let mut out = TensorMut::new(
                    DevicePtrMut(output.as_mut_ptr().cast()),
                    DataType::Float32,
                    &shape_y,
                    &strides_y,
                    DeviceId::cpu(),
                );
                let count = observed_bytes(|| {
                    kernel
                        .execute_in_context(
                            &views,
                            std::slice::from_mut(&mut out),
                            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                Some(loan),
                                None,
                            ),
                        )
                        .unwrap()
                });
                assert_eq!(
                    count, 0,
                    "{dtype:?} must not allocate another tensor-sized result"
                );
                assert!(output.iter().all(|&v| v.to_bits() == 0.375f32.to_bits()));
            }
        }
    });
}

#[test]
fn projection_results_use_the_complete_loan_for_strided_publication() {
    const TEST: &str = "projection_results_use_the_complete_loan_for_strided_publication";
    if std::env::var_os("NXRT_PROJECTION_RESULT_ALLOCATION_CHILD").is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST, "--nocapture"])
            .env("NXRT_PROJECTION_RESULT_ALLOCATION_CHILD", "1")
            .env("NXRT_CPU_GEMM_BACKEND", "generic")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains(&format!("test {TEST} ... ok")));
        return;
    }
    use onnx_runtime_ep_api::{OutputMetadata, TensorMetadata, WorkspaceView};
    use onnx_runtime_ep_cpu::kernels::{
        fused_gemm::FusedGemmKernel, fused_matmul_bias::FusedMatMulBiasKernel,
    };
    let (m, k, n) = (128usize, 3usize, 129usize);
    let a_shape = [m, k];
    let b_shape = [k, n];
    let y_shape = [m, n];
    let bias_shape = [n];
    let a_strides = [k as i64, 1];
    let b_strides = [n as i64, 1];
    let y_strides = [(n + 1) as i64, 1];
    let bias_strides = [1];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .start_handler(|_| PARTICIPANT.with(|v| v.set(true)))
        .build()
        .unwrap();
    pool.install(|| {
        assert!(
            observed_bytes(|| {
                std::hint::black_box(vec![0u8; m * n * 4]);
            }) >= m * n * 4,
            "result-sized positive control"
        );
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let a32 = vec![0.5f32; m * k];
            let b32 = vec![0.25f32; k * n];
            let bias = vec![0.125f32; n];
            let encode = |x| {
                if dtype == DataType::Float16 {
                    half::f16::from_f32(x).to_bits()
                } else {
                    half::bf16::from_f32(x).to_bits()
                }
            };
            let a16 = vec![encode(0.5); m * k];
            let b16 = vec![encode(0.25); k * n];
            let a = if dtype == DataType::Float32 {
                a32.as_ptr().cast()
            } else {
                a16.as_ptr().cast()
            };
            let b = if dtype == DataType::Float32 {
                b32.as_ptr().cast()
            } else {
                b16.as_ptr().cast()
            };
            for kind in 0..3 {
                let kernel: Box<dyn Kernel> = match kind {
                    0 => MatMulFactory::new(
                        Default::default(),
                        CpuBackend::from_env().expect("resolve CPU GEMM backend"),
                    )
                    .create(
                        &Node::new(NodeId(0), "MatMul", vec![], vec![]),
                        &[a_shape.to_vec(), b_shape.to_vec()],
                    )
                    .unwrap(),
                    1 => Box::new(FusedMatMulBiasKernel::new(
                        Default::default(),
                        CpuBackend::from_env().expect("resolve CPU GEMM backend"),
                    )),
                    _ => Box::new(FusedGemmKernel::new(
                        Default::default(),
                        CpuBackend::from_env().expect("resolve CPU GEMM backend"),
                    )),
                };
                let mut inputs = vec![
                    TensorView::new(DevicePtr(a), dtype, &a_shape, &a_strides, DeviceId::cpu()),
                    TensorView::new(DevicePtr(b), dtype, &b_shape, &b_strides, DeviceId::cpu()),
                ];
                if kind != 0 {
                    inputs.push(TensorView::new(
                        DevicePtr(bias.as_ptr().cast()),
                        DataType::Float32,
                        &bias_shape,
                        &bias_strides,
                        DeviceId::cpu(),
                    ));
                }
                let metadata: Vec<_> = inputs
                    .iter()
                    .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
                    .collect();
                let mut output = vec![123f32; m * (n + 1)];
                let req = kernel
                    .workspace_requirement_for_execution(
                        &inputs,
                        &[TensorMut::new(
                            DevicePtrMut(output.as_mut_ptr().cast()),
                            DataType::Float32,
                            &y_shape,
                            &y_strides,
                            DeviceId::cpu(),
                        )],
                        &metadata,
                        &[OutputMetadata::tensor(DataType::Float32, &y_shape)],
                        None,
                    )
                    .unwrap()
                    .require_ready()
                    .unwrap();
                assert!(req.capacity.minimum() >= (m * n * 4) as u64);
                let mut backing = vec![0u128; (req.capacity.preferred() as usize).div_ceil(16)];
                let loan = WorkspaceView::new(
                    DevicePtrMut(backing.as_mut_ptr().cast()),
                    req.capacity.preferred() as usize,
                );
                for _ in 0..3 {
                    output.fill(123.);
                    let mut out = TensorMut::new(
                        DevicePtrMut(output.as_mut_ptr().cast()),
                        DataType::Float32,
                        &y_shape,
                        &y_strides,
                        DeviceId::cpu(),
                    );
                    let bytes = observed_bytes(|| {
                        kernel
                            .execute_in_context(
                                &inputs,
                                std::slice::from_mut(&mut out),
                                onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                    Some(loan),
                                    None,
                                ),
                            )
                            .unwrap()
                    });
                    assert_eq!(
                        bytes, 0,
                        "kind={kind} dtype={dtype:?}: no additional result-sized Rust allocation"
                    );
                    let expected: f32 = if kind == 0 { 0.375 } else { 0.5 };
                    for row in output.chunks_exact(n + 1) {
                        assert!(row[..n].iter().all(|v| v.to_bits() == expected.to_bits()));
                        assert_eq!(row[n], 123.);
                    }
                }
            }
        }
    });
}

#[test]
fn attention_scores_and_results_use_the_admitted_loan_without_large_rust_allocations() {
    const TEST: &str =
        "attention_scores_and_results_use_the_admitted_loan_without_large_rust_allocations";
    if std::env::var_os("NXRT_ATTENTION_RESULT_ALLOCATION_CHILD").is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST, "--nocapture"])
            .env("NXRT_ATTENTION_RESULT_ALLOCATION_CHILD", "1")
            .env("NXRT_CPU_GEMM_BACKEND", "generic")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains(&format!("test {TEST} ... ok")));
        return;
    }
    use onnx_runtime_ep_api::{KernelFactory, TensorMetadata, WorkspaceView};
    use onnx_runtime_ep_cpu::kernels::fused_attention::FusedAttentionFactory;
    use onnx_runtime_ir::{Attribute, Node, NodeId};
    let (sq, sk, d, dv) = (128usize, 129usize, 3usize, 129usize);
    let q = vec![0.5f32; sq * d];
    let k = vec![0.25f32; sk * d];
    let v = vec![0.25f32; sk * dv];
    let mut output = vec![123f32; sq * (dv + 1)];
    let q_shape = [sq, d];
    let k_shape = [sk, d];
    let v_shape = [sk, dv];
    let out_shape = [sq, dv];
    let q_stride = [d as i64, 1];
    let k_stride = q_stride;
    let v_stride = [dv as i64, 1];
    let out_stride = [(dv + 1) as i64, 1];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .start_handler(|_| PARTICIPANT.with(|v| v.set(true)))
        .build()
        .unwrap();
    pool.install(|| {
        let inputs = [
            TensorView::new(
                DevicePtr(q.as_ptr().cast()),
                DataType::Float32,
                &q_shape,
                &q_stride,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(k.as_ptr().cast()),
                DataType::Float32,
                &k_shape,
                &k_stride,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(v.as_ptr().cast()),
                DataType::Float32,
                &v_shape,
                &v_stride,
                DeviceId::cpu(),
            ),
        ];
        let metadata: Vec<_> = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
            .collect();
        let mut node = Node::new(NodeId(0), "FusedAttention", vec![], vec![]);
        node.attributes
            .insert("scale".into(), Attribute::Float(0.5));
        let kernel =
            FusedAttentionFactory::new(CpuBackend::from_env().expect("resolve CPU GEMM backend"))
                .create(&node, &[])
                .unwrap();
        let req = kernel
            .workspace_requirement_for_execution(
                &inputs,
                &[TensorMut::new(
                    DevicePtrMut(output.as_mut_ptr().cast()),
                    DataType::Float32,
                    &out_shape,
                    &out_stride,
                    DeviceId::cpu(),
                )],
                &metadata,
                &[],
                None,
            )
            .unwrap()
            .require_ready()
            .unwrap();
        assert!(req.capacity.minimum() >= ((sq * sk + sq * dv) * 4) as u64);
        let mut backing = vec![0u128; (req.capacity.preferred() as usize).div_ceil(16)];
        let loan = WorkspaceView::new(
            DevicePtrMut(backing.as_mut_ptr().cast()),
            req.capacity.preferred() as usize,
        );
        assert!(
            observed_bytes(|| {
                std::hint::black_box(vec![0u8; sq * sk * 4]);
            }) >= sq * sk * 4,
            "score-sized positive control"
        );
        for _ in 0..3 {
            output.fill(123.);
            let mut out = TensorMut::new(
                DevicePtrMut(output.as_mut_ptr().cast()),
                DataType::Float32,
                &out_shape,
                &out_stride,
                DeviceId::cpu(),
            );
            let bytes = observed_bytes(|| {
                kernel
                    .execute_in_context(
                        &inputs,
                        std::slice::from_mut(&mut out),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(loan),
                            None,
                        ),
                    )
                    .unwrap()
            });
            assert_eq!(
                bytes, 0,
                "scores and final result must not allocate separate score/result-sized Rust buffers"
            );
            for row in output.chunks_exact(dv + 1) {
                assert!(row[..dv].iter().all(|&v| (v - 0.25).abs() < 1e-5));
                assert_eq!(row[dv], 123.);
            }
        }
    });
}
