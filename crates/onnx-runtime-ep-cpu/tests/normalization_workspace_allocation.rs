//! Real allocator evidence that normalization snapshots reuse admitted storage.
use onnx_runtime_ep_api::{
    DevicePtr, DevicePtrMut, KernelFactory, OutputMetadata, TensorMetadata, TensorMut, TensorView,
    WorkspaceView,
};
use onnx_runtime_ep_cpu::{
    dtype::{FloatElem, NumericElem, to_dense},
    kernels::lp_normalization::LpNormalizationFactory,
};
use onnx_runtime_ir::{Attribute, DeviceId, Node, NodeId};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
thread_local! {
    // Constant, drop-free TLS cannot initialize/destruct or allocate recursively
    // inside the allocator. Other libtest threads are deliberately unobserved.
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static TARGET_BYTES: Cell<usize> = const { Cell::new(0) };
    static MATCHES: Cell<usize> = const { Cell::new(0) };
    static CALLS: Cell<usize> = const { Cell::new(0) };
}
struct CountingAllocator;
fn record(bytes: usize) {
    if ARMED.with(Cell::get) {
        CALLS.with(|count| count.set(count.get() + 1));
        if bytes >= TARGET_BYTES.with(Cell::get) {
            MATCHES.with(|count| count.set(count.get() + 1));
        }
    }
}
// SAFETY: operations forward the original layout/pointers unchanged to System;
// observation only accesses constant, allocation-free, drop-free thread locals.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        unsafe { System.realloc(ptr, layout, size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn observed(bytes: usize, body: impl FnOnce()) -> (usize, usize) {
    struct Disarm;
    impl Drop for Disarm {
        fn drop(&mut self) {
            ARMED.with(|flag| flag.set(false));
        }
    }
    CALLS.with(|count| count.set(0));
    MATCHES.with(|count| count.set(0));
    TARGET_BYTES.with(|target| target.set(bytes));
    ARMED.with(|flag| flag.set(true));
    let guard = Disarm;
    body();
    drop(guard);
    (CALLS.with(Cell::get), MATCHES.with(Cell::get))
}

#[test]
fn lpnorm_snapshot_has_no_matrix_sized_heap_allocation_and_keeps_one_lane() {
    fn check<T: NumericElem + FloatElem + Default>() {
        let shape = [16, 16];
        let strides = [16, 1];
        let source = (0..256)
            .map(|i| T::from_f32_scalar((i % 17) as f32 - 7.25))
            .collect::<Vec<_>>();
        let mut output = vec![T::default(); 256];
        let bytes = 256 * size_of::<T>();
        let x = TensorView::new(
            DevicePtr(source.as_ptr().cast()),
            <T as NumericElem>::DTYPE,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let y = TensorMut::new(
            DevicePtrMut(output.as_mut_ptr().cast()),
            <T as NumericElem>::DTYPE,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let control = observed(bytes, || {
            drop(std::hint::black_box(to_dense::<T>(&x).unwrap()))
        });
        assert!(
            control.1 > 0,
            "counter must observe the former allocating materialization: {control:?}"
        );
        let mut node = Node::new(NodeId(0), "LpNormalization", vec![], vec![]);
        node.attributes.insert("axis".into(), Attribute::Int(1));
        node.attributes.insert("p".into(), Attribute::Int(2));
        let kernel = LpNormalizationFactory.create(&node, &[]).unwrap();
        let requirement = kernel
            .workspace_requirement(
                &[TensorMetadata::new(x.dtype, x.shape, true)],
                &[OutputMetadata::from_view(&y)],
            )
            .unwrap()
            .require_ready()
            .unwrap();
        assert_eq!(requirement.capacity.minimum(), bytes as u64);
        let mut backing = vec![0u128; bytes.div_ceil(16)];
        let workspace = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), bytes);
        let mut outputs = [y];
        kernel
            .execute_in_context(
                &[x],
                &mut outputs,
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
            )
            .unwrap();
        let count = observed(bytes, || {
            for _ in 0..32 {
                kernel
                    .execute_in_context(
                        std::hint::black_box(&[x]),
                        std::hint::black_box(&mut outputs),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(workspace),
                            None,
                        ),
                    )
                    .unwrap();
            }
        });
        assert_eq!(
            count.1, 0,
            "the admitted snapshot must replace every matrix-sized input allocation: {count:?}"
        );
        for row in output.chunks_exact(16) {
            let sum = row
                .iter()
                .map(|v| {
                    let v = v.to_f32();
                    v * v
                })
                .sum::<f32>();
            assert!((sum - 1.).abs() < 0.01);
        }
    }
    check::<f32>();
    check::<f64>();
    check::<half::f16>();
    check::<half::bf16>();
}

#[cfg(feature = "ops-cnn")]
#[test]
fn mvn_direct_and_snapshot_routes_avoid_matrix_sized_heap_allocations() {
    use onnx_runtime_ep_cpu::kernels::mean_variance_normalization::MeanVarianceNormalizationFactory;
    fn check<T: NumericElem + FloatElem + Default>() {
        let shape = [16, 16];
        let strides = [16, 1];
        let source = (0..256)
            .map(|i| T::from_f32_scalar((i % 17) as f32 - 7.25))
            .collect::<Vec<_>>();
        let mut output = vec![T::default(); 512];
        let bytes = 256 * size_of::<T>();
        let x = TensorView::new(
            DevicePtr(source.as_ptr().cast()),
            <T as NumericElem>::DTYPE,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut node = Node::new(NodeId(0), "MeanVarianceNormalization", vec![], vec![]);
        node.attributes
            .insert("axes".into(), Attribute::Ints(vec![1]));
        node.attributes
            .insert("epsilon".into(), Attribute::Float(0.125));
        let k = MeanVarianceNormalizationFactory.create(&node, &[]).unwrap();
        let mut scratch = vec![0u128; bytes.div_ceil(16)];
        let ws = WorkspaceView::new(DevicePtrMut(scratch.as_mut_ptr().cast()), bytes);
        let control = observed(bytes, || {
            drop(std::hint::black_box(to_dense::<T>(&x).unwrap()))
        });
        assert!(
            control.1 > 0,
            "allocating-copy positive control must be observed: {control:?}"
        );
        for strided in [false, true] {
            let strides = if strided { [32, 2] } else { [16, 1] };
            let mut y = TensorMut::new(
                DevicePtrMut(output.as_mut_ptr().cast()),
                <T as NumericElem>::DTYPE,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let request = k
                .workspace_requirement_for_execution(
                    &[x],
                    std::slice::from_ref(&y),
                    &[TensorMetadata::new(x.dtype, x.shape, true)],
                    &[OutputMetadata::from_view(&y)],
                    None,
                )
                .unwrap()
                .require_ready()
                .unwrap();
            assert_eq!(
                request.capacity.minimum(),
                if strided { bytes as u64 } else { 0 }
            );
            let workspace = if strided { Some(ws) } else { None };
            k.execute_in_context(
                &[x],
                std::slice::from_mut(&mut y),
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(workspace, None),
            )
            .unwrap();
            let counts = observed(bytes, || {
                for _ in 0..32 {
                    k.execute_in_context(
                        std::hint::black_box(&[x]),
                        std::slice::from_mut(&mut y),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            workspace, None,
                        ),
                    )
                    .unwrap();
                }
            });
            assert_eq!(
                counts.1, 0,
                "serial MVN route strided={strided}: {counts:?}"
            );
            for row in 0..16 {
                let sum = (0..16)
                    .map(|column| {
                        output[(row * 16 + column) * if strided { 2 } else { 1 }].to_f32()
                    })
                    .sum::<f32>();
                assert!(sum.abs() < 0.05);
            }
        }
    }
    check::<f32>();
    check::<f64>();
    check::<half::f16>();
    check::<half::bf16>();
}

#[test]
fn softmax_and_logsoftmax_widening_reuse_one_lane_without_matrix_sized_allocations() {
    use onnx_runtime_ep_cpu::kernels::log_softmax::{LogSoftmaxFactory, LogSoftmaxLegacyFactory};
    use onnx_runtime_ep_cpu::kernels::softmax::{SoftmaxFactory, SoftmaxLegacyFactory};
    fn check<T: NumericElem + FloatElem + Default>(logarithmic: bool) {
        let shape = [4, 8, 8];
        let sentinel = T::from_f32_scalar(123.);
        for strided in [false, true] {
            let step = if strided { 2 } else { 1 };
            let strides = [64 * step as i64, 8 * step as i64, step as i64];
            let mut source = vec![sentinel; 256 * step];
            let values = (0..256)
                .map(|i| T::from_f32_scalar((i % 23) as f32 * 0.25 - 3.))
                .collect::<Vec<_>>();
            for (i, &v) in values.iter().enumerate() {
                source[i * step] = v;
            }
            let x = TensorView::new(
                DevicePtr(source.as_ptr().cast()),
                <T as NumericElem>::DTYPE,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let threshold = 256 * size_of::<T>().min(size_of::<f32>());
            let control = observed(threshold, || {
                drop(std::hint::black_box(to_dense::<T>(&x).unwrap()))
            });
            assert!(control.1 > 0, "allocating snapshot control: {control:?}");
            for legacy in [false, true] {
                for axis in 0..3 {
                    let op = if logarithmic { "LogSoftmax" } else { "Softmax" };
                    let mut node = Node::new(NodeId(0), op, vec![], vec![]);
                    node.attributes
                        .insert("axis".into(), Attribute::Int(axis as i64));
                    let factory: &dyn KernelFactory = match (logarithmic, legacy) {
                        (true, true) => &LogSoftmaxLegacyFactory,
                        (true, false) => &LogSoftmaxFactory,
                        (false, true) => &SoftmaxLegacyFactory,
                        (false, false) => &SoftmaxFactory,
                    };
                    let k = factory.create(&node, &[]).unwrap();
                    let mut output = vec![sentinel; 512];
                    let out_strides = [128, 16, 2];
                    let mut y = TensorMut::new(
                        DevicePtrMut(output.as_mut_ptr().cast()),
                        <T as NumericElem>::DTYPE,
                        &shape,
                        &out_strides,
                        DeviceId::cpu(),
                    );
                    let request = k
                        .workspace_requirement_for_execution(
                            &[x],
                            std::slice::from_ref(&y),
                            &[TensorMetadata::new(x.dtype, x.shape, true)],
                            &[OutputMetadata::from_view(&y)],
                            None,
                        )
                        .unwrap()
                        .require_ready()
                        .unwrap();
                    assert_eq!(
                        request.capacity.minimum(),
                        1024,
                        "one f32 lane, independent of dtype"
                    );
                    let mut backing = vec![0u128; 64];
                    let ws = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), 1024);
                    k.execute_in_context(
                        &[x],
                        std::slice::from_mut(&mut y),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(ws), None),
                    )
                    .unwrap();
                    let counts = observed(threshold, || {
                        for _ in 0..32 {
                            k.execute_in_context(
                                std::hint::black_box(&[x]),
                                std::slice::from_mut(&mut y),
                                onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                    Some(ws),
                                    None,
                                ),
                            )
                            .unwrap();
                        }
                    });
                    assert_eq!(
                        counts.1, 0,
                        "dtype={:?} strided={strided} legacy={legacy} axis={axis}: {counts:?}",
                        x.dtype
                    );
                    // Immutable coordinate oracle: reduction groups derive from
                    // coordinates rather than the kernel's outer/inner indexing.
                    let coords = |n: usize| [n / 64, (n / 8) % 8, n % 8];
                    for flat in 0..256 {
                        let same_group = |other: usize| {
                            (0..3).all(|d| {
                                d == axis
                                    || (legacy && d > axis)
                                    || coords(flat)[d] == coords(other)[d]
                            })
                        };
                        let mut max = f32::NEG_INFINITY;
                        for j in (0..256).filter(|&j| same_group(j)) {
                            max = max.max(values[j].to_f32());
                        }
                        let mut sum = 0f64;
                        for j in (0..256).filter(|&j| same_group(j)) {
                            sum += f64::from(values[j].to_f32() - max).exp();
                        }
                        let expected = if logarithmic {
                            (f64::from(values[flat].to_f32() - max) - sum.ln()) as f32
                        } else {
                            (f64::from(values[flat].to_f32() - max).exp() / sum) as f32
                        };
                        let local_ulp = |v: f32, mantissa_bits: i32| -> f32 {
                            let mag = v.abs();
                            if mag == 0.0 {
                                return 0.0;
                            }
                            let exp = ((mag.to_bits() >> 23) & 0xff) as i32 - 127;
                            f32::from_bits(((exp - mantissa_bits + 127).clamp(1, 254) as u32) << 23)
                        };
                        // Triangle inequality: |round_T(expected + eps) - expected| <= 0.5 * ulp_T + |eps|.
                        let tolerance = match x.dtype {
                            onnx_runtime_ir::DataType::Float16 => {
                                0.5 * local_ulp(expected, 10) + 3e-6
                            }
                            onnx_runtime_ir::DataType::BFloat16 => {
                                0.5 * local_ulp(expected, 7) + 3e-6
                            }
                            _ => 3e-6,
                        };
                        let got = output[2 * flat].to_f32();
                        assert!(
                            (got - expected).abs() <= tolerance,
                            "logarithmic={logarithmic} dtype={:?} strided={strided} legacy={legacy} axis={axis} flat={flat}: got {got} vs expected {expected} (tol={tolerance})",
                            x.dtype
                        );
                        assert_eq!(
                            output[2 * flat + 1].to_f32().to_bits(),
                            sentinel.to_f32().to_bits()
                        );
                    }
                }
            }
        }
    }
    for logarithmic in [false, true] {
        check::<f32>(logarithmic);
        check::<f64>(logarithmic);
        check::<half::f16>(logarithmic);
        check::<half::bf16>(logarithmic);
    }
}

#[test]
fn softmax_direct_float32_output_uses_admitted_sources_without_payload_allocations() {
    use onnx_runtime_ep_cpu::kernels::softmax::SoftmaxFactory;
    use onnx_runtime_ir::DataType;
    fn check<T: NumericElem + FloatElem + Default>() {
        let shape = [4, 64];
        for strided in [false, true] {
            let step = if strided { 2 } else { 1 };
            let source = (0..256 * step)
                .map(|i| T::from_f32_scalar((i % 17) as f32 * 0.25 - 2.))
                .collect::<Vec<_>>();
            let strides = [64 * step as i64, step as i64];
            let x = TensorView::new(
                DevicePtr(source.as_ptr().cast()),
                <T as NumericElem>::DTYPE,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let mut output = vec![0f32; 256];
            let mut y = TensorMut::new(
                DevicePtrMut(output.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &[64, 1],
                DeviceId::cpu(),
            );
            let k = SoftmaxFactory
                .create(&Node::new(NodeId(0), "Softmax", vec![], vec![]), &[])
                .unwrap();
            let request = k
                .workspace_requirement_for_execution(
                    &[x],
                    std::slice::from_ref(&y),
                    &[TensorMetadata::new(x.dtype, x.shape, true)],
                    &[OutputMetadata::from_view(&y)],
                    None,
                )
                .unwrap()
                .require_ready()
                .unwrap();
            let borrowed = x.dtype == DataType::Float32 && !strided;
            assert_eq!(request.capacity.minimum(), if borrowed { 0 } else { 1024 });
            let threshold = 256 * size_of::<T>().min(4);
            assert!(
                observed(threshold, || {
                    drop(std::hint::black_box(to_dense::<T>(&x).unwrap()));
                })
                .1 > 0
            );
            let mut backing = [0u128; 64];
            let workspace = (!borrowed)
                .then(|| WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), 1024));
            k.execute_in_context(
                &[x],
                std::slice::from_mut(&mut y),
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(workspace, None),
            )
            .unwrap();
            let counts = observed(threshold, || {
                for _ in 0..32 {
                    k.execute_in_context(
                        std::hint::black_box(&[x]),
                        std::slice::from_mut(&mut y),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            workspace, None,
                        ),
                    )
                    .unwrap();
                }
            });
            assert_eq!(
                counts.1, 0,
                "dtype={:?} strided={strided}: {counts:?}",
                x.dtype
            );
            for row in output.chunks_exact(64) {
                assert!((row.iter().sum::<f32>() - 1.).abs() < 3e-6);
            }
        }
    }
    check::<f32>();
    check::<f64>();
    check::<half::f16>();
    check::<half::bf16>();
}

#[cfg(feature = "ops-cnn")]
#[test]
fn batchnorm_reuses_one_snapshot_without_input_or_channel_payload_allocations() {
    use onnx_runtime_ep_cpu::kernels::batch_normalization::BatchNormalizationFactory;
    fn check<T: NumericElem + FloatElem + Default>() {
        let shape = [2, 64, 2];
        let strides = [256, 4, 2];
        let source = (0..512)
            .map(|i| T::from_f32_scalar((i % 17) as f32 * 0.25 - 2.))
            .collect::<Vec<_>>();
        let parameters = [1., 0., 0., 1.].map(|v| vec![T::from_f32_scalar(v); 128]);
        let mut inputs = vec![TensorView::new(
            DevicePtr(source.as_ptr().cast()),
            <T as NumericElem>::DTYPE,
            &shape,
            &strides,
            DeviceId::cpu(),
        )];
        for p in &parameters {
            inputs.push(TensorView::new(
                DevicePtr(p.as_ptr().cast()),
                <T as NumericElem>::DTYPE,
                &[64],
                &[2],
                DeviceId::cpu(),
            ));
        }
        let mut output = vec![T::from_f32_scalar(123.); 512];
        let mut y = TensorMut::new(
            DevicePtrMut(output.as_mut_ptr().cast()),
            <T as NumericElem>::DTYPE,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut node = Node::new(NodeId(0), "BatchNormalization", vec![], vec![]);
        node.attributes
            .insert("epsilon".into(), Attribute::Float(0.));
        let k = BatchNormalizationFactory.create(&node, &[]).unwrap();
        let meta = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
            .collect::<Vec<_>>();
        let request = k
            .workspace_requirement(&meta, &[OutputMetadata::from_view(&y)])
            .unwrap()
            .require_ready()
            .unwrap();
        let bytes = 256 * size_of::<T>();
        assert_eq!(
            request.capacity.minimum(),
            bytes as u64,
            "only the X/Y snapshot, with no parameter regions"
        );
        let threshold = 64 * size_of::<T>().min(4);
        for source in [&inputs[0], &inputs[1]] {
            assert!(
                observed(threshold, || drop(std::hint::black_box(
                    to_dense::<T>(source).unwrap()
                )))
                .1 > 0,
                "counter must see both old tensor and old channel copies"
            );
        }
        let mut backing = vec![0u128; bytes.div_ceil(16)];
        let workspace = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), bytes);
        k.execute_in_context(
            &inputs,
            std::slice::from_mut(&mut y),
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
        )
        .unwrap();
        let counts = observed(threshold, || {
            for _ in 0..32 {
                k.execute_in_context(
                    std::hint::black_box(&inputs),
                    std::slice::from_mut(&mut y),
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                        Some(workspace),
                        None,
                    ),
                )
                .unwrap();
            }
        });
        assert_eq!(counts.1, 0, "dtype={:?}: {counts:?}", inputs[0].dtype);
        for i in 0..256 {
            assert_eq!(
                output[2 * i].to_f32().to_bits(),
                source[2 * i].to_f32().to_bits()
            );
            assert_eq!(output[2 * i + 1].to_f32(), 123.);
        }
    }
    check::<f32>();
    check::<f64>();
    check::<half::f16>();
    check::<half::bf16>();
}
