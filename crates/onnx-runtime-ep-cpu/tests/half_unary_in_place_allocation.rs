//! Thread-scoped allocator evidence for public half unary calls. No latency/RSS claim.
#[path = "support/allocation_observer.rs"]
mod allocation_observer;
use allocation_observer::{at_least, watched};
use onnx_runtime_ep_api::{
    DevicePtr, DevicePtrMut, ExecutionProvider, KernelMatch, TensorMut, TensorView,
};
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{DataType, DeviceId, Node, NodeId, TensorLayout, ValueId, static_shape};
use std::hint::black_box;

#[test]
fn exact_half_unary_calls_have_no_tensor_sized_allocation() {
    const N: usize = 65_553;
    let (_, counts) = watched([N * 2, N * 4], || {
        black_box(vec![0u8; black_box(N * 2)]);
        black_box(vec![0u8; black_box(N * 4)]);
    });
    assert_eq!(
        counts,
        [1, 1],
        "the allocator probe must observe real payload owners"
    );
    let (_, count) = at_least(N * 2, || {
        black_box(vec![0u8; black_box(N * 2 + 16)]);
    });
    assert_eq!(
        count, 1,
        "the range probe must also reject padded payload owners"
    );
    let (_, counts) = watched([N * 2, N * 4], || {
        black_box(vec![0u8; black_box(N * 4)]);
    });
    assert_eq!(
        counts,
        [0, 1],
        "switching filter policies must restore exact-size semantics"
    );

    let cpu = CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap();
    let shape = [N];
    let strides = [1];
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let encode = |value| {
            if dtype == DataType::Float16 {
                half::f16::from_f32(value).to_bits()
            } else {
                half::bf16::from_f32(value).to_bits()
            }
        };
        for op in ["Relu", "Clip"] {
            let input_count = if op == "Clip" { 3 } else { 1 };
            let node = Node::new(
                NodeId(0),
                op,
                (0..input_count)
                    .map(|id| Some(ValueId(id as u32)))
                    .collect(),
                vec![ValueId(input_count as u32)],
            );
            let mut input_shapes = vec![vec![N]];
            input_shapes.resize(input_count, vec![]);
            let declared_shapes = input_shapes
                .iter()
                .map(|shape| static_shape(shape.clone()))
                .collect::<Vec<_>>();
            let dtypes = vec![dtype; input_count];
            let layouts = vec![TensorLayout::contiguous(); input_count];
            assert!(
                matches!(
                    cpu.supports_op(&node, 24, &declared_shapes, &dtypes, &layouts),
                    KernelMatch::Supported { .. }
                ),
                "the real provider must claim the typed standard ONNX fixture"
            );
            let kernel = cpu.get_kernel(&node, &input_shapes, 24).unwrap();
            let bounds = [encode(0.), encode(1.)];
            let minimum = TensorView::new(
                DevicePtr(bounds.as_ptr().cast()),
                dtype,
                &[],
                &[],
                DeviceId::cpu(),
            );
            let maximum = TensorView::new(
                DevicePtr(bounds.as_ptr().wrapping_add(1).cast()),
                dtype,
                &[],
                &[],
                DeviceId::cpu(),
            );
            let mut values: Vec<u16> = (0..=N).map(|i| encode((i % 13) as f32 - 5.)).collect();
            for _ in 0..4 {
                let ptr = values.as_mut_ptr();
                let input = TensorView::new(
                    DevicePtr(ptr.cast()),
                    dtype,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                );
                let output = TensorMut::new(
                    DevicePtrMut(ptr.cast()),
                    dtype,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                );
                let (result, count) = at_least(N * 2, || {
                    kernel.execute(&[input, minimum, maximum][..input_count], &mut [output])
                });
                result.unwrap();
                assert_eq!(
                    count, 0,
                    "{op} {dtype:?}: exact origin must not allocate a tensor-sized temporary"
                );
            }
            for (i, &actual) in values[..N].iter().enumerate() {
                let source = (i % 13) as f32 - 5.;
                let expected = if op == "Clip" {
                    source.clamp(0., 1.)
                } else {
                    source.max(0.)
                };
                assert_eq!(actual, encode(expected));
            }
            // Positive routing control: a shifted destination still needs a
            // complete snapshot, and must preserve all pre-write input values.
            let expected: Vec<u16> = values[..N].to_vec();
            let ptr = values.as_mut_ptr();
            let input = TensorView::new(
                DevicePtr(ptr.cast()),
                dtype,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let output = TensorMut::new(
                DevicePtrMut(ptr.wrapping_add(1).cast()),
                dtype,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let (result, count) = at_least(N * 2, || {
                kernel.execute(&[input, minimum, maximum][..input_count], &mut [output])
            });
            result.unwrap();
            assert!(
                count > 0,
                "{op} {dtype:?}: the same observer must see shifted-overlap snapshots"
            );
            assert_eq!(&values[1..], &expected);
        }
    }
}
