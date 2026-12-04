//! Real allocator evidence for borrowed affine expert-bank storage.
use onnx_runtime_ep_api::{
    DevicePtr, DevicePtrMut, ExecutionProvider, OutputMetadata, TensorMetadata, TensorMut,
    TensorView, WorkspaceView,
};
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{Attribute, DataType, Node, NodeId};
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
fn moe_payload_allocations_are_funded_by_one_workspace() {
    check_allocations(onnx_runtime_ir::routed_moe::OP);
}

#[test]
fn softmax_first_snapshot_and_projection_execution_stay_in_one_workspace() {
    check_allocations(onnx_runtime_ir::routed_moe::softmax_first::OP);
}

fn check_allocations(op: &str) {
    let softmax_first = op == onnx_runtime_ir::routed_moe::softmax_first::OP;
    let (t, e, h, i, k) = (2usize, 128usize, 64usize, 64usize, 32usize);
    let provider = CpuExecutionProvider::new().unwrap();
    for packed in [[false, false], [true, true], [true, false], [false, true]] {
        let mut node = Node::new(NodeId(0), op, vec![], vec![]);
        node.domain = onnx_runtime_ir::RUNTIME_DOMAIN.into();
        for key in ["first_format", "down_format"] {
            node.attributes
                .insert(key.into(), Attribute::String("affine:u4".into()));
        }
        for (key, value) in [
            ("k", k),
            ("first_block", 2),
            ("first_zero", 7),
            ("down_block", 2),
            ("down_zero", 7),
        ] {
            node.attributes
                .insert(key.into(), Attribute::Int(value as i64));
        }
        if !softmax_first {
            for (key, value) in [("alpha", 1.3), ("beta", 0.2), ("limit", 7.)] {
                node.attributes.insert(key.into(), Attribute::Float(value));
            }
        }
        for (p, &(n, d)) in [(2 * i, h), (h, i)].iter().enumerate() {
            if packed[p] {
                let prefix = if p == 0 { "first" } else { "down" };
                node.attributes.remove(&format!("{prefix}_block"));
                node.attributes.remove(&format!("{prefix}_zero"));
                node.attributes.insert(
                    format!("{prefix}_format"),
                    Attribute::String(if p == 0 { "gguf:q4_0" } else { "gguf:q8_0" }.into()),
                );
                node.attributes.insert(
                    format!("{prefix}_shape"),
                    Attribute::Ints(vec![e as i64, n as i64, d as i64]),
                );
            }
        }
        let kernel = provider.get_kernel(&node, &[], 1).unwrap();
        if softmax_first {
            assert!(kernel.routed_program().is_some());
        }
        let x = vec![0.25f32; t * h];
        let router = vec![if softmax_first { 1. / e as f32 } else { 1. }; t * e];
        let w1 = vec![0x88u8; e * 2 * i * h / 2];
        let s1 = vec![0.125f32; e * 2 * i * h / 2];
        let z1 = vec![0x77u8; e * 2 * i * (h / 2).div_ceil(2)];
        let w2 = vec![0x88u8; e * h * i / 2];
        let s2 = vec![0.25f32; e * h * i / 2];
        let z2 = vec![0x77u8; e * h * (i / 2).div_ceil(2)];
        let packed_w1 = vec![0x11u8; e * 2 * i * (h / 32) * 18];
        let packed_w2 = vec![0x11u8; e * h * (i / 32) * 34];
        let shapes = [
            vec![t, h],
            vec![t, e],
            if packed[0] {
                vec![packed_w1.len()]
            } else {
                vec![e, 2 * i, h / 2]
            },
            vec![e, 2 * i, h / 2],
            vec![e, 2 * i, (h / 2).div_ceil(2)],
            if packed[1] {
                vec![packed_w2.len()]
            } else {
                vec![e, h, i / 2]
            },
            vec![e, h, i / 2],
            vec![e, h, (i / 2).div_ceil(2)],
        ];
        let strides = shapes
            .iter()
            .map(|s| {
                onnx_runtime_ir::compute_contiguous_strides(s)
                    .expect("fixture shape has representable contiguous strides")
            })
            .collect::<Vec<_>>();
        let pointers = [
            x.as_ptr().cast(),
            router.as_ptr().cast(),
            if packed[0] {
                packed_w1.as_ptr().cast()
            } else {
                w1.as_ptr().cast()
            },
            s1.as_ptr().cast(),
            z1.as_ptr().cast(),
            if packed[1] {
                packed_w2.as_ptr().cast()
            } else {
                w2.as_ptr().cast()
            },
            s2.as_ptr().cast(),
            z2.as_ptr().cast(),
        ];
        let inputs = (0..8)
            .map(|j| {
                if (packed[0] && matches!(j, 3 | 4)) || (packed[1] && matches!(j, 6 | 7)) {
                    return TensorView::absent(DataType::Undefined);
                }
                TensorView::new(
                    DevicePtr(pointers[j]),
                    if [2, 4, 5, 7].contains(&j) {
                        DataType::Uint8
                    } else {
                        DataType::Float32
                    },
                    &shapes[j],
                    &strides[j],
                    onnx_runtime_ir::DeviceId::cpu(),
                )
            })
            .collect::<Vec<_>>();
        let mut y = vec![0f32; t * h];
        let output_shape = [t, h];
        let output_strides = [h as i64, 1];
        let mut output = TensorMut::new(
            DevicePtrMut(y.as_mut_ptr().cast()),
            DataType::Float32,
            &output_shape,
            &output_strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let metadata = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
            .collect::<Vec<_>>();
        let facts = [OutputMetadata::from_view(&output)];
        let req = kernel
            .workspace_requirement_for_execution(
                &inputs,
                std::slice::from_ref(&output),
                &metadata,
                &facts,
                None,
            )
            .unwrap()
            .require_ready()
            .unwrap();
        let mut backing = vec![0u128; (req.capacity.minimum() as usize).div_ceil(16)];
        let lane = WorkspaceView::new(
            DevicePtrMut(backing.as_mut_ptr().cast()),
            req.capacity.minimum() as usize,
        );
        // Independent positive controls for every former payload Vec. black_box
        // prevents allocation elimination; counters observe real allocator calls.
        for bytes in [
            t * h * 4,
            t * e * 4,
            e * size_of::<usize>(),
            k * 4,
            k * 4,
            i * 4,
            packed_w1.len(),
            packed_w2.len(),
        ] {
            assert!(
                observed(k * 4, || {
                    std::hint::black_box(vec![0u8; bytes]);
                })
                .1 > 0
            );
        }
        for _ in 0..4 {
            let (calls, payloads) = observed(k * 4, || {
                kernel
                    .execute_in_context(
                        &inputs,
                        std::slice::from_mut(&mut output),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(lane),
                            None,
                        ),
                    )
                    .unwrap()
            });
            if softmax_first {
                assert_eq!(
                    calls, 0,
                    "route grouping must borrow all metadata and payloads"
                );
            }
            assert_eq!(
                payloads, 0,
                "no payload-sized heap allocation during execution"
            );
        }
        assert!(y.iter().all(|v| v.is_finite()));
    }
}
