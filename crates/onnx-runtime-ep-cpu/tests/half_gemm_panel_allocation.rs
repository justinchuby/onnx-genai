//! Size-specific panel-allocation witness, not a whole-operation allocation or
//! quota benchmark. PreparedKernel supplies explicit fixture-owned scratch;
//! Session admission/accounting requires separate integration coverage.
#[path = "support/allocation_observer.rs"]
mod allocation_observer;
#[path = "../benches/common/mod.rs"]
mod common;
use allocation_observer::watched;
use common::PreparedKernel;
use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut, ExecutionProvider, TensorMut, TensorView};
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{Attribute, DataType, DeviceId, Node, NodeId};
use std::hint::black_box;

fn output(ptr: *mut f32) -> TensorMut<'static> {
    TensorMut::new(
        DevicePtrMut(ptr.cast()),
        DataType::Float32,
        &[65, 65],
        &[65, 1],
        DeviceId::cpu(),
    )
}
#[test]
fn gemm_half_panels_borrow_one_operation_lane_across_row_callbacks() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            for dtype in [DataType::Float16, DataType::BFloat16] {
                let bits = |value: f32| {
                    if dtype == DataType::Float16 {
                        half::f16::from_f32(value).to_bits()
                    } else {
                        half::bf16::from_f32(value).to_bits()
                    }
                };
                // transA keeps every ISA on the blocked half route, including hosts
                // with decode GEMV or native BF16 prefill capabilities.
                let mut a = vec![bits(1.); 129 * 65];
                let b = vec![bits(1.); 129 * 65];
                let inputs = [
                    TensorView::new(
                        DevicePtr(a.as_ptr().cast()),
                        dtype,
                        &[129, 65],
                        &[65, 1],
                        DeviceId::cpu(),
                    ),
                    TensorView::new(
                        DevicePtr(b.as_ptr().cast()),
                        dtype,
                        &[129, 65],
                        &[65, 1],
                        DeviceId::cpu(),
                    ),
                ];
                let provider = CpuExecutionProvider::new().unwrap();
                let mut node = Node::new(NodeId(0), "Gemm", vec![], vec![]);
                node.attributes.insert("transA".into(), Attribute::Int(1));
                let kernel = provider.get_kernel(&node, &[], 13).unwrap();
                let mut y = vec![f32::NAN; 65 * 65];
                let mut prepared =
                    PreparedKernel::new(&provider, kernel, &inputs, &[output(y.as_mut_ptr())]);
                prepared
                    .execute(&inputs, &mut [output(y.as_mut_ptr())])
                    .unwrap();
                // Old per-callback Vec capacities: 64*128 f32 for the first A,
                // 1*128 for the last A and 128*64 for each B panel. The nested lane
                // is 65536 bytes. Prepared output staging must use the same
                // supplied operation workspace rather than allocating a Vec.
                for (sizes, expected) in [([32768, 512], [0, 0]), ([65536, 65 * 65 * 4], [0, 0])] {
                    let (_, control) = watched(sizes, || {
                        black_box(vec![0u8; black_box(sizes[0])]);
                        black_box(vec![0u8; black_box(sizes[1])]);
                    });
                    assert_eq!(control, [1, 1], "allocator positive controls");
                    for value in [2., 1., 2., 1.] {
                        a.fill(bits(value));
                        black_box(&a);
                        y.fill(f32::NAN);
                        let (result, counts) = watched(sizes, || {
                            prepared.execute(&inputs, &mut [output(y.as_mut_ptr())])
                        });
                        result.unwrap();
                        assert_eq!(
                            counts, expected,
                            "{dtype:?}, watched panel/output sizes {sizes:?}"
                        );
                        assert!(y.iter().all(|&v| v == 129. * value));
                    }
                }
            }
        });
}
