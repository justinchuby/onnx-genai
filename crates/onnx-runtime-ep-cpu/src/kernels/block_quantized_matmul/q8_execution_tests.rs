use super::*;
use crate::kernels::testutil::InitialWorkspaceForTest;
use crate::kernels::testutil::{Owned, PreparedTestKernel, Repacked};
use onnx_runtime_ep_api::DevicePtrMut;
use onnx_runtime_ir::{Attribute, NodeId};

fn node(format: &str) -> Node {
    let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
    for (name, value) in [
        ("K", Attribute::Int(32)),
        ("N", Attribute::Int(2)),
        ("format", Attribute::String(format.as_bytes().to_vec())),
        ("activation_arithmetic", Attribute::String(b"q8_0".to_vec())),
        ("block_layout_version", Attribute::Int(2)),
    ] {
        node.attributes.insert(name.into(), value);
    }
    node
}

#[test]
fn q8_factory_claim_and_create_enforce_the_same_numerical_contract() {
    let factory = BlockQuantizedMatMulFactory::new(
        Default::default(),
        1 << 20,
        crate::backend::CpuBackend::from_env().unwrap(),
    );
    for format in ["q8_0", "gguf:q4_0"] {
        let mut n = node(format);
        assert!(factory.unsupported_reason(&n, 1, &[], &[]).is_none());
        assert!(factory.create(&n, &[]).is_ok());
        n.attributes
            .insert("block_layout_version".into(), Attribute::Int(1));
        assert!(
            factory
                .unsupported_reason(&n, 1, &[], &[])
                .unwrap()
                .contains("integer 2")
        );
        assert!(factory.create(&n, &[]).is_err());
    }
    let n = node("mxfp4");
    assert!(
        factory
            .unsupported_reason(&n, 1, &[], &[])
            .unwrap()
            .contains("float32")
    );
    assert!(factory.create(&n, &[]).is_err());
}

#[test]
fn explicit_q8_changes_the_real_kernel_result_for_all_storage_and_stride_forms() {
    let mut x = vec![0.; 32];
    x[0] = 1.;
    x[1] = 2f32.powi(-10);
    let mut w = vec![0u8; 68];
    w[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
    w[3] = 1;
    w[34..36].copy_from_slice(&half::f16::from_f32(2f32.powi(-11)).to_le_bytes());
    w[36] = 1;
    let b = Owned::u8(&[2, 1, 34], &w);
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let (a, bias) = match dtype {
            DataType::Float32 => (Owned::f32(&[1, 32], &x), Owned::f32(&[2], &[0.; 2])),
            DataType::Float16 => (Owned::f16(&[1, 32], &x), Owned::f16(&[2], &[0.; 2])),
            DataType::BFloat16 => (Owned::bf16(&[1, 32], &x), Owned::bf16(&[2], &[0.; 2])),
            _ => unreachable!(),
        };
        for mode in 0..6 {
            let a = Repacked::new(&a, mode);
            let b = Repacked::new(&b, mode);
            let bias = Repacked::new(&bias, mode);
            for arithmetic in [ActivationArithmetic::Float32, ActivationArithmetic::Q8_0] {
                let kernel = BlockQuantizedMatMulKernel {
                    backend: crate::backend::CpuBackend::from_env().unwrap(),
                    arithmetic,
                    k: 32,
                    n: 2,
                    format: BlockFormat::Q8_0,
                    packed_b_constant: true,
                    prepared_projection: std::cell::RefCell::new(None),
                    node_state: BlockNodeState::new(WeightCache::new(Default::default(), 1 << 20)),
                };
                let mut y = match dtype {
                    DataType::Float32 => Owned::zeros_f32(&[1, 2]),
                    DataType::Float16 => Owned::f16(&[1, 2], &[0.; 2]),
                    DataType::BFloat16 => Owned::bf16(&[1, 2], &[0.; 2]),
                    _ => unreachable!(),
                };
                for _ in 0..2 {
                    kernel
                        .execute_prepared(&[a.view(), b.view(), bias.view()], &mut [y.view_mut()])
                        .unwrap();
                    let values = match dtype {
                        DataType::Float32 => y.to_f32(),
                        DataType::Float16 => y.to_f16_as_f32(),
                        DataType::BFloat16 => y.to_bf16_as_f32(),
                        _ => unreachable!(),
                    };
                    match arithmetic {
                        ActivationArithmetic::Float32 => {
                            assert_eq!(values, [2f32.powi(-10), 2f32.powi(-11)])
                        }
                        ActivationArithmetic::Q8_0 => {
                            assert_eq!(values[0], 0.);
                            assert!(values[1] > 0.);
                            assert_eq!(kernel.node_state.cache.activity(), (0, 0));
                        }
                        ActivationArithmetic::Q8K => unreachable!("Q8_0 weights only"),
                    }
                }
            }
        }
    }
}

#[test]
fn q8_rejects_missing_short_or_misaligned_workspace_before_payload_and_can_retry() {
    let kernel = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Q8_0,
        k: 32,
        n: 2,
        format: BlockFormat::Q8_0,
        packed_b_constant: false,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::new(Default::default(), 1 << 20)),
    };
    let a = Owned::f32(&[1, 32], &[1.; 32]);
    let b = Owned::u8(&[2, 1, 34], &packed_for_format(BlockFormat::Q8_0, 1, 2, 32));
    let mut y = Owned::f32(&[1, 2], &[37.; 2]);
    let mut backing = [91u128; 8];
    // A representable descriptor with inaccessible payload: planning may
    // validate geometry, but full workspace binding must precede any read.
    let mut bad_a = a.view();
    bad_a.data = onnx_runtime_ep_api::DevicePtr(std::ptr::without_provenance(4096));
    let views = [bad_a, b.view()];
    let metadata = [
        TensorMetadata::new(DataType::Float32, &[1, 32], true),
        TensorMetadata::new(DataType::Uint8, &[2, 1, 34], true),
    ];
    for workspace in [
        None,
        Some(WorkspaceView::new(
            DevicePtrMut(backing.as_mut_ptr().cast()),
            32,
        )),
        Some(WorkspaceView::new(
            DevicePtrMut(unsafe { backing.as_mut_ptr().cast::<u8>().add(1).cast() }),
            64,
        )),
    ] {
        kernel
            .workspace_requirement_for_execution(&views, &[y.view_mut()], &metadata, &[], None)
            .unwrap()
            .initial_requirement()
            .unwrap();
        let error = kernel
            .execute_admitted_with_workspace(&views, &mut [y.view_mut()], workspace)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("BlockQuantizedMatMul execution workspace binding"),
            "{error}"
        );
        assert_eq!(y.to_f32(), [37.; 2]);
        assert_eq!(backing, [91; 8]);
    }
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [y.view_mut()])
        .unwrap();
    assert!(y.to_f32().iter().all(|x| x.is_finite()));
}

#[test]
fn q8_k_constant_q4_k_uses_persistent_rows8_repack_with_identical_results() {
    use onnx_runtime_ir::dequantize_packed::Format;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
    let (k, n, rows) = (300usize, 13usize, 3usize);
    let format = BlockFormat::Onnx(Format::Q4K);
    let mut w = packed_for_format(format, 1, n, k);
    for block in w.chunks_exact_mut(format.block_bytes()) {
        block[2..4].copy_from_slice(&half::f16::from_f32(0.0625).to_le_bytes());
    }
    let blocks = k.div_ceil(format.qk());
    let rows8_bytes = blocks * 1216;
    let b = Owned::u8(&[n, blocks, format.block_bytes()], &w);
    let x: Vec<f32> = (0..rows * k)
        .map(|i| ((i * 31 % 89) as f32 - 44.) / 9.)
        .collect();
    let a = Owned::f32(&[rows, k], &x);
    let bias = Owned::f32(&[n], &(0..n).map(|i| i as f32 - 6.).collect::<Vec<_>>());
    // `expect_rows8`: whether the governed persistent repack must be built
    // once and then reused; otherwise no repack may be retained.
    let run = |constant: bool, memory: crate::DerivedWeightMemory, expect_rows8: bool| {
        let kernel = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Q8K,
            k,
            n,
            format,
            packed_b_constant: constant,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::new(memory.clone(), 1 << 20)),
        };
        let mut results = Vec::new();
        for _ in 0..2 {
            let mut y = Owned::zeros_f32(&[rows, n]);
            kernel
                .execute_prepared(&[a.view(), b.view(), bias.view()], &mut [y.view_mut()])
                .unwrap();
            results.push(y.to_f32().iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        assert_eq!(results[0], results[1]);
        assert_eq!(kernel.node_state.cache.activity(), (0, 0));
        if expect_rows8 {
            assert_eq!(kernel.node_state.rows8.stats(), (1, rows8_bytes));
            assert_eq!(kernel.node_state.rows8.activity(), (1, 1));
        } else {
            assert_eq!(kernel.node_state.rows8.stats(), (0, 0));
            assert_eq!(kernel.node_state.rows8.activity().1, 0);
        }
        if constant && expect_rows8 {
            let mut peer = BlockQuantizedMatMulKernel {
                backend: kernel.backend,
                arithmetic: kernel.arithmetic,
                k,
                n,
                format,
                packed_b_constant: true,
                prepared_projection: std::cell::RefCell::new(None),
                node_state: BlockNodeState::new(WeightCache::new(memory, 1 << 20)),
            };
            assert!(
                peer.adopt_shareable_constant_state(
                    kernel
                        .shareable_constant_state()
                        .expect("retain integer repacks")
                )
                .unwrap()
            );
            drop(kernel);
            let one_row = Owned::f32(&[1, k], &x[..k]);
            let mut y = Owned::zeros_f32(&[1, n]);
            peer.execute_prepared(
                &[one_row.view(), b.view(), bias.view()],
                &mut [y.view_mut()],
            )
            .unwrap();
            assert_eq!(
                y.to_f32().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                results[0][..n]
            );
            assert_eq!(peer.node_state.rows8.activity(), (2, 1));
            assert_eq!(peer.node_state.rows8.stats(), (1, rows8_bytes));
        }
        results.remove(0)
    };
    let streamed = run(false, Default::default(), false);
    assert!(streamed.iter().all(|&v| f32::from_bits(v).is_finite()));
    assert_eq!(run(true, Default::default(), true), streamed);

    // A governed budget one byte short declines the repack before building
    // it; execution falls back to original-layout dots with identical bits.
    let short = LedgerGovernor::new(LeaseLedger::new(0, rows8_bytes as u64 - 1, 0));
    let memory = crate::DerivedWeightMemory::governed(&short, HolderId::new(13)).unwrap();
    assert_eq!(run(true, memory, false), streamed);
    assert_eq!(short.used(Tier::Host), 0);

    // An exact budget grants it; the lease is returned when the node drops.
    let exact = LedgerGovernor::new(LeaseLedger::new(0, rows8_bytes as u64, 0));
    let memory = crate::DerivedWeightMemory::governed(&exact, HolderId::new(13)).unwrap();
    assert_eq!(run(true, memory, true), streamed);
    assert_eq!(exact.used(Tier::Host), 0);
}
