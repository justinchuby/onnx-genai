use super::*;
use crate::kernels::testutil::InitialWorkspaceForTest;
use crate::kernels::testutil::Owned;
use nxrt_ep_api::DevicePtrMut;

fn kernel(arithmetic: ActivationArithmetic, dense: bool) -> BlockQuantizedMatMulKernel {
    BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        k: 32,
        n: 2,
        format: BlockFormat::Q8_0,
        arithmetic,
        packed_b_constant: dense,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::new(
            Default::default(),
            if dense { 1 << 20 } else { 0 },
        )),
    }
}

fn fixture() -> [Owned; 3] {
    let mut x = [0.; 64];
    x[0] = 127.;
    x[32] = -127.;
    let mut packed = vec![1u8; 68];
    for block in packed.chunks_exact_mut(34) {
        block[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
    }
    [
        Owned::f32(&[2, 32], &x),
        Owned::u8(&[2, 1, 34], &packed),
        Owned::f32(&[2], &[0.5, -0.25]),
    ]
}

fn prepare(k: &BlockQuantizedMatMulKernel, inputs: &[TensorView]) -> WorkspaceRequirement {
    let facts = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
        .collect::<Vec<_>>();
    k.workspace_requirement_for_execution(inputs, &[], &facts, &[], None)
        .unwrap()
        .initial_requirement()
        .unwrap()
}

fn view(backing: &mut [u128]) -> WorkspaceView {
    WorkspaceView::new(
        DevicePtrMut(backing.as_mut_ptr().cast()),
        std::mem::size_of_val(backing),
    )
}

fn dense_operation_prefix(k: &BlockQuantizedMatMulKernel, workspace: WorkspaceView) -> usize {
    let prepared = k.prepared_projection.borrow();
    let prepared = prepared.as_ref().unwrap();
    let Some(matrix) = &prepared.matrix else {
        return 0;
    };
    let region = prepared
        .layout(Some(workspace))
        .bind(Some(workspace))
        .unwrap()[0];
    let phase = matrix.region();
    if phase.size() <= region.bytes()
        && (phase.size() == 0 || (region.ptr().0 as usize).is_multiple_of(phase.align()))
    {
        phase.size()
    } else {
        0
    }
}

fn check(y: &Owned) {
    assert_eq!(y.to_f32(), [127.5, 126.75, -126.5, -127.25]);
}

#[cfg(target_arch = "aarch64")]
thread_local! {
    static Q8_0_NEON_RETURNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(target_arch = "aarch64")]
pub(super) fn record_q8_0_neon_return() {
    Q8_0_NEON_RETURNS.with(|calls| calls.set(calls.get() + 1));
}

#[test]
#[cfg(target_arch = "aarch64")]
fn q8_0_neon_staged_half_keeps_fused_epilogue() {
    assert!(
        std::arch::is_aarch64_feature_detected!("neon"),
        "admit this gated branch test on an ARM64 host with NEON"
    );
    let k = BlockQuantizedMatMulKernel {
        node_state: BlockNodeState::with_epilogue(
            WeightCache::new(Default::default(), 0),
            PackedEpilogue::Silu,
        ),
        ..kernel(ActivationArithmetic::Float32, false)
    };
    let mut f = fixture();
    let mut x = [0.; 64];
    x[0] = 1.;
    x[32] = -1.;
    f[0] = Owned::f16(&[2, 32], &x);
    f[2] = Owned::f16(&[2], &[0.5, -0.25]);
    let inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
    let mut y = Owned::f16(&[2, 2], &[37.; 4]);
    assert!(
        !crate::dtype::output_direct_write_eligible(&y.view_mut(), 4, &[]),
        "half output must positively select staging, not the earlier direct-write return"
    );
    let req = prepare(&k, &inputs);
    let mut scratch = vec![u128::MAX; (req.capacity.minimum() as usize).div_ceil(16)];
    let before = Q8_0_NEON_RETURNS.with(std::cell::Cell::get);
    k.execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], Some(view(&mut scratch)))
        .unwrap();
    assert_eq!(
        Q8_0_NEON_RETURNS.with(std::cell::Cell::get),
        before + 1,
        "generic/direct projection cannot substitute for the Q8_0 NEON early return"
    );
    let raw = [1.5, 0.75, -0.5, -1.25];
    let mut expected = raw;
    PackedEpilogue::Silu.apply_in_place(&mut expected);
    let expected = Owned::f16(&[2, 2], &expected);
    assert_ne!(expected.bytes, Owned::f16(&[2, 2], &raw).bytes);
    assert_eq!(
        y.bytes, expected.bytes,
        "NEON must apply the epilogue exactly once before narrowing"
    );
}

#[test]
#[cfg(target_arch = "aarch64")]
fn q8_0_neon_prefill_tiles_match_single_rows_bitwise() {
    if !std::arch::is_aarch64_feature_detected!("neon")
        || !std::arch::is_aarch64_feature_detected!("fp16")
        || !std::arch::is_aarch64_feature_detected!("dotprod")
    {
        return;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| {
            for (rows, blocks, n, use_bias) in [(7, 11, 245, true), (8, 14, 263, false)] {
                let k = blocks * Q8_0_QK;
                let mut packed = vec![0u8; 1 + n * blocks * Q8_0_BLOCK_BYTES];
                for (i, block) in packed[1..].chunks_exact_mut(Q8_0_BLOCK_BYTES).enumerate() {
                    let scale = half::f16::from_f32(((i % 43) as f32 - 21.0) / 512.0);
                    block[..2].copy_from_slice(&scale.to_le_bytes());
                    for (j, weight) in block[2..].iter_mut().enumerate() {
                        *weight = (i.wrapping_mul(73).wrapping_add(j * 29)) as u8;
                    }
                }
                let x: Vec<_> = (0..rows * k)
                    .map(|i| ((i * 43 % 251) as f32 - 125.0) / 67.0)
                    .collect();
                let bias: Vec<_> = (0..n).map(|i| ((i % 17) as f32 - 8.0) / 32.0).collect();
                let bias = use_bias.then_some(bias.as_slice());
                let mut actual = vec![f32::NAN; rows * n];
                // SAFETY: The features and complete packed/input/output spans are established.
                unsafe { project_q8_0_f32_neon(&packed[1..], &x, rows, k, n, bias, &mut actual) };
                let mut expected = vec![f32::NAN; n];
                for (r, (x, y)) in x.chunks_exact(k).zip(actual.chunks_exact(n)).enumerate() {
                    expected.fill(f32::NAN);
                    // SAFETY: Same features, with one complete activation and output row.
                    unsafe { project_q8_0_f32_neon(&packed[1..], x, 1, k, n, bias, &mut expected) };
                    for (col, (&a, &b)) in y.iter().zip(&expected).enumerate() {
                        assert!(a.is_finite() && b.is_finite(), "row {r}, column {col}");
                        assert_eq!(a.to_bits(), b.to_bits(), "row {r}, column {col}");
                    }
                }
            }
        });
}

#[test]
fn dense_hit_preserves_streamed_scratch_outside_operation_prefix() {
    let k = kernel(ActivationArithmetic::Float32, true);
    let f = fixture();
    let inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
    let req = prepare(&k, &inputs);
    let mut backing = vec![
        0xa5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5u128;
        (req.capacity.minimum() as usize).div_ceil(16)
    ];
    let (layout, _) = k
        .execution_workspace_layout(
            2,
            PackedProjectionPlan::for_current_pool(k.arithmetic),
            0,
            InputStaging::default(),
        )
        .unwrap();
    let mut y = Owned::f32(&[2, 2], &[37.; 4]);
    for call in 0..2 {
        prepare(&k, &inputs);
        let operation_bytes = dense_operation_prefix(&k, view(&mut backing));
        let regions = layout.bind(Some(view(&mut backing))).unwrap();
        assert_ne!(
            regions[0].bytes(),
            0,
            "the canary must cover real streamed scratch"
        );
        // SAFETY: these disjoint regions are within the live exclusive backing;
        // no scratch owner or typed reference exists while the test writes bytes.
        unsafe {
            regions[1]
                .ptr()
                .0
                .cast::<u8>()
                .write_bytes(0xff, regions[1].bytes())
        };
        k.execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], Some(view(&mut backing)))
            .unwrap();
        check(&y);
        // SAFETY: execution is synchronous and every canary byte was initialized.
        let projection = unsafe {
            std::slice::from_raw_parts(regions[0].ptr().0.cast::<u8>(), regions[0].bytes())
        };
        assert!(
            projection[operation_bytes..].iter().all(|&b| b == 0xa5),
            "dense call {call} touched scratch outside its admitted NN prefix"
        );
    }
    let (hits, builds) = k.node_state.cache.activity();
    assert_eq!(builds, 1, "the second call must be a resident-cache hit");
    assert!(hits >= 1);
}

#[test]
fn streamed_and_q8_results_overwrite_dirty_workspace_on_every_dispatch() {
    for arithmetic in [ActivationArithmetic::Float32, ActivationArithmetic::Q8_0] {
        let k = kernel(arithmetic, false);
        let f = fixture();
        let inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
        let req = prepare(&k, &inputs);
        let mut backing = vec![0u128; (req.capacity.minimum() as usize).div_ceil(16)];
        let mut y = Owned::f32(&[2, 2], &[37.; 4]);
        for poison in [u128::MAX, 0xcccccccccccccccccccccccccccccccc] {
            backing.fill(poison);
            prepare(&k, &inputs);
            k.execute_admitted_with_workspace(
                &inputs,
                &mut [y.view_mut()],
                Some(view(&mut backing)),
            )
            .unwrap();
            check(&y);
        }
        assert_eq!(k.node_state.cache.activity(), (0, 0));
    }
}

#[test]
fn full_composite_binding_refuses_before_any_source_materialization() {
    for arithmetic in [ActivationArithmetic::Float32, ActivationArithmetic::Q8_0] {
        let k = kernel(arithmetic, true);
        let f = fixture();
        let mut inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
        // Every descriptor has a representable span, but its payload is
        // inaccessible. Planning and complete binding must never read it.
        for input in &mut inputs {
            input.data = nxrt_ep_api::DevicePtr(std::ptr::without_provenance(4096));
        }
        let req = prepare(&k, &inputs);
        let (layout, _) = k
            .execution_workspace_layout(
                2,
                PackedProjectionPlan::for_current_pool(arithmetic),
                0,
                InputStaging::default(),
            )
            .unwrap();
        let mut backing = vec![91u128; (req.capacity.minimum() as usize).div_ceil(16)];
        let projection_bytes = layout.bind(Some(view(&mut backing))).unwrap()[0].bytes();
        for offer in 0..4 {
            prepare(&k, &inputs);
            let base = backing.as_mut_ptr().cast::<u8>();
            let workspace = match offer {
                0 => None,
                1 => Some(WorkspaceView::new(
                    DevicePtrMut(base.cast()),
                    req.capacity.minimum() as usize - 1,
                )),
                2 => Some(WorkspaceView::new(
                    DevicePtrMut(base.cast()),
                    projection_bytes,
                )),
                // SAFETY: only an address is formed; binding must reject it.
                _ => Some(WorkspaceView::new(
                    DevicePtrMut(unsafe { base.add(1).cast() }),
                    req.capacity.minimum() as usize,
                )),
            };
            let mut y = Owned::f32(&[2, 2], &[37.; 4]);
            let error = k
                .execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], workspace)
                .unwrap_err();
            assert!(error.to_string().contains("workspace needs"), "{error}");
            assert_eq!(y.to_f32(), [37.; 4]);
            assert!(backing.iter().all(|&v| v == 91));
            assert_eq!(k.node_state.cache.activity(), (0, 0));
        }
    }
}

#[test]
fn partial_q8_conversion_failure_keeps_y_and_retries_with_a_fresh_plan() {
    let k = kernel(ActivationArithmetic::Q8_0, false);
    let f = fixture();
    let mut bad = [0.; 64];
    bad[0] = 127.;
    bad[32] = f32::NAN;
    let bad = Owned::f32(&[2, 32], &bad);
    let inputs = [bad.view(), f[1].view(), f[2].view()];
    let req = prepare(&k, &inputs);
    let mut backing = vec![u128::MAX; (req.capacity.minimum() as usize).div_ceil(16)];
    let mut y = Owned::f32(&[2, 2], &[37.; 4]);
    let error = k
        .execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], Some(view(&mut backing)))
        .unwrap_err();
    assert!(
        error.to_string().contains("grouped row 1 block 0"),
        "{error}"
    );
    assert_eq!(y.to_f32(), [37.; 4]);
    let good = f.iter().map(Owned::view).collect::<Vec<_>>();
    let error = k
        .execute_admitted_with_workspace(&good, &mut [y.view_mut()], Some(view(&mut backing)))
        .unwrap_err();
    assert!(error.to_string().contains("absent or consumed"), "{error}");
    assert_eq!(y.to_f32(), [37.; 4]);
    prepare(&k, &good);
    k.execute_admitted_with_workspace(&good, &mut [y.view_mut()], Some(view(&mut backing)))
        .unwrap();
    check(&y);
}

#[test]
fn output_publication_protects_every_source_under_exact_and_shifted_aliases() {
    use nxrt_ep_api::DevicePtr;
    use nxrt_ir::DeviceId;

    for (arithmetic, dense) in [
        (ActivationArithmetic::Float32, false),
        (ActivationArithmetic::Float32, true),
        (ActivationArithmetic::Q8_0, false),
    ] {
        for source in 0..3 {
            // Four-byte shifts overlap even the eight-byte bias source.
            for destination in [12usize, 16, 20] {
                let mut k = kernel(arithmetic, dense);
                // The packed source may itself be the mutable output backing.
                // Do not assert immutable-constant ownership for that fixture;
                // a fitting transient weight still exercises dense GEMM.
                k.packed_b_constant = false;
                let f = fixture();
                let mut backing = vec![
                    0xccccccccccccccccccccccccccccccccu128;
                    (f[source].bytes.len() + 128).div_ceil(16)
                ];
                let base = backing.as_mut_ptr().cast::<u8>();
                // SAFETY: source bytes and this new owner are disjoint; all raw
                // tensor ranges below remain within this live aligned owner.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        f[source].bytes.as_ptr(),
                        base.add(16),
                        f[source].bytes.len(),
                    );
                }
                let mut inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
                inputs[source].data = DevicePtr(unsafe { base.add(16).cast() });
                let mut y = TensorMut::new(
                    DevicePtrMut(unsafe { base.add(destination).cast() }),
                    DataType::Float32,
                    &[2, 2],
                    &[2, 1],
                    DeviceId::cpu(),
                );
                let req = prepare(&k, &inputs);
                let mut scratch = vec![u128::MAX; (req.capacity.minimum() as usize).div_ceil(16)];
                k.execute_admitted_with_workspace(
                    &inputs,
                    std::slice::from_mut(&mut y),
                    Some(view(&mut scratch)),
                )
                .unwrap();
                // No overlapping Rust slice references are formed: only raw
                // scalar reads after synchronous execution has finished.
                let actual = std::array::from_fn::<_, 4, _>(|index| unsafe {
                    base.add(destination + index * 4)
                        .cast::<f32>()
                        .read_unaligned()
                });
                assert_eq!(
                    actual,
                    [127.5, 126.75, -126.5, -127.25],
                    "{arithmetic:?} dense={dense} source={source} destination={destination}"
                );
            }
        }
    }
}

#[test]
fn checked_result_layout_and_empty_execution_keep_shape_guards() {
    for arithmetic in [ActivationArithmetic::Float32, ActivationArithmetic::Q8_0] {
        let k = kernel(arithmetic, false);
        let plan = PackedProjectionPlan::for_current_pool(arithmetic);
        for rows in [usize::MAX, usize::MAX / 2] {
            let error = k
                .execution_workspace_layout(rows, plan, 0, InputStaging::default())
                .err()
                .unwrap();
            assert!(
                error.to_string().contains("output staging"),
                "result count/byte overflow must fail before projection sizing: {error}"
            );
        }
        let f = fixture();
        let empty = Owned::f32(&[0, 32], &[]);
        let inputs = [empty.view(), f[1].view(), f[2].view()];
        let req = prepare(&k, &inputs);
        assert_eq!(
            req.capacity.minimum(),
            0,
            "zero rows must need no admitted backing"
        );
        let mut y = Owned::zeros_f32(&[0, 2]);
        k.execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], None)
            .unwrap();
        let mut unreadable = inputs;
        unreadable[1].data = nxrt_ep_api::DevicePtr(std::ptr::without_provenance(4096));
        unreadable[1].strides = &[68, 68, 2];
        assert_eq!(prepare(&k, &unreadable).capacity.minimum(), 0);
        k.execute_admitted_with_workspace(&unreadable, &mut [y.view_mut()], None)
            .unwrap();
        let (base, _) = k
            .execution_workspace_layout(2, plan, 0, InputStaging::default())
            .unwrap();
        let (rounded, _) = k
            .execution_workspace_layout(2, plan, 69, InputStaging::default())
            .unwrap();
        assert_eq!(rounded.bytes() - base.bytes(), 72);
        assert!(
            k.execution_workspace_layout(2, plan, usize::MAX, InputStaging::default())
                .is_err()
        );

        // Equal zero element counts do not permit dropping the configured N
        // axis. This must report geometry, rather than a workspace error.
        prepare(&k, &inputs);
        let mut wrong_empty = Owned::zeros_f32(&[0]);
        let error = k
            .execute_admitted_with_workspace(&inputs, &mut [wrong_empty.view_mut()], None)
            .unwrap_err();
        assert!(error.to_string().contains("Y must have shape"), "{error}");

        // The allocation-free shape comparison must also reject nonempty
        // equal-numel rank mismatches before touching the output.
        let inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
        prepare(&k, &inputs);
        let mut wrong_rank = Owned::f32(&[4], &[37.; 4]);
        let error = k
            .execute_admitted_with_workspace(&inputs, &mut [wrong_rank.view_mut()], None)
            .unwrap_err();
        assert!(error.to_string().contains("Y must have shape"), "{error}");
        assert_eq!(wrong_rank.to_f32(), [37.; 4]);
    }
}

#[test]
fn partial_projection_failure_keeps_y_after_staging_was_written() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let k = kernel(ActivationArithmetic::Q8_0, false);
        let x = Owned::f32(&[1, 32], &[127.; 32]);
        let mut packed = vec![1u8; 68];
        packed[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
        packed[34..36].copy_from_slice(&half::f16::INFINITY.to_le_bytes());
        let bad = Owned::u8(&[2, 1, 34], &packed);
        let inputs = [x.view(), bad.view()];
        let req = prepare(&k, &inputs);
        let mut backing = vec![u128::MAX; (req.capacity.minimum() as usize).div_ceil(16)];
        let (layout, _) = k
            .execution_workspace_layout(
                1,
                PackedProjectionPlan::for_current_pool(k.arithmetic),
                0,
                InputStaging::default(),
            )
            .unwrap();
        let regions = layout.bind(Some(view(&mut backing))).unwrap();
        let mut y = Owned::f32(&[1, 2], &[37.; 2]);
        let error = k
            .execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], Some(view(&mut backing)))
            .unwrap_err();
        assert!(
            error.to_string().contains("weight output 1 block 0"),
            "{error}"
        );
        assert_eq!(y.to_f32(), [37.; 2]);
        // SAFETY: result prefix was initialized by this dispatch. With one
        // worker, feature 0 completes before feature 1 rejects its scale.
        assert_eq!(unsafe { regions[1].ptr().0.cast::<f32>().read() }, 4064.);
        packed[34..36].copy_from_slice(&half::f16::ONE.to_le_bytes());
        let good = Owned::u8(&[2, 1, 34], &packed);
        let inputs = [x.view(), good.view()];
        prepare(&k, &inputs);
        k.execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], Some(view(&mut backing)))
            .unwrap();
        assert_eq!(y.to_f32(), [4064.; 2]);
    });
}

#[test]
fn packed_strides_refine_each_launch_and_dense_hits_leave_byte_lane_untouched() {
    for (arithmetic, dense) in [
        (ActivationArithmetic::Float32, false),
        (ActivationArithmetic::Float32, true),
        (ActivationArithmetic::Q8_0, false),
    ] {
        let k = kernel(arithmetic, dense);
        let f = fixture();
        let physical = f[1]
            .bytes
            .iter()
            .flat_map(|&b| [b, 0xa5])
            .collect::<Vec<_>>();
        let packed = Owned::u8(&[136], &physical);
        let mut strided = packed.view();
        strided.shape = &[2, 1, 34];
        strided.strides = &[68, 68, 2];
        let inputs = [f[0].view(), strided, f[2].view()];
        let facts = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
            .collect::<Vec<_>>();
        let cached = k.workspace_requirement(&facts, &[]).unwrap();
        assert!(matches!(
            cached,
            nxrt_ep_api::WorkspacePreparation::Deferred
        ));
        let mut y = Owned::f32(&[2, 2], &[37.; 4]);
        let mut contiguous_bytes = None;
        for (iteration, is_strided) in [false, true, true, false].into_iter().enumerate() {
            let views = [
                f[0].view(),
                if is_strided { strided } else { f[1].view() },
                f[2].view(),
            ];
            let req = k
                .workspace_requirement_for_execution(&views, &[], &facts, &[], Some(cached))
                .unwrap()
                .initial_requirement()
                .unwrap();
            let base = *contiguous_bytes.get_or_insert(req.capacity.minimum());
            assert_eq!(
                req.capacity.minimum(),
                base + if is_strided { 68 } else { 0 }
            );
            let mut backing = vec![
                0xa5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5;
                (req.capacity.minimum() as usize).div_ceil(16)
            ];
            let (layout, _) = k
                .execution_workspace_layout(
                    2,
                    PackedProjectionPlan::for_current_pool(arithmetic),
                    if is_strided { 68 } else { 0 },
                    InputStaging::default(),
                )
                .unwrap();
            let regions = layout.bind(Some(view(&mut backing))).unwrap();
            let (hits, builds) = k.node_state.cache.activity();
            k.execute_admitted_with_workspace(
                &views,
                &mut [y.view_mut()],
                Some(view(&mut backing)),
            )
            .unwrap();
            check(&y);
            if dense && iteration == 2 {
                assert_eq!(
                    k.node_state.cache.activity().1,
                    builds,
                    "repeated strided source must hit"
                );
                assert!(k.node_state.cache.activity().0 > hits);
                // SAFETY: the entire backing began initialized and execution ended.
                let bytes = unsafe {
                    std::slice::from_raw_parts(regions[2].ptr().0.cast::<u8>(), regions[2].bytes())
                };
                assert_eq!(bytes, &[0xa5; 68]);
            }
        }
        // A failed refinement must revoke the previous launch plan.
        prepare(&k, &inputs);
        assert!(
            k.workspace_requirement_for_execution(&inputs[..1], &[], &facts, &[], Some(cached))
                .unwrap_err()
                .to_string()
                .contains("packed_B")
        );
        assert!(k.prepared_projection.borrow().is_none());
    }
}

#[test]
fn short_composite_rejects_before_reading_strided_packed_payload() {
    use nxrt_ep_api::DevicePtr;
    let k = kernel(ActivationArithmetic::Float32, true);
    let f = fixture();
    let mut packed = f[1].view();
    packed.data = DevicePtr(std::ptr::without_provenance(4096));
    packed.strides = &[68, 68, 2];
    let inputs = [f[0].view(), packed, f[2].view()];
    let req = prepare(&k, &inputs);
    let mut backing = vec![u128::MAX; (req.capacity.minimum() as usize).div_ceil(16)];
    let mut y = Owned::f32(&[2, 2], &[37.; 4]);
    let workspace = WorkspaceView::new(
        DevicePtrMut(backing.as_mut_ptr().cast()),
        req.capacity.minimum() as usize - 1,
    );
    assert!(
        k.execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], Some(workspace))
            .unwrap_err()
            .to_string()
            .contains("workspace needs")
    );
    assert_eq!(y.to_f32(), [37.; 4]);
    assert_eq!(k.node_state.cache.activity(), (0, 0));
    assert!(backing.iter().all(|&v| v == u128::MAX));
}

#[test]
fn strided_packed_source_can_overlap_final_output_in_either_direction() {
    use nxrt_ep_api::DevicePtr;
    use nxrt_ir::DeviceId;
    for (arithmetic, dense) in [
        (ActivationArithmetic::Float32, false),
        (ActivationArithmetic::Float32, true),
        (ActivationArithmetic::Q8_0, false),
    ] {
        for destination in [12, 16, 20] {
            let mut k = kernel(arithmetic, dense);
            k.packed_b_constant = false;
            let f = fixture();
            let physical = f[1]
                .bytes
                .iter()
                .flat_map(|&b| [b, 0xa5])
                .collect::<Vec<_>>();
            let mut owner = vec![0u128; 16];
            let base = owner.as_mut_ptr().cast::<u8>();
            // SAFETY: both full ranges fit the live aligned owner; no typed
            // source/output references coexist with these raw tensor views.
            unsafe {
                std::ptr::copy_nonoverlapping(physical.as_ptr(), base.add(16), physical.len());
            }
            let mut packed = f[1].view();
            packed.data = DevicePtr(unsafe { base.add(16).cast() });
            packed.strides = &[68, 68, 2];
            let inputs = [f[0].view(), packed, f[2].view()];
            let mut y = TensorMut::new(
                DevicePtrMut(unsafe { base.add(destination).cast() }),
                DataType::Float32,
                &[2, 2],
                &[2, 1],
                DeviceId::cpu(),
            );
            let req = prepare(&k, &inputs);
            let mut backing = vec![u128::MAX; (req.capacity.minimum() as usize).div_ceil(16)];
            k.execute_admitted_with_workspace(
                &inputs,
                std::slice::from_mut(&mut y),
                Some(view(&mut backing)),
            )
            .unwrap();
            let actual = std::array::from_fn::<_, 4, _>(|i| unsafe {
                base.add(destination + i * 4).cast::<f32>().read_unaligned()
            });
            assert_eq!(actual, [127.5, 126.75, -126.5, -127.25]);
        }
    }
}

fn float_owner(dtype: DataType, shape: &[usize], values: &[f32]) -> Owned {
    match dtype {
        DataType::Float32 => Owned::f32(shape, values),
        DataType::Float16 => Owned::f16(shape, values),
        DataType::BFloat16 => Owned::bf16(shape, values),
        _ => unreachable!("test dtype"),
    }
}

#[test]
fn input_conversion_regions_cover_dtype_strides_alignment_and_dirty_reuse() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        for geometry in 0..4 {
            for (arithmetic, dense) in [
                (ActivationArithmetic::Float32, false),
                (ActivationArithmetic::Float32, true),
                (ActivationArithmetic::Q8_0, false),
            ] {
                let k = kernel(arithmetic, dense);
                let f = fixture();
                let mut av = f[0].to_f32();
                let mut bv = f[2].to_f32();
                if geometry == 1 {
                    av = av.into_iter().flat_map(|v| [v, f32::NAN]).collect();
                    bv = bv.into_iter().flat_map(|v| [v, f32::NAN]).collect();
                }
                if geometry == 2 {
                    av.reverse();
                    bv.reverse();
                }
                let mut a = float_owner(dtype, &[av.len()], &av);
                let mut b = float_owner(dtype, &[bv.len()], &bv);
                if geometry == 3 {
                    a.bytes.insert(0, 0xa5);
                    b.bytes.insert(0, 0xa5);
                }
                let (mut a_view, mut b_view) = (a.view(), b.view());
                a_view.shape = &[2, 32];
                b_view.shape = &[2];
                a_view.strides = match geometry {
                    1 => &[64, 2],
                    2 => &[-32, -1],
                    _ => &[32, 1],
                };
                b_view.strides = match geometry {
                    1 => &[2],
                    2 => &[-1],
                    _ => &[1],
                };
                let width = if dtype == DataType::Float32 { 4 } else { 2 };
                if geometry == 2 {
                    a_view.byte_offset = 63 * width;
                    b_view.byte_offset = width;
                }
                if geometry == 3 {
                    // SAFETY: each owner has one extra leading byte; the complete
                    // payload remains inside its live allocation after shifting.
                    a_view.data = nxrt_ep_api::DevicePtr(unsafe { a.bytes.as_ptr().add(1).cast() });
                    b_view.data = nxrt_ep_api::DevicePtr(unsafe { b.bytes.as_ptr().add(1).cast() });
                }
                let inputs = [a_view, f[1].view(), b_view];
                let req = prepare(&k, &inputs);
                let plan = PackedProjectionPlan::for_current_pool(arithmetic);
                let (base, _) = k
                    .execution_workspace_layout(2, plan, 0, InputStaging::default())
                    .unwrap();
                let extra = if dtype == DataType::Float32 && geometry == 0 {
                    0
                } else {
                    (64 + 2) * 4
                };
                assert_eq!(req.capacity.minimum(), base.bytes() as u64 + extra);
                let mut backing = vec![u128::MAX; (req.capacity.minimum() as usize).div_ceil(16)];
                let mut y = float_owner(dtype, &[2, 2], &[37.; 4]);
                let expected = float_owner(dtype, &[2, 2], &[127.5, 126.75, -126.5, -127.25]).bytes;
                for poison in [u128::MAX, 0xcccccccccccccccccccccccccccccccc] {
                    backing.fill(poison);
                    prepare(&k, &inputs);
                    let before = k.node_state.cache.activity();
                    let operation_bytes = if dense {
                        dense_operation_prefix(&k, view(&mut backing))
                    } else {
                        0
                    };
                    k.execute_admitted_with_workspace(
                        &inputs,
                        &mut [y.view_mut()],
                        Some(view(&mut backing)),
                    )
                    .unwrap();
                    assert_eq!(
                        y.bytes, expected,
                        "{dtype:?} geometry={geometry} arithmetic={arithmetic:?} dense={dense}"
                    );
                    if dense && before.1 != 0 {
                        assert_eq!(k.node_state.cache.activity().1, before.1);
                        assert!(k.node_state.cache.activity().0 > before.0);
                        let untouched = base.bind(Some(view(&mut backing))).unwrap()[0];
                        // SAFETY: backing was initialized to poison; the dense
                        // hit preserves bytes outside the borrowed NN operation prefix.
                        let bytes = unsafe {
                            std::slice::from_raw_parts(
                                untouched.ptr().0.cast::<u8>(),
                                untouched.bytes(),
                            )
                        };
                        assert_eq!(
                            &bytes[operation_bytes..],
                            vec![poison.to_ne_bytes()[0]; untouched.bytes() - operation_bytes]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn short_input_conversion_composite_precedes_inaccessible_payload_reads() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let k = kernel(ActivationArithmetic::Float32, true);
        let f = fixture();
        let a = float_owner(dtype, &[2, 32], &[0.; 64]);
        let b = float_owner(dtype, &[2], &[0.; 2]);
        let mut inputs = [a.view(), f[1].view(), b.view()];
        inputs[0].data = nxrt_ep_api::DevicePtr(std::ptr::without_provenance(4096));
        inputs[0].strides = &[64, 2];
        inputs[2].data = nxrt_ep_api::DevicePtr(std::ptr::without_provenance(8192));
        inputs[2].strides = &[2];
        let req = prepare(&k, &inputs);
        let mut backing = vec![u128::MAX; (req.capacity.minimum() as usize).div_ceil(16)];
        let mut y = float_owner(dtype, &[2, 2], &[37.; 4]);
        let workspace = WorkspaceView::new(
            DevicePtrMut(backing.as_mut_ptr().cast()),
            req.capacity.minimum() as usize - 1,
        );
        assert!(
            k.execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], Some(workspace))
                .unwrap_err()
                .to_string()
                .contains("workspace needs")
        );
        assert_eq!(y.bytes, float_owner(dtype, &[2, 2], &[37.; 4]).bytes);
        assert!(backing.iter().all(|&v| v == u128::MAX));
        assert_eq!(k.node_state.cache.activity(), (0, 0));
        // Empty output still validates Host descriptors, but never touches the
        // inaccessible activation/bias payload or requests conversion storage.
        inputs[0].shape = &[0, 32];
        assert_eq!(prepare(&k, &inputs).capacity.minimum(), 0);
        let mut empty = float_owner(dtype, &[0, 2], &[]);
        k.execute_admitted_with_workspace(&inputs, &mut [empty.view_mut()], None)
            .unwrap();
        let metadata = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
            .collect::<Vec<_>>();
        inputs[2].device = nxrt_ir::DeviceId::cuda(0);
        let error = k
            .workspace_requirement_for_execution(&inputs, &[], &metadata, &[], None)
            .unwrap_err();
        assert!(
            error.to_string().contains("bias") && error.to_string().contains("Host"),
            "{error}"
        );
        assert!(k.prepared_projection.borrow().is_none());
    }
}

#[test]
fn converted_inputs_keep_exact_and_shifted_output_aliases_safe() {
    use nxrt_ep_api::DevicePtr;
    use nxrt_ir::DeviceId;
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let width = if dtype == DataType::Float32 { 4 } else { 2 };
        for (arithmetic, dense) in [
            (ActivationArithmetic::Float32, false),
            (ActivationArithmetic::Float32, true),
            (ActivationArithmetic::Q8_0, false),
        ] {
            for source in [0, 2] {
                for destination in [16 - width, 16, 16 + width] {
                    let k = kernel(arithmetic, dense);
                    let f = fixture();
                    let av = f[0]
                        .to_f32()
                        .into_iter()
                        .flat_map(|v| [v, f32::NAN])
                        .collect::<Vec<_>>();
                    let bv = f[2]
                        .to_f32()
                        .into_iter()
                        .flat_map(|v| [v, f32::NAN])
                        .collect::<Vec<_>>();
                    let owners = [
                        float_owner(dtype, &[2, 32], &av),
                        Owned::u8(&[2, 1, 34], &f[1].bytes),
                        float_owner(dtype, &[2], &bv),
                    ];
                    let mut backing = vec![0u128; (owners[source].bytes.len() + 64).div_ceil(16)];
                    let base = backing.as_mut_ptr().cast::<u8>();
                    // SAFETY: source/destination ranges fit the owner. Raw views
                    // are used until execution ends; final read occurs afterward.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            owners[source].bytes.as_ptr(),
                            base.add(16),
                            owners[source].bytes.len(),
                        );
                    }
                    let mut inputs = owners.iter().map(Owned::view).collect::<Vec<_>>();
                    inputs[0].strides = &[64, 2];
                    inputs[2].strides = &[2];
                    inputs[source].data = DevicePtr(unsafe { base.add(16).cast() });
                    let mut y = TensorMut::new(
                        DevicePtrMut(unsafe { base.add(destination).cast() }),
                        dtype,
                        &[2, 2],
                        &[2, 1],
                        DeviceId::cpu(),
                    );
                    let req = prepare(&k, &inputs);
                    let mut scratch =
                        vec![u128::MAX; (req.capacity.minimum() as usize).div_ceil(16)];
                    k.execute_admitted_with_workspace(
                        &inputs,
                        std::slice::from_mut(&mut y),
                        Some(view(&mut scratch)),
                    )
                    .unwrap();
                    let actual =
                        unsafe { std::slice::from_raw_parts(base.add(destination), 4 * width) };
                    assert_eq!(
                        actual,
                        float_owner(dtype, &[2, 2], &[127.5, 126.75, -126.5, -127.25]).bytes
                    );
                }
            }
        }
    }
}

#[test]
fn cached_metadata_refines_actual_input_layout_and_failed_views_revoke_the_plan() {
    let k = kernel(ActivationArithmetic::Q8_0, false);
    let f = fixture();
    let av = f[0]
        .to_f32()
        .into_iter()
        .flat_map(|v| [v, f32::NAN])
        .collect::<Vec<_>>();
    let a = Owned::f32(&[av.len()], &av);
    let mut strided = a.view();
    strided.shape = &[2, 32];
    strided.strides = &[64, 2];
    let inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
    let metadata = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
        .collect::<Vec<_>>();
    let cached = k.workspace_requirement(&metadata, &[]).unwrap();
    let base = prepare(&k, &inputs).capacity.minimum();
    for use_strided in [false, true, false, true] {
        let inputs = [
            if use_strided { strided } else { f[0].view() },
            f[1].view(),
            f[2].view(),
        ];
        let req = k
            .workspace_requirement_for_execution(&inputs, &[], &metadata, &[], Some(cached))
            .unwrap()
            .initial_requirement()
            .unwrap();
        assert_eq!(
            req.capacity.minimum(),
            base + if use_strided { 64 * 4 } else { 0 }
        );
        let mut backing = vec![u128::MAX; (req.capacity.minimum() as usize).div_ceil(16)];
        let mut y = Owned::zeros_f32(&[2, 2]);
        k.execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], Some(view(&mut backing)))
            .unwrap();
        check(&y);
    }
    prepare(&k, &inputs);
    let mut invalid = inputs;
    invalid[0].byte_offset = usize::MAX;
    assert!(
        k.workspace_requirement_for_execution(&invalid, &[], &metadata, &[], Some(cached))
            .unwrap_err()
            .to_string()
            .contains("A")
    );
    assert!(k.prepared_projection.borrow().is_none());
}

// Use the actual pool/service and Block cache; no synthetic admission kernel.
#[test]
fn dense_host_ticket_retires_history_refunds_failures_and_reuses_cache_credit() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_ep_api::{
        ExecutionProvider, WorkspaceAdmissionRequest, WorkspaceAllocation,
        WorkspaceExecutionPreparation, WorkspaceTightFloor,
    };
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager};

    fn resolve<'k>(
        kernel: &'k BlockQuantizedMatMulKernel,
        cpu: &crate::CpuExecutionProvider,
        inputs: &[TensorView],
        slot: &mut Option<WorkspaceAllocation>,
        preparation: WorkspaceExecutionPreparation,
        minimum: WorkspaceRequirement,
    ) -> Result<nxrt_ep_api::ResolvedWorkspace<'k>> {
        let service = cpu.synchronous_host_workspace().unwrap();
        preparation.resolve_execution(
            kernel,
            inputs,
            Some(service.execution_proof()),
            WorkspaceTightFloor::Known(minimum),
            |request| -> Result<_> {
                if let WorkspaceAdmissionRequest::Tight(target) = request {
                    let requirement = target.requirement();
                    *slot = Some(service.replace_tight(
                        slot,
                        requirement.capacity.minimum(),
                        requirement.alignment,
                        requirement.role(),
                    )?);
                }
                let owner = slot
                    .as_mut()
                    .expect("fixture owns an active physical workspace");
                Ok(Some(WorkspaceView::new(
                    DevicePtrMut(owner.as_mut_ptr()),
                    owner.len(),
                )))
            },
        )
    }
    let sizing = kernel(ActivationArithmetic::Float32, true);
    let x = Owned::f32(&[2, 32], &[1.; 64]);
    let mut bytes = [1u8; 68];
    for block in bytes.chunks_exact_mut(34) {
        block[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
    }
    let packed = Owned::u8(&[2, 1, 34], &bytes);
    let inputs = [x.view(), packed.view()];
    let minimum = prepare(&sizing, &inputs);
    let dense_bytes = 32 * 2 * std::mem::size_of::<f32>();
    let budget = minimum.capacity.minimum() + dense_bytes as u64;
    let books = RecordingGovernor::new_host(budget);
    let memory = books.weight_memory(HolderId::new(91));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, Arc::new(books.clone())).unwrap();
    let resources = crate::CpuMemoryResources::new(memory.clone(), Default::default())
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
    let cpu = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let k = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        k: 32,
        n: 2,
        format: BlockFormat::Q8_0,
        arithmetic: ActivationArithmetic::Float32,
        packed_b_constant: true,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::new(memory, dense_bytes)),
    };
    let mut slot = Some(
        cpu.allocate_workspace(
            nxrt_ep_api::CapacityRange::exact(budget),
            minimum.alignment,
            minimum.role(),
        )
        .unwrap(),
    );
    let historical = manager.snapshot().unwrap().allocations[0].identity;
    let facts = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
        .collect::<Vec<_>>();
    let preparation = k
        .workspace_requirement_for_execution(&inputs, &[], &facts, &[], None)
        .unwrap();
    assert!(matches!(
        preparation,
        WorkspaceExecutionPreparation::HostAdmission(_)
    ));
    let resolved = resolve(&k, &cpu, &inputs, &mut slot, preparation, minimum).unwrap();
    assert_eq!(
        slot.as_ref().unwrap().len() as u64,
        minimum.capacity.minimum()
    );
    let allocations = manager.snapshot().unwrap().allocations;
    assert_eq!(allocations.len(), 1);
    assert_ne!(allocations[0].identity, historical);
    assert_eq!(manager.process_used(Tier::Host), minimum.capacity.minimum());
    assert_eq!(books.used(Tier::Host), budget);
    assert_eq!(
        k.node_state.cache.stats(),
        (0, 0),
        "admission alone must not decode/publish payload"
    );
    assert_eq!(k.node_state.cache.activity(), (0, 0));
    // Abandoning the dispatch returns its cold ticket and opens the fill gate.
    drop(resolved);
    assert_eq!(books.used(Tier::Host), minimum.capacity.minimum());
    assert!(k.prepared_projection.borrow().is_none());

    let preparation = k
        .workspace_requirement_for_execution(&inputs, &[], &facts, &[], None)
        .unwrap();
    let counts = (books.claims(), books.releases());
    let short = WorkspaceView::new(
        DevicePtrMut(slot.as_mut().unwrap().as_mut_ptr()),
        minimum.capacity.minimum() as usize - 1,
    );
    let error = preparation
        .resolve_execution(
            &k,
            &inputs,
            Some(cpu.synchronous_host_workspace().unwrap().execution_proof()),
            WorkspaceTightFloor::Known(minimum),
            |_| -> Result<_> { Ok(Some(short)) },
        )
        .err()
        .expect("short Host offer must fail before admission");
    assert!(error.to_string().contains("workspace needs"), "{error}");
    assert_eq!((books.claims(), books.releases()), counts);
    assert_eq!(k.node_state.cache.stats(), (0, 0));

    let preparation = k
        .workspace_requirement_for_execution(&inputs, &[], &facts, &[], None)
        .unwrap();
    let resolved = resolve(&k, &cpu, &inputs, &mut slot, preparation, minimum).unwrap();
    let mut wrong = Owned::f32(&[1, 2], &[37.; 2]);
    let error = k
        .execute_in_context(
            &inputs,
            &mut [wrong.view_mut()],
            nxrt_ep_api::resources::KernelExecutionContext::new(resolved.view(), None),
        )
        .unwrap_err();
    assert!(error.to_string().contains("Y must have shape"), "{error}");
    assert_eq!(wrong.to_f32(), [37.; 2]);
    assert_eq!(books.used(Tier::Host), minimum.capacity.minimum());
    assert_eq!(k.node_state.cache.stats(), (0, 0));
    drop(resolved);

    let mut y = Owned::f32(&[2, 2], &[37.; 4]);
    let preparation = k
        .workspace_requirement_for_execution(&inputs, &[y.view_mut()], &facts, &[], None)
        .unwrap();
    let resolved = resolve(&k, &cpu, &inputs, &mut slot, preparation, minimum).unwrap();
    k.execute_in_context(
        &inputs,
        &mut [y.view_mut()],
        nxrt_ep_api::resources::KernelExecutionContext::new(resolved.view(), None),
    )
    .unwrap();
    drop(resolved);
    assert_eq!(y.to_f32(), [32.; 4]);
    assert_eq!(k.node_state.cache.stats(), (1, dense_bytes));
    assert_eq!(k.node_state.cache.activity().1, 1);
    // These counters cover the governed weight/workspace authority. The fixed
    // minimum fixture declines optional upgrades and exercises the valid fallback.
    let counts = (books.claims(), books.releases());
    for factor in 1..=4 {
        let x = Owned::f32(&[2, 32], &[factor as f32 / 4.; 64]);
        let inputs = [x.view(), packed.view()];
        let facts = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
            .collect::<Vec<_>>();
        let preparation = k
            .workspace_requirement_for_execution(&inputs, &[y.view_mut()], &facts, &[], None)
            .unwrap();
        let resolved = resolve(&k, &cpu, &inputs, &mut slot, preparation, minimum).unwrap();
        k.execute_in_context(
            &inputs,
            &mut [y.view_mut()],
            nxrt_ep_api::resources::KernelExecutionContext::new(resolved.view(), None),
        )
        .unwrap();
        drop(resolved);
        assert_eq!(y.to_f32(), [8. * factor as f32; 4]);
        assert_eq!(
            (books.claims(), books.releases()),
            counts,
            "warm cache and already owned workspace must not negotiate quota"
        );
    }
    assert_eq!(k.node_state.cache.activity().1, 1);
    drop(k);
    assert_eq!(books.used(Tier::Host), minimum.capacity.minimum());
    cpu.deallocate_workspace(slot.take().unwrap()).unwrap();
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn dense_operation_workspace_uses_funded_peak_or_minimum_and_reuses_warm_credit() {
    use nxrt_ep_api::{
        ExecutionProvider, WorkspaceAdmissionRequest, WorkspaceTightFloor, WorkspaceUpgradeAttempts,
    };
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryAuthorityId,
        MemoryGovernor, MemoryLease, ProcessMemoryManager,
    };
    // Optional packing requires non-reclaiming range admission, not merely
    // spare quota. RecordingGovernor intentionally lacks that capability; on
    // native x86 its larger packing layout therefore cannot be upgraded even
    // with a roomy budget (zero-panel backends masked this fixture mistake).
    struct CountingRangeGovernor {
        ledger: LedgerGovernor,
        calls: std::sync::atomic::AtomicUsize,
    }
    impl CountingRangeGovernor {
        fn calls(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::Relaxed)
        }
    }
    impl MemoryGovernor for CountingRangeGovernor {
        fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
            self.ledger.authority_id(tier)
        }
        fn reserve(
            &self,
            tier: Tier,
            bytes: u64,
            role: nxrt_memory_api::MemoryRole,
            holder: HolderId,
        ) -> std::result::Result<MemoryLease, nxrt_memory_api::MemoryError> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.ledger.reserve(tier, bytes, role, holder)
        }
        fn try_reserve_range(
            &self,
            tier: Tier,
            capacity: nxrt_ep_api::CapacityRange,
            role: nxrt_memory_api::MemoryRole,
            holder: HolderId,
        ) -> std::result::Result<Option<MemoryLease>, nxrt_memory_api::MemoryError> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // Delegate the atomic non-reclaiming grant and the lease's actual
            // release accounting to the same real ledger as mandatory grants.
            self.ledger.try_reserve_range(tier, capacity, role, holder)
        }
        fn available(&self, tier: Tier) -> u64 {
            self.ledger.available(tier)
        }
        fn used(&self, tier: Tier) -> u64 {
            self.ledger.used(tier)
        }
    }
    let mut bytes = [1u8; 68];
    for block in bytes.chunks_exact_mut(34) {
        block[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
    }
    let packed = Owned::u8(&[2, 1, 34], &bytes);
    let first = Owned::f32(&[2, 32], &[1.; 64]);
    let inputs = [first.view(), packed.view()];
    let sizing = kernel(ActivationArithmetic::Float32, true);
    let minimum = prepare(&sizing, &inputs);
    let preferred = sizing
        .prepared_projection
        .borrow()
        .as_ref()
        .unwrap()
        .preferred;
    for roomy in [false, true] {
        let budget =
            minimum.capacity.minimum() + 256 + if roomy { preferred.bytes() as u64 } else { 0 };
        let books = Arc::new(CountingRangeGovernor {
            ledger: LedgerGovernor::new(LeaseLedger::new_for_device(
                nxrt_memory_api::DeviceKey::HOST,
                0,
                budget,
                0,
            )),
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let memory =
            crate::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(91)).unwrap();
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = crate::CpuMemoryResources::new(memory.clone(), Default::default())
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
        let cpu = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
        let mut k = kernel(ActivationArithmetic::Float32, true);
        k.node_state = BlockNodeState::new(WeightCache::new(memory, 256));
        let mut slot = Some(
            cpu.allocate_workspace(minimum.capacity, minimum.alignment, minimum.role())
                .unwrap(),
        );
        let service = cpu.synchronous_host_workspace().unwrap();
        let mut attempts = WorkspaceUpgradeAttempts::default();
        let mut warm_counts = None;
        for factor in 1..=5 {
            let x = Owned::f32(&[2, 32], &[factor as f32; 64]);
            let inputs = [x.view(), packed.view()];
            let facts = inputs
                .iter()
                .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
                .collect::<Vec<_>>();
            let preparation = k
                .workspace_requirement_for_execution(&inputs, &[], &facts, &[], None)
                .unwrap();
            let resolved = preparation
                .resolve_execution(
                    &k,
                    &inputs,
                    Some(service.execution_proof()),
                    WorkspaceTightFloor::Known(minimum),
                    |request| -> Result<_> {
                        match request {
                            WorkspaceAdmissionRequest::Fit(_) => {}
                            WorkspaceAdmissionRequest::Upgrade { preferred, .. } => {
                                attempts.try_upgrade(service, &mut slot, preferred)?;
                            }
                            WorkspaceAdmissionRequest::Tight(_) => {
                                panic!("mandatory weights fit before optional packing")
                            }
                        }
                        let owner = slot.as_mut().unwrap();
                        Ok(Some(WorkspaceView::new(
                            DevicePtrMut(owner.as_mut_ptr()),
                            owner.len(),
                        )))
                    },
                )
                .unwrap();
            let mut y = Owned::f32(&[2, 2], &[37.; 4]);
            k.execute_in_context(
                &inputs,
                &mut [y.view_mut()],
                nxrt_ep_api::resources::KernelExecutionContext::new(resolved.view(), None),
            )
            .unwrap();
            drop(resolved);
            assert_eq!(y.to_f32(), [32. * factor as f32; 4]);
            assert_eq!(k.node_state.cache.stats(), (1, 256));
            assert_eq!(k.node_state.cache.activity().1, 1);
            let owner = slot.as_ref().unwrap();
            assert_eq!(books.used(Tier::Host), owner.len() as u64 + 256);
            if roomy {
                assert!(
                    preferred
                        .bind(Some(WorkspaceView::new(
                            DevicePtrMut(owner.as_ptr().cast_mut()),
                            owner.len()
                        )))
                        .is_ok()
                );
            }
            assert!(minimum.capacity.minimum() <= owner.len() as u64);
            assert!(minimum.alignment <= owner.alignment());
            if !roomy && preferred.bytes() > minimum.capacity.minimum() as usize {
                assert_eq!(owner.len() as u64, minimum.capacity.minimum());
                assert!(
                    preferred
                        .bind(Some(WorkspaceView::new(
                            DevicePtrMut(owner.as_ptr().cast_mut()),
                            owner.len(),
                        )))
                        .is_err(),
                    "a tight budget must keep the valid minimum instead of unfunded packing"
                );
            }
            // Every mandatory/range admission is counted. A return without a
            // replacement would violate the exact used-bytes check above; a
            // return/reborrow would increase this counter even if usage matched.
            let counts = books.calls();
            if let Some(warm) = warm_counts {
                assert_eq!(
                    counts, warm,
                    "warm weights and optional refusal must not reissue mandatory or range quota"
                );
            } else {
                warm_counts = Some(counts);
            }
        }
        drop(k);
        cpu.deallocate_workspace(slot.take().unwrap()).unwrap();
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[test]
fn unaddressable_optional_dense_expansion_preserves_valid_streamed_metadata() {
    let mut k = kernel(ActivationArithmetic::Float32, true);
    k.n = isize::MAX as usize / 64;
    assert!(std::alloc::Layout::array::<f32>(k.k * k.n).is_err());
    assert!(std::alloc::Layout::array::<u8>(34 * k.n).is_ok());
    assert!(std::alloc::Layout::array::<f32>(k.n).is_ok());
    let a = Owned::f32(&[1, 32], &[1.; 32]);
    // Descriptor-only preparation: no slice, identity digest, allocation or
    // execution is permitted for this declared enormous packed bank.
    let sentinel = [0u8; 34];
    let shape = [k.n, 1, 34];
    let packed = TensorView::new(
        nxrt_ep_api::DevicePtr(sentinel.as_ptr().cast()),
        DataType::Uint8,
        &shape,
        &[34, 34, 1],
        nxrt_ir::DeviceId::cpu(),
    );
    let inputs = [a.view(), packed];
    let facts = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
        .collect::<Vec<_>>();
    let preparation = k
        .workspace_requirement_for_execution(&inputs, &[], &facts, &[], None)
        .unwrap();
    let nxrt_ep_api::WorkspaceExecutionPreparation::Ready(requirement) = preparation else {
        panic!("unrepresentable optional cache must not request Host weight admission")
    };
    assert!(requirement.capacity.minimum() > 0);
    let prepared = k.prepared_projection.borrow();
    let prepared = prepared.as_ref().unwrap();
    assert!(matches!(prepared.dense, DenseAdmission::Streamed));
    assert!(prepared.matrix.is_none());
    assert_eq!(k.node_state.cache.stats(), (0, 0));
}

#[test]
fn derived_weight_state_shares_payload_and_source_memo_but_not_live_plans() {
    let first = kernel(ActivationArithmetic::Float32, true);
    let state = first.shareable_constant_state().unwrap();
    let f = fixture();
    let inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
    let requirement = prepare(&first, &inputs);
    let mut backing = vec![0u128; (requirement.capacity.minimum() as usize).div_ceil(16)];
    let mut y = Owned::f32(&[2, 2], &[37.; 4]);
    first
        .execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], Some(view(&mut backing)))
        .unwrap();
    check(&y);
    assert_eq!(first.node_state.identity.stats(), (1, 68));
    assert_eq!(first.node_state.cache.activity().1, 1);
    let mut second = kernel(ActivationArithmetic::Float32, true);
    assert!(second.adopt_shareable_constant_state(state).unwrap());
    assert!(Arc::ptr_eq(&first.node_state, &second.node_state));
    let a = Owned::f32(&[1, 32], &[1.; 32]);
    let inputs = [a.view(), f[1].view(), f[2].view()];
    let requirement = prepare(&second, &inputs);
    let mut scratch = vec![0u128; (requirement.capacity.minimum() as usize).div_ceil(16)];
    assert!(first.prepared_projection.borrow().is_none());
    let mut y = Owned::f32(&[1, 2], &[37.; 2]);
    second
        .execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], Some(view(&mut scratch)))
        .unwrap();
    assert_eq!(y.to_f32(), [32.5, 31.75]);
    assert_eq!(
        first.node_state.identity.stats(),
        (1, 68),
        "a new shape must not hash the same constant payload again"
    );
    assert_eq!(first.node_state.cache.activity().1, 1);
    assert!(first.node_state.cache.activity().0 >= 1);
    prepare(&second, &inputs);
    let original = Arc::clone(&second.node_state);
    assert!(
        second
            .adopt_shareable_constant_state(first.shareable_constant_state().unwrap())
            .unwrap_err()
            .to_string()
            .contains("projection plan")
    );
    assert!(Arc::ptr_eq(&second.node_state, &original));
    assert!(second.prepared_projection.borrow().is_some());
    second.discard_host_workspace_admission();
}

#[test]
fn derived_weight_state_refuses_foreign_configuration_type_and_grant_source() {
    let mut producer = kernel(ActivationArithmetic::Float32, true);
    let state = producer.shareable_constant_state().unwrap();
    for mismatch in 0..4 {
        let mut receiver = kernel(ActivationArithmetic::Float32, true);
        match mismatch {
            0 => receiver.k = 64,
            1 => receiver.n = 3,
            2 => receiver.format = BlockFormat::Mxfp4,
            _ => receiver.node_state = BlockNodeState::new(WeightCache::with_limit(1024)),
        }
        let before = Arc::clone(&receiver.node_state);
        assert!(
            !receiver
                .adopt_shareable_constant_state(state.clone())
                .unwrap()
        );
        assert!(Arc::ptr_eq(&receiver.node_state, &before));
    }
    let mut receiver = kernel(ActivationArithmetic::Float32, true);
    let before = Arc::clone(&receiver.node_state);
    assert!(
        !receiver
            .adopt_shareable_constant_state(Arc::new(7usize))
            .unwrap()
    );
    assert!(Arc::ptr_eq(&receiver.node_state, &before));
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_governor::HolderId;
    let books = RecordingGovernor::new_host(1024);
    let source = books.weight_memory(HolderId::new(91));
    let foreign = books.weight_memory(HolderId::new(91));
    producer.node_state = BlockNodeState::new(WeightCache::new(source, 1 << 20));
    let state = producer.shareable_constant_state().unwrap();
    receiver.node_state = BlockNodeState::new(WeightCache::new(foreign, 1 << 20));
    let before = Arc::clone(&receiver.node_state);
    assert!(
        receiver
            .adopt_shareable_constant_state(state)
            .unwrap_err()
            .to_string()
            .contains("different derived-weight grant source")
    );
    assert!(Arc::ptr_eq(&receiver.node_state, &before));
    for (arithmetic, dense) in [
        (ActivationArithmetic::Q8_0, true),
        (ActivationArithmetic::Float32, false),
    ] {
        let streamed = kernel(arithmetic, dense);
        assert!(streamed.shareable_constant_state().is_none());
    }
}
