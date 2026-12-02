use super::*;
use crate::kernels::testutil::{Owned, PreparedTestKernel, Repacked};
use onnx_runtime_ep_api::{DevicePtrMut, WorkspaceRequirement};
use onnx_runtime_ir::{
    DeviceId, NodeId,
    dequantize_packed::{Format, Metadata},
};

fn fixture(packed: [bool; 2]) -> (RoutedMoe, [Owned; 8]) {
    fixture_with(packed, [Format::Q4_0, Format::Q8_0], 2)
}
pub(super) fn fixture_with(
    packed: [bool; 2],
    formats: [Format; 2],
    t: usize,
) -> (RoutedMoe, [Owned; 8]) {
    let width = formats.iter().map(|f| f.block().0).max().unwrap();
    fixture_shaped(packed, formats, t, width)
}
fn fixture_shaped(
    packed: [bool; 2],
    formats: [Format; 2],
    t: usize,
    width: usize,
) -> (RoutedMoe, [Owned; 8]) {
    let (e, h, i) = (3, width, width);
    let mut f = std::array::from_fn(|_| Owned::u8(&[0], &[]));
    f[0] = Owned::f32(&[t, h], &vec![0.13; t * h]);
    f[1] = Owned::f32(
        &[t, e],
        &(0..t)
            .flat_map(|row| {
                if row % 2 == 0 {
                    [1., 1., 2.]
                } else {
                    [2., -20., 1.]
                }
            })
            .collect::<Vec<_>>(),
    );
    let mut encodings = Vec::new();
    for (p, (n, d)) in [(2 * i, h), (h, i)].into_iter().enumerate() {
        let slot = 2 + 3 * p;
        if packed[p] {
            let format = formats[p];
            let mut node = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
            node.attributes
                .insert("format".into(), Attribute::String(format.name().into()));
            node.attributes.insert(
                "shape".into(),
                Attribute::Ints(vec![e as i64, n as i64, d as i64]),
            );
            let m = Metadata::from_node(&node).unwrap();
            f[slot] = Owned::u8(&[m.packed_bytes()], &vec![0x11; m.packed_bytes()]);
            encodings.push(BankFormat::Packed(m));
        } else {
            f[slot] = Owned::u8(&[e, n, d / 2], &vec![0x88; e * n * d / 2]);
            f[slot + 1] = Owned::f32(&[e, n, d / 2], &vec![0.125; e * n * d / 2]);
            f[slot + 2] = Owned::u8(
                &[e, n, (d / 2).div_ceil(2)],
                &vec![0x77; e * n * (d / 2).div_ceil(2)],
            );
            encodings.push(BankFormat::Affine { block: 2, zero: 7 });
        }
    }
    let mut encodings = encodings.into_iter();
    (
        RoutedMoe {
            k: 2,
            semantics: SelectedLogits {
                alpha: 1.3,
                beta: 0.2,
                limit: 7.,
            },
            first: encodings.next().unwrap(),
            down: encodings.next().unwrap(),
        },
        f,
    )
}
pub(super) fn views<'a>(f: &'a [Owned; 8], packed: [bool; 2]) -> Vec<TensorView<'a>> {
    let mut v = f.iter().map(Owned::view).collect::<Vec<_>>();
    for (p, &packed) in packed.iter().enumerate() {
        if packed {
            v[3 + 3 * p] = TensorView::absent(DataType::Undefined);
            v[4 + 3 * p] = TensorView::absent(DataType::Undefined);
        }
    }
    v
}
fn requirement(k: &RoutedMoe, inputs: &[TensorView], out: &TensorMut) -> WorkspaceRequirement {
    let metadata = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
        .collect::<Vec<_>>();
    let facts = [OutputMetadata::from_view(out)];
    assert!(matches!(
        k.workspace_requirement(&metadata, &facts).unwrap(),
        WorkspacePreparation::Deferred
    ));
    k.workspace_requirement_for_execution(
        inputs,
        std::slice::from_ref(out),
        &metadata,
        &facts,
        Some(WorkspacePreparation::Deferred),
    )
    .unwrap()
    .require_ready()
    .unwrap()
}
fn bits(v: Vec<f32>) -> Vec<u32> {
    v.into_iter().map(f32::to_bits).collect()
}

#[test]
fn packed_and_mixed_rows_use_exact_arena_and_refuse_before_all_source_reads() {
    for packed in [[true, true], [true, false], [false, true]] {
        let (k, f) = fixture(packed);
        let mut expected = Owned::zeros_f32(&[2, 32]);
        k.execute_prepared(&views(&f, packed), &mut [expected.view_mut()])
            .unwrap();
        for mode in 0..6 {
            let x = Repacked::new(&f[0], mode);
            let router = Repacked::new(&f[1], mode);
            let mut inputs = views(&f, packed);
            inputs[0] = x.view();
            inputs[1] = router.view();
            let mut out = Owned::f32(&[2, 32], &[123.; 64]);
            let req = requirement(&k, &inputs, &out.view_mut());
            let floats = 100 + if matches!(mode, 0 | 1 | 5) { 0 } else { 35 };
            assert_eq!(
                req.capacity.minimum(),
                ((floats * 4usize).next_multiple_of(align_of::<usize>()) + 3 * size_of::<usize>())
                    as u64
            );
            k.execute_prepared(&inputs, &mut [out.view_mut()]).unwrap();
            assert_eq!(bits(out.to_f32()), bits(expected.to_f32()));
            out = Owned::f32(&[2, 32], &[123.; 64]);
            for input in &mut inputs {
                if !input.is_absent() {
                    input.data =
                        DevicePtr((16 + usize::from(mode == 4)) as *const std::ffi::c_void);
                }
            }
            let req = requirement(&k, &inputs, &out.view_mut());
            let mut memory =
                vec![0xaaaaaaaaaaaaaaaau128; (req.capacity.minimum() as usize).div_ceil(16) + 1];
            let ptr = memory.as_mut_ptr().cast::<u8>();
            for lane in [
                None,
                Some(WorkspaceView::new(
                    DevicePtrMut(ptr.cast()),
                    req.capacity.minimum() as usize - 1,
                )),
                Some(WorkspaceView::new(
                    DevicePtrMut(unsafe { ptr.add(1).cast() }),
                    req.capacity.minimum() as usize,
                )),
            ] {
                assert!(
                    k.execute_in_context(
                        &inputs,
                        &mut [out.view_mut()],
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(lane, None)
                    )
                    .is_err()
                );
                assert_eq!(out.to_f32(), [123.; 64]);
                assert!(memory.iter().all(|&v| v == 0xaaaaaaaaaaaaaaaau128));
            }
        }
    }
}

#[test]
fn packed_and_mixed_output_staging_protects_every_present_source_and_padding() {
    for packed in [[true, true], [true, false], [false, true]] {
        let (k, f) = fixture(packed);
        let original = views(&f, packed);
        let mut expected = Owned::zeros_f32(&[2, 32]);
        k.execute_prepared(&original, &mut [expected.view_mut()])
            .unwrap();
        for source in 0..8 {
            if original[source].is_absent() {
                continue;
            }
            for (destination, tiled) in [8usize, 16, 24]
                .into_iter()
                .flat_map(|d| [false, true].map(|t| (d, t)))
            {
                let mut memory = vec![
                    0xccccccccccccccccccccccccccccccccu128;
                    (f[source].bytes.len() + 384).div_ceil(16)
                ];
                let ptr = memory.as_mut_ptr().cast::<u8>();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        f[source].bytes.as_ptr(),
                        ptr.add(16),
                        f[source].bytes.len(),
                    );
                }
                let before = unsafe { std::slice::from_raw_parts(ptr, memory.len() * 16) }.to_vec();
                let mut inputs = views(&f, packed);
                inputs[source].data = DevicePtr(unsafe { ptr.add(16).cast() });
                let mut out = TensorMut::new(
                    DevicePtrMut(unsafe { ptr.add(destination).cast() }),
                    DataType::Float32,
                    &[2, 32],
                    &[32, 1],
                    DeviceId::cpu(),
                );
                if tiled {
                    let mut scratch = vec![0u128; 256];
                    let lane = WorkspaceView::new(
                        DevicePtrMut(scratch.as_mut_ptr().cast()),
                        scratch.len() * 16,
                    );
                    k.execute_in_context(
                        &inputs,
                        std::slice::from_mut(&mut out),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(lane),
                            None,
                        ),
                    )
                    .unwrap();
                } else {
                    k.execute_prepared(&inputs, std::slice::from_mut(&mut out))
                        .unwrap();
                }
                let after = unsafe { std::slice::from_raw_parts(ptr, memory.len() * 16) };
                let got = after[destination..destination + 256]
                    .chunks_exact(4)
                    .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
                    .collect();
                assert_eq!(
                    bits(got),
                    bits(expected.to_f32()),
                    "{packed:?} source={source} destination={destination}"
                );
                for index in 0..after.len() {
                    if !(destination..destination + 256).contains(&index) {
                        assert_eq!(after[index], before[index]);
                    }
                }
            }
        }
    }
}

#[test]
fn packed_banks_reject_conflicting_slots_and_strides_with_projection_context() {
    let (k, f) = fixture([true, true]);
    let mut out = Owned::f32(&[2, 32], &[123.; 64]);
    for bank in 0..2 {
        let mut inputs = views(&f, [true, true]);
        inputs[3 + 3 * bank] = f[0].view();
        let metadata = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
            .collect::<Vec<_>>();
        let e = k
            .workspace_requirement(&metadata, &[OutputMetadata::from_view(&out.view_mut())])
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(if bank == 0 {
                "first expert bank"
            } else {
                "down expert bank"
            }) && e.contains("absent"),
            "{e}"
        );
        let storage = Repacked::new(&f[2 + 3 * bank], 2);
        let mut inputs = views(&f, [true, true]);
        inputs[2 + 3 * bank] = storage.view();
        assert!(!k.supports_strided_input(2 + 3 * bank));
        let e = k
            .execute_prepared(&inputs, &mut [out.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(e.contains("contiguous"), "{e}");
        assert_eq!(out.to_f32(), [123.; 64]);
    }
}

#[test]
fn tiled_rank_waves_match_baseline_bits_across_formats_layouts_and_partial_tiles() {
    for &format in Format::ALL {
        for packed in [[true, true], [true, false], [false, true], [false, false]] {
            let (mut k, mut f) = fixture_shaped(packed, [format, format], 7, 2 * format.block().0);
            let hidden = f[0].shape[1];
            f[0] = Owned::f32(
                &[7, hidden],
                &(0..7 * hidden)
                    .map(|n| (n as i32 % 23 - 11) as f32 * 0.03)
                    .collect::<Vec<_>>(),
            );
            let router_values = f[1].to_f32();
            let activation_values = f[0].to_f32();
            for topk in [1, 2, 3] {
                k.k = topk;
                // Includes ties, a masked tiny probability, and all-masked NaN
                // softmax rows. Projection values remain independently varied.
                for special in [false, true] {
                    if format != Format::Q4_0 && (topk != 3 || !special) {
                        continue;
                    }
                    f[1] = Owned::f32(&[7, 3], &router_values);
                    f[0] = Owned::f32(&[7, hidden], &activation_values);
                    if special {
                        f[0].bytes[..4].copy_from_slice(&f32::NAN.to_ne_bytes());
                        f[0].bytes[6 * hidden * 4..6 * hidden * 4 + 4]
                            .copy_from_slice(&f32::INFINITY.to_ne_bytes());
                        f[1] = Owned::f32(
                            &[7, 3],
                            &[
                                1.,
                                1.,
                                2.,
                                2.,
                                -20.,
                                1.,
                                f32::NAN,
                                0.,
                                1.,
                                f32::INFINITY,
                                0.,
                                1.,
                                f32::NEG_INFINITY,
                                f32::NEG_INFINITY,
                                f32::NEG_INFINITY,
                                0.,
                                0.,
                                0.,
                                3.,
                                -100.,
                                2.,
                            ],
                        );
                    }
                    let original = views(&f, packed);
                    let mut expected = Owned::zeros_f32(&[7, hidden]);
                    k.execute_prepared(&original, &mut [expected.view_mut()])
                        .unwrap();
                    for mode in [0, 2, 4] {
                        if format != Format::Q4_0 && mode != 2 {
                            continue;
                        }
                        let x = Repacked::new(&f[0], mode);
                        let router = Repacked::new(&f[1], mode);
                        let mut inputs = views(&f, packed);
                        inputs[0] = x.view();
                        inputs[1] = router.view();
                        let metadata = inputs
                            .iter()
                            .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
                            .collect::<Vec<_>>();
                        let facts = [OutputMetadata::from_view(&expected.view_mut())];
                        let g = Geometry::new(&k, &metadata, &facts).unwrap();
                        let xr = Rows::new(OP, "X", &inputs[0]).unwrap().scratch_len();
                        let rr = Rows::new(OP, "router", &inputs[1]).unwrap().scratch_len();
                        for capacity in [2, 3, 7] {
                            if format != Format::Q4_0 && capacity != 3 {
                                continue;
                            }
                            let plan = tiles::TilePlan::new(
                                &g,
                                k.k,
                                xr,
                                rr,
                                std::num::NonZeroUsize::new(capacity).unwrap(),
                            )
                            .unwrap();
                            let bytes = plan.workspace.requirement().capacity.minimum() as usize;
                            let mut memory = vec![0u128; bytes.div_ceil(16)];
                            let lane =
                                WorkspaceView::new(DevicePtrMut(memory.as_mut_ptr().cast()), bytes);
                            assert_eq!(
                                tiles::TilePlan::select(&g, k.k, xr, rr, Some(lane))
                                    .unwrap()
                                    .unwrap()
                                    .capacity
                                    .get(),
                                capacity
                            );
                            let mut actual = Owned::f32(&[7, hidden], &vec![123.; 7 * hidden]);
                            k.execute_in_context(
                                &inputs,
                                &mut [actual.view_mut()],
                                onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                    Some(lane),
                                    None,
                                ),
                            )
                            .unwrap();
                            assert_eq!(
                                bits(actual.to_f32()),
                                bits(expected.to_f32()),
                                "{} packed={packed:?} mode={mode} k={topk} B={capacity} special={special}",
                                format.name()
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn tile_capacity_uses_only_existing_loan_and_caps_extra_bytes() {
    let (k, f) = fixture_with([true, true], [Format::Q4_0, Format::Q8_0], 4096);
    let inputs = views(&f, [true, true]);
    let mut out = Owned::zeros_f32(&[4096, 32]);
    let metadata = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
        .collect::<Vec<_>>();
    let facts = [OutputMetadata::from_view(&out.view_mut())];
    let mut g = Geometry::new(&k, &metadata, &facts).unwrap();
    let baseline = g.plan(k.k, 0, 0).unwrap().requirement().capacity.minimum() as usize;
    let lane = |bytes| Some(WorkspaceView::new(DevicePtrMut(16usize as *mut _), bytes));
    for bytes in [0, baseline - 1, baseline, baseline + 1] {
        assert!(
            tiles::TilePlan::select(&g, k.k, 0, 0, lane(bytes))
                .unwrap()
                .is_none()
        );
    }
    let capped = tiles::TilePlan::select(&g, k.k, 0, 0, lane(baseline + 256 * 1024))
        .unwrap()
        .unwrap();
    let unlimited = tiles::TilePlan::select(&g, k.k, 0, 0, lane(usize::MAX))
        .unwrap()
        .unwrap();
    assert_eq!(capped.capacity, unlimited.capacity);
    assert!(capped.capacity.get() < g.tokens);
    assert!(capped.workspace.requirement().capacity.minimum() as usize <= baseline + 256 * 1024);
    // A legal baseline whose large candidate tiles overflow must retain B1.
    g.intermediate = usize::MAX / 16;
    assert!(g.plan(k.k, 0, 0).is_ok());
    assert!(
        tiles::TilePlan::select(&g, k.k, 0, 0, lane(usize::MAX))
            .unwrap()
            .is_none()
    );
}

#[test]
fn retained_tile_lane_has_no_warm_issuer_callbacks_and_trims_exactly() {
    use crate::kernels::testutil::RecordingGovernor;
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
    };
    use std::sync::Arc;
    let (k, f) = fixture_with([true, true], [Format::Q4_0, Format::Q8_0], 7);
    let inputs = views(&f, [true, true]);
    let mut y = Owned::zeros_f32(&[7, 32]);
    let minimum = requirement(&k, &inputs, &y.view_mut());
    let capacity = minimum.capacity.minimum() as usize + 1024;
    let books = Arc::new(RecordingGovernor::new_host(capacity as u64));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources =
        crate::CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
    let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let first = provider
        .allocate_workspace(
            onnx_runtime_ep_api::CapacityRange::exact((capacity) as u64),
            minimum.alignment,
            minimum.role(),
        )
        .unwrap();
    let identity = first.managed_owner().unwrap().identity();
    provider.deallocate_workspace(first).unwrap();
    let calls = (books.claims(), books.releases());
    let mut baseline = Owned::zeros_f32(&[7, 32]);
    k.execute_prepared(&inputs, &mut [baseline.view_mut()])
        .unwrap();
    for iteration in 0..128 {
        assert_eq!(requirement(&k, &inputs, &y.view_mut()), minimum);
        let mut backing = provider
            .allocate_workspace(
                onnx_runtime_ep_api::CapacityRange::exact(
                    (minimum.capacity.minimum() as usize) as u64,
                ),
                minimum.alignment,
                minimum.role(),
            )
            .unwrap();
        assert_eq!(backing.managed_owner().unwrap().identity(), identity);
        let bytes = if iteration % 2 == 0 {
            minimum.capacity.minimum() as usize
        } else {
            backing.len()
        };
        let lane = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr()), bytes);
        k.execute_in_context(
            &inputs,
            &mut [y.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(lane), None),
        )
        .unwrap();
        assert_eq!(bits(y.to_f32()), bits(baseline.to_f32()));
        provider.deallocate_workspace(backing).unwrap();
    }
    assert_eq!((books.claims(), books.releases()), calls);
    assert_eq!(books.used(Tier::Host), capacity as u64);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

/// Run under the shared-host lock in release mode. This compares two legal
/// loans to the same kernel, not separate code revisions or whole-model speed.
#[test]
#[ignore = "opt-in release CPU benchmark; requires an exclusive host profiling window"]
fn profile_routed_tile_capacity_ab() {
    use std::time::Instant;
    for format in [Format::Q8_0, Format::Q4K] {
        for (label, tokens, k_value) in [("repeated", 7, 2), ("unique", 3, 1), ("single", 1, 2)] {
            let (mut k, mut f) = fixture_shaped([true, true], [format, format], tokens, 512);
            k.k = k_value;
            f[1] = Owned::f32(
                &[tokens, 3],
                &(0..tokens)
                    .flat_map(|n| {
                        if label == "unique" {
                            match n {
                                0 => [3., 2., 1.],
                                1 => [1., 3., 2.],
                                _ => [2., 1., 3.],
                            }
                        } else {
                            [3., 2., 1.]
                        }
                    })
                    .collect::<Vec<_>>(),
            );
            f[0] = Owned::f32(
                &[tokens, 512],
                &(0..tokens * 512)
                    .map(|n| (n as i32 % 23 - 11) as f32 * 0.03)
                    .collect::<Vec<_>>(),
            );
            let inputs = views(&f, [true, true]);
            let mut out = Owned::zeros_f32(&[tokens, 512]);
            let min = requirement(&k, &inputs, &out.view_mut()).capacity.minimum() as usize;
            let mut memory = vec![0u128; (min + 256 * 1024).div_ceil(16)];
            let pointer = DevicePtrMut(memory.as_mut_ptr().cast());
            let loans = [
                WorkspaceView::new(pointer, min),
                WorkspaceView::new(pointer, memory.len() * 16),
            ];
            k.execute_in_context(
                &inputs,
                &mut [out.view_mut()],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(loans[0]), None),
            )
            .unwrap();
            let expected = bits(out.to_f32());
            for &loan in &loans {
                for _ in 0..3 {
                    k.execute_in_context(
                        &inputs,
                        &mut [out.view_mut()],
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(loan),
                            None,
                        ),
                    )
                    .unwrap();
                }
                assert_eq!(bits(out.to_f32()), expected);
            }
            let mut samples: [Vec<f64>; 2] = std::array::from_fn(|_| Vec::new());
            for round in 0..10 {
                for arm in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                    let start = Instant::now();
                    for _ in 0..5 {
                        k.execute_in_context(
                            &inputs,
                            &mut [out.view_mut()],
                            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                Some(loans[arm]),
                                None,
                            ),
                        )
                        .unwrap();
                        std::hint::black_box(&out);
                    }
                    samples[arm].push(start.elapsed().as_secs_f64() * 1000.0 / 5.0);
                    assert_eq!(bits(out.to_f32()), expected);
                }
            }
            println!(
                "ROUTED_TILE_PERF format={} workload={label} tokens={tokens} hidden=512 intermediate=512 experts=3 topk={k_value} minimum_bytes={min} loan_bytes={} baseline_ms={:?} capacity_ms={:?}",
                format.name(),
                memory.len() * 16,
                samples[0],
                samples[1]
            );
        }
    }
}

#[test]
fn declared_preference_runs_cold_tiles_and_preserves_minimum_only_execution() {
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{
        HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    for packed in [[true, true], [true, false], [false, true]] {
        let (k, f) = fixture_with(packed, [Format::Q4_0, Format::Q8_0], 7);
        let inputs = views(&f, packed);
        let mut expected = Owned::zeros_f32(&[7, 32]);
        k.execute_prepared(&inputs, &mut [expected.view_mut()])
            .unwrap();
        let request = requirement(&k, &inputs, &expected.view_mut());
        assert!(request.capacity.preferred() > request.capacity.minimum());
        assert!(request.capacity.preferred() <= request.capacity.minimum() + 256 * 1024);
        for budget in [request.capacity.minimum(), request.capacity.preferred()] {
            let books = std::sync::Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                onnx_runtime_memory_api::DeviceKey::HOST,
                0,
                budget,
                0,
            )));
            let manager = ProcessMemoryManager::new().unwrap();
            let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
            let weights = crate::DerivedWeightMemory::governed(
                books.as_ref(),
                onnx_runtime_memory_governor::HolderId::new(77),
            )
            .unwrap();
            let resources = crate::CpuMemoryResources::new(weights, Default::default())
                .unwrap()
                .with_workspace_pool(pool.clone())
                .unwrap();
            let provider =
                crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
            let mut owner = provider
                .allocate_workspace(request.capacity, request.alignment, request.role())
                .unwrap();
            assert_eq!(owner.len() as u64, budget);
            let mut actual = Owned::zeros_f32(&[7, 32]);
            let loan = WorkspaceView::new(DevicePtrMut(owner.as_mut_ptr()), owner.len());
            k.execute_in_context(
                &inputs,
                &mut [actual.view_mut()],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(loan), None),
            )
            .unwrap();
            assert_eq!(bits(actual.to_f32()), bits(expected.to_f32()));
            assert_eq!(books.used(Tier::Host), budget);
            provider.deallocate_workspace(owner).unwrap();
            pool.trim_idle(u64::MAX).unwrap();
            assert_eq!(books.used(Tier::Host), 0);
            assert_eq!(manager.process_used(Tier::Host), 0);
        }
    }
}

#[test]
fn empty_tokens_validate_banks_without_workspace_or_output_writes() {
    for packed in [[false, false], [true, false], [false, true], [true, true]] {
        let (k, f) = fixture_with(packed, [Format::Q4_0, Format::Q8_0], 0);
        let inputs = views(&f, packed);
        let mut output = Owned::f32(&[0, 32], &[123.]);
        let metadata = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
            .collect::<Vec<_>>();
        let mut output_view = output.view_mut();
        let facts = [OutputMetadata::from_view(&output_view)];
        assert!(
            matches!(k.workspace_requirement(&metadata, &facts).unwrap(), WorkspacePreparation::Ready(r) if r == WorkspaceRequirement::NONE)
        );
        assert_eq!(
            k.workspace_requirement_for_execution(
                &inputs,
                std::slice::from_ref(&output_view),
                &metadata,
                &facts,
                None
            )
            .unwrap()
            .require_ready()
            .unwrap(),
            WorkspaceRequirement::NONE
        );
        k.execute_in_context(
            &inputs,
            std::slice::from_mut(&mut output_view),
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
        assert_eq!(output.to_f32(), [123.]);
    }
}

#[test]
fn empty_tokens_keep_host_stride_and_scale_guards_before_payload_reads() {
    let (k, mut f) = fixture_with([false, false], [Format::Q4_0, Format::Q8_0], 0);
    // A bad first scale must not be inspected until the down-bank descriptor
    // passes. Error precedence proves both preparations still precede reads.
    f[3].bytes[..4].copy_from_slice(&0f32.to_le_bytes());
    let mut out = Owned::f32(&[0, 32], &[123.]);
    for invalid_stride in [false, true] {
        let mut inputs = views(&f, [false, false]);
        let invalid = [];
        if invalid_stride {
            inputs[5].strides = &invalid;
        } else {
            inputs[5].device = DeviceId::cuda(0);
        }
        let message = k
            .execute(&inputs, &mut [out.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("down expert bank (inputs 5..7)"),
            "{message}"
        );
    }
    let inputs = views(&f, [false, false]);
    let message = k
        .execute(&inputs, &mut [out.view_mut()])
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("first expert bank (inputs 2..4)")
            && message.contains("positive and finite"),
        "{message}"
    );
    assert_eq!(out.to_f32(), [123.]);
}
