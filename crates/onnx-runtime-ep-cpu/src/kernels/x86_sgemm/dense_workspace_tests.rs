use super::*;
use onnx_runtime_ep_api::DevicePtrMut;

fn lane(storage: &mut [MaybeUninit<f32>], bytes: usize) -> WorkspaceView {
    WorkspaceView::new(DevicePtrMut(storage.as_mut_ptr().cast()), bytes)
}

#[test]
fn serial_panel_retains_one_target_task_and_ignores_ambient_pool_width() {
    let p = Plan::new(7, 257, 1025, false).unwrap();
    let cols = 1025usize.div_ceil(16).clamp(1, 16) * 16;
    assert_eq!((p.packing.strip_cols, p.packing.slots), (cols, 1));
    assert!(!p.packing.is_parallel());
    let bytes = p.allocation_layout().size();
    let mut storage = vec![MaybeUninit::new(73.0f32); bytes / 4 + 7];
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            p.packing.validate_pool().unwrap();
            // SAFETY: complete exclusive backing; serial packing has no pool affinity.
            let mut bound = unsafe { p.bind(Some(lane(&mut storage, bytes))) }.unwrap();
            let a = vec![2.; 7 * 257];
            let (packed, panels) = bound.prepare_a(&a).unwrap();
            assert_eq!(packed.len(), 7usize.div_ceil(6) * 257 * 6);
            assert!(panels.iter().all(|v| unsafe { v.assume_init() } == 73.));
        });
    assert!(
        storage[bytes / 4..]
            .iter()
            .all(|v| unsafe { v.assume_init() } == 73.)
    );
}

#[test]
fn nn_a_rows_and_padding_are_fully_rewritten_before_phase_reuse() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let p = Plan::new(7, 257, 65, true).unwrap();
            let bytes = p.allocation_layout().size();
            let mut storage = vec![MaybeUninit::new(73.0f32); bytes / 4 + 7];
            {
                // SAFETY: exact exclusive loan, disjoint source/destination matrices.
                let mut bound = unsafe { p.bind(Some(lane(&mut storage, bytes))) }.unwrap();
                for batch in 0..3 {
                    let a: Vec<_> = (0..7 * 257).map(|i| (i + batch * 7) as f32 / 8.).collect();
                    let (packed, _) = bound.prepare_a(&a).unwrap();
                    for ip in 0..2 {
                        for depth in 0..257 {
                            for row in 0..6 {
                                let source = ip * 6 + row;
                                let expected = if source < 7 {
                                    a[source * 257 + depth]
                                } else {
                                    0.
                                };
                                assert_eq!(
                                    packed[(ip * 257 + depth) * 6 + row].to_bits(),
                                    expected.to_bits()
                                );
                            }
                        }
                    }
                }
            }
            assert!(
                storage[bytes / 4..]
                    .iter()
                    .all(|v| unsafe { v.assume_init() } == 73.)
            );
        });
}

#[test]
fn nn_b_pack_preserves_every_payload_bit_and_only_initializes_consumed_depths() {
    use super::super::{KC, NR, pack_b};
    let (k, n) = (513usize, 33usize);
    let mut b = vec![0.; k * n];
    for batch in 0..2 {
        for (i, v) in b.iter_mut().enumerate() {
            *v = f32::from_bits(
                (i as u32)
                    .wrapping_mul(1664525)
                    .wrapping_add(1013904223 + batch),
            );
        }
        for pc in (0..k).step_by(KC) {
            let kc = KC.min(k - pc);
            let mut dst = vec![MaybeUninit::new(73.0f32); n.div_ceil(NR) * KC * NR + 7];
            pack_b(&b, &mut dst, k, n, pc, kc, 0, n);
            for ip in 0..n.div_ceil(NR) {
                for depth in 0..KC {
                    for col in 0..NR {
                        let feature = ip * NR + col;
                        let expected = if depth >= kc {
                            73.
                        } else if feature >= n {
                            0.
                        } else {
                            b[(pc + depth) * n + feature]
                        };
                        assert_eq!(
                            unsafe { dst[(ip * KC + depth) * NR + col].assume_init() }.to_bits(),
                            expected.to_bits()
                        );
                    }
                }
            }
            assert!(
                dst[n.div_ceil(NR) * KC * NR..]
                    .iter()
                    .all(|v| unsafe { v.assume_init() } == 73.)
            );
        }
    }
}

#[test]
fn complete_nn_storage_and_matrix_preflight_refuse_without_writes() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let p = Plan::new(7, 3, 5, true).unwrap();
            let bytes = p.allocation_layout().size();
            let mut storage = vec![MaybeUninit::new(73.0f32); bytes / 4 + 7];
            assert!(p.validate(&[0.; 20], &[0.; 15], &[0.; 35]).is_err());
            assert!(p.validate(&[0.; 21], &[0.; 14], &[0.; 35]).is_err());
            assert!(p.validate(&[0.; 21], &[0.; 15], &[0.; 34]).is_err());
            // SAFETY: malformed short offer must reject before touching live storage.
            assert!(unsafe { p.bind(Some(lane(&mut storage, bytes - 1))) }.is_err());
            assert!(storage.iter().all(|v| unsafe { v.assume_init() } == 73.));
        });
    for dims in [(usize::MAX, 2, 1), (1, usize::MAX, 2), (1, 1, usize::MAX)] {
        assert!(Plan::new(dims.0, dims.1, dims.2, true).is_err());
    }
    for dims in [(0, usize::MAX, 17), (17, usize::MAX, 0), (7, 0, 9)] {
        let p = Plan::new(dims.0, dims.1, dims.2, true).unwrap();
        assert_eq!(p.allocation_layout().size(), 0);
        // SAFETY: empty plan needs no storage or pool.
        unsafe { p.bind(None) }.unwrap();
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn borrowed_nn_matches_the_existing_parallel_and_serial_recipe() {
    if !crate::backend::require_simd_x86(
        "borrowed_nn_matches_the_existing_parallel_and_serial_recipe",
    ) {
        return;
    }
    for workers in [1usize, 4] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                for (m, k, n) in [
                    (1usize, 1usize, 1usize),
                    (5, 255, 17),
                    (7, 257, 65),
                    (13, 513, 513),
                ] {
                    let a: Vec<_> = (0..m * k).map(|i| (i % 31) as f32 / 8. - 1.).collect();
                    let b: Vec<_> = (0..k * n).map(|i| (i % 29) as f32 / 16. - 0.5).collect();
                    for parallel in [false, true] {
                        let p = Plan::new(m, k, n, parallel).unwrap();
                        let bytes = p.allocation_layout().size();
                        let mut storage = vec![MaybeUninit::<f32>::uninit(); bytes / 4];
                        let mut got = vec![0.; m * n];
                        let mut expected = got.clone();
                        super::super::sgemm_simd_packed_impl(
                            &a,
                            &b,
                            &mut expected,
                            m,
                            k,
                            n,
                            parallel,
                        );
                        // SAFETY: actual ISA guard, complete disjoint matrices/backing.
                        unsafe {
                            p.bind(Some(lane(&mut storage, bytes)))
                                .unwrap()
                                .run(&a, &b, &mut got)
                        }
                        .unwrap();
                        assert_eq!(
                            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                        );
                    }
                }
            });
    }
}

#[test]
fn optional_packing_capacity_declines_without_weakening_required_errors() {
    let k = (isize::MAX as usize / 16) & !15;
    assert!(std::alloc::Layout::array::<f32>(2 * k).is_ok());
    assert!(std::alloc::Layout::array::<f32>(k).is_ok());
    assert!(std::alloc::Layout::array::<f32>(6 * k).is_err());
    assert!(Plan::optional(2, k, 1, false).unwrap().is_none());
    assert!(Plan::new(2, k, 1, false).is_err());
}
