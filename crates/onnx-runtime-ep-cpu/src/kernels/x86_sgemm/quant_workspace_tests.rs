use super::*;
use onnx_runtime_ep_api::{DevicePtrMut, WorkspaceView};

fn lane(values: &mut [MaybeUninit<f32>], bytes: usize) -> WorkspaceView {
    WorkspaceView::new(DevicePtrMut(values.as_mut_ptr().cast()), bytes)
}

#[test]
fn quant_capacity_is_packed_a_plus_live_slots_without_a_wide_phase() {
    for workers in [1usize, 2, 8, 64] {
        for (m, k, n) in [(1usize, 1usize, 1usize), (7, 257, 17), (65, 513, 1025)] {
            let p = PackingPlan::with_workers("quant GEBP", m, k, n, workers, 0).unwrap();
            let cols = n.div_ceil(16).div_ceil(workers * 8).clamp(1, 16) * 16;
            let count = n.div_ceil(cols);
            assert_eq!(p.strip_cols, cols);
            assert_eq!(p.slots, workers.min(count));
            assert_eq!(
                p.allocation_layout().size(),
                4 * (m.div_ceil(6) * k * 6 + p.slots * 256 * cols)
            );
        }
    }
    for (m, k, n) in [(usize::MAX, 2, 1), (1, usize::MAX, 2), (1, 1, usize::MAX)] {
        assert!(Plan::new(m, k, n).is_err());
    }
}

#[test]
fn quant_empty_preparation_needs_no_backing_and_zero_geometry_is_checked() {
    for (m, k, n) in [(0, usize::MAX, 17), (17, usize::MAX, 0), (7, 0, 9)] {
        let p = Plan::new(m, k, n).unwrap();
        assert_eq!(p.allocation_layout().size(), 0);
        p.validate(&[], None, &vec![0.; m * n]).unwrap();
        // SAFETY: no payload or typed references for this empty plan.
        let mut b = unsafe { p.bind(None) }.unwrap();
        let (a, panels) = b.prepare_a(&[]).unwrap();
        assert!(a.is_empty() && panels.is_empty());
    }
}

#[test]
fn quant_preflight_rejects_capacity_pool_and_sources_without_payload_writes() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let p = pool.install(|| Plan::new(7, 3, 17).unwrap());
    let bytes = p.allocation_layout().size();
    let mut storage = vec![MaybeUninit::new(73.0f32); bytes / 4 + 8];
    pool.install(|| {
        let ptr = storage.as_mut_ptr().cast::<u8>();
        for view in [
            None,
            Some(WorkspaceView::new(DevicePtrMut(ptr.cast()), bytes - 1)),
            Some(WorkspaceView::new(
                DevicePtrMut(ptr.wrapping_add(1).cast()),
                bytes,
            )),
        ] {
            // SAFETY: malformed offers must reject before typed backing is read/written.
            assert!(unsafe { p.bind(view) }.is_err());
        }
        assert!(p.validate(&[0.; 20], None, &[0.; 119]).is_err());
        assert!(p.validate(&[0.; 21], None, &[0.; 118]).is_err());
        assert!(p.validate(&[0.; 21], Some(&[0.; 16]), &[0.; 119]).is_err());
        // SAFETY: complete exclusive backing, deliberately short A.
        let mut bound = unsafe { p.bind(Some(lane(&mut storage, bytes))) }.unwrap();
        assert!(bound.prepare_a(&[0.; 20]).is_err());
    });
    rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap()
        .install(|| {
            // SAFETY: complete backing but deliberately changed execution pool.
            assert!(unsafe { p.bind(Some(lane(&mut storage, bytes))) }.is_err());
        });
    assert!(storage.iter().all(|v| unsafe { v.assume_init() } == 73.));
}

#[test]
fn quant_a_packing_completely_writes_rows_and_padding_across_dirty_reuse() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        for (m, k, n) in [(1usize, 1usize, 17usize), (5, 129, 1), (7, 257, 65)] {
            let p = Plan::new(m, k, n).unwrap();
            let bytes = p.allocation_layout().size();
            let mut storage = vec![MaybeUninit::new(-73.0f32); bytes / 4 + 7];
            {
                // SAFETY: complete exclusive loan, disjoint from A/output.
                let mut bound = unsafe { p.bind(Some(lane(&mut storage, bytes))) }.unwrap();
                for batch in 0..3 {
                    let a: Vec<_> = (0..m * k).map(|i| (i + batch * 7) as f32 / 8.).collect();
                    let (packed, panels) = bound.prepare_a(&a).unwrap();
                    for panel in 0..m.div_ceil(6) {
                        for depth in 0..k {
                            for row in 0..6 {
                                let actual = packed[(panel * k + depth) * 6 + row];
                                let source_row = panel * 6 + row;
                                let expected = if source_row < m {
                                    a[source_row * k + depth]
                                } else {
                                    0.
                                };
                                assert_eq!(actual.to_bits(), expected.to_bits());
                            }
                        }
                    }
                    assert!(panels.iter().all(|v| unsafe { v.assume_init() } == -73.));
                }
            }
            assert!(
                storage[bytes / 4..]
                    .iter()
                    .all(|v| unsafe { v.assume_init() } == -73.)
            );
        }
    });
}

#[test]
fn quant_b_pack_writes_consumed_prefix_padding_and_preserves_kc_gaps() {
    use super::super::{Int4Weight, Int8Weight, KC, NR, pack_b_quant};
    for bits in [4, 8] {
        for (k, block, n) in [(17usize, 16usize, 19usize), (513, 24, 33), (257, 40, 1)] {
            let blocks = k.div_ceil(block);
            let mut packed = vec![0u8; n * blocks * block * bits / 8];
            let mut scales = vec![0.0f32; n * blocks];
            for batch in 0..2 {
                for (i, v) in packed.iter_mut().enumerate() {
                    *v = (i * 37 + batch * 11) as u8;
                }
                for (i, v) in scales.iter_mut().enumerate() {
                    *v = (i + 1 + batch) as f32 / 32.;
                }
                let w4 = Int4Weight {
                    packed: &packed,
                    zero_points: None,
                    block_size: block,
                    block_count: blocks,
                };
                let w8 = Int8Weight {
                    packed: &packed,
                    zero_points: None,
                    block_size: block,
                    block_count: blocks,
                };
                for pc in (0..k).step_by(KC) {
                    let kc = KC.min(k - pc);
                    let panels = n.div_ceil(NR);
                    let mut dst = vec![MaybeUninit::new(73.0f32); panels * KC * NR + 7];
                    if bits == 4 {
                        pack_b_quant(&w4, &|i| scales[i], &mut dst, pc, kc, 0, n);
                    } else {
                        pack_b_quant(&w8, &|i| scales[i], &mut dst, pc, kc, 0, n);
                    }
                    for panel in 0..panels {
                        for depth in 0..KC {
                            for col in 0..NR {
                                let actual =
                                    unsafe { dst[(panel * KC + depth) * NR + col].assume_init() };
                                let feature = panel * NR + col;
                                let expected = if depth >= kc {
                                    73.
                                } else if feature >= n {
                                    0.
                                } else {
                                    let absolute = pc + depth;
                                    let byte = packed
                                        [feature * blocks * block * bits / 8 + absolute * bits / 8];
                                    let q = if bits == 4 {
                                        (byte >> (4 * (absolute % 2))) & 15
                                    } else {
                                        byte
                                    };
                                    (f32::from(q) - if bits == 4 { 8. } else { 128. })
                                        * scales[feature * blocks + absolute / block]
                                };
                                assert_eq!(
                                    actual.to_bits(),
                                    expected.to_bits(),
                                    "bits={bits} pc={pc} depth={depth} feature={feature}"
                                );
                            }
                        }
                    }
                    assert!(
                        dst[panels * KC * NR..]
                            .iter()
                            .all(|v| unsafe { v.assume_init() } == 73.)
                    );
                }
            }
        }
    }
}
