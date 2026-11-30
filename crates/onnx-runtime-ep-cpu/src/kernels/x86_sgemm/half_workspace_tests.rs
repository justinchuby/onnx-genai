use super::*;
use onnx_runtime_ep_api::DevicePtrMut;

fn lane(values: &mut [MaybeUninit<f32>], bytes: usize) -> WorkspaceView {
    WorkspaceView::new(DevicePtrMut(values.as_mut_ptr().cast()), bytes)
}

#[test]
fn checked_grid_retains_strips_and_charges_phase_max_not_sum() {
    for width in [1usize, 2, 8, 64] {
        for (m, k, n) in [
            (1usize, 1usize, 1usize),
            (7, 257, 17),
            (65, 513, 1025),
            (129, 32, 16385),
        ] {
            let p = Plan::with_workers(HalfFormat::F16, m, k, n, width).unwrap();
            let panels = n
                .div_ceil(NR)
                .div_ceil(width.saturating_mul(8))
                .clamp(1, 16);
            let strip_cols = panels * NR;
            let strips = n.div_ceil(strip_cols);
            let slots = width.min(strips);
            assert_eq!(
                (p.packing.strip_cols, p.packing.strip_count, p.packing.slots),
                (strip_cols, strips, slots)
            );
            assert_eq!(p.packing.m_panels, m.div_ceil(MR));
            assert_eq!(p.packing.panel_width, KC * panels * NR);
            assert_eq!(p.packing.panel_elements, slots * KC * panels * NR);
            assert_eq!(
                p.packing.layout.bytes(),
                4 * (m.div_ceil(MR) * k * MR + (m * k).max(p.packing.panel_elements))
            );
            assert_eq!(p.packing.layout.alignment(), 4);
            assert_eq!(
                p.packing.indexing,
                if width == 1 {
                    SlotIndexing::Serial
                } else if strips < width {
                    SlotIndexing::Task
                } else {
                    SlotIndexing::Worker
                }
            );
        }
    }
    for dims in [(usize::MAX, 2, 1), (1, usize::MAX, 2), (1, 1, usize::MAX)] {
        let error = Plan::with_workers(HalfFormat::F16, dims.0, dims.1, dims.2, 4)
            .err()
            .expect("impossible geometry must fail")
            .to_string();
        assert!(
            error.contains("half GEBP") && error.contains("reduce"),
            "{error}"
        );
    }
    assert!(Plan::with_workers(HalfFormat::F16, 1, 1, 1, 0).is_err());
}

#[test]
fn zero_work_needs_no_worker_or_payload_and_binds_none() {
    for (m, k, n) in [
        (0usize, usize::MAX, 17usize),
        (17, usize::MAX, 0),
        (7, 0, 9),
    ] {
        let p = Plan::new(HalfFormat::F16, m, k, n).unwrap();
        assert_eq!(
            (
                p.packing.workers,
                p.packing.slots,
                p.allocation_layout().size()
            ),
            (0, 0, 0)
        );
        p.packing.validate_pool().unwrap();
        p.validate_slices(&[], &[], &vec![19.; m * n]).unwrap();
        // SAFETY: zero-sized plan borrows no backing and performs no packing.
        let mut b = unsafe { p.bind(None) }.unwrap();
        let prepared = b.prepare_a(&[]).unwrap();
        assert!(prepared.packed.is_empty() && prepared.panels.is_empty());
    }
}

#[test]
fn short_misaligned_and_changed_pool_refuse_before_storage_writes() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let p = pool.install(|| Plan::new(HalfFormat::F16, 7, 257, 17).unwrap());
    let bytes = p.packing.layout.bytes();
    let mut storage = vec![MaybeUninit::new(73.0f32); bytes / 4 + 8];
    pool.install(|| {
        let ptr = storage.as_mut_ptr().cast::<u8>();
        for region in [
            None,
            Some(WorkspaceView::new(DevicePtrMut(ptr.cast()), bytes - 1)),
            Some(WorkspaceView::new(
                DevicePtrMut(ptr.wrapping_add(1).cast()),
                bytes,
            )),
        ] {
            // SAFETY: real backing is live/exclusive; malformed offers must fail
            // before typed references or initialization are performed.
            assert!(unsafe { p.bind(region) }.is_err());
        }
    });
    let other = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    other.install(|| {
        // SAFETY: complete backing, deliberately mismatched execution context.
        let error = unsafe { p.bind(Some(lane(&mut storage, bytes))) }
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("2 workers") && error.contains("has 3"),
            "{error}"
        );
    });
    assert!(storage.iter().all(|v| unsafe { v.assume_init() } == 73.));
}

#[test]
fn source_and_output_preflight_does_not_publish_or_initialize() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let p = Plan::new(HalfFormat::F16, 7, 3, 5).unwrap();
        let mut storage = vec![MaybeUninit::new(73.0f32); p.packing.layout.bytes() / 4];
        assert!(p.validate_slices(&[0; 20], &[0; 15], &[91.; 35]).is_err());
        assert!(p.validate_slices(&[0; 21], &[0; 14], &[91.; 35]).is_err());
        assert!(p.validate_slices(&[0; 21], &[0; 15], &[91.; 36]).is_err());
        {
            // SAFETY: complete exclusive backing; preparation must reject the
            // incomplete source before either phase or packed output is touched.
            let mut b =
                unsafe { p.bind(Some(lane(&mut storage, p.packing.layout.bytes()))) }.unwrap();
            assert!(b.prepare_a(&[0; 20]).is_err());
        }
        assert!(storage.iter().all(|v| unsafe { v.assume_init() } == 73.));
    });
}

#[test]
fn a_phase_writes_padding_then_reuses_the_same_bytes_for_panels() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        for format in [HalfFormat::F16, HalfFormat::Bf16] {
            for (m, k, n) in [
                (1usize, 1usize, 17usize),
                (5, 129, 1),
                (6, 7, 17),
                (7, 257, 65),
                (65, 257, 1),
            ] {
                let p = Plan::new(format, m, k, n).unwrap();
                let len = p.packing.layout.bytes() / 4;
                let mut storage = vec![MaybeUninit::new(f32::from_bits(0x7fc1_1234)); len + 7];
                let phase_base = storage
                    .as_ptr()
                    .wrapping_add(p.packing.m_panels * k * MR)
                    .cast::<f32>();
                {
                    // SAFETY: exact exclusive loan, with a separately owned input.
                    let mut b =
                        unsafe { p.bind(Some(lane(&mut storage, p.packing.layout.bytes()))) }
                            .unwrap();
                    for batch in 0..3 {
                        let values = (0..m * k)
                            .map(|i| ((i + batch * 7) % 31) as f32 / 8.0 - 1.0)
                            .collect::<Vec<_>>();
                        let a = values
                            .iter()
                            .map(|&v| match format {
                                HalfFormat::F16 => half::f16::from_f32(v).to_bits(),
                                HalfFormat::Bf16 => half::bf16::from_f32(v).to_bits(),
                            })
                            .collect::<Vec<_>>();
                        let PreparedA { packed, panels } = b.prepare_a(&a).unwrap();
                        assert_eq!(panels.as_ptr().cast::<f32>(), phase_base);
                        assert_eq!(panels.len(), p.packing.panel_elements);
                        let expected = (0..p.packing.m_panels)
                            .flat_map(|ip| {
                                (0..k).flat_map(move |depth| (0..MR).map(move |r| (ip, depth, r)))
                            })
                            .map(|(ip, depth, r)| {
                                let row = ip * MR + r;
                                if row < m {
                                    values[row * k + depth]
                                } else {
                                    0.0
                                }
                            })
                            .collect::<Vec<_>>();
                        assert_eq!(
                            packed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                        );
                        // Overwrite the old widened phase. Packed A is separate
                        // and immutable; later preparation must not reuse its proof.
                        panels.fill(MaybeUninit::new(-37.0));
                        assert_eq!(
                            packed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                        );
                    }
                }
                assert!(
                    storage[len..]
                        .iter()
                        .all(|v| unsafe { v.assume_init() }.to_bits() == 0x7fc1_1234)
                );
            }
        }
    });
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn borrowed_half_gebp_matches_the_original_pack_and_compute_recipe() {
    use rayon::prelude::*;
    if !crate::backend::has_simd_x86() {
        eprintln!(
            "SKIPPED: actual AVX2/FMA hardware unavailable; portable planning/phase tests do not execute the ISA"
        );
        return;
    }
    for format in [HalfFormat::F16, HalfFormat::Bf16] {
        for (m, k, n) in [
            (1usize, 1usize, 1usize),
            (5, 255, 17),
            (7, 257, 65),
            (13, 513, 513),
        ] {
            let p = Plan::new(format, m, k, n).unwrap();
            let mut storage = vec![MaybeUninit::uninit(); p.packing.layout.bytes() / 4];
            // SAFETY: exact disjoint Host backing, runtime ISA check above.
            let mut bound =
                unsafe { p.bind(Some(lane(&mut storage, p.packing.layout.bytes()))) }.unwrap();
            for batch in 0..2 {
                let a = (0..m * k)
                    .map(|i| encode(format, ((i + batch) % 17) as f32 / 8.0 - 1.0))
                    .collect::<Vec<_>>();
                let b = (0..k * n)
                    .map(|i| encode(format, ((i + 3 * batch) % 19) as f32 / 8.0 - 1.0))
                    .collect::<Vec<_>>();
                let mut expected = vec![f32::NAN; m * n];
                original_recipe(format, &a, &b, &mut expected, m, k, n);
                let mut actual = vec![f32::NAN; m * n];
                // SAFETY: hardware check above; complete sources and exclusive lane.
                unsafe { bound.run(&a, &b, &mut actual) }.unwrap();
                assert_eq!(
                    actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        }
    }

    fn encode(format: HalfFormat, v: f32) -> u16 {
        match format {
            HalfFormat::F16 => half::f16::from_f32(v).to_bits(),
            HalfFormat::Bf16 => half::bf16::from_f32(v).to_bits(),
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn original_recipe(
        format: HalfFormat,
        a: &[u16],
        b: &[u16],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) {
        let mut wide = vec![0.0f32; m * k];
        // SAFETY: the canonical writer overwrites every float and never leaves
        // uninitialized storage; this is the original initialized fixture.
        let wide_target = unsafe {
            std::slice::from_raw_parts_mut(wide.as_mut_ptr().cast::<MaybeUninit<f32>>(), wide.len())
        };
        super::super::widen_half(format, a, wide_target);
        let mut packed = vec![0.0f32; m.div_ceil(MR) * k * MR];
        super::super::pack_a(&wide, &mut packed, m, k);
        drop(wide);
        let widen = super::super::select_half_widen(format);
        let panels = n
            .div_ceil(NR)
            .div_ceil(rayon::current_num_threads().saturating_mul(8).max(1))
            .clamp(1, 16);
        let cols = panels * NR;
        let ptr = super::super::CPtr(c.as_mut_ptr());
        (0..n.div_ceil(cols)).into_par_iter().for_each(|s| {
            let j0 = s * cols;
            let nc = cols.min(n - j0);
            let mut bp = vec![MaybeUninit::new(0.0); KC * nc.div_ceil(NR) * NR];
            for pc in (0..k).step_by(KC) {
                let kc = KC.min(k - pc);
                super::super::pack_b_half(widen, b, &mut bp, n, pc, kc, j0, nc);
                for ip in 0..m.div_ceil(MR) {
                    let mr = MR.min(m - ip * MR);
                    for (jp, jr) in (0..nc).step_by(NR).enumerate() {
                        // SAFETY: same checked original grid and native ISA.
                        unsafe {
                            super::super::micro_6x16(
                                packed[ip * k * MR + pc * MR..].as_ptr(),
                                bp[jp * KC * NR..].as_ptr().cast::<f32>(),
                                ptr.get().add(ip * MR * n + j0 + jr),
                                n,
                                kc,
                                mr,
                                NR.min(nc - jr),
                                pc == 0,
                            )
                        };
                    }
                }
            }
        });
    }
}

#[test]
fn b_panel_writer_fills_current_prefix_and_preserves_unused_kc_gaps() {
    for format in [HalfFormat::F16, HalfFormat::Bf16] {
        for (n, pc, kc, j0, nc) in [
            (17usize, 1usize, 1usize, 0usize, 17usize),
            (65, 2, 7, 16, 49),
            (32, 1, 255, 0, 31),
            (17, 0, 256, 0, 17),
        ] {
            let rows = pc + kc;
            let mut values = (0..rows * n)
                .map(|i| ((i % 31) as f32 - 15.) / 8.)
                .collect::<Vec<_>>();
            let mut bits = values
                .iter()
                .map(|&v| match format {
                    HalfFormat::F16 => half::f16::from_f32(v).to_bits(),
                    HalfFormat::Bf16 => half::bf16::from_f32(v).to_bits(),
                })
                .collect::<Vec<_>>();
            let len = nc.div_ceil(NR) * KC * NR;
            let poison = f32::from_bits(0x7fc1_1234);
            let mut storage = vec![MaybeUninit::new(poison); len + 9];
            for batch in 0..2 {
                if batch == 1 {
                    for (value, bits) in values.iter_mut().zip(&mut bits) {
                        *value += 0.5;
                        *bits = match format {
                            HalfFormat::F16 => half::f16::from_f32(*value).to_bits(),
                            HalfFormat::Bf16 => half::bf16::from_f32(*value).to_bits(),
                        };
                    }
                }
                super::super::pack_b_half(
                    super::super::select_half_widen(format),
                    &bits,
                    &mut storage[..len],
                    n,
                    pc,
                    kc,
                    j0,
                    nc,
                );
                for jp in 0..nc.div_ceil(NR) {
                    for depth in 0..KC {
                        for col in 0..NR {
                            let index = jp * KC * NR + depth * NR + col;
                            // SAFETY: fixture started fully initialized; used prefixes
                            // are now overwritten, and unused gaps retain the poison.
                            let got = unsafe { storage[index].assume_init() };
                            let expected = if depth >= kc {
                                poison
                            } else if jp * NR + col >= nc {
                                0.
                            } else {
                                values[(pc + depth) * n + j0 + jp * NR + col]
                            };
                            assert_eq!(
                                got.to_bits(),
                                expected.to_bits(),
                                "{format:?} panel={jp} depth={depth} col={col}"
                            );
                        }
                    }
                }
                assert!(
                    storage[len..]
                        .iter()
                        .all(|v| unsafe { v.assume_init() }.to_bits() == poison.to_bits())
                );
            }
        }
    }
}
