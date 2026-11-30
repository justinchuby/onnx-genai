use super::*;
use onnx_runtime_ep_api::DevicePtrMut;

fn view(backing: &mut [MaybeUninit<u16>], bytes: usize) -> WorkspaceView {
    WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), bytes)
}

#[test]
fn transpose_capacity_is_one_native_width_matrix_not_one_per_row_task() {
    for (m, k, n) in [(1, 1, 1), (65, 33, 17), (129, 257, 65)] {
        let plan = Plan::new(m, k, n).unwrap();
        assert_eq!(plan.allocation_layout().size(), k * n * 2);
        assert_eq!(plan.allocation_layout().align(), 2);
    }
    assert!(Plan::new(1, usize::MAX, 2).is_err());
    assert!(Plan::new(usize::MAX, 2, 1).is_err());
    assert!(Plan::new(1, 1, usize::MAX).is_err());
}

#[test]
fn zero_work_has_no_transpose_lane_or_source_requirement() {
    for dims in [(0, usize::MAX, 7), (7, usize::MAX, 0), (7, 0, 9)] {
        let plan = Plan::new(dims.0, dims.1, dims.2).unwrap();
        assert_eq!(plan.allocation_layout().size(), 0);
        let output = vec![73.; dims.0 * dims.2];
        plan.validate_slices(&[], &[], &output).unwrap();
        // SAFETY: this plan has no storage; it cannot read or write a lane.
        let mut bound = unsafe { plan.bind(None) }.unwrap();
        assert!(bound.transpose(&[]).unwrap().is_empty());
        assert!(output.iter().all(|x| *x == 73.));
    }
}

#[test]
fn short_and_misaligned_lanes_are_rejected_before_any_write() {
    let plan = Plan::new(3, 5, 7).unwrap();
    // Use an explicitly aligned owner so the odd offset is definitely unaligned.
    let mut words = [MaybeUninit::new(0x7272u16); 40];
    let misaligned = WorkspaceView::new(
        DevicePtrMut(words.as_mut_ptr().cast::<u8>().wrapping_add(1).cast()),
        70,
    );
    for lane in [None, Some(view(&mut words, 69)), Some(misaligned)] {
        // SAFETY: backing is live/exclusive; deliberate layout violations must
        // be rejected before a typed borrow is formed.
        let error = unsafe { plan.bind(lane) }
            .err()
            .expect("invalid lane must fail")
            .to_string();
        assert!(error.contains("70 bytes"), "{error}");
        assert!(words.iter().all(|x| unsafe { x.assume_init() } == 0x7272));
    }
}

#[test]
fn transpose_preserves_all_raw_bits_and_reuses_dirty_storage_across_batches() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            for (k, n) in [(1, 17), (17, 1), (31, 15), (32, 16), (33, 17), (65, 7)] {
                let plan = Plan::new(65, k, n).unwrap();
                let len = k * n;
                let mut backing = vec![MaybeUninit::new(0x7fc1u16); len + 8];
                let lane = view(&mut backing, len * 2);
                {
                    // SAFETY: complete, aligned, disjoint live lane; all callbacks join.
                    let mut bound = unsafe { plan.bind(Some(lane)) }.unwrap();
                    let mut b = vec![0u16; len];
                    for batch in 0..3usize {
                        for (i, bits) in b.iter_mut().enumerate() {
                            *bits = ((i * 127 + batch * 8191) as u16).wrapping_mul(31);
                        }
                        let got = bound.transpose(&b).unwrap();
                        for j in 0..n {
                            for p in 0..k {
                                assert_eq!(got[j * k + p], b[p * n + j]);
                            }
                        }
                    }
                }
                assert!(
                    backing[len..]
                        .iter()
                        .all(|x| unsafe { x.assume_init() } == 0x7fc1)
                );
            }
            // Includes negative zero, subnormals, infinities, NaNs and all payloads.
            let plan = Plan::new(1, 256, 256).unwrap();
            let source = (0..=u16::MAX).collect::<Vec<_>>();
            let mut storage = vec![MaybeUninit::uninit(); source.len()];
            let lane = view(&mut storage, source.len() * 2);
            // SAFETY: exact exclusive Host lane, disjoint from source.
            let mut bound = unsafe { plan.bind(Some(lane)) }.unwrap();
            let got = bound.transpose(&source).unwrap();
            for j in 0..256 {
                for p in 0..256 {
                    assert_eq!(got[j * 256 + p], source[p * 256 + j]);
                }
            }
        });
}

#[test]
fn short_source_and_output_checks_preserve_existing_storage() {
    let plan = Plan::new(2, 3, 4).unwrap();
    let mut backing = [MaybeUninit::new(0x7fa1u16); 12];
    let lane = view(&mut backing, 24);
    // SAFETY: complete aligned exclusive Host lane.
    let mut bound = unsafe { plan.bind(Some(lane)) }.unwrap();
    let error = bound.transpose(&[0; 11]).unwrap_err().to_string();
    assert!(error.contains("expected at least 3*4=12"), "{error}");
    assert!(plan.validate_slices(&[0; 5], &[0; 12], &[73.; 8]).is_err());
    assert!(plan.validate_slices(&[0; 6], &[0; 11], &[73.; 8]).is_err());
    let error = plan
        .validate_slices(&[0; 6], &[0; 12], &[73.; 9])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("output has 9 values, expected 2*4=8"),
        "{error}"
    );
    assert!(backing.iter().all(|x| unsafe { x.assume_init() } == 0x7fa1));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn borrowed_native_run_matches_the_original_transpose_and_compute_recipe() {
    if !super::super::native_available() {
        eprintln!("SKIPPED: actual AVX-512 BF16/BW/F hardware unavailable");
        return;
    }
    for (m, k, n) in [(1, 1, 1), (5, 31, 7), (65, 33, 17), (129, 65, 5)] {
        let plan = Plan::new(m, k, n).unwrap();
        let mut storage = vec![MaybeUninit::uninit(); k * n];
        let lane = view(&mut storage, k * n * 2);
        // SAFETY: exclusive aligned storage, disjoint from all inputs/outputs.
        let mut bound = unsafe { plan.bind(Some(lane)) }.unwrap();
        for batch in 0..2 {
            let a = (0..m * k)
                .map(|i| half::bf16::from_f32(((i + batch) % 17) as f32 / 8.0).to_bits())
                .collect::<Vec<_>>();
            let b = (0..k * n)
                .map(|i| half::bf16::from_f32(((i + batch) % 19) as f32 / 8.0).to_bits())
                .collect::<Vec<_>>();
            let mut old_transpose = vec![0u16; k * n];
            old_transpose
                .par_chunks_mut(k)
                .enumerate()
                .for_each(|(j, dst)| {
                    for (p, value) in dst.iter_mut().enumerate() {
                        *value = b[p * n + j];
                    }
                });
            let mut expected = vec![f32::NAN; m * n];
            expected
                .par_chunks_mut(super::super::MC * n)
                .enumerate()
                .for_each(|(blk, dst)| {
                    let rows = dst.len() / n;
                    let offset = blk * super::super::MC * k;
                    // SAFETY: actual ISA check above; original matrix/grid extents.
                    unsafe {
                        super::super::gemm_block(
                            &a[offset..offset + rows * k],
                            &old_transpose,
                            dst,
                            rows,
                            k,
                            n,
                        )
                    };
                });
            let mut actual = vec![f32::NAN; m * n];
            // SAFETY: runtime feature check above covers the unchanged microkernel.
            unsafe { bound.run(&a, &b, &mut actual) }.unwrap();
            assert_eq!(
                actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            let mut poisoned = vec![73.; m * n];
            assert!(unsafe { bound.run(&a[..a.len() - 1], &b, &mut poisoned) }.is_err());
            assert!(poisoned.iter().all(|x| *x == 73.));
        }
    }
}
