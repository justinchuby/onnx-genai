use super::*;
use onnx_runtime_ep_api::{DevicePtrMut, WorkspaceView};

fn region(values: &mut [MaybeUninit<f32>]) -> WorkspaceView {
    WorkspaceView::new(DevicePtrMut(values.as_mut_ptr().cast()), values.len() * 4)
}

#[test]
fn plan_retains_row_grid_and_bounds_panel_slots_by_live_concurrency() {
    for workers in [1usize, 2, 4, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| {
            for m in [1usize, 3, 8, 65, 129] {
                for k in [0usize, 1, 127, 128, 129, 1024] {
                    for n in [1usize, 63, 64, 65, 1024] {
                        let p = Plan::new(m, k, n).unwrap();
                        let rows = m.div_ceil(workers * 2).clamp(1, MAX_MC);
                        let split = if rows == 1 { 1 } else { rows.div_ceil(MR) * MR };
                        let parallel =
                            workers > 1 && m * k * n >= PARALLEL_MIN_WORK && m.div_ceil(split) > 1;
                        let mc = if parallel { split } else { MAX_MC.min(m) };
                        assert_eq!((p.parallel, p.mc), (parallel, mc));
                        let tasks = m.div_ceil(mc);
                        let expected = if k == 0 {
                            0
                        } else if parallel {
                            tasks.min(workers)
                        } else {
                            1
                        };
                        assert_eq!(p.slots, expected);
                        assert_eq!(
                            p.layout.bytes(),
                            expected * (mc + n.min(NC)) * k.min(KC) * 4
                        );
                    }
                }
            }
            let p = Plan::new(0, usize::MAX, usize::MAX).unwrap();
            assert_eq!(p.layout.bytes(), 0);
            assert!(Plan::new(usize::MAX, 1, 2).is_err());
        });
    }
}

#[test]
fn binding_refuses_short_misaligned_or_changed_pool_without_touching_storage() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let p = pool.install(|| Plan::new(65, 129, 65).unwrap());
    let count = p.layout.bytes() / 4;
    let mut backing = vec![MaybeUninit::new(19.0f32); count + 2];
    pool.install(|| {
        let short = WorkspaceView::new(
            DevicePtrMut(backing.as_mut_ptr().cast()),
            p.layout.bytes() - 1,
        );
        // SAFETY: backing is exclusive, complete underlying allocation; rejection
        // must happen before forming any typed panel from the short advertised view.
        assert!(unsafe { p.bind(Some(short)) }.is_err());
        let misaligned = WorkspaceView::new(
            DevicePtrMut(unsafe { backing.as_mut_ptr().cast::<u8>().add(1).cast() }),
            p.layout.bytes(),
        );
        assert!(unsafe { p.bind(Some(misaligned)) }.is_err());
    });
    let other = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    other.install(|| {
        // SAFETY: the valid exclusive loan still must reject a different pool.
        let error = unsafe { p.bind(Some(region(&mut backing))) }
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("planned for 2 workers"), "{error}");
    });
    for value in backing {
        assert_eq!(unsafe { value.assume_init() }, 19.0);
    }
}

fn stored_matrix(
    format: HalfFormat,
    rows: usize,
    columns: usize,
    layout: MatrixLayout,
    seed: usize,
) -> Vec<u16> {
    let mut data =
        vec![0x7e00; (rows - 1) * layout.row_stride + (columns - 1) * layout.column_stride + 1];
    for row in 0..rows {
        for col in 0..columns {
            let value = ((row * 13 + col * 7 + seed) % 17) as f32 - 8.0;
            let bits = match format {
                HalfFormat::F16 => half::f16::from_f32(value / 8.0).to_bits(),
                HalfFormat::Bf16 => half::bf16::from_f32(value / 8.0).to_bits(),
            };
            data[row * layout.row_stride + col * layout.column_stride] = bits;
        }
    }
    data
}

#[test]
fn bound_panels_reuse_dirty_prefixes_across_batches_layouts_and_slot_modes() {
    for (workers, m, expected) in [
        (1usize, 65, SlotIndexing::Serial),
        (16, 9, SlotIndexing::Task),
        (4, 65, SlotIndexing::Worker),
    ] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| with_forced_route(workers > 1, || {
            let (k,n)=(129,65);
            for format in [HalfFormat::F16,HalfFormat::Bf16] {
                for path in std::iter::once(ExecutionPath::Scalar).chain([selected_execution_path()]) {
                    let p=Plan::with_path(m,k,n,path).unwrap();
                    assert_eq!(p.indexing,expected);
                    let count=p.layout.bytes()/4;
                    let mut backing=vec![MaybeUninit::uninit();count+8];
                    for v in &mut backing[count..] {v.write(37.0);}
                    {
                        // SAFETY: the prefix is exclusive and disjoint from all matrices.
                        let mut bound=unsafe {p.bind(Some(region(&mut backing[..count])))}.unwrap();
                        for (a_layout,b_layout) in [(MatrixLayout::row_major(k),MatrixLayout::row_major(n)),(MatrixLayout::transposed(m),MatrixLayout::transposed(k)),(MatrixLayout{row_stride:k*2+3,column_stride:2},MatrixLayout{row_stride:n*2+3,column_stride:2})] {
                            for seed in [3usize,11] {
                                let a=stored_matrix(format,m,k,a_layout,seed);
                                let b=stored_matrix(format,k,n,b_layout,seed+5);
                                let mut out=vec![f32::NAN;m*n];
                                bound.run(format,&a,a_layout,&b,b_layout,&mut out).unwrap();
                                // Fractions are exact binary values and their products/sum
                                // fit f32: this independent oracle is bit exact on FMA too.
                                for row in 0..m {for col in 0..n {
                                    let mut sum=0.0f64;
                                    for depth in 0..k {
                                        let read=|bits| match format {HalfFormat::F16=>half::f16::from_bits(bits).to_f64(),HalfFormat::Bf16=>half::bf16::from_bits(bits).to_f64()};
                                        sum+=read(a[row*a_layout.row_stride+depth*a_layout.column_stride])*read(b[depth*b_layout.row_stride+col*b_layout.column_stride]);
                                    }
                                    assert_eq!(out[row*n+col].to_bits(),(sum as f32).to_bits(),"{format:?} {path:?} row={row} col={col} seed={seed}");
                                }}
                            }
                        }
                        let mut out=vec![23.0;m*n];
                        let error=bound.run(format,&[],MatrixLayout::row_major(k),&[],MatrixLayout::row_major(n),&mut out).unwrap_err().to_string();
                        assert!(error.contains("half GEMM A"));
                        assert!(out.iter().all(|&v|v==23.0));
                    }
                    for value in &backing[count..] {assert_eq!(unsafe{value.assume_init()},37.0);}
                }
            }
        }));
    }
}

#[test]
fn zero_depth_needs_no_panel_and_still_overwrites_poisoned_output() {
    let p = Plan::new(3, 0, 7).unwrap();
    assert_eq!(p.allocation_layout().size(), 0);
    // SAFETY: no storage is needed or borrowed for a zero-sized plan.
    let mut bound = unsafe { p.bind(None) }.unwrap();
    let mut out = [f32::NAN; 21];
    bound
        .run(
            HalfFormat::F16,
            &[],
            MatrixLayout::row_major(0),
            &[],
            MatrixLayout::row_major(7),
            &mut out,
        )
        .unwrap();
    assert!(out.iter().all(|v| v.to_bits() == 0));
}

#[test]
fn empty_output_never_queries_or_initializes_the_pool() {
    for (m, k, n) in [(0, usize::MAX, usize::MAX), (usize::MAX, usize::MAX, 0)] {
        let p = Plan::with_pool_width(m, k, n, ExecutionPath::Scalar, || {
            panic!("empty output must not query the pool")
        })
        .unwrap();
        assert!(p.workers.is_none());
        assert_eq!(p.layout.bytes(), 0);
        let mut bound = unsafe { p.bind(None) }.unwrap();
        bound
            .run(
                HalfFormat::F16,
                &[],
                MatrixLayout::row_major(0),
                &[],
                MatrixLayout::row_major(0),
                &mut [],
            )
            .unwrap();
    }
}

#[test]
fn forced_single_worker_parallel_uses_one_serial_slot() {
    with_forced_route(true, || {
        let p = Plan::with_pool_width(129, 129, 65, ExecutionPath::Scalar, || 1).unwrap();
        assert!(p.parallel);
        assert!(p.m.div_ceil(p.mc) > 1);
        assert_eq!((p.indexing, p.slots), (SlotIndexing::Serial, 1));
    });
}

#[test]
fn logical_repeated_input_counts_do_not_require_dense_input_allocations() {
    let p = Plan::new(1, usize::MAX, 1).unwrap();
    assert!(p.layout.bytes() <= 2 * KC * NC * 4);
    // Plan only describes panels. Actual strided source extents are validated
    // at run time; no logical M*K or K*N input allocation is made or required.
}

#[test]
fn uninitialized_widening_writes_every_value_over_the_entire_half_domain() {
    let source = (0..=u16::MAX).collect::<Vec<_>>();
    for format in [HalfFormat::F16, HalfFormat::Bf16] {
        for path in [ExecutionPath::Scalar, selected_execution_path()] {
            let mut storage = vec![MaybeUninit::<f32>::uninit(); source.len() + 3];
            for slot in &mut storage[source.len()..] {
                slot.write(37.);
            }
            match format {
                HalfFormat::F16 => F16::pack_uninit(&source, &mut storage[..source.len()], path),
                HalfFormat::Bf16 => Bf16::pack_uninit(&source, &mut storage[..source.len()], path),
            }
            for (&bits, value) in source.iter().zip(&storage) {
                // SAFETY: every in-range destination has been written by the canonical converter.
                let got = unsafe { value.assume_init() };
                let want = match format {
                    HalfFormat::F16 => half::f16::from_bits(bits).to_f32(),
                    HalfFormat::Bf16 => half::bf16::from_bits(bits).to_f32(),
                };
                assert!(
                    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                    "{format:?} {path:?} bits={bits:04x}: {got:?} != {want:?}"
                );
            }
            assert!(
                storage[source.len()..]
                    .iter()
                    .all(|v| unsafe { v.assume_init() } == 37.)
            );
        }
    }
}
