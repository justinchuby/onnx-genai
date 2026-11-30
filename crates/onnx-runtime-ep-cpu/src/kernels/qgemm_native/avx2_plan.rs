//! Checked AVX2 scheduling and scratch geometry, without executing AVX2.
//! One classification supplies both dispatch and bounded panel-slot indexing.
use onnx_runtime_ep_api::{EpError, Result, WorkspaceLayout};
use std::alloc::Layout;

pub(super) const NR: usize = 16;
pub(super) const MR: usize = 4;
pub(super) const NC: usize = 256;
pub(super) const KC: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SlotIndexing {
    Serial,
    Task,
    Worker,
}

pub(super) struct Plan {
    pub(super) m: usize,
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) workers: usize,
    pub(super) pairs: usize,
    pub(super) fused: bool,
    pub(super) block_width: usize,
    pub(super) column_blocks: usize,
    pub(super) block_height: usize,
    pub(super) blocks: usize,
    pub(super) indexing: SlotIndexing,
    pub(super) panel_width: usize,
    pub(super) slots: usize,
    pub(super) layout: WorkspaceLayout<2>,
}

impl Plan {
    pub(super) fn new(
        m: usize,
        k: usize,
        n: usize,
        workers: usize,
        fused_rows: impl FnOnce() -> usize,
    ) -> Result<Self> {
        let fail = |reason: &str| {
            EpError::KernelFailed(format!(
                "native QGEMM [{m}, {k}] x [{k}, {n}] with {workers} workers: {reason}; reduce matrix dimensions or reprepare for the current worker pool"
            ))
        };
        if workers == 0 || m == 0 || k == 0 || n == 0 {
            return Err(EpError::KernelFailed(format!(
                "native QGEMM [{m}, {k}] x [{k}, {n}] with {workers} workers: AVX2 planning requires positive matrix extents and worker count; supply positive extents and at least one worker"
            )));
        }
        let pairs = k.div_ceil(2);
        let pair_count = m
            .checked_mul(pairs)
            .ok_or_else(|| fail("A pair count overflows"))?;
        let pair_layout = Layout::array::<i32>(pair_count)
            .map_err(|_| fail("A pair storage exceeds addressable layout capacity"))?;
        // For positive extents, overflow also proves work exceeds this threshold.
        let parallel =
            workers > 1 && m.saturating_mul(n).saturating_mul(k) >= super::PARALLEL_MIN_WORK;
        let fused = m <= MR || (!parallel && m <= fused_rows());
        // Packed work keeps cache-sized NC panels. Fused work reads B once:
        // serially take the row; in parallel retain cache-line column boundaries.
        let block_width = match (fused, parallel) {
            (false, _) => NC,
            (true, false) => n,
            (true, true) => n
                .div_ceil(workers)
                .checked_next_multiple_of(64)
                .ok_or_else(|| fail("fused column-block rounding overflows"))?
                .max(64),
        };
        let column_blocks = n.div_ceil(block_width);
        // Retain the original task grid: grow row groups only enough to fill
        // the pool when packed column blocks alone cannot do so.
        let row_blocks = if fused || !parallel {
            1
        } else {
            workers.div_ceil(column_blocks).clamp(1, m.div_ceil(MR))
        };
        let block_height = m
            .div_ceil(row_blocks)
            .checked_next_multiple_of(MR)
            .ok_or_else(|| fail("row-block rounding overflows"))?;
        let blocks = column_blocks
            .checked_mul(row_blocks)
            .ok_or_else(|| fail("task grid overflows"))?;
        // Rounded row height can leave trailing empty callbacks in the original
        // grid. They return before taking a slot. Nonempty block IDs are the
        // contiguous prefix below, so Task indexing needs no remapping.
        let panel_tasks = column_blocks
            .checked_mul(m.div_ceil(block_height))
            .ok_or_else(|| fail("nonempty panel task count overflows"))?;
        debug_assert!(panel_tasks <= blocks);
        let indexing = if blocks <= 1 || !parallel {
            SlotIndexing::Serial
        } else if panel_tasks < workers {
            SlotIndexing::Task
        } else {
            SlotIndexing::Worker
        };
        let slots = if fused {
            0
        } else {
            match indexing {
                SlotIndexing::Serial => 1,
                SlotIndexing::Task => panel_tasks,
                SlotIndexing::Worker => workers,
            }
        };
        let panel_width = if fused {
            0
        } else {
            // Keep the packer's fixed KC tile stride, including odd-K padding.
            (KC / 2) * n.min(NC).div_ceil(NR) * NR * 2
        };
        let panel_count = panel_width
            .checked_mul(slots)
            .ok_or_else(|| fail("panel-slot count overflows"))?;
        let panel_layout = if panel_count == 0 {
            Layout::new::<()>()
        } else {
            Layout::array::<i16>(panel_count)
                .map_err(|_| fail("panel storage exceeds addressable layout capacity"))?
        };
        let layout = WorkspaceLayout::new([pair_layout, panel_layout])?;
        Ok(Self {
            m,
            k,
            n,
            workers,
            pairs,
            fused,
            block_width,
            column_blocks,
            block_height,
            blocks,
            indexing,
            panel_width,
            slots,
            layout,
        })
    }

    pub(super) fn slot_index(&self, block: usize) -> usize {
        debug_assert!(block < self.blocks);
        match self.indexing {
            SlotIndexing::Serial => 0,
            SlotIndexing::Task => block,
            SlotIndexing::Worker => rayon::current_thread_index().expect(
                "parallel native QGEMM callback must execute inside its prepared Rayon pool",
            ),
        }
    }

    pub(super) fn validate_pool(&self) -> Result<()> {
        let current = rayon::current_num_threads();
        if current != self.workers {
            return Err(EpError::KernelFailed(format!(
                "native QGEMM workspace was prepared for {} workers, current Rayon pool has {current}; reprepare and admit the current operation before reading operands",
                self.workers
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::{DevicePtrMut, WorkspaceView};
    use rayon::prelude::*;

    #[test]
    fn checked_plan_preserves_the_existing_grid_and_bounds_panel_residency() {
        for m in [1usize, 4, 5, 8, 9, 12, 17, 65] {
            for k in [1usize, 13, 511, 512, 513] {
                for n in [1usize, 16, 17, 63, 64, 65, 255, 256, 257, 1024] {
                    for workers in [1usize, 2, 8, 64] {
                        for fused_rows in [0usize, 4, 8, 16] {
                            let p = Plan::new(m, k, n, workers, || fused_rows).unwrap();
                            let parallel =
                                workers > 1 && m * n * k >= super::super::PARALLEL_MIN_WORK;
                            let fused = m <= MR || (!parallel && m <= fused_rows);
                            let width = match (fused, parallel) {
                                (false, _) => NC,
                                (true, false) => n,
                                (true, true) => n.div_ceil(workers).next_multiple_of(64).max(64),
                            };
                            let columns = n.div_ceil(width);
                            let rows = if fused || !parallel {
                                1
                            } else {
                                workers.div_ceil(columns).clamp(1, m.div_ceil(MR))
                            };
                            assert_eq!(
                                (p.m, p.k, p.n, p.workers, p.pairs),
                                (m, k, n, workers, k.div_ceil(2))
                            );
                            assert_eq!(
                                (
                                    p.fused,
                                    p.block_width,
                                    p.column_blocks,
                                    p.block_height,
                                    p.blocks
                                ),
                                (
                                    fused,
                                    width,
                                    columns,
                                    m.div_ceil(rows).next_multiple_of(MR),
                                    columns * rows
                                )
                            );
                            let expected_slots = if fused {
                                0
                            } else if !parallel || p.blocks <= 1 {
                                1
                            } else {
                                workers.min(columns * m.div_ceil(p.block_height))
                            };
                            assert_eq!(p.slots, expected_slots);
                            assert_eq!(
                                p.panel_width,
                                if fused {
                                    0
                                } else {
                                    (KC / 2) * n.min(NC).div_ceil(NR) * NR * 2
                                }
                            );
                            assert_eq!(
                                p.layout.bytes(),
                                m * k.div_ceil(2) * 4 + p.panel_width * p.slots * 2
                            );
                            assert_eq!(p.layout.allocation_layout().align(), 4);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fused_override_is_only_queried_once_when_the_original_predicate_needs_it() {
        for workers in [1, 8] {
            let tiny = Plan::new(MR, 4096, 1024, workers, || {
                panic!("tiny rows must not query the override")
            })
            .unwrap();
            assert!(tiny.fused);
        }
        let parallel = Plan::new(12, 4096, 1024, 8, || {
            panic!("parallel work must not query the serial override")
        })
        .unwrap();
        assert!(!parallel.fused);
        for (rows, expected) in [(8, true), (9, false)] {
            let calls = std::cell::Cell::new(0);
            let plan = Plan::new(rows, 4096, 1024, 1, || {
                calls.set(calls.get() + 1);
                8
            })
            .unwrap();
            assert_eq!((plan.fused, calls.get()), (expected, 1));
        }
        for (m, k, n, workers) in [(0, 13, 19, 1), (3, 13, 19, 0), (usize::MAX, 1, 1, 1)] {
            assert!(
                Plan::new(m, k, n, workers, || panic!(
                    "invalid geometry must refuse before querying override"
                ))
                .is_err()
            );
        }
    }

    #[test]
    fn empty_row_callbacks_do_not_reserve_panel_slots_or_change_the_task_grid() {
        let p = Plan::new(65, 1024, 1024, 64, || 8).unwrap();
        assert_eq!((p.column_blocks, p.block_height, p.blocks), (4, 8, 64));
        assert_eq!((p.indexing, p.slots), (SlotIndexing::Task, 36));
        let mut nonempty = 0;
        let mut empty = 0;
        for block in 0..p.blocks {
            if (block / p.column_blocks) * p.block_height >= p.m {
                empty += 1;
                continue;
            }
            assert_eq!(p.slot_index(block), block);
            assert!(p.slot_index(block) < p.slots);
            nonempty += 1;
        }
        assert_eq!((nonempty, empty), (36, 28));
        assert_eq!(p.panel_width * p.slots * 2, 9 * 1024 * 1024);
        let equal = Plan::new(12, 513, 257, 4, || 8).unwrap();
        assert_eq!((equal.indexing, equal.slots), (SlotIndexing::Worker, 4));
        let serial = Plan::new(12, 513, 257, 1, || 8).unwrap();
        assert_eq!(
            (serial.blocks, serial.indexing, serial.slots),
            (2, SlotIndexing::Serial, 1)
        );
        assert!((0..serial.blocks).all(|block| serial.slot_index(block) == 0));
    }

    #[test]
    fn all_slot_modes_use_the_actual_execution_pool_without_overreserving() {
        for (workers, m, k, n, mode) in [
            (1, 12, 4096, 19, SlotIndexing::Serial),
            (8, 12, 4096, 19, SlotIndexing::Task),
            (4, 64, 4096, 1024, SlotIndexing::Worker),
        ] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            pool.install(|| {
                let p = Plan::new(m, k, n, workers, || 8).unwrap();
                assert_eq!(p.indexing, mode);
                p.validate_pool().unwrap();
                let indices: Vec<_> = if mode == SlotIndexing::Serial {
                    (0..p.blocks).map(|b| p.slot_index(b)).collect()
                } else {
                    (0..p.blocks)
                        .into_par_iter()
                        .map(|b| p.slot_index(b))
                        .collect()
                };
                assert!(indices.iter().all(|&slot| slot < p.slots));
                if mode == SlotIndexing::Task {
                    assert_eq!(indices, (0..p.blocks).collect::<Vec<_>>());
                }
                assert!(p.slots <= workers && p.slots <= p.blocks);
            });
        }
        let p = Plan::new(12, 4096, 19, 64, || 8).unwrap();
        assert_eq!((p.indexing, p.slots), (SlotIndexing::Task, 3));
    }

    #[test]
    fn short_misaligned_and_changed_pool_loans_refuse_without_touching_storage() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let p = Plan::new(12, 513, 257, 2, || 8).unwrap();
        let bytes = p.layout.bytes();
        let mut backing = vec![u128::MAX; bytes.div_ceil(16) + 1];
        let before = backing.clone();
        for (offset, size) in [(0, bytes - 1), (1, bytes)] {
            let ptr = backing.as_mut_ptr().cast::<u8>().wrapping_add(offset);
            let error = p
                .layout
                .bind(Some(WorkspaceView::new(DevicePtrMut(ptr.cast()), size)))
                .unwrap_err()
                .to_string();
            assert!(error.contains("workspace"), "{error}");
            assert_eq!(backing, before);
        }
        pool.install(|| p.validate_pool()).unwrap();
        let different = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let error = different
            .install(|| p.validate_pool())
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("2 workers") && error.contains("has 3") && error.contains("reprepare"),
            "{error}"
        );
        assert_eq!(backing, before);
    }

    #[test]
    fn impossible_geometry_and_zero_worker_count_report_shape_and_remedy() {
        for (m, k, n, workers) in [
            (usize::MAX, usize::MAX, 17, 8),
            (usize::MAX, 1, 1, 8),
            (3, 13, 19, 0),
            (0, 13, 19, 1),
        ] {
            let error = Plan::new(m, k, n, workers, || 8)
                .err()
                .expect("invalid layout must refuse")
                .to_string();
            assert!(
                error.contains("native QGEMM")
                    && error.contains("workers")
                    && (error.contains("reduce matrix dimensions")
                        || error.contains("supply positive")),
                "{error}"
            );
        }
    }
}
