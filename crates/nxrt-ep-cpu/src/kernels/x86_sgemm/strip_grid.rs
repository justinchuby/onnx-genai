//! NR-aligned column-strip geometry, independent of execution and ownership.
//!
//! Keep this rule common to dense NN/NT, quantized and half GEBP. A task
//! target shapes strips; it is not a concurrency bound or a scratch-slot ID.
//! In particular NT may hand this grid to a host pool whose width is unknown.
use super::NR;

pub(super) struct StripGrid {
    columns: usize,
    count: usize,
}

impl StripGrid {
    /// Aim for `target_tasks` strips, limiting each to 1..=16 NR panels.
    /// A zero target is normalized to one; empty N still yields zero strips.
    /// Ceil division avoids the overflow of rounding N up by adding NR - 1.
    pub(super) fn new(n: usize, target_tasks: usize) -> Self {
        let panels = n.div_ceil(NR).div_ceil(target_tasks.max(1)).clamp(1, 16);
        let columns = panels * NR;
        Self {
            columns,
            count: n.div_ceil(columns),
        }
    }

    pub(super) fn columns(&self) -> usize {
        self.columns
    }

    pub(super) fn count(&self) -> usize {
        self.count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_covers_columns_once_at_every_panel_and_task_boundary() {
        for tasks in [0usize, 1, 2, 8, 16, 80, 512, usize::MAX] {
            for n in 0..=4097 {
                let grid = StripGrid::new(n, tasks);
                assert!(grid.columns().is_multiple_of(NR));
                assert!((NR..=16 * NR).contains(&grid.columns()));
                let mut end = 0;
                for strip in 0..grid.count() {
                    let start = strip * grid.columns();
                    assert_eq!(start, end);
                    end = start + grid.columns().min(n - start);
                }
                assert_eq!(end, n);
                // Independent widened arithmetic pins the original formula,
                // including its clamp transitions and empty-N convention.
                let panels = (n as u128).div_ceil(NR as u128);
                let expected = panels.div_ceil(tasks.max(1) as u128).clamp(1, 16);
                assert_eq!(grid.columns() as u128, expected * NR as u128);
            }
        }
    }

    #[test]
    fn maximum_dimensions_and_saturated_task_targets_do_not_round_up_overflow() {
        for n in [usize::MAX, usize::MAX - NR, usize::MAX / 2, 0] {
            for workers in [0usize, 1, 16, usize::MAX / 8, usize::MAX] {
                let target = workers.saturating_mul(8).max(1);
                let grid = StripGrid::new(n, target);
                let expected_panels = (n as u128)
                    .div_ceil(NR as u128)
                    .div_ceil(target as u128)
                    .clamp(1, 16);
                assert_eq!(grid.columns() as u128, expected_panels * NR as u128);
                assert_eq!(
                    grid.count() as u128,
                    (n as u128).div_ceil(grid.columns() as u128)
                );
                if grid.count() > 0 {
                    let last = (grid.count() - 1) * grid.columns();
                    assert!(last < n);
                    assert!((1..=grid.columns()).contains(&(n - last)));
                }
            }
        }
    }
}
