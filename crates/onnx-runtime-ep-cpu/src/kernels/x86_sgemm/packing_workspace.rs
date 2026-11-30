//! Checked packed-A and bounded Rayon B-panel geometry for one operation loan.
//! The phase region can also cover a sequential preparation prefix. This owns
//! no backing, grant or scheduler and never reserves one buffer per strip.
use super::{KC, MR, StripGrid};
use onnx_runtime_ep_api::{EpError, Result, WorkspaceLayout, WorkspaceView};
use std::{alloc::Layout, mem::MaybeUninit};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SlotIndexing {
    Serial,
    Task,
    Worker,
}

/// Only immutable geometry; no allocator, grant, or payload owner.
pub(super) struct PackingPlan {
    context: &'static str,
    serial: bool,
    pub(super) m: usize,
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) workers: usize,
    pub(super) m_panels: usize,
    pub(super) strip_cols: usize,
    pub(super) strip_count: usize,
    pub(super) indexing: SlotIndexing,
    pub(super) slots: usize,
    pub(super) panel_width: usize,
    pub(super) panel_elements: usize,
    pub(super) wide_elements: usize,
    pub(super) layout: WorkspaceLayout<2>,
}
// Capacity decline is distinct from invalid execution configuration. Optional
// algorithms may decline only the former; required algorithms keep its error.
enum PreparationFailure {
    Capacity(EpError),
    Configuration(EpError),
}
impl PreparationFailure {
    fn into_error(self) -> EpError {
        match self {
            Self::Capacity(error) | Self::Configuration(error) => error,
        }
    }
}
impl PackingPlan {
    pub(super) fn new(
        context: &'static str,
        m: usize,
        k: usize,
        n: usize,
        phase_elements: usize,
    ) -> Result<Self> {
        // Empty work must not create the lazily initialized global pool.
        let workers = if m == 0 || k == 0 || n == 0 {
            0
        } else {
            rayon::current_num_threads()
        };
        Self::with_workers(context, m, k, n, workers, phase_elements)
    }

    #[cfg(test)]
    pub(super) fn serial(context: &'static str, m: usize, k: usize, n: usize) -> Result<Self> {
        Self::prepare(context, m, k, n, 1, 0, true).map_err(PreparationFailure::into_error)
    }

    pub(super) fn with_workers(
        context: &'static str,
        m: usize,
        k: usize,
        n: usize,
        workers: usize,
        phase_elements: usize,
    ) -> Result<Self> {
        Self::prepare(context, m, k, n, workers, phase_elements, false)
            .map_err(PreparationFailure::into_error)
    }

    /// Capacity is an optional-algorithm decline, never a swallowed pool error.
    pub(super) fn optional(
        context: &'static str,
        m: usize,
        k: usize,
        n: usize,
        parallel: bool,
    ) -> Result<Option<Self>> {
        let workers = if m == 0 || k == 0 || n == 0 {
            0
        } else if parallel {
            rayon::current_num_threads()
        } else {
            1
        };
        match Self::prepare(context, m, k, n, workers, 0, !parallel) {
            Ok(plan) => Ok(Some(plan)),
            Err(PreparationFailure::Capacity(_)) => Ok(None),
            Err(error) => Err(error.into_error()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare(
        context: &'static str,
        m: usize,
        k: usize,
        n: usize,
        workers: usize,
        phase_elements: usize,
        serial: bool,
    ) -> std::result::Result<Self, PreparationFailure> {
        let fail = || {
            PreparationFailure::Capacity(EpError::KernelFailed(format!(
                "{context} [{m}, {k}] x [{k}, {n}] with {workers} workers exceeds addressable matrix/panel capacity; reduce dimensions or worker count"
            )))
        };
        Layout::array::<f32>(m.checked_mul(n).ok_or_else(fail)?).map_err(|_| fail())?;
        if m == 0 || k == 0 || n == 0 {
            return Ok(Self {
                context,
                serial,
                m,
                k,
                n,
                workers: 0,
                m_panels: 0,
                strip_cols: 0,
                strip_count: 0,
                indexing: SlotIndexing::Serial,
                slots: 0,
                panel_width: 0,
                panel_elements: 0,
                wide_elements: 0,
                layout: WorkspaceLayout::EMPTY,
            });
        }
        if workers == 0 {
            return Err(PreparationFailure::Configuration(EpError::KernelFailed(
                format!(
                    "{context} [{m}, {k}] x [{k}, {n}] requires a positive execution pool width; reprepare inside a valid Rayon pool"
                ),
            )));
        }
        let wide_elements = m.checked_mul(k).ok_or_else(fail)?;
        Layout::array::<f32>(wide_elements).map_err(|_| fail())?;
        let m_panels = m.div_ceil(MR);
        let packed_elements = m_panels
            .checked_mul(k)
            .and_then(|v| v.checked_mul(MR))
            .ok_or_else(fail)?;
        let grid = StripGrid::new(
            n,
            if serial {
                1
            } else {
                workers.saturating_mul(8).max(1)
            },
        );
        let strip_cols = grid.columns();
        let strip_count = grid.count();
        let (indexing, slots) = if workers == 1 {
            (SlotIndexing::Serial, 1)
        } else if strip_count < workers {
            (SlotIndexing::Task, strip_count)
        } else {
            (SlotIndexing::Worker, workers)
        };
        // Keep the original fixed KC stride, including unused depth padding.
        let panel_width = KC * strip_cols;
        let panel_elements = panel_width.checked_mul(slots).ok_or_else(fail)?;
        let layout = WorkspaceLayout::new([
            Layout::array::<f32>(packed_elements).map_err(|_| fail())?,
            Layout::array::<f32>(phase_elements.max(panel_elements)).map_err(|_| fail())?,
        ])
        .map_err(PreparationFailure::Capacity)?;
        Ok(Self {
            context,
            serial,
            m,
            k,
            n,
            workers,
            m_panels,
            strip_cols,
            strip_count,
            indexing,
            slots,
            panel_width,
            panel_elements,
            wide_elements,
            layout,
        })
    }

    pub(super) fn is_parallel(&self) -> bool {
        !self.serial
    }

    pub(super) fn allocation_layout(&self) -> Layout {
        self.layout.allocation_layout()
    }

    pub(super) fn validate_pool(&self) -> Result<()> {
        let context = self.context;
        if self.serial || self.workers == 0 {
            return Ok(());
        }
        let current = rayon::current_num_threads();
        if current != self.workers {
            return Err(EpError::KernelFailed(format!(
                "{context} [{}, {}] x [{}, {}] was prepared for {} workers, but current Rayon pool has {current}; reprepare and admit the complete operation in its execution pool",
                self.m, self.k, self.k, self.n, self.workers
            )));
        }
        Ok(())
    }

    /// # Safety
    /// Caller lends exclusive, live Host storage disjoint from every input,
    /// output and other lane until all blocking packing/compute callbacks join.
    pub(super) unsafe fn bind<'s>(
        &self,
        workspace: Option<WorkspaceView>,
    ) -> Result<PackingStorage<'s>> {
        self.validate_pool()?;
        let [packed, phase] = self.layout.bind(workspace)?;
        // SAFETY: the complete checked layout proves exact, aligned, disjoint
        // regions. Caller provides the exclusive lifetime. No values are read.
        let raw = |region: WorkspaceView| unsafe {
            if region.bytes() == 0 {
                &mut [][..]
            } else {
                std::slice::from_raw_parts_mut(
                    region.ptr().0.cast::<MaybeUninit<f32>>(),
                    region.bytes() / 4,
                )
            }
        };
        Ok(PackingStorage {
            packed: raw(packed),
            phase: raw(phase),
        })
    }
}

pub(super) struct PackingStorage<'a> {
    pub(super) packed: &'a mut [MaybeUninit<f32>],
    pub(super) phase: &'a mut [MaybeUninit<f32>],
}
