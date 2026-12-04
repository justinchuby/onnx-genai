//! One live typed operation lane; tiles, groups and batches never admit storage.
use super::*;
use crate::kernels::decoded_projection::ProjectionScratch;
use onnx_runtime_ep_api::{CapacityRange, WorkspaceLayout, WorkspaceRequirement, WorkspaceView};
use std::alloc::Layout;

pub(super) struct Plan<T: Number> {
    pub(super) tile: usize,
    pub(super) reuse_stencils: bool,
    pub(super) full: T::Phase,
    pub(super) tail: T::Phase,
    lengths: [usize; 5],
    minimum: WorkspaceLayout<6>,
    preferred: WorkspaceLayout<6>,
}
pub(super) struct Bound<'p, 's, T: Number> {
    plan: &'p Plan<T>,
    y: &'s mut [T],
    panel: &'s mut [T],
    tmp: &'s mut [T],
    neighbors: &'s mut [Neighbors],
    bilinear: &'s mut [Option<Bilinear<T>>],
    scratch: ProjectionScratch<'s>,
}
pub(super) struct Parts<'a, 's, T: Number> {
    pub(super) plan: &'a Plan<T>,
    pub(super) y: &'a mut [T],
    pub(super) panel: &'a mut [T],
    pub(super) tmp: &'a mut [T],
    pub(super) neighbors: &'a mut [Neighbors],
    pub(super) bilinear: &'a mut [Option<Bilinear<T>>],
    pub(super) scratch: &'a mut ProjectionScratch<'s>,
}
impl<'s, T: Number> Bound<'_, 's, T> {
    pub(super) fn output(&self) -> &[T] {
        self.y
    }
    pub(super) fn parts(&mut self) -> Parts<'_, 's, T> {
        Parts {
            plan: self.plan,
            y: self.y,
            panel: self.panel,
            tmp: self.tmp,
            neighbors: self.neighbors,
            bilinear: self.bilinear,
            scratch: &mut self.scratch,
        }
    }
}

fn array<T>(n: usize) -> Result<Layout> {
    Layout::array::<T>(n).map_err(|_| {
        fail(format!(
            "workspace for {n} values of {} exceeds addressable storage; reduce tensor dimensions",
            std::any::type_name::<T>()
        ))
    })
}
fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| {
        fail(format!(
            "workspace dimensions {a} * {b} overflow; reduce tensor dimensions"
        ))
    })
}
impl<T: Number> Plan<T> {
    pub(super) fn new(g: &Geometry, backend: crate::backend::CpuBackend) -> Result<Self> {
        let output = if g.output.contains(&0) {
            0
        } else {
            g.output.iter().try_fold(1usize, |a, &b| product(a, b))?
        };
        let m = g.output_per_group;
        let k = if output == 0 {
            0
        } else {
            product(g.input_per_group, g.kernel_spatial)?
        };
        let spatial = g.output_spatial;
        let tile = if output == 0 || k == 0 {
            0
        } else {
            let bytes = k.saturating_add(m).saturating_mul(std::mem::size_of::<T>());
            (32768 / bytes).clamp(1, 128).min(spatial)
        };
        let reuse_stencils = tile != 0
            && g.axes.len() == 2
            && g.output[1] > m
            && !g.input_per_group.is_multiple_of(g.input_per_offset_group)
            && g.kernel_spatial.saturating_mul(tile)
                <= 65536 / std::mem::size_of::<Option<Bilinear<T>>>();
        let stencil_count = if tile != 0 && g.axes.len() == 2 {
            if reuse_stencils {
                product(g.kernel_spatial, tile)?
            } else {
                tile
            }
        } else {
            0
        };
        let lengths = [
            output,
            product(k, tile)?,
            product(m, tile)?,
            if tile == 0 { 0 } else { g.axes.len() },
            stencil_count,
        ];
        let regions = [
            array::<T>(lengths[0])?,
            array::<T>(lengths[1])?,
            array::<T>(lengths[2])?,
            array::<Neighbors>(lengths[3])?,
            array::<Option<Bilinear<T>>>(lengths[4])?,
            Layout::new::<()>(),
        ];
        let minimum = WorkspaceLayout::new(regions)?;
        let full = T::phase(m, k, tile, backend)?;
        let tail_n = if tile == 0 { 0 } else { spatial % tile };
        let tail = T::phase(m, k, tail_n, backend)?;
        let a = T::region(&full);
        let b = T::region(&tail);
        let phase = Layout::from_size_align(a.size().max(b.size()), a.align().max(b.align()))
            .map_err(|_| {
                fail(
                    "matrix phase peak exceeds addressable workspace; reduce tensor dimensions"
                        .into(),
                )
            })?;
        let mut optional = regions;
        optional[5] = phase;
        let preferred = WorkspaceLayout::new(optional).unwrap_or(minimum);
        Ok(Self {
            tile,
            reuse_stencils,
            full,
            tail,
            lengths,
            minimum,
            preferred,
        })
    }
    pub(super) fn requirement(&self) -> WorkspaceRequirement {
        WorkspaceRequirement {
            capacity: CapacityRange::new(
                self.minimum.bytes() as u64,
                self.preferred.bytes() as u64,
            )
            .expect("optional layout includes every required region"),
            alignment: self.minimum.alignment().max(self.preferred.alignment()),
            ..WorkspaceRequirement::NONE
        }
    }
    /// # Safety
    /// Caller exclusively lends live Host storage disjoint from tensor payloads
    /// until execution and output publication finish. Nothing escapes the loan.
    pub(super) unsafe fn bind<'p, 's>(
        &'p self,
        workspace: Option<WorkspaceView>,
    ) -> Result<Bound<'p, 's, T>> {
        let layout = if workspace.map_or(0, |v| v.bytes()) >= self.preferred.bytes() {
            self.preferred
        } else {
            self.minimum
        };
        let [y, panel, tmp, neighbors, bilinear, phase] = layout.bind(workspace)?;
        // SAFETY: checked composite regions are aligned and mutually disjoint.
        // Each typed value is initialized before constructing its reference.
        unsafe {
            let scratch = ProjectionScratch::bind_layout(
                "DeformConv matrix phase",
                WorkspaceLayout::new([array::<u8>(phase.bytes())?])?,
                Some(phase),
            )?;
            let [scratch] = scratch;
            Ok(Bound {
                plan: self,
                y: initialize(y, self.lengths[0], T::default()),
                panel: initialize(panel, self.lengths[1], T::default()),
                tmp: initialize(tmp, self.lengths[2], T::default()),
                neighbors: initialize(neighbors, self.lengths[3], Neighbors::default()),
                bilinear: initialize(bilinear, self.lengths[4], None),
                scratch,
            })
        }
    }
}
/// # Safety
/// Region must exclusively cover `len` properly aligned live T slots for 's.
unsafe fn initialize<'s, T: Copy>(view: WorkspaceView, len: usize, value: T) -> &'s mut [T] {
    if len == 0 {
        return &mut [];
    }
    let p = view.ptr().0.cast::<T>();
    // SAFETY: caller bound the typed region; initialize valid values, including
    // Option discriminants, instead of assuming an all-zero representation.
    unsafe {
        for i in 0..len {
            p.add(i).write(value)
        }
        std::slice::from_raw_parts_mut(p, len)
    }
}
