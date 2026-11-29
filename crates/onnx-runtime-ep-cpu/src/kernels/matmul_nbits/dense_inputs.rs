//! Lazy dense-decoder readers over one already-admitted operation workspace.
//! Source descriptors retain original backing; cache hits do not read snapshots.
use std::alloc::Layout;

use onnx_runtime_ep_api::{Result, TensorView};

use super::{MatMulNBitsKernel, NBitsDenseRows, NBitsLayout, error};
use crate::kernels::{
    decoded_projection::ProjectionScratch, packed_bytes::PackedByteSource,
    projection_input::ProjectionInput,
};
use crate::strided::{HostStorageGeometry, validate_host_storage};

struct GroupIndices<'a> {
    view: &'a TensorView<'a>,
    geometry: HostStorageGeometry,
    borrowed: bool,
}
impl<'a> GroupIndices<'a> {
    fn new(view: &'a TensorView<'a>) -> Result<Self> {
        let geometry = validate_host_storage::<i32>("MatMulNBits", "g_idx", view)?;
        let len = geometry.elements();
        if view.shape.len() != 1 {
            return Err(error(format!(
                "g_idx must have rank one, got {:?}; bind one group index per K element",
                view.shape
            )));
        }
        Ok(Self {
            view,
            geometry,
            borrowed: len == 0 || crate::dtype::can_borrow_dense::<i32>(view),
        })
    }
    fn staging_elements(&self) -> usize {
        if self.borrowed {
            0
        } else {
            self.geometry.elements()
        }
    }
    fn read<'s>(&'s self, scratch: &'s mut ProjectionScratch<'_>) -> Result<&'s [i32]> {
        if self.geometry.elements() == 0 {
            return Ok(&[]);
        }
        if self.borrowed {
            // SAFETY: construction proves aligned contiguous Host i32 storage;
            // the owning executor supplies live initialized logical values.
            return Ok(unsafe {
                std::slice::from_raw_parts(self.view.data_ptr::<i32>(), self.geometry.elements())
            });
        }
        let bytes = self
            .geometry
            .elements()
            .checked_mul(size_of::<i32>())
            .ok_or_else(|| error("g_idx snapshot byte count overflows; reduce K"))?;
        let target = scratch.byte_storage(bytes)?;
        let destination = target.as_mut_ptr().cast::<i32>();
        for index in 0..self.geometry.elements() {
            let offset = index as isize * self.view.strides[0] as isize;
            // SAFETY: the validated Host span bounds each source index. The
            // admitted byte prefix contains len complete, f32/i32-aligned
            // words; initialize each word once before publishing an i32 slice.
            unsafe {
                let value = self.view.data_ptr::<i32>().offset(offset).read_unaligned();
                destination.add(index).write(value);
            }
        }
        // SAFETY: every byte was initialized above; ProjectionScratch provides
        // f32-aligned storage, which also satisfies i32 alignment and length.
        Ok(unsafe {
            std::slice::from_raw_parts(target.as_ptr().cast::<i32>(), self.geometry.elements())
        })
    }
}

pub(super) struct DenseInputSources<'a> {
    packed: PackedByteSource<'a>,
    scales: ProjectionInput<'a>,
    zero_points: Option<PackedByteSource<'a>>,
    groups: Option<GroupIndices<'a>>,
    k: usize,
    k_blocks: usize,
    zp_row_bytes: usize,
    layout: NBitsLayout,
}
impl<'a> DenseInputSources<'a> {
    pub(super) fn new(
        kernel: &MatMulNBitsKernel,
        packed: &'a TensorView<'a>,
        scales: &'a TensorView<'a>,
        zero_points: Option<&'a TensorView<'a>>,
        groups: Option<&'a TensorView<'a>>,
    ) -> Result<Self> {
        let k_blocks = kernel.k.div_ceil(kernel.block_size);
        let zp_row_bytes = k_blocks
            .checked_mul(kernel.bits)
            .map(|n| n.div_ceil(8))
            .ok_or_else(|| error("zero-point row byte count overflows; reduce K/block count"))?;
        Ok(Self {
            packed: PackedByteSource::full("MatMulNBits B", packed)?,
            scales: ProjectionInput::new("MatMulNBits", "scales", scales)?,
            zero_points: zero_points
                .map(|v| PackedByteSource::full("MatMulNBits zero_points", v))
                .transpose()?,
            groups: groups.map(GroupIndices::new).transpose()?,
            k: kernel.k,
            k_blocks,
            zp_row_bytes,
            layout: NBitsLayout {
                bits: kernel.bits,
                block_size: kernel.block_size,
            },
        })
    }
    pub(super) fn overlaps(&self, target: HostStorageGeometry) -> bool {
        self.packed.geometry().overlaps(target)
            || self.scales.geometry().overlaps(target)
            || self
                .zero_points
                .as_ref()
                .is_some_and(|v| v.geometry().overlaps(target))
            || self
                .groups
                .as_ref()
                .is_some_and(|v| v.geometry.overlaps(target))
    }
    pub(super) fn needs_snapshot(&self) -> bool {
        self.packed.copy_bytes() != 0
            || self.scales.staging_elements() != 0
            || self
                .zero_points
                .as_ref()
                .is_some_and(|v| v.copy_bytes() != 0)
            || self
                .groups
                .as_ref()
                .is_some_and(|v| v.staging_elements() != 0)
    }
    pub(super) fn regions(&self) -> Result<[Layout; 4]> {
        let elements = [
            self.packed.copy_bytes().div_ceil(4),
            self.scales.staging_elements(),
            self.zero_points
                .as_ref()
                .map_or(0, |v| v.copy_bytes().div_ceil(4)),
            self.groups
                .as_ref()
                .map_or(0, GroupIndices::staging_elements),
        ];
        let mut regions = [Layout::new::<[f32; 0]>(); 4];
        for (region, elements) in regions.iter_mut().zip(elements) {
            *region = Layout::array::<f32>(elements).map_err(|_| {
                error("dense input snapshot exceeds addressable capacity; reduce weight dimensions")
            })?;
        }
        Ok(regions)
    }
}

/// Exclusive borrowed source lanes. This is neither a backing owner nor a pool.
pub(super) struct DenseInputWorkspace<'a, 'scratch> {
    sources: &'a DenseInputSources<'a>,
    lanes: [ProjectionScratch<'scratch>; 4],
}
impl<'a, 'scratch> DenseInputWorkspace<'a, 'scratch> {
    pub(super) fn new(
        sources: &'a DenseInputSources<'a>,
        lanes: [ProjectionScratch<'scratch>; 4],
    ) -> Self {
        Self { sources, lanes }
    }
    pub(super) fn rows(&mut self) -> Result<NBitsDenseRows<'_>> {
        let [packed, scales, points, groups] = &mut self.lanes;
        let group_indices = self
            .sources
            .groups
            .as_ref()
            .map(|source| source.read(groups))
            .transpose()?;
        if let Some(indices) = group_indices {
            if indices.len() != self.sources.k {
                return Err(error(format!(
                    "g_idx has {} entries for K={}; supply one group index per K element",
                    indices.len(),
                    self.sources.k
                )));
            }
            for (index, &group) in indices.iter().enumerate() {
                if group < 0 || group as usize >= self.sources.k_blocks {
                    return Err(error(format!(
                        "g_idx[{index}]={group} is outside 0..{}; supply valid scale/zero-point group indices",
                        self.sources.k_blocks
                    )));
                }
            }
        }
        // Validate every group before touching packed/scales payloads.
        Ok(NBitsDenseRows {
            packed: self.sources.packed.read(packed)?,
            scales: self.sources.scales.read(scales)?,
            zero_points: self
                .sources
                .zero_points
                .as_ref()
                .map(|source| source.read(points))
                .transpose()?,
            group_indices,
            k_blocks: self.sources.k_blocks,
            zp_row_bytes: self.sources.zp_row_bytes,
            layout: self.sources.layout,
        })
    }
}
