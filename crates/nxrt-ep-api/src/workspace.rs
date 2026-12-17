//! Checked partitioning of executor-owned scratch without allocating or charging.
use crate::{DevicePtrMut, EpError, Result, WorkspaceView};
use std::alloc::Layout;

/// Provider-scoped facts that can change metadata-only workspace requirements.
/// Equality means the same fixed kernel and tensor metadata have the same safe
/// bound. This is not a memory owner or a quota/admission token.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WorkspaceContextKey(u64);

impl WorkspaceContextKey {
    /// Requirements are independent of the caller's execution environment.
    pub const STABLE: Self = Self(0);

    pub const fn new(value: u64) -> Self {
        Self(value)
    }
}

/// Allocation-free reader for ambient execution facts. The selected reader is
/// immutable for its provider's lifetime; fixed provider configuration already
/// belongs to the compiled kernel, not to an arbitrary environment epoch.
/// This Copy value does not own its callback code: callers must keep the
/// originating provider/module alive through every read. Plugin adapters retain
/// that owner alongside this reader; it cannot be used as a module keepalive.
#[derive(Clone, Copy, Debug, Default)]
pub struct WorkspaceContextReader(Option<fn() -> WorkspaceContextKey>);

impl WorkspaceContextReader {
    pub const STABLE: Self = Self(None);

    pub const fn new(read: fn() -> WorkspaceContextKey) -> Self {
        Self(Some(read))
    }

    pub fn read(self) -> WorkspaceContextKey {
        match self.0 {
            Some(read) => read(),
            None => WorkspaceContextKey::STABLE,
        }
    }
}

/// A fixed set of disjoint regions within one executor workspace.
///
/// This describes byte ranges only. Binding produces raw device views, never
/// Rust references: the caller still establishes device accessibility, lifetime
/// and exclusive access before dereferencing them.
#[derive(Clone, Copy, Debug)]
pub struct WorkspaceLayout<const N: usize> {
    offsets: [usize; N],
    regions: [Layout; N],
    layout: Layout,
}

impl<const N: usize> WorkspaceLayout<N> {
    /// Known-zero regions: no backing, payload type or alignment is required.
    pub const EMPTY: Self = Self {
        offsets: [0; N],
        regions: [Layout::new::<()>(); N],
        layout: Layout::new::<()>(),
    };

    pub fn new(regions: [Layout; N]) -> Result<Self> {
        let mut layout = Layout::new::<()>();
        let mut offsets = [0; N];
        for (index, region) in regions.iter().enumerate() {
            let (next, offset) = layout.extend(*region).map_err(|_| {
                EpError::KernelFailed(format!(
                    "workspace region {index} ({} bytes, alignment {}) exceeds addressable layout capacity; reduce the prepared shape",
                    region.size(), region.align()
                ))
            })?;
            layout = next;
            offsets[index] = offset;
        }
        Ok(Self {
            offsets,
            regions,
            layout,
        })
    }

    /// Copy region specifications for another independently checked layout.
    pub fn regions(&self) -> [Layout; N] {
        self.regions
    }

    pub fn bytes(&self) -> usize {
        self.layout.size()
    }
    pub fn alignment(&self) -> usize {
        self.layout.align()
    }

    /// Embed this checked layout as one region of a larger operation loan.
    pub fn allocation_layout(&self) -> Layout {
        self.layout
    }

    /// Validate the complete layout once and split it into nonoverlapping raw
    /// views. Zero-sized regions need no readable or writable backing.
    pub fn bind(&self, workspace: Option<WorkspaceView>) -> Result<[WorkspaceView; N]> {
        let view =
            workspace.unwrap_or_else(|| WorkspaceView::new(DevicePtrMut(std::ptr::null_mut()), 0));
        let address = view.ptr().0 as usize;
        if self.bytes() != 0
            && (view.bytes() < self.bytes()
                || address == 0
                || !address.is_multiple_of(self.alignment())
                || address.checked_add(self.bytes()).is_none())
        {
            return Err(EpError::KernelFailed(format!(
                "workspace needs {} bytes aligned to {}, received {} bytes at {address:#x}; prepare and pass the kernel's workspace requirement before execution",
                self.bytes(),
                self.alignment(),
                view.bytes()
            )));
        }
        Ok(std::array::from_fn(|index| {
            WorkspaceView::new(
                DevicePtrMut(
                    view.ptr()
                        .0
                        .cast::<u8>()
                        .wrapping_add(self.offsets[index])
                        .cast(),
                ),
                self.regions[index].size(),
            )
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn agrees_with_standard_extend<const N: usize>(regions: [Layout; N]) {
        let mut expected = Layout::new::<()>();
        let mut offsets = [0; N];
        for (index, region) in regions.iter().enumerate() {
            match expected.extend(*region) {
                Ok((next, offset)) => {
                    expected = next;
                    offsets[index] = offset;
                }
                Err(_) => {
                    let error = WorkspaceLayout::new(regions).unwrap_err().to_string();
                    assert!(error.contains(&format!("region {index} (")), "{error}");
                    return;
                }
            }
        }
        let actual = WorkspaceLayout::new(regions).unwrap();
        assert_eq!(actual.offsets, offsets, "{regions:?}");
        assert_eq!(actual.regions, regions);
        assert_eq!(actual.layout, expected, "{regions:?}");
    }

    #[test]
    fn composed_region_specs_recompute_offsets_without_mutating_original() {
        let original =
            WorkspaceLayout::new([Layout::array::<u8>(3).unwrap(), Layout::new::<u64>()]).unwrap();
        let mut regions = original.regions();
        regions[0] = Layout::from_size_align(17, 16).unwrap();
        let expanded = WorkspaceLayout::new(regions).unwrap();
        let mut backing = [0u128; 2];
        let view = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), 32);
        let old = original.bind(Some(view)).unwrap();
        let new = expanded.bind(Some(view)).unwrap();
        assert_eq!(original.regions()[0].size(), 3);
        assert_eq!((original.bytes(), expanded.bytes()), (16, 32));
        assert_eq!(old[1].ptr().0 as usize - old[0].ptr().0 as usize, 8);
        assert_eq!(new[1].ptr().0 as usize - new[0].ptr().0 as usize, 24);
    }

    #[test]
    fn constructor_matches_standard_extend_for_empty_padding_and_alignment() {
        agrees_with_standard_extend([]);
        let candidates = [1, 2, 8, 64]
            .map(|align| {
                [0, 1, 3, 8, 15, 64].map(|size| Layout::from_size_align(size, align).unwrap())
            })
            .concat();
        for &a in &candidates {
            agrees_with_standard_extend([a]);
            for &b in &candidates {
                for &c in &candidates {
                    agrees_with_standard_extend([a, b, c]);
                }
            }
        }
        // Eight-region callers may have their only payload anywhere in the bank.
        for payload in 0..8 {
            for empty_align in [1, 4, 64] {
                let mut regions = [Layout::from_size_align(0, empty_align).unwrap(); 8];
                regions[payload] = Layout::from_size_align(3, 8).unwrap();
                agrees_with_standard_extend(regions);
            }
        }
    }

    #[test]
    fn constructor_preserves_capacity_boundary_and_first_overflow_region() {
        let max = isize::MAX as usize;
        let empty = Layout::new::<()>();
        let high_empty = Layout::from_size_align(0, 64).unwrap();
        for align in [1, 2, 8, 64] {
            let largest = max & !(align - 1);
            for size in [largest, largest - 1, largest - 64] {
                let big = Layout::from_size_align(size, align).unwrap();
                agrees_with_standard_extend([empty, big, empty]);
                agrees_with_standard_extend([high_empty, big, empty]);
                agrees_with_standard_extend([big, high_empty, empty]);
                agrees_with_standard_extend([big, empty, Layout::new::<u64>()]);
                agrees_with_standard_extend([big, big, empty]);
            }
        }
    }

    #[test]
    fn partitions_mixed_alignment_without_overlap() {
        let layout = WorkspaceLayout::new([
            Layout::from_size_align(3, 1).unwrap(),
            Layout::from_size_align(8, 8).unwrap(),
        ])
        .unwrap();
        assert_eq!((layout.bytes(), layout.alignment()), (16, 8));
        let mut backing = [0u64; 2];
        let view = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), 16);
        let [a, b] = layout.bind(Some(view)).unwrap();
        assert_eq!(a.bytes(), 3);
        assert_eq!(b.bytes(), 8);
        assert_eq!(b.ptr().0 as usize - a.ptr().0 as usize, 8);
    }

    #[test]
    fn rejects_missing_short_misaligned_or_wrapping_backing() {
        let layout = WorkspaceLayout::new([Layout::array::<u64>(2).unwrap()]).unwrap();
        let mut backing = [0u64; 3];
        for view in [
            None,
            Some(WorkspaceView::new(
                DevicePtrMut(backing.as_mut_ptr().cast()),
                8,
            )),
            Some(WorkspaceView::new(
                DevicePtrMut(backing.as_mut_ptr().cast::<u8>().wrapping_add(1).cast()),
                16,
            )),
            Some(WorkspaceView::new(
                DevicePtrMut((usize::MAX - 7) as *mut _),
                16,
            )),
        ] {
            assert!(
                layout
                    .bind(view)
                    .unwrap_err()
                    .to_string()
                    .contains("prepare and pass")
            );
        }
    }

    #[test]
    fn constant_empty_regions_bind_without_backing_or_alignment() {
        let empty = WorkspaceLayout::<7>::EMPTY;
        assert_eq!((empty.bytes(), empty.alignment()), (0, 1));
        for view in empty.bind(None).unwrap() {
            assert_eq!(view.bytes(), 0);
        }
        assert_eq!(WorkspaceLayout::<0>::EMPTY.bytes(), 0);
    }

    #[test]
    fn empty_regions_need_no_backing_and_overflow_is_checked() {
        let empty = WorkspaceLayout::new([Layout::array::<f32>(0).unwrap(); 2]).unwrap();
        assert!(
            empty
                .bind(None)
                .unwrap()
                .iter()
                .all(|view| view.bytes() == 0)
        );
        let big = Layout::from_size_align(isize::MAX as usize, 1).unwrap();
        assert!(WorkspaceLayout::new([big, big]).is_err());
    }
}
