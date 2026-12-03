//! Checked pinned-Rust shared-owner layouts used before allocating their backing.
use anyhow::Context as _;
use std::sync::atomic::AtomicUsize;
/// Actual pinned Arc allocation layout, including both counters and padding.
pub(crate) fn arc_allocation_bytes<T>() -> anyhow::Result<u64> {
    let (layout, _) = std::alloc::Layout::array::<AtomicUsize>(2)
        .context("shared owner reference-count layout overflows")?
        .extend(std::alloc::Layout::new::<T>())
        .context("shared owner backing layout overflows")?;
    Ok(u64::try_from(layout.pad_to_align().size())?)
}
