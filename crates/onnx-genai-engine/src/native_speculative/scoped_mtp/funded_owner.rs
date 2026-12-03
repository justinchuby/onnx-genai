//! One original allocation credit outlives its actual private Rc allocation.
//! The inline handle never reserves again when cloned. Admission Rc storage is
//! runtime accounting bookkeeping, not a claim of whole-Host/RSS accounting.
use crate::ProcessorExternalAdmission;
use anyhow::Context;
use std::{alloc::Layout, cell::Cell, ops::Deref, rc::Rc};
pub(crate) struct FundedRc<T> {
    inner: Rc<T>,
    // Last: Rc<T> destruction/deallocation completes before its original credit.
    credit: Rc<ProcessorExternalAdmission>,
    embedded_header: Option<crate::native_decode::NativeSnapshotHeaderCredit>,
}
impl<T> Clone for FundedRc<T> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            credit: self.credit.clone(),
            embedded_header: self.embedded_header.clone(),
        }
    }
}
impl<T> Deref for FundedRc<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.inner
    }
}
pub(super) trait EmbeddedSnapshot {
    fn inline_snapshot(&self) -> &crate::native_decode::NativePastSnapshot;
}
impl<T> FundedRc<T> {
    // Credit is first: any rejection destroys the supplied backing before refund.
    pub(super) fn new(credit: Rc<ProcessorExternalAdmission>, value: T) -> anyhow::Result<Self> {
        Self::new_inner(credit, value, None)
    }
    pub(super) fn new_with_embedded_snapshot(
        credit: Rc<ProcessorExternalAdmission>,
        value: T,
    ) -> anyhow::Result<Self>
    where
        T: EmbeddedSnapshot,
    {
        let header = value.inline_snapshot().retain_inline_header_credit();
        Self::new_inner(credit, value, Some(header))
    }
    fn new_inner(
        credit: Rc<ProcessorExternalAdmission>,
        value: T,
        embedded_header: Option<crate::native_decode::NativeSnapshotHeaderCredit>,
    ) -> anyhow::Result<Self> {
        let (layout, _) = Layout::array::<Cell<usize>>(2)
            .context("MTP shared-owner reference-count layout overflows")?
            .extend(Layout::new::<T>())
            .context("MTP shared-owner actual allocation layout overflows")?;
        let required = u64::try_from(
            layout
                .pad_to_align()
                .size()
                .checked_sub(embedded_header.as_ref().map_or(0, |proof| proof.bytes()))
                .context("MTP embedded snapshot header exceeds its actual owner allocation")?,
        )?;
        anyhow::ensure!(
            credit.bytes() >= required,
            "MTP shared owner {} requires {required} bytes for its actual Rc allocation but has {} admitted; correct its descriptor inventory before publishing the owner",
            std::any::type_name::<T>(),
            credit.bytes()
        );
        Ok(Self {
            inner: Rc::new(value),
            credit,
            embedded_header,
        })
    }
    pub(super) fn ptr_eq(left: &Self, right: &Self) -> bool {
        Rc::ptr_eq(&left.inner, &right.inner) && Rc::ptr_eq(&left.credit, &right.credit)
    }
    #[cfg(test)]
    pub(super) fn backing(&self) -> &Rc<T> {
        &self.inner
    }
    #[cfg(test)]
    pub(super) fn credit(&self) -> &Rc<ProcessorExternalAdmission> {
        &self.credit
    }
}
