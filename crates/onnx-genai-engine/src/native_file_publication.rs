//! Publication of newly decoded complete Native state-file payloads.
//! This token belongs to one read/install operation, never to an old capture.
use crate::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray, ProcessorElement,
    ProcessorExternalAdmission,
};
use anyhow::Context as _;
use onnx_runtime_session::{HostElement, OwnedHostArray, PendingHostTensor, Tensor};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

pub(crate) struct NativeFilePublication {
    lease: NativeFileReadLease,
}
#[derive(Clone)]
pub(crate) struct NativeFileReadLease {
    // The actual flag allocation drops before its original admission. The
    // admission's own runtime bookkeeping is not a whole-Host/RSS claim.
    committed: Arc<AtomicBool>,
    _admission: Arc<ProcessorExternalAdmission>,
    scope: ProcessorAllocationScope,
}
impl NativeFilePublication {
    pub(crate) fn new(scope: &ProcessorAllocationScope) -> anyhow::Result<Self> {
        // Pinned Rust Arc storage is its two atomic reference counters followed
        // by T at the required alignment. Include trailing allocation padding.
        let header = std::alloc::Layout::array::<AtomicUsize>(2)
            .context("Native file publication reference-count header layout overflows")?;
        let (layout, _) = header
            .extend(std::alloc::Layout::new::<AtomicBool>())
            .context("Native file publication flag layout overflows")?;
        let bytes = layout.pad_to_align().size();
        let admission = scope.reserve_external(u64::try_from(bytes)?, ProcessorAllocationRole::SemanticState)
            .map_err(|error| error.context("admit Native state-file publication metadata against the original Host/process scope before reading payloads; release retained state or increase Host capacity"))?;
        Ok(Self {
            lease: NativeFileReadLease {
                committed: Arc::new(AtomicBool::new(false)),
                _admission: Arc::new(admission),
                scope: scope.clone(),
            },
        })
    }
    pub(crate) fn read_lease(&self) -> NativeFileReadLease {
        self.lease.clone()
    }
    pub(crate) fn commit(self) {
        self.lease.committed.store(true, Ordering::Release);
    }
}
impl NativeFileReadLease {
    pub(crate) fn is_pending(&self) -> bool {
        !self.committed.load(Ordering::Acquire)
    }
    pub(crate) fn verify_scope(&self, scope: &ProcessorAllocationScope) -> anyhow::Result<()> {
        if self.scope.same_scope(scope) {
            return Ok(());
        }
        let actual = scope
            .host_resource_funding()
            .context("resolve actual Native file payload Host/process authority before reading")?;
        let original = self.scope.host_resource_funding().context(
            "resolve original Native complete-file Host/process authority before reading",
        )?;
        anyhow::ensure!(
            actual.shares_physical_authority(&original),
            "Native file payload and publication metadata belong to different Host authorities or process managers; use the loaded Engine's original scope"
        );
        Ok(())
    }
}
impl std::fmt::Debug for NativeFileReadLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeFileReadLease")
            .field("pending", &self.is_pending())
            .finish_non_exhaustive()
    }
}
/// Actual pinned Arc allocation layout, including both counters and padding.
pub(crate) fn arc_allocation_bytes<T>() -> anyhow::Result<u64> {
    let (layout, _) = std::alloc::Layout::array::<AtomicUsize>(2)
        .context("Native file owner reference-count layout overflows")?
        .extend(std::alloc::Layout::new::<T>())
        .context("Native file owner backing layout overflows")?;
    Ok(u64::try_from(layout.pad_to_align().size())?)
}

mod sealed {
    pub trait Backing {
        fn reject(self);
    }
}
impl sealed::Backing for Tensor {
    fn reject(self) {
        drop(PendingHostTensor::new(self));
    }
}
impl<T: HostElement> sealed::Backing for OwnedHostArray<T> {
    fn reject(self) {
        self.require_backing_release();
        drop(self);
    }
}
impl<T: ProcessorElement> sealed::Backing for ProcessorArray<T> {
    fn reject(self) {
        self.require_backing_release();
        drop(self);
    }
}
/// One unique newly read backing. Shared wrappers may borrow it, but no caller
/// can replace the whole payload and escape its pending retirement decision.
/// Committing changes only the decision; no DeviceBuffer marker is cleared.
pub(crate) struct NativeFilePayload<T: sealed::Backing> {
    value: Option<T>,
    publication: Option<NativeFileReadLease>,
}
impl<T: sealed::Backing> NativeFilePayload<T> {
    pub(crate) fn new(value: T, publication: Option<NativeFileReadLease>) -> Self {
        Self {
            value: Some(value),
            publication,
        }
    }
    pub(crate) fn get(&self) -> &T {
        self.value
            .as_ref()
            .expect("file payload remains owned until final drop")
    }
}
impl<T: sealed::Backing> std::ops::Deref for NativeFilePayload<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.get()
    }
}
impl<T: sealed::Backing> Drop for NativeFilePayload<T> {
    fn drop(&mut self) {
        if self
            .publication
            .as_ref()
            .is_some_and(NativeFileReadLease::is_pending)
            && let Some(value) = self.value.take()
        {
            sealed::Backing::reject(value);
        }
    }
}

impl<T: ProcessorElement> NativeFilePayload<ProcessorArray<T>> {
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        self.value
            .as_mut()
            .expect("file payload remains owned")
            .as_mut_slice()
    }
}
impl<T: HostElement> NativeFilePayload<OwnedHostArray<T>> {
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        self.value
            .as_mut()
            .expect("file payload remains owned")
            .as_mut_slice()
    }
}
/// Shared numeric backing. The file-only wrapper admission lives outside its
/// allocation, so the final real Arc deallocates before refunding its credit.
/// The admission's own Arc bookkeeping is not a whole Host/RSS claim.
pub(crate) struct NativeFileShared<T: sealed::Backing> {
    storage: SharedStorage<T>,
}
enum SharedStorage<T: sealed::Backing> {
    Completed(Arc<T>),
    Imported {
        backing: Arc<NativeFilePayload<T>>,
        admission: Arc<ProcessorExternalAdmission>,
    },
}
impl<T: sealed::Backing> Clone for NativeFileShared<T> {
    fn clone(&self) -> Self {
        Self {
            storage: match &self.storage {
                SharedStorage::Completed(value) => SharedStorage::Completed(value.clone()),
                SharedStorage::Imported { backing, admission } => SharedStorage::Imported {
                    backing: backing.clone(),
                    admission: admission.clone(),
                },
            },
        }
    }
}
impl<T: sealed::Backing> NativeFileShared<T> {
    pub(crate) fn completed(value: T) -> Self {
        Self {
            storage: SharedStorage::Completed(Arc::new(value)),
        }
    }
    pub(crate) fn imported(
        value: T,
        lease: NativeFileReadLease,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        let backing = NativeFilePayload::new(value, Some(lease.clone()));
        lease.verify_scope(scope)?;
        let admission = scope.reserve_external(arc_allocation_bytes::<NativeFilePayload<T>>()?, ProcessorAllocationRole::SemanticState)
            .map_err(|error| error.context("admit actual imported Native shared-owner wrapper before allocating it; release Host/process metadata headroom"))?;
        Ok(Self {
            storage: SharedStorage::Imported {
                backing: Arc::new(backing),
                admission: Arc::new(admission),
            },
        })
    }
    #[cfg(test)]
    pub(crate) fn wrapper_admission_bytes(&self) -> u64 {
        match &self.storage {
            SharedStorage::Completed(_) => 0,
            SharedStorage::Imported { admission, .. } => admission.bytes(),
        }
    }
    #[cfg(test)]
    pub(crate) fn publication_admission_bytes(&self) -> u64 {
        match &self.storage {
            SharedStorage::Completed(_) => 0,
            SharedStorage::Imported { backing, .. } => backing
                .publication
                .as_ref()
                .map_or(0, |lease| lease._admission.bytes()),
        }
    }
    #[cfg(test)]
    pub(crate) fn shares_publication<U: sealed::Backing>(
        &self,
        other: &NativeFileShared<U>,
    ) -> bool {
        match (&self.storage, &other.storage) {
            (
                SharedStorage::Imported { backing: a, .. },
                SharedStorage::Imported { backing: b, .. },
            ) => a
                .publication
                .as_ref()
                .zip(b.publication.as_ref())
                .is_some_and(|(a, b)| Arc::ptr_eq(&a.committed, &b.committed)),
            _ => false,
        }
    }
    pub(crate) fn shares_backing(&self, other: &Self) -> bool {
        match (&self.storage, &other.storage) {
            (SharedStorage::Completed(a), SharedStorage::Completed(b)) => Arc::ptr_eq(a, b),
            (
                SharedStorage::Imported { backing: a, .. },
                SharedStorage::Imported { backing: b, .. },
            ) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}
impl<T: sealed::Backing> std::ops::Deref for NativeFileShared<T> {
    type Target = T;
    fn deref(&self) -> &T {
        match &self.storage {
            SharedStorage::Completed(value) => value,
            SharedStorage::Imported { backing, .. } => backing.get(),
        }
    }
}
impl<T: sealed::Backing + std::fmt::Debug> std::fmt::Debug for NativeFilePayload<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.get().fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    use onnx_runtime_session::HostTensorAllocator;
    #[test]
    fn imported_shared_owner_header_denial_retires_only_its_new_payload_and_retry_shares_grant()
    -> anyhow::Result<()> {
        let manager = ProcessMemoryManager::new()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            8192,
            0,
        )));
        let memory = CpuBufferMemory::governed(&manager, books.clone())?;
        let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default().with_buffer_memory(memory.clone())?,
        )?);
        let allocator = HostTensorAllocator::new(cpu)?;
        let scope = ProcessorAllocationScope::host(books.clone(), &manager, allocator.clone())?;
        let mut old = allocator.array::<u8>(4)?;
        old.as_mut_slice().copy_from_slice(&[2, 4, 6, 8]);
        let publication = NativeFilePublication::new(&scope)?;
        let baseline = books.used(Tier::Host);
        let old_ids = manager
            .snapshot()?
            .allocations
            .into_iter()
            .map(|a| a.identity)
            .collect::<std::collections::HashSet<_>>();
        let bytes = arc_allocation_bytes::<NativeFilePayload<OwnedHostArray<u8>>>()?;
        let candidate = allocator.array::<u8>(8)?;
        manager.set_process_limit(Tier::Host, baseline + 8 + bytes - 1)?;
        assert!(NativeFileShared::imported(candidate, publication.read_lease(), &scope).is_err());
        assert_eq!(books.used(Tier::Host), baseline);
        assert_eq!(manager.process_used(Tier::Host), baseline);
        assert_eq!(memory.retained_bytes(), 0);
        assert_eq!(
            manager
                .snapshot()?
                .allocations
                .into_iter()
                .map(|a| a.identity)
                .collect::<std::collections::HashSet<_>>(),
            old_ids
        );
        assert_eq!(old.as_slice(), &[2, 4, 6, 8]);
        manager.set_process_limit(Tier::Host, 8192)?;
        let mut data = allocator.array::<u8>(8)?;
        data.as_mut_slice()
            .copy_from_slice(&[1, 3, 5, 7, 9, 11, 13, 15]);
        let owner = NativeFileShared::imported(data, publication.read_lease(), &scope)?;
        let alias = owner.clone();
        assert!(owner.shares_backing(&alias));
        assert_eq!(books.used(Tier::Host), baseline + bytes + 8);
        assert_eq!(manager.process_used(Tier::Host), baseline + bytes + 8);
        drop(owner);
        assert_eq!(alias.as_slice(), &[1, 3, 5, 7, 9, 11, 13, 15]);
        assert_eq!(books.used(Tier::Host), baseline + bytes + 8);
        drop(alias);
        assert_eq!(books.used(Tier::Host), baseline);
        assert_eq!(manager.process_used(Tier::Host), baseline);
        assert_eq!(memory.retained_bytes(), 0);
        drop(publication);
        assert_eq!(books.used(Tier::Host), 4);
        assert_eq!(manager.process_used(Tier::Host), 4);
        assert_eq!(old.as_slice(), &[2, 4, 6, 8]);
        drop(old);
        assert_eq!(memory.retained_bytes(), 4);
        assert_eq!(memory.trim_idle(u64::MAX)?, 4);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        Ok(())
    }
    #[test]
    fn file_candidates_share_one_decision_and_keep_old_owners_until_last_alias()
    -> anyhow::Result<()> {
        let manager = ProcessMemoryManager::new()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            8192,
            0,
        )));
        let memory = CpuBufferMemory::governed(&manager, books.clone())?;
        let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default().with_buffer_memory(memory.clone())?,
        )?);
        let allocator = HostTensorAllocator::new(cpu)?;
        let scope = ProcessorAllocationScope::host(books.clone(), &manager, allocator.clone())?;
        let mut old = allocator.array::<u8>(4)?;
        old.as_mut_slice().copy_from_slice(&[3, 5, 7, 9]);
        let old_ids = manager
            .snapshot()?
            .allocations
            .into_iter()
            .map(|a| a.identity)
            .collect::<std::collections::HashSet<_>>();
        let publication = NativeFilePublication::new(&scope)?;
        let same_books =
            ProcessorAllocationScope::host(books.clone(), &manager, allocator.clone())?;
        publication.read_lease().verify_scope(&same_books)?;
        let foreign_manager = ProcessMemoryManager::new()?;
        let foreign_books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            8192,
            0,
        )));
        let foreign_memory = CpuBufferMemory::governed(&foreign_manager, foreign_books.clone())?;
        let foreign_cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default().with_buffer_memory(foreign_memory.clone())?,
        )?);
        let foreign_scope = ProcessorAllocationScope::host(
            foreign_books.clone(),
            &foreign_manager,
            HostTensorAllocator::new(foreign_cpu)?,
        )?;
        assert!(
            publication
                .read_lease()
                .verify_scope(&foreign_scope)
                .is_err()
        );
        assert_eq!(foreign_books.used(Tier::Host), 0);
        assert_eq!(foreign_manager.process_used(Tier::Host), 0);
        let flag_charge = books.used(Tier::Host) - 4;
        assert!(flag_charge > 0);
        assert_eq!(manager.process_used(Tier::Host), 4 + flag_charge);
        // Header admission is outside the test's real Arc allocation. Product
        // readers include this same sizeof in their container inventories.
        let header_bytes = arc_allocation_bytes::<NativeFilePayload<OwnedHostArray<u8>>>()?;
        let header =
            scope.reserve_external(header_bytes, ProcessorAllocationRole::SemanticState)?;
        let mut data = allocator.array::<u8>(8)?;
        data.as_mut_slice()
            .copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let owner = Arc::new(NativeFilePayload::new(data, Some(publication.read_lease())));
        let alias = owner.clone();
        drop(owner);
        assert_eq!(alias.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(books.used(Tier::Host), 4 + flag_charge + header_bytes + 8);
        assert_eq!(
            manager.process_used(Tier::Host),
            4 + flag_charge + header_bytes + 8
        );
        drop(alias);
        drop(header);
        assert_eq!(books.used(Tier::Host), 4 + flag_charge);
        assert_eq!(manager.process_used(Tier::Host), 4 + flag_charge);
        assert_eq!(
            memory.retained_bytes(),
            0,
            "unpublished file owners never enter reusable idle"
        );
        drop(publication);
        assert_eq!(books.used(Tier::Host), 4);
        assert_eq!(manager.process_used(Tier::Host), 4);
        assert_eq!(
            manager
                .snapshot()?
                .allocations
                .into_iter()
                .map(|a| a.identity)
                .collect::<std::collections::HashSet<_>>(),
            old_ids
        );
        assert_eq!(old.as_slice(), &[3, 5, 7, 9]);
        let publication = NativeFilePublication::new(&scope)?;
        let header =
            scope.reserve_external(header_bytes, ProcessorAllocationRole::SemanticState)?;
        let owner = Arc::new(NativeFilePayload::new(
            allocator.array::<u8>(8)?,
            Some(publication.read_lease()),
        ));
        let alias = owner.clone();
        let committed_lease = publication.read_lease();
        publication.commit();

        drop(owner);
        assert_eq!(memory.trim_idle(u64::MAX)?, 0);
        assert_eq!(alias.len(), 8);
        drop(alias);
        drop(header);
        assert_eq!(
            memory.retained_bytes(),
            8,
            "only complete installed products use normal reusable retirement"
        );
        assert_eq!(memory.trim_idle(u64::MAX)?, 8);
        drop(committed_lease);
        assert_eq!(books.used(Tier::Host), 4);
        assert_eq!(manager.process_used(Tier::Host), 4);
        assert_eq!(old.as_slice(), &[3, 5, 7, 9]);
        drop(old);
        assert_eq!(memory.trim_idle(u64::MAX)?, 4);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        Ok(())
    }
}
