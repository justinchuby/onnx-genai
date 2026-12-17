//! Publication of newly decoded complete Native state-file payloads.
//! This token belongs to one read/install operation, never to an old capture.
use crate::{ProcessorAllocationScope, ProcessorArray, ProcessorElement};
use anyhow::Context as _;
use onnx_runtime_session::{HostElement, OwnedHostArray, PendingHostTensor, Tensor};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

pub(crate) struct NativeFilePublication {
    lease: NativeFileReadLease,
}
#[derive(Clone)]
pub(crate) struct NativeFileReadLease {
    // Every pending payload retains this same publication decision.
    committed: Arc<AtomicBool>,
    scope: ProcessorAllocationScope,
}
impl NativeFilePublication {
    pub(crate) fn new(scope: &ProcessorAllocationScope) -> Self {
        Self {
            lease: NativeFileReadLease {
                committed: Arc::new(AtomicBool::new(false)),
                scope: scope.clone(),
            },
        }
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
/// Shared numeric backing retains the actual payload and pending-file decision.
/// Small Arc/wrapper overhead needs no separate quota admission.
pub(crate) struct NativeFileShared<T: sealed::Backing> {
    storage: SharedStorage<T>,
}
enum SharedStorage<T: sealed::Backing> {
    Completed(Arc<T>),
    Imported { backing: Arc<NativeFilePayload<T>> },
}
impl<T: sealed::Backing> Clone for NativeFileShared<T> {
    fn clone(&self) -> Self {
        Self {
            storage: match &self.storage {
                SharedStorage::Completed(value) => SharedStorage::Completed(value.clone()),
                SharedStorage::Imported { backing } => SharedStorage::Imported {
                    backing: backing.clone(),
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
        Ok(Self {
            storage: SharedStorage::Imported {
                backing: Arc::new(backing),
            },
        })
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
    use onnx_runtime_memory_api::DeviceKey;
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
    use onnx_runtime_session::HostTensorAllocator;

    fn context() -> anyhow::Result<(
        CpuBufferMemory,
        HostTensorAllocator,
        ProcessorAllocationScope,
    )> {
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
        let scope = ProcessorAllocationScope::host(books, &manager, allocator.clone())?;
        Ok((memory, allocator, scope))
    }

    #[test]
    fn imported_shared_owner_scope_refusal_retires_only_new_payload_and_retry_shares_backing()
    -> anyhow::Result<()> {
        let (memory, allocator, scope) = context()?;
        let (_, _, foreign_scope) = context()?;
        let mut old = allocator.array::<u8>(4)?;
        old.as_mut_slice().copy_from_slice(&[2, 4, 6, 8]);
        let publication = NativeFilePublication::new(&scope);
        let candidate = allocator.array::<u8>(8)?;
        assert!(
            NativeFileShared::imported(candidate, publication.read_lease(), &foreign_scope)
                .is_err()
        );
        assert_eq!(old.as_slice(), &[2, 4, 6, 8]);
        assert_eq!(
            memory.retained_bytes(),
            0,
            "rejected pending payload must not enter the idle pool"
        );
        let mut data = allocator.array::<u8>(8)?;
        data.as_mut_slice()
            .copy_from_slice(&[1, 3, 5, 7, 9, 11, 13, 15]);
        let owner = NativeFileShared::imported(data, publication.read_lease(), &scope)?;
        let alias = owner.clone();
        assert!(owner.shares_backing(&alias));
        drop(owner);
        assert_eq!(alias.as_slice(), &[1, 3, 5, 7, 9, 11, 13, 15]);
        drop(alias);
        assert_eq!(memory.retained_bytes(), 0);
        assert_eq!(old.as_slice(), &[2, 4, 6, 8]);
        Ok(())
    }

    #[test]
    fn file_candidates_share_one_decision_and_keep_old_owners_until_last_alias()
    -> anyhow::Result<()> {
        let (memory, allocator, scope) = context()?;
        let mut old = allocator.array::<u8>(4)?;
        old.as_mut_slice().copy_from_slice(&[3, 5, 7, 9]);
        let publication = NativeFilePublication::new(&scope);
        let lease = publication.read_lease();
        let flag = Arc::downgrade(&lease.committed);
        let mut data = allocator.array::<u8>(8)?;
        data.as_mut_slice()
            .copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let owner = Arc::new(NativeFilePayload::new(data, Some(lease)));
        let alias = owner.clone();
        drop(publication);
        drop(owner);
        assert!(flag.upgrade().is_some());
        assert_eq!(alias.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);
        drop(alias);
        assert!(flag.upgrade().is_none());
        assert_eq!(
            memory.retained_bytes(),
            0,
            "unpublished payloads are retired rather than reused"
        );
        assert_eq!(old.as_slice(), &[3, 5, 7, 9]);
        let publication = NativeFilePublication::new(&scope);
        let committed = publication.read_lease();
        let owner = Arc::new(NativeFilePayload::new(
            allocator.array::<u8>(8)?,
            Some(publication.read_lease()),
        ));
        let alias = owner.clone();
        publication.commit();
        assert!(!committed.is_pending());
        drop(owner);
        assert_eq!(alias.len(), 8);
        assert_eq!(memory.trim_idle(u64::MAX)?, 0);
        drop(alias);
        assert!(
            memory.retained_bytes() > 0,
            "committed payloads retain the ordinary reusable retirement policy"
        );
        memory.trim_idle(u64::MAX)?;
        assert_eq!(old.as_slice(), &[3, 5, 7, 9]);
        Ok(())
    }
}
