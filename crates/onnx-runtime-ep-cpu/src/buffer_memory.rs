//! Ordinary Host payloads with manager-owned backing and bounded activation reuse.
use std::sync::Arc;

use onnx_runtime_ep_api::{DeviceBuffer, EpError, Result};
use onnx_runtime_ir::DeviceId;
use onnx_runtime_memory_api::{DeviceKey, HostAllocator, MemoryRole, Tier};
use onnx_runtime_memory_governor::{
    AllocationPublication, AllocationRequest, HostPayloadCache, HostPayloadCachePolicy,
    MemoryAuthorityId, MemoryGovernor, ProcessMemoryManager, RegisteredMemoryAuthority,
    RegisteredMemoryContext, RegisteredMemoryMechanism, ScopedMemoryBinding,
};

/// One ordinary execution-buffer domain, shared by clones, not a copied budget.
///
/// Every physical allocation is charged for its actual nonzero capacity.
/// Eligible completed activations retain that same funded owner for exact-layout
/// reuse, including small buffers. Weights/KV remain uncached.
/// This covers provider-owned tensor/state backing and explicit role-labelled
/// owned byte payloads, not mmap weight residency, arbitrary IR heap, or
/// caller-owned tensors. Workspace and packed weights keep
/// their separate resource domains and must use the same Host authority.
#[derive(Clone)]
pub struct CpuBufferMemory(Arc<BufferDomain>);

/// Uniquely owned initialized Host bytes in this CPU domain. Mutable access
/// requires exclusive ownership; physical backing and grants drop before the
/// retained domain registration. No Clone or ungoverned growth is exposed.
pub struct CpuOwnedBytes {
    backing: Option<DeviceBuffer>,
    length: usize,
    _domain: CpuBufferMemory,
}
impl CpuOwnedBytes {
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: owned_bytes initialized the complete Host allocation and no
        // other object can mutate this private backing.
        unsafe {
            std::slice::from_raw_parts(
                self.backing
                    .as_ref()
                    .expect("live CPU owned bytes")
                    .as_ptr()
                    .cast(),
                self.length,
            )
        }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: unique self/backing ownership and initialized bounded bytes.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.backing
                    .as_mut()
                    .expect("live CPU owned bytes")
                    .as_mut_ptr()
                    .cast(),
                self.length,
            )
        }
    }
}
impl Drop for CpuOwnedBytes {
    fn drop(&mut self) {
        let Some(backing) = self.backing.take() else {
            return;
        };
        // DeviceBuffer deliberately quarantines an owner dropped without a
        // structured release. Consume our private managed owner while its
        // domain registration is still retained by self.
        match backing.into_bound_ownership() {
            Ok(onnx_runtime_ep_api::BoundBufferOwnership::Managed(owner)) => {
                if let Err(error) = self._domain.recycle_completed(owner) {
                    eprintln!(
                        "CPU owned Host bytes release retained ownership: {error}; inspect process memory quarantine"
                    );
                }
            }
            Ok(onnx_runtime_ep_api::BoundBufferOwnership::Binding(owner)) => {
                drop(owner);
                eprintln!(
                    "CPU owned Host bytes lost managed ownership; retained unresolved binding for diagnosis"
                );
            }
            Err(backing) => {
                drop(backing);
                eprintln!(
                    "CPU owned Host bytes lacked binding-issued ownership; inspect allocator invariants"
                );
            }
        }
    }
}
impl std::fmt::Debug for CpuOwnedBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuOwnedBytes")
            .field("length", &self.length)
            .finish_non_exhaustive()
    }
}

struct BufferDomain {
    manager: ProcessMemoryManager,
    binding: ScopedMemoryBinding,
    cache: HostPayloadCache,
    authority: RegisteredMemoryAuthority,
    // Last so the scoped binding drops before backing registration retires.
    _registration: BufferRegistration,
    authority_id: MemoryAuthorityId,
}
struct BufferRegistration {
    manager: ProcessMemoryManager,
    context: RegisteredMemoryContext,
    mechanism: RegisteredMemoryMechanism,
}
impl Drop for BufferRegistration {
    fn drop(&mut self) {
        if let Err(error) = self.manager.retire(&self.mechanism) {
            eprintln!("CPU ordinary Host buffer mechanism could not retire: {error}");
            return;
        }
        if let Err(error) = self.manager.remove_mechanism(&self.mechanism) {
            eprintln!("CPU ordinary Host backing remains pinned by live ownership: {error}");
            return;
        }
        if let Err(error) = self.manager.remove_provider_context(&self.context) {
            eprintln!("CPU ordinary Host context could not retire: {error}");
        }
    }
}
fn backend(
    operation: &'static str,
    source: impl std::error::Error + Send + Sync + 'static,
) -> EpError {
    EpError::Backend {
        operation,
        source: Box::new(source),
    }
}
impl CpuBufferMemory {
    /// Register ordinary backing over the caller's actual Host books.
    pub fn governed(
        manager: &ProcessMemoryManager,
        governor: Arc<dyn MemoryGovernor + Send + Sync>,
    ) -> Result<Self> {
        Self::governed_with_policy(manager, governor, HostPayloadCachePolicy::default())
    }
    fn governed_with_policy(
        manager: &ProcessMemoryManager,
        governor: Arc<dyn MemoryGovernor + Send + Sync>,
        policy: HostPayloadCachePolicy,
    ) -> Result<Self> {
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "CPU ordinary Host payload authority",
                Arc::new(()),
                governor,
            )
            .map_err(|e| backend("register CPU ordinary Host authority", e))?;
        let authority_id = authority.memory_authority_id().ok_or_else(|| EpError::KernelFailed("CPU ordinary Host payloads require a governed authority; supply the actual model Host governor".into()))?;
        let context = manager
            .register_provider_context(DeviceKey::HOST, "CPU ordinary Host payloads", Arc::new(()))
            .map_err(|e| backend("register CPU ordinary Host context", e))?;
        let mechanism = match manager.register_allocator(
            &context,
            &authority,
            "uncached CPU ordinary Host backing",
            Arc::new(HostAllocator),
        ) {
            Ok(mechanism) => mechanism,
            Err(error) => {
                let _ = manager.remove_provider_context(&context);
                return Err(backend("register CPU ordinary Host allocator", error));
            }
        };
        let registration = BufferRegistration {
            manager: manager.clone(),
            context,
            mechanism,
        };
        let binding = manager
            .bind_registered(&registration.mechanism)
            .map_err(|e| backend("bind CPU ordinary Host backing", e))?;
        let cache = HostPayloadCache::new(manager, &authority, &binding, policy)
            .map_err(|e| backend("register CPU ordinary Host retention", e))?;
        Ok(Self(Arc::new(BufferDomain {
            manager: manager.clone(),
            binding,
            cache,
            authority,
            _registration: registration,
            authority_id,
        })))
    }
    pub(crate) fn registered_funding(&self) -> (&ProcessMemoryManager, &RegisteredMemoryAuthority) {
        (&self.0.manager, &self.0.authority)
    }
    pub(crate) fn host_payload_funding(&self) -> onnx_runtime_ep_api::HostPayloadFunding {
        onnx_runtime_ep_api::HostPayloadFunding::new(self.0.authority_id, self.0.manager.clone())
    }
    pub fn authority_id(&self) -> MemoryAuthorityId {
        self.0.authority_id
    }
    pub fn uses_process_manager(&self, manager: &ProcessMemoryManager) -> bool {
        self.0.manager.is_same_instance(manager)
    }
    pub(crate) fn matches_workspace(
        &self,
        pool: &onnx_runtime_memory_governor::HostWorkspacePool,
    ) -> bool {
        pool.authority_id() == Some(self.authority_id())
            && pool.uses_process_manager(&self.0.manager)
    }
    /// Admit and initialize actual owned bytes with an explicit payload role.
    /// Clones of the domain share the same authority, holder and process books.
    pub fn owned_bytes(&self, size: usize, role: MemoryRole) -> Result<CpuOwnedBytes> {
        let mut backing = self.allocate_with_role(size, 256, DeviceId::cpu(), role)?;
        // SAFETY: this is a uniquely owned writable Host allocation. Initialize
        // its full physical capacity before any safe byte slice is published.
        unsafe {
            std::ptr::write_bytes(backing.as_mut_ptr().cast::<u8>(), 0, backing.len());
        }
        Ok(CpuOwnedBytes {
            backing: Some(backing),
            length: size,
            _domain: self.clone(),
        })
    }
    pub(crate) fn owns(&self, owner: &onnx_runtime_memory_governor::ManagedAllocation) -> bool {
        self.0.cache.owns(owner)
    }
    pub(crate) fn recycle_completed(
        &self,
        owner: Box<onnx_runtime_memory_governor::ManagedAllocation>,
    ) -> Result<()> {
        self.0
            .cache
            .recycle_completed(owner)
            .map_err(|e| backend("return completed CPU ordinary Host payload", e))
    }
    /// Release only completed idle backing; active/escaped tensors retain funding.
    pub fn trim_idle(&self, want: u64) -> Result<u64> {
        self.0
            .cache
            .trim_idle(want)
            .map_err(|e| backend("trim CPU ordinary Host payloads", e))
    }
    pub fn retained_bytes(&self) -> u64 {
        self.0.cache.retained_bytes()
    }

    pub(crate) fn allocate(
        &self,
        size: usize,
        alignment: usize,
        device: DeviceId,
    ) -> Result<DeviceBuffer> {
        self.allocate_with_role(size, alignment, device, MemoryRole::Activation)
    }
    fn allocate_with_role(
        &self,
        size: usize,
        alignment: usize,
        device: DeviceId,
        role: MemoryRole,
    ) -> Result<DeviceBuffer> {
        let bytes = size.max(1);
        if bytes > isize::MAX as usize
            || std::alloc::Layout::from_size_align(bytes, alignment).is_err()
        {
            return Err(EpError::KernelFailed(format!(
                "CPU ordinary Host allocation rejects {size} bytes aligned to {alignment}; use addressable capacity and power-of-two alignment"
            )));
        }
        if let Some(owner) = self
            .0
            .cache
            .take_exact(bytes, alignment, role)
            .map_err(|e| backend("reuse CPU ordinary Host payload", e))?
        {
            return Ok(DeviceBuffer::from_managed_allocation(owner, device));
        }
        let bytes64 =
            u64::try_from(bytes).map_err(|e| backend("size CPU ordinary Host allocation", e))?;
        let process_bytes = if self.0.authority.has_process_delegation(Tier::Host) {
            0
        } else {
            bytes64
        };
        let request = AllocationRequest::managed(
            bytes,
            alignment,
            Tier::Host,
            role,
            self.0.cache.holder().clone(),
            bytes64,
        )
        .with_process_reservation(process_bytes);
        let mut publication = AllocationPublication::exclusive(bytes64, bytes64, bytes64);
        publication.process_reserved_bytes = process_bytes;
        let owner = self
            .0
            .binding
            .allocate(request, publication)
            .map_err(|e| backend("allocate CPU ordinary Host execution/state payload", e))?;
        Ok(DeviceBuffer::from_managed_allocation(
            Box::new(owner),
            device,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CpuExecutionProvider, CpuMemoryResources, CpuWeightCacheLimits, DerivedWeightMemory,
    };
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_memory_governor::{HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor};

    fn books(limit: u64) -> Arc<LedgerGovernor> {
        Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            limit,
            0,
        )))
    }
    #[test]
    fn stable_input_proof_requires_the_original_host_domain_owner() {
        let manager = ProcessMemoryManager::new().unwrap();
        let governor = books(512);
        let first = CpuBufferMemory::governed(&manager, governor.clone()).unwrap();
        let second = CpuBufferMemory::governed(&manager, governor.clone()).unwrap();
        let provider = CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(first.clone())
                .unwrap(),
        )
        .unwrap();
        let foreign = CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(second.clone())
                .unwrap(),
        )
        .unwrap();
        let buffer = provider.allocate(64, 64).unwrap();
        let other = foreign.allocate(64, 64).unwrap();
        let original = buffer.managed_owner().unwrap().identity();
        let charged = governor.used(Tier::Host);
        for _ in 0..32 {
            let proof = provider.stable_input_backing(&buffer).unwrap();
            assert!(std::ptr::eq(proof.buffer(), &buffer));
            assert_eq!(proof.buffer().managed_owner().unwrap().identity(), original);
            assert_eq!(governor.used(Tier::Host), charged);
        }
        assert!(provider.stable_input_backing(&other).is_none());
        // SAFETY: a temporary descriptor only; the original owner stays live.
        let alias = unsafe {
            DeviceBuffer::from_borrowed_parts(
                buffer.as_ptr().cast_mut(),
                buffer.device(),
                buffer.len(),
                buffer.alignment(),
            )
        };
        assert!(provider.stable_input_backing(&alias).is_none());
        assert!(
            CpuExecutionProvider::new()
                .unwrap()
                .stable_input_backing(&buffer)
                .is_none()
        );
        provider.deallocate(buffer).unwrap();
        foreign.deallocate(other).unwrap();
        first.trim_idle(u64::MAX).unwrap();
        second.trim_idle(u64::MAX).unwrap();
        assert_eq!(governor.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }

    #[test]
    fn activation_reuses_funded_owner_without_refund_and_exact_layout_only() {
        let manager = ProcessMemoryManager::new().unwrap();
        let governor = books(256);
        let domain = CpuBufferMemory::governed_with_policy(
            &manager,
            governor.clone(),
            HostPayloadCachePolicy::new(128),
        )
        .unwrap();
        let provider = CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(domain.clone())
                .unwrap(),
        )
        .unwrap();
        let first = provider.allocate(64, 64).unwrap();
        let original = manager.snapshot().unwrap().allocations[0].identity;
        provider.deallocate(first).unwrap();
        assert_eq!(domain.retained_bytes(), 64);
        assert_eq!(governor.used(Tier::Host), 64);
        for _ in 0..32 {
            let buffer = provider.allocate(64, 64).unwrap();
            let snapshot = manager.snapshot().unwrap();
            assert_eq!(snapshot.allocations.len(), 1);
            assert_eq!(snapshot.allocations[0].identity, original);
            assert_eq!(snapshot.allocations[0].role, MemoryRole::Activation);
            provider.deallocate(buffer).unwrap();
        }
        // A live output remains exclusive, and alignment is part of the key.
        let held = provider.allocate(64, 64).unwrap();
        let other = provider.allocate(64, 128).unwrap();
        assert_ne!(held.as_ptr(), other.as_ptr());
        assert_eq!(manager.snapshot().unwrap().allocations.len(), 2);
        provider.deallocate(other).unwrap();
        assert_eq!(domain.trim_idle(u64::MAX).unwrap(), 64);
        assert_eq!(governor.used(Tier::Host), 64);
        provider.deallocate(held).unwrap();
        assert_eq!(domain.trim_idle(u64::MAX).unwrap(), 64);
        assert_eq!(governor.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }

    #[test]
    fn activation_cap_role_bypass_and_domain_drop_settle_actual_backing() {
        let manager = ProcessMemoryManager::new().unwrap();
        let governor = books(512);
        let domain = CpuBufferMemory::governed_with_policy(
            &manager,
            governor.clone(),
            HostPayloadCachePolicy::new(64),
        )
        .unwrap();
        for role in [MemoryRole::Weights, MemoryRole::KvCache] {
            drop(domain.owned_bytes(64, role).unwrap());
            assert_eq!(domain.retained_bytes(), 0);
            assert_eq!(governor.used(Tier::Host), 0);
        }
        drop(domain.owned_bytes(16, MemoryRole::Activation).unwrap());
        assert_eq!(
            governor.used(Tier::Host),
            16,
            "small managed payloads retain their actual admission too"
        );
        assert_eq!(domain.trim_idle(u64::MAX).unwrap(), 16);
        assert_eq!(governor.used(Tier::Host), 0);
        let first = domain.owned_bytes(64, MemoryRole::Activation).unwrap();
        let second = domain.owned_bytes(64, MemoryRole::Activation).unwrap();
        drop(first);
        drop(second);
        assert_eq!(domain.retained_bytes(), 64);
        assert_eq!(governor.used(Tier::Host), 64);
        drop(domain);
        assert_eq!(governor.used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().allocations.is_empty());
    }

    #[test]
    fn pressure_reclaims_idle_only_and_keeps_escaped_payload_readable() {
        let manager = ProcessMemoryManager::new().unwrap();
        let governor = books(128);
        let domain = CpuBufferMemory::governed_with_policy(
            &manager,
            governor.clone(),
            HostPayloadCachePolicy::new(128),
        )
        .unwrap();
        let mut escaped = domain.owned_bytes(64, MemoryRole::Activation).unwrap();
        escaped.as_mut_slice().fill(7);
        drop(domain.owned_bytes(64, MemoryRole::Activation).unwrap());
        assert_eq!(governor.used(Tier::Host), 128);
        assert_eq!(
            governor
                .pressure_registry(Tier::Host)
                .expect("Host registry")
                .reclaim(128)
                .unwrap(),
            64
        );
        assert_eq!(domain.retained_bytes(), 0);
        assert_eq!(governor.used(Tier::Host), 64);
        assert_eq!(escaped.as_slice(), &[7; 64]);
        let replacement = domain.owned_bytes(64, MemoryRole::Activation).unwrap();
        assert_eq!(governor.used(Tier::Host), 128);
        drop(replacement);
        drop(domain);
        assert_eq!(escaped.as_slice(), &[7; 64]);
        std::thread::spawn(move || drop(escaped)).join().unwrap();
        assert_eq!(governor.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }

    #[test]
    fn payload_cache_rejects_foreign_and_borrowed_owners_unchanged() {
        use onnx_runtime_ep_api::BoundBufferOwnership;
        use onnx_runtime_memory_governor::HostPoolError;
        let manager = ProcessMemoryManager::new().unwrap();
        let governor = books(128);
        let domain = CpuBufferMemory::governed_with_policy(
            &manager,
            governor.clone(),
            HostPayloadCachePolicy::new(128),
        )
        .unwrap();
        let foreign = CpuBufferMemory::governed_with_policy(
            &manager,
            governor.clone(),
            HostPayloadCachePolicy::new(128),
        )
        .unwrap();
        let buffer = domain.allocate(64, 64, DeviceId::cpu()).unwrap();
        let Ok(BoundBufferOwnership::Managed(owner)) = buffer.into_bound_ownership() else {
            panic!("CPU allocation must have managed ownership")
        };
        let identity = owner.identity();
        let Err(HostPoolError::ForeignReturn { allocation: owner }) =
            foreign.0.cache.recycle_completed(owner)
        else {
            panic!("foreign holder must reject the original owner")
        };
        assert_eq!(owner.identity(), identity);
        let view = owner.view(0, 16).unwrap();
        let Err(HostPoolError::BorrowedReturn {
            views,
            allocation: owner,
        }) = domain.0.cache.recycle_completed(owner)
        else {
            panic!("outstanding view must prevent payload reuse")
        };
        assert_eq!(views, 1);
        assert_eq!(owner.identity(), identity);
        assert_eq!(domain.retained_bytes(), 0);
        assert_eq!(governor.used(Tier::Host), 64);
        drop(view);
        domain.0.cache.recycle_completed(owner).unwrap();
        assert_eq!(domain.trim_idle(u64::MAX).unwrap(), 64);
        assert_eq!(governor.used(Tier::Host), 0);
    }

    #[test]
    fn owned_weight_bytes_are_initialized_role_correct_and_keep_domain_until_release() {
        let manager = ProcessMemoryManager::new().unwrap();
        let governor = books(8);
        let domain = CpuBufferMemory::governed(&manager, governor.clone()).unwrap();
        assert!(domain.owned_bytes(usize::MAX, MemoryRole::Weights).is_err());
        assert_eq!(governor.used(Tier::Host), 0);
        let mut bytes = domain.owned_bytes(8, MemoryRole::Weights).unwrap();
        assert_eq!(bytes.as_slice(), &[0; 8]);
        bytes
            .as_mut_slice()
            .copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(domain.owned_bytes(1, MemoryRole::Weights).is_err());
        let snapshot = manager.snapshot().unwrap();
        assert_eq!(snapshot.allocations.len(), 1);
        assert_eq!(snapshot.allocations[0].role, MemoryRole::Weights);
        drop(domain);
        assert_eq!(bytes.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(governor.used(Tier::Host), 8);
        assert_eq!(manager.process_used(Tier::Host), 8);
        drop(bytes);
        assert_eq!(governor.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().allocations.is_empty());
    }

    #[test]
    fn ordinary_buffers_contend_across_real_providers_and_refund_after_release() {
        let manager = ProcessMemoryManager::new().unwrap();
        let governor = books(16);
        let domain = CpuBufferMemory::governed(&manager, governor.clone()).unwrap();
        let resources = CpuMemoryResources::default()
            .with_buffer_memory(domain.clone())
            .unwrap();
        // Ordinary capability is independent of the derived-weight predicate.
        assert!(!resources.has_governed_weights());
        assert!(resources.buffer_memory().is_some());
        let first = CpuExecutionProvider::initialized_with_resources(resources.clone()).unwrap();
        let second = CpuExecutionProvider::initialized_with_resources(resources).unwrap();
        let mut live = first.allocate(12, 64).unwrap();
        first.copy_from_host(&[7; 12], &mut live).unwrap();
        let error = second.allocate(8, 64).unwrap_err();
        assert!(error.to_string().contains("ordinary Host"), "{error}");
        assert_eq!(governor.used(Tier::Host), 12);
        assert_eq!(manager.process_used(Tier::Host), 12);
        let mut bytes = [0; 12];
        first.copy_to_host(&live, &mut bytes).unwrap();
        assert_eq!(bytes, [7; 12]);
        first.deallocate(live).unwrap();
        let retried = second.allocate(16, 64).unwrap();
        second.deallocate(retried).unwrap();
        assert_eq!(
            governor.used(Tier::Host),
            16,
            "completed idle backing remains funded"
        );
        assert_eq!(domain.trim_idle(u64::MAX).unwrap(), 16);
        assert_eq!(governor.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().allocations.is_empty());
    }
    #[test]
    fn empty_buffer_charges_one_physical_byte_and_invalid_alignment_never_publishes() {
        let manager = ProcessMemoryManager::new().unwrap();
        let governor = books(1);
        let domain = CpuBufferMemory::governed(&manager, governor.clone()).unwrap();
        let provider = CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(domain.clone())
                .unwrap(),
        )
        .unwrap();
        assert!(provider.allocate(0, 3).is_err());
        assert_eq!(governor.used(Tier::Host), 0);
        let zero = provider.allocate(0, 64).unwrap();
        assert_eq!(zero.len(), 1);
        assert_eq!(governor.used(Tier::Host), 1);
        assert_eq!(manager.process_used(Tier::Host), 1);
        assert!(provider.allocate(0, 64).is_err());
        provider.deallocate(zero).unwrap();
        assert_eq!(
            governor.used(Tier::Host),
            1,
            "idle backing keeps its original physical byte charged"
        );
        assert_eq!(domain.trim_idle(u64::MAX).unwrap(), 1);
        assert_eq!(governor.used(Tier::Host), 0);
    }
    #[test]
    fn default_managed_policy_reuses_small_output_admission_and_pressure_releases_idle_only() {
        let bytes = 32 * 1024;
        let manager = ProcessMemoryManager::new().unwrap();
        let governor = books((bytes * 4) as u64);
        let domain = CpuBufferMemory::governed(&manager, governor.clone()).unwrap();
        let provider = CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(domain.clone())
                .unwrap(),
        )
        .unwrap();
        let first = provider.allocate(bytes, 64).unwrap();
        let identity = first.managed_owner().unwrap().identity();
        provider.deallocate(first).unwrap();
        assert_eq!(
            domain.retained_bytes(),
            bytes as u64,
            "managed output retention must not inherit the large-malloc floor"
        );
        for _ in 0..16 {
            let output = provider.allocate(bytes, 64).unwrap();
            assert_eq!(output.managed_owner().unwrap().identity(), identity);
            assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
            provider.deallocate(output).unwrap();
            assert_eq!(governor.used(Tier::Host), bytes as u64);
        }
        let idle = provider.allocate(bytes, 64).unwrap();
        let mut active = provider.allocate(bytes, 64).unwrap();
        assert_ne!(
            idle.as_ptr(),
            active.as_ptr(),
            "a live output is never recycled"
        );
        provider
            .copy_from_host(&vec![7; bytes], &mut active)
            .unwrap();
        provider.deallocate(idle).unwrap();
        assert_eq!(
            governor
                .pressure_registry(Tier::Host)
                .unwrap()
                .reclaim((bytes * 2) as u64)
                .unwrap(),
            bytes as u64
        );
        let mut actual = vec![0; bytes];
        provider.copy_to_host(&active, &mut actual).unwrap();
        assert!(actual.iter().all(|&value| value == 7));
        assert_eq!(governor.used(Tier::Host), bytes as u64);
        provider.deallocate(active).unwrap();
        assert_eq!(domain.trim_idle(u64::MAX).unwrap(), bytes as u64);
        assert_eq!(governor.used(Tier::Host), 0);
        let cold = provider.allocate(bytes, 64).unwrap();
        assert_ne!(
            cold.managed_owner().unwrap().identity(),
            identity,
            "confirmed physical release ends the original admission"
        );
        provider.deallocate(cold).unwrap();
        domain.trim_idle(u64::MAX).unwrap();
        assert_eq!(manager.process_used(Tier::Host), 0);
    }

    #[test]
    fn managed_idle_owner_limit_bounds_small_allocation_metadata() {
        let manager = ProcessMemoryManager::new().unwrap();
        let governor = books(1024);
        let domain = CpuBufferMemory::governed_with_policy(
            &manager,
            governor.clone(),
            HostPayloadCachePolicy::new(1024).with_max_idle_allocations(2),
        )
        .unwrap();
        let mut live = (0..3)
            .map(|_| domain.owned_bytes(4, MemoryRole::Activation).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(governor.used(Tier::Host), 12);
        live.clear();
        assert_eq!(
            domain.retained_bytes(),
            8,
            "owner cap applies before retaining another tiny block"
        );
        assert_eq!(manager.snapshot().unwrap().allocations.len(), 2);
        // Taking and returning an existing slot must update the owner count.
        let reused = domain.owned_bytes(4, MemoryRole::Activation).unwrap();
        drop(reused);
        assert_eq!(domain.retained_bytes(), 8);
        assert_eq!(manager.snapshot().unwrap().allocations.len(), 2);
        assert_eq!(domain.trim_idle(u64::MAX).unwrap(), 8);
        assert_eq!(governor.used(Tier::Host), 0);
        let next = domain.owned_bytes(4, MemoryRole::Activation).unwrap();
        drop(next);
        assert_eq!(
            domain.retained_bytes(),
            4,
            "trim must return the owner-count capacity too"
        );
        drop(domain);
        assert_eq!(governor.used(Tier::Host), 0);
    }

    #[test]
    fn managed_owner_count_stays_exact_across_layout_bucket_replacement_and_pressure() {
        let manager = ProcessMemoryManager::new().unwrap();
        let governor = books(128);
        let domain = CpuBufferMemory::governed_with_policy(
            &manager,
            governor.clone(),
            HostPayloadCachePolicy::new(128).with_max_idle_allocations(2),
        )
        .unwrap();
        let layouts = [4, 8, 12];
        for round in 0..9 {
            let a = layouts[round % 3];
            let b = layouts[(round + 1) % 3];
            let c = layouts[(round + 2) % 3];
            let first = domain.owned_bytes(a, MemoryRole::Activation).unwrap();
            let second = domain.owned_bytes(b, MemoryRole::Activation).unwrap();
            drop(first);
            drop(second);
            let third = domain.owned_bytes(c, MemoryRole::Activation).unwrap();
            let active = domain.owned_bytes(a, MemoryRole::Activation).unwrap();
            // Returning a new layout reuses the empty historical bucket for a.
            drop(third);
            drop(active); // cap=2 refuses this third idle owner without drift.
            assert_eq!(domain.retained_bytes(), (b + c) as u64);
            assert_eq!(manager.snapshot().unwrap().allocations.len(), 2);
            let freed = governor
                .pressure_registry(Tier::Host)
                .unwrap()
                .reclaim(1)
                .unwrap();
            assert!(freed > 0);
            assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
            assert_eq!(domain.retained_bytes(), (b + c) as u64 - freed);
            domain.trim_idle(u64::MAX).unwrap();
            assert!(manager.snapshot().unwrap().allocations.is_empty());
            assert_eq!(governor.used(Tier::Host), 0);
        }
    }

    #[test]
    fn zero_idle_owner_limit_disables_managed_retention() {
        let manager = ProcessMemoryManager::new().unwrap();
        let governor = books(64);
        let domain = CpuBufferMemory::governed_with_policy(
            &manager,
            governor.clone(),
            HostPayloadCachePolicy::new(64).with_max_idle_allocations(0),
        )
        .unwrap();
        drop(domain.owned_bytes(4, MemoryRole::Activation).unwrap());
        assert_eq!(domain.retained_bytes(), 0);
        assert_eq!(governor.used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().allocations.is_empty());
    }

    #[test]
    fn required_backing_release_bypasses_reuse_without_trimming_unrelated_idle() {
        let manager = ProcessMemoryManager::new().unwrap();
        let governor = books(1024);
        let domain = CpuBufferMemory::governed(&manager, governor.clone()).unwrap();
        let pool = HostWorkspacePool::governed(&manager, governor.clone()).unwrap();
        let provider = CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(domain.clone())
                .unwrap()
                .with_workspace_pool(pool)
                .unwrap(),
        )
        .unwrap();
        let idle = provider.allocate(16, 64).unwrap();
        let identity = idle.managed_owner().unwrap().identity();
        let mut failed = provider.allocate(32, 64).unwrap();
        provider.deallocate(idle).unwrap();
        assert_eq!(domain.retained_bytes(), 16);
        failed.require_backing_release();
        provider.deallocate(failed).unwrap();
        assert_eq!(
            domain.retained_bytes(),
            16,
            "rollback must not trim another owner"
        );
        assert_eq!(governor.used(Tier::Host), 16);
        assert_eq!(manager.process_used(Tier::Host), 16);
        let mut failed_workspace = provider
            .allocate_workspace(
                onnx_runtime_ep_api::CapacityRange::exact(32),
                64,
                MemoryRole::Workspace { step_scoped: true },
            )
            .unwrap();
        failed_workspace.buffer_mut().require_backing_release();
        let workspace_identity = failed_workspace.managed_owner().unwrap().identity();
        let mut current = Some(failed_workspace);
        let error = provider
            .synchronous_host_workspace()
            .unwrap()
            .try_upgrade(
                &mut current,
                64,
                64,
                MemoryRole::Workspace { step_scoped: true },
            )
            .unwrap_err();
        assert!(error.to_string().contains("marked for backing release"));
        let failed_workspace = current.take().unwrap();
        assert!(failed_workspace.buffer().requires_backing_release());
        assert_eq!(
            failed_workspace.managed_owner().unwrap().identity(),
            workspace_identity
        );
        assert_eq!(
            governor.used(Tier::Host),
            48,
            "refused upgrade preserves both original owners"
        );
        provider.deallocate_workspace(failed_workspace).unwrap();
        assert_eq!(
            governor.used(Tier::Host),
            16,
            "workspace retirement must honor the same original owner intent"
        );
        assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
        let reused = provider.allocate(16, 64).unwrap();
        assert_eq!(reused.managed_owner().unwrap().identity(), identity);
        provider.deallocate(reused).unwrap();
        assert_eq!(domain.trim_idle(u64::MAX).unwrap(), 16);
        assert_eq!(governor.used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().allocations.is_empty());
    }

    #[test]
    fn attachment_orders_require_exact_authority_and_process_manager() {
        let manager = ProcessMemoryManager::new().unwrap();
        let other_manager = ProcessMemoryManager::new().unwrap();
        let governor = books(1024);
        let other_governor = books(1024); // Same limit is not the same authority.
        let domain = CpuBufferMemory::governed(&manager, governor.clone()).unwrap();
        let shared_pool = HostWorkspacePool::governed(&manager, governor.clone()).unwrap();
        let foreign_pool = HostWorkspacePool::governed(&other_manager, governor.clone()).unwrap();
        let wrong_pool = HostWorkspacePool::governed(&manager, other_governor.clone()).unwrap();
        for pool in [foreign_pool, wrong_pool] {
            assert!(
                CpuMemoryResources::default()
                    .with_buffer_memory(domain.clone())
                    .unwrap()
                    .with_workspace_pool(pool.clone())
                    .is_err()
            );
            assert!(
                CpuMemoryResources::default()
                    .with_workspace_pool(pool)
                    .unwrap()
                    .with_buffer_memory(domain.clone())
                    .is_err()
            );
        }
        CpuMemoryResources::default()
            .with_buffer_memory(domain.clone())
            .unwrap()
            .with_workspace_pool(shared_pool.clone())
            .unwrap();
        CpuMemoryResources::default()
            .with_workspace_pool(shared_pool)
            .unwrap()
            .with_buffer_memory(domain.clone())
            .unwrap();
        let weights =
            DerivedWeightMemory::governed(other_governor.as_ref(), HolderId::new(71)).unwrap();
        assert!(
            CpuMemoryResources::new(weights, CpuWeightCacheLimits::default())
                .unwrap()
                .with_buffer_memory(domain)
                .is_err()
        );
    }
}
