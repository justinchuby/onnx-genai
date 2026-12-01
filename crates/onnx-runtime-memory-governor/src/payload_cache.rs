//! Exact-layout activation reuse. Owners remain live in the original manager;
//! cache hits transfer the same Box without a grant, release, or wrapper allocation.
use crate::host_idle::{HostIdleOwners, IdlePressure, release_host_owner};
use crate::{
    HostPoolError, HostRetentionPolicy, ManagedAllocation, MemoryAuthorityId, MemoryContextScope,
    ProcessMemoryManager, RegisteredMemoryAuthority, RegisteredMemoryHolder, ScopedMemoryBinding,
};
use onnx_runtime_memory_api::{BindingIdentity, MemoryRole, Tier};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct LayoutKey {
    bytes: usize,
    alignment: usize,
}
#[derive(Debug, Default)]
struct Entries {
    layouts: HashMap<LayoutKey, VecDeque<Box<ManagedAllocation>>>,
    bytes: u64,
}
#[derive(Debug, Default)]
struct PayloadIdle(Mutex<Entries>);
impl PayloadIdle {
    fn take(&self, key: LayoutKey) -> Option<Box<ManagedAllocation>> {
        let mut entries = self.0.lock().unwrap_or_else(|p| p.into_inner());
        let owners = entries.layouts.get_mut(&key)?;
        let owner = owners.pop_back()?;
        // Keep the empty bucket capacity for the warm return of this layout.
        entries.bytes -= owner.len() as u64;
        Some(owner)
    }
    fn retain(
        &self,
        owner: Box<ManagedAllocation>,
        limit: u64,
    ) -> Result<(), Box<ManagedAllocation>> {
        let mut entries = self.0.lock().unwrap_or_else(|p| p.into_inner());
        let Some(next) = entries
            .bytes
            .checked_add(owner.len() as u64)
            .filter(|&n| n <= limit)
        else {
            return Err(owner);
        };
        let key = LayoutKey {
            bytes: owner.len(),
            alignment: owner.alignment(),
        };
        if let Some(owners) = entries.layouts.get_mut(&key) {
            owners.push_back(owner);
        } else {
            // Reuse an empty historical bucket instead of accumulating keys
            // forever. This scan happens only for a new physical layout.
            let empty = entries
                .layouts
                .iter()
                .find(|(_, owners)| owners.is_empty())
                .map(|(&key, _)| key);
            let mut owners = empty
                .and_then(|key| entries.layouts.remove(&key))
                .unwrap_or_default();
            owners.push_back(owner);
            entries.layouts.insert(key, owners);
        }
        entries.bytes = next;
        Ok(())
    }
}
impl HostIdleOwners for PayloadIdle {
    fn take_for_release(&self) -> Option<Box<ManagedAllocation>> {
        let mut entries = self.0.lock().unwrap_or_else(|p| p.into_inner());
        let key = *entries
            .layouts
            .iter()
            .find(|(_, owners)| !owners.is_empty())?
            .0;
        let owners = entries
            .layouts
            .get_mut(&key)
            .expect("key came from this locked map");
        let owner = owners.pop_back().expect("empty layout buckets are removed");
        if owners.is_empty() {
            entries.layouts.remove(&key);
        }
        entries.bytes -= owner.len() as u64;
        Some(owner)
    }
}
struct PayloadCacheInner {
    manager: ProcessMemoryManager,
    binding: BindingIdentity,
    scope: MemoryContextScope,
    holder: RegisteredMemoryHolder,
    authority: RegisteredMemoryAuthority,
    policy: HostRetentionPolicy,
    idle: Arc<PayloadIdle>,
    _pressure: Arc<IdlePressure>,
}
impl Drop for PayloadCacheInner {
    fn drop(&mut self) {
        if let Err(error) = self.idle.release(u64::MAX) {
            eprintln!("Host activation cache shutdown: {error}");
        }
        // Live/quarantined allocations keep their holder visible to settlement.
        let _ = self.manager.unregister_holder(&self.holder);
    }
}
/// A retained collection of completed activation owners, not another budget.
/// Exact physical size and alignment preserve the allocator's original layout.
/// Other resource roles bypass retention. Only idle owners may be reclaimed.
#[derive(Clone)]
pub struct HostPayloadCache(Arc<PayloadCacheInner>);
impl HostPayloadCache {
    /// The binding must report physical release truthfully: it must not move
    /// released backing into a lower, uncharged cache. Use uncached Host
    /// backing so this collection retains the sole funded idle owner.
    pub fn new(
        manager: &ProcessMemoryManager,
        authority: &RegisteredMemoryAuthority,
        binding: &ScopedMemoryBinding,
        policy: HostRetentionPolicy,
    ) -> Result<Self, HostPoolError> {
        if authority.device().tier != Tier::Host
            || binding.identity().device().tier != Tier::Host
            || binding.authority() != authority.identity()
        {
            return Err(HostPoolError::DomainMismatch {
                authority: authority.identity(),
                binding_authority: binding.authority(),
                authority_device: authority.device(),
                binding_device: binding.identity().device(),
            });
        }
        let idle = Arc::new(PayloadIdle::default());
        let reclaimer: Arc<dyn HostIdleOwners> = idle.clone();
        let pressure = Arc::new(IdlePressure::new(Arc::downgrade(&reclaimer)));
        let holder = manager.register_holder(
            authority,
            "ordinary Host activation reuse",
            Some(pressure.clone()),
        )?;
        Ok(Self(Arc::new(PayloadCacheInner {
            manager: manager.clone(),
            binding: binding.identity(),
            scope: binding.context_scope(),
            holder,
            authority: authority.clone(),
            policy,
            idle,
            _pressure: pressure,
        })))
    }
    pub fn holder(&self) -> &RegisteredMemoryHolder {
        &self.0.holder
    }
    pub fn authority_id(&self) -> Option<MemoryAuthorityId> {
        self.0.authority.memory_authority_id()
    }
    pub fn owns(&self, owner: &ManagedAllocation) -> bool {
        owner.identity().binding() == self.0.binding
            && owner.holder_and_role().0 == self.0.holder.id()
    }
    pub fn take_exact(
        &self,
        bytes: usize,
        alignment: usize,
        role: MemoryRole,
    ) -> Result<Option<Box<ManagedAllocation>>, HostPoolError> {
        if role != MemoryRole::Activation || !self.0.policy.eligible(bytes, alignment) {
            return Ok(None);
        }
        let _operation = self.0.scope.enter()?;
        let owner = self.0.idle.take(LayoutKey { bytes, alignment });
        #[cfg(debug_assertions)]
        if let Some(owner) = &owner {
            // SAFETY: unique completed Host owner removed from idle storage;
            // no outstanding views were admitted. Preserve the raw cache's
            // debug poison so recycling cannot conceal partial output writes.
            unsafe {
                std::ptr::write_bytes(owner.owner_ref().as_ptr().as_ptr(), 0xA5, owner.len());
            }
        }
        Ok(owner)
    }
    /// Completion is a caller proof: no pending device work may use this owner.
    /// Views/aliases block reuse; errors retain the original allocation.
    pub fn recycle_completed(&self, owner: Box<ManagedAllocation>) -> Result<(), HostPoolError> {
        if !self.owns(&owner) {
            return Err(HostPoolError::ForeignReturn { allocation: owner });
        }
        let role = owner.holder_and_role().1;
        if role != MemoryRole::Activation || !self.0.policy.eligible(owner.len(), owner.alignment())
        {
            return release_host_owner(owner).map(|_| ());
        }
        let views = owner.owner_ref().outstanding_views();
        if views != 0 {
            return Err(HostPoolError::BorrowedReturn {
                views,
                allocation: owner,
            });
        }
        let owner = match self
            .0
            .idle
            .retain(owner, self.0.policy.budget_bytes() as u64)
        {
            Ok(()) => return Ok(()),
            Err(owner) => owner,
        };
        release_host_owner(owner).map(|_| ())
    }
    pub fn trim_idle(&self, want: u64) -> Result<u64, HostPoolError> {
        self.0.idle.release(want)
    }
    pub fn retained_bytes(&self) -> u64 {
        self.0
            .idle
            .0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .bytes
    }
}
