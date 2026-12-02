//! Exact-layout activation reuse. Owners remain live in the original manager;
//! cache hits transfer the same Box without a grant, release, or wrapper allocation.
use crate::host_idle::{HostIdleOwners, IdlePressure, release_host_owner};
use crate::{
    HostPoolError, ManagedAllocation, MemoryAuthorityId, MemoryContextScope, ProcessMemoryManager,
    RegisteredMemoryAuthority, RegisteredMemoryHolder, ScopedMemoryBinding,
};
use onnx_runtime_memory_api::{BindingIdentity, MemoryRole, Tier};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
};

/// Reuse completed managed payload owners, including small allocations whose
/// system malloc would already recycle storage. Retaining the original grant
/// and registry owner avoids a fresh admission on the next matching request.
/// Byte and owner-count limits bound both payload and idle metadata retention.
#[derive(Clone, Copy, Debug)]
pub struct HostPayloadCachePolicy {
    budget_bytes: usize,
    max_idle_allocations: usize,
}
impl Default for HostPayloadCachePolicy {
    fn default() -> Self {
        Self::new(crate::default_budget_bytes())
    }
}
impl HostPayloadCachePolicy {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            max_idle_allocations: 1024,
        }
    }
    pub fn with_max_idle_allocations(mut self, max_idle_allocations: usize) -> Self {
        self.max_idle_allocations = max_idle_allocations;
        self
    }
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }
    pub fn max_idle_allocations(&self) -> usize {
        self.max_idle_allocations
    }
    fn eligible(&self, bytes: usize, alignment: usize) -> bool {
        bytes > 0
            && bytes <= self.budget_bytes
            && self.max_idle_allocations > 0
            && alignment.is_power_of_two()
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct LayoutKey {
    bytes: usize,
    alignment: usize,
}
#[derive(Debug, Default)]
struct Entries {
    layouts: HashMap<LayoutKey, VecDeque<Box<ManagedAllocation>>>,
    bytes: u64,
    allocations: usize,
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
        entries.allocations -= 1;
        Some(owner)
    }
    fn retain(
        &self,
        owner: Box<ManagedAllocation>,
        policy: HostPayloadCachePolicy,
    ) -> Result<(), Box<ManagedAllocation>> {
        let mut entries = self.0.lock().unwrap_or_else(|p| p.into_inner());
        let Some(next) = entries.bytes.checked_add(owner.len() as u64).filter(|&n| {
            n <= policy.budget_bytes() as u64 && entries.allocations < policy.max_idle_allocations()
        }) else {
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
        entries.allocations += 1;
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
        entries.allocations -= 1;
        Some(owner)
    }
}
struct PayloadCacheInner {
    manager: ProcessMemoryManager,
    binding: BindingIdentity,
    scope: MemoryContextScope,
    holder: RegisteredMemoryHolder,
    authority: RegisteredMemoryAuthority,
    policy: HostPayloadCachePolicy,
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
        policy: HostPayloadCachePolicy,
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
        let owner = match self.0.idle.retain(owner, self.0.policy) {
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
