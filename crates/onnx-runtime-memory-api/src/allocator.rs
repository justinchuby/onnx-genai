//! Primitive memory types and the ordinary allocator contract.
//!
//! [`DeviceAllocator`] deliberately covers only device identity plus ordinary
//! allocation and terminal release. Lazy virtual backing and shared physical
//! mappings are independent optional capabilities in [`crate::capability`].

use std::any::Any;
use std::fmt::Debug;
use std::ptr::NonNull;

use crate::capability::{SharedMapping, VirtualBacking};
use crate::deferred::AllocationReleaseOutcome;
use crate::{MemoryError, Tier};

#[derive(Clone, Copy, Debug)]
pub struct AllocationCommitRange {
    pub ptr: NonNull<u8>,
    pub allocation_bytes: usize,
    pub align: usize,
    pub offset: usize,
    pub bytes: usize,
}

#[derive(Debug)]
pub struct MappedAllocation<T> {
    pub allocation: T,
    /// Newly created physical ownership. This is independent of mapping:
    /// retained-pool/shared handles may map bytes while adding zero ownership.
    pub additional_owned_bytes: u64,
    pub newly_mapped_bytes: u64,
}

/// Which physical device memory comes from.
///
/// A [`Tier`] says how far away memory is; this says which device within that
/// tier. Two CUDA devices are the same tier and different allocators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceKey {
    pub tier: Tier,
    pub index: u32,
}

impl DeviceKey {
    pub const HOST: Self = Self {
        tier: Tier::Host,
        index: 0,
    };

    pub const fn device(index: u32) -> Self {
        Self {
            tier: Tier::Device,
            index,
        }
    }
}

/// A pinned, read-only shared prefix whose physical bytes are owned once and
/// may be mapped into multiple allocations.
pub trait SharedDevicePrefix: Send + Sync + Debug {
    fn device_ptr(&self) -> u64;
    fn committed_physical_bytes(&self) -> u64;
    fn mapped_bytes(&self) -> usize;
    fn requested_bytes(&self) -> usize;

    /// Concrete-prefix recovery for the mapping implementation that created
    /// this opaque handle.
    ///
    /// This is not an allocator/capability identity proof. Capability coherence
    /// is the trusted contract documented on [`DeviceAllocator`].
    fn as_any(&self) -> &dyn Any;
}

/// The accounting outcome of mapping a [`SharedDevicePrefix`] into one
/// allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SharedPrefixCommitInfo {
    /// Newly owned physical bytes. A valid additional shared mapping reports
    /// zero because the prefix was charged once when created.
    pub additional_owned_bytes: u64,
    /// Newly mapped bytes on the mapped-attribution axis.
    pub newly_mapped_bytes: u64,
    pub granules: usize,
}

/// Somewhere ordinary memory comes from.
///
/// An eager allocator implements only these three required methods. It does
/// not implement degenerate commit/decommit or sharing methods.
///
/// # Safety and coherence contract
///
/// This raw-pointer boundary is trusted. Implementations must return unique,
/// suitably aligned live allocations and must release only their own
/// allocations. A capability returned by [`as_virtual_backing`](Self::as_virtual_backing)
/// or [`as_shared_mapping`](Self::as_shared_mapping) must operate on the same
/// selected mechanism and [`DeviceKey`] as this allocator, and that answer must
/// remain stable for the allocator's lifetime. Transparent wrappers may
/// forward all three interfaces to one coherent inner mechanism.
///
/// Rust does not structurally prove that a hostile wrapper delegates its
/// ordinary allocation, optional capabilities, and release to one inner
/// object. Runtime identity heuristics are not a security boundary here.
/// In-tree unsafe implementations are responsible for satisfying this contract
/// and are tested as coherent units.
///
/// Whole-allocation terminal release always comes back through this trait,
/// including allocations reserved through [`VirtualBacking`]. Optional
/// capability traits never take ownership of terminal release.
pub trait DeviceAllocator: Send + Sync + Debug {
    /// Take `bytes` aligned to `align`.
    fn allocate(&self, bytes: usize, align: usize) -> Result<NonNull<u8>, MemoryError>;

    /// Give back a whole allocation and report its actual terminal state.
    ///
    /// Complete means the allocation was freed or pooled; zero unmapped bytes
    /// is a valid complete result. Failed means nothing was mutated. Any
    /// partial teardown must report Quarantined with actual unmapped bytes and
    /// residual ownership. Callers must retain ownership/funding until the
    /// returned outcome proves release; never interpret a byte count as success.
    ///
    /// # Safety
    ///
    /// `ptr` must identify one live allocation from this coherent mechanism
    /// with exactly this `bytes` and `align`, and must not be released twice.
    unsafe fn release(
        &self,
        ptr: NonNull<u8>,
        bytes: usize,
        align: usize,
    ) -> AllocationReleaseOutcome;

    /// Release backing without retaining this allocation in an idle pool.
    /// Absence fails without mutation; a pooled `release` result cannot prove
    /// this stronger boundary. Callers preserve ownership on noncompletion.
    ///
    /// # Safety
    /// Same exact-owner/layout and single-release requirements as `release`.
    unsafe fn release_backing(
        &self,
        _ptr: NonNull<u8>,
        bytes: usize,
        align: usize,
    ) -> AllocationReleaseOutcome {
        AllocationReleaseOutcome::failed(format!(
            "allocator {:?} on {:?} cannot release {bytes} bytes aligned to {align} without idle retention; implement release_backing with truthful physical settlement before using constructor rollback",
            self,
            self.device()
        ))
    }

    fn device(&self) -> DeviceKey;

    /// Whether this allocator maps physical memory lazily **and** charges a
    /// governor as each physical commitment is made.
    ///
    /// This is an accounting promise, not capability discovery. An allocator
    /// may expose [`VirtualBacking`] while returning `false` here when its
    /// commit operations are not integrated with a governor. Consumers that
    /// skip an eager full-footprint reservation rely on both halves of this
    /// contract, so `false` is the safe default.
    fn commits_on_demand(&self) -> bool {
        false
    }

    /// Discover lazy reserve/commit/decommit support from this selected
    /// allocator reference.
    fn as_virtual_backing(&self) -> Option<&dyn VirtualBacking> {
        None
    }

    /// Discover shared physical mapping support independently from virtual
    /// backing support.
    fn as_shared_mapping(&self) -> Option<&dyn SharedMapping> {
        None
    }
}

/// Host memory from the global allocator.
///
/// This is intentionally eager-only: it implements no optional capability.
#[derive(Debug, Default, Clone, Copy)]
pub struct HostAllocator;

impl DeviceAllocator for HostAllocator {
    fn allocate(&self, bytes: usize, align: usize) -> Result<NonNull<u8>, MemoryError> {
        let layout = std::alloc::Layout::from_size_align(bytes.max(1), align).map_err(|_| {
            MemoryError::InvalidRequest {
                tier: Tier::Host.name(),
                requested: bytes as u64,
                reason: "the requested size and alignment are not a valid layout; the alignment \
                         must be a power of two and the rounded size must not overflow",
            }
        })?;
        // SAFETY: `layout` has a non-zero size and valid power-of-two alignment.
        let ptr = unsafe { std::alloc::alloc(layout) };
        NonNull::new(ptr).ok_or_else(|| MemoryError::BackingAllocationRefused {
            tier: Tier::Host.name(),
            requested: bytes as u64,
            reason: String::from(
                "the system allocator refused bytes the governor had granted; the process is \
                 out of address space or the host is out of memory",
            ),
        })
    }

    unsafe fn release(
        &self,
        ptr: NonNull<u8>,
        bytes: usize,
        align: usize,
    ) -> crate::AllocationReleaseOutcome {
        let Ok(layout) = std::alloc::Layout::from_size_align(bytes.max(1), align) else {
            return crate::AllocationReleaseOutcome::failed(
                "release layout is invalid; use the original allocation layout",
            );
        };
        // SAFETY: delegated to this method's contract.
        unsafe { std::alloc::dealloc(ptr.as_ptr(), layout) };

        crate::AllocationReleaseOutcome::complete(crate::ReleaseAccounting::eager(bytes as u64))
    }

    unsafe fn release_backing(
        &self,
        ptr: NonNull<u8>,
        bytes: usize,
        align: usize,
    ) -> AllocationReleaseOutcome {
        // SAFETY: same exact allocation/layout contract; HostAllocator never pools.
        unsafe { self.release(ptr, bytes, align) }
    }

    fn device(&self) -> DeviceKey {
        DeviceKey::HOST
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct EagerOnly;

    impl DeviceAllocator for EagerOnly {
        fn allocate(&self, bytes: usize, align: usize) -> Result<NonNull<u8>, MemoryError> {
            HostAllocator.allocate(bytes, align)
        }

        unsafe fn release(
            &self,
            ptr: NonNull<u8>,
            bytes: usize,
            align: usize,
        ) -> crate::AllocationReleaseOutcome {
            // SAFETY: forwarded unchanged from this method's contract.
            unsafe { HostAllocator.release(ptr, bytes, align) }
        }

        fn device(&self) -> DeviceKey {
            DeviceKey::HOST
        }
    }

    #[test]
    fn unsupported_backing_release_preserves_the_exact_live_allocation() {
        let allocator: &dyn DeviceAllocator = &EagerOnly;
        let ptr = allocator.allocate(64, 16).unwrap();
        // SAFETY: uniquely owned Host allocation with the exact original layout.
        unsafe {
            ptr.as_ptr().write_bytes(23, 64);
            let outcome = allocator.release_backing(ptr, 64, 16);
            assert!(!outcome.is_complete());
            assert!(format!("{outcome:?}").contains("cannot release 64 bytes aligned to 16"));
            assert_eq!(std::slice::from_raw_parts(ptr.as_ptr(), 64), &[23; 64]);
            // The refused operation did not consume or mutate ownership.
            assert!(allocator.release(ptr, 64, 16).is_complete());
        }
        let ptr = HostAllocator.allocate(64, 16).unwrap();
        // SAFETY: fresh exact allocation; explicit Host backing release is supported.
        unsafe {
            assert!(HostAllocator.release_backing(ptr, 64, 16).is_complete());
        }
    }

    #[test]
    fn eager_allocator_requires_only_the_ordinary_contract() {
        let allocator: &dyn DeviceAllocator = &EagerOnly;
        assert!(!allocator.commits_on_demand());
        assert!(allocator.as_virtual_backing().is_none());
        assert!(allocator.as_shared_mapping().is_none());
        let ptr = allocator.allocate(64, 16).expect("ordinary allocation");
        // SAFETY: exact live allocation returned above.
        unsafe { assert!((allocator.release(ptr, 64, 16)).is_complete()) };
    }

    #[test]
    fn host_allocations_are_aligned_as_requested() {
        for (bytes, align) in [(1usize, 64usize), (100, 64), (4096, 256), (7, 8)] {
            let ptr = HostAllocator.allocate(bytes, align).expect("granted");
            assert_eq!(ptr.as_ptr() as usize % align, 0);
            // SAFETY: exact live allocation returned above.
            unsafe { assert!((HostAllocator.release(ptr, bytes, align)).is_complete()) };
        }
    }

    #[test]
    fn zero_byte_allocation_is_non_null() {
        let ptr = HostAllocator.allocate(0, 64).expect("zero bytes is valid");
        // SAFETY: exact live allocation returned above.
        unsafe { assert!((HostAllocator.release(ptr, 0, 64)).is_complete()) };
    }

    #[test]
    fn invalid_alignment_is_refused_with_a_reason() {
        let error = HostAllocator
            .allocate(64, 3)
            .expect_err("alignment must be a power of two");
        assert!(error.to_string().contains("power of two"), "{error}");
    }

    #[test]
    fn live_host_allocations_are_distinct_and_writable() {
        let first = HostAllocator.allocate(256, 64).expect("first");
        let second = HostAllocator.allocate(256, 64).expect("second");
        unsafe {
            std::ptr::write_bytes(first.as_ptr(), 0x11, 256);
            std::ptr::write_bytes(second.as_ptr(), 0x22, 256);
            for offset in 0..256 {
                assert_eq!(*first.as_ptr().add(offset), 0x11);
                assert_eq!(*second.as_ptr().add(offset), 0x22);
            }
            assert!((HostAllocator.release(first, 256, 64)).is_complete());
            assert!((HostAllocator.release(second, 256, 64)).is_complete());
        }
    }

    #[test]
    fn device_keys_distinguish_host_and_accelerators() {
        assert_eq!(HostAllocator.device(), DeviceKey::HOST);
        assert_ne!(DeviceKey::device(0), DeviceKey::device(1));
        assert_eq!(DeviceKey::device(1).tier, Tier::Device);
    }
}
