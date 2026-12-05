//! Device pointers are opaque to the Host allocator callback. These are
//! protocol tests, not simulated GPU arithmetic or a GPU allocator benchmark.
use super::*;
use crate::value::OrtValueExt as _;
use onnx_runtime_memory_api::{DeviceKey, MemoryError, ReleaseAccounting};
use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor};
use std::{collections::HashSet, ptr::NonNull};

static NEXT_DEVICE_ADDRESS: AtomicUsize = AtomicUsize::new(0x100_0000);
#[derive(Debug)]
struct OpaqueDevice {
    mode: usize,
    live: Mutex<HashSet<usize>>,
    releases: AtomicUsize,
}
impl DeviceAllocator for OpaqueDevice {
    fn allocate(&self, _bytes: usize, align: usize) -> Result<NonNull<u8>, MemoryError> {
        let address = NEXT_DEVICE_ADDRESS.fetch_add(0x1_0000, Ordering::Relaxed);
        assert_eq!(address % align, 0);
        self.live.lock().unwrap().insert(address);
        assert_ne!(
            self.mode, 4,
            "injected allocation panic after acquiring ownership"
        );
        // This address has no Host allocation behind it. Any attempt to put
        // a lease header there is invalid and fails this test (also in Miri).
        Ok(NonNull::new(std::ptr::without_provenance_mut(address)).unwrap())
    }
    unsafe fn release(
        &self,
        ptr: NonNull<u8>,
        bytes: usize,
        align: usize,
    ) -> AllocationReleaseOutcome {
        assert_eq!(align, ALLOCATION_ALIGNMENT);
        self.releases.fetch_add(1, Ordering::Relaxed);
        match self.mode {
            0 => {
                assert!(self.live.lock().unwrap().remove(&(ptr.as_ptr() as usize)));
                AllocationReleaseOutcome::complete(ReleaseAccounting::eager(bytes as u64))
            }
            1 => AllocationReleaseOutcome::failed("injected unchanged device release failure"),
            2 => AllocationReleaseOutcome::quarantined(
                ReleaseAccounting::new(bytes as u64, bytes as u64 / 2),
                onnx_runtime_memory_api::ResidualOwnership {
                    state: onnx_runtime_memory_api::AllocationReleaseState::PartiallyUnmapped,
                    reason: onnx_runtime_memory_api::QuarantineReason::PartialRelease,
                    retained_bytes: bytes as u64 / 2,
                    address: ptr.as_ptr() as usize,
                    align,
                },
            ),
            3 => panic!("injected release panic; mutation status unknown"),
            _ => unreachable!(),
        }
    }
    fn device(&self) -> DeviceKey {
        DeviceKey::device(0)
    }
}

#[test]
fn device_callbacks_never_read_device_headers_and_only_refund_proven_release() {
    if crate::error::api().is_err() {
        assert!(
            std::env::var_os("NXRT_REQUIRE_ORT_TESTS").is_none(),
            "ORT SDK is required for this allocator protocol test"
        );
        eprintln!("SKIPPED: ORT SDK unavailable; device allocator protocol was not exercised");
        return;
    }
    for mode in 0..=4 {
        let device = Arc::new(OpaqueDevice {
            mode,
            live: Mutex::new(HashSet::new()),
            releases: AtomicUsize::new(0),
        });
        let device_identity = Arc::as_ptr(&device) as usize;
        let weak = Arc::downgrade(&device);
        let governor = LedgerGovernor::new(LeaseLedger::new(8192, 0, 0));
        let mut allocator = GovernedAllocator::on_device(
            MemoryInfo::dml(0).unwrap(),
            device.clone(),
            Arc::new(governor.clone()),
            AllocationRoles::default(),
            HolderId::new(109),
        )
        .unwrap();
        let callback = allocator.as_ort_allocator();
        // SAFETY: a live pinned allocator and the exact pointer returned by its
        // Alloc callback. The fake device owns addresses without Host storage.
        let pointer = unsafe { ((*callback).Alloc.unwrap())(callback, 4096) };
        assert_eq!(
            governor.used(Tier::Device),
            4096,
            "device charge excludes the Host-only header"
        );
        if mode == 4 {
            assert!(pointer.is_null());
            assert_eq!(device.releases.load(Ordering::Relaxed), 0);
        } else {
            assert!(!pointer.is_null());
            assert!(
                device.live.lock().unwrap().contains(&(pointer as usize)),
                "return the actual device base, with no header offset"
            );
            unsafe { ((*callback).Free.unwrap())(callback, pointer) };
            let calls = device.releases.load(Ordering::Relaxed);
            assert_eq!(calls, 1);
            unsafe { ((*callback).Free.unwrap())(callback, pointer) };
            assert_eq!(
                device.releases.load(Ordering::Relaxed),
                calls,
                "duplicate Free must not retry a possibly partial physical release"
            );
        }
        if mode == 0 {
            assert_eq!(governor.used(Tier::Device), 0);
            assert_eq!(allocator.live_count(), 0);
            assert!(allocator.retained_releases().is_empty());
            drop(allocator);
            drop(device);
            assert!(weak.upgrade().is_none());
            continue;
        }
        assert_eq!(allocator.live_count(), 1);
        assert_eq!(allocator.live_bytes(), 4096);
        assert_eq!(allocator.retained_releases().len(), 1);
        if mode == 2 {
            let outcomes = allocator.retained_releases();
            assert_eq!(outcomes[0].1.unmapped_bytes(), 2048);
            assert_eq!(outcomes[0].1.residual().unwrap().retained_bytes, 2048);
        }
        drop(allocator);
        drop(device);
        assert_eq!(
            governor.used(Tier::Device),
            4096,
            "allocator destruction is not evidence of physical release"
        );
        let retained_device = weak
            .upgrade()
            .expect("orphaned release pins its originating allocator/context");
        // Explicit fake context termination proves these fake device addresses
        // no longer exist. Only now may the test discharge the retained grant.
        retained_device.live.lock().unwrap().clear();
        let mut orphans = ORPHANED_RELEASES.lock().unwrap();
        let before = orphans.len();
        orphans
            .retain(|record| Arc::as_ptr(&record._memory).cast::<()>() as usize != device_identity);
        assert_eq!(orphans.len() + 1, before);
        drop(orphans);
        assert_eq!(governor.used(Tier::Device), 0);
        drop(retained_device);
        assert!(weak.upgrade().is_none());
    }
}
