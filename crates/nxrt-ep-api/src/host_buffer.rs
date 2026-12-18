//! Raw Host allocation shared by synchronous providers.

use std::{ptr::NonNull, sync::Arc};

use nxrt_ir::DeviceId;
use nxrt_memory_api::{DeviceAllocator, DeviceKey};

use crate::{BoundBufferOwnership, DeviceBuffer, EpError, Result};

/// Allocate a raw buffer using the provider's existing Host backing.
///
/// The caller retains the allocator and releases the buffer through that same
/// backing with its original layout. No managed pool or retirement policy is
/// attached by this helper.
///
/// # Safety
/// The caller must ensure that the backing maintains a unique, Host-readable
/// and writable allocation until all buffer uses complete, and pair the buffer
/// with a provider that releases it through the exact backing instance.
pub unsafe fn allocate(
    backing: &dyn DeviceAllocator,
    device: DeviceId,
    bytes: usize,
    alignment: usize,
) -> Result<DeviceBuffer> {
    if !device.is_host_accessible() || backing.device() != DeviceKey::HOST {
        return Err(EpError::KernelFailed(format!(
            "cannot allocate Host storage for {device:?} using {:?} backing; supply a Host allocator",
            backing.device()
        )));
    }
    if !alignment.is_power_of_two() {
        return Err(EpError::AlignmentError);
    }
    let ptr = backing.allocate(bytes, alignment).map_err(|error| {
        EpError::KernelFailed(format!(
            "could not allocate {bytes} Host bytes aligned to {alignment}: {error}"
        ))
    })?;
    // SAFETY: the Host allocator issued this unique pointer and layout.
    Ok(unsafe { DeviceBuffer::from_raw_parts(ptr.as_ptr().cast(), device, bytes, alignment) })
}

/// Release an ordinary raw Host buffer, or ignore a borrowed handle.
/// Managed and binding-owned buffers are not handled by this helper.
/// This consumes the handle even on error; do not retry the release.
///
/// # Safety
/// For an owned buffer, the pointer must be the original live base pointer
/// from this exact backing, with the size and alignment requested at allocation.
/// All work that could access the buffer must have completed.
pub unsafe fn release_raw(
    backing: &Arc<dyn DeviceAllocator>,
    device: DeviceId,
    buffer: DeviceBuffer,
) -> Result<()> {
    if buffer.device() != device || !device.is_host_accessible() {
        return Err(EpError::KernelFailed(format!(
            "cannot release {:?} using the {device:?} Host provider; return it to its owner",
            buffer.device()
        )));
    }
    if buffer.is_borrowed() {
        return Ok(());
    }
    if buffer.is_bound() || backing.device() != DeviceKey::HOST {
        return Err(EpError::KernelFailed(
            "raw Host release needs an unbound allocation and its Host backing; return managed buffers through their owning provider"
                .into(),
        ));
    }
    let bytes = buffer.len();
    let alignment = buffer.alignment();
    let require_backing_release = buffer.requires_backing_release();
    let ptr = NonNull::new(buffer.into_raw().cast::<u8>()).expect("DeviceBuffer is non-null");
    // Keep the original allocator alive until its release settles.
    let pin = Arc::into_raw(backing.clone());
    // SAFETY: the caller supplies exact allocator provenance and completion;
    // the consumed handle stores the original pointer and layout.
    let outcome = unsafe {
        if require_backing_release {
            backing.release_backing(ptr, bytes, alignment)
        } else {
            backing.release(ptr, bytes, alignment)
        }
    };
    if outcome.is_complete() {
        // SAFETY: reclaim this exact pin only after settlement completed.
        drop(unsafe { Arc::from_raw(pin) });
        Ok(())
    } else {
        Err(EpError::KernelFailed(format!(
            "raw Host allocation at {ptr:p} retained {bytes} bytes after release: {outcome:?}; allocator remains pinned because physical release was not proven"
        )))
    }
}

/// Settle a completed ordinary Host owner without retaining it in a cache.
///
/// The provider must finish device uses before handing off the owner. An
/// incomplete release retains the charge; a bare binding is quarantined
/// rather than being treated as a manager-issued allocation.
pub fn release_bound(ownership: BoundBufferOwnership) -> Result<()> {
    let BoundBufferOwnership::Managed(owner) = ownership else {
        drop(ownership);
        return Err(EpError::KernelFailed(
            "ordinary Host payload lacks a managed allocation token; return the complete owner issued by the provider".into(),
        ));
    };
    let outcome = owner.release_now().map_err(|source| EpError::Backend {
        operation: "release completed managed Host payload",
        source: Box::new(source),
    })?;
    if outcome.is_complete() {
        Ok(())
    } else {
        Err(EpError::KernelFailed(format!(
            "ordinary Host payload release retained funded ownership: {outcome:?}; inspect the process memory quarantine and resolve the backing release failure"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_memory_api::{AllocationReleaseOutcome, HostAllocator, MemoryError};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn release_raw_preserves_layout_and_backing_release_intent() {
        #[derive(Debug, Default)]
        struct RecordingHost {
            releases: AtomicUsize,
            backing_releases: AtomicUsize,
        }

        impl DeviceAllocator for RecordingHost {
            fn device(&self) -> DeviceKey {
                DeviceKey::HOST
            }
            fn allocate(
                &self,
                bytes: usize,
                alignment: usize,
            ) -> std::result::Result<NonNull<u8>, MemoryError> {
                HostAllocator.allocate(bytes, alignment)
            }
            unsafe fn release(
                &self,
                ptr: NonNull<u8>,
                bytes: usize,
                alignment: usize,
            ) -> AllocationReleaseOutcome {
                assert_eq!((bytes, alignment), (7, 64));
                self.releases.fetch_add(1, Ordering::Relaxed);
                // SAFETY: the original allocation was delegated to HostAllocator.
                unsafe { HostAllocator.release(ptr, bytes, alignment) }
            }
            unsafe fn release_backing(
                &self,
                ptr: NonNull<u8>,
                bytes: usize,
                alignment: usize,
            ) -> AllocationReleaseOutcome {
                assert_eq!((bytes, alignment), (7, 64));
                self.backing_releases.fetch_add(1, Ordering::Relaxed);
                // SAFETY: the original allocation was delegated to HostAllocator.
                unsafe { HostAllocator.release_backing(ptr, bytes, alignment) }
            }
        }

        let recorder = Arc::new(RecordingHost::default());
        let backing: Arc<dyn DeviceAllocator> = recorder.clone();
        let device = DeviceId::cpu();
        for require_backing in [false, true] {
            // SAFETY: the same owning Arc is used for allocation and release,
            // and no work accesses the buffer.
            unsafe {
                let mut buffer = allocate(backing.as_ref(), device, 7, 64).unwrap();
                if require_backing {
                    buffer.require_backing_release();
                }
                release_raw(&backing, device, buffer).unwrap();
            }
            assert_eq!(recorder.releases.load(Ordering::Relaxed), 1);
            assert_eq!(
                recorder.backing_releases.load(Ordering::Relaxed),
                usize::from(require_backing)
            );
        }
    }

    #[test]
    fn allocation_rejects_non_host_backing_before_allocating() {
        #[derive(Debug)]
        struct DeviceBacking;

        impl DeviceAllocator for DeviceBacking {
            fn device(&self) -> DeviceKey {
                DeviceKey::device(0)
            }
            fn allocate(
                &self,
                _: usize,
                _: usize,
            ) -> std::result::Result<NonNull<u8>, MemoryError> {
                panic!("Host buffer must not use the device allocator")
            }
            unsafe fn release(
                &self,
                _: NonNull<u8>,
                _: usize,
                _: usize,
            ) -> AllocationReleaseOutcome {
                panic!("no buffer was issued")
            }
        }

        // SAFETY: No buffer is returned for a device-backed allocator.
        let error = unsafe { allocate(&DeviceBacking, DeviceId::cpu(), 8, 1) }.unwrap_err();
        assert!(error.to_string().contains("supply a Host allocator"));
    }
}
