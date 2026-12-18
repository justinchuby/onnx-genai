//! Raw Host allocation shared by synchronous providers.

use nxrt_ir::DeviceId;
use nxrt_memory_api::{DeviceAllocator, DeviceKey};

use crate::{DeviceBuffer, EpError, Result};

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

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_memory_api::{AllocationReleaseOutcome, MemoryError};
    use std::ptr::NonNull;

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
