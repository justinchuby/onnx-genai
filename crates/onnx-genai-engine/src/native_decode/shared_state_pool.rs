use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use onnx_runtime_ep_api::{ExternalDeviceAllocation, abi::shared_tensor::PluginSharedTensor};

use crate::ProcessorExternalAdmission;

pub(super) type Pool = Arc<Recycler>;
type Recycler = Mutex<HashMap<usize, Buffer>>;
type Allocation = (PluginSharedTensor, ProcessorExternalAdmission);

/// A tensor's guard returns its allocation only when the last view drops.
/// Neither reset nor a surviving state snapshot keeps the pool alive.
pub(super) struct Buffer {
    allocation: Option<Allocation>,
    recycle: Option<(Weak<Recycler>, usize)>,
}

impl Buffer {
    pub(super) fn acquire(
        pool: Option<&Pool>,
        slot: usize,
        bytes: usize,
        allocate: impl FnOnce() -> anyhow::Result<Allocation>,
    ) -> anyhow::Result<Self> {
        let reusable = pool.and_then(|pool| pool.lock().ok()?.remove(&slot));
        if let Some(mut buffer) = reusable {
            if buffer.tensor().byte_len() == bytes {
                return Ok(buffer);
            }
            buffer.recycle = None;
        }
        Ok(Self {
            allocation: Some(allocate()?),
            recycle: pool.map(|pool| (Arc::downgrade(pool), slot)),
        })
    }

    fn tensor(&self) -> &PluginSharedTensor {
        &self.allocation.as_ref().expect("buffer owns allocation").0
    }
}

// SAFETY: Buffer exclusively owns the same live allocation while bound;
// its Drop is the only path that returns the allocation to the pool.
unsafe impl ExternalDeviceAllocation for Buffer {
    fn address(&self) -> std::ptr::NonNull<std::ffi::c_void> {
        self.tensor().address()
    }

    fn byte_len(&self) -> usize {
        self.tensor().byte_len()
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let Some((pool, slot)) = self.recycle.take() else {
            return;
        };
        let Some(pool) = pool.upgrade() else {
            return;
        };
        let Ok(mut spare) = pool.lock() else {
            return;
        };
        if let std::collections::hash_map::Entry::Vacant(entry) = spare.entry(slot) {
            entry.insert(Self {
                allocation: self.allocation.take(),
                recycle: Some((Arc::downgrade(&pool), slot)),
            });
        }
    }
}
