//! Exclusive slots borrowed for one blocking scheduler invocation.
use std::marker::PhantomData;

use onnx_runtime_ep_api::{EpError, Result};

pub(crate) struct ScratchSlots<'a, T> {
    base: *mut T,
    width: usize,
    slots: usize,
    _borrow: PhantomData<&'a mut [T]>,
}
// SAFETY: constructing the table exclusively borrows the complete backing.
// Each scheduler must prove unique concurrently live slot indices and join all
// callbacks before returning. T: Send permits moving that exclusive borrow.
unsafe impl<T: Send> Sync for ScratchSlots<'_, T> {}

impl<'a, T> ScratchSlots<'a, T> {
    pub(crate) fn new(
        context: &str,
        storage: &'a mut [T],
        width: usize,
        slots: usize,
    ) -> Result<Self> {
        let required = width.checked_mul(slots).ok_or_else(|| EpError::KernelFailed(
            format!("{context}: {slots} scratch slots of {width} values overflow; reduce worker or projection dimensions")
        ))?;
        if required > storage.len() {
            return Err(EpError::KernelFailed(format!(
                "{context}: needs {slots} scratch slots of {width} values ({required} total), received {}; reprepare and admit the current execution bound before dispatch",
                storage.len()
            )));
        }
        Ok(Self {
            base: storage.as_mut_ptr(),
            width,
            slots,
            _borrow: PhantomData,
        })
    }

    /// # Safety
    /// Index must name a slot not in use by another callback. The scheduler
    /// must join every callback before this table or its backing can retire.
    /// Borrowed values cannot escape the closure.
    pub(crate) unsafe fn with_slot<R>(&self, index: usize, body: impl FnOnce(&mut [T]) -> R) -> R {
        assert!(
            index < self.slots,
            "scheduler scratch index exceeds its admitted slot bound"
        );
        // SAFETY: construction checked the full product and capacity. The
        // caller proves this short exclusive slot does not overlap live work.
        let values = unsafe {
            std::slice::from_raw_parts_mut(self.base.add(index * self.width), self.width)
        };
        body(values)
    }
}

/// Only failed callbacks acquire the mutex. Successful task/drain iterations
/// have no lock or scratch-admission operation; finish follows the scheduler join.
pub(crate) struct DispatchFailure(std::sync::Mutex<Option<EpError>>);
impl DispatchFailure {
    pub(crate) fn new() -> Self {
        Self(std::sync::Mutex::new(None))
    }
    pub(crate) fn record(&self, result: Result<()>) {
        if let Err(error) = result {
            self.0
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .get_or_insert(error);
        }
    }
    pub(crate) fn finish(self) -> Result<()> {
        match self.0.into_inner().unwrap_or_else(|p| p.into_inner()) {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simultaneous_slots_retag_only_their_own_values() {
        let mut storage = [29u32; 11];
        {
            let slots = ScratchSlots::new("borrow proof", &mut storage[..8], 4, 2).unwrap();
            let barrier = std::sync::Barrier::new(2);
            std::thread::scope(|scope| {
                let slots = &slots;
                let barrier = &barrier;
                for slot in 0..2 {
                    scope.spawn(move || {
                        // SAFETY: each joined thread owns one distinct slot.
                        unsafe {
                            slots.with_slot(slot, |values| {
                                values.fill(slot as u32);
                                barrier.wait();
                                assert!(values.iter().all(|&v| v == slot as u32));
                                barrier.wait();
                                values[0] += 10;
                            });
                        }
                    });
                }
            });
        }
        assert_eq!(storage, [10, 0, 0, 0, 11, 1, 1, 1, 29, 29, 29]);
    }
}
