//! Immutable, owned host output storage. Retained owners cross runtime bridges
//! without a payload copy; no constructor accepts a run-scoped byte borrow.
use std::{fmt, ops::Deref, sync::Arc};

#[derive(Clone)]
enum Storage {
    Bytes(Vec<u8>),
    Retained(Arc<dyn AsRef<[u8]> + Send + Sync>),
}

struct RetainedBytes<T> {
    owner: T,
    pointer: *const u8,
    len: usize,
}
// SAFETY: the immutable slice was obtained from the final Arc-owned object.
// Shared access cannot invalidate that slice without violating Rust's aliasing
// rules. Its owner is Send + Sync and lives until the last snapshot is dropped.
unsafe impl<T: Send + Sync> Send for RetainedBytes<T> {}
unsafe impl<T: Send + Sync> Sync for RetainedBytes<T> {}
impl<T> AsRef<[u8]> for RetainedBytes<T> {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: retain initializes this snapshot at its final Arc address;
        // this borrow cannot outlive the owner stored in the same allocation.
        unsafe { std::slice::from_raw_parts(self.pointer, self.len) }
    }
}

/// Host bytes owning either their vector or the object that owns their backing.
/// Retained owners must expose stable, immutable bytes for their lifetime.
#[derive(Clone)]
pub struct HostOutputBytes(Storage);
impl HostOutputBytes {
    pub fn retain(owner: impl AsRef<[u8]> + Send + Sync + 'static) -> Self {
        let mut snapshot = Arc::new(RetainedBytes {
            owner,
            pointer: std::ptr::null(),
            len: 0,
        });
        // Snapshot once, after placing the owner at its final address. An AsRef
        // implementation may choose different valid slices on different calls;
        // payload validation and publication must see the identical snapshot.
        let snapshot_mut = Arc::get_mut(&mut snapshot).expect("new output owner is unique");
        let bytes = snapshot_mut.owner.as_ref();
        snapshot_mut.pointer = bytes.as_ptr();
        snapshot_mut.len = bytes.len();
        Self(Storage::Retained(snapshot))
    }

    /// Recover a vector without copying. A retained owner is returned intact.
    pub fn try_into_vec(self) -> Result<Vec<u8>, Self> {
        match self.0 {
            Storage::Bytes(bytes) => Ok(bytes),
            Storage::Retained(_) => Err(self),
        }
    }
}
impl From<Vec<u8>> for HostOutputBytes {
    fn from(bytes: Vec<u8>) -> Self {
        Self(Storage::Bytes(bytes))
    }
}
impl FromIterator<u8> for HostOutputBytes {
    fn from_iter<T: IntoIterator<Item = u8>>(iter: T) -> Self {
        Vec::from_iter(iter).into()
    }
}
impl AsRef<[u8]> for HostOutputBytes {
    fn as_ref(&self) -> &[u8] {
        match &self.0 {
            Storage::Bytes(bytes) => bytes,
            Storage::Retained(bytes) => bytes.as_ref().as_ref(),
        }
    }
}
impl Deref for HostOutputBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_ref()
    }
}
impl fmt::Debug for HostOutputBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_ref().fmt(f)
    }
}
impl PartialEq for HostOutputBytes {
    fn eq(&self, other: &Self) -> bool {
        self.as_ref() == other.as_ref()
    }
}
impl Eq for HostOutputBytes {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct InlineOwner {
        bytes: [u8; 4],
        drops: Arc<AtomicUsize>,
    }
    impl AsRef<[u8]> for InlineOwner {
        fn as_ref(&self) -> &[u8] {
            &self.bytes
        }
    }
    impl Drop for InlineOwner {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn retained_inline_storage_and_clones_keep_the_owner_at_its_final_address() {
        let drops = Arc::new(AtomicUsize::new(0));
        let payload = HostOutputBytes::retain(InlineOwner {
            bytes: [1, 2, 3, 4],
            drops: drops.clone(),
        });
        let pointer = payload.as_ptr();
        let cloned = payload.clone();
        assert_eq!(cloned.as_ptr(), pointer);
        assert_eq!(payload.as_ref(), [1, 2, 3, 4]);
        let payload = payload.try_into_vec().unwrap_err();
        drop(payload);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(cloned.as_ref(), [1, 2, 3, 4]);
        drop(cloned);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn retained_output_snapshots_one_slice_even_if_owner_selects_different_slices() {
        struct Alternating(AtomicUsize);
        impl AsRef<[u8]> for Alternating {
            fn as_ref(&self) -> &[u8] {
                if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                    &[1, 2, 3]
                } else {
                    &[9]
                }
            }
        }
        let payload = HostOutputBytes::retain(Alternating(AtomicUsize::new(0)));
        assert_eq!(payload.as_ref(), [1, 2, 3]);
        assert_eq!(payload.as_ref(), [1, 2, 3]);
        assert_eq!(payload.clone().as_ref(), [1, 2, 3]);
    }

    #[test]
    fn vector_output_moves_back_without_copying_and_retained_payloads_are_validated() {
        let bytes = vec![1, 2, 3, 4];
        let pointer = bytes.as_ptr();
        let bytes = HostOutputBytes::from(bytes).try_into_vec().unwrap();
        assert_eq!(pointer, bytes.as_ptr());
        let output = crate::KernelSizedOutput {
            shape: vec![2],
            dtype: onnx_runtime_ir::DataType::Float32,
            bytes: HostOutputBytes::retain(bytes),
        };
        let error = crate::kernel::validate_kernel_sized_outputs(
            &[Some(output)],
            &[true],
            &[onnx_runtime_ir::DataType::Float32],
            "retained test",
        )
        .unwrap_err();
        assert!(error.contains("4") && error.contains("8"), "{error}");
        assert!(HostOutputBytes::retain(Vec::<u8>::new()).is_empty());
    }
}
