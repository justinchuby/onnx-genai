//! Read-only external backing ownership and pre-map admission contracts.
//! Opening files and creating mappings remain loader responsibilities.
use std::path::Path;

/// Grant retained until an external mapping is unmapped. This represents
/// conservative backing capacity, not measured RSS or unique resident pages.
pub trait ExternalMappingLease: std::fmt::Debug + Send + Sync + 'static {
    /// Inspect the actual retained receipt, never a copied limit or permission flag.
    fn as_any(&self) -> &dyn std::any::Any;
}
impl<T: std::fmt::Debug + Send + Sync + 'static> ExternalMappingLease for T {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Explicit admission before touching external payload bytes or creating a map.
/// Metadata/path inspection and pinning a metadata-only file handle may precede this call. Every successful map keeps
/// its returned grant, including unreferenced file prefixes/suffixes.
pub trait ExternalMappingAdmission: std::fmt::Debug + Send + Sync {
    fn reserve(
        &self,
        path: &Path,
        bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>>;
}

/// An immutable source handle retaining its original mapping and admission receipt.
/// Implementors must keep the same bytes/identity alive and immutable until drop.
/// Cloning or retaining this interface never maps, copies, or reserves capacity.
///
/// # Safety
/// `bytes` must describe the same complete immutable backing as `identity` and
/// `admission_lease`; the handle must retain that backing AND original receipt
/// through its final drop. The receipt may not be transplanted onto other bytes.
/// `identity` is process-unique for one actual backing and must not be recycled
/// during the process lifetime. Repeated identities must retain the identical
/// complete backing (same address and length) AND original admission receipt;
/// another allocation, remap, or replacement receipt requires a new identity.
pub unsafe trait ImmutableSourceMapping: std::fmt::Debug + Send + Sync {
    fn identity(&self) -> usize;
    fn bytes(&self) -> &[u8];
    /// Readable extent, including OS-provided zero padding at the end of a
    /// file mapping. This is a raw import bound, not a logical payload size.
    ///
    /// An override must certify that the extent starts at `bytes().as_ptr()`
    /// and that every extra byte is readable, immutable, and retained with
    /// the same lifetime. Callers must keep logical validation on `bytes()`.
    fn import_backing_len(&self) -> usize {
        self.bytes().len()
    }
    fn admission_lease(&self) -> Option<&dyn ExternalMappingLease>;
}
