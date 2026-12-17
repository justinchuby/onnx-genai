//! Initializer weight resolution: inline data and external `mmap` (§19.2, §12).
//!
//! Turns each `TensorProto` initializer into an [`onnx_runtime_ir::WeightRef`]
//! descriptor that the IR stores. Inline tensors keep their bytes; external
//! tensors are described by `(path, offset, length)` and the referenced files
//! are memory-mapped so downstream consumers get zero-copy access via
//! [`WeightStore::bytes`].

use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock, Weak};

use memmap2::{Mmap, MmapOptions};
use onnx_runtime_ir::{
    DataType, ExternalMmapRegion, TensorByteStorage, TensorBytes, TensorData, ValueId, WeightRef,
};
use sha2::{Digest, Sha256};

use crate::proto::onnx::{ModelProto, TensorProto, tensor_proto};
use crate::{LoaderError, pathsafe::guarded_join};

use onnx_runtime_memory_api::source_mapping::{
    ExternalMappingAdmission, ExternalMappingLease, ImmutableSourceMapping,
};

const WEIGHT_DIGEST_TAG: &[u8] = b"nxrt-weight-v1";
const WEIGHT_STRING_DIGEST_TAG: &[u8] = b"nxrt-weight-str-v1";

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ExternalDigestKey {
    mapping_id: usize,
    offset: usize,
    length: usize,
    dtype_onnx: i32,
    dims: Vec<usize>,
}

#[derive(Debug)]
struct InlineDigestEntry {
    owner: Weak<TensorData>,
    dtype_onnx: i32,
    dims: Vec<usize>,
    len: usize,
    strings_len: usize,
    digest: [u8; 32],
}

fn checked_mapping_capacity(current: u64, added: u64) -> Result<u64, LoaderError> {
    current.checked_add(added).ok_or_else(||LoaderError::Mmap(format!("external mapping capacity {current}+{added} overflows; reduce backing files before loading")))
}

/// A resolved set of initializer weights, keyed by the value they populate,
/// plus the live memory maps backing any external data files.
#[derive(Debug, Default)]
pub struct WeightStore {
    /// IR weight descriptors, keyed by the graph value they initialize.
    pub weights: HashMap<ValueId, WeightRef>,
    // Original root initializer names, independent of optimized graph liveness.
    initializer_names: HashMap<String, ValueId>,
    /// Live memory maps for external-data files, keyed by absolute path.
    mmaps: HashMap<PathBuf, Arc<MappedFile>>,
    mapping_aliases: HashMap<PathBuf, PathBuf>,
    /// Verified SHA-256 content digests cached per immutable external mmap span
    /// so warm/sibling sessions skip re-hashing multi-GB weight files.
    external_digests: RwLock<HashMap<ExternalDigestKey, [u8; 32]>>,
    /// Verified SHA-256 content digests cached per live `Arc<TensorData>` owner
    /// (guarded by `Weak::upgrade` + `Arc::ptr_eq` to prevent ABA reuse).
    inline_digests: RwLock<HashMap<usize, InlineDigestEntry>>,
    // Last: callbacks/registration remain alive through mapping/grant teardown.
    mapping_admission: Option<Arc<dyn ExternalMappingAdmission>>,
}

/// An immutable original initializer and its actual byte/admission owner.
/// A handle retains only its backing allocation, not the entire model catalog
/// or unrelated mapped files. Unresolved declarations retain metadata only.
#[derive(Debug, Clone)]
pub struct NamedInitializer {
    weight: WeightRef,
    bytes: Option<TensorBytes>,
}
impl NamedInitializer {
    pub fn weight(&self) -> &WeightRef {
        &self.weight
    }
    pub fn bytes(&self) -> Option<&[u8]> {
        self.bytes.as_deref()
    }
}

/// One checked region sharing the original file's mmap, capacity grant and
/// admission-policy lifetime. No new map, read, reservation or payload copy.
#[derive(Debug)]
struct MappedTensorBytes {
    backing: Arc<MappedFile>,
    range: Range<usize>,
}
impl TensorByteStorage for MappedTensorBytes {
    fn as_bytes(&self) -> &[u8] {
        &self.backing.mmap[self.range.clone()]
    }

    fn external_mmap_region(&self) -> Option<ExternalMmapRegion> {
        Some(ExternalMmapRegion {
            mapping_id: self.backing.id,
            offset: self.range.start,
            len: self.range.len(),
        })
    }
}

#[derive(Debug)]
struct MappedFile {
    id: usize,
    mmap: Mmap,
    import_backing_len: usize,
    _opened_source: Option<crate::OpenedWeightSource>,
    // Last: unmap the backing before returning its authority/process capacity.
    _lease: Option<Box<dyn ExternalMappingLease>>,
    // Last: a retained source must keep the policy/registration through grant drop.
    _admission: Option<Arc<dyn ExternalMappingAdmission>>,
}

/// The original read-only mapping and its original admission receipt/policy.
/// Only checked store/source admission constructs it. Clones retain one actual map;
/// they never open files, reserve capacity, or retain unrelated model mappings.
#[derive(Debug, Clone)]
pub struct RetainedExternalMapping(Arc<MappedFile>);
impl RetainedExternalMapping {
    pub fn identity(&self) -> usize {
        self.0.id
    }
    pub fn bytes(&self) -> &[u8] {
        &self.0.mmap
    }
    pub fn admission_lease(&self) -> Option<&dyn ExternalMappingLease> {
        self.0._lease.as_deref()
    }
    pub fn admission(&self) -> Option<&Arc<dyn ExternalMappingAdmission>> {
        self.0._admission.as_ref()
    }
    pub(crate) fn map_opened(
        source: crate::OpenedWeightSource,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<Self, LoaderError> {
        source.verify_unchanged()?;
        let bytes = source.length();
        let length=usize::try_from(bytes).ok().filter(|n|*n<=isize::MAX as usize).ok_or_else(||LoaderError::Mmap(format!("opened source {:?} exceeds addressable mapping capacity; select smaller backing",source.logical_label())))?;
        let lease = admission
            .reserve(source.path(), bytes)
            .map_err(|source_error| LoaderError::ExternalMappingAdmission {
                path: source.path().to_path_buf(),
                bytes,
                source: source_error,
            })?;
        source.verify_unchanged()?;
        Ok(Self(map_file(
            source.path(),
            source.file(),
            length,
            Some(lease),
            Some(admission),
            Some(source.clone()),
        )?))
    }
}

// SAFETY: all accessors refer to one retained MappedFile, including its original grant.
unsafe impl ImmutableSourceMapping for RetainedExternalMapping {
    fn identity(&self) -> usize {
        self.identity()
    }
    fn bytes(&self) -> &[u8] {
        self.bytes()
    }
    fn import_backing_len(&self) -> usize {
        self.0.import_backing_len
    }
    fn admission_lease(&self) -> Option<&dyn ExternalMappingLease> {
        self.admission_lease()
    }
}

fn map_file(
    path: &Path,
    file: &File,
    length: usize,
    lease: Option<Box<dyn ExternalMappingLease>>,
    admission: Option<Arc<dyn ExternalMappingAdmission>>,
    opened_source: Option<crate::OpenedWeightSource>,
) -> Result<Arc<MappedFile>, LoaderError> {
    // Later locals drop first on every early return: actual mmap before its
    // original grant, and grant before its policy/registration.
    let policy_owner = admission;
    let mapping_lease = lease;
    let source_owner = opened_source;
    // SAFETY: artifacts must remain immutable while any mapping owner lives.
    // Explicit length is the checked, pre-admitted original opened-file span.
    let mmap = unsafe { MmapOptions::new().len(length).map(file) }.map_err(|source| {
        LoaderError::ExternalMappingIo {
            path: path.to_path_buf(),
            operation: "map admitted payload",
            source,
        }
    })?;
    let id = NEXT_MAPPING_ID
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| {
            LoaderError::Mmap(
                "external mmap identity space exhausted; restart after releasing mappings".into(),
            )
        })?;
    #[cfg(target_os = "macos")]
    let import_backing_len = {
        unsafe extern "C" {
            fn getpagesize() -> std::ffi::c_int;
        }
        // SAFETY: getpagesize takes no arguments. The file mapping retains
        // the complete final VM page, whose unused bytes are zero-filled.
        let page = unsafe { getpagesize() } as usize;
        length.checked_next_multiple_of(page).unwrap_or(length)
    };
    #[cfg(not(target_os = "macos"))]
    let import_backing_len = length;
    Ok(Arc::new(MappedFile {
        id,
        mmap,
        import_backing_len,
        _opened_source: source_owner,
        _lease: mapping_lease,
        _admission: policy_owner,
    }))
}

static NEXT_MAPPING_ID: AtomicUsize = AtomicUsize::new(1);

impl WeightStore {
    /// Borrow one checked expert range from this store's original live mapping.
    pub fn expert_region_bytes(
        &self,
        catalog: &WeightRegionCatalog,
        expert: usize,
    ) -> Option<&[u8]> {
        let region = catalog.region(expert)?;
        self.external_bytes(catalog.path()?, region.offset, region.len)
    }

    /// Resolve shared consumer geometry against this store's actual mapped extent.
    /// Pageability metadata does not retain the mapping or authorize execution.
    pub fn expert_region_catalog(
        &self,
        weight: &WeightRef,
        layouts: Vec<ExpertTensorLayout>,
    ) -> Option<WeightRegionCatalog> {
        let catalog = WeightRegionCatalog::for_layouts(weight, layouts)?;
        Some(if self.external_mmap_provenance(weight).is_some() {
            catalog
        } else {
            catalog.without_backing()
        })
    }

    /// Publish an original named initializer before sharing the store.
    /// The caller transfers its existing owner; this does not fund new payloads.
    pub fn insert_named_initializer(
        &mut self,
        name: String,
        value: ValueId,
        weight: WeightRef,
    ) -> Result<(), LoaderError> {
        if self.initializer_names.contains_key(&name) || self.weights.contains_key(&value) {
            return Err(LoaderError::GraphBuild(format!(
                "cannot publish initializer {name:?} at {value:?}: its name or value is already registered; provide unique root initializer names and values"
            )));
        }
        self.initializer_names.insert(name, value);
        self.weights.insert(value, weight);
        Ok(())
    }

    /// Look up an original root initializer without retaining an original graph.
    pub fn named_initializer(&self, name: &str) -> Option<NamedInitializer> {
        let value = *self.initializer_names.get(name)?;
        let weight = self.weights.get(&value)?.clone();
        let bytes = self.retained_bytes(&weight);
        Some(NamedInitializer { weight, bytes })
    }

    /// Cold compile proof: both descriptors must resolve to the same immutable
    /// backing owner and exact byte span. Paths alone never grant this proof.
    /// Aliases resolve through each actual retained store, without reopening.
    pub fn validate_shared_backing(
        &self,
        original: &WeightRef,
        compiled_store: &Self,
        compiled: &WeightRef,
    ) -> Result<(), LoaderError> {
        let same = match (original, compiled) {
            (WeightRef::Inline(a), WeightRef::Inline(b)) => {
                a.dtype == b.dtype && a.data.shares_owner_with(&b.data)
            }
            (
                WeightRef::External {
                    path: a,
                    offset: ao,
                    length: al,
                    dtype: at,
                    ..
                },
                WeightRef::External {
                    path: b,
                    offset: bo,
                    length: bl,
                    dtype: bt,
                    ..
                },
            ) => {
                let ak = self
                    .mapping_aliases
                    .get(a)
                    .map_or(a.as_path(), PathBuf::as_path);
                let bk = compiled_store
                    .mapping_aliases
                    .get(b)
                    .map_or(b.as_path(), PathBuf::as_path);
                match (self.mmaps.get(ak), compiled_store.mmaps.get(bk)) {
                    (Some(am), Some(bm)) => {
                        Arc::ptr_eq(am, bm)
                            && ao == bo
                            && al == bl
                            && at == bt
                            && ao.checked_add(*al).is_some_and(|end| end <= am.mmap.len())
                    }
                    _ => false,
                }
            }
            _ => false,
        };
        if !same {
            let describe = |weight: &WeightRef| match weight {
                WeightRef::Inline(t) => format!("inline immutable {} bytes", t.data.len()),
                WeightRef::External {
                    path,
                    offset,
                    length,
                    ..
                } => format!("{} span offset={offset}, bytes={length}", path.display()),
                WeightRef::Unresolved { .. } => "unresolved/no physical owner".into(),
            };
            return Err(LoaderError::GraphBuild(format!(
                "compiled packed adapter base does not share the original immutable byte owner and exact span: original {} dtype {:?} shape {:?}, compiled {} dtype {:?} shape {:?}; preserve the admitted source mapping/inline owner through compilation instead of reopening, copying or substituting weights",
                describe(original),
                original.dtype(),
                original.dims(),
                describe(compiled),
                compiled.dtype(),
                compiled.dims()
            )));
        }
        Ok(())
    }

    /// Retain immutable initializer bytes and their exact original backing owner.
    /// External windows share the already admitted map; this never opens a file
    /// or retroactively funds inline storage. Missing/out-of-range/unresolved
    /// descriptors return None, so callers must not infer a valid owner from a path.
    pub fn retained_bytes(&self, weight: &WeightRef) -> Option<TensorBytes> {
        match weight {
            WeightRef::Inline(tensor) => Some(tensor.data.clone()),
            WeightRef::Unresolved { .. } => None,
            WeightRef::External {
                path,
                offset,
                length,
                ..
            } => {
                let key = self
                    .mapping_aliases
                    .get(path)
                    .map_or(path.as_path(), PathBuf::as_path);
                let backing = Arc::clone(self.mmaps.get(key)?);
                let end = offset.checked_add(*length)?;
                backing.mmap.get(*offset..end)?;
                Some(TensorBytes::from_storage(MappedTensorBytes {
                    backing,
                    range: *offset..end,
                }))
            }
        }
    }

    /// Retain each original canonical map once. The caller must separately
    /// verify its actual receipt before claiming same-domain funding.
    pub fn retained_external_mappings(&self) -> impl Iterator<Item = RetainedExternalMapping> + '_ {
        self.mmaps.values().cloned().map(RetainedExternalMapping)
    }

    /// Seed this store with already-admitted canonical external file mappings
    /// from a sibling store using the exact same admission policy, avoiding
    /// duplicate `mmap`s and duplicate ledger grants when multiple components
    /// share the same SafeTensors/external data files.
    pub fn seed_shared_external_mappings_from(&mut self, source: &WeightStore) {
        if let (Some(a), Some(b)) = (&self.mapping_admission, &source.mapping_admission) {
            if !Arc::ptr_eq(a, b) {
                return;
            }
        } else if self.mapping_admission.is_some() != source.mapping_admission.is_some() {
            return;
        }
        for (canonical, mapped) in &source.mmaps {
            self.mmaps
                .entry(canonical.clone())
                .or_insert_with(|| Arc::clone(mapped));
        }
        for (alias, canonical) in &source.mapping_aliases {
            self.mapping_aliases
                .entry(alias.clone())
                .or_insert_with(|| canonical.clone());
        }
        if let (Ok(src_digests), Ok(mut dst_digests)) = (
            source.external_digests.read(),
            self.external_digests.write(),
        ) {
            for (key, &digest) in src_digests.iter() {
                dst_digests.entry(key.clone()).or_insert(digest);
            }
        }
    }

    /// Compute the canonical content-addressed SHA-256 digest of a weight's
    /// `(dtype, dims, payload_bytes)`. Matches `onnx_runtime_ep_api::WeightId`.
    pub fn compute_content_digest(dtype: DataType, dims: &[usize], bytes: &[u8]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(WEIGHT_DIGEST_TAG);
        h.update((dtype.to_onnx() as u32).to_le_bytes());
        h.update((dims.len() as u64).to_le_bytes());
        for &d in dims {
            h.update((d as u64).to_le_bytes());
        }
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(bytes);
        h.finalize().into()
    }

    /// Compute the canonical content-addressed SHA-256 digest of a string
    /// tensor's `(dtype, dims, strings)` so distinct string initializers with
    /// identical shape never collide.
    pub fn compute_string_content_digest(
        dtype: DataType,
        dims: &[usize],
        strings: &[Vec<u8>],
    ) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(WEIGHT_STRING_DIGEST_TAG);
        h.update((dtype.to_onnx() as u32).to_le_bytes());
        h.update((dims.len() as u64).to_le_bytes());
        for &d in dims {
            h.update((d as u64).to_le_bytes());
        }
        h.update((strings.len() as u64).to_le_bytes());
        for s in strings {
            h.update((s.len() as u64).to_le_bytes());
            h.update(s);
        }
        h.finalize().into()
    }

    /// Return the immutable process-unique external mapping key
    /// `(mapping_id, offset, length, dtype_onnx)` for a bound external weight,
    /// enabling cross-store verified digest lookup without reopening file paths.
    pub fn external_mapping_key(&self, weight: &WeightRef) -> Option<(usize, usize, usize, i32)> {
        let WeightRef::External {
            path,
            offset,
            length,
            dtype,
            ..
        } = weight
        else {
            return None;
        };
        let mapped = self.mapped_file(path)?;
        let end = offset.checked_add(*length)?;
        (end <= mapped.mmap.len()).then_some((mapped.id, *offset, *length, dtype.to_onnx()))
    }

    /// Return the verified canonical SHA-256 content digest for `weight`,
    /// reusing the cached digest for immutable external mappings and live
    /// inline `Arc<TensorData>` owners so sibling sessions avoid re-hashing
    /// multi-GB weights. Returns `None` if `weight` is unbound or unresolved.
    pub fn content_digest(&self, weight: &WeightRef) -> Option<[u8; 32]> {
        match weight {
            WeightRef::Inline(tensor) => {
                let ptr_key = Arc::as_ptr(tensor) as usize;
                let dtype_onnx = tensor.dtype.to_onnx();
                let len = tensor.data.len();
                let strings_len = tensor.strings.len();
                if let Ok(cache) = self.inline_digests.read()
                    && let Some(entry) = cache.get(&ptr_key)
                    && entry.dtype_onnx == dtype_onnx
                    && entry.len == len
                    && entry.strings_len == strings_len
                    && entry.dims == tensor.dims
                    && entry
                        .owner
                        .upgrade()
                        .is_some_and(|arc| Arc::ptr_eq(&arc, tensor))
                {
                    return Some(entry.digest);
                }
                let digest = if tensor.dtype == DataType::String || !tensor.strings.is_empty() {
                    Self::compute_string_content_digest(tensor.dtype, &tensor.dims, &tensor.strings)
                } else {
                    Self::compute_content_digest(tensor.dtype, &tensor.dims, tensor.data.as_slice())
                };
                if let Ok(mut cache) = self.inline_digests.write() {
                    cache.insert(
                        ptr_key,
                        InlineDigestEntry {
                            owner: Arc::downgrade(tensor),
                            dtype_onnx,
                            dims: tensor.dims.clone(),
                            len,
                            strings_len,
                            digest,
                        },
                    );
                }
                Some(digest)
            }
            WeightRef::External {
                path,
                offset,
                length,
                dtype,
                dims,
            } => {
                let mapped = self.mapped_file(path)?;
                let end = offset.checked_add(*length)?;
                let slice = mapped.mmap.get(*offset..end)?;
                let key = ExternalDigestKey {
                    mapping_id: mapped.id,
                    offset: *offset,
                    length: *length,
                    dtype_onnx: dtype.to_onnx(),
                    dims: dims.clone(),
                };
                if let Ok(cache) = self.external_digests.read()
                    && let Some(&digest) = cache.get(&key)
                {
                    return Some(digest);
                }
                let digest = Self::compute_content_digest(*dtype, dims, slice);
                if let Ok(mut cache) = self.external_digests.write() {
                    cache.insert(key, digest);
                }
                Some(digest)
            }
            WeightRef::Unresolved { .. } => None,
        }
    }

    /// Pre-seed a verified content digest for an already-mapped external weight
    /// span (for example, validated against a persistent disk digest index).
    /// Returns `true` if `weight` resolved to a live external mapping in this
    /// store and the digest was recorded.
    pub fn record_verified_external_digest(&self, weight: &WeightRef, digest: [u8; 32]) -> bool {
        let WeightRef::External {
            path,
            offset,
            length,
            dtype,
            dims,
        } = weight
        else {
            return false;
        };
        let Some(mapped) = self.mapped_file(path) else {
            return false;
        };
        let Some(end) = offset.checked_add(*length) else {
            return false;
        };
        if end > mapped.mmap.len() {
            return false;
        }
        let key = ExternalDigestKey {
            mapping_id: mapped.id,
            offset: *offset,
            length: *length,
            dtype_onnx: dtype.to_onnx(),
            dims: dims.clone(),
        };
        if let Ok(mut cache) = self.external_digests.write() {
            cache.insert(key, digest);
            return true;
        }
        false
    }

    /// Resolve the canonical file path, byte offset, and length of a bound
    /// external initializer, if `weight` is backed by a live external mapping.
    pub fn external_backing_location(&self, weight: &WeightRef) -> Option<(PathBuf, usize, usize)> {
        let WeightRef::External {
            path,
            offset,
            length,
            ..
        } = weight
        else {
            return None;
        };
        let resolved = self
            .mapping_aliases
            .get(path)
            .cloned()
            .unwrap_or_else(|| path.clone());
        let mapped = self.mmaps.get(&resolved)?;
        let end = offset.checked_add(*length)?;
        (end <= mapped.mmap.len()).then_some((resolved, *offset, *length))
    }

    /// Number of verified weight digests currently cached in this store.
    pub fn cached_digest_count(&self) -> usize {
        let ext = self.external_digests.read().map_or(0, |m| m.len());
        let inline = self.inline_digests.read().map_or(0, |m| m.len());
        ext + inline
    }

    /// Construct a store whose future external maps all require this policy.
    /// Cannot retrofit funding onto already-open mappings or inline payloads.
    pub fn with_mapping_admission(admission: Arc<dyn ExternalMappingAdmission>) -> Self {
        Self {
            mapping_admission: Some(admission),
            ..Self::default()
        }
    }
    pub fn uses_mapping_admission(&self, expected: &Arc<dyn ExternalMappingAdmission>) -> bool {
        self.mapping_admission
            .as_ref()
            .is_some_and(|actual| Arc::ptr_eq(actual, expected))
    }
    /// Exact checked full-file capacity, counted once per canonical live map.
    /// This diagnostic is not admission; grants were acquired before each map.
    pub fn checked_mapped_external_bytes(&self) -> Result<u64, LoaderError> {
        self.mmaps.values().try_fold(0_u64, |total, mapped| {
            let bytes = u64::try_from(mapped.mmap.len()).map_err(|_| {
                LoaderError::Mmap(
                    "external mapped capacity exceeds u64; use a supported address space".into(),
                )
            })?;
            checked_mapping_capacity(total, bytes)
        })
    }
    fn mapped_file(&self, path: &Path) -> Option<&MappedFile> {
        let resolved = if self.mapping_aliases.is_empty() {
            path
        } else {
            self.mapping_aliases
                .get(path)
                .map_or(path, PathBuf::as_path)
        };
        self.mmaps.get(resolved).map(Arc::as_ref)
    }
    /// Total bytes of external-data file currently mapped by this store.
    ///
    /// This is *file* size, which is only an upper bound on the weights the
    /// graph references — see [`ReferencedWeightBytes`]. Compare the two with
    /// [`Self::unreferenced_external_bytes`] rather than treating either alone
    /// as "how big is this model".
    #[must_use]
    pub fn mapped_external_bytes(&self) -> u64 {
        self.mmaps
            .values()
            .map(|mapped| mapped.mmap.len() as u64)
            .fold(0u64, u64::saturating_add)
    }

    /// Mapped external bytes that no initializer points at.
    ///
    /// Nonzero means the blob carries dead weight — most commonly an orphaned
    /// prefix left by a re-export that appended fresh tensors without
    /// truncating the original. It is worth surfacing because **nothing fails**
    /// when it happens: the model loads and produces byte-identical output, so
    /// the only symptom is a file twice the size it should be. `qwen14b-zp`
    /// carried 8.32 GB of it (50.02% of the blob), which cost double the disk,
    /// double the page-locked host RAM on the memory-mapped weight path, and —
    /// before #856 — a weight budget derived from file length that was wrong by
    /// exactly 2.00x (#853).
    ///
    /// Saturates at zero: a store may legitimately map a file whose declared
    /// lengths exceed what is mapped (a truncated or shared blob), and that is
    /// a different failure with its own error path.
    #[must_use]
    pub fn unreferenced_external_bytes(&self, referenced: &ReferencedWeightBytes) -> u64 {
        self.mapped_external_bytes()
            .saturating_sub(referenced.external)
    }
}

#[cfg(test)]
use onnx_runtime_ir::weight_layout::{
    ExpertQuantization, ExpertStorageOrder, ExpertWeightRegion, NonPageableReason, Pageability,
    checked_range, qmoe_expert_tensor_layout,
};
use onnx_runtime_ir::weight_layout::{ExpertTensorLayout, WeightRegionCatalog};

impl WeightStore {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Memory-map an external-data file and register it under `path`, so any
    /// [`WeightRef::External`] whose `path` matches resolves zero-copy via
    /// [`bytes`](Self::bytes). Idempotent: mapping the same path twice is a
    /// no-op. This is the programmatic counterpart to the loader path (which
    /// maps files while resolving `TensorProto` initializers), useful when
    /// constructing a store by hand.
    ///
    /// The map is read-only and kept alive for the store's lifetime; callers
    /// must not mutate or unlink the file while the store is live.
    pub fn map_external(&mut self, path: impl AsRef<Path>) -> Result<(), LoaderError> {
        self.mmap_file(path.as_ref())
    }
    /// Register the original map/grant without reopening a pathname or charging
    /// a second mapping. A store with a bound policy requires that exact policy.
    pub fn map_admitted_source(
        &mut self,
        source: &crate::AdmittedWeightSource,
    ) -> Result<(), LoaderError> {
        source.verify_unchanged()?;
        if let Some(expected) = &self.mapping_admission
            && !source
                .mapping()
                .admission()
                .is_some_and(|actual| Arc::ptr_eq(expected, actual))
        {
            return Err(LoaderError::ExternalMappingAdmission {
                    path:source.source().path().to_path_buf(),bytes:source.source().length(),
                    source:std::io::Error::new(std::io::ErrorKind::PermissionDenied,format!("opened source {:?} belongs to another mapping admission; pass the same early Host mapping policy into the Native session",source.source().logical_label())).into(),
                });
        }
        let path = source.source().path();
        if let Some(existing) = self.mmaps.get(path) {
            if existing.id != source.mapping().identity() {
                return Err(source.source().validation_error(format!("source conflicts with another map at '{}'; bind the same prepared source before loading weights",path.display())));
            }
            return Ok(());
        }
        checked_mapping_capacity(
            self.checked_mapped_external_bytes()?,
            source.source().length(),
        )?;
        self.mmaps
            .insert(path.to_path_buf(), Arc::clone(&source.mapping().0));
        self.mapping_aliases
            .insert(path.to_path_buf(), path.to_path_buf());
        Ok(())
    }

    pub(crate) fn mapped_file_bytes(&self, path: &Path) -> Option<&[u8]> {
        Some(&self.mapped_file(path)?.mmap)
    }

    /// Resolve a weight descriptor to its raw little-endian bytes.
    ///
    /// For inline weights this borrows the stored bytes; for external weights
    /// it slices into the memory-mapped file. Returns `None` if an external
    /// mapping is missing or the `[offset, offset+length)` window is out of
    /// bounds.
    pub fn bytes<'a>(&'a self, weight: &'a WeightRef) -> Option<&'a [u8]> {
        match weight {
            WeightRef::Inline(t) => Some(&t.data),
            WeightRef::Unresolved { .. } => None,
            WeightRef::External {
                path,
                offset,
                length,
                ..
            } => {
                let mmap = self.mapped_file(path)?;
                mmap.mmap.get(*offset..offset.checked_add(*length)?)
            }
        }
    }

    /// Return stable mmap identity and the validated absolute tensor range.
    pub fn external_mmap_provenance(&self, weight: &WeightRef) -> Option<(usize, usize, usize)> {
        let WeightRef::External {
            path,
            offset,
            length,
            ..
        } = weight
        else {
            return None;
        };
        let mmap = self.mapped_file(path)?;
        let end = offset.checked_add(*length)?;
        if end > mmap.mmap.len() || end > isize::MAX as usize {
            return None;
        }
        Some((mmap.id, *offset, *length))
    }

    /// Resolve a validated external-data region by stable mmap id.
    ///
    /// Lazy device weight paging carries this id instead of a path so the hot
    /// page-in path can copy directly from the live mmap. That prevents the
    /// WDDM offload failure mode where every page-in first rebuilt an owned host
    /// tensor and spent most of decode time in redundant CPU materialization.
    pub fn mmap_region_bytes(&self, mapping_id: usize, offset: usize, len: usize) -> Option<&[u8]> {
        let mmap = self.mmaps.values().find(|mapped| mapped.id == mapping_id)?;
        mmap.mmap.get(offset..offset.checked_add(len)?)
    }

    /// Return the whole live mmap backing `mapping_id`.
    ///
    /// The zero-copy hybrid (#864) registers an entire mapping once with
    /// `cuMemHostRegister(READ_ONLY | DEVICEMAP)` so that every weight's device
    /// pointer (from `cuMemHostGetDevicePointer`) is contiguous for its full
    /// length — a per-weight registration would only be contiguous up to the
    /// registration boundary, so a weight spanning two registrations would read
    /// past valid device addresses.
    pub fn mmap_full_bytes(&self, mapping_id: usize) -> Option<&[u8]> {
        let mmap = self.mmaps.values().find(|mapped| mapped.id == mapping_id)?;
        Some(&mmap.mmap[..])
    }

    fn external_bytes(&self, path: &Path, offset: usize, length: usize) -> Option<&[u8]> {
        let mmap = self.mapped_file(path)?;
        mmap.mmap.get(offset..offset.checked_add(length)?)
    }

    fn mmap_file(&mut self, path: &Path) -> Result<(), LoaderError> {
        let io = |operation, source| LoaderError::ExternalMappingIo {
            path: path.to_path_buf(),
            operation,
            source,
        };
        let canonical =
            std::fs::canonicalize(path).map_err(|source| io("resolve payload path", source))?;
        if self.mmaps.contains_key(&canonical) {
            self.mapping_aliases.insert(path.to_path_buf(), canonical);
            return Ok(());
        }
        let metadata = std::fs::metadata(&canonical)
            .map_err(|source| io("inspect payload metadata", source))?;
        if !metadata.is_file() || metadata.len() == 0 {
            return Err(LoaderError::Mmap(format!(
                "external weight {} must be a nonempty regular file; supply intact payload backing",
                path.display()
            )));
        }
        let bytes = metadata.len();
        let length=usize::try_from(bytes).ok().filter(|length|*length<=isize::MAX as usize).ok_or_else(||LoaderError::Mmap(format!("external weight {} has {bytes} bytes beyond addressable mapping capacity; use smaller backing",path.display())))?;
        checked_mapping_capacity(self.checked_mapped_external_bytes()?, bytes)?;
        let lease = self
            .mapping_admission
            .as_ref()
            .map(|admission| {
                admission.reserve(path, bytes).map_err(|source| {
                    LoaderError::ExternalMappingAdmission {
                        path: path.to_path_buf(),
                        bytes,
                        source,
                    }
                })
            })
            .transpose()?;
        // All payload opens/maps occur after successful checked admission.
        let file = File::open(&canonical).map_err(|source| io("open admitted payload", source))?;
        let opened = file
            .metadata()
            .map_err(|source| io("verify admitted payload length", source))?;
        if opened.len() != bytes {
            return Err(LoaderError::Mmap(format!(
                "external weight {} changed length from {bytes} to {} during admission; replace artifacts atomically and retry loading",
                path.display(),
                opened.len()
            )));
        }
        let mapped = map_file(
            path,
            &file,
            length,
            lease,
            self.mapping_admission.clone(),
            None,
        )?;
        self.mmaps.insert(canonical.clone(), mapped);
        self.mapping_aliases.insert(path.to_path_buf(), canonical);
        Ok(())
    }
}

/// Bytes of initializer payload the graph actually **references**, split into
/// inline (inside the protobuf) and external (in sibling data files).
///
/// This exists because a model's on-disk size is only an upper bound on its
/// weights. An external-data file may contain regions no initializer points at
/// — most commonly when a re-export appends fresh tensors and never truncates
/// the original, leaving an orphaned prefix. `qwen14b-zp` is exactly 50% such
/// dead space, which made the runtime believe it had 2.00x more weights than it
/// does and skewed every budget and residency decision derived from that number
/// (#853).
///
/// Parses only the graph protobuf. It never opens, maps, or reads the external
/// data files, so it stays cheap enough for the load-time budget path: the
/// `.onnx` is typically a few MB even when the weights are tens of GB.
///
/// Initializers with an explicit `length` contribute that; external ones
/// without a declared length fall back to the geometry implied by their shape
/// and dtype, which is what [`resolve_initializer`] would use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReferencedWeightBytes {
    pub inline: u64,
    pub external: u64,
}

impl ReferencedWeightBytes {
    #[must_use]
    pub fn total(&self) -> u64 {
        self.inline.saturating_add(self.external)
    }
}

/// Sum the initializer payload [`ReferencedWeightBytes`] a model's graph
/// references. See that type for why file size is not a substitute.
#[must_use]
pub fn referenced_weight_bytes(model: &ModelProto) -> ReferencedWeightBytes {
    let mut totals = ReferencedWeightBytes::default();
    let Some(graph) = model.graph.as_ref() else {
        return totals;
    };
    for init in &graph.initializer {
        let dims: Vec<usize> = init.dims.iter().map(|&d| d.max(0) as usize).collect();
        let declared_geometry = DataType::from_onnx(init.data_type).and_then(|dtype| {
            TensorData::from_raw(dtype, dims, Vec::new()).checked_expected_bytes()
        });
        if init.data_location == tensor_proto::DataLocation::External as i32 {
            // A missing/empty location is a keyed-container placeholder: the
            // container must match its dtype/shape exactly. An ONNX file-region
            // length cannot resize that named tensor or change its budget.
            let located = init
                .external_data
                .iter()
                .any(|item| item.key == "location" && !item.value.is_empty());
            let declared_length = if located {
                init.external_data
                    .iter()
                    .find(|item| item.key == "length")
                    .and_then(|item| item.value.parse::<u64>().ok())
            } else {
                None
            };
            let bytes = declared_length
                .or_else(|| declared_geometry.map(|bytes| bytes as u64))
                .unwrap_or(0);
            totals.external = totals.external.saturating_add(bytes);
        } else {
            // Inline payloads are already counted by the graph file's own size,
            // but report them so a caller can tell the two apart.
            let bytes = if init.raw_data.is_empty() {
                declared_geometry.map_or(0, |bytes| bytes as u64)
            } else {
                init.raw_data.len() as u64
            };
            totals.inline = totals.inline.saturating_add(bytes);
        }
    }
    totals
}

/// Resolve all initializers, memory-mapping external data relative to
/// `model_dir`. `name_map` maps initializer names to the graph value ids
/// created by the [`graph_builder`](crate::graph_builder).
pub fn load_weights(
    model: &ModelProto,
    model_dir: &Path,
    name_map: &HashMap<String, ValueId>,
    limits: &crate::OnnxLoadLimits,
) -> Result<WeightStore, LoaderError> {
    load_weights_with_keyed_files(model, model_dir, name_map, &[], None, limits)
}

pub(crate) fn load_weights_with_keyed_files(
    model: &ModelProto,
    model_dir: &Path,
    name_map: &HashMap<String, ValueId>,
    files: &[crate::KeyedWeightFile],
    admission: Option<Arc<dyn ExternalMappingAdmission>>,
    limits: &crate::OnnxLoadLimits,
) -> Result<WeightStore, LoaderError> {
    // Public in-memory weight callers also receive aggregate typed-payload
    // admission before any inline initializer is materialized.
    crate::limits::InlineTensorBudget::for_model(model, limits)?;
    let mut store = admission.map_or_else(WeightStore::new, WeightStore::with_mapping_admission);
    load_weights_into_store(&mut store, model, model_dir, name_map, files, limits)?;
    Ok(store)
}

pub(crate) fn load_weights_into_store(
    store: &mut WeightStore,
    model: &ModelProto,
    model_dir: &Path,
    name_map: &HashMap<String, ValueId>,
    files: &[crate::KeyedWeightFile],
    _limits: &crate::OnnxLoadLimits,
) -> Result<(), LoaderError> {
    let mut keyed = crate::keyed_weights::KeyedWeights::load(files, store)?;
    let Some(graph) = model.graph.as_ref() else {
        return Ok(());
    };

    for init in &graph.initializer {
        let Some(&vid) = name_map.get(&init.name) else {
            // An initializer with no corresponding graph value: skip it. The
            // builder registers a value for every initializer, so this only
            // happens for malformed models.
            continue;
        };
        let weight = resolve_initializer(
            store,
            init,
            model_dir,
            (!files.is_empty()).then_some(&mut keyed),
        )?;
        store.insert_named_initializer(init.name.clone(), vid, weight)?;
    }

    keyed.finish()?;
    Ok(())
}

fn resolve_initializer(
    store: &mut WeightStore,
    init: &TensorProto,
    model_dir: &Path,
    keyed: Option<&mut crate::keyed_weights::KeyedWeights>,
) -> Result<WeightRef, LoaderError> {
    let dtype =
        DataType::from_onnx(init.data_type).ok_or_else(|| LoaderError::UnsupportedDataType {
            raw: init.data_type,
            context: format!("initializer {:?}", init.name),
        })?;
    let dims: Vec<usize> = init.dims.iter().map(|&dim| usize::try_from(dim).map_err(|_| {
        LoaderError::GraphBuild(format!(
            "initializer {:?}: dimension {dim} is invalid; supply nonnegative concrete dimensions", init.name
        ))
    })).collect::<Result<_, _>>()?;

    if init.data_location == tensor_proto::DataLocation::External as i32 {
        let fields = external_fields(init)?;
        if let Some(keyed) = keyed
            && fields.get("location").is_none_or(|value| value.is_empty())
        {
            for (&key, &value) in &fields {
                if match key {
                    "location" | "length" => false,
                    "offset" => !value.is_empty() && value != "0",
                    _ => true,
                } {
                    return Err(LoaderError::GraphBuild(format!(
                        "keyed external initializer {:?}: unsupported external_data {key}={value:?}; omit the byte location and offset and let the container supply them",
                        init.name
                    )));
                }
            }
            let weight = keyed.resolve(&init.name, dtype, dims)?;
            if let Some(length) = external_number(init, &fields, "length")?
                && let WeightRef::External { length: actual, .. } = weight
                && length != actual
            {
                return Err(LoaderError::GraphBuild(format!(
                    "keyed external initializer {:?}: declared length {length} differs from container length {actual}; omit or correct external_data length",
                    init.name
                )));
            }
            return Ok(weight);
        }
        let weight = ordinary_external_reference(init, dtype, dims, model_dir, &fields)?;
        let WeightRef::External {
            ref path,
            ref dims,
            offset,
            length,
            ..
        } = weight
        else {
            unreachable!()
        };
        store.mmap_file(path)?;
        // Validate the window lies within the mapped file (catches truncated or
        // mis-described external data early).
        if let Some(mmap) = store.mapped_file(path) {
            let end = offset.checked_add(length);
            if end.is_none_or(|e| e > mmap.mmap.len()) {
                return Err(LoaderError::Mmap(format!(
                    "external initializer {:?}: window [{offset}, {:?}) exceeds file {} ({} bytes)",
                    init.name,
                    end,
                    path.display(),
                    mmap.mmap.len()
                )));
            }
            validate_float6_tail(dtype, dims, &mmap.mmap[offset..offset + length], &init.name)?;
        }
        Ok(weight)
    } else {
        let data = tensor_data_from_proto(init, dtype, &dims)?;
        Ok(WeightRef::Inline(data.into()))
    }
}

pub(crate) fn external_initializer_reference(
    init: &TensorProto,
    dtype: DataType,
    dims: Vec<usize>,
    model_dir: &Path,
) -> Result<WeightRef, LoaderError> {
    let fields = external_fields(init)?;
    ordinary_external_reference(init, dtype, dims, model_dir, &fields)
}

fn external_fields(init: &TensorProto) -> Result<HashMap<&str, &str>, LoaderError> {
    let mut fields = HashMap::new();
    for field in &init.external_data {
        if fields
            .insert(field.key.as_str(), field.value.as_str())
            .is_some()
        {
            return Err(LoaderError::GraphBuild(format!(
                "external initializer {:?} repeats {:?}; supply each external_data key once",
                init.name, field.key
            )));
        }
    }
    Ok(fields)
}

fn external_number(
    init: &TensorProto,
    fields: &HashMap<&str, &str>,
    key: &str,
) -> Result<Option<usize>, LoaderError> {
    fields.get(key).map(|value| value.parse::<usize>().map_err(|_| {
        LoaderError::GraphBuild(format!(
            "external initializer {:?}: {key} {value:?} is not a nonnegative host-sized integer; repair external_data", init.name
        ))
    })).transpose()
}

fn ordinary_external_reference(
    init: &TensorProto,
    dtype: DataType,
    dims: Vec<usize>,
    model_dir: &Path,
    fields: &HashMap<&str, &str>,
) -> Result<WeightRef, LoaderError> {
    let location = fields.get("location").filter(|location| !location.is_empty()).ok_or_else(|| {
        LoaderError::GraphBuild(format!(
            "external initializer {:?} missing 'location'; supply a model-relative external_data location", init.name
        ))
    })?;
    let offset = external_number(init, fields, "offset")?.unwrap_or(0);
    let expected = TensorData::from_raw(dtype, dims.clone(), Vec::new())
        .checked_expected_bytes().ok_or_else(|| LoaderError::GraphBuild(format!(
            "external initializer {:?}: tensor geometry overflows for shape {dims:?} or dtype {dtype:?} has no bounded dense byte size; repair the descriptor", init.name
        )))?;
    let length = external_number(init, fields, "length")?.unwrap_or(expected);
    if matches!(dtype, DataType::String | DataType::Undefined)
        || length != expected
        || offset.checked_add(length).is_none()
    {
        return Err(LoaderError::GraphBuild(format!(
            "external initializer {:?}: length {length} does not describe {expected} numeric tensor bytes, or offset overflows; repair external_data",
            init.name
        )));
    }
    Ok(WeightRef::External {
        path: resolve_external_path(model_dir, location)?,
        offset,
        length,
        dtype,
        dims,
    })
}

/// Resolve nested graph initializers without putting graph-local ValueIds into
/// the root weight map. Mappings are shared by path; descriptors stay in scope.
pub(crate) fn validate_float6_tail(
    dtype: DataType,
    dims: &[usize],
    bytes: &[u8],
    name: &str,
) -> Result<(), LoaderError> {
    if dtype.is_float6()
        && onnx_runtime_ir::checked_numel(dims)
            .is_some_and(|count| dtype.has_invalid_float6_padding(count, bytes))
    {
        return Err(LoaderError::GraphBuild(format!(
            "external initializer {name:?} has nonzero FLOAT6 tail padding; clear the unused high bits of the final byte"
        )));
    }
    Ok(())
}

pub(crate) fn resolve_nested_weights(
    graph: &mut onnx_runtime_ir::Graph,
    model_dir: &Path,
    store: &mut WeightStore,
) -> Result<(), LoaderError> {
    fn body(
        graph: &mut onnx_runtime_ir::Graph,
        model_dir: &Path,
        store: &mut WeightStore,
    ) -> Result<(), LoaderError> {
        for (_, weight) in graph.initializers_mut() {
            let WeightRef::External {
                path,
                offset,
                length,
                dtype,
                dims,
            } = weight
            else {
                continue;
            };
            let relative = path.to_str().ok_or_else(|| LoaderError::GraphBuild(
                "nested initializer path is not representable as ONNX text; repair its location".into()
            ))?;
            let resolved = resolve_external_path(model_dir, relative)?;
            store.mmap_file(&resolved)?;
            let end = offset.checked_add(*length);
            if end.is_none_or(|end| {
                end > store
                    .mapped_file(&resolved)
                    .expect("external file was mapped before range validation")
                    .mmap
                    .len()
            }) {
                return Err(LoaderError::Mmap(format!(
                    "nested initializer {} window at {offset} with length {length} exceeds the external file; repair its descriptor",
                    resolved.display()
                )));
            }
            validate_float6_tail(
                *dtype,
                dims,
                &store
                    .mapped_file(&resolved)
                    .expect("external file was mapped before range validation")
                    .mmap[*offset..*offset + *length],
                relative,
            )?;
            *path = resolved;
        }
        resolve_nested_weights(graph, model_dir, store)
    }
    for child in graph.subgraph_values_mut() {
        body(child, model_dir, store)?;
    }
    for mut node in graph.nodes_mut() {
        for attribute in node.attributes_mut().values_mut() {
            match attribute {
                onnx_runtime_ir::Attribute::Graph(child) => body(child, model_dir, store)?,
                onnx_runtime_ir::Attribute::Graphs(children) => {
                    for child in children {
                        body(child, model_dir, store)?;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Join an external-data location onto `model_dir`, rejecting paths that can
/// escape the model directory.
fn resolve_external_path(model_dir: &Path, location: &str) -> Result<PathBuf, LoaderError> {
    guarded_join(model_dir, location).map_err(|reason| LoaderError::ExternalDataPath {
        path: location.to_string(),
        reason,
    })
}

/// Convert a `TensorProto`'s payload into an IR [`TensorData`] with raw
/// little-endian bytes (or string payloads for `STRING` tensors).
pub(crate) fn tensor_data_from_proto(
    proto: &TensorProto,
    dtype: DataType,
    dims: &[usize],
) -> Result<TensorData, LoaderError> {
    let mut td = TensorData::from_raw(dtype, dims.to_vec(), Vec::new());
    if !proto.name.is_empty() {
        td.name = Some(proto.name.clone());
    }

    if dtype == DataType::String {
        td.strings = proto.string_data.clone().into();
        if !proto.raw_data.is_empty() || td.checked_numel() != Some(td.strings.len()) {
            return Err(LoaderError::GraphBuild(format!(
                "STRING tensor {:?}: shape {dims:?} does not match {} byte-string elements or uses raw_data; supply one string_data element per tensor element",
                proto.name,
                td.strings.len()
            )));
        }
        return Ok(td);
    }

    // Prefer raw_data when present (the common, mmap-friendly encoding).
    if !proto.raw_data.is_empty() && dtype != DataType::Undefined {
        if dtype.is_float6()
            && (td.checked_expected_bytes() != Some(proto.raw_data.len())
                || td
                    .checked_numel()
                    .is_some_and(|count| dtype.has_invalid_float6_padding(count, &proto.raw_data)))
        {
            return Err(LoaderError::GraphBuild(format!(
                "FLOAT6 tensor {:?} with shape {dims:?} has an invalid raw_data length ({}) or nonzero tail padding; supply exactly ceil(6 × element count / 8) bytes with unused high bits zero",
                proto.name,
                proto.raw_data.len()
            )));
        }
        td.data = proto.raw_data.clone().into();
        return Ok(td);
    }

    // Otherwise serialise the type-specific repeated field to LE bytes.
    let data: Vec<u8> = match dtype {
        DataType::Undefined => {
            return Err(LoaderError::UnsupportedDataType {
                raw: 0,
                context: format!("tensor {:?}", proto.name),
            });
        }
        DataType::Float32 => proto
            .float_data
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        DataType::Float64 => proto
            .double_data
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        DataType::Complex64 => proto
            .float_data
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        DataType::Complex128 => proto
            .double_data
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        DataType::Int64 => proto
            .int64_data
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        DataType::Uint64 | DataType::Uint32 => proto
            .uint64_data
            .iter()
            .flat_map(|v| match dtype {
                DataType::Uint32 => (*v as u32).to_le_bytes().to_vec(),
                _ => v.to_le_bytes().to_vec(),
            })
            .collect(),
        DataType::Int32 => proto
            .int32_data
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        // Types packed into int32_data at a narrower width.
        DataType::Int16 | DataType::Uint16 | DataType::Float16 | DataType::BFloat16 => proto
            .int32_data
            .iter()
            .flat_map(|v| (*v as u16).to_le_bytes())
            .collect(),
        DataType::Int8 | DataType::Uint8 | DataType::Bool => {
            proto.int32_data.iter().map(|v| *v as u8).collect()
        }
        DataType::Float8E4M3FN
        | DataType::Float8E4M3FNUZ
        | DataType::Float8E5M2
        | DataType::Float8E5M2FNUZ
        | DataType::Float8E8M0
        | DataType::Int4
        | DataType::Uint4
        | DataType::Float4E2M1
        | DataType::Int2
        | DataType::Uint2 => proto.int32_data.iter().map(|v| *v as u8).collect(),
        DataType::Float6E2M3 | DataType::Float6E3M2 => {
            let size = td.checked_expected_bytes().ok_or_else(|| {
                LoaderError::GraphBuild(format!(
                    "FLOAT6 tensor {:?}: shape {dims:?} overflows storage; reduce the dimensions",
                    proto.name
                ))
            })?;
            if td.checked_numel() != Some(proto.int32_data.len()) {
                return Err(LoaderError::GraphBuild(format!(
                    "FLOAT6 tensor {:?}: shape {dims:?} does not match {} int32_data codes; supply one code per element",
                    proto.name,
                    proto.int32_data.len()
                )));
            }
            let mut packed = Vec::with_capacity(size);
            for group in proto.int32_data.chunks(4) {
                let mut word = 0u32;
                for (lane, &code) in group.iter().enumerate() {
                    if !(0..64).contains(&code) {
                        return Err(LoaderError::GraphBuild(format!(
                            "FLOAT6 tensor {:?}: int32_data code {code} is out of range; supply unsigned 6-bit codes (0..63)",
                            proto.name
                        )));
                    }
                    word |= (code as u32) << (lane * 6);
                }
                packed.extend_from_slice(&word.to_le_bytes()[..(group.len() * 6).div_ceil(8)]);
            }
            packed
        }
        DataType::String => unreachable!("STRING tensors returned above"),
    };
    td.data = data.into();
    Ok(td)
}

#[cfg(test)]
mod tests {
    #[test]
    fn compiled_base_owner_proof_rejects_equal_bytes_replacement_and_mapping_reopen() {
        use onnx_runtime_ir::{DataType, TensorData, WeightRef};
        let inline = WeightRef::Inline(
            TensorData::from_raw(DataType::Uint8, vec![4], vec![1, 2, 3, 4]).into(),
        );
        let same = inline.clone();
        let replacement = WeightRef::Inline(
            TensorData::from_raw(DataType::Uint8, vec![4], vec![1, 2, 3, 4]).into(),
        );
        let store = super::WeightStore::new();
        assert!(
            store
                .validate_shared_backing(&inline, &store, &same)
                .is_ok()
        );
        assert!(
            store
                .validate_shared_backing(&inline, &store, &replacement)
                .is_err()
        );
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("packed.bin");
        std::fs::write(&path, [1u8, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let mut original_store = super::WeightStore::new();
        original_store.mmap_file(&path).unwrap();
        let original = WeightRef::External {
            path: path.clone(),
            offset: 1,
            length: 4,
            dtype: DataType::Uint8,
            dims: vec![4],
        };
        assert!(
            original_store
                .validate_shared_backing(&original, &original_store, &original)
                .is_ok()
        );
        let mut reopened = super::WeightStore::new();
        reopened.mmap_file(&path).unwrap();
        assert!(
            original_store
                .validate_shared_backing(&original, &reopened, &original)
                .is_err(),
            "same path/span/equal bytes from another mmap must not count as same owner"
        );
        let shifted = WeightRef::External {
            path,
            offset: 2,
            length: 4,
            dtype: DataType::Uint8,
            dims: vec![4],
        };
        assert!(
            original_store
                .validate_shared_backing(&original, &original_store, &shifted)
                .is_err()
        );
    }
    #[derive(Debug)]
    struct TestMappingAdmission {
        active: Arc<std::sync::atomic::AtomicUsize>,
        action: std::sync::Mutex<Option<MappingAction>>,
    }
    #[derive(Debug)]
    enum MappingAction {
        Deny,
        Replace,
        Remove,
    }
    #[derive(Debug)]
    struct TestMappingLease(Arc<std::sync::atomic::AtomicUsize>);
    impl Drop for TestMappingLease {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }
    impl ExternalMappingAdmission for TestMappingAdmission {
        fn reserve(
            &self,
            path: &Path,
            bytes: u64,
        ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>>
        {
            assert_eq!(bytes, 8, "full file capacity includes unreferenced bytes");
            match self.action.lock().unwrap().take() {
                Some(MappingAction::Deny) => {
                    return Err(std::io::Error::other("capacity denied before payload open").into());
                }
                Some(MappingAction::Replace) => {
                    // Rename proves the descriptor was not opened earlier:
                    // mapping an earlier descriptor would still read the old inode.
                    let backup = path.with_extension("old");
                    std::fs::rename(path, &backup)?;
                    std::fs::write(path, [9_u8; 8])?;
                    std::fs::remove_file(backup)?;
                }
                Some(MappingAction::Remove) => std::fs::remove_file(path)?,
                None => {}
            }
            self.active.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(TestMappingLease(Arc::clone(&self.active))))
        }
    }
    fn admission_test_path(label: &str) -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "nxrt-mapping-{label}-{}-{stamp}.bin",
            std::process::id()
        ))
    }
    #[test]
    fn external_mapping_admits_before_open_and_shares_one_final_owner() {
        let path = admission_test_path("order");
        std::fs::write(&path, [1_u8; 8]).unwrap();
        let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let policy: Arc<dyn ExternalMappingAdmission> = Arc::new(TestMappingAdmission {
            active: Arc::clone(&active),
            action: std::sync::Mutex::new(Some(MappingAction::Replace)),
        });
        let mut store = WeightStore::with_mapping_admission(Arc::clone(&policy));
        store.map_external(&path).unwrap();
        let alias = path
            .parent()
            .unwrap()
            .join(".")
            .join(path.file_name().unwrap());
        store.map_external(&alias).unwrap();
        assert_eq!(store.checked_mapped_external_bytes().unwrap(), 8);
        assert_eq!(store.mapped_file(&path).unwrap().mmap.as_ref(), &[9_u8; 8]);
        assert_eq!(active.load(Ordering::SeqCst), 1);
        let source = Arc::new(store);
        let worker = Arc::clone(&source);
        drop(source);
        assert_eq!(active.load(Ordering::SeqCst), 1);
        assert!(worker.uses_mapping_admission(&policy));
        drop(worker);
        assert_eq!(active.load(Ordering::SeqCst), 0);
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn external_mapping_refusal_and_postgrant_io_failure_are_transactional() {
        let path = admission_test_path("retry");
        std::fs::write(&path, [1_u8; 8]).unwrap();
        let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let policy = Arc::new(TestMappingAdmission {
            active: Arc::clone(&active),
            action: std::sync::Mutex::new(Some(MappingAction::Deny)),
        });
        let mut store = WeightStore::with_mapping_admission(policy.clone());
        assert!(matches!(
            store.map_external(&path),
            Err(LoaderError::ExternalMappingAdmission { .. })
        ));
        assert_eq!(store.checked_mapped_external_bytes().unwrap(), 0);
        assert_eq!(active.load(Ordering::SeqCst), 0);
        *policy.action.lock().unwrap() = Some(MappingAction::Remove);
        assert!(matches!(
            store.map_external(&path),
            Err(LoaderError::ExternalMappingIo {
                operation: "open admitted payload",
                ..
            })
        ));
        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert_eq!(store.checked_mapped_external_bytes().unwrap(), 0);
        std::fs::write(&path, [2_u8; 8]).unwrap();
        store.map_external(&path).unwrap();
        assert_eq!(active.load(Ordering::SeqCst), 1);
        drop(store);
        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert!(checked_mapping_capacity(u64::MAX, 1).is_err());
        std::fs::remove_file(path).unwrap();
    }

    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn original_initializer_catalog_retains_inline_owner_without_a_graph() {
        let model = ModelProto {
            graph: Some(crate::proto::onnx::GraphProto {
                initializer: vec![TensorProto {
                    name: "original".into(),
                    dims: vec![2],
                    data_type: DataType::Float32.to_onnx(),
                    float_data: vec![1.0, 2.0],
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let store = Arc::new(
            load_weights(
                &model,
                Path::new("."),
                &HashMap::from([("original".into(), ValueId(0))]),
                &Default::default(),
            )
            .unwrap(),
        );
        let weak = Arc::downgrade(&store);
        let source = store.named_initializer("original").unwrap();
        let WeightRef::Inline(raw) = &store.weights[&ValueId(0)] else {
            panic!("inline source")
        };
        let pointer = raw.data.as_ptr();
        let WeightRef::Inline(retained) = source.weight() else {
            panic!("inline catalog")
        };
        assert!(Arc::ptr_eq(raw, retained));
        assert!(store.named_initializer("unknown").is_none());
        drop(store);
        drop(model);
        assert_eq!(source.bytes().unwrap().as_ptr(), pointer);
        assert_eq!(
            source.bytes().unwrap(),
            [1.0_f32.to_le_bytes(), 2.0_f32.to_le_bytes()].concat()
        );
        assert!(
            weak.upgrade().is_none(),
            "the source retains bytes, not the complete model catalog"
        );
        drop(source);
    }

    #[test]
    fn original_initializer_catalog_keeps_one_mapping_grant_until_last_handle() {
        let path = admission_test_path("named-source");
        std::fs::write(&path, [3_u8; 8]).unwrap();
        let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let policy = Arc::new(TestMappingAdmission {
            active: Arc::clone(&active),
            action: std::sync::Mutex::new(None),
        });
        let mut store = WeightStore::with_mapping_admission(policy);
        store.map_external(&path).unwrap();
        store
            .insert_named_initializer(
                "external".into(),
                ValueId(0),
                WeightRef::External {
                    path: path.clone(),
                    offset: 2,
                    length: 4,
                    dtype: DataType::Uint8,
                    dims: vec![4],
                },
            )
            .unwrap();
        let duplicate =
            WeightRef::Inline(TensorData::from_raw(DataType::Uint8, vec![1], vec![9]).into());
        assert!(
            store
                .insert_named_initializer("external".into(), ValueId(1), duplicate.clone())
                .unwrap_err()
                .to_string()
                .contains("unique root initializer")
        );
        assert!(
            store
                .insert_named_initializer("other".into(), ValueId(0), duplicate)
                .is_err()
        );
        let store = Arc::new(store);
        let first = store.named_initializer("external").unwrap();
        let second = first.clone();
        let pointer = first.bytes().unwrap().as_ptr();
        drop(store);
        drop(first);
        assert_eq!(active.load(Ordering::SeqCst), 1);
        assert_eq!(second.bytes().unwrap().as_ptr(), pointer);
        assert_eq!(second.bytes().unwrap(), &[3; 4]);
        drop(second);
        assert_eq!(active.load(Ordering::SeqCst), 0);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn retained_bytes_keep_only_their_map_grant_and_policy_after_store_drop() {
        let first_path = admission_test_path("retained-first");
        let second_path = admission_test_path("retained-second");
        std::fs::write(&first_path, [1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        std::fs::write(&second_path, [9_u8; 8]).unwrap();
        let active = Arc::new(AtomicUsize::new(0));
        let policy: Arc<dyn ExternalMappingAdmission> = Arc::new(TestMappingAdmission {
            active: active.clone(),
            action: std::sync::Mutex::new(None),
        });
        let weak_policy = Arc::downgrade(&policy);
        let mut store = WeightStore::with_mapping_admission(policy.clone());
        store.map_external(&first_path).unwrap();
        store.map_external(&second_path).unwrap();
        let weight = WeightRef::External {
            path: first_path.clone(),
            offset: 2,
            length: 3,
            dtype: DataType::Uint8,
            dims: vec![3],
        };
        let original_pointer = store.bytes(&weight).unwrap().as_ptr();
        let source = store.retained_bytes(&weight).unwrap();
        let (mapping_id, offset, len) = store.external_mmap_provenance(&weight).unwrap();
        assert_eq!(
            source.external_mmap_region(),
            Some(ExternalMmapRegion {
                mapping_id,
                offset,
                len,
            })
        );
        assert_eq!(
            source.as_ptr(),
            original_pointer,
            "retention must not copy or remap original bytes"
        );
        assert_eq!(active.load(Ordering::SeqCst), 2);
        assert!(
            WeightStore::new().retained_bytes(&weight).is_none(),
            "a descriptor cannot bypass mapping admission"
        );
        for (offset, length) in [(7, 3), (usize::MAX, 2)] {
            let invalid = WeightRef::External {
                path: first_path.clone(),
                offset,
                length,
                dtype: DataType::Uint8,
                dims: vec![length],
            };
            assert!(store.retained_bytes(&invalid).is_none());
        }
        let retained = source.clone();
        drop(source);
        drop(policy);
        drop(store);
        assert_eq!(
            active.load(Ordering::SeqCst),
            1,
            "unrelated mapping must retire while the source escapes"
        );
        assert!(
            weak_policy.upgrade().is_some(),
            "registration/policy must outlive the escaped grant"
        );
        #[cfg(unix)]
        std::fs::remove_file(&first_path).unwrap();
        std::fs::remove_file(second_path).unwrap();
        std::thread::spawn(move || {
            assert_eq!(retained.as_ref(), &[3, 4, 5]);
            drop(retained);
        })
        .join()
        .unwrap();
        #[cfg(not(unix))]
        std::fs::remove_file(&first_path).unwrap();
        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert!(weak_policy.upgrade().is_none());
    }

    #[test]
    fn seed_shared_external_mappings_deduplicates_mmap_and_admission_grant() {
        let path = admission_test_path("shared-seed");
        std::fs::write(&path, [7_u8; 8]).unwrap();
        let active = Arc::new(AtomicUsize::new(0));
        let policy: Arc<dyn ExternalMappingAdmission> = Arc::new(TestMappingAdmission {
            active: active.clone(),
            action: std::sync::Mutex::new(None),
        });
        let mut first = WeightStore::with_mapping_admission(policy.clone());
        first.map_external(&path).unwrap();
        assert_eq!(active.load(Ordering::SeqCst), 1);

        let mut second = WeightStore::with_mapping_admission(policy.clone());
        second.seed_shared_external_mappings_from(&first);
        second.map_external(&path).unwrap();
        assert_eq!(
            active.load(Ordering::SeqCst),
            1,
            "seeded sibling store must reuse the single admitted mmap without a second grant"
        );
        let id1 = first
            .retained_external_mappings()
            .next()
            .unwrap()
            .identity();
        let id2 = second
            .retained_external_mappings()
            .next()
            .unwrap()
            .identity();
        assert_eq!(id1, id2);

        drop(first);
        assert_eq!(active.load(Ordering::SeqCst), 1);
        drop(second);
        assert_eq!(active.load(Ordering::SeqCst), 0);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn keyed_placeholder_weight_bytes_come_from_geometry_not_file_region_length() {
        let mut tensor = TensorProto {
            name: "keyed".into(),
            data_type: DataType::Float32.to_onnx(),
            dims: vec![2, 3],
            data_location: tensor_proto::DataLocation::External as i32,
            external_data: vec![crate::proto::onnx::StringStringEntryProto {
                key: "length".into(),
                value: "1".into(),
            }],
            ..Default::default()
        };
        for location in [None, Some(""), Some("ordinary.bin")] {
            tensor.external_data.retain(|item| item.key != "location");
            if let Some(location) = location {
                tensor
                    .external_data
                    .push(crate::proto::onnx::StringStringEntryProto {
                        key: "location".into(),
                        value: location.into(),
                    });
            }
            let model = ModelProto {
                graph: Some(crate::proto::onnx::GraphProto {
                    initializer: vec![tensor.clone()],
                    ..Default::default()
                }),
                ..Default::default()
            };
            assert_eq!(
                referenced_weight_bytes(&model).external,
                if location == Some("ordinary.bin") {
                    1
                } else {
                    24
                }
            );
        }
    }

    #[test]
    fn float8_typed_data_preserves_each_byte() {
        let proto = TensorProto {
            data_type: DataType::Float8E4M3FN.to_onnx(),
            dims: vec![3],
            int32_data: vec![0x01, 0x7f, 0xff],
            ..Default::default()
        };

        let data =
            tensor_data_from_proto(&proto, DataType::Float8E4M3FN, &[3]).expect("tensor data");
        assert_eq!(data.data.as_slice(), [0x01, 0x7f, 0xff]);
    }

    #[test]
    fn four_bit_typed_data_preserves_packed_nibbles() {
        let proto = TensorProto {
            data_type: DataType::Int4.to_onnx(),
            dims: vec![3],
            // ONNX stores two values per int32_data entry: first in the low
            // nibble, second in the high nibble.
            int32_data: vec![0x21, 0x03],
            ..Default::default()
        };

        let data = tensor_data_from_proto(&proto, DataType::Int4, &[3]).expect("tensor data");
        assert_eq!(data.data.as_slice(), [0x21, 0x03]);
    }

    #[test]
    fn two_bit_typed_data_preserves_four_packed_elements_per_byte() {
        let proto = TensorProto {
            data_type: DataType::Int2.to_onnx(),
            dims: vec![5],
            // Elements are packed low-to-high in groups of four.
            int32_data: vec![0b11_10_01_00, 0b0000_0001],
            ..Default::default()
        };

        let data = tensor_data_from_proto(&proto, DataType::Int2, &[5]).expect("tensor data");
        assert_eq!(data.data.as_slice(), [0b11_10_01_00, 0b0000_0001]);
        assert_eq!(data.data.len(), DataType::Int2.storage_bytes(5));
    }

    #[test]
    fn float6_typed_codes_match_raw_bytes_and_validate_each_code() {
        for dtype in [DataType::Float6E2M3, DataType::Float6E3M2] {
            let mut proto = TensorProto {
                name: "W".into(),
                data_type: dtype.to_onnx(),
                dims: vec![5],
                int32_data: vec![36, 8, 12, 16, 63],
                ..Default::default()
            };
            let expected = [0x24, 0xc2, 0x40, 0x3f];
            assert_eq!(
                tensor_data_from_proto(&proto, dtype, &[5])
                    .unwrap()
                    .data
                    .as_slice(),
                expected
            );
            proto.int32_data[4] = 64;
            assert!(
                tensor_data_from_proto(&proto, dtype, &[5])
                    .unwrap_err()
                    .to_string()
                    .contains("unsigned 6-bit codes")
            );
            proto.int32_data.clear();
            assert!(
                tensor_data_from_proto(&proto, dtype, &[5])
                    .unwrap_err()
                    .to_string()
                    .contains("one code per element")
            );
            proto.raw_data = expected.to_vec();
            assert_eq!(
                tensor_data_from_proto(&proto, dtype, &[5])
                    .unwrap()
                    .data
                    .as_slice(),
                expected
            );
        }
    }

    #[test]
    fn float6_ordinary_external_maps_tail_bytes_without_repacking() {
        let dir = std::env::temp_dir();
        let name = format!("nxrt-float6-tail-{}.bin", std::process::id());
        let path = dir.join(&name);
        // Three codes use three bytes; only the last two bits of byte 3 are data.
        let packed = [0x81, 0xfb, 0x01];
        std::fs::write(&path, [0xff, packed[0], packed[1], packed[2]]).unwrap();
        for dtype in [DataType::Float6E2M3, DataType::Float6E3M2] {
            let mut proto = TensorProto {
                name: "tail".into(),
                data_type: dtype.to_onnx(),
                dims: vec![3],
                data_location: tensor_proto::DataLocation::External as i32,
                external_data: [
                    ("location", name.as_str()),
                    ("offset", "1"),
                    ("length", "3"),
                ]
                .into_iter()
                .map(|(key, value)| crate::proto::onnx::StringStringEntryProto {
                    key: key.into(),
                    value: value.into(),
                })
                .collect(),
                ..Default::default()
            };
            let mut store = WeightStore::new();
            let reference = resolve_initializer(&mut store, &proto, &dir, None).unwrap();
            let WeightRef::External {
                path: mapped,
                offset,
                length,
                ..
            } = &reference
            else {
                panic!("expected an mmap-backed ONNX weight");
            };
            assert_eq!((*offset, *length), (1, 3));
            assert_eq!(
                store.external_bytes(mapped, *offset, *length),
                Some(packed.as_slice())
            );
            proto.external_data[2].value = "2".into();
            let error = resolve_initializer(&mut store, &proto, &dir, None).unwrap_err();
            assert!(error.to_string().contains("3 numeric tensor bytes"));
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn external_initializer_rejects_geometry_overflow() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let model_dir = std::env::current_dir().expect("cwd").join("target");
        std::fs::create_dir_all(&model_dir).expect("create target");
        let file_name = format!(
            "overflowing-external-weight-{}-{stamp}.bin",
            std::process::id()
        );
        let path = model_dir.join(&file_name);
        std::fs::write(&path, [0u8]).expect("write external data");

        let initializer = TensorProto {
            name: "huge".to_string(),
            data_type: DataType::Float32.to_onnx(),
            dims: vec![i64::MAX, 3],
            external_data: vec![crate::proto::onnx::StringStringEntryProto {
                key: "location".to_string(),
                value: file_name,
            }],
            data_location: tensor_proto::DataLocation::External as i32,
            ..Default::default()
        };
        let mut store = WeightStore::new();
        let error = resolve_initializer(&mut store, &initializer, &model_dir, None)
            .expect_err("overflowing external tensor geometry must be rejected");
        assert!(
            matches!(error, LoaderError::GraphBuild(message) if message.contains("geometry overflows"))
        );

        drop(store);
        std::fs::remove_file(path).expect("remove external data");
    }

    #[test]
    fn unreferenced_external_bytes_reports_an_orphaned_blob_prefix() {
        // The failure this guards is silent: a blob that carries a superseded
        // generation of weights still loads and still produces byte-identical
        // output, so the only symptom is a file twice the size it should be.
        // `qwen14b-zp` carried 8.32 GB of exactly this (50.02% of the blob) for
        // months, and before #856 it made the runtime believe the model was
        // 2.00x larger than it is (#853).
        //
        // The control that matters is the *nonzero* case: a check that only
        // ever returns 0 on a healthy model proves nothing, so this maps a file
        // whose second half is referenced and whose first half is not, and
        // asserts the dead prefix is reported exactly.
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let model_dir = std::env::current_dir().expect("cwd").join("target");
        std::fs::create_dir_all(&model_dir).expect("create target");
        let file_name = format!("orphaned-prefix-blob-{}-{stamp}.bin", std::process::id());
        let path = model_dir.join(&file_name);

        // 256 bytes on disk; only the last 128 are referenced.
        const BLOB_LEN: usize = 256;
        const LIVE_LEN: usize = 128;
        std::fs::write(&path, vec![0u8; BLOB_LEN]).expect("write external data");

        let initializer = TensorProto {
            name: "live".to_string(),
            data_type: DataType::Uint8.to_onnx(),
            dims: vec![LIVE_LEN as i64],
            external_data: vec![
                crate::proto::onnx::StringStringEntryProto {
                    key: "location".to_string(),
                    value: file_name,
                },
                crate::proto::onnx::StringStringEntryProto {
                    key: "offset".to_string(),
                    value: LIVE_LEN.to_string(),
                },
                crate::proto::onnx::StringStringEntryProto {
                    key: "length".to_string(),
                    value: LIVE_LEN.to_string(),
                },
            ],
            data_location: tensor_proto::DataLocation::External as i32,
            ..Default::default()
        };

        let mut store = WeightStore::new();
        resolve_initializer(&mut store, &initializer, &model_dir, None)
            .expect("resolve live tensor");

        let model = ModelProto {
            graph: Some(crate::proto::onnx::GraphProto {
                initializer: vec![initializer],
                ..Default::default()
            }),
            ..Default::default()
        };
        let referenced = referenced_weight_bytes(&model);

        assert_eq!(referenced.external, LIVE_LEN as u64);
        assert_eq!(store.mapped_external_bytes(), BLOB_LEN as u64);
        assert_eq!(
            store.unreferenced_external_bytes(&referenced),
            (BLOB_LEN - LIVE_LEN) as u64,
            "the orphaned prefix must be reported, not rounded away"
        );

        drop(store);
        std::fs::remove_file(path).expect("remove external data");
    }

    #[test]
    fn unreferenced_external_bytes_is_zero_for_a_fully_referenced_blob() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let model_dir = std::env::current_dir().expect("cwd").join("target");
        std::fs::create_dir_all(&model_dir).expect("create target");
        let file_name = format!("packed-blob-{}-{stamp}.bin", std::process::id());
        let path = model_dir.join(&file_name);

        const BLOB_LEN: usize = 128;
        std::fs::write(&path, vec![0u8; BLOB_LEN]).expect("write external data");

        let initializer = TensorProto {
            name: "live".to_string(),
            data_type: DataType::Uint8.to_onnx(),
            dims: vec![BLOB_LEN as i64],
            external_data: vec![
                crate::proto::onnx::StringStringEntryProto {
                    key: "location".to_string(),
                    value: file_name,
                },
                crate::proto::onnx::StringStringEntryProto {
                    key: "offset".to_string(),
                    value: "0".to_string(),
                },
                crate::proto::onnx::StringStringEntryProto {
                    key: "length".to_string(),
                    value: BLOB_LEN.to_string(),
                },
            ],
            data_location: tensor_proto::DataLocation::External as i32,
            ..Default::default()
        };

        let mut store = WeightStore::new();
        resolve_initializer(&mut store, &initializer, &model_dir, None)
            .expect("resolve live tensor");

        let model = ModelProto {
            graph: Some(crate::proto::onnx::GraphProto {
                initializer: vec![initializer],
                ..Default::default()
            }),
            ..Default::default()
        };

        assert_eq!(
            store.unreferenced_external_bytes(&referenced_weight_bytes(&model)),
            0
        );

        drop(store);
        std::fs::remove_file(path).expect("remove external data");
    }

    #[test]
    fn float8e8m0_typed_data_preserves_each_byte() {
        let proto = TensorProto {
            data_type: DataType::Float8E8M0.to_onnx(),
            dims: vec![2],
            int32_data: vec![0x7f, 0xff],
            ..Default::default()
        };

        let data = tensor_data_from_proto(&proto, DataType::Float8E8M0, &[2]).expect("tensor data");
        assert_eq!(data.data.as_slice(), [0x7f, 0xff]);
    }

    fn external_weight(path: PathBuf, length: usize, dims: Vec<usize>) -> WeightRef {
        WeightRef::External {
            path,
            offset: 16,
            length,
            dtype: DataType::Uint8,
            dims,
        }
    }

    #[test]
    fn expert_catalog_uniform_ranges_preserve_flat_shape_and_bound_expansion() {
        let experts = 1_000_000usize;
        let layout = ExpertTensorLayout {
            version: 1,
            source_shape: vec![experts * 2],
            experts,
            rows_per_expert: 1,
            storage_elements_per_row: 2,
            order: ExpertStorageOrder::ExpertMajor,
            quantization: None,
        };
        let weight = external_weight(
            PathBuf::from("declaration-only.bin"),
            experts * 2,
            vec![experts * 2],
        );
        let catalog = WeightRegionCatalog::classify(&weight, layout.clone());
        assert!(catalog.is_pageable());
        assert_eq!(
            catalog.region(experts - 1),
            Some(ExpertWeightRegion {
                expert: experts - 1,
                offset: 16 + (experts - 1) * 2,
                len: 2,
            })
        );
        assert!(catalog.region(experts).is_none());
        let overflow = ExpertTensorLayout {
            source_shape: vec![usize::MAX, 2],
            experts: usize::MAX,
            rows_per_expert: 1,
            storage_elements_per_row: 2,
            ..layout.clone()
        };
        let overflow_weight =
            external_weight("overflow.bin".into(), 0, overflow.source_shape.clone());
        assert!(
            matches!(WeightRegionCatalog::classify(&overflow_weight, overflow).pageability(),
            Pageability::NonPageable(NonPageableReason::Range(message)) if message.contains("overflow"))
        );
        // Both logical products overflow while physical UINT2 bytes still fit.
        // This specifically rejects treating None == None as equal geometry;
        // later byte-count/endpoint checks alone would accept this declaration.
        let experts = 1usize << (usize::BITS - 2);
        let narrow_overflow = ExpertTensorLayout {
            source_shape: vec![experts, 4],
            experts,
            rows_per_expert: 1,
            storage_elements_per_row: 4,
            ..layout.clone()
        };
        let narrow_weight = WeightRef::External {
            path: "uint2-overflow.bin".into(),
            offset: 0,
            length: experts,
            dtype: DataType::Uint2,
            dims: narrow_overflow.source_shape.clone(),
        };
        assert!(
            matches!(WeightRegionCatalog::classify(&narrow_weight, narrow_overflow).pageability(),
            Pageability::NonPageable(NonPageableReason::Range(message)) if message.contains("overflow"))
        );
        let mut inconsistent = layout;
        inconsistent.rows_per_expert = 2;
        assert!(matches!(
            WeightRegionCatalog::classify(&weight, inconsistent).pageability(),
            Pageability::NonPageable(NonPageableReason::Range(_))
        ));
    }

    #[test]
    fn expert_catalog_subbyte_partition_requires_actual_byte_boundaries() {
        let layout = ExpertTensorLayout {
            version: 1,
            source_shape: vec![6],
            experts: 2,
            rows_per_expert: 1,
            storage_elements_per_row: 3,
            order: ExpertStorageOrder::ExpertMajor,
            quantization: None,
        };
        // Two three-nibble experts share a byte. Even a padded declaration or
        // oversized mapped view cannot turn that nibble boundary into a byte.
        for length in [3, 4] {
            let weight = WeightRef::External {
                path: "u4.bin".into(),
                offset: 0,
                length,
                dtype: DataType::Uint4,
                dims: vec![6],
            };
            assert!(
                matches!(WeightRegionCatalog::classify(&weight, layout.clone()).pageability(),
                Pageability::NonPageable(NonPageableReason::Range(message)) if message.contains("byte boundaries"))
            );
            assert!(
                !WeightRegionCatalog::for_mapped_tensor_view(
                    DataType::Uint4,
                    &[6],
                    length,
                    layout.clone()
                )
                .is_pageable()
            );
        }
        let single = ExpertTensorLayout {
            source_shape: vec![3],
            experts: 1,
            ..layout
        };
        assert!(
            WeightRegionCatalog::for_mapped_tensor_view(DataType::Uint4, &[3], 2, single)
                .is_pageable()
        );
        for dtype in [DataType::Float6E2M3, DataType::Float6E3M2] {
            for experts in [2, 3] {
                let shape = vec![experts];
                let layout = ExpertTensorLayout {
                    version: 1,
                    source_shape: shape.clone(),
                    experts,
                    rows_per_expert: 1,
                    storage_elements_per_row: 1,
                    order: ExpertStorageOrder::ExpertMajor,
                    quantization: None,
                };
                let bytes = dtype.checked_storage_bytes(experts).unwrap();
                assert!(
                    matches!(WeightRegionCatalog::for_mapped_tensor_view(dtype, &shape, bytes, layout).pageability(),
                    Pageability::NonPageable(NonPageableReason::Range(message)) if message.contains("byte boundaries"))
                );
            }
            for (experts, elements) in [(1, 1), (2, 4)] {
                let shape = vec![experts, elements];
                let layout = ExpertTensorLayout {
                    version: 1,
                    source_shape: shape.clone(),
                    experts,
                    rows_per_expert: 1,
                    storage_elements_per_row: elements,
                    order: ExpertStorageOrder::ExpertMajor,
                    quantization: None,
                };
                assert!(
                    WeightRegionCatalog::for_mapped_tensor_view(
                        dtype,
                        &shape,
                        dtype.checked_storage_bytes(experts * elements).unwrap(),
                        layout
                    )
                    .is_pageable()
                );
            }
        }
    }

    #[test]
    fn expert_catalog_backing_and_ambiguity_are_independent_ordered_proofs() {
        let layout = expert_layout(ExpertStorageOrder::ExpertMajor);
        let weight = external_weight(PathBuf::from("unmapped-bank.bin"), 24, vec![3, 2, 4]);
        let store = WeightStore::new();
        let absent = store
            .expert_region_catalog(&weight, vec![layout.clone()])
            .unwrap();
        assert_eq!(
            absent.pageability(),
            &Pageability::NonPageable(NonPageableReason::UnavailableBacking)
        );
        let mut other = layout.clone();
        other.quantization = Some(ExpertQuantization {
            bits: 4,
            block_size: 32,
            blocks_per_row: 1,
        });
        let a = store
            .expert_region_catalog(&weight, vec![layout.clone(), other.clone(), layout.clone()])
            .unwrap();
        let b = store
            .expert_region_catalog(&weight, vec![other, layout])
            .unwrap();
        assert_eq!(a.layout(), b.layout());
        assert_eq!(a.pageability(), b.pageability());
        assert!(
            matches!(a.pageability(), Pageability::NonPageable(NonPageableReason::AmbiguousLayouts(facts)) if facts.len() == 2)
        );
        assert!(a.region(0).is_none());
    }

    fn expert_layout(order: ExpertStorageOrder) -> ExpertTensorLayout {
        ExpertTensorLayout {
            version: 1,
            source_shape: vec![3, 2, 4],
            experts: 3,
            rows_per_expert: 2,
            storage_elements_per_row: 4,
            order,
            quantization: Some(ExpertQuantization {
                bits: 4,
                block_size: 16,
                blocks_per_row: 1,
            }),
        }
    }

    #[test]
    fn expert_major_external_tensor_catalogs_contiguous_ranges() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path = std::env::current_dir()
            .expect("cwd")
            .join("target")
            .join(format!(
                "weight-region-catalog-{}-{stamp}.bin",
                std::process::id()
            ));
        std::fs::create_dir_all(path.parent().expect("parent")).expect("create target");
        let mut bytes = vec![0u8; 40];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = index as u8;
        }
        std::fs::write(&path, &bytes).expect("write external data");

        let weight = external_weight(path.clone(), 24, vec![3, 2, 4]);
        let catalog =
            WeightRegionCatalog::classify(&weight, expert_layout(ExpertStorageOrder::ExpertMajor));
        assert_eq!(catalog.pageability(), &Pageability::Pageable);
        assert_eq!(catalog.mapped_bytes(), 24);
        assert_eq!(
            catalog.region(1),
            Some(ExpertWeightRegion {
                expert: 1,
                offset: 24,
                len: 8,
            })
        );

        let mut store = WeightStore::new();
        store.map_external(&path).expect("map external data");
        assert_eq!(store.expert_region_bytes(&catalog, 1), Some(&bytes[24..32]));
        drop(store);
        std::fs::remove_file(path).expect("remove external data");
    }

    #[test]
    fn interleaved_external_tensor_is_non_pageable_without_error() {
        let weight = external_weight(PathBuf::from("weights.bin"), 24, vec![3, 2, 4]);
        let catalog =
            WeightRegionCatalog::classify(&weight, expert_layout(ExpertStorageOrder::Interleaved));
        assert_eq!(
            catalog.pageability(),
            &Pageability::NonPageable(NonPageableReason::NotExpertMajor)
        );
        assert!(catalog.region(0).is_none());
    }

    #[test]
    fn catalog_range_math_rejects_zero_masked_overflow_and_isize_excess() {
        let overflow = ExpertTensorLayout {
            version: 1,
            source_shape: vec![0, usize::MAX, 2],
            experts: 0,
            rows_per_expert: usize::MAX,
            storage_elements_per_row: 2,
            order: ExpertStorageOrder::ExpertMajor,
            quantization: None,
        };
        let weight = external_weight(PathBuf::from("weights.bin"), 0, vec![0, usize::MAX, 2]);
        assert!(matches!(
            WeightRegionCatalog::classify(&weight, overflow).pageability(),
            Pageability::NonPageable(NonPageableReason::Range(message))
                if message.contains("overflow")
        ));

        assert!(
            checked_range(0, isize::MAX as usize + 1, "range")
                .unwrap_err()
                .to_string()
                .contains("isize::MAX")
        );

        let endpoint = WeightRef::External {
            path: PathBuf::from("weights.bin"),
            offset: isize::MAX as usize,
            length: 1,
            dtype: DataType::Uint8,
            dims: vec![1, 1, 1],
        };
        let layout = ExpertTensorLayout {
            version: 1,
            source_shape: vec![1, 1, 1],
            experts: 1,
            rows_per_expert: 1,
            storage_elements_per_row: 1,
            order: ExpertStorageOrder::ExpertMajor,
            quantization: None,
        };
        assert!(matches!(
            WeightRegionCatalog::classify(&endpoint, layout).pageability(),
            Pageability::NonPageable(NonPageableReason::Range(message))
                if message.contains("endpoint")
        ));
    }

    #[test]
    fn qmoe_expert_tensor_layout_rejects_non_rank3_dims() {
        assert_eq!(qmoe_expert_tensor_layout(4, 32, 2, &[8, 16]), None);
        assert_eq!(qmoe_expert_tensor_layout(4, 32, 2, &[8, 16, 4, 2]), None);
        assert_eq!(qmoe_expert_tensor_layout(4, 32, 2, &[]), None);
    }

    #[test]
    fn qmoe_expert_tensor_layout_populates_expert_major_fields_for_rank3_dims() {
        let layout = qmoe_expert_tensor_layout(4, 32, 3, &[8, 16, 24])
            .expect("rank-3 dims must derive a layout");
        assert_eq!(layout.version, 1);
        assert_eq!(layout.experts, 8);
        assert_eq!(layout.rows_per_expert, 16);
        assert_eq!(layout.storage_elements_per_row, 24);
        assert_eq!(layout.order, ExpertStorageOrder::ExpertMajor);
        assert_eq!(
            layout.quantization,
            Some(ExpertQuantization {
                bits: 4,
                block_size: 32,
                blocks_per_row: 3,
            })
        );
    }

    #[test]
    fn qmoe_expert_tensor_layout_classifies_as_pageable_and_partitions_the_bank() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::current_dir().expect("cwd").join("target");
        std::fs::create_dir_all(&dir).expect("create target");
        let path = dir.join(format!(
            "qmoe-expert-region-catalog-{}-{stamp}.bin",
            std::process::id()
        ));
        // 4 experts * 16 rows * 24 storage elements (Uint8) per row.
        let tensor_len = 4 * 16 * 24;
        std::fs::write(&path, vec![0u8; tensor_len]).expect("write external data");

        let weight = WeightRef::External {
            path,
            offset: 0,
            length: tensor_len,
            dtype: DataType::Uint8,
            dims: vec![4, 16, 24],
        };
        let layout = qmoe_expert_tensor_layout(4, 32, 3, weight.dims())
            .expect("rank-3 dims must derive a layout");
        let catalog = WeightRegionCatalog::classify(&weight, layout);
        assert!(catalog.is_pageable());

        // Regions exactly partition the tensor: contiguous, non-overlapping,
        // and covering exactly `tensor_len` bytes across the 4 experts.
        let mut expected_offset = 0usize;
        let per_expert_len = 16 * 24;
        for expert in 0..4 {
            let range = catalog
                .relative_range(expert)
                .unwrap_or_else(|| panic!("expert {expert} must have a region"));
            assert_eq!(range.start, expected_offset);
            assert_eq!(range.end, expected_offset + per_expert_len);
            expected_offset = range.end;
        }
        assert_eq!(expected_offset, tensor_len);
        assert!(catalog.region(4).is_none());

        std::fs::remove_file(weight_path_for_test(&catalog)).ok();
    }

    /// Test-only helper: re-derive the external file path a catalog built in
    /// this module's own tests was classified from, so the test can clean up
    /// after itself without threading the path through every assertion.
    fn weight_path_for_test(catalog: &WeightRegionCatalog) -> PathBuf {
        catalog.path().map(Path::to_path_buf).unwrap_or_default()
    }

    #[test]
    fn qmoe_expert_tensor_layout_rejects_inline_tensor_with_reason() {
        let inline = WeightRef::Inline(
            TensorData::from_raw(DataType::Uint8, vec![2, 4, 8], vec![0u8; 2 * 4 * 8]).into(),
        );
        let layout = qmoe_expert_tensor_layout(4, 32, 1, inline.dims())
            .expect("rank-3 dims must derive a layout");
        let catalog = WeightRegionCatalog::classify(&inline, layout);
        assert!(!catalog.is_pageable());
        assert_eq!(
            catalog.pageability(),
            &Pageability::NonPageable(NonPageableReason::InlineTensor)
        );
    }
}
