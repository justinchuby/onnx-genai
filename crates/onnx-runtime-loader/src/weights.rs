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
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use memmap2::{Mmap, MmapOptions};
use onnx_runtime_ir::{DataType, TensorByteStorage, TensorBytes, TensorData, ValueId, WeightRef};

use crate::proto::onnx::{ModelProto, TensorProto, tensor_proto};
use crate::{LoaderError, pathsafe::guarded_join};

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
}

#[derive(Debug)]
struct MappedFile {
    id: usize,
    mmap: Mmap,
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
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| {
            LoaderError::Mmap(
                "external mmap identity space exhausted; restart after releasing mappings".into(),
            )
        })?;
    Ok(Arc::new(MappedFile {
        id,
        mmap,
        _opened_source: source_owner,
        _lease: mapping_lease,
        _admission: policy_owner,
    }))
}

static NEXT_MAPPING_ID: AtomicUsize = AtomicUsize::new(1);

impl WeightStore {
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
        self.mmaps
            .get(
                self.mapping_aliases
                    .get(path)
                    .map_or(path, PathBuf::as_path),
            )
            .map(Arc::as_ref)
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

/// Quantization geometry needed to interpret one expert's packed tensor slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ExpertQuantization {
    /// Number of quantized weight bits per logical value.
    pub bits: usize,
    /// Number of logical input values sharing one scale/zero-point block.
    pub block_size: usize,
    /// Number of quantization blocks represented by each tensor row.
    pub blocks_per_row: usize,
}

/// Physical storage order declared by the model/package layout descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExpertStorageOrder {
    /// All rows for expert 0, then all rows for expert 1, and so on.
    ExpertMajor,
    /// Expert rows are interleaved and therefore cannot be represented by one range.
    Interleaved,
}

/// Compact layout descriptor used to derive expert byte ranges.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ExpertTensorLayout {
    /// Mandatory layout contract version. Phase 1 supports version 1.
    pub version: u32,
    /// Exact stored tensor shape; physical partitioning does not imply rank three.
    pub source_shape: Vec<usize>,
    pub experts: usize,
    pub rows_per_expert: usize,
    /// Stored elements per row (packed bytes for a `Uint8` weight tensor).
    pub storage_elements_per_row: usize,
    pub order: ExpertStorageOrder,
    pub quantization: Option<ExpertQuantization>,
}

/// Why an external tensor cannot use the expert paging path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NonPageableReason {
    /// Conflicting consumers do not establish one physical partition contract.
    AmbiguousLayouts(Vec<ExpertTensorLayout>),
    /// The declaration has no live mapping covering its entire declared extent.
    UnavailableBacking,

    InlineTensor,
    UnresolvedInitializer,
    UnsupportedLayoutVersion(u32),
    NotExpertMajor,
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    InvalidQuantization(String),
    Range(String),
    ExternalLengthMismatch {
        expected: usize,
        actual: usize,
    },
}

/// Pageability classification. Non-pageable tensors remain valid and use the
/// existing resident/materializing execution path. Unresolved initializer
/// declarations require storage binding before either execution path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pageability {
    Pageable,
    NonPageable(NonPageableReason),
}

/// One expert's contiguous byte window in an external initializer mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertWeightRegion {
    pub expert: usize,
    /// Absolute byte offset in the external-data file.
    pub offset: usize,
    pub len: usize,
}

/// Validated uniform expert geometry over a weight declaration.
/// [`Self::for_backed_layouts`] additionally validates the backing extent at
/// discovery. This metadata retains no mapping owner, residency or admission;
/// range consumers must retain their actual WeightStore/WeightHandle owners.
///
/// A pageable catalog guarantees that each expert is represented by one
/// overflow-checked external byte range. The quantization metadata is retained
/// so a kernel can decode one range without inspecting or materializing peers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightRegionCatalog {
    path: Option<PathBuf>,
    tensor_offset: usize,
    tensor_len: usize,
    dtype: DataType,
    layout: ExpertTensorLayout,
    bytes_per_expert: usize,
    pageability: Pageability,
}

impl WeightRegionCatalog {
    /// Merge cold consumer declarations deterministically, then require an
    /// actual mapping extent at discovery. Only a pageable result passed both
    /// checks. The returned metadata retains no owner, residency or admission.
    pub fn for_backed_layouts(
        weight: &WeightRef,
        mut layouts: Vec<ExpertTensorLayout>,
        store: &WeightStore,
    ) -> Option<Self> {
        layouts.sort();
        layouts.dedup();
        let layout = layouts.first()?.clone();
        let mut catalog = Self::classify(weight, layout);
        if layouts.len() > 1 {
            catalog.bytes_per_expert = 0;
            catalog.pageability =
                Pageability::NonPageable(NonPageableReason::AmbiguousLayouts(layouts));
        } else if catalog.is_pageable() && store.external_mmap_provenance(weight).is_none() {
            catalog.bytes_per_expert = 0;
            catalog.pageability = Pageability::NonPageable(NonPageableReason::UnavailableBacking);
        }
        Some(catalog)
    }

    /// Classify a declaration using an explicit model/package layout descriptor.
    /// This does not establish a live backing owner or mapping extent.
    ///
    /// Invalid or non-expert-major layouts produce a non-pageable catalog rather
    /// than failing model load; callers must fall back to the resident path.
    pub fn classify(weight: &WeightRef, layout: ExpertTensorLayout) -> Self {
        let dtype = weight.dtype();
        let dims = weight.dims();
        let (path, tensor_offset, tensor_len) = match weight {
            WeightRef::Unresolved { .. } => {
                return Self::non_pageable(
                    None,
                    0,
                    0,
                    dtype,
                    layout,
                    NonPageableReason::UnresolvedInitializer,
                );
            }
            WeightRef::Inline(tensor) => {
                return Self::non_pageable(
                    None,
                    0,
                    tensor.data.len(),
                    dtype,
                    layout,
                    NonPageableReason::InlineTensor,
                );
            }

            WeightRef::External {
                path,
                offset,
                length,
                ..
            } => (Some(path.clone()), *offset, *length),
        };

        if layout.version != 1 {
            return Self::non_pageable(
                path,
                tensor_offset,
                tensor_len,
                dtype,
                layout.clone(),
                NonPageableReason::UnsupportedLayoutVersion(layout.version),
            );
        }
        if layout.order != ExpertStorageOrder::ExpertMajor {
            return Self::non_pageable(
                path,
                tensor_offset,
                tensor_len,
                dtype,
                layout,
                NonPageableReason::NotExpertMajor,
            );
        }
        let expected_shape = layout.source_shape.clone();
        if dims != expected_shape {
            return Self::non_pageable(
                path,
                tensor_offset,
                tensor_len,
                dtype,
                layout,
                NonPageableReason::ShapeMismatch {
                    expected: expected_shape,
                    actual: dims.to_vec(),
                },
            );
        }
        if let Some(quantization) = layout.quantization
            && (!matches!(quantization.bits, 1 | 2 | 4 | 8)
                || quantization.block_size == 0
                || quantization.blocks_per_row == 0)
        {
            return Self::non_pageable(
                path,
                tensor_offset,
                tensor_len,
                dtype,
                layout,
                NonPageableReason::InvalidQuantization(format!(
                    "bits={}, block_size={}, blocks_per_row={}",
                    quantization.bits, quantization.block_size, quantization.blocks_per_row
                )),
            );
        }

        let elements_per_expert = match checked_product(
            &[layout.rows_per_expert, layout.storage_elements_per_row],
            "per-expert element count",
        ) {
            Ok(value) => value,
            Err(error) => {
                return Self::non_pageable(
                    path,
                    tensor_offset,
                    tensor_len,
                    dtype,
                    layout,
                    NonPageableReason::Range(error.to_string()),
                );
            }
        };
        // Independently addressable experts must start at real byte boundaries.
        // Whole-byte length equality alone misses six-bit formats (two one-
        // element experts occupy two bytes but expert 1 starts at bit six).
        if layout.experts > 1
            && dtype.is_sub_byte()
            && !((elements_per_expert % 8) * dtype.bit_size()).is_multiple_of(8)
        {
            return Self::non_pageable(path, tensor_offset, tensor_len, dtype, layout,
                NonPageableReason::Range("expert partitions do not align with the source tensor's physical byte boundaries".into()));
        }
        let source_elements = match checked_product(dims, "source shape element count") {
            Ok(value) => value,
            Err(error) => {
                return Self::non_pageable(
                    path,
                    tensor_offset,
                    tensor_len,
                    dtype,
                    layout,
                    NonPageableReason::Range(error.to_string()),
                );
            }
        };
        let partition_elements = match layout.experts.checked_mul(elements_per_expert) {
            Some(value) => value,
            None => {
                return Self::non_pageable(
                    path,
                    tensor_offset,
                    tensor_len,
                    dtype,
                    layout,
                    NonPageableReason::Range("expert tensor element count overflow".into()),
                );
            }
        };
        if source_elements != partition_elements {
            return Self::non_pageable(
                path,
                tensor_offset,
                tensor_len,
                dtype,
                layout,
                NonPageableReason::Range(
                    "source shape element count contradicts expert partition geometry".into(),
                ),
            );
        }
        let bytes_per_expert =
            match checked_storage_byte_count(dtype, elements_per_expert, "per-expert byte count") {
                Ok(value) => value,
                Err(error) => {
                    return Self::non_pageable(
                        path,
                        tensor_offset,
                        tensor_len,
                        dtype,
                        layout,
                        NonPageableReason::Range(error.to_string()),
                    );
                }
            };
        let expected_len = match checked_byte_count(
            layout.experts,
            bytes_per_expert,
            "expert tensor byte count",
        ) {
            Ok(value) => value,
            Err(error) => {
                return Self::non_pageable(
                    path,
                    tensor_offset,
                    tensor_len,
                    dtype,
                    layout,
                    NonPageableReason::Range(error.to_string()),
                );
            }
        };
        let source_bytes =
            match checked_storage_byte_count(dtype, source_elements, "source tensor byte count") {
                Ok(value) => value,
                Err(error) => {
                    return Self::non_pageable(
                        path,
                        tensor_offset,
                        tensor_len,
                        dtype,
                        layout,
                        NonPageableReason::Range(error.to_string()),
                    );
                }
            };
        if source_bytes != expected_len {
            return Self::non_pageable(path, tensor_offset, tensor_len, dtype, layout,
                NonPageableReason::Range("expert partitions do not align with the source tensor's physical byte boundaries".into()));
        }
        if expected_len != tensor_len {
            return Self::non_pageable(
                path,
                tensor_offset,
                tensor_len,
                dtype,
                layout,
                NonPageableReason::ExternalLengthMismatch {
                    expected: expected_len,
                    actual: tensor_len,
                },
            );
        }
        let _tensor_end = match tensor_offset.checked_add(tensor_len) {
            Some(end) if end <= isize::MAX as usize => end,
            Some(_) => {
                return Self::non_pageable(
                    path,
                    tensor_offset,
                    tensor_len,
                    dtype,
                    layout,
                    NonPageableReason::Range(
                        "expert tensor absolute endpoint exceeds isize::MAX".into(),
                    ),
                );
            }
            None => {
                return Self::non_pageable(
                    path,
                    tensor_offset,
                    tensor_len,
                    dtype,
                    layout,
                    NonPageableReason::Range("expert tensor absolute endpoint overflow".into()),
                );
            }
        };

        Self {
            path,
            tensor_offset,
            tensor_len,
            dtype,
            layout,
            bytes_per_expert,
            pageability: Pageability::Pageable,
        }
    }

    /// Build relative expert ranges for a tensor view that the caller has
    /// already established aliases an external mmap initializer.
    ///
    /// This is the kernel-boundary counterpart to [`classify`](Self::classify):
    /// it cannot re-borrow through [`WeightStore`], but applies the same shape,
    /// layout, quantization, overflow, and `isize::MAX` validation.
    pub fn for_mapped_tensor_view(
        dtype: DataType,
        dims: &[usize],
        tensor_len: usize,
        layout: ExpertTensorLayout,
    ) -> Self {
        let synthetic = WeightRef::External {
            path: PathBuf::new(),
            offset: 0,
            length: tensor_len,
            dtype,
            dims: dims.to_vec(),
        };
        let mut catalog = Self::classify(&synthetic, layout);
        catalog.path = None;
        catalog
    }

    fn non_pageable(
        path: Option<PathBuf>,
        tensor_offset: usize,
        tensor_len: usize,
        dtype: DataType,
        layout: ExpertTensorLayout,
        reason: NonPageableReason,
    ) -> Self {
        Self {
            path,
            tensor_offset,
            tensor_len,
            dtype,
            layout,
            bytes_per_expert: 0,
            pageability: Pageability::NonPageable(reason),
        }
    }

    pub fn pageability(&self) -> &Pageability {
        &self.pageability
    }

    pub fn is_pageable(&self) -> bool {
        matches!(self.pageability, Pageability::Pageable)
    }

    pub fn layout(&self) -> &ExpertTensorLayout {
        &self.layout
    }

    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    /// External-data path that supplied this catalog, when it is externally
    /// backed.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Absolute byte offset of the tensor in its external-data mapping.
    pub fn tensor_offset(&self) -> usize {
        self.tensor_offset
    }

    /// Canonical tensor byte length validated by this catalog.
    pub fn tensor_len(&self) -> usize {
        self.tensor_len
    }

    pub fn mapped_bytes(&self) -> usize {
        if self.is_pageable() {
            self.tensor_len
        } else {
            0
        }
    }

    pub fn region(&self, expert: usize) -> Option<ExpertWeightRegion> {
        if !self.is_pageable() || expert >= self.layout.experts {
            return None;
        }
        // The complete E*stride span and absolute endpoint were checked cold.
        let offset = self
            .tensor_offset
            .checked_add(expert.checked_mul(self.bytes_per_expert)?)?;
        Some(ExpertWeightRegion {
            expert,
            offset,
            len: self.bytes_per_expert,
        })
    }

    pub fn relative_range(&self, expert: usize) -> Option<Range<usize>> {
        let region = self.region(expert)?;
        let start = region.offset.checked_sub(self.tensor_offset)?;
        let end = start.checked_add(region.len)?;
        Some(start..end)
    }

    /// Borrow one expert directly from the live read-only mmap.
    pub fn expert_bytes<'a>(&self, store: &'a WeightStore, expert: usize) -> Option<&'a [u8]> {
        let path = self.path.as_ref()?;
        let region = self.region(expert)?;
        store.external_bytes(path, region.offset, region.len)
    }
}

/// Derive the expert-major [`ExpertTensorLayout`] for one `com.microsoft::QMoE`
/// input tensor (a packed weight, scale, or zero-point tensor), given the
/// node-level quantization attributes and this tensor's own dims.
///
/// This is the single source of truth for "which axis is which" on a QMoE
/// expert-bank tensor, shared by advisory host/device placement
/// (`onnx-genai-engine::engine::placement`) and the lazy-weight paging seam
/// (`onnx-runtime-session::executor::build`) so the two call sites cannot
/// silently drift onto different byte-range formulas. Returns `None` when
/// `dims` is not rank-3 (i.e. not an expert-major tensor at all); callers
/// treat that as "not applicable", not as a paging failure.
pub fn qmoe_expert_tensor_layout(
    bits: usize,
    block_size: usize,
    blocks_per_row: usize,
    dims: &[usize],
) -> Option<ExpertTensorLayout> {
    if dims.len() != 3 {
        return None;
    }
    Some(ExpertTensorLayout {
        version: 1,
        source_shape: vec![dims[0], dims[1], dims[2]],
        experts: dims[0],
        rows_per_expert: dims[1],
        storage_elements_per_row: dims[2],
        order: ExpertStorageOrder::ExpertMajor,
        quantization: Some(ExpertQuantization {
            bits,
            block_size,
            blocks_per_row,
        }),
    })
}

/// Overflow error shared by loader range catalogs and paging-aware kernels.
#[derive(Clone, Debug, thiserror::Error, PartialEq, Eq)]
#[error("{0}")]
pub struct WeightRangeError(String);

/// Checked product that still detects overflow when another factor is zero.
pub fn checked_product(factors: &[usize], context: &str) -> Result<usize, WeightRangeError> {
    let mut product = 1usize;
    let mut has_zero = false;
    for &factor in factors {
        if factor == 0 {
            has_zero = true;
        } else {
            product = product
                .checked_mul(factor)
                .ok_or_else(|| WeightRangeError(format!("{context} overflow")))?;
        }
    }
    Ok(if has_zero { 0 } else { product })
}

/// Checked element-size multiplication, rejecting slices larger than `isize`.
pub fn checked_byte_count(
    elements: usize,
    element_size: usize,
    context: &str,
) -> Result<usize, WeightRangeError> {
    let bytes = elements
        .checked_mul(element_size)
        .ok_or_else(|| WeightRangeError(format!("{context} overflow")))?;
    if bytes > isize::MAX as usize {
        return Err(WeightRangeError(format!("{context} exceeds isize::MAX")));
    }
    Ok(bytes)
}

/// Checked storage byte count, including sub-byte ONNX dtypes.
pub fn checked_storage_byte_count(
    dtype: DataType,
    elements: usize,
    context: &str,
) -> Result<usize, WeightRangeError> {
    let bytes = dtype
        .checked_storage_bytes(elements)
        .ok_or_else(|| WeightRangeError(format!("{context} overflow")))?;
    if bytes > isize::MAX as usize {
        return Err(WeightRangeError(format!("{context} exceeds isize::MAX")));
    }
    Ok(bytes)
}

/// Checked fixed-width range `index * width .. start + width`.
pub fn checked_range(
    index: usize,
    width: usize,
    context: &str,
) -> Result<Range<usize>, WeightRangeError> {
    let start = index
        .checked_mul(width)
        .ok_or_else(|| WeightRangeError(format!("{context} start offset overflow")))?;
    let end = start
        .checked_add(width)
        .ok_or_else(|| WeightRangeError(format!("{context} end offset overflow")))?;
    if end > isize::MAX as usize {
        return Err(WeightRangeError(format!("{context} exceeds isize::MAX")));
    }
    Ok(start..end)
}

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
    let mut keyed = crate::keyed_weights::KeyedWeights::load(files, &mut store)?;
    let Some(graph) = model.graph.as_ref() else {
        return Ok(store);
    };

    for init in &graph.initializer {
        let Some(&vid) = name_map.get(&init.name) else {
            // An initializer with no corresponding graph value: skip it. The
            // builder registers a value for every initializer, so this only
            // happens for malformed models.
            continue;
        };
        let weight = resolve_initializer(
            &mut store,
            init,
            model_dir,
            (!files.is_empty()).then_some(&mut keyed),
        )?;
        store.insert_named_initializer(init.name.clone(), vid, weight)?;
    }

    keyed.finish()?;
    Ok(store)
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
        for weight in graph.initializers.values_mut() {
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
    for child in graph.subgraphs.values_mut() {
        body(child, model_dir, store)?;
    }
    for node in graph.nodes.values_mut() {
        for attribute in node.attributes.values_mut() {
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
        let absent =
            WeightRegionCatalog::for_backed_layouts(&weight, vec![layout.clone()], &store).unwrap();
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
        let a = WeightRegionCatalog::for_backed_layouts(
            &weight,
            vec![layout.clone(), other.clone(), layout.clone()],
            &store,
        )
        .unwrap();
        let b =
            WeightRegionCatalog::for_backed_layouts(&weight, vec![other, layout], &store).unwrap();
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
        assert_eq!(catalog.expert_bytes(&store, 1), Some(&bytes[24..32]));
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
        catalog.path.clone().unwrap_or_default()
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
