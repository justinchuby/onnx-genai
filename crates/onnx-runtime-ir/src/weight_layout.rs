//! Checked physical initializer geometry; no mapping, parsing, admission or owner.
use crate::{DataType, WeightRef};
use std::{
    ops::Range,
    path::{Path, PathBuf},
};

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
/// The loader additionally validates the backing extent at discovery. This metadata retains no mapping owner, residency or admission;
/// range consumers must retain their actual source mapping/weight-handle owners.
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
    /// Merge consumer geometry without asserting that any backing is retained.
    /// The loader must downgrade an otherwise pageable catalog when no actual
    /// mapped extent covers the declared tensor. This catalog never grants ownership.
    pub fn for_layouts(weight: &WeightRef, mut layouts: Vec<ExpertTensorLayout>) -> Option<Self> {
        layouts.sort();
        layouts.dedup();
        let layout = layouts.first()?.clone();
        let mut catalog = Self::classify(weight, layout);
        if layouts.len() > 1 {
            catalog.bytes_per_expert = 0;
            catalog.pageability =
                Pageability::NonPageable(NonPageableReason::AmbiguousLayouts(layouts));
        }
        Some(catalog)
    }

    /// Fail closed when the source owner cannot establish the complete backing.
    /// This only removes pageability; it cannot certify or upgrade a source.
    pub fn without_backing(mut self) -> Self {
        if self.is_pageable() {
            self.bytes_per_expert = 0;
            self.pageability = Pageability::NonPageable(NonPageableReason::UnavailableBacking);
        }
        self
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
    /// it cannot re-borrow through the original source store, but applies the same shape,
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
