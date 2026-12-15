//! Constant tensor storage, weight references, and ONNX type descriptors.

use std::{path::PathBuf, sync::Arc};

use crate::dtype::DataType;
pub use crate::onnx::TypeProto;

mod sealed {
    pub trait Sealed {}
}

/// A primitive numeric type that can be decoded from little-endian bytes.
pub trait FromLeBytes: sealed::Sealed + Sized {
    const BYTE_SIZE: usize;

    fn from_le_bytes(bytes: &[u8]) -> Self;
}

macro_rules! impl_from_le_bytes {
    ($($type:ty),+ $(,)?) => {
        $(
            impl sealed::Sealed for $type {}

            impl FromLeBytes for $type {
                const BYTE_SIZE: usize = size_of::<Self>();

                fn from_le_bytes(bytes: &[u8]) -> Self {
                    let mut array = [0_u8; size_of::<Self>()];
                    array.copy_from_slice(bytes);
                    Self::from_le_bytes(array)
                }
            }
        )+
    };
}

impl_from_le_bytes!(i32, i64, f32, f64);

/// An invalid byte length for little-endian numeric decoding.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RawBytesError {
    #[error(
        "invalid byte length for little-endian {type_name} scalar: expected {expected}, got {actual}"
    )]
    ScalarLength {
        type_name: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error(
        "invalid byte length for little-endian {type_name} vector: {actual} is not a multiple of {element_size}"
    )]
    VectorLength {
        type_name: &'static str,
        element_size: usize,
        actual: usize,
    },
}

/// Decode one primitive numeric value from an exact-length little-endian byte slice.
pub fn read_scalar_le<T: FromLeBytes>(bytes: &[u8]) -> Result<T, RawBytesError> {
    if bytes.len() != T::BYTE_SIZE {
        return Err(RawBytesError::ScalarLength {
            type_name: std::any::type_name::<T>(),
            expected: T::BYTE_SIZE,
            actual: bytes.len(),
        });
    }
    Ok(T::from_le_bytes(bytes))
}

/// Decode primitive numeric values from a little-endian byte slice.
// `as_chunks::<N>()` needs a const generic argument, and `T::BYTE_SIZE` is an
// associated const of a generic parameter, which is not permitted in that
// position on stable. The chunk size here is not statically known per
// monomorphisation site the way the lint assumes, so `chunks_exact` stays.
#[allow(
    clippy::chunks_exact_to_as_chunks,
    reason = "chunk size is an associated const of a generic parameter"
)]
pub fn read_vec_le<T: FromLeBytes>(bytes: &[u8]) -> Result<Vec<T>, RawBytesError> {
    if !bytes.len().is_multiple_of(T::BYTE_SIZE) {
        return Err(RawBytesError::VectorLength {
            type_name: std::any::type_name::<T>(),
            element_size: T::BYTE_SIZE,
            actual: bytes.len(),
        });
    }
    Ok(bytes
        .chunks_exact(T::BYTE_SIZE)
        .map(T::from_le_bytes)
        .collect())
}

/// Read-only provenance metadata for an exact byte range in an external mmap.
/// This descriptor does not retain a mapping, certify a receipt or funding,
/// authorize access, or prove a pointer/domain match. Consumers must validate
/// it against the actual live source catalog and retained backing owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExternalMmapRegion {
    /// Identity of the original live mapping.
    pub mapping_id: usize,
    /// Absolute byte offset within that mapping.
    pub offset: usize,
    /// Exact length of this complete immutable byte array, not owner capacity.
    pub len: usize,
}

/// Immutable physical bytes of a numeric/packed constant. Implementations must
/// expose the same bytes for their entire lifetime and retain all backing and
/// allocation admission owners until drop. The IR imposes no allocator policy.
/// Bytes are serialized little-endian; no dtype alignment is promised by this
/// interface, so consumers must use byte decoding rather than typed casts.
pub trait TensorByteStorage: std::fmt::Debug + Send + Sync + 'static {
    fn as_bytes(&self) -> &[u8];
    /// Optional provenance of the entire `as_bytes()` array. Implementations
    /// retain their real backing owner; this metadata alone grants no access.
    /// A subview must report its exact offset/length, not its owner's full span.
    fn external_mmap_region(&self) -> Option<ExternalMmapRegion> {
        None
    }
}
impl TensorByteStorage for Vec<u8> {
    fn as_bytes(&self) -> &[u8] {
        self
    }
}

/// A shared immutable byte owner, including any concrete allocator/process
/// grants held by its storage. Cloning never copies physical tensor bytes.
/// There is no mutable slice or implicit copy-on-write API: actual byte changes
/// require constructing a fresh owner under the caller's allocation policy.
#[derive(Clone)]
pub struct TensorBytes(Arc<dyn TensorByteStorage>);
impl TensorBytes {
    pub fn from_storage(storage: impl TensorByteStorage) -> Self {
        Self(Arc::new(storage))
    }
    pub fn as_slice(&self) -> &[u8] {
        self.0.as_bytes()
    }
    /// Borrow the storage's optional exact-array provenance metadata. Live
    /// source-catalog validation remains mandatory before treating it as mapped.
    pub fn external_mmap_region(&self) -> Option<ExternalMmapRegion> {
        self.0.external_mmap_region()
    }
    /// Whether both complete immutable byte arrays share the very same
    /// TensorByteStorage Arc owner. This is not content equality, an overlap
    /// test for arbitrary underlying mappings, or a serialized cache key.
    pub fn shares_owner_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl From<Vec<u8>> for TensorBytes {
    /// Standalone construction transfers existing bytes without admission.
    fn from(bytes: Vec<u8>) -> Self {
        Self::from_storage(bytes)
    }
}
impl Default for TensorBytes {
    fn default() -> Self {
        Vec::new().into()
    }
}
impl std::ops::Deref for TensorBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.0.as_bytes()
    }
}
impl AsRef<[u8]> for TensorBytes {
    fn as_ref(&self) -> &[u8] {
        self
    }
}
impl<T: AsRef<[u8]> + ?Sized> PartialEq<T> for TensorBytes {
    fn eq(&self, other: &T) -> bool {
        self.as_ref() == other.as_ref()
    }
}
impl Eq for TensorBytes {}
impl std::fmt::Debug for TensorBytes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_ref().fmt(formatter)
    }
}
impl<'a> IntoIterator for &'a TensorBytes {
    type Item = &'a u8;
    type IntoIter = std::slice::Iter<'a, u8>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// A concrete constant tensor held inline (e.g. an attribute value or a small
/// initializer). Element bytes are stored little-endian and densely packed.
///
/// Large model weights are referenced lazily via [`WeightRef`] instead.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorData {
    pub name: Option<String>,
    pub dtype: DataType,
    /// Static dimensions (constants always have a fully known shape).
    pub dims: Vec<usize>,
    /// Immutable shared little-endian element bytes. Clones retain the actual
    /// physical owner, including any allocation policy it carries. Standalone
    /// Vec construction does not provide pre-allocation admission.
    /// Sub-byte values are densely packed
    /// (two 4-bit or four 2-bit elements per byte); for [`DataType::String`]
    /// this is empty and `strings` is used instead.
    pub data: TensorBytes,
    /// Shared immutable string payloads for [`DataType::String`] tensors.
    pub strings: Arc<Vec<Vec<u8>>>,
}

impl TensorData {
    /// A numeric tensor from raw little-endian bytes.
    pub fn from_raw(dtype: DataType, dims: Vec<usize>, data: Vec<u8>) -> Self {
        Self {
            name: None,
            dtype,
            dims,
            data: data.into(),
            strings: Vec::new().into(),
        }
    }

    /// Number of elements (product of dims; `1` for a scalar).
    pub fn numel(&self) -> usize {
        self.checked_numel().expect("tensor element count overflow")
    }

    /// Number of elements, or `None` when the dimensions overflow `usize`.
    pub fn checked_numel(&self) -> Option<usize> {
        checked_numel(&self.dims)
    }

    /// Expected byte length for `numel` elements of `dtype`, accounting for
    /// sub-byte packing.
    pub fn expected_bytes(&self) -> usize {
        self.checked_expected_bytes()
            .expect("tensor byte count overflow")
    }

    /// Expected byte length, or `None` when the element or byte count overflows.
    pub fn checked_expected_bytes(&self) -> Option<usize> {
        checked_expected_bytes(self.dtype, &self.dims)
    }
}

/// Number of elements, or `None` if a nonempty shape exceeds `usize`.
/// Any zero extent makes the count zero, even after an overflowing prefix.
pub fn checked_numel(dims: &[usize]) -> Option<usize> {
    let mut product = Some(1usize);
    for &dimension in dims {
        if dimension == 0 {
            return Some(0);
        }
        // Keep scanning after overflow: a later zero still makes this empty.
        product = product.and_then(|n| n.checked_mul(dimension));
    }
    product
}

/// Dense storage size for `dtype` and `dims`, or `None` on geometry overflow.
pub fn checked_expected_bytes(dtype: DataType, dims: &[usize]) -> Option<usize> {
    dtype.checked_storage_bytes(checked_numel(dims)?)
}

/// A sparse constant tensor in COO form.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseTensorData {
    /// Non-zero values.
    pub values: TensorData,
    /// Indices of the non-zero values (int64), shape `[nnz, rank]` or `[nnz]`.
    pub indices: TensorData,
    /// Dense shape.
    pub dims: Vec<usize>,
}

/// A reference to initializer (weight) data.
///
/// Small weights may be inlined; large weights are memory-mapped from an
/// external file at load time (see `docs/architecture/ORT2.md` §12). The IR only stores the
/// *reference*; the loader/`onnx-runtime-memory` crate performs the mmap.
/// Metadata-only graph snapshots preserve initializer identity as `Unresolved`
/// until their source owner supplies an inline payload or an external file range.
#[derive(Clone, Debug, PartialEq)]
pub enum WeightRef {
    /// Proven initializer identity in a metadata-only graph snapshot. Its owner
    /// has not supplied storage yet. Matchers may inspect type/shape/provenance,
    /// but consumers must bind real storage before reading, executing or encoding.
    Unresolved { dtype: DataType, dims: Vec<usize> },
    /// Immutable inline bytes shared by graph/source clones. This owner
    /// preserves payload lifetime; it does not prove pre-allocation admission.
    Inline(Arc<TensorData>),
    /// Weight bytes located in an external file at `[offset, offset+length)`.
    External {
        path: PathBuf,
        offset: usize,
        length: usize,
        dtype: DataType,
        dims: Vec<usize>,
    },
}

impl WeightRef {
    /// The element type of the referenced weight.
    pub fn dtype(&self) -> DataType {
        match self {
            WeightRef::Inline(t) => t.dtype,
            WeightRef::External { dtype, .. } | WeightRef::Unresolved { dtype, .. } => *dtype,
        }
    }

    /// The static dimensions of the referenced weight.
    pub fn dims(&self) -> &[usize] {
        match self {
            WeightRef::Inline(t) => &t.dims,
            WeightRef::External { dims, .. } | WeightRef::Unresolved { dims, .. } => dims,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn immutable_byte_owner_identity_is_shared_by_clone_not_equal_contents() {
        let original = TensorBytes::from(vec![1, 2, 3]);
        let cloned = original.clone();
        let independent = TensorBytes::from(vec![1, 2, 3]);
        assert_eq!(original, independent);
        assert!(original.shares_owner_with(&cloned));
        assert!(!original.shares_owner_with(&independent));
    }

    #[test]
    fn graph_clones_share_constant_payloads_and_release_the_last_owner() {
        use crate::{Attribute, Graph, Node, NodeId, static_shape};
        let mut graph = Graph::new();
        let value = graph.create_value(DataType::Uint8, static_shape([4096]));
        let bytes = vec![0x5a; 4096];
        let original_allocation = bytes.as_ptr();
        let numeric = TensorData::from_raw(DataType::Uint8, vec![4096], bytes);
        assert_eq!(
            numeric.data.as_ptr(),
            original_allocation,
            "publishing a constant must adopt its payload allocation"
        );
        let numeric_lifetime = Arc::downgrade(&numeric.data.0);
        graph.set_initializer(value, WeightRef::Inline(numeric.into()));
        let mut text = TensorData::from_raw(DataType::String, vec![2], vec![]);
        let strings = vec![b"a\0b".to_vec(), vec![0xff; 1024]];
        let original_string_table = strings.as_ptr();
        text.strings = strings.into();
        assert_eq!(text.strings.as_ptr(), original_string_table);
        let text_lifetime = Arc::downgrade(&text.strings);
        let out = graph.create_value(DataType::String, static_shape([2]));
        let mut node = Node::new(NodeId(0), "Constant", vec![], vec![out]);
        node.attributes
            .insert("value".into(), Attribute::Tensor(text));
        let id = graph.insert_node(node);
        let mut cloned = graph.clone();
        let (WeightRef::Inline(a), WeightRef::Inline(b)) = (
            &graph.initializers()[&value],
            &cloned.initializers()[&value],
        ) else {
            panic!("expected inline tensor")
        };
        assert!(Arc::ptr_eq(&a.data.0, &b.data.0));
        let (Some(Attribute::Tensor(a)), Some(Attribute::Tensor(b))) =
            (graph.node(id).attr("value"), cloned.node(id).attr("value"))
        else {
            panic!("expected tensor attributes")
        };
        assert!(Arc::ptr_eq(&a.strings, &b.strings));
        assert_eq!(a.strings[0], b"a\0b");
        cloned.node_mut(id).set_name("independent clone metadata");
        assert_ne!(graph.node(id).name, cloned.node(id).name);
        drop(graph);
        assert!(numeric_lifetime.upgrade().is_some());
        assert!(text_lifetime.upgrade().is_some());
        drop(cloned);
        assert!(numeric_lifetime.upgrade().is_none());
        assert!(text_lifetime.upgrade().is_none());
    }

    #[test]
    fn tensor_byte_provenance_is_optional_and_retains_the_actual_storage_owner() {
        let plain = TensorBytes::from(vec![1, 2, 3]);
        assert_eq!(plain.external_mmap_region(), None);
        #[derive(Debug)]
        struct Storage {
            bytes: Vec<u8>,
            owner: Arc<()>,
            region: ExternalMmapRegion,
        }
        impl TensorByteStorage for Storage {
            fn as_bytes(&self) -> &[u8] {
                &self.bytes
            }
            fn external_mmap_region(&self) -> Option<ExternalMmapRegion> {
                Some(self.region)
            }
        }
        let owner = Arc::new(());
        let weak = Arc::downgrade(&owner);
        let region = ExternalMmapRegion {
            mapping_id: 7,
            offset: 19,
            len: 4,
        };
        // Synthetic metadata exercises transport/lifetime only. It does not
        // claim this Vec is an admitted mmap or may pass a live source catalog.
        let storage = Storage {
            bytes: vec![4, 3, 2, 1],
            owner,
            region,
        };
        assert_eq!(Arc::strong_count(&storage.owner), 1);
        let tensor = TensorData {
            name: None,
            dtype: DataType::Uint8,
            dims: vec![2, 2],
            data: TensorBytes::from_storage(storage),
            strings: vec![].into(),
        };
        let mut clone = tensor.clone();
        clone.dims = vec![4];
        assert_eq!(clone.data.external_mmap_region(), Some(region));
        drop(tensor);
        assert!(weak.upgrade().is_some());
        let bytes = clone.data.clone();
        drop(clone);
        assert_eq!(bytes.as_slice(), &[4, 3, 2, 1]);
        assert_eq!(bytes.external_mmap_region(), Some(region));
        assert!(weak.upgrade().is_some());
        drop(bytes);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn physical_tensor_bytes_keep_storage_owner_through_descriptor_clones() {
        #[derive(Debug)]
        struct Storage {
            bytes: Vec<u8>,
            alive: Arc<std::sync::atomic::AtomicUsize>,
        }
        impl TensorByteStorage for Storage {
            fn as_bytes(&self) -> &[u8] {
                &self.bytes
            }
        }
        impl Drop for Storage {
            fn drop(&mut self) {
                self.alive.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
        let alive = Arc::new(std::sync::atomic::AtomicUsize::new(1));
        let original = TensorData {
            name: None,
            dtype: DataType::Uint8,
            dims: vec![2, 2],
            data: TensorBytes::from_storage(Storage {
                bytes: vec![1, 2, 3, 4],
                alive: Arc::clone(&alive),
            }),
            strings: vec![].into(),
        };
        assert_eq!(original.data.external_mmap_region(), None);
        let pointer = original.data.as_ptr();
        let mut reshaped = original.clone();
        reshaped.dims = vec![4];
        assert_eq!(original.dims, vec![2, 2]);
        assert_eq!(reshaped.data.as_ptr(), pointer);
        drop(original);
        assert_eq!(alive.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(reshaped.data, [1, 2, 3, 4]);
        let retained = reshaped.data.clone();
        drop(reshaped);
        assert_eq!(retained.as_ptr(), pointer);
        assert_eq!(alive.load(std::sync::atomic::Ordering::SeqCst), 1);
        drop(retained);
        assert_eq!(alive.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[test]
    fn inline_weight_clone_retains_one_payload_until_the_last_owner() {
        let original = WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![2],
            vec![1, 2, 3, 4, 5, 6, 7, 8],
        )));
        let WeightRef::Inline(first) = &original else {
            unreachable!()
        };
        let weak = Arc::downgrade(first);
        let pointer = first.data.as_ptr();
        let copy = original.clone();
        let WeightRef::Inline(retained) = &copy else {
            unreachable!()
        };
        assert!(Arc::ptr_eq(first, retained));
        assert_eq!(pointer, retained.data.as_ptr());
        drop(original);
        assert_eq!(retained.data.as_ptr(), pointer);
        assert_eq!(retained.data, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(weak.upgrade().is_some());
        drop(copy);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn tensor_numel_and_bytes() {
        let t = TensorData::from_raw(DataType::Float32, vec![2, 3], vec![0u8; 24]);
        assert_eq!(t.numel(), 6);
        assert_eq!(t.expected_bytes(), 24);
    }

    #[test]
    fn sub_byte_expected_bytes() {
        let t = TensorData::from_raw(DataType::Int4, vec![3], vec![0u8; 2]);
        assert_eq!(t.numel(), 3);
        assert_eq!(t.expected_bytes(), 2); // 3 packed nibbles -> 2 bytes
    }

    #[test]
    fn checked_geometry_rejects_overflow() {
        let tensor = TensorData::from_raw(DataType::Float32, vec![usize::MAX, 2], Vec::new());
        assert_eq!(tensor.checked_numel(), None);
        assert_eq!(tensor.checked_expected_bytes(), None);

        let byte_overflow =
            TensorData::from_raw(DataType::Float64, vec![usize::MAX / 4], Vec::new());
        assert_eq!(byte_overflow.checked_numel(), Some(usize::MAX / 4));
        assert_eq!(byte_overflow.checked_expected_bytes(), None);
    }

    #[test]
    fn weight_ref_accessors() {
        let w = WeightRef::External {
            path: PathBuf::from("weights.bin"),
            offset: 128,
            length: 4096,
            dtype: DataType::Float16,
            dims: vec![64, 32],
        };
        assert_eq!(w.dtype(), DataType::Float16);
        assert_eq!(w.dims(), &[64, 32]);
    }

    #[test]
    fn read_little_endian_values() {
        assert_eq!(read_scalar_le::<i32>(&42_i32.to_le_bytes()), Ok(42));

        let bytes = [1.5_f32.to_le_bytes(), (-2.0_f32).to_le_bytes()].concat();
        assert_eq!(read_vec_le::<f32>(&bytes), Ok(vec![1.5, -2.0]));
        assert_eq!(read_vec_le::<i64>(&[]), Ok(Vec::new()));
    }

    #[test]
    fn read_little_endian_values_rejects_wrong_lengths() {
        assert!(matches!(
            read_scalar_le::<i64>(&[0; 7]),
            Err(RawBytesError::ScalarLength {
                expected: 8,
                actual: 7,
                ..
            })
        ));
        assert!(matches!(
            read_vec_le::<i32>(&[0; 5]),
            Err(RawBytesError::VectorLength {
                element_size: 4,
                actual: 5,
                ..
            })
        ));
    }
}
