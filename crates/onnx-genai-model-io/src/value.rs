//! Owned workflow tensors and explicit ORT reference views.

use std::borrow::Cow;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use crate::{DataType, MemoryPlacement, ModelIoError, Result, TensorPlacement};
use std::any::Any;

/// Alignment that satisfies every [`DataType`] element type.
///
/// The widest element this crate supports is 8 bytes (`Int64`/`Uint64`), so a
/// buffer aligned to this is aligned for every tensor dtype.
const MAX_ELEMENT_ALIGN: usize = 8;

/// Own a fixed-size allocation and retain the mutable pointer obtained at
/// construction. Deref exposes slices, so no caller can reallocate the buffer.
struct OwnedBuffer<T> {
    data: Vec<T>,
    pointer: *mut T,
}
impl<T> OwnedBuffer<T> {
    fn new(mut data: Vec<T>) -> Self {
        let pointer = data.as_mut_ptr();
        Self { data, pointer }
    }
    fn raw_ptr(&self) -> *mut T {
        self.pointer
    }
}
impl<T> std::ops::Deref for OwnedBuffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.data
    }
}
impl<T> std::ops::DerefMut for OwnedBuffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.data
    }
}

enum TensorBacking {
    F32(OwnedBuffer<f32>),
    F16(OwnedBuffer<u16>),
    I64(OwnedBuffer<i64>),
    /// Raw little-endian element bytes for a tensor of arbitrary dtype (used by
    /// the backend-neutral component-session seam, which carries host tensors as
    /// opaque bytes).
    Bytes(ElementBytes),
    /// A no-copy view over `element_offset..element_offset + numel` of an owner.
    ///
    /// The offset is carried rather than folded into the pointer alone, because
    /// re-aliasing has to reproduce the *same window*. An alias that recorded
    /// only its shape would re-alias to the owner's prefix — same shape, same
    /// dtype, different bytes, no error — and every carried value in the
    /// interpreter passes through `try_alias_clone`.
    Alias {
        owner: Arc<Value>,
        element_offset: usize,
    },
    /// Memory this `Value` does not own.
    ///
    /// Used when a caller hands ORT a buffer it allocated itself — typically
    /// device memory from an external memory manager. The `Value` borrows it,
    /// so keeping it alive is the caller's obligation, enforced at the unsafe
    /// constructor rather than here.
    ///
    /// `host_accessible` records whether the memory info named a host device.
    /// Every accessor here reaches the bytes through `GetTensorMutableData`,
    /// which returns whatever address the tensor holds; dereferencing a device
    /// address on the CPU is a wild access, not an error, so the accessors
    /// consult this rather than trying and faulting.
    External {
        data: NonNull<std::ffi::c_void>,
        placement: MemoryPlacement,
        host_accessible: bool,
        /// Optional shared owner kept alive for as long as this `Value` **or any
        /// alias derived from it**: dropping the last sharer drops this after the
        /// `OrtValue` is released, so an external allocation this `Value` wraps
        /// (e.g. a native `Tensor`'s device memory) is freed only once ORT and
        /// every alias are done with it. `Arc` (not `Box`) so a device value can
        /// be alias-cloned in O(1) — [`Value::try_alias_clone`] hands out another
        /// `External` sharing this owner instead of a host byte copy. `None` when
        /// the caller owns the memory elsewhere (a pure borrow).
        owner: Option<Arc<dyn core::any::Any + Send + Sync>>,
    },
    Foreign(Box<dyn ForeignTensorStorage>),
}

/// Owned tensor bytes whose data pointer is aligned for **every** [`DataType`].
///
/// `Vec<u8>` only guarantees `align_of::<u8>() == 1`, and an *empty* `Vec<u8>`
/// is not even a real allocation: its pointer is the dangling address `0x1`.
/// `CreateTensorWithDataAsOrtValue` stores whatever pointer it is given and
/// `GetTensorMutableData` hands that same pointer straight back, so a
/// `Vec<u8>`-backed tensor read as `Float16`/`Float32`/`Int64` would build a
/// slice from a pointer that is not aligned for its element type — undefined
/// behaviour, which Rust's debug UB checks turn into a non-unwinding abort.
///
/// The caller's allocation is kept whenever it already satisfies
/// [`MAX_ELEMENT_ALIGN`] (which every non-empty `malloc`/`HeapAlloc` block does
/// in practice), so the common path stays a move with no extra copy. Otherwise
/// the bytes are re-homed into a `u64`-backed allocation, which the allocator
/// must return 8-byte aligned. Either way the pointer handed to ORT is aligned
/// for any dtype the tensor can carry.
enum ElementBytes {
    /// The caller's `Vec<u8>`, kept because it is already suitably aligned.
    Borrowed(OwnedBuffer<u8>),
    /// Re-homed bytes: `words` holds `len` meaningful bytes plus tail padding.
    Realigned { words: OwnedBuffer<u64>, len: usize },
}

impl ElementBytes {
    fn new(data: Vec<u8>) -> Self {
        if !data.is_empty() && (data.as_ptr() as usize).is_multiple_of(MAX_ELEMENT_ALIGN) {
            return Self::Borrowed(OwnedBuffer::new(data));
        }
        let len = data.len();
        // `max(1)` keeps this a real allocation even for an empty tensor, so the
        // pointer ORT receives is a genuine aligned address rather than `Vec`'s
        // dangling `align_of::<u64>()` sentinel.
        let mut words = vec![0u64; len.div_ceil(MAX_ELEMENT_ALIGN).max(1)];
        // SAFETY: `words` owns at least `len` bytes (rounded up to whole u64s)
        // and does not overlap `data`; both are read/written as bytes, which has
        // alignment 1, so no alignment precondition applies to either side.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), words.as_mut_ptr().cast::<u8>(), len);
        }
        Self::Realigned {
            words: OwnedBuffer::new(words),
            len,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Borrowed(data) => data.len(),
            Self::Realigned { len, .. } => *len,
        }
    }

    /// Pointer to the first byte, aligned to [`MAX_ELEMENT_ALIGN`].
    fn as_ptr(&self) -> *mut u8 {
        let ptr = match self {
            Self::Borrowed(data) => data.raw_ptr(),
            Self::Realigned { words, .. } => words.raw_ptr().cast::<u8>(),
        };
        debug_assert!(
            (ptr as usize).is_multiple_of(MAX_ELEMENT_ALIGN),
            "ElementBytes must hand ORT a pointer aligned for every element type"
        );
        ptr
    }
}

/// An explicitly selected backend's owned tensor allocation. Metadata never mutates.
/// Implementations retain the allocation and must preserve its pointer until drop.
pub trait ForeignTensorStorage: Any {
    fn data_ptr(&self) -> Result<*mut std::ffi::c_void>;
    fn is_host_resident(&self) -> Result<bool>;
    fn device_id(&self) -> Result<i32>;
    fn as_any(&self) -> &dyn Any;
}
/// Tensor storage with an explicitly materialized ORT reference view.
/// The view drops before backing storage, preserving all external/alias owners.
pub struct Value {
    reference_view: Mutex<Option<Box<dyn Any>>>,
    shape: Vec<i64>,
    dtype: DataType,
    backing: TensorBacking,
    // Released after the runtime view and backing allocation.
    retained_owner: Option<Arc<dyn core::any::Any + Send + Sync>>,
}

impl Value {
    /// Retain one backend-specific reference view for this immutable shape/storage.
    /// Failed creation leaves no entry, so a corrected backend may retry. The
    /// adapter reads the typed owner while the cache lock is held; returned raw
    /// addresses remain backed by this Value until drop, as in the original cache.
    pub fn with_reference_view<T: Any, R>(
        &self,
        create: impl FnOnce() -> Result<T>,
        read: impl FnOnce(&T) -> R,
    ) -> Result<R> {
        let mut view = self.reference_view.lock().map_err(|_| {
            ModelIoError::InvalidArgument(
                "tensor reference cache was poisoned; rebuild this tensor".into(),
            )
        })?;
        if view.is_none() {
            *view = Some(Box::new(create()?));
        }
        let owner = view.as_ref().and_then(|v| v.downcast_ref::<T>()).ok_or_else(|| ModelIoError::InvalidArgument("tensor already has a different backend reference adapter; retain a separate tensor view for that backend".into()))?;
        Ok(read(owner))
    }
    pub fn foreign_storage(&self) -> Option<&dyn ForeignTensorStorage> {
        match &self.backing {
            TensorBacking::Foreign(owner) => Some(owner.as_ref()),
            _ => None,
        }
    }
    pub fn alias_owner(&self) -> Option<&Value> {
        match &self.backing {
            TensorBacking::Alias { owner, .. } => Some(owner),
            _ => None,
        }
    }
    pub fn placement(&self) -> Option<&MemoryPlacement> {
        match &self.backing {
            TensorBacking::External { placement, .. } => Some(placement),
            TensorBacking::Alias { owner, .. } => owner.placement(),
            _ => None,
        }
    }
    /// # Safety
    /// `storage` owns exactly the declared contiguous tensor, including matching
    /// shape/dtype/placement. Its callbacks must preserve the allocation lifetime.
    pub unsafe fn from_foreign_storage(
        shape: Vec<i64>,
        dtype: DataType,
        storage: Box<dyn ForeignTensorStorage>,
    ) -> Result<Self> {
        crate::dtype::require_workflow_dtype(dtype)?;
        validate_shape(&shape, None)?;
        Ok(Self {
            reference_view: Mutex::new(None),
            shape,
            dtype,
            backing: TensorBacking::Foreign(storage),
            retained_owner: None,
        })
    }

    /// Bytes of this value's owned shape vector and external placement name.
    /// Inline Value fields and provider-private metadata are separate storage.
    pub fn owned_descriptor_allocation_bytes(&self) -> Result<usize> {
        let placement = match &self.backing {
            TensorBacking::External {
                placement: MemoryPlacement::Device { name, .. },
                ..
            } => name.capacity(),
            _ => 0,
        };
        self.shape
            .capacity()
            .checked_mul(std::mem::size_of::<i64>())
            .and_then(|bytes| bytes.checked_add(placement))
            .ok_or_else(|| {
                ModelIoError::InvalidArgument(
                    "owned tensor descriptor capacity exceeds the supported Host range".into(),
                )
            })
    }

    /// Attach an allocation/resource owner to a tensor and every no-copy view.
    /// The returned value shares its original backing; ordinary tensors pay no
    /// allocation cost until an owner is attached. No runtime is initialized.
    pub fn with_owner(mut self, owner: Arc<dyn core::any::Any + Send + Sync>) -> Result<Self> {
        self.retained_owner = Some(match self.retained_owner.take() {
            Some(previous) => Arc::new((previous, owner)),
            None => owner,
        });
        let shape = self.shape.clone();
        Self::into_alias_with_shape(self, &shape)
    }

    /// Create a tensor value with given shape and type.
    ///
    /// Owns zero-initialized CPU storage without opening a runtime. Use
    /// the reference adapter to allocate on a specific (device) allocator.
    pub fn empty(shape: &[i64], dtype: DataType) -> Result<Self> {
        crate::dtype::require_workflow_dtype(dtype)?;
        let numel = validate_shape(shape, None)?;
        let bytes = numel.checked_mul(dtype.byte_size()).ok_or_else(|| ModelIoError::InvalidArgument(format!("tensor byte size overflows for shape {shape:?} at {dtype:?}; use a smaller allocation")))?;
        match dtype {
            DataType::Float32 => Self::from_vec_f32(host_zeros(numel, 0., shape, dtype)?, shape),
            DataType::Float16 => {
                Self::from_vec_f16_bits(host_zeros(numel, 0, shape, dtype)?, shape)
            }
            DataType::BFloat16 => {
                Self::from_vec_bf16_bits(host_zeros(numel, 0, shape, dtype)?, shape)
            }
            DataType::Int64 => Self::from_vec_i64(host_zeros(numel, 0, shape, dtype)?, shape),
            _ => Self::from_raw_bytes(host_zeros(bytes, 0, shape, dtype)?, shape, dtype),
        }
    }

    /// Create an uninitialized tensor value on the memory owned by `allocator`.
    ///
    /// When `allocator` is a device allocator (e.g. CUDA or the WebGPU EP's
    /// `WebGPU_Buffer` allocator from the selected backend allocator),
    /// the tensor is device-resident: binding it as both a `past_key_values.*`
    /// input and `present.*` output keeps the KV cache on-device across decode
    /// steps and eliminates the per-step host<->device copies that the default
    /// CPU allocator would incur under an accelerator EP. The contents are
    /// uninitialized; callers must ensure unwritten regions are masked out.

    /// Create a tensor from a slice (CPU, zero-copy if possible).
    pub fn from_slice_f32(data: &[f32], shape: &[i64]) -> Result<Self> {
        Self::from_vec_f32(data.to_vec(), shape)
    }

    /// Create a CPU Float16 tensor from IEEE-754 half-precision bit patterns.
    pub fn from_slice_f16_bits(data: &[u16], shape: &[i64]) -> Result<Self> {
        Self::from_vec_f16_bits(data.to_vec(), shape)
    }

    /// Create a CPU BFloat16 tensor from bfloat16 bit patterns.
    pub fn from_slice_bf16_bits(data: &[u16], shape: &[i64]) -> Result<Self> {
        Self::from_vec_bf16_bits(data.to_vec(), shape)
    }

    /// Create a CPU float tensor of `dtype` from f32 host data.
    ///
    /// Float32 binds directly; Float16 narrows each element via the IEEE-754
    /// single -> half conversion. Used to feed f32 host buffers (materialized KV,
    /// projected-state activations) into graphs whose float inputs are fp16,
    /// keeping the engine-facing data path f32 regardless of the graph dtype.
    pub fn from_f32_slice_as(data: &[f32], shape: &[i64], dtype: DataType) -> Result<Self> {
        match dtype {
            DataType::Float32 => Self::from_slice_f32(data, shape),
            DataType::Float16 => {
                let bits: Vec<u16> = data
                    .iter()
                    .map(|&x| half::f16::from_f32(x).to_bits())
                    .collect();
                Self::from_vec_f16_bits(bits, shape)
            }
            DataType::BFloat16 => {
                let bits: Vec<u16> = data
                    .iter()
                    .map(|&x| half::bf16::from_f32(x).to_bits())
                    .collect();
                Self::from_vec_bf16_bits(bits, shape)
            }
            other => Err(ModelIoError::InvalidArgument(format!(
                "cannot build a {other:?} tensor from f32 data"
            ))),
        }
    }

    /// Create a tensor from i64 data (for input_ids, attention_mask).
    pub fn from_slice_i64(data: &[i64], shape: &[i64]) -> Result<Self> {
        Self::from_vec_i64(data.to_vec(), shape)
    }

    /// Wrap memory this `Value` does not own, wherever `memory_info` says it
    /// lives.
    ///
    /// This is how an external memory manager hands ONNX Runtime a buffer it
    /// allocated itself — device memory in particular. Every other constructor
    /// here owns a `Vec` and reports host memory; this one owns nothing and
    /// takes the location as a parameter, because ORT uses it to decide whether
    /// the pointer is a host address or a device one.
    ///
    /// # Safety
    ///
    /// * `data` must be valid for `bytes` and remain so for the entire lifetime
    ///   of the returned `Value` **and of anything ORT derives from it**. ORT
    ///   does not copy, so a buffer freed early becomes a use-after-free inside
    ///   the runtime rather than a Rust error.
    /// * `memory_info` must describe where `data` actually lives. Saying host
    ///   for a device pointer makes ORT dereference a device address on the CPU.
    /// * `bytes` must cover `shape` at `dtype`, which is checked, but the check
    ///   cannot see whether the allocation behind `data` is really that large.
    pub unsafe fn from_external_memory(
        data: *mut std::ffi::c_void,
        bytes: usize,
        shape: &[i64],
        dtype: DataType,
        memory_info: &impl TensorPlacement,
    ) -> Result<Self> {
        crate::dtype::require_workflow_dtype(dtype)?;
        if data.is_null() {
            return Err(ModelIoError::InvalidArgument(
                "cannot wrap a null pointer as an external tensor; allocate the buffer first, or \
                 use a Value constructor that owns its data"
                    .to_owned(),
            ));
        }
        // Every reader reaches this buffer as `*mut dtype`, and building a slice
        // or writing through a pointer that is not aligned for its element type
        // is undefined behaviour. This is the one constructor whose buffer we do
        // not allocate, so it is the only place the invariant can be violated —
        // report it here, where the caller can still fix the allocation.
        //
        // A zero-element tensor is exempt, and deliberately so: no reader ever
        // dereferences its data pointer, so there is nothing to misalign. The
        // exemption is also load-bearing, because the natural way to produce an
        // empty buffer is an empty `Vec<u8>`, whose dangling pointer is `0x1` —
        // non-null, and never aligned for a multi-byte dtype.
        if bytes > 0 && !(data as usize).is_multiple_of(dtype.byte_size()) {
            return Err(ModelIoError::InvalidArgument(format!(
                "external buffer at {data:p} is not aligned to {} bytes as {dtype:?} elements \
                 require; allocate it with at least element alignment",
                dtype.byte_size()
            )));
        }
        validate_shape(shape, None)?;
        let elements = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| {
                ModelIoError::InvalidArgument(format!("tensor shape too large: {shape:?}"))
            })?;
        let needed = elements.checked_mul(dtype.byte_size()).ok_or_else(|| {
            ModelIoError::InvalidArgument(format!("tensor shape too large: {shape:?}"))
        })?;
        if bytes < needed {
            return Err(ModelIoError::InvalidArgument(format!(
                "external buffer of {bytes} bytes is too small for shape {shape:?} at {dtype:?}, \
                 which needs {needed}; ORT would read past the end of the allocation"
            )));
        }
        let host_accessible = memory_info.is_host_accessible();

        Ok(Self {
            retained_owner: None,
            reference_view: Mutex::new(None),
            shape: shape.to_vec(),
            dtype,
            backing: TensorBacking::External {
                data: NonNull::new(data).ok_or(ModelIoError::InvalidArgument(
                    "tensor data pointer is null; provide live storage".into(),
                ))?,
                placement: memory_info.descriptor(),
                host_accessible,
                owner: None,
            },
        })
    }

    /// Wrap external memory whose backing allocation this `Value` should keep
    /// alive.
    ///
    /// Identical to [`Value::from_external_memory`], but the returned `Value`
    /// takes ownership of `owner` and drops it only after the underlying
    /// `OrtValue` is released (see the [`Drop`] impl). Use this when the buffer
    /// behind `data` is owned by a Rust object — for example a native runtime
    /// `Tensor` holding device memory — so that ORT keeps the allocation valid
    /// for exactly as long as the `Value` (and any alias derived from it) can
    /// still reach it, with no early free and no leak.
    ///
    /// # Safety
    ///
    /// The same requirements as [`Value::from_external_memory`] apply to `data`,
    /// `bytes`, `shape`, `dtype`, and `memory_info`. The one obligation this
    /// method discharges for you is lifetime: `owner` must be the object that
    /// actually keeps `data` allocated, so keeping it alive keeps `data` valid.
    pub unsafe fn from_external_memory_with_owner(
        data: *mut std::ffi::c_void,
        bytes: usize,
        shape: &[i64],
        dtype: DataType,
        memory_info: &impl TensorPlacement,
        owner: Box<dyn core::any::Any + Send + Sync>,
    ) -> Result<Self> {
        // SAFETY: forwarded verbatim to `from_external_memory`; the caller
        // upholds its contract, and `owner` only extends how long `data` lives.
        let mut value =
            unsafe { Self::from_external_memory(data, bytes, shape, dtype, memory_info)? };
        match &mut value.backing {
            TensorBacking::External { owner: slot, .. } => *slot = Some(Arc::from(owner)),
            // `from_external_memory` always yields `External`; anything else is
            // an internal contract break, not a caller error.
            _ => unreachable!("from_external_memory produced a non-external backing"),
        }
        Ok(value)
    }

    /// Whether this value's bytes can be read or written through a host
    /// pointer.
    ///
    /// Only external tensors can answer `false`: every other constructor here
    /// owns a host `Vec`.
    pub fn is_host_accessible(&self) -> bool {
        !matches!(
            self.backing,
            TensorBacking::External {
                host_accessible: false,
                ..
            }
        )
    }

    /// Reject host access to a tensor whose bytes are not on the host.
    ///
    /// The accessors reach the data through `GetTensorMutableData`, which hands
    /// back the tensor's own address with no indication of where it lives. On a
    /// device tensor that address is not dereferenceable from the CPU, so the
    /// alternative to this check is a wild read or store rather than a fault.
    fn ensure_host_accessible(&self, operation: &str) -> Result<()> {
        if self.is_host_accessible() && self.is_host_resident()? {
            return Ok(());
        }
        Err(ModelIoError::InvalidArgument(format!(
            "{operation} needs to reach this tensor's bytes through a host pointer, but it \
             lives on a device; copy it to the host first, or use the device-side helpers"
        )))
    }

    /// Create a CPU tensor from owned f32 data.
    pub fn from_vec_f32(data: Vec<f32>, shape: &[i64]) -> Result<Self> {
        validate_shape(shape, Some(data.len()))?;
        Ok(Self {
            retained_owner: None,
            reference_view: Mutex::new(None),
            shape: shape.to_vec(),
            dtype: DataType::Float32,
            backing: TensorBacking::F32(OwnedBuffer::new(data)),
        })
    }

    /// Create a CPU Float16 tensor from owned IEEE-754 half-precision bit patterns.
    pub fn from_vec_f16_bits(data: Vec<u16>, shape: &[i64]) -> Result<Self> {
        validate_shape(shape, Some(data.len()))?;
        Ok(Self {
            retained_owner: None,
            reference_view: Mutex::new(None),
            shape: shape.to_vec(),
            dtype: DataType::Float16,
            backing: TensorBacking::F16(OwnedBuffer::new(data)),
        })
    }

    /// Create a CPU BFloat16 tensor from owned bfloat16 bit patterns.
    pub fn from_vec_bf16_bits(data: Vec<u16>, shape: &[i64]) -> Result<Self> {
        validate_shape(shape, Some(data.len()))?;
        Ok(Self {
            retained_owner: None,
            reference_view: Mutex::new(None),
            shape: shape.to_vec(),
            dtype: DataType::BFloat16,
            backing: TensorBacking::F16(OwnedBuffer::new(data)),
        })
    }

    /// Create a CPU tensor from owned i64 data.
    pub fn from_vec_i64(data: Vec<i64>, shape: &[i64]) -> Result<Self> {
        validate_shape(shape, Some(data.len()))?;
        Ok(Self {
            retained_owner: None,
            reference_view: Mutex::new(None),
            shape: shape.to_vec(),
            dtype: DataType::Int64,
            backing: TensorBacking::I64(OwnedBuffer::new(data)),
        })
    }

    /// Create a CPU tensor from raw little-endian element bytes of any dtype.
    ///
    /// This is the construction primitive for the backend-neutral
    /// component-session seam, which carries host tensors as opaque bytes so any
    /// dtype round-trips without a per-dtype host representation. `shape` must be
    /// fully static and `data.len()` must equal `numel * dtype.byte_size()`.
    pub fn from_raw_bytes(data: Vec<u8>, shape: &[i64], dtype: DataType) -> Result<Self> {
        crate::dtype::require_workflow_dtype(dtype)?;
        let numel = validate_shape(shape, None)?;
        let expected = numel.checked_mul(dtype.byte_size()).ok_or_else(|| ModelIoError::InvalidArgument(format!("tensor byte size overflows for shape {shape:?} at {dtype:?}; use a smaller allocation")))?;
        if data.len() != expected {
            return Err(ModelIoError::InvalidArgument(format!(
                "raw tensor byte length {} does not match a {:?} tensor of shape {:?} \
                 (expected {} bytes)",
                data.len(),
                dtype,
                shape,
                expected
            )));
        }
        // A `Vec<u8>` is only 1-byte aligned (and an empty one is the dangling
        // address `0x1`), but ORT hands this exact pointer back to every reader,
        // which casts it to the element type. Re-home it when necessary so the
        // tensor's data pointer is aligned for `dtype`.
        let data = ElementBytes::new(data);
        Ok(Self {
            retained_owner: None,
            reference_view: Mutex::new(None),
            shape: shape.to_vec(),
            dtype,
            backing: TensorBacking::Bytes(data),
        })
    }

    /// Get tensor shape.
    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    /// Get tensor data type.
    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    /// Total number of elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product::<i64>() as usize
    }

    /// Copy the tensor's raw little-endian element bytes out of a CPU tensor.
    ///
    /// Counterpart to [`Value::from_raw_bytes`] used by the backend-neutral
    /// component-session seam. The tensor must be host-resident (the pipeline
    /// component path runs on CPU); the returned buffer is `numel *
    /// dtype.byte_size()` bytes in row-major order.
    /// Whether this tensor's data lives in host memory the CPU may dereference.
    ///
    /// `GetTensorMutableData` hands back whatever address the tensor's allocator
    /// produced, which for a device-allocated value is a device pointer. Reading
    /// it as host memory is undefined behavior, so anything that dereferences the
    /// data pointer must check this first.
    pub fn is_host_resident(&self) -> Result<bool> {
        match &self.backing {
            TensorBacking::External {
                host_accessible, ..
            } => Ok(*host_accessible),
            TensorBacking::Alias { owner, .. } => owner.is_host_resident(),
            TensorBacking::Foreign(owner) => owner.is_host_resident(),
            _ => Ok(true),
        }
    }

    /// Return the allocator device ID recorded on this tensor.
    pub fn device_id(&self) -> Result<i32> {
        match &self.backing {
            TensorBacking::External { placement, .. } => Ok(placement.device_id()),
            TensorBacking::Alias { owner, .. } => owner.device_id(),
            TensorBacking::Foreign(owner) => owner.device_id(),
            _ => Ok(0),
        }
    }

    /// Borrow the tensor's raw little-endian element bytes.
    ///
    /// The borrowing counterpart to [`to_raw_bytes`](Self::to_raw_bytes), for
    /// readers that only scan the bytes (hashing, comparison) and would
    /// otherwise pay a full copy of a multi-megabyte tensor to do it.
    ///
    /// Errors for a device-resident tensor rather than handing back a slice over
    /// a device pointer.
    pub fn as_raw_bytes(&self) -> Result<&[u8]> {
        if !self.is_host_resident()? {
            return Err(ModelIoError::InvalidArgument(
                "cannot borrow bytes of a device-resident tensor; copy it to host first"
                    .to_string(),
            ));
        }
        let bytes = self.numel() * self.dtype.byte_size();
        // A zero-element tensor borrows nothing, so it never needs a data
        // pointer — ORT may return null or a dangling sentinel for one.
        if bytes == 0 {
            return Ok(&[]);
        }
        let ptr = self.data_ptr()?;
        // SAFETY: `ptr` points to at least `bytes` contiguous bytes of this
        // tensor's row-major allocation, checked host-resident above and kept
        // alive by `self`, which also bounds the returned slice's lifetime.
        // `u8` has alignment 1, so any non-null `ptr` satisfies the alignment
        // precondition.
        Ok(unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), bytes) })
    }

    pub fn to_raw_bytes(&self) -> Result<Vec<u8>> {
        self.ensure_host_accessible("to_raw_bytes")?;
        let bytes = self.numel() * self.dtype.byte_size();
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let ptr = self.data_ptr()?;
        // SAFETY: `ptr` points to at least `bytes` contiguous bytes of this
        // host-resident tensor's row-major allocation, kept alive by `self`;
        // `u8` has alignment 1, so any non-null `ptr` is suitably aligned.
        let slice = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), bytes) };
        Ok(slice.to_vec())
    }

    /// Copy tensor data out as f32 values.
    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        self.ensure_host_accessible("to_vec_f32")?;
        if self.dtype != DataType::Float32 {
            return Err(ModelIoError::InvalidArgument(format!(
                "requested f32 data from {:?} tensor",
                self.dtype
            )));
        }
        self.elements_to_vec(self.numel())
    }

    /// Copy tensor data out as f32 values, widening Float16 losslessly.
    ///
    /// Float32 tensors are copied directly; Float16 tensors are upcast via the
    /// IEEE-754 half → single conversion. Used by decode/logits/hidden-state
    /// readers that must consume fp16 GroupQueryAttention (GQA) outputs on the
    /// host without a separate device conversion pass.
    pub fn to_vec_f32_lossy(&self) -> Result<Vec<f32>> {
        self.ensure_host_accessible("to_vec_f32_lossy")?;
        match self.dtype {
            DataType::Float32 => self.to_vec_f32(),
            DataType::Float16 => {
                let numel = self.numel();
                if numel == 0 {
                    return Ok(Vec::new());
                }
                let data = self.data_ptr()?;
                // SAFETY: an fp16 tensor holds `numel` contiguous u16 elements at
                // `data`, valid until this Value is released; we only read here,
                // and `tensor_elements` upholds the alignment precondition.
                let bits = unsafe { tensor_elements::<u16>(data.cast::<u16>(), numel) };
                // Reinterpret the raw bits as f16 and widen with half's vectorized
                // slice conversion (hardware F16C when available), which is far
                // faster than a per-element `from_bits().to_f32()` scalar loop on
                // the hot logits path (~152K elements per decode step).
                let halves: &[half::f16] =
                    half::slice::HalfBitsSliceExt::reinterpret_cast(&bits[..]);
                Ok(half::slice::HalfFloatSliceExt::to_f32_vec(halves))
            }
            DataType::BFloat16 => Ok(self
                .to_vec_bf16_bits()?
                .into_iter()
                .map(|bits| half::bf16::from_bits(bits).to_f32())
                .collect()),
            other => Err(ModelIoError::InvalidArgument(format!(
                "cannot widen {other:?} tensor to f32"
            ))),
        }
    }

    /// Argmax over the final `vocab`-sized row of a `[.., vocab]` logits tensor.
    ///
    /// Reads the tensor in place and returns the index of the maximum element
    /// of its last row without allocating a host `Vec`. Semantics match the
    /// engine's greedy sampler exactly: NaNs are ignored, ties resolve to the
    /// lowest index, and an empty/all-NaN row selects index 0. Float16/BFloat16
    /// logits are widened with half's vectorized (hardware F16C) slice
    /// conversion before the scan, matching `to_vec_f32_lossy`.
    ///
    /// This is the host reduction behind the greedy decode fast path: instead
    /// of copying the whole ~150K-entry vocabulary out of the persistent logits
    /// buffer every token (and re-scanning it), the caller reads only the four
    /// bytes of the selected token id. The tensor must be host-readable
    /// (CPU-allocated), like every logits buffer the decode sessions bind as a
    /// CPU output.
    pub fn argmax_last_row(&self) -> Result<u32> {
        let vocab = self
            .shape
            .last()
            .copied()
            .filter(|dim| *dim > 0)
            .ok_or_else(|| {
                ModelIoError::InvalidArgument(format!(
                    "argmax_last_row requires a positive trailing dim, got shape {:?}",
                    self.shape
                ))
            })? as usize;
        let numel = self.numel();
        let offset = numel.checked_sub(vocab).ok_or_else(|| {
            ModelIoError::InvalidArgument(format!(
                "argmax_last_row row size {vocab} exceeds tensor length {numel}"
            ))
        })?;
        let data = self.data_ptr()?;
        // SAFETY: the tensor owns `numel` contiguous elements of `dtype` at
        // `data`, valid until the value is released; we only read the final row
        // `[offset, offset + vocab)`, which is in bounds by construction. The
        // row base is stepped in bytes so the arithmetic stays valid even when
        // `data` is not element-aligned, and `tensor_elements` then upholds the
        // alignment precondition itself.
        let row_base = unsafe { data.cast::<u8>().add(offset * self.dtype.byte_size()) };
        let index = match self.dtype {
            DataType::Float32 => {
                let row = unsafe { tensor_elements::<f32>(row_base.cast::<f32>(), vocab) };
                argmax_row_f32(&row)
            }
            DataType::Float16 => {
                let bits = unsafe { tensor_elements::<u16>(row_base.cast::<u16>(), vocab) };
                argmax_f16_bits(&bits)
            }
            DataType::BFloat16 => {
                let bits = unsafe { tensor_elements::<u16>(row_base.cast::<u16>(), vocab) };
                argmax_bf16_bits(&bits)
            }
            other => {
                return Err(ModelIoError::InvalidArgument(format!(
                    "argmax_last_row does not support {other:?} logits"
                )));
            }
        };
        Ok(index as u32)
    }

    /// Copy Float16 tensor data out as IEEE-754 half-precision bit patterns.
    pub fn to_vec_f16_bits(&self) -> Result<Vec<u16>> {
        self.ensure_host_accessible("to_vec_f16_bits")?;
        if self.dtype != DataType::Float16 {
            return Err(ModelIoError::InvalidArgument(format!(
                "requested Float16 data from {:?} tensor",
                self.dtype
            )));
        }
        self.elements_to_vec(self.numel())
    }

    /// Copy BFloat16 tensor data out as bfloat16 bit patterns.
    pub fn to_vec_bf16_bits(&self) -> Result<Vec<u16>> {
        self.ensure_host_accessible("to_vec_bf16_bits")?;
        if self.dtype != DataType::BFloat16 {
            return Err(ModelIoError::InvalidArgument(format!(
                "requested BFloat16 data from {:?} tensor",
                self.dtype
            )));
        }
        self.elements_to_vec(self.numel())
    }

    /// Copy tensor data out as i64 values.
    pub fn to_vec_i64(&self) -> Result<Vec<i64>> {
        self.ensure_host_accessible("to_vec_i64")?;
        if self.dtype != DataType::Int64 {
            return Err(ModelIoError::InvalidArgument(format!(
                "requested i64 data from {:?} tensor",
                self.dtype
            )));
        }
        self.elements_to_vec(self.numel())
    }

    /// Copy a Bool tensor out as canonical Rust booleans.
    pub fn to_vec_bool(&self) -> Result<Vec<bool>> {
        self.ensure_host_accessible("to_vec_bool")?;
        if self.dtype != DataType::Bool {
            return Err(ModelIoError::InvalidArgument(format!(
                "requested Bool data from {:?} tensor",
                self.dtype
            )));
        }
        Ok(self
            .elements_to_vec::<u8>(self.numel())?
            .into_iter()
            .map(|value| value != 0)
            .collect())
    }

    fn data_ptr(&self) -> Result<*mut std::ffi::c_void> {
        Ok(match &self.backing {
            TensorBacking::F32(data) => data.raw_ptr().cast(),
            TensorBacking::F16(data) => data.raw_ptr().cast(),
            TensorBacking::I64(data) => data.raw_ptr().cast(),
            TensorBacking::Bytes(data) => {
                debug_assert_eq!(data.len(), self.numel() * self.dtype.byte_size());
                data.as_ptr().cast()
            }
            TensorBacking::External { data, .. } => data.as_ptr(),
            TensorBacking::Alias {
                owner,
                element_offset,
            } => {
                if self.numel() == 0 {
                    return Ok(dangling_aligned(self.dtype));
                }
                let mut root = owner.as_ref();
                let mut offset = *element_offset;
                while let TensorBacking::Alias {
                    owner,
                    element_offset,
                } = &root.backing
                {
                    offset = offset.checked_add(*element_offset).ok_or_else(|| {
                        ModelIoError::InvalidArgument(
                            "tensor alias element offset overflows; use a smaller window".into(),
                        )
                    })?;
                    root = owner;
                }
                // SAFETY: admission checked every nested element window, and
                // all owners remain retained. Only compute a device address.
                unsafe { root.data_ptr()?.byte_add(offset * self.dtype.byte_size()) }
            }
            TensorBacking::Foreign(handle) => {
                if self.numel() == 0 {
                    return Ok(dangling_aligned(self.dtype));
                }
                return handle.data_ptr();
            }
        })
    }
    fn elements_to_vec<T: Copy>(&self, len: usize) -> Result<Vec<T>> {
        // SAFETY: typed public callers validate dtype, residency and numel.
        Ok(unsafe { tensor_elements::<T>(self.data_ptr()?.cast(), len) }.into_owned())
    }
    fn elements_mut_ptr<T>(&self) -> Result<*mut T> {
        let ptr = self.data_ptr()?.cast::<T>();
        if !ptr.is_aligned() {
            return Err(ModelIoError::InvalidArgument(format!(
                "tensor data pointer {ptr:p} is not aligned to {} bytes as {:?}; use an element-aligned allocation",
                std::mem::align_of::<T>(),
                self.dtype
            )));
        }
        Ok(ptr)
    }

    /// Return the address of the tensor data buffer. Intended for tests and
    /// decode-session diagnostics that need to verify buffer reuse.
    pub fn data_ptr_addr(&self) -> Result<usize> {
        Ok(self.data_ptr()? as usize)
    }

    /// Copy a host tensor into this existing host tensor without changing its
    /// OrtValue or buffer address. Stable workflow-island bindings use this to
    /// refresh request/loop inputs while preserving CUDA Graph replay addresses.
    pub fn copy_from_host(&self, source: &Value) -> Result<()> {
        self.ensure_host_accessible("copy_from_host destination")?;
        source.ensure_host_accessible("copy_from_host source")?;
        if self.dtype != source.dtype || self.shape != source.shape {
            return Err(ModelIoError::InvalidArgument(format!(
                "copy_from_host requires identical tensors, destination {:?} {:?}, source {:?} {:?}",
                self.dtype, self.shape, source.dtype, source.shape
            )));
        }
        let bytes = self
            .numel()
            .checked_mul(self.dtype.byte_size())
            .ok_or_else(|| {
                ModelIoError::InvalidArgument("copy_from_host tensor byte size overflows".into())
            })?;
        let destination = self.data_ptr()?;
        let source = source.data_ptr()?;
        // SAFETY: shape/dtype equality guarantees both tensor buffers contain
        // at least `bytes` bytes and do not overlap (distinct OrtValues).
        unsafe { std::ptr::copy_nonoverlapping(source, destination, bytes) };
        Ok(())
    }

    /// Copy an identically typed/shaped tensor between host and CUDA memory.
    ///
    /// CPU-to-CPU copies use ordinary host memory. Any copy involving device
    /// memory uses the selected CUDA device explicitly so callers can refresh
    /// stable graph-capture buffers without replacing their addresses.
    pub fn copy_from_cuda(&self, source: &Value, device_id: i32) -> Result<()> {
        if self.shape != source.shape || self.dtype != source.dtype {
            return Err(ModelIoError::InvalidArgument(format!(
                "CUDA tensor copy requires identical tensors, destination {:?} {:?}, source {:?} {:?}",
                self.dtype, self.shape, source.dtype, source.shape
            )));
        }

        let destination_host = self.is_host_resident()?;
        let source_host = source.is_host_resident()?;
        if destination_host && source_host {
            return self.copy_from_host(source);
        }
        #[cfg(feature = "cuda")]
        {
            let bytes = self
                .numel()
                .checked_mul(self.dtype.byte_size())
                .ok_or_else(|| {
                    ModelIoError::InvalidArgument("CUDA tensor copy byte size overflows".into())
                })?;
            let destination = self.data_ptr_addr()?;
            let source_ptr = source.data_ptr_addr()?;
            let _guard = crate::cuda_rt::DeviceGuard::set(device_id)?;
            match (destination_host, source_host) {
                (false, true) => {
                    crate::cuda_rt::memcpy_host_to_device(destination, source.as_raw_bytes()?)?
                }
                (true, false) => {
                    // SAFETY: destination is a host tensor with exactly `bytes`
                    // writable bytes and remains alive for the copy.
                    let destination_bytes =
                        unsafe { std::slice::from_raw_parts_mut(destination as *mut u8, bytes) };
                    crate::cuda_rt::memcpy_device_to_host(destination_bytes, source_ptr)?
                }
                (false, false) => {
                    crate::cuda_rt::memcpy_device_to_device(destination, source_ptr, bytes)?
                }
                (true, true) => unreachable!(),
            }
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = device_id;
            Err(ModelIoError::InvalidArgument(
                "tensor copy involves CUDA memory but this build has no CUDA support".into(),
            ))
        }
    }

    /// Enqueue a same-device CUDA copy without synchronizing the device.
    pub fn copy_from_cuda_async(&self, source: &Value, device_id: i32) -> Result<()> {
        if self.shape != source.shape || self.dtype != source.dtype {
            return Err(ModelIoError::InvalidArgument(format!(
                "asynchronous CUDA tensor copy requires identical tensors, destination {:?} {:?}, source {:?} {:?}",
                self.dtype, self.shape, source.dtype, source.shape
            )));
        }
        if self.is_host_resident()? || source.is_host_resident()? {
            return Err(ModelIoError::InvalidArgument(
                "asynchronous CUDA tensor copy requires device-resident tensors".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let bytes = self
                .numel()
                .checked_mul(self.dtype.byte_size())
                .ok_or_else(|| {
                    ModelIoError::InvalidArgument("CUDA tensor copy byte size overflows".into())
                })?;
            let _guard = crate::cuda_rt::DeviceGuard::set(device_id)?;
            crate::cuda_rt::memcpy_device_to_device_async(
                self.data_ptr_addr()?,
                source.data_ptr_addr()?,
                bytes,
            )
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = device_id;
            Err(ModelIoError::InvalidArgument(
                "asynchronous CUDA copy requires the cuda feature".into(),
            ))
        }
    }

    /// Copy this tensor into a newly allocated CPU tensor.
    pub fn to_host_from_cuda(&self, device_id: i32) -> Result<Self> {
        let host = Self::empty(&self.shape, self.dtype)?;
        host.copy_from_cuda(self, device_id)?;
        Ok(host)
    }

    /// Allocate an uninitialized tensor in CUDA device memory on `device_id`.
    ///
    /// The returned value *owns* its allocation: the backing
    /// [`crate::cuda_rt::CudaAllocation`] travels with the value and frees the
    /// device memory only when the value — and every
    /// [`alias_with_offset`](Self::alias_with_offset) view derived from it —
    /// has dropped.
    ///
    /// This exists so an interpreter construct can build a tensor *where its
    /// operands already are*. A destination that has to be allocated on the
    /// host and uploaded is a host round trip by another name, and the fused
    /// input of a speculative proposal step is exactly that destination.
    ///
    /// The contents are whatever the device last left there; every caller here
    /// overwrites the whole buffer, and [`fill_zero_device`](Self::fill_zero_device)
    /// is available for one that cannot.
    #[cfg(feature = "cuda")]
    pub fn empty_cuda(shape: &[i64], dtype: DataType, device_id: i32) -> Result<Self> {
        validate_shape(shape, None)?;
        let numel = shape.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim as usize).ok_or_else(|| {
                ModelIoError::InvalidArgument(format!("tensor shape too large: {shape:?}"))
            })
        })?;
        let bytes = numel.checked_mul(dtype.byte_size()).ok_or_else(|| {
            ModelIoError::InvalidArgument(format!("tensor {shape:?} byte size overflows usize"))
        })?;
        if bytes == 0 {
            return Err(ModelIoError::InvalidArgument(format!(
                "cannot allocate a device tensor with no elements (shape {shape:?}); an empty \
                 tensor has no device address to publish, so build it on the host instead"
            )));
        }
        let allocation = crate::cuda_rt::CudaAllocation::new(device_id, bytes)?;
        let device_ptr = allocation.device_ptr() as *mut std::ffi::c_void;
        let memory_info = MemoryPlacement::cuda(device_id);
        // SAFETY: `device_ptr` is this process's own `cudaMalloc` allocation on
        // `device_id`, valid for exactly `bytes`, and the returned value takes
        // ownership of the guard that frees it — so the allocation outlives the
        // value and every ORT use of it.
        unsafe {
            Self::from_external_memory_with_owner(
                device_ptr,
                bytes,
                shape,
                dtype,
                &memory_info,
                Box::new(allocation),
            )
        }
    }

    /// Zero every byte of a device-resident tensor.
    ///
    /// The companion to [`empty_cuda`](Self::empty_cuda): a buffer a caller
    /// cannot prove it fully overwrites is zeroed rather than left holding
    /// whatever the device last wrote there.
    #[cfg(feature = "cuda")]
    pub fn fill_zero_device(&self, device_id: i32) -> Result<()> {
        if self.is_host_resident()? {
            return Err(ModelIoError::InvalidArgument(
                "fill_zero_device requires a device-resident tensor; this one is on the host"
                    .into(),
            ));
        }
        let bytes = self
            .numel()
            .checked_mul(self.dtype.byte_size())
            .ok_or_else(|| {
                ModelIoError::InvalidArgument("device zero-fill byte size overflows usize".into())
            })?;
        if bytes == 0 {
            return Ok(());
        }
        let _guard = crate::cuda_rt::DeviceGuard::set(device_id)?;
        crate::cuda_rt::memset_zero(self.data_ptr_addr()?, bytes)
    }

    /// Borrow this tensor's elements as `f32`.
    ///
    /// The borrowing counterpart of [`to_vec_f32`](Self::to_vec_f32), for a
    /// reader that scans a large table (an embedding matrix, above all) and
    /// would otherwise pay a full copy of it to read one row.
    ///
    /// Errors for a non-`Float32` or device-resident tensor rather than
    /// reinterpreting bytes the caller did not ask for.
    pub fn as_slice_f32(&self) -> Result<&[f32]> {
        if self.dtype != DataType::Float32 {
            return Err(ModelIoError::InvalidArgument(format!(
                "as_slice_f32 requires a Float32 tensor, got {:?}",
                self.dtype
            )));
        }
        let bytes = self.as_raw_bytes()?;
        if bytes.is_empty() {
            return Ok(&[]);
        }
        // SAFETY-adjacent: `align_to` is safe, and the prefix/suffix check below
        // turns a hypothetically misaligned ORT allocation into an error rather
        // than undefined behaviour. ORT allocates tensors at least element
        // aligned, so the prefix is empty in practice.
        let (prefix, elements, suffix) = unsafe { bytes.align_to::<f32>() };
        if !prefix.is_empty() || !suffix.is_empty() {
            return Err(ModelIoError::InvalidArgument(
                "this tensor's buffer is not f32-aligned, so its elements cannot be borrowed; \
                 copy it with to_vec_f32 instead"
                    .into(),
            ));
        }
        Ok(elements)
    }

    /// Overwrite `bytes.len()` bytes starting `element_offset` elements into
    /// this host-resident tensor, leaving its OrtValue and buffer address
    /// unchanged.
    ///
    /// The dtype-agnostic scatter primitive: an interpreter construct
    /// assembling a tensor out of segments (the `concat(embed(token), carry)`
    /// fused input of a speculative proposal step) writes each segment into
    /// place rather than allocating a fresh buffer per step. The offset is in
    /// elements so a caller cannot produce a misaligned write by forgetting the
    /// dtype width.
    ///
    /// `bytes` must be a whole number of elements and must land entirely inside
    /// the tensor; both are errors rather than a truncated or wrapping write.
    pub fn write_raw_bytes_at(&self, element_offset: usize, bytes: &[u8]) -> Result<()> {
        self.ensure_host_accessible("write_raw_bytes_at")?;
        let element = self.dtype.byte_size();
        if !bytes.len().is_multiple_of(element) {
            return Err(ModelIoError::InvalidArgument(format!(
                "write_raw_bytes_at got {} bytes, which is not a whole number of {:?} elements \
                 ({element} bytes each)",
                bytes.len(),
                self.dtype
            )));
        }
        let count = bytes.len() / element;
        let end = element_offset.checked_add(count).ok_or_else(|| {
            ModelIoError::InvalidArgument("write_raw_bytes_at range overflows usize".into())
        })?;
        if end > self.numel() {
            return Err(ModelIoError::InvalidArgument(format!(
                "write_raw_bytes_at would write elements {element_offset}..{end} of a tensor with \
                 {} elements (shape {:?})",
                self.numel(),
                self.shape
            )));
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let base = self.data_ptr()?;
        // SAFETY: `base` points at this host-resident tensor's row-major
        // allocation of `numel() * element` bytes, and the destination window
        // was bounds-checked above; `u8` has alignment 1, so any non-null
        // `base` is suitably aligned. `copy` rather than `copy_nonoverlapping`
        // because nothing in the signature stops `bytes` from borrowing a
        // tensor that aliases this one -- an `alias_with_offset` view of the
        // same allocation is an ordinary `Value` -- and an overlapping
        // `copy_nonoverlapping` would be undefined behaviour rather than a
        // wrong answer.
        unsafe {
            let destination = base.cast::<u8>().add(element_offset * element);
            std::ptr::copy(bytes.as_ptr(), destination, bytes.len());
        }
        Ok(())
    }

    /// Overwrite the leading `data.len()` Int64 elements of this tensor in
    /// place, leaving the tensor's OrtValue (and its buffer address) unchanged.
    ///
    /// This is the update primitive for the static-shape captured decode loop:
    /// the persistent `input_ids` / `position_ids` / `attention_mask` buffers
    /// keep the fixed device/host addresses that a captured CUDA graph replays
    /// against, while their contents change every token. `data.len()` may be
    /// smaller than the tensor to update only a prefix (e.g. the valid region
    /// of a max-length attention mask).
    pub fn write_i64_prefix(&self, data: &[i64]) -> Result<()> {
        self.ensure_host_accessible("write_i64_prefix")?;
        if self.dtype != DataType::Int64 {
            return Err(ModelIoError::InvalidArgument(format!(
                "write_i64_prefix requires an Int64 tensor, got {:?}",
                self.dtype
            )));
        }
        if data.len() > self.numel() {
            return Err(ModelIoError::InvalidArgument(format!(
                "write_i64_prefix length {} exceeds tensor capacity {}",
                data.len(),
                self.numel()
            )));
        }
        if data.is_empty() {
            return Ok(());
        }
        let dst = self.elements_mut_ptr::<i64>()?;
        // SAFETY: `dst` points to at least `numel()` contiguous i64 elements
        // owned by this tensor and is element-aligned (checked above); we write
        // only the first `data.len()` of them.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len()) };
        Ok(())
    }

    /// Set `count` consecutive `Int64` elements starting at `start` to `value`,
    /// in place, without allocating a temporary buffer.
    ///
    /// Companion to [`write_i64_prefix`](Self::write_i64_prefix) for the
    /// captured-decode attention mask: the mask's valid region grows by one
    /// element per token, so each step fills only the newly-valid tail
    /// (typically a single element) instead of rewriting the whole prefix —
    /// keeping the captured-decode step O(1) rather than O(context).
    pub fn fill_i64_range(&self, start: usize, count: usize, value: i64) -> Result<()> {
        self.ensure_host_accessible("fill_i64_range")?;
        if self.dtype != DataType::Int64 {
            return Err(ModelIoError::InvalidArgument(format!(
                "fill_i64_range requires an Int64 tensor, got {:?}",
                self.dtype
            )));
        }
        let end = start.checked_add(count).ok_or_else(|| {
            ModelIoError::InvalidArgument("fill_i64_range range overflows usize".into())
        })?;
        if end > self.numel() {
            return Err(ModelIoError::InvalidArgument(format!(
                "fill_i64_range end {} exceeds tensor capacity {}",
                end,
                self.numel()
            )));
        }
        if count == 0 {
            return Ok(());
        }
        let base = self.elements_mut_ptr::<i64>()?;
        // SAFETY: `[start, start+count)` lies within the `numel()` contiguous
        // i64 elements owned by this tensor (checked above) and `base` is
        // element-aligned, so each written element is in bounds and aligned.
        unsafe {
            let dst = base.add(start);
            for offset in 0..count {
                dst.add(offset).write(value);
            }
        }
        Ok(())
    }

    /// Overwrite the leading `data.len()` `Int64` elements of a **CUDA
    /// device-resident** tensor in place via a host->device copy, leaving the
    /// tensor's OrtValue (and its device buffer address) unchanged.
    ///
    /// Device counterpart of [`write_i64_prefix`](Self::write_i64_prefix): the
    /// captured decode loop keeps `input_ids` / `position_ids` device-resident so
    /// the captured CUDA graph reads them in place on every replay (no per-step
    /// clear + re-bind of the IoBinding set — see the note on
    /// [`DecodeSession::step_captured`](crate::decode) and issue
    /// microsoft/onnxruntime#29782). `device_id` pins the copy to the tensor's
    /// CUDA device.
    #[cfg(feature = "cuda")]
    pub fn write_i64_prefix_device(&self, data: &[i64], device_id: i32) -> Result<()> {
        if self.dtype != DataType::Int64 {
            return Err(ModelIoError::InvalidArgument(format!(
                "write_i64_prefix_device requires an Int64 tensor, got {:?}",
                self.dtype
            )));
        }
        if data.len() > self.numel() {
            return Err(ModelIoError::InvalidArgument(format!(
                "write_i64_prefix_device length {} exceeds tensor capacity {}",
                data.len(),
                self.numel()
            )));
        }
        if data.is_empty() {
            return Ok(());
        }
        let dst = self.data_ptr_addr()?;
        // SAFETY: `data` is a valid `[i64]`; reinterpreting it as bytes for the
        // duration of this call yields exactly `size_of_val(data)` initialized
        // bytes with no aliasing concerns (read-only view).
        let src = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        let _guard = crate::cuda_rt::DeviceGuard::set(device_id)?;
        crate::cuda_rt::memcpy_host_to_device(dst, src)
    }

    /// Set `count` consecutive `Int64` elements starting at `start` of a **CUDA
    /// device-resident** tensor to `value`, in place, via a host->device copy.
    ///
    /// Device counterpart of [`fill_i64_range`](Self::fill_i64_range) for the
    /// captured-decode attention mask (see
    /// [`write_i64_prefix_device`](Self::write_i64_prefix_device)). Stages the
    /// `count` values in a host buffer and copies them to the tensor's device
    /// memory at the element offset `start`.
    #[cfg(feature = "cuda")]
    pub fn fill_i64_range_device(
        &self,
        start: usize,
        count: usize,
        value: i64,
        device_id: i32,
    ) -> Result<()> {
        if self.dtype != DataType::Int64 {
            return Err(ModelIoError::InvalidArgument(format!(
                "fill_i64_range_device requires an Int64 tensor, got {:?}",
                self.dtype
            )));
        }
        let end = start.checked_add(count).ok_or_else(|| {
            ModelIoError::InvalidArgument("fill_i64_range_device range overflows usize".into())
        })?;
        if end > self.numel() {
            return Err(ModelIoError::InvalidArgument(format!(
                "fill_i64_range_device end {} exceeds tensor capacity {}",
                end,
                self.numel()
            )));
        }
        if count == 0 {
            return Ok(());
        }
        let dst = self
            .data_ptr_addr()?
            .checked_add(start * std::mem::size_of::<i64>())
            .ok_or_else(|| {
                ModelIoError::InvalidArgument("fill_i64_range_device offset overflows usize".into())
            })?;
        let host = vec![value; count];
        // SAFETY: `host` is a valid `[i64; count]`; the byte view is read-only
        // and lives for the duration of the copy.
        let src = unsafe {
            std::slice::from_raw_parts(host.as_ptr().cast::<u8>(), std::mem::size_of_val(&host[..]))
        };
        let _guard = crate::cuda_rt::DeviceGuard::set(device_id)?;
        crate::cuda_rt::memcpy_host_to_device(dst, src)
    }

    /// Deep-copy this tensor into a fresh host-owned [`Value`] with its own
    /// buffer. Used to snapshot a persistent captured-decode output buffer so
    /// the caller can consume it while the original is reused on the next step.
    pub fn clone_owned(&self) -> Result<Value> {
        match self.dtype {
            DataType::Float32 => Value::from_vec_f32(self.to_vec_f32()?, &self.shape),
            DataType::Float16 => Value::from_vec_f16_bits(self.to_vec_f16_bits()?, &self.shape),
            DataType::BFloat16 => Value::from_vec_bf16_bits(self.to_vec_bf16_bits()?, &self.shape),
            DataType::Int64 => Value::from_vec_i64(self.to_vec_i64()?, &self.shape),
            // General, dtype-agnostic deep copy: round-trip the raw little-endian
            // element bytes for every remaining POD dtype (Bool, Int32, Int8,
            // Uint8/16/32/64, Int16, Float8*) rather than rejecting them per
            // dtype. `as_raw_bytes` errors precisely on a device-resident tensor
            // instead of reading a device pointer as host memory, so this never
            // silently corrupts a stray device value.
            other => Value::from_raw_bytes(self.as_raw_bytes()?.to_vec(), &self.shape, other),
        }
    }

    /// Zero one row of a rank-3 row-major tensor shaped `[B, N, D]`.
    pub fn zero_rank3_row(&mut self, row: usize) -> Result<()> {
        if self.shape.len() != 3 {
            return Err(ModelIoError::InvalidArgument(format!(
                "zero_rank3_row requires rank-3 tensor, got {:?}",
                self.shape
            )));
        }
        let batch = self.shape[0] as usize;
        if row >= batch {
            return Err(ModelIoError::InvalidArgument(format!(
                "row {row} out of range for batch {batch}"
            )));
        }
        let row_len = (self.shape[1] as usize)
            .checked_mul(self.shape[2] as usize)
            .ok_or_else(|| {
                ModelIoError::InvalidArgument(format!("tensor shape too large: {:?}", self.shape))
            })?;
        let start = row
            .checked_mul(row_len)
            .ok_or_else(|| ModelIoError::InvalidArgument("row offset overflow".into()))?;
        if row_len == 0 {
            return Ok(());
        }
        match &mut self.backing {
            TensorBacking::F32(data) => data[start..start + row_len].fill(0.0),
            TensorBacking::F16(data) => data[start..start + row_len].fill(0),
            TensorBacking::Foreign(_) => match self.dtype {
                DataType::Float32 => {
                    let ptr = self.elements_mut_ptr::<f32>()?;
                    // SAFETY: `start..start + row_len` lies within this tensor's
                    // row-major allocation, ORT returned a mutable data pointer,
                    // and the pointer is element-aligned (checked above).
                    unsafe { std::slice::from_raw_parts_mut(ptr.add(start), row_len) }.fill(0.0);
                }
                DataType::Float16 | DataType::BFloat16 => {
                    let ptr = self.elements_mut_ptr::<u16>()?;
                    // SAFETY: same bounds/invariants as the Float32 branch.
                    unsafe { std::slice::from_raw_parts_mut(ptr.add(start), row_len) }.fill(0);
                }
                dtype => {
                    return Err(ModelIoError::InvalidArgument(format!(
                        "cannot zero static-cache row for dtype {dtype:?}"
                    )));
                }
            },
            TensorBacking::I64(_) | TensorBacking::Bytes(_) | TensorBacking::Alias { .. } => {
                return Err(ModelIoError::InvalidArgument(
                    "cannot zero row for non-owned or non-KV tensor".into(),
                ));
            }
            TensorBacking::External { .. } => {
                // The buffer may live on a device, and this path writes through
                // a host pointer. Refusing is the only safe answer: the caller
                // owns the memory and knows how to clear it where it lives.
                return Err(ModelIoError::InvalidArgument(
                    "cannot zero a row of an externally owned tensor from the host; the buffer \
                     may be device memory. Clear it through whatever allocated it, or pass an \
                     owned tensor instead"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    /// Repack selected rows to the prefix of a rank-3 row-major tensor.
    pub fn pack_rank3_rows_to_prefix(&mut self, sources: &[usize]) -> Result<()> {
        if self.shape.len() != 3 {
            return Err(ModelIoError::InvalidArgument(format!(
                "pack_rank3_rows_to_prefix requires rank-3 tensor, got {:?}",
                self.shape
            )));
        }
        let batch = self.shape[0] as usize;
        if sources.iter().any(|&row| row >= batch) {
            return Err(ModelIoError::InvalidArgument(format!(
                "row pack sources {sources:?} out of range for batch {batch}"
            )));
        }
        let row_len = (self.shape[1] as usize)
            .checked_mul(self.shape[2] as usize)
            .ok_or_else(|| {
                ModelIoError::InvalidArgument(format!("tensor shape too large: {:?}", self.shape))
            })?;
        if row_len == 0 || sources.is_empty() {
            return Ok(());
        }
        match &mut self.backing {
            TensorBacking::F32(data) => {
                let mut prefix = Vec::with_capacity(sources.len() * row_len);
                for &src in sources {
                    let start = src * row_len;
                    prefix.extend_from_slice(&data[start..start + row_len]);
                }
                data[..prefix.len()].copy_from_slice(&prefix);
            }
            TensorBacking::F16(data) => {
                let mut prefix = Vec::with_capacity(sources.len() * row_len);
                for &src in sources {
                    let start = src * row_len;
                    prefix.extend_from_slice(&data[start..start + row_len]);
                }
                data[..prefix.len()].copy_from_slice(&prefix);
            }
            TensorBacking::Foreign(_) => match self.dtype {
                DataType::Float32 => {
                    let ptr = self.elements_mut_ptr::<f32>()?;
                    let mut prefix = Vec::with_capacity(sources.len() * row_len);
                    for &src in sources {
                        // SAFETY: `src` was range-checked above and `ptr` is
                        // element-aligned (checked by `tensor_elements_mut_ptr`).
                        let row =
                            unsafe { std::slice::from_raw_parts(ptr.add(src * row_len), row_len) };
                        prefix.extend_from_slice(row);
                    }
                    // SAFETY: the prefix length is at most the tensor allocation,
                    // and `ptr` is element-aligned.
                    unsafe {
                        std::slice::from_raw_parts_mut(ptr, prefix.len()).copy_from_slice(&prefix);
                    }
                }
                DataType::Float16 | DataType::BFloat16 => {
                    let ptr = self.elements_mut_ptr::<u16>()?;
                    let mut prefix = Vec::with_capacity(sources.len() * row_len);
                    for &src in sources {
                        // SAFETY: same bounds/alignment invariants as the
                        // Float32 branch.
                        let row =
                            unsafe { std::slice::from_raw_parts(ptr.add(src * row_len), row_len) };
                        prefix.extend_from_slice(row);
                    }
                    // SAFETY: the prefix length is at most the tensor allocation,
                    // and `ptr` is element-aligned.
                    unsafe {
                        std::slice::from_raw_parts_mut(ptr, prefix.len()).copy_from_slice(&prefix);
                    }
                }
                dtype => {
                    return Err(ModelIoError::InvalidArgument(format!(
                        "cannot pack static-cache rows for dtype {dtype:?}"
                    )));
                }
            },
            TensorBacking::I64(_) | TensorBacking::Bytes(_) | TensorBacking::Alias { .. } => {
                return Err(ModelIoError::InvalidArgument(
                    "cannot pack rows for non-owned or non-KV tensor".into(),
                ));
            }
            TensorBacking::External { .. } => {
                // Same reasoning as zeroing: this repacks through a host
                // pointer, and an external buffer may be device memory.
                return Err(ModelIoError::InvalidArgument(
                    "cannot repack rows of an externally owned tensor from the host; the buffer \
                     may be device memory. Repack it through whatever allocated it, or pass an \
                     owned tensor instead"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    /// Create a no-copy tensor alias over the prefix of an existing tensor.
    ///
    /// The returned OrtValue has its own shape but points at the same underlying
    /// tensor data as `owner`. `owner` is kept alive by the alias backing.
    pub fn alias_with_shape(owner: Arc<Value>, shape: &[i64]) -> Result<Self> {
        Self::alias_with_offset(owner, 0, shape)
    }

    /// Create a no-copy tensor view starting `element_offset` elements into
    /// `owner`.
    ///
    /// The offset is in *elements*, not bytes, so a caller cannot accidentally
    /// produce a misaligned view by forgetting the dtype width — the one class
    /// of mistake a byte offset invites and that a device pointer will not
    /// diagnose until a kernel reads garbage.
    ///
    /// The view is backed by `TensorBacking::Alias(owner)`, so the owner — and
    /// with it any device allocation or IO binding it holds — outlives every
    /// value derived from it. That is the same guarantee an output binding's
    /// alias relies on, and it is what makes a device-resident slice safe to
    /// hold across a step without copying it anywhere.
    ///
    /// Residency is preserved: this never moves bytes and never consults the
    /// host, so a view of a device tensor is a device tensor. What it cannot do
    /// is express a *strided* window — a slice along an inner axis is not a
    /// contiguous range, and asking for one here would silently return the
    /// wrong elements. Callers that need one must copy on whatever owns the
    /// buffer.
    pub fn alias_with_offset(
        owner: Arc<Value>,
        element_offset: usize,
        shape: &[i64],
    ) -> Result<Self> {
        validate_shape(shape, None)?;
        let alias_numel = shape.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim as usize).ok_or_else(|| {
                ModelIoError::InvalidArgument(format!("tensor shape too large: {shape:?}"))
            })
        })?;
        let window_end = element_offset.checked_add(alias_numel).ok_or_else(|| {
            ModelIoError::InvalidArgument(format!(
                "alias offset {element_offset} plus {alias_numel} elements overflows"
            ))
        })?;
        if window_end > owner.numel() {
            return Err(ModelIoError::InvalidArgument(format!(
                "alias shape {:?} at element offset {} needs {} elements, past the end of owner \
                 shape {:?} with {} elements",
                shape,
                element_offset,
                window_end,
                owner.shape(),
                owner.numel()
            )));
        }
        Ok(Self {
            retained_owner: None,
            reference_view: Mutex::new(None),
            shape: shape.to_vec(),
            dtype: owner.dtype,
            backing: TensorBacking::Alias {
                owner,
                element_offset,
            },
        })
    }

    /// Create a no-copy view over a contiguous range of axis zero.
    ///
    /// Axis zero is the outermost row-major axis, so this range is one
    /// contiguous element window. The shared owner keeps host or device storage
    /// alive until every derived view has dropped.
    pub fn axis0_view(owner: Arc<Value>, start: usize, len: usize) -> Result<Self> {
        let first = owner.shape.first().copied().ok_or_else(|| {
            ModelIoError::InvalidArgument(
                "axis0_view requires a tensor with rank at least one".into(),
            )
        })?;
        let axis_extent = usize::try_from(first).map_err(|_| {
            ModelIoError::InvalidArgument(format!(
                "axis0_view requires a non-negative axis-zero extent, got {first}"
            ))
        })?;
        let end = start.checked_add(len).ok_or_else(|| {
            ModelIoError::InvalidArgument(format!(
                "axis0_view start {start} plus length {len} overflows"
            ))
        })?;
        if end > axis_extent {
            return Err(ModelIoError::InvalidArgument(format!(
                "axis0_view range {start}..{end} exceeds axis-zero extent {axis_extent}"
            )));
        }
        let row_elements = owner.shape[1..].iter().try_fold(1usize, |total, &extent| {
            let extent = usize::try_from(extent).map_err(|_| {
                ModelIoError::InvalidArgument(format!(
                    "axis0_view requires non-negative trailing extents, got shape {:?}",
                    owner.shape
                ))
            })?;
            total.checked_mul(extent).ok_or_else(|| {
                ModelIoError::InvalidArgument(format!(
                    "axis0_view trailing shape is too large: {:?}",
                    owner.shape
                ))
            })
        })?;
        let element_offset = start.checked_mul(row_elements).ok_or_else(|| {
            ModelIoError::InvalidArgument(format!(
                "axis0_view element offset overflows for start {start} and row width {row_elements}"
            ))
        })?;
        let mut shape = owner.shape.clone();
        shape[0] = i64::try_from(len).map_err(|_| {
            ModelIoError::InvalidArgument(format!("axis0_view length {len} does not fit i64"))
        })?;
        Self::alias_with_offset(owner, element_offset, &shape)
    }

    /// Convert an owned tensor into a no-copy alias with the requested shape.
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn into_alias_with_shape(owner: Value, shape: &[i64]) -> Result<Self> {
        Self::alias_with_shape(Arc::new(owner), shape)
    }

    /// Create a no-copy tensor view while retaining a shared allocation owner.
    pub fn alias_from_shared_owner(owner: Arc<Value>, shape: &[i64]) -> Result<Self> {
        Self::alias_with_shape(owner, shape)
    }

    /// If this value is a no-copy alias over a shared owner, produce another
    /// alias over the same owner (O(1), no byte copy). Returns `None` for
    /// owned-backing tensors, which must be deep-copied to be shared.
    ///
    /// This lets read-only, per-step-invariant inputs (e.g. an encoder-decoder's
    /// static cross-attention KV) be re-bound every decode step without
    /// reallocating or memcpy-ing the underlying buffer.
    pub fn try_alias_clone(&self) -> Option<Result<Value>> {
        match &self.backing {
            // Re-aliasing reproduces the *same window*, offset included: an
            // alias that carried only its shape would silently rebase to the
            // owner's prefix.
            TensorBacking::Alias {
                owner,
                element_offset,
            } => Some(Value::alias_with_offset(
                Arc::clone(owner),
                *element_offset,
                &self.shape,
            )),
            // An external allocation this value *owns* (e.g. a native `Tensor`'s
            // device memory) can be aliased in O(1): re-wrap the same allocation
            // as another external value sharing the owner `Arc`, so both keep it
            // alive with no byte copy. This is what lets a device-resident value
            // flow through the interpreter's `clone_value` fast path instead of
            // failing a host read. A pure borrow (`owner: None`) has no lifetime
            // guarantee to share, so it is not alias-cloneable.
            TensorBacking::External {
                host_accessible,
                owner: Some(owner),
                ..
            } => Some(self.alias_external_with_owner(*host_accessible, Arc::clone(owner))),
            _ => None,
        }
    }

    /// Re-wrap this value's external allocation as another `External` value that
    /// shares `owner`, keeping the same shape/dtype/memory. O(1), no byte copy.
    fn alias_external_with_owner(
        &self,
        host_accessible: bool,
        owner: Arc<dyn core::any::Any + Send + Sync>,
    ) -> Result<Value> {
        let TensorBacking::External {
            data, placement, ..
        } = &self.backing
        else {
            return Err(ModelIoError::InvalidArgument("external alias requires externally owned tensor storage; retain the original external owner".into()));
        };
        Ok(Self {
            retained_owner: None,
            reference_view: Mutex::new(None),
            shape: self.shape.clone(),
            dtype: self.dtype,
            backing: TensorBacking::External {
                data: *data,
                placement: placement.clone(),
                host_accessible,
                owner: Some(owner),
            },
        })
    }
}

fn host_zeros<T: Clone>(len: usize, zero: T, shape: &[i64], dtype: DataType) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|error| ModelIoError::InvalidArgument(format!(
        "cannot allocate {len} host elements for {dtype:?} tensor with shape {shape:?}: {error}; reduce tensor dimensions or the requested memory footprint"
    )))?;
    data.resize(len, zero);
    Ok(data)
}

fn validate_shape(shape: &[i64], actual_len: Option<usize>) -> Result<usize> {
    let mut expected_len = 1usize;
    for &dim in shape {
        if dim < 0 {
            return Err(ModelIoError::InvalidArgument(format!(
                "tensor shape contains negative dimension: {shape:?}"
            )));
        }
        let dim = usize::try_from(dim).map_err(|_| ModelIoError::InvalidArgument(format!("tensor dimension {dim} does not fit this platform's address width for shape {shape:?}; use smaller dimensions")))?;
        expected_len = expected_len.checked_mul(dim).ok_or_else(|| {
            ModelIoError::InvalidArgument(format!("tensor shape too large: {shape:?}"))
        })?;
    }
    if let Some(actual_len) = actual_len
        && actual_len != expected_len
    {
        return Err(ModelIoError::InvalidArgument(format!(
            "data length {actual_len} doesn't match shape {shape:?} (expected {expected_len})"
        )));
    }
    Ok(expected_len)
}

/// Wrap `data` as a tensor living where `memory_info` says it does.
///
/// Split from [`create_tensor_with_data`] so a caller can hand ORT memory it
/// allocated itself. The memory info is what tells ORT whether the pointer is
/// host or device; getting it wrong makes ORT read device memory as host
/// addresses, so it is a parameter rather than an assumption.

/// Read-only view of `len` elements of `T` at a raw ORT tensor data pointer.
///
/// `slice::from_raw_parts` requires the pointer to be aligned for `T` **even
/// when `len` is 0**, and ORT hands back whatever pointer the tensor holds — it
/// does not re-align a buffer supplied through `CreateTensorWithDataAsOrtValue`.
/// This borrows in place on the fast path (every tensor this crate allocates,
/// and every ORT-allocated output, is element-aligned) and falls back to an
/// owned byte-wise copy when it is not, so a misaligned buffer is read
/// correctly instead of being turned into an unaligned slice.
///
/// # Safety
///
/// `ptr` must point to `len` contiguous, initialized `T`s that outlive the
/// returned borrow, and `T` must be a plain-old-data type for which every bit
/// pattern of `size_of::<T>()` bytes is a valid value.
pub unsafe fn tensor_elements<'a, T: Copy>(ptr: *const T, len: usize) -> Cow<'a, [T]> {
    if len == 0 {
        return Cow::Borrowed(&[]);
    }
    if ptr.is_aligned() {
        // SAFETY: aligned, non-null, and valid for `len` elements per the
        // function contract.
        return Cow::Borrowed(unsafe { std::slice::from_raw_parts(ptr, len) });
    }
    let mut out = Vec::<T>::with_capacity(len);
    // SAFETY: both sides are copied as bytes (alignment 1), the source is valid
    // for `len * size_of::<T>()` bytes per the contract, and `out` has exactly
    // that much freshly reserved capacity in a distinct allocation. `T` is POD,
    // so the copied bytes initialize `len` valid values.
    unsafe {
        std::ptr::copy_nonoverlapping(
            ptr.cast::<u8>(),
            out.as_mut_ptr().cast::<u8>(),
            std::mem::size_of::<T>() * len,
        );
        out.set_len(len);
    }
    Cow::Owned(out)
}

/// Pointer to this tensor's elements as `*mut T`, for **in-place** writes.
///
/// The mutating helpers cannot route around a misaligned buffer the way
/// [`tensor_elements`] does — writing through a staging copy would not update
/// the tensor — so misalignment is reported instead of being ignored. Our own
/// constructors guarantee alignment, so this can only fire for a buffer handed
/// in through [`Value::from_external_memory`].
/// Index of the maximum value in `row`, ignoring NaNs.
///
/// Matches the engine greedy sampler exactly: a vectorizable horizontal max
/// followed by a first-match search (so ties resolve to the lowest index), and
/// an empty/all-NaN row yields 0. Both passes are branch-free per element, so
/// the compiler autovectorizes them over the ~150K-entry vocabulary.
fn argmax_row_f32(row: &[f32]) -> usize {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return row.iter().position(|value| !value.is_nan()).unwrap_or(0);
    }
    row.iter().position(|&value| value == max).unwrap_or(0)
}

/// Number of half-precision elements widened per chunk in [`argmax_half_bits`].
///
/// Sized so the scratch buffer (`CHUNK * 4` bytes = 16 KiB) stays on the stack
/// and comfortably within L1, while remaining large enough that half's
/// F16C-accelerated slice conversion and the two f32 reductions per chunk still
/// autovectorize with negligible per-chunk overhead.
const ARGMAX_WIDEN_CHUNK: usize = 4096;

/// Argmax over half-precision bits (f16 or bf16), ignoring NaNs, matching
/// [`argmax_row_f32`] exactly (max wins, lowest index on ties, index 0 for
/// empty/all-NaN/all-`-inf` input).
///
/// Widening to f32 first is worth ~2x over a scalar branch-on-NaN bit-keying
/// loop (94us vs 200us over a 151,936-entry vocabulary on this box): both the
/// F16C widen and the f32 `max` fold autovectorize, whereas a loop-carried
/// max/index update does not. Rather than widen the whole row into one heap
/// `Vec<f32>` (a ~600 KiB allocation for a large vocab), this streams the row
/// through a fixed 16 KiB stack buffer `ARGMAX_WIDEN_CHUNK` elements at a time.
/// Each chunk still runs two vectorized passes (a `max` fold, then a `position`
/// scan only when that chunk beats the running best), so the SIMD win is kept
/// with zero heap allocation. Strict `>` comparison across chunks preserves the
/// lowest-index-wins tie-break.
fn argmax_half_bits<H>(halves: &[H]) -> usize
where
    [H]: half::slice::HalfFloatSliceExt,
{
    use half::slice::HalfFloatSliceExt;
    let mut scratch = [0f32; ARGMAX_WIDEN_CHUNK];
    let mut best_value = f32::NEG_INFINITY;
    let mut best_index = 0usize;
    let mut found = false;
    for (chunk_index, chunk) in halves.chunks(ARGMAX_WIDEN_CHUNK).enumerate() {
        let widened = &mut scratch[..chunk.len()];
        chunk.convert_to_f32_slice(widened);
        let chunk_max = widened.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if let Some(offset) = widened.iter().position(|&value| value == chunk_max)
            && (!found || chunk_max > best_value)
        {
            best_value = chunk_max;
            best_index = chunk_index * ARGMAX_WIDEN_CHUNK + offset;
            found = true;
        }
    }
    if found { best_index } else { 0 }
}

/// Argmax over raw binary16 bits, ignoring NaNs, matching [`argmax_row_f32`].
fn argmax_f16_bits(bits: &[u16]) -> usize {
    let halves: &[half::f16] = half::slice::HalfBitsSliceExt::reinterpret_cast(bits);
    argmax_half_bits(halves)
}

/// Argmax over raw bfloat16 bits, ignoring NaNs, matching [`argmax_row_f32`].
fn argmax_bf16_bits(bits: &[u16]) -> usize {
    let halves: &[half::bf16] = half::slice::HalfBitsSliceExt::reinterpret_cast(bits);
    argmax_half_bits(halves)
}

/// A non-null, correctly aligned address for a tensor that owns no bytes.
///
/// ORT requires a non-null data pointer even when the tensor has zero elements,
/// and every reader casts that pointer to the element type, so it has to carry
/// the element alignment even though nothing may dereference it.
fn dangling_aligned(dtype: DataType) -> *mut std::ffi::c_void {
    std::ptr::without_provenance_mut::<u8>(dtype.byte_size().max(1)).cast()
}

#[cfg(test)]
mod argmax_tests {
    use super::{argmax_bf16_bits, argmax_f16_bits, argmax_row_f32};

    /// Reference argmax mirroring the engine greedy sampler: max ignoring NaN,
    /// lowest index on ties, index 0 for empty/all-NaN input.
    fn reference(values: &[f32]) -> usize {
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if max == f32::NEG_INFINITY {
            return values.iter().position(|value| !value.is_nan()).unwrap_or(0);
        }
        values.iter().position(|&v| v == max).unwrap_or(0)
    }

    #[test]
    fn matches_reference_on_various_rows() {
        let rows: &[&[f32]] = &[
            &[],
            &[1.0, 3.0, 3.0],
            &[3.0, 1.0, 3.0],
            &[-1.0, -2.0, -0.5],
            &[f32::NEG_INFINITY, f32::NEG_INFINITY],
            &[f32::NAN, f32::NEG_INFINITY],
            &[0.0, f32::NAN, 2.0, f32::NAN, 2.0],
            &[f32::NAN, f32::NAN],
            &[f32::INFINITY, 5.0, f32::INFINITY],
            &[-0.0, 0.0],
        ];
        for row in rows {
            assert_eq!(argmax_row_f32(row), reference(row), "mismatch for {row:?}");
        }
    }

    #[test]
    fn ties_pick_lowest_index() {
        assert_eq!(argmax_row_f32(&[2.0, 2.0, 2.0]), 0);
        assert_eq!(argmax_row_f32(&[1.0, 2.0, 2.0]), 1);
    }

    #[test]
    fn ignores_nan_and_handles_all_nan() {
        assert_eq!(argmax_row_f32(&[f32::NAN, 1.0, f32::NAN]), 1);
        assert_eq!(argmax_row_f32(&[f32::NAN, f32::NAN]), 0);
        assert_eq!(argmax_row_f32(&[f32::NAN, f32::NEG_INFINITY]), 1);
        assert_eq!(argmax_row_f32(&[f32::NEG_INFINITY; 3]), 0);
        for values in [
            vec![f32::NAN, f32::NEG_INFINITY],
            vec![f32::NEG_INFINITY; 3],
        ] {
            let f16 = values
                .iter()
                .map(|&value| half::f16::from_f32(value).to_bits())
                .collect::<Vec<_>>();
            let bf16 = values
                .iter()
                .map(|&value| half::bf16::from_f32(value).to_bits())
                .collect::<Vec<_>>();
            assert_eq!(argmax_f16_bits(&f16), reference(&values));
            assert_eq!(argmax_bf16_bits(&bf16), reference(&values));
        }
    }

    /// Exercise the chunked, no-alloc half-precision argmax across chunk
    /// boundaries (row length > `ARGMAX_WIDEN_CHUNK`) with the winner in a
    /// later chunk, cross-chunk ties, NaNs, and the all-NaN fallback.
    #[test]
    fn half_argmax_matches_reference_across_chunks() {
        let len = super::ARGMAX_WIDEN_CHUNK * 2 + 123;
        let cases: &[(usize, f32)] = &[
            (0, 3.0),
            (super::ARGMAX_WIDEN_CHUNK - 1, 3.0),
            (super::ARGMAX_WIDEN_CHUNK, 3.0),
            (super::ARGMAX_WIDEN_CHUNK + 7, 3.0),
            (len - 1, 3.0),
        ];
        for &(peak, value) in cases {
            let mut f32_row = vec![1.0f32; len];
            f32_row[peak] = value;
            // A cross-chunk tie a few chunks later must NOT displace the
            // lowest-index winner.
            if peak + super::ARGMAX_WIDEN_CHUNK < len {
                f32_row[peak + super::ARGMAX_WIDEN_CHUNK] = value;
            }
            let f16_bits: Vec<u16> = f32_row
                .iter()
                .map(|&v| half::f16::from_f32(v).to_bits())
                .collect();
            let bf16_bits: Vec<u16> = f32_row
                .iter()
                .map(|&v| half::bf16::from_f32(v).to_bits())
                .collect();
            assert_eq!(
                argmax_f16_bits(&f16_bits),
                reference(&f32_row),
                "f16 peak {peak}"
            );
            assert_eq!(
                argmax_bf16_bits(&bf16_bits),
                reference(&f32_row),
                "bf16 peak {peak}"
            );
        }

        // NaNs are ignored; a single finite value in a later chunk wins.
        let mut nan_row = vec![f32::NAN; len];
        nan_row[super::ARGMAX_WIDEN_CHUNK + 5] = 1.0;
        let nan_bits: Vec<u16> = nan_row
            .iter()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .collect();
        assert_eq!(argmax_f16_bits(&nan_bits), super::ARGMAX_WIDEN_CHUNK + 5);

        // All-NaN falls back to index 0.
        let all_nan: Vec<u16> = vec![half::f16::from_f32(f32::NAN).to_bits(); len];
        assert_eq!(argmax_f16_bits(&all_nan), 0);
    }

    // A cheap xorshift so the parity fuzz has no external dependency.
    fn next_rand(state: &mut u64) -> u16 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 16) as u16
    }

    #[test]
    fn f16_bits_argmax_matches_widened_reference_exhaustively() {
        // For every representable half value at a fixed row position, the f16
        // reducer must select exactly what widening to f32 and scanning would.
        let others: [u16; 5] = [
            0x0000, // +0
            0x3C00, // +1
            0xBC00, // -1
            0x7BFF, // max finite
            0xFBFF, // min finite
        ];
        for raw in 0u16..=u16::MAX {
            for &other in &others {
                let bits = [other, raw, other];
                let widened: Vec<f32> = bits
                    .iter()
                    .map(|&b| half::f16::from_bits(b).to_f32())
                    .collect();
                assert_eq!(
                    argmax_f16_bits(&bits),
                    reference(&widened),
                    "f16 mismatch raw={raw:#06x} other={other:#06x}",
                );
            }
        }
    }

    #[test]
    fn f16_bits_argmax_matches_reference_on_random_rows() {
        let mut state = 0x9E3779B97F4A7C15u64;
        for _ in 0..2000 {
            let len = 1 + (next_rand(&mut state) % 64) as usize;
            let bits: Vec<u16> = (0..len).map(|_| next_rand(&mut state)).collect();
            let widened: Vec<f32> = bits
                .iter()
                .map(|&b| half::f16::from_bits(b).to_f32())
                .collect();
            assert_eq!(
                argmax_f16_bits(&bits),
                reference(&widened),
                "f16 random mismatch bits={bits:#06x?}",
            );
        }
    }

    #[test]
    fn bf16_bits_argmax_matches_reference_on_random_rows() {
        let mut state = 0xD1B54A32D192ED03u64;
        for _ in 0..4000 {
            let len = 1 + (next_rand(&mut state) % 64) as usize;
            let bits: Vec<u16> = (0..len).map(|_| next_rand(&mut state)).collect();
            let widened: Vec<f32> = bits
                .iter()
                .map(|&b| half::bf16::from_bits(b).to_f32())
                .collect();
            assert_eq!(
                argmax_bf16_bits(&bits),
                reference(&widened),
                "bf16 random mismatch bits={bits:#06x?}",
            );
        }
    }

    #[test]
    fn f16_bits_argmax_handles_signed_zero_and_all_nan() {
        // -0.0 then +0.0 => both equal max, lowest index wins.
        assert_eq!(argmax_f16_bits(&[0x8000, 0x0000]), 0);
        // A NaN (0x7E00) beside a finite value must be skipped.
        assert_eq!(argmax_f16_bits(&[0x7E00, 0x3C00]), 1);
        // All-NaN => index 0.
        assert_eq!(argmax_f16_bits(&[0x7E00, 0xFE00]), 0);
    }
}

#[cfg(test)]
mod reference_owner_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Reference(Arc<AtomicUsize>);
    impl Drop for Reference {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    #[test]
    fn failed_reference_creation_is_retryable_and_success_keeps_one_owner() {
        let value = Value::from_vec_f32(vec![1., 2.], &[2]).unwrap();
        let dropped = Arc::new(AtomicUsize::new(0));
        let fail = value.with_reference_view::<Reference, ()>(
            || {
                Err(ModelIoError::InvalidArgument(
                    "reference initialization refused".into(),
                ))
            },
            |_| (),
        );
        assert!(
            fail.unwrap_err()
                .to_string()
                .contains("initialization refused")
        );
        value
            .with_reference_view(|| Ok(Reference(dropped.clone())), |_| ())
            .unwrap();
        value
            .with_reference_view::<Reference, ()>(
                || panic!("successful reference must be reused"),
                |_| (),
            )
            .unwrap();
        let alias = Value::into_alias_with_shape(value, &[1, 2]).unwrap();
        assert_eq!(alias.to_vec_f32().unwrap(), [1., 2.]);
        assert_eq!(dropped.load(Ordering::SeqCst), 0);
        drop(alias);
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
    }
    #[test]
    fn unsupported_workflow_dtype_rejects_before_storage_or_reference_creation() {
        for dtype in [
            DataType::String,
            DataType::Undefined,
            DataType::Float64,
            DataType::Uint4,
            DataType::Float6E3M2,
        ] {
            assert!(
                Value::empty(&[2], dtype)
                    .err()
                    .expect("unsupported dtype")
                    .to_string()
                    .contains("does not support")
            );
            assert!(Value::from_raw_bytes(vec![0; 16], &[2], dtype).is_err());
        }
    }
}
