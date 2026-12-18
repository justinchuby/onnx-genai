//! The owned, device-aware [`Tensor`] handed to and returned from
//! native inference, plus the isolated
//! host-buffer accessors it and the executor share.
//!
//! ## Placement decision (design open question, §20 / plan §2.D)
//!
//! The plan flagged *where* the real tensor type should live as an open
//! question: keep it in `nxrt-session`, or hoist it into a shared
//! `onnx-runtime-tensor` crate. For Phase 1 (CPU only) it lives **here**: the
//! type is a thin owner over an [`nxrt_ep_api::DeviceBuffer`] plus the
//! IR vocabulary ([`DataType`], [`TensorLayout`], shape) — nothing CPU-specific
//! leaks into its shape. When `ep-cuda` lands and non-host tensors need DLPack
//! import/export and cross-device copies, this is a mechanical move into a
//! shared crate that both the session and the C-API can depend on; nothing in
//! its public surface here presumes a host device beyond the accessors, which
//! already gate on [`DeviceId::is_host_accessible`].
//!
//! ## The single `unsafe` seam
//!
//! A [`DeviceBuffer`] hands out only raw base pointers; reading or writing the
//! bytes is `unsafe` and sound only on host-accessible devices. Every direct
//! host read in this crate funnels through [`host_bytes`], while writes use the
//! owning execution provider's host-copy API, so the rest of the crate — the
//! executor and the public API — is safe Rust over the EP contract.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use nxrt_ep_api::{
    DeviceBuffer, DeviceGraphToken, DeviceValidationRegistration, DeviceValidationToken,
    ExecutionProvider, ExternalDeviceAllocation,
};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{DataType, DeviceId, TensorLayout, checked_expected_bytes, read_vec_le};

use crate::sequence::{SequenceError, SequenceResult, clone_shape};
use crate::{Result, TensorError};

/// Minimum alignment for native typed Host access to this element type.
pub fn host_dtype_alignment(dtype: DataType) -> usize {
    match dtype {
        DataType::Float16 | DataType::BFloat16 | DataType::Int16 | DataType::Uint16 => 2,
        DataType::Float32 | DataType::Int32 | DataType::Uint32 | DataType::Complex64 => 4,
        DataType::Float64 | DataType::Int64 | DataType::Uint64 | DataType::Complex128 => 8,
        _ => 1,
    }
}

/// Copy a validated range of fixed-width elements between contiguous buffers.
/// Packed elements are low-bit first, and bits outside the destination range
/// (including its padding) are left intact.
pub fn copy_storage_elements(
    dtype: DataType,
    src: &[u8],
    src_start: usize,
    dst: &mut [u8],
    dst_start: usize,
    count: usize,
) {
    if count == 0 {
        return;
    }
    let width = dtype.byte_size();
    if width != 0 {
        let src_start = src_start * width;
        let dst_start = dst_start * width;
        let n = count * width;
        dst[dst_start..dst_start + n].copy_from_slice(&src[src_start..src_start + n]);
        return;
    }

    let bits = dtype.bit_size();
    debug_assert!((1..8).contains(&bits));
    // Split the offset to avoid multiplying a potentially large element index
    // by the bit width before dividing by eight.
    let position = |index: usize| {
        let partial = (index % 8) * bits;
        (index / 8 * bits + partial / 8, partial % 8)
    };
    let mask = (1u16 << bits) - 1;
    for offset in 0..count {
        let (source, shift) = position(src_start + offset);
        let mut word = u16::from(src[source]);
        if shift + bits > 8 {
            word |= u16::from(src[source + 1]) << 8;
        }
        let lane = (word >> shift) & mask;
        let (target, shift) = position(dst_start + offset);
        let target_mask = mask << shift;
        let value = lane << shift;
        dst[target] = (dst[target] & !(target_mask as u8)) | value as u8;
        if shift + bits > 8 {
            dst[target + 1] = (dst[target + 1] & !((target_mask >> 8) as u8)) | (value >> 8) as u8;
        }
    }
}

/// A process-wide, already-initialized CPU execution provider used to back
/// user-constructed [`Tensor`]s (host `malloc`/`free` is global, so any
/// `CpuExecutionProvider` can free any other's CPU allocation).
#[doc(hidden)]
pub fn shared_cpu_ep() -> Arc<CpuExecutionProvider> {
    static EP: OnceLock<Arc<CpuExecutionProvider>> = OnceLock::new();
    EP.get_or_init(|| {
        let mut ep = CpuExecutionProvider::with_resources_and_backend(
            Default::default(),
            nxrt_ep_cpu::CpuBackend::detect(),
        );
        // This allocation-only provider uses explicit host detection, not process overrides.
        let _ = ep.initialize(&Default::default());
        Arc::new(ep)
    })
    .clone()
}

/// The shared CPU execution provider as an [`ExecutionProvider`] trait object.
///
/// Exposed so callers building a [`Tensor`] from *borrowed* host memory (e.g.
/// the Python binding's zero-copy DLPack import) can supply the allocator
/// [`Tensor::from_borrowed_parts_with_guard`] requires. Because a borrowed
/// buffer is never actually freed by the EP, any CPU provider suffices.
pub fn cpu_allocator() -> Arc<dyn ExecutionProvider> {
    shared_cpu_ep()
}

/// Lifetime owner of one actual device allocation and its original allocator.
///
/// Sharing this owner keeps the original DeviceBuffer, managed charge and any
/// foreign import guard alive. The final owner returns that exact buffer to
/// its EP; the EP may retain funded idle storage or quarantine a failed release.
/// A lifetime reference grants no read/write access and issues no new quota.
///
/// Sequence values currently use read-only aliases. Their copy-on-write policy
/// belongs to sequence restoration, independently of this backing lifetime.
#[doc(hidden)]
pub struct TensorBackingOwner {
    buffer: Option<DeviceBuffer>,
    allocator: Arc<dyn ExecutionProvider>,
    import_guard: Option<Box<dyn core::any::Any + Send + Sync>>,
    binding_retirement: Option<BindingRetirement>,
}

struct BindingRetirement {
    registration: DeviceValidationRegistration,
    release_allowed: AtomicBool,
}

/// Original managed backing retained for a persistent native input wrap.
/// This grants lifetime only, never permission to read or mutate the bytes.
/// Clone only when installing/replacing a native cache entry; invocation paths
/// borrow the existing lease. The caller must preserve completion barriers.
#[repr(transparent)]
#[derive(Clone, Debug)]
pub struct PersistentInputBacking(Arc<TensorBackingOwner>);

impl PersistentInputBacking {
    fn new(
        buffer: DeviceBuffer,
        allocator: Arc<dyn ExecutionProvider>,
        registration: DeviceValidationRegistration,
    ) -> Self {
        Self(Arc::new(TensorBackingOwner {
            buffer: Some(buffer),
            allocator,
            import_guard: None,
            binding_retirement: Some(BindingRetirement {
                registration,
                release_allowed: AtomicBool::new(true),
            }),
        }))
    }

    /// Permanently quarantine this original allocation after device completion
    /// cannot be proven. Every clone observes the same state; retaining or
    /// reshaping the binding cannot authorize access again.
    pub fn invalidate_completion(&self) {
        self.0
            .binding_retirement
            .as_ref()
            .expect("persistent backing has binding retirement state")
            .release_allowed
            .store(false, Ordering::Release);
    }

    pub fn completion_is_valid(&self) -> bool {
        self.0
            .binding_retirement
            .as_ref()
            .expect("persistent backing has binding retirement state")
            .release_allowed
            .load(Ordering::Acquire)
    }

    pub fn identity(&self) -> nxrt_memory_api::AllocationIdentity {
        self.0
            .buffer()
            .managed_owner()
            .expect("persistent backing retains its managed owner")
            .identity()
    }

    pub fn device(&self) -> DeviceId {
        self.0.buffer().device()
    }

    pub fn len(&self) -> usize {
        self.0.buffer().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Count live handles to this owner without cloning it.
    #[doc(hidden)]
    pub fn owner_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }

    /// Observe the owner's liveness without gaining a handle that can be upgraded.
    #[doc(hidden)]
    pub fn owner_count_probe(&self) -> impl Fn() -> usize + use<> {
        let owner = Arc::downgrade(&self.0);
        move || owner.strong_count()
    }
}

// SAFETY: only retain_input_backing constructs this private-field wrapper,
// after verifying the exact managed owner and provider's lifetime stability
// proof. Every retained clone keeps that same owner/allocator/retirement state.
unsafe impl nxrt_ep_api::RetainedInputBacking for PersistentInputBacking {
    fn identity(&self) -> nxrt_memory_api::AllocationIdentity {
        self.identity()
    }
    fn device(&self) -> DeviceId {
        self.device()
    }
    fn base(&self) -> nxrt_ep_api::DevicePtr {
        nxrt_ep_api::DevicePtr(self.0.buffer().as_ptr())
    }
    fn len(&self) -> usize {
        self.len()
    }
    fn completion_is_valid(&self) -> bool {
        self.completion_is_valid()
    }
    fn invalidate_completion(&self) {
        self.invalidate_completion();
    }
    fn retain(&self) -> Box<dyn nxrt_ep_api::RetainedInputBacking> {
        Box::new(self.clone())
    }
}

impl TensorBackingOwner {
    /// Adopt an owned EP allocation.
    ///
    /// # Safety
    /// `allocator` must be the exact owner that can deallocate `buffer`.
    #[doc(hidden)]
    pub unsafe fn new(allocator: Arc<dyn ExecutionProvider>, buffer: DeviceBuffer) -> Arc<Self> {
        Arc::new(Self {
            buffer: Some(buffer),
            allocator,
            import_guard: None,
            binding_retirement: None,
        })
    }

    fn with_guard(
        allocator: Arc<dyn ExecutionProvider>,
        buffer: DeviceBuffer,
        import_guard: Option<Box<dyn core::any::Any + Send + Sync>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            buffer: Some(buffer),
            allocator,
            import_guard,
            binding_retirement: None,
        })
    }

    #[doc(hidden)]
    pub fn buffer(&self) -> &DeviceBuffer {
        self.buffer
            .as_ref()
            .expect("TensorBackingOwner buffer taken only during ownership transfer or final Drop")
    }

    #[doc(hidden)]
    pub fn allocator(&self) -> &Arc<dyn ExecutionProvider> {
        &self.allocator
    }

    /// Create a non-owning, read-only alias for executor dispatch.
    ///
    /// # Safety
    /// Keep a strong reference to this owner alive until the returned alias and
    /// all work using it retire. Never use the alias to write to the allocation.
    #[doc(hidden)]
    pub unsafe fn read_only_alias(&self) -> DeviceBuffer {
        let buffer = self.buffer();
        // SAFETY: `self` owns the allocation and the executor keeps an Arc<Self>
        // alive for at least as long as this alias. The alias is never freed by
        // the EP because it is marked borrowed.
        unsafe {
            DeviceBuffer::from_borrowed_parts(
                buffer.as_ptr() as *mut std::ffi::c_void,
                buffer.device(),
                buffer.len(),
                buffer.alignment(),
            )
        }
    }

    /// Transfer an unguarded allocation back to executor ownership.
    /// A foreign import guard must travel with its backing for its whole lifetime.
    #[doc(hidden)]
    pub fn try_into_buffer(mut self) -> std::result::Result<DeviceBuffer, Self> {
        if self.import_guard.is_some() || self.binding_retirement.is_some() {
            return Err(self);
        }
        Ok(self
            .buffer
            .take()
            .expect("TensorBackingOwner buffer taken only by ownership transfer or final Drop"))
    }
}

impl std::fmt::Debug for TensorBackingOwner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TensorBackingOwner")
            .field("device", &self.buffer().device())
            .field("len", &self.buffer().len())
            .field("ptr", &self.buffer().as_ptr())
            .finish()
    }
}

impl Drop for TensorBackingOwner {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            if self
                .binding_retirement
                .as_ref()
                .is_none_or(|retirement| retirement.release_allowed.load(Ordering::Acquire))
            {
                let _ = self.allocator.deallocate(buffer);
            } else {
                // Preserve the original manager's quarantine and charges.
                drop(buffer);
            }
        }
        let _ = self.import_guard.take();
        if let Some(mut retirement) = self.binding_retirement.take()
            && let Err(error) = self
                .allocator
                .unregister_device_validation_owner(&mut retirement.registration)
        {
            eprintln!(
                "[nxrt-session] persistent backing final release could not unregister validation owner {}: {error}; retaining its registration and provider context because completion is unproven; recreate the provider process to clear this quarantine",
                retirement.registration.owner().get()
            );
            // An unsuccessful unregister cannot authorize destruction of slot
            // state or its provider/code context. Preserve both together.
            std::mem::forget((retirement.registration, Arc::clone(&self.allocator)));
        }
    }
}

/// Borrow the raw bytes of a host-accessible device buffer.
///
/// # Safety
///
/// `buffer` must live on a host-accessible device (asserted) and own a valid
/// allocation of `buffer.len()` initialized bytes (the EP contract for
/// [`DeviceBuffer`]). The returned slice borrows `buffer`, so it cannot outlive
/// it. No concurrent writer may exist for the borrow's duration — enforced by
/// the `&DeviceBuffer` shared borrow in safe code.
#[doc(hidden)]
pub unsafe fn host_bytes(buffer: &DeviceBuffer) -> &[u8] {
    // SAFETY: the caller guarantees the complete Host allocation is readable.
    unsafe { host_prefix(buffer, buffer.len()) }
}

/// # Safety
/// The first `len` bytes must be initialized and must not have a concurrent writer.
unsafe fn host_prefix(buffer: &DeviceBuffer, len: usize) -> &[u8] {
    // SAFETY: this is exactly the initialized prefix promised by the caller.
    unsafe { host_range(buffer, 0..len) }
}

/// # Safety
/// The byte range must be initialized and must not have a concurrent writer.
pub(crate) unsafe fn host_range(buffer: &DeviceBuffer, range: std::ops::Range<usize>) -> &[u8] {
    assert!(
        buffer.device().is_host_accessible(),
        "host_bytes on non-host device {:?}",
        buffer.device()
    );
    assert!(
        range.start <= range.end && range.end <= buffer.len(),
        "Host tensor exceeds its backing allocation"
    );
    if buffer.is_empty() {
        return &[];
    }
    // SAFETY: host-accessible device (asserted) means `as_ptr` is a real,
    // non-null host address for this nonempty allocation. Range is within the
    // allocation and the caller guarantees its initialization.
    unsafe {
        std::slice::from_raw_parts(buffer.as_ptr().cast::<u8>().add(range.start), range.len())
    }
}

/// An owned, host-resident, device-aware tensor (§5, §20.2).
///
/// Owns the [`DeviceBuffer`] that holds its elements and the EP that must free
/// it. On Phase-1 CPU the buffer is a host allocation, so [`Tensor::as_bytes`]
/// and the typed accessors read it directly; the design leaves room for
/// non-host devices (the accessors gate on host accessibility).
pub struct Tensor {
    /// Element type.
    pub dtype: DataType,
    /// Logical shape (static dims).
    pub shape: Vec<usize>,
    /// Physical layout of [`Tensor::buffer`]. Row-major contiguous for tensors
    /// this crate produces.
    pub layout: TensorLayout,
    device: DeviceId,
    /// Host strings own UTF-8 values, never a raw memory allocation.
    storage: TensorStorage,
    /// The constructor-certified readable prefix, not allocation capacity or
    /// an extent recomputed after public shape/dtype changes.
    initialized_prefix_bytes: usize,
    /// The EP that allocated [`Tensor::buffer`] and must deallocate it.
    allocator: Arc<dyn ExecutionProvider>,
    /// Optional opaque guard that owns *foreign* memory this tensor merely
    /// borrows (e.g. a DLPack `DLManagedTensor` imported zero-copy). It is
    /// `None` for every tensor that owns its own allocation. When present,
    /// [`Tensor::buffer`] is a **borrowed** [`DeviceBuffer`] aliasing memory the
    /// guard is responsible for releasing; the guard's own `Drop` runs the
    /// foreign deleter exactly once. [`Drop`] takes it **after** the buffer is
    /// deallocated (a no-op for borrowed buffers) so the memory is never freed
    /// while the buffer still aliases it. The concrete type lives in the caller
    /// crate (the Python binding) — this crate only stores and drops it, so it
    /// stays free of DLPack ABI knowledge.
    import_guard: Option<Box<dyn core::any::Any + Send + Sync>>,
    /// True only when `import_guard` exclusively owns a writable host-accessible
    /// allocation adopted via `HostTensorAllocator::adopt_plugin_output`.
    writable_guard: bool,
    retained_host_owner: Option<PersistentInputBacking>,
}

enum TensorStorage {
    Raw(Option<DeviceBuffer>),
    Strings(Arc<Vec<String>>),
}

impl TensorStorage {
    fn raw(&self) -> Option<&DeviceBuffer> {
        match self {
            Self::Raw(buffer) => buffer.as_ref(),
            Self::Strings(_) => None,
        }
    }

    fn raw_mut(&mut self) -> Option<&mut DeviceBuffer> {
        match self {
            Self::Raw(buffer) => buffer.as_mut(),
            Self::Strings(_) => None,
        }
    }

    fn take_raw(&mut self) -> Option<DeviceBuffer> {
        match self {
            Self::Raw(buffer) => buffer.take(),
            Self::Strings(_) => None,
        }
    }
}

/// Debug counters for host traffic explicitly requested through a persistent
/// device binding.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DeviceBindingTransferStats {
    pub host_upload_calls: u64,
    pub host_upload_bytes: u64,
    pub host_download_calls: u64,
    pub host_download_bytes: u64,
}

/// The parameters for [`DeviceIoBinding::allocate`], grouped so the constructor
/// takes a single spec rather than a long positional argument list.
#[doc(hidden)]
pub struct DeviceBindingSpec {
    pub input_name: String,
    pub bind_input: bool,
    pub output_name: Option<String>,
    pub dtype: DataType,
    pub physical_shape: Vec<usize>,
    pub logical_shape: Vec<usize>,
    /// Whether graph inputs see the valid prefix rather than allocation capacity.
    pub expose_logical_input_shape: bool,
    /// Whether an attention-mask binding that exposes its logical length for
    /// multi-token prefill may nonetheless be **frozen to physical capacity for a
    /// single-token decode step** (its causal-window arithmetic saturates at
    /// `q_seq == 1`, so a frozen mask is byte-identical and stays CUDA-graph
    /// capture-eligible). Only meaningful together with a mask input binding.
    pub decode_freeze_safe_mask: bool,
    pub fixed_physical_strides: bool,
    /// Bytes reserved in the allocation. Defaults to the physical shape's byte
    /// size; larger values let a binding grow its exposed shape without moving.
    pub allocation_bytes: Option<usize>,
    /// Byte ranges to commit immediately. Eager providers ignore this because
    /// allocation already commits the whole buffer.
    pub committed_ranges: Option<Vec<std::ops::Range<usize>>>,
}

impl DeviceBindingSpec {
    fn validate_geometry(&self) -> Result<(&str, usize)> {
        let name = binding_name(
            self.bind_input,
            &self.input_name,
            self.output_name.as_deref(),
        )?;
        validate_logical_shape(name, &self.physical_shape, &self.logical_shape)?;
        let required = required_binding_bytes(self.dtype, &self.physical_shape, name)?.max(1);
        Ok((name, required))
    }
}

/// The graph port used in diagnostics for this binding.
#[doc(hidden)]
pub fn binding_name<'a>(
    bind_input: bool,
    input: &'a str,
    output: Option<&'a str>,
) -> Result<&'a str> {
    if bind_input {
        return Ok(input);
    }
    output.ok_or_else(|| TensorError::ExternalBuffer {
        binding: input.to_string(),
        reason:
            "it binds neither an input nor an output; select a graph port for this device binding"
                .into(),
    })
}

#[doc(hidden)]
pub fn required_binding_bytes(
    dtype: DataType,
    physical_shape: &[usize],
    binding: &str,
) -> Result<usize> {
    if dtype == DataType::String {
        return Err(TensorError::Internal(format!(
            "device binding '{binding}' cannot represent tensor(string); pass a Tensor::from_strings host input or collect a host output"
        )));
    }
    checked_expected_bytes(dtype, physical_shape).ok_or_else(|| TensorError::ShapeOverflow {
        value: format!("device binding '{binding}'"),
        dims: physical_shape.to_vec(),
    })
}

#[doc(hidden)]
pub fn validate_binding_capacity(
    binding: &str,
    dtype: DataType,
    physical_shape: &[usize],
    required: usize,
    available: usize,
) -> Result<()> {
    if available < required {
        return Err(TensorError::ExternalBuffer {
            binding: binding.to_string(),
            reason: format!(
                "{physical_shape:?} of {dtype:?} needs {required} bytes but the allocation has {available}; pass a larger buffer or reduce the physical shape"
            ),
        });
    }
    Ok(())
}

/// The parameters for [`DeviceIoBinding::from_external_memory`], grouped the
/// same way [`DeviceBindingSpec`] groups the allocating constructor's.
///
/// `ptr`/`len_bytes` describe memory the **caller** owns; the rest describes how
/// the graph should see it.
pub struct ExternalMemorySpec {
    /// Graph input to bind. Empty when the binding is output-only.
    pub input_name: String,
    /// Whether the buffer is bound as a graph input at all. `false` gives an
    /// output-only binding: the graph writes into the caller's memory without
    /// reading it first.
    pub bind_input: bool,
    pub output_name: Option<String>,
    pub dtype: DataType,
    pub physical_shape: Vec<usize>,
    pub logical_shape: Vec<usize>,
    /// Base address of the caller's allocation, on the session's device.
    pub ptr: *mut core::ffi::c_void,
    /// Length of the caller's allocation in bytes.
    pub len_bytes: usize,
}

impl ExternalMemorySpec {
    /// Describe a dense read-only input backed by an external allocation.
    ///
    /// Binding this descriptor still requires the caller to keep the owner
    /// alive, use the correct provider device and complete all device work.
    pub fn dense_input(
        input_name: impl Into<String>,
        dtype: DataType,
        shape: &[usize],
        allocation: &(impl ExternalDeviceAllocation + ?Sized),
    ) -> Self {
        Self::input(
            input_name,
            None::<String>,
            dtype,
            shape.to_vec(),
            shape.to_vec(),
            allocation.address().as_ptr(),
            allocation.byte_len(),
        )
    }

    /// Describe a dense write-only output backed by an external allocation.
    ///
    /// The unsafe binding call requires exclusive access to that allocation
    /// until every write and binding has completed.
    pub fn dense_output(
        output_name: impl Into<String>,
        dtype: DataType,
        shape: &[usize],
        allocation: &mut (impl ExternalDeviceAllocation + ?Sized),
    ) -> Self {
        Self::output(
            output_name,
            dtype,
            shape.to_vec(),
            shape.to_vec(),
            allocation.address().as_ptr(),
            allocation.byte_len(),
        )
    }

    /// A buffer bound as a graph input, optionally aliased by an output.
    pub fn input(
        input_name: impl Into<String>,
        output_name: Option<impl Into<String>>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
        ptr: *mut core::ffi::c_void,
        len_bytes: usize,
    ) -> Self {
        Self {
            input_name: input_name.into(),
            bind_input: true,
            output_name: output_name.map(Into::into),
            dtype,
            physical_shape,
            logical_shape,
            ptr,
            len_bytes,
        }
    }

    /// A buffer the graph only writes to.
    pub fn output(
        output_name: impl Into<String>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
        ptr: *mut core::ffi::c_void,
        len_bytes: usize,
    ) -> Self {
        Self {
            input_name: String::new(),
            bind_input: false,
            output_name: Some(output_name.into()),
            dtype,
            physical_shape,
            logical_shape,
            ptr,
            len_bytes,
        }
    }
}

/// Persistent tensor storage with checked device I/O and completion.
///
/// ```compile_fail
/// # use nxrt_tensor::DeviceIoBinding;
/// fn bypass_completion(binding: &DeviceIoBinding) {
///     let _ = binding.buffer();
/// }
/// ```
pub struct DeviceIoBinding {
    input_name: String,
    bind_input: bool,
    output_name: Option<String>,
    pub dtype: DataType,
    physical_shape: Vec<usize>,
    logical_shape: Vec<usize>,
    /// Whether graph inputs see the valid prefix rather than allocation capacity.
    expose_logical_input_shape: bool,
    /// Whether a logical-exposing mask binding may be frozen to physical capacity
    /// for a single-token decode step (see [`DeviceBindingSpec::decode_freeze_safe_mask`]).
    decode_freeze_safe_mask: bool,
    /// Keep the physical allocation's row strides while exposing a smaller
    /// logical shape. Stateful record buffers use this to keep every batch row
    /// at a fixed, capture-stable address as the record cursor grows.
    fixed_physical_strides: bool,
    buffer: Option<DeviceBuffer>,
    retained_owner: Option<PersistentInputBacking>,
    allocator: Arc<dyn ExecutionProvider>,
    transfer_stats: DeviceBindingTransferStats,
    /// Most recent graph generation that captured this address. A stale token
    /// cannot reset another executor's graph.
    device_graph_token: Option<DeviceGraphToken>,
    /// Setup-time registered owner of this binding's sticky validation slot.
    validation_registration: Option<DeviceValidationRegistration>,
    /// Exact deferred-validation generation whose output was submitted into
    /// this binding. Foreign bindings never receive this token.
    device_validation: Option<DeviceValidationToken>,
}

impl DeviceIoBinding {
    #[doc(hidden)]
    pub fn allocate(
        allocator: Arc<dyn ExecutionProvider>,
        spec: DeviceBindingSpec,
    ) -> Result<Self> {
        Self::allocate_aligned(allocator, spec, TensorLayout::contiguous().alignment)
    }

    /// Allocate the binding directly with a stricter alignment requirement.
    pub fn allocate_aligned(
        allocator: Arc<dyn ExecutionProvider>,
        spec: DeviceBindingSpec,
        alignment: usize,
    ) -> Result<Self> {
        let (binding, required) = spec.validate_geometry()?;
        if !alignment.is_power_of_two() || alignment < TensorLayout::contiguous().alignment {
            return Err(TensorError::ExternalBuffer {
                binding: binding.into(),
                reason: format!(
                    "allocation alignment {alignment} is invalid; supply a power of two at least as large as the contiguous tensor alignment"
                ),
            });
        }
        let allocation_bytes = spec.allocation_bytes.unwrap_or(required).max(1);
        validate_binding_capacity(
            binding,
            spec.dtype,
            &spec.physical_shape,
            required,
            allocation_bytes,
        )?;
        let DeviceBindingSpec {
            input_name,
            bind_input,
            output_name,
            dtype,
            physical_shape,
            logical_shape,
            expose_logical_input_shape,
            decode_freeze_safe_mask,
            fixed_physical_strides,
            allocation_bytes: _,
            committed_ranges,
        } = spec;
        let allocator_for_buffer = allocator.clone();
        let default_range;
        let ranges = match committed_ranges.as_deref() {
            Some(ranges) => ranges,
            None => {
                default_range = 0..allocation_bytes;
                std::slice::from_ref(&default_range)
            }
        };
        let buffer =
            allocator_for_buffer.allocate_committed(allocation_bytes, alignment, ranges)?;
        let validation_registration = match allocator.register_device_validation_owner() {
            Ok(registration) => registration,
            Err(error) => {
                let mut buffer = buffer;
                buffer.require_backing_release();
                if let Err(cleanup) = allocator.deallocate(buffer) {
                    return Err(TensorError::DeviceBindingRollbackFailed {
                        binding: input_name,
                        initialization: Box::new(error),
                        cleanup: Box::new(cleanup),
                    });
                }
                return Err(error.into());
            }
        };
        Ok(Self {
            input_name,
            bind_input,
            output_name,
            dtype,
            physical_shape,
            logical_shape,
            expose_logical_input_shape,
            decode_freeze_safe_mask,
            fixed_physical_strides,
            buffer: Some(buffer),
            retained_owner: None,
            allocator,
            transfer_stats: DeviceBindingTransferStats::default(),
            device_graph_token: None,
            validation_registration: Some(validation_registration),
            device_validation: None,
        })
    }

    /// Wrap memory the **caller** allocated, rather than allocating here.
    ///
    /// This is the native counterpart of handing ONNX Runtime an externally
    /// allocated tensor: it lets a memory manager outside this crate own the
    /// device allocation and lend it to a session for the binding's lifetime.
    /// Without it the only way to get a persistent device binding is to let the
    /// EP allocate, which puts the bytes outside any external budget.
    ///
    /// The binding **borrows**: `Drop` will not free `ptr`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee all of:
    /// * `ptr` is non-null, points to at least `expected_bytes(dtype,
    ///   physical_shape)` bytes on the EP's device, and is aligned to at least
    ///   the contiguous-layout alignment.
    /// * The allocation outlives this binding **and** every run that reads or
    ///   writes it, including any captured device graph that recorded its
    ///   address.
    /// * No other live handle writes to the same memory while this binding
    ///   exists; the binding assumes exclusive access.
    ///
    /// The byte-length requirement is checked and reported; the lifetime and
    /// aliasing requirements cannot be, which is why this is `unsafe`.
    #[doc(hidden)]
    pub unsafe fn from_external_memory(
        allocator: Arc<dyn ExecutionProvider>,
        spec: DeviceBindingSpec,
        ptr: *mut core::ffi::c_void,
        len_bytes: usize,
    ) -> Result<Self> {
        let (binding, required) = spec.validate_geometry()?;
        validate_binding_capacity(
            binding,
            spec.dtype,
            &spec.physical_shape,
            required,
            len_bytes,
        )?;
        // Borrowed memory only has to satisfy the dtype's alignment. The EP's
        // 64-byte figure is an *allocation* requirement it imposes on memory it
        // hands out, not a precondition for reading memory someone else owns —
        // the same distinction the zero-copy initializer path already makes.
        let alignment = host_dtype_alignment(spec.dtype);
        if !ptr.is_null() && !ptr.addr().is_multiple_of(alignment) {
            return Err(TensorError::ExternalBuffer {
                binding: binding.to_string(),
                reason: format!(
                    "it is at address {:#x}, which is not a multiple of the {alignment}-byte \
                     alignment {:?} requires; allocate it with at least that alignment",
                    ptr.addr(),
                    spec.dtype
                ),
            });
        }
        // SAFETY: delegated to this function's own contract; the size check
        // above is the part that can be verified here.
        let buffer = unsafe {
            DeviceBuffer::from_borrowed_mut_parts(ptr, allocator.device_id(), required, alignment)
        }
        .ok_or_else(|| TensorError::ExternalBuffer {
            binding: binding.to_string(),
            reason: "it is null; pass the address of a real allocation".to_string(),
        })?;
        let DeviceBindingSpec {
            input_name,
            bind_input,
            output_name,
            dtype,
            physical_shape,
            logical_shape,
            expose_logical_input_shape,
            decode_freeze_safe_mask,
            fixed_physical_strides,
            allocation_bytes: _,
            committed_ranges: _,
        } = spec;
        let validation_registration = allocator.register_device_validation_owner()?;
        Ok(Self {
            input_name,
            bind_input,
            output_name,
            dtype,
            physical_shape,
            logical_shape,
            expose_logical_input_shape,
            decode_freeze_safe_mask,
            fixed_physical_strides,
            buffer: Some(buffer),
            retained_owner: None,
            allocator,
            transfer_stats: DeviceBindingTransferStats::default(),
            device_graph_token: None,
            validation_registration: Some(validation_registration),
            device_validation: None,
        })
    }

    /// Cold registration of the actual managed owner for persistent native use.
    /// Mapping changes remain disabled after export. Later invocation access
    /// still requires the binding's normal exclusive/synchronous protocol.
    pub fn retain_input_backing(&mut self) -> Result<PersistentInputBacking> {
        self.require_usable()?;
        if let Some(owner) = &self.retained_owner {
            return Ok(owner.clone());
        }
        let reason = if self.buffer().managed_owner().is_none() {
            Some(
                "allocation has no managed owner; allocate this binding through its governed provider",
            )
        } else {
            match self.allocator.stable_input_backing(self.buffer()) {
                Some(proof) if std::ptr::eq(proof.buffer(), self.buffer()) => None,
                _ => Some(
                    "provider has no stable physical backing guarantee for this allocation; use governed stable Host backing or a provider with an explicit mapping lease",
                ),
            }
        };
        if let Some(reason) = reason {
            return Err(TensorError::ExternalBuffer {
                binding: self.input_name.clone(),
                reason: reason.into(),
            });
        }
        let buffer = self
            .buffer
            .take()
            .expect("binding owns its buffer until Drop");
        // SAFETY: the original managed buffer is moved into the owner below.
        // This descriptor grants invocation access only through &mut binding;
        // retaining the owner never grants access to its bytes.
        let alias = unsafe {
            DeviceBuffer::from_borrowed_mut_parts(
                buffer.as_ptr().cast_mut(),
                buffer.device(),
                buffer.len(),
                buffer.alignment(),
            )
        }
        .expect("an owning buffer has a non-null base pointer");
        let owner = PersistentInputBacking::new(
            buffer,
            Arc::clone(&self.allocator),
            self.validation_registration
                .take()
                .expect("live binding has a validation registration"),
        );
        self.buffer = Some(alias);
        self.retained_owner = Some(owner.clone());
        Ok(owner)
    }

    /// Borrow the already-promoted owner; never promote or clone in dispatch.
    #[doc(hidden)]
    pub fn borrowed_input_backing(&self) -> Option<&dyn nxrt_ep_api::RetainedInputBacking> {
        self.retained_owner
            .as_ref()
            .map(|owner| owner as &dyn nxrt_ep_api::RetainedInputBacking)
    }

    /// Inspect the retained input owner without extending its lifetime.
    #[doc(hidden)]
    pub fn retained_input_owner(&self) -> Option<&PersistentInputBacking> {
        self.retained_owner.as_ref()
    }

    /// Carry the original allocation and its retirement state into a scoped
    /// loan of this same buffer. The loan cannot promote its borrowed pointer.
    /// # Safety
    /// This external binding must borrow the original allocation owned by `owner`.
    #[doc(hidden)]
    pub unsafe fn retain_scoped_input_owner(&mut self, owner: &PersistentInputBacking) {
        debug_assert_eq!(self.buffer().as_ptr(), owner.0.buffer().as_ptr());
        self.retained_owner = Some(owner.clone());
    }

    /// Reject access to an original owner whose last device completion failed.
    #[doc(hidden)]
    pub fn require_usable(&self) -> Result<()> {
        if self
            .retained_owner
            .as_ref()
            .is_some_and(|owner| !owner.completion_is_valid())
        {
            return Err(TensorError::ExternalBuffer {
                binding: self.input_name.clone(),
                reason: "original backing is quarantined because device completion could not be proven; allocate a replacement binding and recreate the failed provider before reusing its storage".into(),
            });
        }
        Ok(())
    }

    fn require_mutable_mapping(&self) -> Result<()> {
        self.require_usable()?;
        if self.retained_owner.is_some() {
            return Err(TensorError::ExternalBuffer {
                binding: self.input_name.clone(),
                reason: "persistent native backing has been exported; commit/decommit cannot change its mapping. Allocate a replacement binding before changing physical backing".into(),
            });
        }
        Ok(())
    }

    pub fn input_name(&self) -> &str {
        &self.input_name
    }

    #[doc(hidden)]
    pub fn binds_input(&self) -> bool {
        self.bind_input
    }

    pub fn output_name(&self) -> Option<&str> {
        self.output_name.as_deref()
    }

    pub fn physical_shape(&self) -> &[usize] {
        &self.physical_shape
    }

    pub fn logical_shape(&self) -> &[usize] {
        &self.logical_shape
    }

    #[doc(hidden)]
    pub fn kernel_input_shape(&self) -> &[usize] {
        if self.expose_logical_input_shape {
            &self.logical_shape
        } else {
            &self.physical_shape
        }
    }

    /// Whether kernels see a logical prefix whose shape can differ from capacity.
    pub fn has_dynamic_logical_input_shape(&self) -> bool {
        self.bind_input
            && self.expose_logical_input_shape
            && !self.fixed_physical_strides
            && self.logical_shape != self.physical_shape
    }

    /// Whether this input binding is configured to expose its *logical* prefix
    /// (valid length) to kernels rather than the padded physical capacity. Unlike
    /// [`Self::has_dynamic_logical_input_shape`], this is a *static* property of
    /// the binding (fixed at allocation from the consumer-scoped capacity policy)
    /// and does not depend on the current logical shape. Callers that freeze a
    /// growing input to physical capacity for CUDA-graph eligibility must consult
    /// this: a binding that exposes its logical prefix cannot be frozen, because
    /// at least one consumer requires the valid length rather than the padded
    /// capacity (e.g. GLM-5.2's indexer arithmetic branch).
    pub fn exposes_logical_input_shape(&self) -> bool {
        self.bind_input && self.expose_logical_input_shape
    }

    /// Whether this mask input binding — even if it [`exposes_logical_input_shape`]
    /// for multi-token prefill — may be frozen to physical capacity on a
    /// **single-token decode step** without changing the additive bias. Holds
    /// when the mask feeds only the additive causal-mask builder cone, whose
    /// query-window arithmetic saturates at `q_seq == 1`
    /// (see `mask_binding_feeds_additive_causal_builder`). A frozen decode mask
    /// keeps `logical == physical`, so the step stays CUDA-graph capture-eligible.
    ///
    /// [`exposes_logical_input_shape`]: Self::exposes_logical_input_shape
    pub fn mask_decode_freeze_safe(&self) -> bool {
        self.bind_input && self.decode_freeze_safe_mask
    }

    pub fn fixed_physical_strides(&self) -> bool {
        self.fixed_physical_strides
    }

    /// # Safety
    /// The token must identify the graph that captured this binding's address.
    #[doc(hidden)]
    pub unsafe fn set_device_graph_token(&mut self, token: DeviceGraphToken) {
        self.device_graph_token = Some(token);
    }

    #[doc(hidden)]
    pub fn validation_registration(&self) -> &DeviceValidationRegistration {
        self.validation_registration
            .as_ref()
            .or_else(|| {
                self.retained_owner.as_ref().and_then(|owner| {
                    owner
                        .0
                        .binding_retirement
                        .as_ref()
                        .map(|retirement| &retirement.registration)
                })
            })
            .expect("device binding validation registration exists until final owner release")
    }

    /// # Safety
    /// This binding must be a registered output recipient of this exact submission.
    #[doc(hidden)]
    pub unsafe fn set_device_validation(&mut self, token: DeviceValidationToken) {
        self.device_validation = Some(token);
    }

    #[doc(hidden)]
    pub fn device_validation_token(&self) -> Option<DeviceValidationToken> {
        self.device_validation
    }

    /// Check one logical-axis update without allocating a replacement shape.
    pub fn validate_logical_axis(&self, axis: usize, len: usize) -> Result<()> {
        if axis >= self.logical_shape.len()
            || axis >= self.physical_shape.len()
            || len > self.physical_shape[axis]
        {
            return Err(TensorError::ExternalBuffer {
                binding: self.input_name.clone(),
                reason: format!(
                    "logical axis {axis} length {len} exceeds physical shape {:?}; grow the binding before advancing its logical length",
                    self.physical_shape
                ),
            });
        }
        Ok(())
    }

    /// Update an existing logical dimension in place, preserving its owner.
    pub fn set_logical_axis(&mut self, axis: usize, len: usize) -> Result<()> {
        self.validate_logical_axis(axis, len)?;
        self.logical_shape[axis] = len;
        Ok(())
    }

    /// Actual exposed capacities of Host descriptor allocations; excludes
    /// payload storage and opaque allocator bookkeeping.
    pub fn descriptor_capacity_bytes(&self) -> Option<usize> {
        self.input_name
            .capacity()
            .checked_add(self.output_name.as_ref().map_or(0, String::capacity))?
            .checked_add(
                self.physical_shape
                    .capacity()
                    .checked_mul(std::mem::size_of::<usize>())?,
            )?
            .checked_add(
                self.logical_shape
                    .capacity()
                    .checked_mul(std::mem::size_of::<usize>())?,
            )
    }

    pub fn set_logical_shape(&mut self, shape: Vec<usize>) -> Result<()> {
        let name = binding_name(
            self.bind_input,
            &self.input_name,
            self.output_name.as_deref(),
        )?;
        validate_logical_shape(name, &self.physical_shape, &shape)?;
        self.logical_shape = shape;
        Ok(())
    }

    pub fn set_physical_and_logical_shapes(
        &mut self,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
    ) -> Result<()> {
        let name = binding_name(
            self.bind_input,
            &self.input_name,
            self.output_name.as_deref(),
        )?;
        validate_logical_shape(name, &physical_shape, &logical_shape)?;
        let required = required_binding_bytes(self.dtype, &physical_shape, name)?;
        validate_binding_capacity(
            name,
            self.dtype,
            &physical_shape,
            required,
            self.buffer().len(),
        )?;
        self.physical_shape = physical_shape;
        self.logical_shape = logical_shape;
        Ok(())
    }

    pub fn commit_range(&mut self, byte_offset: usize, bytes: usize) -> Result<()> {
        self.require_mutable_mapping()?;
        let buffer = self.buffer();
        self.allocator
            .commit_allocation_range(buffer, byte_offset, bytes)?;
        Ok(())
    }

    pub fn commit_binding_ranges(&self, ranges: &[(&DeviceIoBinding, usize, usize)]) -> Result<()> {
        for &(binding, _, _) in ranges {
            binding.require_mutable_mapping()?;
        }
        let buffers = ranges
            .iter()
            .map(|&(binding, offset, bytes)| (binding.buffer(), offset, bytes))
            .collect::<Vec<_>>();
        self.allocator.commit_allocation_ranges(&buffers)?;
        Ok(())
    }

    pub fn commit_binding_ranges_with_mapped_growth(
        &self,
        ranges: &[(&DeviceIoBinding, usize, usize)],
        grant: &mut nxrt_memory_governor::MappedGrowthGrant,
    ) -> Result<u64> {
        for &(binding, _, _) in ranges {
            binding.require_mutable_mapping()?;
        }
        let buffers = ranges
            .iter()
            .map(|&(binding, offset, bytes)| (binding.buffer(), offset, bytes))
            .collect::<Vec<_>>();
        Ok(self
            .allocator
            .commit_allocation_ranges_with_mapped_growth(&buffers, grant)?)
    }

    pub fn mapped_bytes_for_binding_ranges(
        &self,
        ranges: &[(&DeviceIoBinding, usize, usize)],
    ) -> Result<u64> {
        let buffers = ranges
            .iter()
            .map(|&(binding, offset, bytes)| (binding.buffer(), offset, bytes))
            .collect::<Vec<_>>();
        Ok(self
            .allocator
            .mapped_bytes_for_allocation_ranges(&buffers)?)
    }

    pub fn decommit_range(&mut self, byte_offset: usize, bytes: usize) -> Result<()> {
        self.require_mutable_mapping()?;
        let buffer = self.buffer();
        self.allocator
            .decommit_allocation_range(buffer, byte_offset, bytes)?;
        Ok(())
    }

    pub fn committed_bytes(&self) -> usize {
        let buffer = self.buffer();
        self.allocator.allocation_committed_bytes(buffer)
    }

    pub fn device_ptr(&self) -> *const std::ffi::c_void {
        self.buffer().as_ptr()
    }

    /// Byte capacity of the full allocation, independent of the logical shape.
    pub fn allocation_bytes(&self) -> usize {
        self.buffer().len()
    }

    /// Alignment of the original allocation.
    pub fn allocation_alignment(&self) -> usize {
        self.buffer().alignment()
    }

    pub fn device(&self) -> DeviceId {
        self.buffer().device()
    }

    /// Observe release settlement without granting access to the backing bytes.
    #[doc(hidden)]
    pub fn managed_settlement_wait(
        &self,
    ) -> Option<nxrt_memory_governor::AllocationSettlementWait> {
        self.buffer().managed_settlement_wait()
    }

    /// The execution provider that owns this binding's device allocation.
    /// Callers use it to allocate device scratch compatible with
    /// [`Self::snapshot_device_into`] / [`Self::restore_device_from`].
    pub fn allocator(&self) -> &Arc<dyn ExecutionProvider> {
        &self.allocator
    }

    /// Copy the first `bytes` of this binding's device allocation into
    /// `scratch` (device→device, no host round-trip). Used to snapshot the
    /// destructive recurrent/conv state before a speculative verify overwrites
    /// it. `scratch` must be owned by the same EP and hold at least `bytes`.
    pub fn snapshot_device_into(&self, scratch: &mut DeviceBuffer, bytes: usize) -> Result<()> {
        self.require_usable()?;
        let buffer = self.buffer();
        if bytes > buffer.len() {
            return Err(TensorError::ExternalBuffer {
                binding: self.input_name.clone(),
                reason: format!(
                    "device snapshot of {bytes} bytes exceeds allocation of {}",
                    buffer.len()
                ),
            });
        }
        self.allocator
            .copy_device_to_device(buffer, 0, scratch, 0, bytes)?;
        Ok(())
    }

    /// Copy the first `bytes` of `scratch` back into this binding's device
    /// allocation (device→device). Inverse of [`Self::snapshot_device_into`];
    /// leaves the binding shape unchanged so it never invalidates a captured
    /// decode graph.
    pub fn restore_device_from(&mut self, scratch: &DeviceBuffer, bytes: usize) -> Result<()> {
        self.require_usable()?;
        let buffer = self
            .buffer
            .as_mut()
            .expect("DeviceIoBinding buffer taken only in Drop");
        if bytes > buffer.len() {
            return Err(TensorError::ExternalBuffer {
                binding: self.input_name.clone(),
                reason: format!(
                    "device restore of {bytes} bytes exceeds allocation of {}",
                    buffer.len()
                ),
            });
        }
        self.allocator
            .copy_device_to_device(scratch, 0, buffer, 0, bytes)?;
        Ok(())
    }

    pub fn transfer_stats(&self) -> DeviceBindingTransferStats {
        self.transfer_stats
    }

    pub fn write_bytes(&mut self, byte_offset: usize, bytes: &[u8]) -> Result<()> {
        self.require_usable()?;
        let buffer = self
            .buffer
            .as_mut()
            .expect("DeviceIoBinding buffer taken only in Drop");
        self.allocator
            .copy_from_host_at(bytes, buffer, byte_offset)?;
        self.transfer_stats.host_upload_calls += 1;
        self.transfer_stats.host_upload_bytes += bytes.len() as u64;
        Ok(())
    }

    pub fn read_bytes(&mut self) -> Result<Vec<u8>> {
        self.require_usable()?;
        let mut bytes = vec![0; self.buffer().len()];
        self.read_bytes_into(&mut bytes)?;
        Ok(bytes)
    }

    pub fn read_bytes_into(&mut self, bytes: &mut [u8]) -> Result<()> {
        self.require_usable()?;
        if bytes.is_empty() {
            self.allocator.sync()?;
        } else {
            self.allocator.copy_to_host(self.buffer(), bytes)?;
        }
        self.check_and_reset_device_validation()?;
        self.transfer_stats.host_download_calls += 1;
        self.transfer_stats.host_download_bytes += bytes.len() as u64;
        Ok(())
    }

    /// Read `derived` (for example a `device_argmax` or `device_token_writer`
    /// buffer produced from `self` on the same execution provider) to host,
    /// then consume any deferred device validation attached to `self` once the
    /// stream-ordered transfer has synchronized that provider.
    pub fn read_derived_bytes_into(
        &self,
        derived: &mut DeviceIoBinding,
        bytes: &mut [u8],
    ) -> Result<()> {
        self.require_usable()?;
        derived.require_usable()?;
        if !Arc::ptr_eq(&self.allocator, &derived.allocator) {
            return Err(TensorError::Internal(
                "derived device binding read must belong to the same execution provider".into(),
            ));
        }
        derived.read_bytes_into(bytes)?;
        self.check_and_reset_device_validation()
    }

    fn check_and_reset_device_validation(&self) -> Result<()> {
        let Some(token) = self.device_validation else {
            return Ok(());
        };
        let flags = self
            .allocator
            .consume_device_validation_error(self.validation_registration(), token)?;
        if flags != 0 {
            let detail = self
                .allocator
                .describe_device_validation_flags(flags)
                .map(|detail| format!(": {detail}"))
                .unwrap_or_default();
            return Err(nxrt_ep_api::EpError::KernelFailed(format!(
                "{}: device validation failed (flags=0x{flags:x}){detail}",
                self.allocator.name()
            ))
            .into());
        }
        Ok(())
    }

    fn validate_read_range(&self, byte_offset: usize, byte_len: usize) -> Result<()> {
        self.require_usable()?;
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| TensorError::ExternalBuffer {
                binding: self.input_name.clone(),
                reason: format!("read range offset {byte_offset} plus {byte_len} bytes overflows"),
            })?;
        let buffer = self.buffer();
        if end > buffer.len() {
            return Err(TensorError::ExternalBuffer {
                binding: self.input_name.clone(),
                reason: format!(
                    "read range {byte_offset}..{end} exceeds allocation of {} bytes",
                    buffer.len()
                ),
            });
        }
        Ok(())
    }

    pub fn read_bytes_range(&mut self, byte_offset: usize, byte_len: usize) -> Result<Vec<u8>> {
        self.validate_read_range(byte_offset, byte_len)?;
        let mut bytes = vec![0; byte_len];
        self.read_bytes_range_into(byte_offset, &mut bytes)?;
        Ok(bytes)
    }

    /// Copy a checked device range into an already-owned destination without
    /// allocating an intermediate payload. The caller retains destination funding.
    pub fn read_bytes_range_into(&mut self, byte_offset: usize, bytes: &mut [u8]) -> Result<()> {
        let byte_len = bytes.len();
        self.validate_read_range(byte_offset, byte_len)?;
        let buffer = self.buffer();
        if byte_len == 0 {
            self.allocator.sync()?;
            self.check_and_reset_device_validation()?;
            return Ok(());
        }
        // SAFETY: the offset range is checked inside the live allocation above;
        // the borrowed handle owns nothing and `DeviceBuffer` has no destructor.
        let alias = unsafe {
            DeviceBuffer::from_borrowed_parts(
                (buffer.as_ptr() as *const u8).add(byte_offset) as *mut std::ffi::c_void,
                buffer.device(),
                byte_len,
                buffer.alignment(),
            )
        };
        self.allocator.copy_to_host(&alias, bytes)?;
        self.check_and_reset_device_validation()?;
        self.transfer_stats.host_download_calls += 1;
        self.transfer_stats.host_download_bytes += bytes.len() as u64;
        Ok(())
    }

    pub fn device_argmax_supported(&self) -> bool {
        // Gate on both EP capability and logits dtype: the device-argmax kernel
        // handles f32/f16/bf16 only. Returning false for any other dtype routes
        // the greedy step to the host path instead of dispatching a kernel that
        // would reject the dtype (the greedy fast path reads this predicate).
        self.allocator.device_argmax_supported()
            && matches!(
                self.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            )
    }

    pub fn device_argmax(
        &self,
        elements: usize,
        batch: usize,
        result: &mut DeviceIoBinding,
    ) -> Result<()> {
        self.device_argmax_with_tie_break(
            elements,
            batch,
            result,
            nxrt_ep_api::ArgmaxTieBreak::LowestIndex,
        )
    }

    pub fn device_argmax_with_tie_break(
        &self,
        elements: usize,
        batch: usize,
        result: &mut DeviceIoBinding,
        tie_break: nxrt_ep_api::ArgmaxTieBreak,
    ) -> Result<()> {
        self.require_usable()?;
        result.require_usable()?;
        if !matches!(
            self.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) || result.dtype != DataType::Uint32
        {
            return Err(TensorError::Internal(format!(
                "device argmax requires f32/f16/bf16 logits and u32 result, got {:?} and {:?}",
                self.dtype, result.dtype
            )));
        }
        if !Arc::ptr_eq(&self.allocator, &result.allocator) {
            return Err(TensorError::Internal(
                "device argmax bindings must belong to the same execution provider".into(),
            ));
        }
        Ok(self.allocator.device_argmax(
            self.buffer(),
            elements,
            batch,
            self.dtype,
            result.buffer_mut(),
            tie_break,
        )?)
    }

    /// Fold the just-selected greedy token into the persistent decode bindings
    /// device-to-device for the native CUDA device-token-loop. `self` is the
    /// device-argmax result binding (`result[0]` = token id, `result[1]` =
    /// capture-error word). The token is written as an `i64` into `input_ids`,
    /// `next_position` into `position_ids`, a `1` into `attention_mask` at
    /// `next_position` (guarded by the binding's mask width), the token is
    /// appended to `scratch[step]`, and the capture-error word is OR-ed into
    /// `scratch[capacity]`. No host sync is issued; the caller drains `scratch`
    /// once per chain. All bindings must belong to the same execution provider.
    #[allow(clippy::too_many_arguments)]
    pub fn device_token_writer(
        &self,
        input_ids: &DeviceIoBinding,
        position_ids: Option<&DeviceIoBinding>,
        attention_mask: &DeviceIoBinding,
        scratch: &DeviceIoBinding,
        capacity: usize,
        next_position: i64,
        mask_len: usize,
        step: u32,
    ) -> Result<()> {
        self.require_usable()?;
        let write_position = position_ids.is_some();
        // When the model has no persistent position_ids binding (position is
        // derived from the mask), reuse input_ids as a harmless stand-in buffer
        // and gate the position write off in the kernel.
        let position_binding = position_ids.unwrap_or(input_ids);
        for binding in [input_ids, position_binding, attention_mask, scratch] {
            binding.require_usable()?;
            if !Arc::ptr_eq(&self.allocator, &binding.allocator) {
                return Err(TensorError::Internal(
                    "device token writer bindings must belong to the same execution provider"
                        .into(),
                ));
            }
        }
        if self.dtype != DataType::Uint32 || scratch.dtype != DataType::Uint32 {
            return Err(TensorError::Internal(format!(
                "device token writer requires u32 result/scratch, got {:?} and {:?}",
                self.dtype, scratch.dtype
            )));
        }
        Ok(self.allocator.device_token_writer(
            self.buffer(),
            input_ids.buffer(),
            position_binding.buffer(),
            attention_mask.buffer(),
            scratch.buffer(),
            capacity,
            next_position,
            mask_len,
            write_position,
            step,
        )?)
    }

    fn buffer(&self) -> &DeviceBuffer {
        if let Some(owner) = &self.retained_owner {
            owner.0.buffer()
        } else {
            self.buffer
                .as_ref()
                .expect("DeviceIoBinding buffer taken only in Drop")
        }
    }

    /// The caller must not dereference this pointer without the binding's
    /// device, geometry, access and completion guarantees.
    #[doc(hidden)]
    pub fn device_ptr_mut(&mut self) -> *mut std::ffi::c_void {
        self.buffer_mut().as_mut_ptr()
    }

    fn buffer_mut(&mut self) -> &mut DeviceBuffer {
        self.buffer
            .as_mut()
            .expect("DeviceIoBinding buffer taken only in Drop")
    }
}

fn validate_logical_shape(binding: &str, physical: &[usize], logical: &[usize]) -> Result<()> {
    if physical.len() != logical.len()
        || physical
            .iter()
            .zip(logical)
            .any(|(&capacity, &valid)| valid > capacity)
    {
        return Err(TensorError::Internal(format!(
            "device binding '{binding}' logical shape {logical:?} exceeds physical capacity {physical:?}; supply a logical shape within capacity"
        )));
    }
    Ok(())
}

impl std::fmt::Debug for DeviceIoBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceIoBinding")
            .field("input_name", &self.input_name)
            .field("bind_input", &self.bind_input)
            .field("output_name", &self.output_name)
            .field("dtype", &self.dtype)
            .field("physical_shape", &self.physical_shape)
            .field("logical_shape", &self.logical_shape)
            .field(
                "expose_logical_input_shape",
                &self.expose_logical_input_shape,
            )
            .field("decode_freeze_safe_mask", &self.decode_freeze_safe_mask)
            .field("device", &self.device())
            .field("device_ptr", &self.device_ptr())
            .field("transfer_stats", &self.transfer_stats)
            .finish()
    }
}

impl Drop for DeviceIoBinding {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            let mut safe_to_release = true;
            if let Err(error) = self.allocator.sync() {
                safe_to_release = false;
                eprintln!(
                    "[nxrt-session] device binding drop could not synchronize deferred \
                     work before release: {error}"
                );
            }
            if safe_to_release && let Some(token) = self.device_validation {
                match self
                    .allocator
                    .consume_device_validation_error(self.validation_registration(), token)
                {
                    Ok(0) => {}
                    Ok(flags) => eprintln!(
                        "[nxrt-session] device binding drop consumed its deferred \
                         validation failure (flags=0x{flags:x})"
                    ),
                    Err(error) => {
                        safe_to_release = false;
                        eprintln!(
                            "[nxrt-session] device binding drop could not consume its \
                             deferred validation: {error}"
                        );
                    }
                }
            }
            if let Some(token) = self.device_graph_token.take()
                && let Err(error) = self.allocator.reset_owned_device_graph(token)
            {
                safe_to_release = false;
                eprintln!(
                    "[nxrt-session] device binding drop could not retire its captured \
                     graph generation: {error}"
                );
            }
            if let Some(owner) = self.retained_owner.take() {
                if !safe_to_release {
                    owner
                        .0
                        .binding_retirement
                        .as_ref()
                        .expect("retained binding has retirement state")
                        .release_allowed
                        .store(false, Ordering::Release);
                }
                drop(buffer); // non-owning invocation descriptor
                drop(owner); // final lease releases or quarantines original backing
                return;
            }
            if safe_to_release {
                let _ = self.allocator.deallocate(buffer);
            } else {
                // `DeviceBuffer` has no freeing Drop. Retaining the allocation
                // is safer than releasing storage that in-flight work or an
                // unretired graph may still reference.
                eprintln!(
                    "[nxrt-session] quarantining device binding allocation after failed \
                     drop cleanup"
                );
                drop(buffer);
            }
        }
        if let Some(registration) = self.validation_registration.as_mut() {
            let owner = registration.owner();
            if let Err(error) = self
                .allocator
                .unregister_device_validation_owner(registration)
            {
                eprintln!(
                    "[nxrt-session] device binding drop could not unregister validation \
                     owner {}: {error}",
                    owner.get()
                );
            } else {
                self.validation_registration = None;
            }
        }
    }
}

/// Host tensor construction retaining the session's actual allocation owner.
///
/// Payload allocation is governed when the supplying session provider has a
/// managed ordinary-buffer domain. This context does not create a new budget.
#[derive(Clone)]
pub struct HostTensorAllocator {
    allocator: Arc<dyn ExecutionProvider>,
}
/// Until publication, errors and unwind must release the exact provisional
/// allocation rather than turn a failed constructor into funded idle storage.
#[must_use = "publish only after the complete owning constructor has validated"]
pub struct PendingHostTensor(Option<Tensor>);
impl PendingHostTensor {
    pub fn new(tensor: Tensor) -> Self {
        Self(Some(tensor))
    }
    /// Inspect the candidate without transferring or replacing its payload.
    pub fn tensor(&self) -> &Tensor {
        self.0
            .as_ref()
            .expect("pending tensor has not been published")
    }
    /// Compact only shape/stride descriptor capacities before an external
    /// metadata audit. The original payload and allocator cannot be replaced.
    pub fn shrink_metadata_to_fit(&mut self) {
        let tensor = self.tensor_mut();
        tensor.shape.shrink_to_fit();
        if let Some(strides) = tensor.layout.strides.as_mut() {
            strides.shrink_to_fit();
        }
    }
    #[doc(hidden)]
    pub(crate) fn tensor_mut(&mut self) -> &mut Tensor {
        self.0
            .as_mut()
            .expect("pending tensor has not been published")
    }
    pub fn publish(mut self) -> Tensor {
        self.0
            .take()
            .expect("pending tensor publishes exactly once")
    }
}
impl Drop for PendingHostTensor {
    fn drop(&mut self) {
        if let Some(tensor) = &mut self.0 {
            tensor.require_backing_release();
        }
    }
}

impl Tensor {
    /// Identity carried directly by this tensor's managed buffer owner.
    /// Borrowed/wrapped/unmanaged handles return None even when an external
    /// guard keeps some other real allocation alive. This grants no ownership,
    /// mutation, pointer access or resource-issuance capability.
    pub fn managed_allocation_identity(&self) -> Option<nxrt_memory_api::AllocationIdentity> {
        self.storage
            .raw()?
            .managed_owner()
            .map(|owner| owner.identity())
    }

    // A monotonic retirement request, not completion or ownership of borrowed
    // bytes. The original provider still performs fences/quarantine/release.
    #[doc(hidden)]
    pub fn require_backing_release(&mut self) {
        if let Some(buffer) = self.storage.raw_mut() {
            buffer.require_backing_release();
        }
    }
}

impl HostTensorAllocator {
    /// Explicit standalone Host allocator, outside any model-specific budget.
    /// Managed Engine paths must use InferenceSession::host_tensor_allocator.
    pub fn standalone() -> Self {
        Self {
            allocator: shared_cpu_ep(),
        }
    }

    /// Select an explicit Host allocation provider. The returned allocator
    /// retains this exact provider and its configured funding authority; it
    /// does not enable managed buffers or select an implicit fallback provider.
    /// This also permits a mixed-provider session to name its admitted Host
    /// input owner without pretending that all of its nodes share one EP.
    pub fn new(allocator: Arc<dyn ExecutionProvider>) -> Result<Self> {
        if !allocator.device_id().is_host_accessible() {
            return Err(TensorError::Internal(format!(
                "host tensor construction requires a host-accessible provider, got {:?}; use a CPU session or explicit device transfer",
                allocator.device_id()
            )));
        }
        Ok(Self { allocator })
    }
    /// Wrap a completed plugin output while retaining its storage and funding.
    ///
    /// # Safety
    /// The allocation must be host-accessible, initialized for this geometry,
    /// and free of outstanding device accesses.
    pub unsafe fn adopt_plugin_output(
        &self,
        dtype: DataType,
        shape: Vec<usize>,
        allocation: impl ExternalDeviceAllocation + core::any::Any + Send + Sync,
        funding: impl core::any::Any + Send + Sync,
    ) -> Result<Tensor> {
        let layout = TensorLayout::contiguous();
        let address = allocation.address();
        let size = allocation.byte_len();
        if nxrt_ir::checked_expected_bytes(dtype, &shape) != Some(size)
            || !(address.as_ptr() as usize).is_multiple_of(layout.alignment)
        {
            return Err(TensorError::Internal(
                "invalid shared output geometry or alignment".into(),
            ));
        }
        // SAFETY: the guard owns the allocation until the borrowed handle drops.
        let buffer = unsafe {
            DeviceBuffer::from_borrowed_parts(
                address.as_ptr(),
                self.allocator.device_id(),
                size,
                layout.alignment,
            )
        };
        let mut tensor = Tensor::from_borrowed_parts_with_guard(
            Arc::clone(&self.allocator),
            dtype,
            shape,
            layout,
            buffer,
            Box::new((allocation, funding)),
        );
        tensor.writable_guard = true;
        Ok(tensor)
    }

    /// Copy a fixed Host cache into page-aligned, registered storage suitable
    /// for a Metal read loan. Return the original when the allocation domain
    /// cannot retain an original Host owner.
    pub fn prepare_retained_host_cache(&self, source: Tensor, alignment: usize) -> Result<Tensor> {
        Ok(self
            .try_copy_retained_host_cache(&source, alignment)?
            .unwrap_or(source))
    }

    /// Copy directly into registered storage without an intermediate dense
    /// copy. An allocator unable to register the new original declines.
    pub fn try_copy_retained_host_cache(
        &self,
        source: &Tensor,
        alignment: usize,
    ) -> Result<Option<Tensor>> {
        if self.host_payload_funding().is_none() {
            return Ok(None);
        }
        let bytes = source.try_as_host_bytes()?;
        if !alignment.is_power_of_two() {
            return Err(TensorError::Internal(
                "retained Host cache requires a power-of-two alignment".into(),
            ));
        }
        let capacity = bytes
            .len()
            .checked_next_multiple_of(alignment)
            .ok_or_else(|| {
                TensorError::Internal("retained Host cache allocation extent overflows".into())
            })?;
        if capacity == 0 {
            return Ok(None);
        }
        let registration = self.allocator.register_device_validation_owner()?;
        let buffer = self.allocator.allocate(capacity, alignment)?;
        if !self
            .allocator
            .stable_input_backing(&buffer)
            .is_some_and(|proof| std::ptr::eq(proof.buffer(), &buffer))
        {
            self.allocator.deallocate(buffer)?;
            return Ok(None);
        }
        if !buffer.device().is_host_accessible()
            || buffer.len() < capacity
            || !(buffer.as_ptr() as usize).is_multiple_of(alignment)
        {
            self.allocator.deallocate(buffer)?;
            return Err(TensorError::Internal(
                "retained Host cache allocator returned the wrong device, capacity or alignment"
                    .into(),
            ));
        }
        let owner = PersistentInputBacking::new(buffer, Arc::clone(&self.allocator), registration);
        let buffer = owner.0.buffer();
        // SAFETY: the original owner is private and the initialized logical
        // extent fits in the newly allocated, page-aligned Host buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                buffer.as_ptr().cast_mut().cast(),
                bytes.len(),
            );
        }
        // SAFETY: the live owner retains the allocation. The mutable view is
        // private to this Tensor and spans only the initialized logical bytes.
        let view = unsafe {
            DeviceBuffer::from_borrowed_mut_parts(
                buffer.as_ptr().cast_mut(),
                buffer.device(),
                bytes.len(),
                buffer.alignment(),
            )
        }
        .expect("the registered allocation is non-null");
        Ok(Some(Tensor {
            dtype: source.dtype,
            shape: source.shape.clone(),
            layout: TensorLayout::contiguous(),
            device: view.device(),
            storage: TensorStorage::Raw(Some(view)),
            initialized_prefix_bytes: bytes.len(),
            allocator: Arc::clone(&self.allocator),
            import_guard: None,
            writable_guard: false,
            retained_host_owner: Some(owner),
        }))
    }

    /// Ordinary-buffer proof supplied by the actual immutable provider.
    pub fn host_payload_funding(&self) -> Option<nxrt_ep_api::HostPayloadFunding> {
        self.allocator.host_payload_funding()
    }
    pub fn from_raw(&self, dtype: DataType, shape: Vec<usize>, bytes: &[u8]) -> Result<Tensor> {
        Tensor::from_raw_in(Arc::clone(&self.allocator), dtype, shape, bytes)
    }
    /// Gather a numeric Host tensor's declared layout into admitted contiguous
    /// backing. Bounds use the actual source span, not its logical byte prefix.
    pub fn copy_tensor(&self, source: &Tensor) -> Result<Tensor> {
        source.require_host_cache_completion()?;
        Tensor::require_raw_dtype(source.dtype)?;
        if !source.device.is_host_accessible() {
            return Err(TensorError::Internal(format!(
                "host tensor copy requires explicit Host transfer from {:?}",
                source.device
            )));
        }
        let expected = checked_expected_bytes(source.dtype, &source.shape).ok_or_else(|| {
            TensorError::ShapeOverflow {
                value: "HostTensorAllocator::copy_tensor".into(),
                dims: source.shape.clone(),
            }
        })?;
        let backing = source.buffer();
        let element_bytes = source.dtype.byte_size();
        if element_bytes == 0 {
            if !source.layout.is_contiguous(&source.shape) {
                return Err(TensorError::Internal(format!(
                    "packed {:?} tensor copy requires contiguous storage; materialize its declared packed layout explicitly",
                    source.dtype
                )));
            }
            if expected > source.initialized_prefix_bytes {
                return Err(TensorError::Internal(format!(
                    "packed host tensor needs {expected} bytes but source backing proves only {} initialized bytes; correct the shape or storage span",
                    source.initialized_prefix_bytes
                )));
            }
            // SAFETY: checked contiguous logical range, initialized source
            // elements. No padding outside that logical range is borrowed.
            let bytes =
                unsafe { std::slice::from_raw_parts(backing.as_ptr().cast::<u8>(), expected) };
            return self.from_raw(source.dtype, source.shape.clone(), bytes);
        }
        let strides = source.layout.resolved_strides(&source.shape)?;
        crate::sequence::validate_view_bounds(
            "HostTensorAllocator::copy_tensor",
            &source.shape,
            &strides,
            0,
            source.dtype,
            source.initialized_prefix_bytes,
        )?;
        let logical = nxrt_ir::compute_contiguous_strides(&source.shape)?;
        let source_ptr = backing.as_ptr().cast::<u8>();
        self.fill(source.dtype, source.shape.clone(), |destination| {
            for (linear, target) in destination.chunks_exact_mut(element_bytes).enumerate() {
                let mut remainder = linear;
                let mut offset = 0_i128;
                for axis in 0..source.shape.len() {
                    let stride = logical[axis] as usize;
                    let coordinate = remainder / stride;
                    remainder %= stride;
                    offset += coordinate as i128 * strides[axis] as i128;
                }
                let byte_offset = (offset * element_bytes as i128) as usize;
                // SAFETY: checked view bounds cover every addressed element;
                // target is distinct admitted backing. Copy only initialized
                // addressed bytes, never borrow/read uninitialized stride gaps.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        source_ptr.add(byte_offset),
                        target.as_mut_ptr(),
                        element_bytes,
                    );
                }
            }
            Ok(())
        })
    }
    /// Write f32 values directly into admitted backing, without a payload Vec.
    pub fn from_f32(&self, shape: &[usize], values: &[f32]) -> Result<Tensor> {
        self.allocate_values(DataType::Float32, shape, values.len(), |bytes| {
            for (target, value) in bytes.chunks_exact_mut(4).zip(values) {
                target.copy_from_slice(&value.to_le_bytes());
            }
        })
    }
    /// Write i64 values directly into admitted backing, without a payload Vec.
    pub fn from_i64(&self, shape: &[usize], values: &[i64]) -> Result<Tensor> {
        self.allocate_values(DataType::Int64, shape, values.len(), |bytes| {
            for (target, value) in bytes.chunks_exact_mut(8).zip(values) {
                target.copy_from_slice(&value.to_le_bytes());
            }
        })
    }
    fn allocate_values(
        &self,
        dtype: DataType,
        shape: &[usize],
        count: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<Tensor> {
        let expected =
            checked_expected_bytes(dtype, shape).ok_or_else(|| TensorError::ShapeOverflow {
                value: "HostTensorAllocator::allocate_values".into(),
                dims: shape.to_vec(),
            })?;
        if count.checked_mul(dtype.byte_size()) != Some(expected) {
            return Err(TensorError::Internal(format!(
                "host tensor {dtype:?} {shape:?} requires {expected} bytes but got {count} values; match the declared element count"
            )));
        }
        self.fill(dtype, shape.to_vec(), |bytes| {
            fill(bytes);
            Ok(())
        })
    }
    /// Allocate initialized bytes before exposing any safe readable slice.
    pub fn zeros(&self, dtype: DataType, shape: Vec<usize>) -> Result<Tensor> {
        Tensor::require_raw_dtype(dtype)?;
        let expected =
            checked_expected_bytes(dtype, &shape).ok_or_else(|| TensorError::ShapeOverflow {
                value: "HostTensorAllocator::zeros".into(),
                dims: shape.clone(),
            })?;
        let buffer = self
            .allocator
            .allocate(expected.max(1), TensorLayout::contiguous().alignment)?;
        // SAFETY: this allocator produced the owned allocation for this shape.
        // The pending tensor is not readable before its bytes are initialized.
        let mut pending = PendingHostTensor::new(unsafe {
            Tensor::from_owned_buffer(Arc::clone(&self.allocator), dtype, shape, buffer)
        });
        let tensor = pending.tensor_mut();
        if !tensor.device.is_host_accessible() {
            return Err(TensorError::Internal("host tensor allocator returned non-host backing; fix the provider's device/allocation contract".into()));
        }
        let buffer = tensor
            .storage
            .raw_mut()
            .expect("new raw tensor owns backing");
        // SAFETY: uniquely owned host backing, with checked logical length.
        // Initialize with raw writes before constructing a readable byte slice.
        unsafe {
            std::ptr::write_bytes(buffer.as_mut_ptr().cast::<u8>(), 0, expected.max(1));
        }
        Ok(pending.publish())
    }
    /// Fill initialized bytes; errors and panics release the RAII tensor owner.
    /// A failed physical release remains funded through the manager quarantine.
    pub fn fill(
        &self,
        dtype: DataType,
        shape: Vec<usize>,
        fill: impl FnOnce(
            &mut [u8],
        ) -> std::result::Result<(), Box<dyn std::error::Error + Send + Sync>>,
    ) -> Result<Tensor> {
        let mut pending = PendingHostTensor::new(self.zeros(dtype, shape)?);
        let tensor = pending.tensor_mut();
        let expected = tensor.as_bytes().len();
        let buffer = tensor
            .storage
            .raw_mut()
            .expect("new raw tensor owns backing");
        // SAFETY: zeros initialized the whole uniquely borrowed logical range.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(buffer.as_mut_ptr().cast::<u8>(), expected) };
        fill(bytes).map_err(|source| TensorError::HostTensorInitialization {
            dtype,
            shape: tensor.shape.clone(),
            source,
        })?;
        Ok(pending.publish())
    }
}

impl Tensor {
    /// Copy an initialized device result to a new Host tensor.
    ///
    /// # Safety
    /// `source_allocator` must own the live source allocation, with its device
    /// writes ordered before readback.
    #[doc(hidden)]
    pub unsafe fn copy_from_device_buffer(
        source_allocator: &Arc<dyn ExecutionProvider>,
        source: &DeviceBuffer,
        dtype: DataType,
        shape: Vec<usize>,
    ) -> Result<Self> {
        let mut pending = PendingHostTensor::new(Self::allocate_cpu(dtype, shape)?);
        let tensor = pending.tensor_mut();
        let destination = tensor.storage.raw_mut().ok_or_else(|| {
            TensorError::Internal("new host output tensor has no backing buffer".into())
        })?;
        if source.len() != destination.len() {
            return Err(TensorError::Internal(format!(
                "device output has {} bytes but its host tensor allocation has {}",
                source.len(),
                destination.len()
            )));
        }
        // SAFETY: `allocate_cpu` returned a live host-accessible allocation,
        // exclusively borrowed here, with exactly `destination.len()` bytes.
        let host = unsafe {
            std::slice::from_raw_parts_mut(destination.as_mut_ptr().cast::<u8>(), destination.len())
        };
        source_allocator.copy_to_host(source, host)?;
        Ok(pending.publish())
    }

    pub(crate) fn allocate_cpu(dtype: DataType, shape: Vec<usize>) -> Result<Self> {
        HostTensorAllocator::new(shared_cpu_ep())?.zeros(dtype, shape)
    }

    /// Allocation owner used for explicit owned Host copies of this tensor.
    pub fn host_tensor_allocator(&self) -> Result<HostTensorAllocator> {
        HostTensorAllocator::new(Arc::clone(&self.allocator))
    }

    /// Consume a numeric Host tensor into exclusively owned contiguous
    /// backing. Existing uniquely writable storage moves without allocation;
    /// borrowed/imported or strided storage is copied through the original
    /// provider's Host allocator. This never performs a device transfer.
    pub fn into_owned_host_contiguous(mut self) -> Result<Self> {
        self.require_host_cache_completion()?;
        Self::require_raw_dtype(self.dtype)?;
        if !self.device.is_host_accessible() {
            return Err(TensorError::Internal(format!(
                "owned Host tensor materialization requires explicit Host transfer from {:?}",
                self.device
            )));
        }
        let alignment = self.dtype.byte_size().max(1).next_power_of_two();
        if self
            .try_as_host_bytes()
            .is_ok_and(|bytes| (bytes.as_ptr() as usize).is_multiple_of(alignment))
            && self.unique_host_bytes_mut().is_ok()
        {
            return Ok(self);
        }
        self.host_tensor_allocator()?.copy_tensor(&self)
    }

    pub fn require_host_cache_completion(&self) -> Result<()> {
        if self
            .retained_host_owner
            .as_ref()
            .is_some_and(|owner| !owner.completion_is_valid())
        {
            return Err(TensorError::Internal(
                "Host KV cache original allocation is quarantined after unproven device completion; restart the request with a fresh provider and cache".into(),
            ));
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn retained_host_owner(&self) -> Option<&PersistentInputBacking> {
        self.retained_host_owner.as_ref()
    }

    fn require_writable_storage(&self) -> Result<()> {
        self.require_host_cache_completion()?;
        if (self.import_guard.is_some() && !self.writable_guard)
            || (self.storage.raw().is_some_and(DeviceBuffer::is_borrowed)
                && self.retained_host_owner.is_none()
                && !self.writable_guard)
        {
            return Err(TensorError::Internal(
                "cannot write to read-only borrowed tensor backing; copy it to owned writable storage first".into(),
            ));
        }
        Ok(())
    }

    /// Borrow the bytes of an exclusively owned numeric Host allocation.
    pub fn unique_host_bytes_mut(&mut self) -> Result<&mut [u8]> {
        self.require_writable_storage()?;
        if !self.device.is_host_accessible() {
            return Err(TensorError::Internal("mutable host backing requires a host-accessible allocation; transfer the tensor to Host first".into()));
        }
        let expected = checked_expected_bytes(self.dtype, &self.shape).ok_or_else(|| {
            TensorError::ShapeOverflow {
                value: "unique host backing".into(),
                dims: self.shape.clone(),
            }
        })?;
        let buffer = self.storage.raw_mut().ok_or_else(|| {
            TensorError::Internal("mutable numeric host backing requires raw tensor storage".into())
        })?;
        if expected > self.initialized_prefix_bytes {
            return Err(TensorError::Internal(format!(
                "mutable Host backing needs {expected} bytes but only {} bytes were initialized; allocate a tensor for this geometry before borrowing it",
                self.initialized_prefix_bytes
            )));
        }
        // SAFETY: exclusive owned host allocation, previously initialized by
        // HostTensorAllocator; only crate-owned arrays call this method.
        Ok(unsafe { std::slice::from_raw_parts_mut(buffer.as_mut_ptr().cast::<u8>(), expected) })
    }

    #[doc(hidden)]
    pub fn copy_from_host_at(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        self.require_writable_storage()?;
        let buffer = self.storage.raw_mut().ok_or_else(|| {
            TensorError::Internal("Tensor buffer is unavailable for writing".to_string())
        })?;
        self.allocator.copy_from_host_at(bytes, buffer, offset)?;
        Ok(())
    }

    /// Allocate a tensor from raw little-endian element bytes using `allocator`.
    ///
    /// `bytes` must hold exactly `storage_bytes(numel)` bytes for `dtype` and
    /// `shape`.
    pub fn from_raw_in(
        allocator: Arc<dyn ExecutionProvider>,
        dtype: DataType,
        shape: Vec<usize>,
        bytes: &[u8],
    ) -> Result<Self> {
        Self::require_raw_dtype(dtype)?;
        let expected =
            checked_expected_bytes(dtype, &shape).ok_or_else(|| TensorError::ShapeOverflow {
                value: "Tensor::from_raw_in".to_string(),
                dims: shape.clone(),
            })?;
        if bytes.len() != expected {
            return Err(TensorError::Internal(format!(
                "Tensor::from_raw_in: {} bytes for shape {shape:?} dtype {dtype:?}, expected {expected}",
                bytes.len()
            )));
        }
        let buffer = allocator.allocate(expected.max(1), TensorLayout::contiguous().alignment)?;
        // SAFETY: allocator produced this owned allocation and it is not read
        // before copy_from_host initializes the logical bytes.
        let mut pending = PendingHostTensor::new(unsafe {
            Self::from_owned_buffer(Arc::clone(&allocator), dtype, shape, buffer)
        });
        let tensor = pending.tensor_mut();
        allocator.copy_from_host(
            bytes,
            tensor
                .storage
                .raw_mut()
                .expect("new raw tensor owns backing"),
        )?;
        Ok(pending.publish())
    }

    /// Build a tensor from raw little-endian bytes on the shared CPU device.
    pub fn from_raw(dtype: DataType, shape: Vec<usize>, bytes: &[u8]) -> Result<Self> {
        Self::from_raw_in(shared_cpu_ep(), dtype, shape, bytes)
    }

    /// Allocate a zero-initialised tensor on the shared CPU device.
    ///
    /// Zeroes the buffer in place. `from_raw` with a zeroed `Vec` allocates
    /// these bytes twice and memcpys between them, which on a hybrid decoder's
    /// per-layer `conv_state`/`recurrent_state` is the whole cost of the call.
    pub fn zeros(dtype: DataType, shape: Vec<usize>) -> Result<Self> {
        HostTensorAllocator::new(shared_cpu_ep())?.zeros(dtype, shape)
    }

    /// Take ownership of an already-allocated, contiguous `buffer` (allocated by
    /// `allocator`) and wrap it as a row-major tensor **without copying**. The
    /// executor uses this to hand a produced output's host buffer straight to
    /// the caller instead of round-tripping the bytes through
    /// [`copy_to_host`](ExecutionProvider::copy_to_host) plus a second
    /// allocate+copy in [`from_raw`]. The bytes are the exact same memory the
    /// kernel wrote, so this is numerically identical to the copy path.
    ///
    /// # Safety
    /// `buffer` must hold exactly `storage_bytes(numel)` bytes for `dtype` and
    /// `shape`, must be host-resident, and must be owned (not borrowed) so the
    /// tensor can free it exactly once on drop. Do not read or publish an
    /// uninitialized allocation before initializing its logical bytes.
    #[doc(hidden)]
    pub unsafe fn from_owned_buffer(
        allocator: Arc<dyn ExecutionProvider>,
        dtype: DataType,
        shape: Vec<usize>,
        buffer: DeviceBuffer,
    ) -> Self {
        let logical_bytes = checked_expected_bytes(dtype, &shape);
        debug_assert!(
            !buffer.is_borrowed(),
            "from_owned_buffer requires an owned buffer"
        );
        debug_assert_eq!(
            Some(buffer.len()),
            logical_bytes.map(|len| len.max(1)),
            "from_owned_buffer size mismatch for shape {shape:?} dtype {dtype:?}",
        );
        let device = buffer.device();
        let initialized_prefix_bytes = logical_bytes.map_or(0, |logical| logical.min(buffer.len()));
        Self {
            dtype,
            shape,
            layout: TensorLayout::contiguous(),
            device,
            storage: TensorStorage::Raw(Some(buffer)),
            initialized_prefix_bytes,
            allocator,
            import_guard: None,
            writable_guard: false,
            retained_host_owner: None,
        }
    }

    /// Build an `f32` tensor from a dense row-major slice.
    pub fn from_f32(shape: &[usize], data: &[f32]) -> Result<Self> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self::from_raw(DataType::Float32, shape.to_vec(), &bytes)
    }

    /// Build an `i64` tensor from a dense row-major slice.
    pub fn from_i64(shape: &[usize], data: &[i64]) -> Result<Self> {
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self::from_raw(DataType::Int64, shape.to_vec(), &bytes)
    }

    fn require_raw_dtype(dtype: DataType) -> Result<()> {
        if dtype == DataType::String {
            return Err(TensorError::Internal(
                "tensor(string) has no raw layout; use Tensor::from_strings and Tensor::as_strings"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Build a host string tensor, taking ownership of its UTF-8 elements.
    pub fn from_strings(shape: Vec<usize>, values: Vec<String>) -> Result<Self> {
        let count = nxrt_ir::checked_numel(&shape).ok_or_else(|| TensorError::ShapeOverflow {
            value: "Tensor::from_strings".into(),
            dims: shape.clone(),
        })?;
        if count != values.len() {
            return Err(TensorError::Internal(format!(
                "Tensor::from_strings: shape {shape:?} requires {count} elements, got {}",
                values.len()
            )));
        }
        let allocator = shared_cpu_ep();
        Ok(Self {
            dtype: DataType::String,
            shape,
            layout: TensorLayout::contiguous(),
            device: allocator.device_id(),
            storage: TensorStorage::Strings(Arc::new(values)),
            initialized_prefix_bytes: 0,
            allocator,
            import_guard: None,
            writable_guard: false,
            retained_host_owner: None,
        })
    }

    /// Borrow the row-major UTF-8 elements of a string tensor.
    pub fn as_strings(&self) -> Option<&[String]> {
        match &self.storage {
            TensorStorage::Strings(values) => Some(values),
            TensorStorage::Raw(_) => None,
        }
    }

    pub(crate) fn into_shared_parts(
        mut self,
    ) -> Result<(Arc<TensorBackingOwner>, DataType, Vec<usize>, TensorLayout)> {
        self.require_host_cache_completion()?;
        if self.retained_host_owner.is_some() {
            return Err(TensorError::Internal(
                "cannot transfer a retained Host KV cache as shared tensor storage: its raw buffer is only a view of the original allocation; copy it first with HostTensorAllocator::copy_tensor".into(),
            ));
        }
        let buffer = self
            .storage
            .take_raw()
            .ok_or_else(|| TensorError::Internal(
                "cannot transfer a tensor without raw allocation as shared storage; keep string tensors in their managed representation".into(),
            ))?;
        let storage = TensorBackingOwner::with_guard(
            Arc::clone(&self.allocator),
            buffer,
            self.import_guard.take(),
        );
        let dtype = self.dtype;
        let shape = std::mem::take(&mut self.shape);
        let layout = std::mem::take(&mut self.layout);
        Ok((storage, dtype, shape, layout))
    }

    /// The device this tensor lives on.
    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// Wrap **foreign, borrowed** memory in a `Tensor`, with an opaque `guard`
    /// that releases the foreign allocation when the tensor is dropped.
    ///
    /// This is the zero-copy *import* constructor: `buffer` must be a
    /// **borrowed** [`DeviceBuffer`] (built via
    /// [`DeviceBuffer::from_borrowed_parts`]) aliasing memory owned by whatever
    /// `guard` boxes up — for a DLPack import, `guard` owns the foreign
    /// `DLManagedTensor` and its `Drop` calls that tensor's `deleter` exactly
    /// once. A writable binding alias certifies only capacity and supplies no
    /// initialized bytes. Because the buffer is borrowed, the owning EP's `deallocate` is a
    /// no-op for it, so the *only* thing that frees the aliased memory is the
    /// guard.
    ///
    /// # Ordering invariant
    ///
    /// [`Drop`] deallocates `buffer` (a no-op for a borrowed buffer) and only
    /// **then** drops the guard, so the guard's deleter never runs while the
    /// buffer still aliases the foreign memory. Do not rely on the guard freeing
    /// anything the buffer still points at before `drop` completes.
    ///
    /// # Panics
    ///
    /// Panics (debug builds) if `buffer` is not borrowed — an owned buffer here
    /// would be double-freed (once by the EP, once by the guard).
    pub fn from_borrowed_parts_with_guard(
        allocator: Arc<dyn ExecutionProvider>,
        dtype: DataType,
        shape: Vec<usize>,
        layout: TensorLayout,
        buffer: DeviceBuffer,
        guard: Box<dyn core::any::Any + Send + Sync>,
    ) -> Self {
        debug_assert!(
            buffer.is_borrowed(),
            "from_borrowed_parts_with_guard requires a borrowed DeviceBuffer; \
             an owned buffer would be freed twice (EP deallocate + guard)"
        );
        let initialized_prefix_bytes = buffer.readable_alias_len().unwrap_or(0);
        Self {
            dtype,
            shape,
            layout,
            device: buffer.device(),
            storage: TensorStorage::Raw(Some(buffer)),
            initialized_prefix_bytes,
            allocator,
            import_guard: Some(guard),
            writable_guard: false,
            retained_host_owner: None,
        }
    }

    /// Borrow a read-only contiguous prefix of an owned Host tensor with a new
    /// shape whose byte length does not exceed `source`'s backing.
    ///
    /// Keeps `source` alive via an `Arc` lifetime guard without allocating
    /// payload memory.
    pub fn borrowed_prefix_view(source: &Arc<Self>, shape: Vec<usize>) -> Result<Self> {
        let bytes = source.try_as_host_bytes()?;
        let src_buf = source.buffer();
        if src_buf.is_borrowed() || source.retained_host_owner.is_some() {
            return Err(TensorError::Internal(
                "Tensor::borrowed_prefix_view requires an owned, non-retained Host tensor; materialize an owned copy before borrowing a prefix view"
                    .into(),
            ));
        }
        let expected = checked_expected_bytes(source.dtype, &shape).ok_or_else(|| {
            TensorError::ShapeOverflow {
                value: "borrowed prefix view".into(),
                dims: shape.clone(),
            }
        })?;
        if expected > bytes.len() {
            return Err(TensorError::Internal(format!(
                "Tensor::borrowed_prefix_view: requested shape {shape:?} ({expected} bytes) exceeds source backing ({} bytes); supply a larger backing tensor",
                bytes.len()
            )));
        }
        let layout = TensorLayout::contiguous();
        // SAFETY: `Arc::clone(source)` is stored in `import_guard` and keeps
        // the owned, immutable Host backing alive for the returned read-only
        // (`writable_guard = false`) Tensor. `src_buf.as_ptr()` is non-null and
        // valid for at least `bytes.len() >= expected` bytes.
        let buffer = unsafe {
            DeviceBuffer::from_borrowed_parts(
                src_buf.as_ptr() as *mut std::ffi::c_void,
                source.device,
                expected,
                src_buf.alignment(),
            )
        };
        Ok(Self::from_borrowed_parts_with_guard(
            Arc::clone(&source.allocator),
            source.dtype,
            shape,
            layout,
            buffer,
            Box::new(Arc::clone(source)),
        ))
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Base pointer of this tensor's backing allocation.
    ///
    /// For host-accessible devices (CPU, MLX) this is a dereferenceable host
    /// pointer; for device memory (CUDA/ROCm) it is an **opaque device address**
    /// only meaningful inside the owning EP's context — never dereference it on
    /// the host. This is the device-agnostic base the zero-copy DLPack **export**
    /// path hands to a consumer, so a CUDA-resident output can be borrowed as a
    /// `kDLCUDA` tensor without a host round-trip. Returns null for an empty
    /// (zero-element) tensor.
    pub fn device_ptr(&self) -> *const std::ffi::c_void {
        if self.dtype == DataType::String || self.numel() == 0 {
            std::ptr::null()
        } else {
            self.buffer().as_ptr()
        }
    }

    /// Block until all pending work on the owning EP's stream completes.
    ///
    /// Device-agnostic: the CPU EP's `sync` is a no-op, while the CUDA EP fully
    /// synchronizes its compute stream. The DLPack **export** path calls this
    /// before handing a `kDLCUDA` buffer to a foreign consumer, so the producer's
    /// device work is guaranteed complete (and thus the data valid) regardless of
    /// which stream the consumer reads on — the conservative, always-correct end
    /// of the DLPack stream handshake. A quarantined Host allocation cannot
    /// be made usable by synchronizing its allocator.
    pub fn sync(&self) -> Result<()> {
        self.require_host_cache_completion()?;
        self.allocator.sync()?;
        Ok(())
    }

    /// Clone this tensor while reporting allocation and shape failures.
    /// The immutable payload of a string tensor is shared.
    ///
    /// Prefer this over [`Clone`] in fallible runtime control-flow paths where an
    /// allocator failure must be propagated instead of panicking.
    pub fn try_clone(&self) -> SequenceResult<Tensor> {
        const OP: &str = "Tensor::try_clone";
        self.require_host_cache_completion()
            .map_err(|source| SequenceError::TensorCreation { op: OP, source })?;
        let shape = clone_shape(OP, &self.shape)?;
        if let TensorStorage::Strings(values) = &self.storage {
            return Ok(Self {
                shape,
                dtype: self.dtype,
                layout: self.layout.clone(),
                device: self.device,
                storage: TensorStorage::Strings(Arc::clone(values)),
                initialized_prefix_bytes: 0,
                allocator: Arc::clone(&self.allocator),
                import_guard: None,
                writable_guard: false,
                retained_host_owner: None,
            });
        }
        if checked_expected_bytes(self.dtype, &shape).is_none() {
            return Err(SequenceError::ShapeOverflow {
                op: OP,
                context: "tensor byte count",
                shape,
            });
        }
        Self::from_raw_in(
            Arc::clone(&self.allocator),
            self.dtype,
            shape,
            self.as_bytes(),
        )
        .map_err(|source| SequenceError::TensorCreation { op: OP, source })
    }

    fn buffer(&self) -> &DeviceBuffer {
        self.require_host_cache_completion()
            .expect("usable tensor backing");
        self.storage
            .raw()
            .expect("tensor(string) has no raw bytes; use Tensor::as_strings")
    }

    /// Borrow raw little-endian element bytes (fixed-width host tensors only).
    ///
    /// For `tensor(string)`, use [`Self::as_strings`] instead.
    pub fn as_bytes(&self) -> &[u8] {
        let n = self.dtype.storage_bytes(self.numel());
        let buffer = self.buffer();
        assert!(
            n <= self.initialized_prefix_bytes,
            "tensor geometry exceeds the initialized byte extent; use try_as_host_bytes to validate it"
        );
        // SAFETY: the live Host tensor has initialized logical bytes, not necessarily
        // initialized allocation padding.
        unsafe { host_prefix(buffer, n) }
    }

    /// Borrow checked logical bytes from fixed-width Host tensor backing.
    /// Mutable public dtype/shape metadata must not turn a routed input into an
    /// out-of-bounds slice. Spare allocation capacity is not logical payload.
    pub fn try_as_host_bytes(&self) -> Result<&[u8]> {
        self.require_host_cache_completion()?;
        let buffer = self.storage.raw().ok_or_else(|| TensorError::Internal(format!(
            "Tensor::try_as_host_bytes: dtype {:?}, shape {:?} has string storage; use as_strings instead of raw bytes", self.dtype, self.shape)))?;
        if self.dtype == DataType::String
            || !self.device.is_host_accessible()
            || !buffer.device().is_host_accessible()
        {
            return Err(TensorError::Internal(format!(
                "Tensor::try_as_host_bytes: dtype {:?}, shape {:?}, device {:?} cannot expose fixed-width Host bytes; use string access or explicitly transfer to Host",
                self.dtype, self.shape, self.device
            )));
        }
        if !self.layout.is_contiguous(&self.shape) {
            return Err(TensorError::Internal(format!(
                "Tensor::try_as_host_bytes: dtype {:?}, shape {:?}, layout {:?} is not contiguous; gather into a contiguous Host tensor before borrowing logical bytes",
                self.dtype, self.shape, self.layout
            )));
        }
        let expected = checked_expected_bytes(self.dtype, &self.shape).ok_or_else(|| TensorError::Internal(format!(
            "Tensor::try_as_host_bytes: dtype {:?}, shape {:?} logical byte extent overflows; reduce the tensor geometry", self.dtype, self.shape)))?;
        if expected > self.initialized_prefix_bytes {
            return Err(TensorError::Internal(format!(
                "Tensor::try_as_host_bytes: dtype {:?}, shape {:?} requires {expected} logical bytes, but backing contains {} initialized bytes; supply initialized backing or correct the tensor metadata",
                self.dtype, self.shape, self.initialized_prefix_bytes
            )));
        }
        // SAFETY: the tensor retains its Host allocation and geometry was checked.
        Ok(unsafe { host_prefix(buffer, expected) })
    }

    /// Retain the validated Host bytes as an owned kernel output, without copying.
    pub fn into_host_output_bytes(self) -> Result<nxrt_ep_api::HostOutputBytes> {
        if self.dtype == DataType::Undefined {
            return Err(TensorError::Internal(
                "kernel output bytes require a known element type; resolve the runtime output dtype before publication".into(),
            ));
        }
        if self.retained_host_owner.is_some() {
            return Err(TensorError::Internal(
                "a retained Host cache can be quarantined after publication; return an independently owned Host tensor as the kernel output".into(),
            ));
        }
        self.try_as_host_bytes()?;
        struct HostOutputTensor(Tensor);
        impl AsRef<[u8]> for HostOutputTensor {
            fn as_ref(&self) -> &[u8] {
                // This wrapper owns the checked tensor and its immutable metadata.
                self.0
                    .try_as_host_bytes()
                    .expect("validated Host output backing")
            }
        }
        Ok(nxrt_ep_api::HostOutputBytes::retain(HostOutputTensor(self)))
    }

    /// Replace this tensor's logical bytes without reallocating its backing
    /// buffer. Used by control-flow iteration inputs whose dtype/shape stay
    /// constant while their values change.
    #[doc(hidden)]
    pub fn overwrite_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.require_writable_storage()?;
        Self::require_raw_dtype(self.dtype)?;
        let expected = checked_expected_bytes(self.dtype, &self.shape).ok_or_else(|| {
            TensorError::ShapeOverflow {
                value: "Tensor::overwrite_bytes".into(),
                dims: self.shape.clone(),
            }
        })?;
        if bytes.len() != expected {
            return Err(TensorError::Internal(format!(
                "Tensor::overwrite_bytes: got {} bytes for shape {:?} dtype {:?}, expected {expected}",
                bytes.len(),
                self.shape,
                self.dtype
            )));
        }
        let buffer = self
            .storage
            .raw_mut()
            .expect("Tensor buffer taken only in Drop");
        self.allocator.copy_from_host(bytes, buffer)?;
        Ok(())
    }

    /// Borrow the elements as `f32` without copying (host tensors only).
    /// Returns `None` on big-endian or unexpectedly misaligned hosts; panics
    /// only when called on a non-`Float32` tensor.
    pub fn try_as_slice_f32(&self) -> Option<&[f32]> {
        assert_eq!(
            self.dtype,
            DataType::Float32,
            "try_as_slice_f32 on non-f32 tensor"
        );
        if cfg!(target_endian = "big") {
            return None;
        }
        let bytes = self.as_bytes();
        if bytes.as_ptr().align_offset(std::mem::align_of::<f32>()) != 0 {
            return None;
        }
        // SAFETY: Float32 tensor storage contains `numel` contiguous, aligned
        // f32 elements and the returned slice cannot outlive the tensor borrow.
        Some(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), self.numel()) })
    }

    /// Borrow Float16/BFloat16 storage as raw 16-bit elements without copying.
    /// Returns `None` on big-endian or unexpectedly misaligned hosts.
    pub fn try_as_slice_u16(&self) -> Option<&[u16]> {
        assert!(
            matches!(self.dtype, DataType::Float16 | DataType::BFloat16),
            "try_as_slice_u16 on non-16-bit float tensor"
        );
        if cfg!(target_endian = "big") {
            return None;
        }
        let bytes = self.as_bytes();
        if bytes.as_ptr().align_offset(std::mem::align_of::<u16>()) != 0 {
            return None;
        }
        // SAFETY: 16-bit float storage contains `numel` contiguous, aligned u16
        // bit patterns and the returned slice cannot outlive the tensor borrow.
        Some(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u16>(), self.numel()) })
    }

    /// Copy out the elements as `f32`. Panics if the dtype is not `Float32`.
    pub fn to_vec_f32(&self) -> Vec<f32> {
        assert_eq!(
            self.dtype,
            DataType::Float32,
            "to_vec_f32 on non-f32 tensor"
        );
        self.try_as_slice_f32().map_or_else(
            || {
                read_vec_le::<f32>(self.as_bytes())
                    .expect("Float32 tensor storage length must be a multiple of 4 bytes")
            },
            <[f32]>::to_vec,
        )
    }

    /// Copy out the elements as `i64`. Panics if the dtype is not `Int64`.
    pub fn to_vec_i64(&self) -> Vec<i64> {
        assert_eq!(self.dtype, DataType::Int64, "to_vec_i64 on non-i64 tensor");
        read_vec_le(self.as_bytes())
            .expect("Int64 tensor storage length must be a multiple of 8 bytes")
    }
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        self.try_clone()
            .expect("Tensor::clone: re-allocation of identical bytes")
    }
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .field("device", &self.device)
            .finish()
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        if let Some(buffer) = self.storage.take_raw() {
            // Return the original owner once; never retry a consumed release.
            let required = buffer.requires_backing_release();
            if let Err(error) = self.allocator.deallocate(buffer) {
                eprintln!(
                    "tensor {:?} {:?} on {:?} could not retire through '{}' (requires backing release: {required}): {error}; inspect retained ownership/quarantine before recreating the provider context",
                    self.dtype,
                    self.shape,
                    self.device,
                    self.allocator.name()
                );
            }
        }
        // Release any foreign (DLPack-imported) allocation *after* the buffer
        // aliasing it has been handed back to the EP. For a borrowed buffer the
        // `deallocate` above is a no-op, so this guard's `Drop` (which runs the
        // foreign deleter) is the sole owner that frees the memory — and it must
        // run last, once the buffer no longer aliases it. `None` for tensors
        // that own their allocation.
        let _ = self.import_guard.take();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_writes_reject_borrowed_aliases_without_touching_the_owner() {
        let owner = Arc::new(Tensor::from_raw(DataType::Uint8, vec![2], &[3, 5]).unwrap());
        let mut alias = Tensor::borrowed_prefix_view(&owner, vec![2]).unwrap();
        let overwrite = alias.overwrite_bytes(&[7, 7]).unwrap_err();
        let copy = alias.copy_from_host_at(1, &[7]).unwrap_err();
        for error in [overwrite, copy] {
            assert!(
                error.to_string().contains("read-only borrowed tensor"),
                "{error}"
            );
        }
        assert_eq!(owner.as_bytes(), &[3, 5]);

        let mut owned = Tensor::from_raw(DataType::Uint8, vec![2], &[3, 5]).unwrap();
        owned.overwrite_bytes(&[7, 7]).unwrap();
        owned.copy_from_host_at(1, &[9]).unwrap();
        assert_eq!(owned.as_bytes(), &[7, 9]);
    }
    use std::os::raw::c_void;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn backing_owner_keeps_foreign_guard_when_raw_transfer_is_refused() {
        struct ForeignBytes {
            bytes: Arc<[u8; 16]>,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for ForeignBytes {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }
        let drops = Arc::new(AtomicUsize::new(0));
        let foreign = ForeignBytes {
            bytes: Arc::new([7; 16]),
            drops: drops.clone(),
        };
        // Moving a Box owner after borrowing its contents would invalidate that
        // Unique-derived pointer. Arc keeps a stable shared allocation while
        // the guard itself moves; the borrowed buffer is strictly read-only.
        let pointer = Arc::as_ptr(&foreign.bytes).cast::<u8>();
        // SAFETY: the guard owns the exact allocation until the backing owner drops.
        let buffer = unsafe {
            DeviceBuffer::from_borrowed_parts(pointer.cast_mut().cast(), DeviceId::cpu(), 16, 1)
        };
        let shared =
            TensorBackingOwner::with_guard(cpu_allocator(), buffer, Some(Box::new(foreign)));
        let owner = Arc::try_unwrap(shared).unwrap();
        let owner = owner
            .try_into_buffer()
            .expect_err("foreign guard must not be detached");
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(owner.buffer().as_ptr() as usize, pointer as usize);
        // SAFETY: the fixture initialized all bytes of this Host owner.
        assert_eq!(unsafe { host_bytes(owner.buffer()) }, &[7; 16]);
        drop(owner);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn backing_owner_transfers_an_unguarded_allocation_once() {
        let allocator = cpu_allocator();
        let buffer = allocator.allocate(16, 16).unwrap();
        let pointer = buffer.as_ptr();
        // SAFETY: allocator produced this buffer.
        let shared = unsafe { TensorBackingOwner::new(allocator.clone(), buffer) };
        let owner = Arc::try_unwrap(shared).unwrap();
        let buffer = owner
            .try_into_buffer()
            .expect("ordinary owned buffer can transfer");
        assert_eq!(buffer.as_ptr(), pointer);
        allocator.deallocate(buffer).unwrap();
    }

    /// A guard whose `Drop` bumps a shared counter — stands in for the DLPack
    /// deleter the Python binding boxes into an imported tensor.
    struct CountingGuard(Arc<AtomicUsize>);
    impl Drop for CountingGuard {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn from_raw_rejects_geometry_overflow() {
        let error = Tensor::from_raw(DataType::Float32, vec![usize::MAX, 2], &[])
            .expect_err("overflowing tensor geometry must be rejected");
        assert!(matches!(error, TensorError::ShapeOverflow { .. }));
    }

    #[test]
    fn try_clone_deep_copies_shape_and_data() {
        let tensor = Tensor::from_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let cloned = tensor.try_clone().unwrap();

        assert_eq!(cloned.dtype, tensor.dtype);
        assert_eq!(cloned.shape, tensor.shape);
        assert_eq!(cloned.layout, tensor.layout);
        assert_eq!(cloned.as_bytes(), tensor.as_bytes());
        assert_ne!(cloned.device_ptr(), tensor.device_ptr());
    }

    #[test]
    fn device_binding_allocation_rejects_byte_overflow() {
        let element_count = usize::MAX / 4;
        let error = DeviceIoBinding::allocate(
            shared_cpu_ep(),
            DeviceBindingSpec {
                input_name: "huge".into(),
                bind_input: true,
                output_name: None,
                dtype: DataType::Float64,
                physical_shape: vec![element_count],
                logical_shape: vec![element_count],
                expose_logical_input_shape: false,
                decode_freeze_safe_mask: false,
                fixed_physical_strides: false,
                allocation_bytes: None,
                committed_ranges: None,
            },
        )
        .expect_err("overflowing device binding byte count must be rejected");
        assert!(matches!(error, TensorError::ShapeOverflow { .. }));
    }

    #[test]
    fn borrowed_guard_ctor_runs_guard_exactly_once_on_drop() {
        let drops = Arc::new(AtomicUsize::new(0));
        // Some real host memory the borrowed buffer can alias.
        let mut backing = [1.0f32, 2.0, 3.0, 4.0];
        let ptr = backing.as_mut_ptr() as *mut c_void;
        // SAFETY: `backing` outlives the tensor built below; 16 bytes, 4-aligned.
        let buffer = unsafe {
            DeviceBuffer::from_borrowed_parts(ptr, DeviceId::cpu(), backing.len() * 4, 4)
        };
        assert!(buffer.is_borrowed());

        let guard = Box::new(CountingGuard(drops.clone()));
        let tensor = Tensor::from_borrowed_parts_with_guard(
            shared_cpu_ep(),
            DataType::Float32,
            vec![4],
            TensorLayout::contiguous(),
            buffer,
            guard,
        );

        // The tensor aliases the backing store without copying it.
        assert_eq!(tensor.as_bytes().len(), 16);
        assert_eq!(tensor.try_as_slice_f32().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(tensor.to_vec_f32(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            drops.load(Ordering::SeqCst),
            0,
            "guard alive while tensor is"
        );

        drop(tensor);
        assert_eq!(
            drops.load(Ordering::SeqCst),
            1,
            "guard runs exactly once on drop"
        );
    }

    #[test]
    fn borrows_aligned_half_storage_as_raw_bits() {
        let bits = [0x3c00u16, 0x4000];
        let bytes = bits
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let tensor = Tensor::from_raw(DataType::Float16, vec![2], &bytes).unwrap();
        assert_eq!(tensor.try_as_slice_u16().unwrap(), bits);
    }

    /// `exposes_logical_input_shape` is a *static* property of the binding (fixed
    /// at allocation from the consumer-scoped capacity policy), whereas
    /// `has_dynamic_logical_input_shape` additionally requires the current logical
    /// shape to differ from physical. The single-token decode mask freeze relies
    /// on this distinction: a mask that exposes its logical prefix must NOT be
    /// frozen to physical capacity even while its logical shape still equals
    /// physical at construction — otherwise the padded width leaks into a
    /// non-capacity-aware consumer (GLM-5.2's indexer arithmetic).
    #[test]
    fn exposes_logical_is_static_while_dynamic_tracks_current_shape() {
        // A mask-like binding that exposes its logical prefix, allocated with
        // logical == physical (the state at decode construction time).
        let mut logical_mask = DeviceIoBinding::allocate(
            shared_cpu_ep(),
            DeviceBindingSpec {
                input_name: "attention_mask".into(),
                bind_input: true,
                output_name: None,
                dtype: DataType::Int64,
                physical_shape: vec![1, 4096],
                logical_shape: vec![1, 4096],
                expose_logical_input_shape: true,
                decode_freeze_safe_mask: false,
                fixed_physical_strides: false,
                allocation_bytes: None,
                committed_ranges: None,
            },
        )
        .unwrap();
        assert!(logical_mask.exposes_logical_input_shape());
        // Not yet dynamic: logical still equals physical.
        assert!(!logical_mask.has_dynamic_logical_input_shape());
        // Kernels observe the logical prefix, so once decode drives the mask to
        // the growing valid length it becomes dynamic (and forfeits capture).
        logical_mask.set_logical_shape(vec![1, 5]).unwrap();
        assert!(logical_mask.exposes_logical_input_shape());
        assert!(logical_mask.has_dynamic_logical_input_shape());
        assert_eq!(logical_mask.kernel_input_shape(), &[1, 5]);

        // A capacity-exposing binding (all consumers padded-safe) never exposes
        // its logical prefix: it stays frozen at physical capacity regardless of
        // the current logical shape, so kernels always see the padded width.
        let mut physical_mask = DeviceIoBinding::allocate(
            shared_cpu_ep(),
            DeviceBindingSpec {
                input_name: "attention_mask".into(),
                bind_input: true,
                output_name: None,
                dtype: DataType::Int64,
                physical_shape: vec![1, 4096],
                logical_shape: vec![1, 5],
                expose_logical_input_shape: false,
                decode_freeze_safe_mask: false,
                fixed_physical_strides: false,
                allocation_bytes: None,
                committed_ranges: None,
            },
        )
        .unwrap();
        assert!(!physical_mask.exposes_logical_input_shape());
        assert!(!physical_mask.has_dynamic_logical_input_shape());
        assert_eq!(physical_mask.kernel_input_shape(), &[1, 4096]);
        physical_mask.set_logical_shape(vec![1, 4096]).unwrap();
        assert!(!physical_mask.exposes_logical_input_shape());
    }

    #[test]
    fn fixed_stride_binding_keeps_logical_shape_without_capture_decline() {
        let binding = DeviceIoBinding::allocate(
            shared_cpu_ep(),
            DeviceBindingSpec {
                input_name: "past_records".into(),
                bind_input: true,
                output_name: Some("present_records".into()),
                dtype: DataType::Uint8,
                physical_shape: vec![3, 65, 583],
                logical_shape: vec![3, 2, 583],
                expose_logical_input_shape: true,
                decode_freeze_safe_mask: false,
                fixed_physical_strides: true,
                allocation_bytes: None,
                committed_ranges: None,
            },
        )
        .unwrap();
        assert_eq!(binding.kernel_input_shape(), &[3, 2, 583]);
        assert!(binding.fixed_physical_strides());
        assert!(!binding.has_dynamic_logical_input_shape());
    }

    /// A zeroed tensor is zero even when the allocation is not.
    ///
    /// `zeros` writes the bytes in place instead of copying a zeroed `Vec` in,
    /// which is cheaper and just as correct -- but it moves the guarantee from
    /// obvious to asserted. Freshly mapped pages are usually already zero, so a
    /// test that only allocated would pass whether or not the zeroing happened.
    /// This dirties the buffer first, through the same public surface.
    #[test]
    fn a_zeroed_tensor_is_zero_even_over_dirty_memory() {
        // Allocate, poison, drop: the allocator is very likely to hand the same
        // block back to the next request of the same size.
        let poison = Tensor::from_raw(DataType::Float32, vec![2, 8], &[0xABu8; 64])
            .expect("a poisoned tensor");
        drop(poison);

        let zeroed = Tensor::zeros(DataType::Float32, vec![2, 8]).expect("a zeroed tensor");
        let values = zeroed.to_vec_f32();
        assert_eq!(values.len(), 16);
        assert!(
            values.iter().all(|value| *value == 0.0),
            "zeros() returned {values:?}"
        );
    }

    #[test]
    fn borrowed_prefix_view_shares_backing_and_rejects_oversized_shape() {
        let backing = Arc::new(Tensor::from_i64(&[1, 8], &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap());
        let view = Tensor::borrowed_prefix_view(&backing, vec![1, 5]).unwrap();
        assert_eq!(view.shape, vec![1, 5]);
        assert_eq!(view.device_ptr(), backing.device_ptr());
        assert_eq!(view.to_vec_i64(), vec![1, 2, 3, 4, 5]);
        assert_eq!(view.try_as_host_bytes().unwrap().len(), 5 * 8);
        assert!(
            Tensor::borrowed_prefix_view(&backing, vec![1, 0])
                .unwrap()
                .try_as_host_bytes()
                .unwrap()
                .is_empty()
        );
        let err = Tensor::borrowed_prefix_view(&backing, vec![1, 9])
            .expect_err("prefix view larger than backing must fail");
        assert!(err.to_string().contains("exceeds source backing"), "{err}");
        let view_arc = Arc::new(view);
        let borrowed_err = Tensor::borrowed_prefix_view(&view_arc, vec![1, 2])
            .expect_err("prefix view of a borrowed source must fail");
        assert!(
            borrowed_err.to_string().contains("owned, non-retained"),
            "{borrowed_err}"
        );
    }

    /// A growable KV input starts with an empty sequence axis, so this shape is
    /// reached on a hybrid decoder's first step.
    #[test]
    fn a_zeroed_tensor_of_no_elements_is_valid() {
        let empty = Tensor::zeros(DataType::Float32, vec![1, 8, 0, 4]).expect("allocatable");
        assert_eq!(empty.shape, vec![1, 8, 0, 4]);
        assert!(empty.to_vec_f32().is_empty());
    }
}

#[cfg(test)]
#[path = "tensor/persistent_backing_tests.rs"]
mod persistent_backing_tests;

#[cfg(test)]
mod checked_host_byte_tests {
    use super::*;

    #[test]
    fn checked_host_output_cannot_grow_into_allocation_padding() {
        let empty = Tensor::from_raw(DataType::Uint8, vec![0], &[]).unwrap();
        assert!(empty.into_host_output_bytes().unwrap().is_empty());

        let mut reshaped = Tensor::from_raw(DataType::Uint8, vec![0], &[]).unwrap();
        reshaped.shape[0] = 1;
        let error = reshaped.into_host_output_bytes().unwrap_err().to_string();
        assert!(error.contains("requires 1 logical bytes"), "{error}");
        assert!(error.contains("0 initialized bytes"), "{error}");
    }

    #[test]
    fn writable_alias_capacity_does_not_certify_an_initialized_output() {
        let mut allocation = Box::new(std::mem::MaybeUninit::<u8>::uninit());
        // SAFETY: the Tensor takes the exclusive allocation owner below. The
        // alias represents writable capacity only; no bytes have been written.
        let buffer = unsafe {
            DeviceBuffer::from_borrowed_mut_parts(
                allocation.as_mut_ptr().cast(),
                DeviceId::cpu(),
                1,
                1,
            )
        }
        .unwrap();
        let tensor = Tensor::from_borrowed_parts_with_guard(
            cpu_allocator(),
            DataType::Uint8,
            vec![1],
            TensorLayout::contiguous(),
            buffer,
            allocation,
        );
        assert!(
            tensor
                .into_host_output_bytes()
                .unwrap_err()
                .to_string()
                .contains("0 initialized bytes")
        );
    }

    #[test]
    fn checked_host_bytes_reject_malformed_geometry_and_allow_healthy_retry() {
        let mut tensor = Tensor::from_i64(&[1], &[7]).unwrap();
        assert_eq!(tensor.try_as_host_bytes().unwrap(), 7i64.to_le_bytes());
        tensor.shape = vec![2];
        let error = tensor.try_as_host_bytes().unwrap_err().to_string();
        assert!(
            error.contains("Int64") && error.contains("16") && error.contains("8"),
            "{error}"
        );
        tensor.shape = vec![usize::MAX, 2];
        assert!(
            tensor
                .try_as_host_bytes()
                .unwrap_err()
                .to_string()
                .contains("overflows")
        );
        tensor.shape = vec![1];
        tensor.dtype = DataType::String;
        assert!(tensor.try_as_host_bytes().is_err());
        tensor.dtype = DataType::Int64;
        tensor.device = DeviceId::cuda(0);
        assert!(
            tensor
                .try_as_host_bytes()
                .unwrap_err()
                .to_string()
                .contains("Host")
        );
        tensor.device = DeviceId::cpu();
        assert_eq!(tensor.try_as_host_bytes().unwrap(), 7i64.to_le_bytes());
        let mut small = Tensor::from_raw(DataType::Int32, vec![1], &7i32.to_le_bytes()).unwrap();
        small.dtype = DataType::Int64;
        assert!(small.try_as_host_bytes().is_err());
        let mut strided = Tensor::from_i64(&[2], &[3, 7]).unwrap();
        strided.layout = TensorLayout::strided(vec![2]);
        let error = strided.try_as_host_bytes().unwrap_err().to_string();
        assert!(
            error.contains("layout") && error.contains("contiguous"),
            "{error}"
        );
        strided.layout = TensorLayout::contiguous();
        assert_eq!(strided.try_as_host_bytes().unwrap().len(), 16);
        let empty = Tensor::from_i64(&[0], &[]).unwrap();
        assert!(empty.try_as_host_bytes().unwrap().is_empty());
        let mut strings = Tensor::from_strings(vec![1], vec!["x".into()]).unwrap();
        strings.dtype = DataType::Int32;
        assert!(strings.try_as_host_bytes().is_err());
    }
}
