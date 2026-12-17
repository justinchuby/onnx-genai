use super::memory_info::host_cpu_memory_info;
use std::ffi::{CString, c_void};
use std::ptr;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use nxrt_ir::{DataType, Dim, Graph};
use nxrt_ort_sys as ort;

use super::ffi_helpers::*;
use crate::error::{EpError, Result};
use crate::tensor::{TensorMut, TensorView};

mod c_api;
mod graph_view;
pub(super) mod kvp;
#[cfg(test)]
mod tests;

pub(super) use c_api::{
    OrtChar, check_compute_status, check_status, host_create_status, host_default_logger, ort_api,
    ort_api_base, release_status, status_error,
};
#[allow(unused_imports)]
pub(super) use graph_view::since_version;
use graph_view::*;
pub(super) use graph_view::{
    HostGraph, HostNode, HostNodeComputeContext, HostOpAttr, HostSupportInfo, HostValueInfo,
    dtype_to_ort,
};
pub(super) use kvp::HostKeyValuePairs;

#[repr(C)]
pub(super) struct HostStatus {
    code: ort::OrtErrorCode,
    msg: CString,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum HostDims {
    Inline { data: [i64; 8], len: u8 },
    Heap(Vec<i64>),
}

impl HostDims {
    pub(super) fn from_slice(dims: &[i64]) -> Self {
        if dims.len() <= 8 {
            let mut data = [0_i64; 8];
            data[..dims.len()].copy_from_slice(dims);
            Self::Inline {
                data,
                len: dims.len() as u8,
            }
        } else {
            Self::Heap(dims.to_vec())
        }
    }

    pub(super) fn from_usize_slice(dims: &[usize]) -> std::result::Result<Self, String> {
        if dims.len() <= 8 {
            let mut data = [0_i64; 8];
            for (dst, &dim) in data.iter_mut().zip(dims) {
                *dst = i64::try_from(dim).map_err(|_| {
                    format!("tensor dimension {dim} exceeds ORT's i64 range; reduce the dimensions")
                })?;
            }
            Ok(Self::Inline {
                data,
                len: dims.len() as u8,
            })
        } else {
            let vec = dims
                .iter()
                .map(|&dim| {
                    i64::try_from(dim).map_err(|_| {
                        format!(
                            "tensor dimension {dim} exceeds ORT's i64 range; reduce the dimensions"
                        )
                    })
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(Self::Heap(vec))
        }
    }
}

impl std::ops::Deref for HostDims {
    type Target = [i64];

    fn deref(&self) -> &[i64] {
        match self {
            Self::Inline { data, len } => &data[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

#[repr(C)]
pub(super) struct HostTensorTypeAndShapeInfo {
    pub(super) dtype: ort::ONNXTensorElementDataType,
    pub(super) dims: Option<HostDims>,
    symbols: Vec<CString>,
}

impl HostTensorTypeAndShapeInfo {
    pub(super) fn concrete(dtype: DataType, dims: &[usize]) -> std::result::Result<Self, String> {
        Ok(Self {
            dtype: dtype_to_ort(dtype),
            dims: Some(HostDims::from_usize_slice(dims)?),
            symbols: Vec::new(),
        })
    }

    fn for_value(graph: &Graph, value: &nxrt_ir::Value) -> std::result::Result<Self, String> {
        let shape = value.tensor_shape();
        let symbols = shape.map(|shape| shape.iter().map(|dim| {
            let name = match dim {
                Dim::Symbolic(id) => graph.symbol_constraints.get(id).and_then(|constraint| constraint.name.as_deref()).unwrap_or(""),
                Dim::Static(_) => "",
            };
            CString::new(name).map_err(|_| format!("value {:?} dimension symbol contains an embedded NUL; use native IR compilation for this symbol", value.id()))
        }).collect::<std::result::Result<Vec<_>, _>>()).transpose()?.unwrap_or_default();
        let dims = shape.map(|shape| shape.iter().map(|dim| match dim {
            Dim::Static(dim) => i64::try_from(*dim).map_err(|_| format!("value {:?} dimension {dim} exceeds ORT's i64 range; reduce the shape", value.id())),
            Dim::Symbolic(_) => Ok(-1),
        }).collect::<std::result::Result<Vec<_>, _>>()).transpose()?.map(|v| HostDims::from_slice(&v));
        Ok(Self {
            dtype: dtype_to_ort(value.tensor_dtype().unwrap_or(DataType::Undefined)),
            dims,
            symbols,
        })
    }
}

#[repr(C)]
pub(super) struct HostTypeInfo {
    kind: ort::ONNXType,
    tensor: HostTensorTypeAndShapeInfo,
}

impl HostTypeInfo {
    fn for_value(graph: &Graph, value: &nxrt_ir::Value) -> std::result::Result<Self, String> {
        use nxrt_ir::onnx::type_proto::Value as Type;
        let kind = match value
            .declared_type
            .as_ref()
            .and_then(|ty| ty.value.as_ref())
        {
            Some(Type::SequenceType(_)) => ort::ONNX_TYPE_SEQUENCE,
            Some(Type::OptionalType(_)) => ort::ONNX_TYPE_OPTIONAL,
            Some(Type::MapType(_)) => ort::ONNX_TYPE_MAP,
            Some(Type::SparseTensorType(_)) => ort::ONNX_TYPE_SPARSETENSOR,
            Some(Type::OpaqueType(_)) => ort::ONNX_TYPE_OPAQUE,
            Some(Type::TensorType(_)) => ort::ONNX_TYPE_TENSOR,
            None if value.tensor_dtype().is_some() || value.tensor_shape().is_some() => {
                ort::ONNX_TYPE_TENSOR
            }
            None => ort::ONNX_TYPE_UNKNOWN,
        };
        Ok(Self {
            kind,
            tensor: HostTensorTypeAndShapeInfo::for_value(graph, value)?,
        })
    }
}

#[repr(C)]
pub(super) struct HostOrtValue {
    pub(super) tensor: HostTensorTypeAndShapeInfo,
    pub(super) storage: HostOrtValueStorage,
}

/// An immutable initializer can cross threads; mutable Compute values cannot.
/// Private construction admits only retained immutable bytes or owned strings.
#[repr(transparent)]
pub(super) struct HostInitializer(HostOrtValue);
impl HostInitializer {
    pub(super) fn numeric(
        tensor: HostTensorTypeAndShapeInfo,
        bytes: nxrt_ir::TensorBytes,
    ) -> Arc<Self> {
        Arc::new(Self(HostOrtValue {
            tensor,
            storage: HostOrtValueStorage::Retained(bytes),
        }))
    }
    pub(super) fn strings(tensor: HostTensorTypeAndShapeInfo, strings: Vec<Vec<u8>>) -> Arc<Self> {
        Arc::new(Self(HostOrtValue {
            tensor,
            storage: HostOrtValueStorage::Strings(strings),
        }))
    }
    fn as_ort_value(&self) -> *const ort::OrtValue {
        (&self.0 as *const HostOrtValue).cast()
    }
}
impl std::ops::Deref for HostInitializer {
    type Target = HostOrtValue;
    fn deref(&self) -> &HostOrtValue {
        &self.0
    }
}
// SAFETY: private constructors exclude borrowed/mutable storage. All payload and
// tensor metadata are owned, immutable, Send+Sync; mutable ABI data access fails.
unsafe impl Send for HostInitializer {}
unsafe impl Sync for HostInitializer {}

pub(super) enum HostOrtValueStorage {
    Owned(Vec<u8>),
    Strings(Vec<Vec<u8>>),
    Borrowed {
        ptr: *mut c_void,
        len: usize,
    },
    /// Original immutable bytes, including their actual map/grant/policy.
    Retained(nxrt_ir::TensorBytes),
    Staging(super::device::HostStaging),
    Device(super::device::DeviceBuffer),
    Resident(std::rc::Rc<super::device::DeviceBuffer>),
    ExternalDevice {
        ptr: *const c_void,
        len: usize,
        info: *const ort::OrtMemoryInfo,
    },
}

impl HostOrtValue {
    pub(super) fn memory_info(&self) -> *const ort::OrtMemoryInfo {
        match &self.storage {
            HostOrtValueStorage::Device(buffer) => buffer.info,
            HostOrtValueStorage::Resident(buffer) => buffer.info,
            HostOrtValueStorage::ExternalDevice { info, .. } => *info,
            _ => host_cpu_memory_info(),
        }
    }

    fn data_ptr(&self) -> *const c_void {
        match &self.storage {
            HostOrtValueStorage::Owned(data) => data.as_ptr().cast(),
            HostOrtValueStorage::Strings(_) => ptr::null(),
            HostOrtValueStorage::Borrowed { ptr, .. } => (*ptr).cast_const(),
            HostOrtValueStorage::Retained(bytes) => bytes.as_ptr().cast(),
            HostOrtValueStorage::Staging(bytes) => bytes.ptr().cast(),
            HostOrtValueStorage::Device(buffer) => buffer.token.cast_const(),
            HostOrtValueStorage::Resident(buffer) => buffer.token.cast_const(),
            HostOrtValueStorage::ExternalDevice { ptr, .. } => *ptr,
        }
    }

    fn data_mut_ptr(&mut self) -> *mut c_void {
        match &mut self.storage {
            HostOrtValueStorage::Owned(data) => data.as_mut_ptr().cast(),
            HostOrtValueStorage::Strings(_) => ptr::null_mut(),
            HostOrtValueStorage::Borrowed { ptr, .. } => *ptr,
            // No mutable pointer exists for a shared, read-only mapping, and
            // aliasing one mutably to satisfy a caller would be worse than
            // refusing. The accessor turns this into an error status rather
            // than reporting success with a null pointer.
            HostOrtValueStorage::Retained(_)
            | HostOrtValueStorage::Resident(_)
            | HostOrtValueStorage::ExternalDevice { .. } => ptr::null_mut(),
            HostOrtValueStorage::Staging(bytes) => bytes.ptr().cast(),
            HostOrtValueStorage::Device(buffer) => buffer.token,
        }
    }

    pub(super) fn byte_len(&self) -> usize {
        match &self.storage {
            HostOrtValueStorage::Owned(data) => data.len(),
            HostOrtValueStorage::Strings(data) => data.iter().map(Vec::len).sum(),
            HostOrtValueStorage::Borrowed { len, .. } => *len,
            HostOrtValueStorage::Retained(bytes) => bytes.len(),
            HostOrtValueStorage::Staging(bytes) => bytes.len(),
            HostOrtValueStorage::Device(buffer) => buffer.len,
            HostOrtValueStorage::Resident(buffer) => buffer.len,
            HostOrtValueStorage::ExternalDevice { len, .. } => *len,
        }
    }
}

/// The foreign Compute ABI discovers scratch requests at callback time. Use
/// the configured Host provider's existing lane pool, retaining all loans until
/// Compute returns. The observed high-water mark coalesces warm calls into one
/// loan; cold growth keeps old pointers live and funds every spill separately.
enum ScratchBacking<'a> {
    Borrowed(crate::WorkspaceView),
    Pooled {
        provider: &'a dyn crate::ExecutionProvider,
        primary: Option<crate::WorkspaceAllocation>,
        spills: Vec<crate::WorkspaceAllocation>,
    },
}
/// Provider and hint are borrowed from the compiled kernel for this Compute.
/// Only pooled backing owns loans; borrowed backing can never acquire a spill.
struct HostScratch<'a> {
    backing: ScratchBacking<'a>,
    peak: &'a AtomicUsize,
    cursor: usize,
    total: usize,
}
impl<'a> HostScratch<'a> {
    const ALIGNMENT: usize = 16;
    fn new(
        provider: &'a dyn crate::ExecutionProvider,
        peak: &'a AtomicUsize,
        borrowed: Option<crate::WorkspaceView>,
    ) -> Self {
        let backing = match borrowed {
            Some(view) => ScratchBacking::Borrowed(view),
            None => ScratchBacking::Pooled {
                provider,
                primary: None,
                spills: Vec::new(),
            },
        };
        Self {
            backing,
            peak,
            cursor: 0,
            total: 0,
        }
    }
    fn capacity_refusal(error: &EpError) -> bool {
        let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(error);
        while let Some(error) = cause {
            // Transparent error wrappers expose their inner source rather
            // than the wrapped value itself; unwrap those typed values before
            // classifying, without parsing strings or retrying hard failures.
            let memory = error
                .downcast_ref::<nxrt_memory_api::MemoryError>()
                .or_else(|| match error.downcast_ref::<EpError>() {
                    Some(EpError::Memory(memory)) => Some(memory),
                    _ => None,
                })
                .or_else(|| {
                    match error.downcast_ref::<nxrt_memory_governor::AllocationTransactionError>() {
                        Some(nxrt_memory_governor::AllocationTransactionError::Memory(memory)) => {
                            Some(memory)
                        }
                        _ => None,
                    }
                });
            if let Some(memory) = memory {
                return matches!(
                    memory,
                    nxrt_memory_api::MemoryError::TierExhausted { .. }
                        | nxrt_memory_api::MemoryError::CapacityUnavailable { .. }
                );
            }
            cause = error.source();
        }
        false
    }
    fn allocate(&mut self, bytes: usize) -> Result<*mut c_void> {
        if bytes == 0 {
            return Ok(std::ptr::NonNull::<u128>::dangling().as_ptr().cast());
        }
        let layout = std::alloc::Layout::from_size_align(bytes, Self::ALIGNMENT)
            .map_err(|_| EpError::KernelFailed(format!("plugin Host scratch request of {bytes} bytes exceeds addressable capacity; reduce the request or batch dimensions")))?.pad_to_align();
        let bytes = layout.size();
        let total = self.total.checked_add(bytes).filter(|&total| total <= isize::MAX as usize)
            .ok_or_else(|| EpError::KernelFailed("plugin Host scratch requests exceed addressable aggregate capacity; reduce simultaneous scratch demand".into()))?;
        let ptr = match &mut self.backing {
            ScratchBacking::Borrowed(view) => {
                let end = self.cursor.checked_add(bytes).ok_or_else(|| {
                    EpError::KernelFailed(
                        "plugin borrowed scratch offset overflows; reduce scratch demand".into(),
                    )
                })?;
                let address = view.ptr().0 as usize;
                if end > view.bytes()
                    || address == 0
                    || !address.is_multiple_of(Self::ALIGNMENT)
                    || address.checked_add(end).is_none()
                {
                    return Err(EpError::KernelFailed(format!(
                        "plugin needs {end} bytes of aligned Host scratch but the enclosing workspace has {} bytes at {address:#x}; prepare sufficient {}-byte-aligned backing before Compute",
                        view.bytes(),
                        Self::ALIGNMENT
                    )));
                }
                self.cursor = end;
                view.ptr().0.cast::<u8>().wrapping_add(end - bytes).cast()
            }
            ScratchBacking::Pooled {
                provider,
                primary,
                spills,
            } => {
                if primary.is_none() {
                    // The hint is optional, never an admission requirement. Borrow only
                    // on the first nonempty callback, so a scratch-free branch stays
                    // free even after a larger previous Compute.
                    let hint = self.peak.load(Ordering::Relaxed);
                    let capacity = hint.max(bytes);
                    let role = nxrt_memory_api::MemoryRole::Workspace { step_scoped: true };
                    *primary = Some(
                        match provider.allocate_workspace(
                            crate::CapacityRange::exact((capacity) as u64),
                            Self::ALIGNMENT,
                            role,
                        ) {
                            Ok(loan) => loan,
                            Err(error) if capacity > bytes && Self::capacity_refusal(&error) => {
                                // Explicit capacity refusal can discard an old large hint;
                                // ownership/context/reclaim failures must propagate intact.
                                let _ = self.peak.compare_exchange(
                                    hint,
                                    bytes,
                                    Ordering::Relaxed,
                                    Ordering::Relaxed,
                                );
                                provider.allocate_workspace(
                                    crate::CapacityRange::exact((bytes) as u64),
                                    Self::ALIGNMENT,
                                    role,
                                )?
                            }
                            Err(error) => return Err(error),
                        },
                    );
                }
                let primary = primary.as_mut().expect("primary scratch loan initialized");
                let end = self.cursor.checked_add(bytes).ok_or_else(|| {
                    EpError::KernelFailed(
                        "plugin scratch offset overflows; reduce scratch demand".into(),
                    )
                })?;
                if end <= primary.len() {
                    let ptr = primary
                        .as_mut_ptr()
                        .cast::<u8>()
                        .wrapping_add(self.cursor)
                        .cast();
                    self.cursor = end;
                    ptr
                } else {
                    // Never resize a live loan: earlier callbacks may still use its
                    // address. The next Compute borrows one larger lane instead.
                    spills.try_reserve(1).map_err(|error| EpError::KernelFailed(format!("plugin scratch spill bookkeeping allocation failed: {error}; reduce concurrent scratch requests")))?;
                    let mut spill = provider.allocate_workspace(
                        crate::CapacityRange::exact((bytes) as u64),
                        Self::ALIGNMENT,
                        nxrt_memory_api::MemoryRole::Workspace { step_scoped: true },
                    )?;
                    let ptr = spill.as_mut_ptr();
                    spills.push(spill);
                    ptr
                }
            }
        };
        self.total = total;
        Ok(ptr)
    }
}
impl HostScratch<'_> {
    fn finish(&mut self, successful_compute: bool) -> Result<()> {
        if successful_compute {
            self.peak.fetch_max(self.total, Ordering::Relaxed);
        }
        let ScratchBacking::Pooled {
            provider,
            primary,
            spills,
        } = &mut self.backing
        else {
            return Ok(());
        };
        let mut failure = None;
        for loan in primary.take().into_iter().chain(spills.drain(..)) {
            if let Err(error) = provider.deallocate_workspace(loan) {
                failure.get_or_insert(error);
            }
        }
        if let Some(error) = failure {
            return Err(EpError::Backend {
                operation: "returning plugin Host scratch to its configured workspace provider",
                source: Box::new(error),
            });
        }
        Ok(())
    }
}
impl Drop for HostScratch<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.finish(false) {
            eprintln!(
                "plugin Host scratch cleanup failed: {error}; inspect the workspace ownership contract before reusing this provider"
            );
        }
    }
}

pub(super) enum ComputeInputBinding {
    Caller(usize),
    Fixed(HostFixedInput),
}
pub(super) struct HostFixedInput {
    owner: Arc<HostInitializer>,
    dtype: DataType,
    shape: Vec<usize>,
    strides: Vec<i64>,
    region: nxrt_ir::ExternalMmapRegion,
}
impl HostFixedInput {
    fn from_owner(owner: Arc<HostInitializer>) -> Result<Option<Self>> {
        let HostOrtValueStorage::Retained(bytes) = &owner.storage else {
            return Ok(None);
        };
        let Some(region) = bytes.external_mmap_region() else {
            return Ok(None);
        };
        if region.len != bytes.len() || region.offset.checked_add(region.len).is_none() {
            return Err(EpError::KernelFailed("fixed plugin initializer mapping hint must cover the complete retained byte array with an addressable offset/length; preserve the real mapped source extent".into()));
        }

        let dtype = DataType::from_onnx(owner.tensor.dtype as _).ok_or_else(|| EpError::KernelFailed("fixed plugin initializer has unsupported tensor dtype; preserve its Compile-only input".into()))?;
        let shape = owner
            .tensor
            .dims
            .as_ref()
            .ok_or_else(|| {
                EpError::KernelFailed("fixed plugin initializer requires a concrete shape".into())
            })?
            .iter()
            .map(|&d| {
                usize::try_from(d).map_err(|_| {
                    EpError::KernelFailed(
                        "fixed plugin initializer has a negative or unaddressable extent".into(),
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let required = nxrt_ir::checked_expected_bytes(dtype, &shape).ok_or_else(|| EpError::KernelFailed("fixed plugin initializer logical byte count overflows; preserve an addressable tensor shape".into()))?;
        if required > region.len {
            return Err(EpError::KernelFailed("fixed plugin initializer logical bytes exceed its retained mapped extent; bind the complete original source storage".into()));
        }
        let strides = nxrt_ir::compute_contiguous_strides(&shape)
            .map_err(|e| EpError::KernelFailed(format!("fixed plugin initializer layout: {e}")))?;
        Ok(Some(Self {
            owner,
            dtype,
            shape,
            strides,
            region,
        }))
    }
    fn view(&self) -> TensorView<'_> {
        TensorView::new(
            crate::DevicePtr(self.owner.data_ptr()),
            self.dtype,
            &self.shape,
            &self.strides,
            nxrt_ir::DeviceId::cpu(),
        )
        .with_backing(crate::TensorBacking::ExternalMmap(self.region))
    }

    fn matches_caller(&self, input: &TensorView<'_>) -> bool {
        !input.is_absent()
            && input.data.0 == self.owner.data_ptr()
            && input.byte_offset == 0
            && input.dtype == self.dtype
            && input.shape == self.shape.as_slice()
            && input.strides == self.strides.as_slice()
            && input.device.is_host_accessible()
            && input.backing == crate::TensorBacking::ExternalMmap(self.region)
    }

    fn has_exact_logical_byte_len(&self) -> bool {
        nxrt_ir::checked_expected_bytes(self.dtype, &self.shape) == Some(self.region.len)
    }
}
/// Pre-validated compiled input bindings (fixed initializers + caller slots).
///
/// Two layouts exist:
/// - `compact`: `CompleteTensorBody` claims where constant initializers were
///   removed from `claim.input_values`, so the caller passes only `caller_count`
///   positional inputs (`0..caller_count`).
/// - `overlay`: ordinary `PluginExecution::Host` claims where `claim.input_values`
///   is preserved intact, so the caller still passes all `bindings.len()` inputs.
///   At `Compute` time, once every `Fixed` slot matches the caller's view
///   (pointer, layout, residency, and `ExternalMmap` provenance), only the
///   non-fixed caller slots allocate `HostOrtValue` wrappers and `Fixed` slots
///   bind directly to their immutable `Arc<HostInitializer>`.
#[derive(Default)]
pub(super) struct CompiledInputBindings {
    bindings: Vec<ComputeInputBinding>,
    expected_caller_inputs: usize,
    caller_indices_valid: bool,
    /// `true` when `bindings` overlays a full-arity caller input slice rather
    /// than a compacted `CompleteTensorBody` caller slice.
    overlay: bool,
    /// For `overlay` bindings: the list of caller slot indices that are NOT
    /// `Fixed`, and a slot -> compact storage index lookup table so
    /// `HostKernelContext.inputs` holds only non-fixed caller slots.
    caller_slots: Vec<usize>,
    storage_slots: Vec<usize>,
    fixed_slots: Vec<usize>,
}

impl CompiledInputBindings {
    pub(super) fn compact(bindings: Vec<ComputeInputBinding>) -> Self {
        let caller_count = bindings
            .iter()
            .filter(|binding| matches!(binding, ComputeInputBinding::Caller(_)))
            .count();
        let caller_indices_valid = !bindings
            .iter()
            .any(|binding| matches!(binding, ComputeInputBinding::Caller(index) if *index >= caller_count));
        Self {
            bindings,
            expected_caller_inputs: caller_count,
            caller_indices_valid,
            overlay: false,
            caller_slots: Vec::new(),
            storage_slots: Vec::new(),
            fixed_slots: Vec::new(),
        }
    }

    pub(super) fn overlay(bindings: Vec<ComputeInputBinding>) -> Self {
        let total = bindings.len();
        let mut caller_slots = Vec::new();
        let mut storage_slots = vec![usize::MAX; total];
        let mut fixed_slots = Vec::new();
        for (slot, binding) in bindings.iter().enumerate() {
            match binding {
                ComputeInputBinding::Caller(idx) => {
                    debug_assert_eq!(*idx, slot);
                    storage_slots[slot] = caller_slots.len();
                    caller_slots.push(*idx);
                }
                ComputeInputBinding::Fixed(_) => {
                    fixed_slots.push(slot);
                }
            }
        }
        Self {
            bindings,
            expected_caller_inputs: total,
            caller_indices_valid: true,
            overlay: true,
            caller_slots,
            storage_slots,
            fixed_slots,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.bindings.is_empty()
    }

    pub(super) fn as_slice(&self) -> &[ComputeInputBinding] {
        &self.bindings
    }

    pub(super) fn expected_caller_inputs(&self) -> usize {
        self.expected_caller_inputs
    }

    pub(super) fn caller_indices_valid(&self) -> bool {
        self.caller_indices_valid
    }

    pub(super) fn all_fixed_match(&self, inputs: &[TensorView<'_>]) -> bool {
        self.fixed_slots.iter().all(|&slot| {
            let ComputeInputBinding::Fixed(fixed) = &self.bindings[slot] else {
                return false;
            };
            inputs
                .get(slot)
                .is_some_and(|input| fixed.matches_caller(input))
        })
    }
}

/// Reusable empty `HostKernelContext` backing vectors parked between calls.
/// Always cleared before parking so no borrowed pointer outlives a Compute call.
#[derive(Default)]
pub(super) struct HostContextScratch {
    inputs: Vec<Option<HostOrtValue>>,
    outputs: Vec<HostOrtValue>,
}

// SAFETY: A parked `HostContextScratch` is always empty (both vectors are
// cleared in `HostKernelContext::into_scratch`), so it owns only raw heap
// capacity and no borrowed `HostOrtValue` pointers.
unsafe impl Send for HostContextScratch {}

pub(super) enum InputViews<'a> {
    Borrowed(&'a [TensorView<'a>]),
    Bound {
        callers: &'a [TensorView<'a>],
        bindings: &'a [ComputeInputBinding],
        storage_slots: Option<&'a [usize]>,
    },
}
impl<'a> InputViews<'a> {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Borrowed(inputs) => inputs.len(),
            Self::Bound { bindings, .. } => bindings.len(),
        }
    }
    pub(super) fn get(&self, index: usize) -> Option<TensorView<'a>> {
        match self {
            Self::Borrowed(inputs) => inputs.get(index).copied(),
            Self::Bound {
                callers, bindings, ..
            } => {
                let binding: &'a ComputeInputBinding = bindings.get(index)?;
                match binding {
                    ComputeInputBinding::Caller(index) => callers.get(*index).copied(),
                    ComputeInputBinding::Fixed(fixed) => Some(fixed.view()),
                }
            }
        }
    }
    pub(super) fn is_fixed(&self, index: usize) -> bool {
        matches!(
            self,
            Self::Bound { bindings, .. }
                if matches!(bindings.get(index), Some(ComputeInputBinding::Fixed(_)))
        )
    }
}

#[repr(C)]
pub(super) struct HostKernelContext<'a> {
    pub(super) native_code: Option<&'a Arc<super::code::NativeCodeImage>>,
    pub(super) resources: Option<&'a crate::resources::ExecutionResources>,
    // Both paths borrow original descriptors and cold bindings. Resolve one
    // thin view on demand without storing or copying a woven descriptor array.
    // Provenance remains a hint, never an owner or funding proof.
    pub(super) input_views: InputViews<'a>,
    inputs: Vec<Option<HostOrtValue>>,
    outputs: Vec<HostOrtValue>,
    requested_outputs: Option<Vec<bool>>,
    acquired_bound_outputs: Option<Vec<bool>>,
    caller_sized_tail_slots: Option<Vec<bool>>,
    scratch: Option<Mutex<HostScratch<'a>>>,
    pub(super) device_scratch: Option<std::cell::RefCell<super::device::DeviceScratch>>,
    pub(super) stream: Option<super::device::InvocationStream>,
}

pub(super) unsafe extern "C" fn bound_output_extent(
    context: *const ort::OrtKernelContext,
    slot: usize,
    axis: usize,
) -> i64 {
    // SAFETY: the callback is valid only during Compute on the current Native context.
    let Some(context) = (unsafe { context.cast::<HostKernelContext<'_>>().as_ref() }) else {
        return -1;
    };
    let Some(output) = context.outputs.get(slot) else {
        return -1;
    };
    if let Some(slots) = &context.caller_sized_tail_slots
        && !slots[slot]
    {
        return -1;
    }
    if context.acquired_bound_outputs.is_none()
        || !matches!(output.storage, HostOrtValueStorage::Borrowed { .. })
    {
        return -1;
    }
    output
        .tensor
        .dims
        .as_ref()
        .and_then(|dims| dims.get(axis))
        .copied()
        .unwrap_or(-1)
}

fn borrowed_output(output: &mut TensorMut<'_>) -> Result<HostOrtValue> {
    if !output.device.is_host_accessible() {
        return Err(EpError::KernelFailed(format!(
            "plugin fused-subgraph output is on non-host-accessible device {:?}; fix by selecting a host-accessible plugin device or adding copy-out support",
            output.device
        )));
    }
    if !nxrt_ir::is_contiguous(output.shape, output.strides) {
        return Err(EpError::KernelFailed(
            "plugin fused-subgraph output is strided; fix by allocating contiguous plugin outputs"
                .into(),
        ));
    }
    Ok(HostOrtValue {
        tensor: HostTensorTypeAndShapeInfo::concrete(output.dtype, output.shape)
            .map_err(EpError::KernelFailed)?,
        storage: HostOrtValueStorage::Borrowed {
            ptr: (output.data.0 as *mut u8)
                .wrapping_add(output.byte_offset)
                .cast(),
            len: output.byte_size(),
        },
    })
}

impl<'a> HostKernelContext<'a> {
    pub(super) fn device(
        inputs: Vec<Option<HostOrtValue>>,
        outputs: Vec<HostOrtValue>,
    ) -> HostKernelContext<'static> {
        HostKernelContext {
            input_views: InputViews::Borrowed(&[]),
            inputs,
            acquired_bound_outputs: Some(vec![false; outputs.len()]),
            outputs,
            requested_outputs: None,
            caller_sized_tail_slots: None,
            scratch: None,
            device_scratch: None,
            resources: None,
            native_code: None,
            stream: None,
        }
    }

    pub(super) fn device_inputs_mut(&mut self) -> &mut [Option<HostOrtValue>] {
        &mut self.inputs
    }

    pub(super) fn device_outputs_mut(&mut self) -> &mut [HostOrtValue] {
        &mut self.outputs
    }

    pub(super) fn reset_device_output_acquisition(&mut self) {
        self.acquired_bound_outputs
            .as_mut()
            .expect("device output tracking")
            .fill(false);
    }

    pub(super) fn acquired_device_outputs(&self) -> Result<&[HostOrtValue]> {
        if let Some(index) = self
            .acquired_bound_outputs
            .as_ref()
            .expect("device output tracking")
            .iter()
            .position(|&acquired| !acquired)
        {
            return Err(super::device::kernel_error(format!(
                "Compute did not acquire output {index}; use KernelContext_GetOutput for every Device output"
            )));
        }
        Ok(&self.outputs)
    }

    pub(super) fn take_device_outputs(self) -> Vec<HostOrtValue> {
        self.outputs
    }

    #[cfg(test)]
    pub(super) fn new(inputs: &'a [TensorView<'a>], outputs: &mut [TensorMut<'_>]) -> Result<Self> {
        Self::new_with_bindings(inputs, outputs, &[])
    }

    pub(super) fn new_with_compiled_bindings(
        inputs: &'a [TensorView<'a>],
        outputs: &mut [TensorMut<'_>],
        bindings: &'a CompiledInputBindings,
        scratch: HostContextScratch,
    ) -> Result<Self> {
        if bindings.is_empty() {
            return Self::build_with_views(
                InputViews::Borrowed(inputs),
                inputs,
                None,
                outputs,
                scratch,
            );
        }
        let expected = bindings.expected_caller_inputs();
        if inputs.len() != expected || !bindings.caller_indices_valid() {
            return Err(EpError::KernelFailed(format!(
                "plugin Compute expected {expected} positional caller inputs, got {}; preserve the compiled input boundary",
                inputs.len()
            )));
        }
        if bindings.overlay {
            if bindings.all_fixed_match(inputs) {
                return Self::build_with_views(
                    InputViews::Bound {
                        callers: inputs,
                        bindings: bindings.as_slice(),
                        storage_slots: Some(&bindings.storage_slots),
                    },
                    inputs,
                    Some(&bindings.caller_slots),
                    outputs,
                    scratch,
                );
            }
            return Self::build_with_views(
                InputViews::Borrowed(inputs),
                inputs,
                None,
                outputs,
                scratch,
            );
        }
        Self::build_with_views(
            InputViews::Bound {
                callers: inputs,
                bindings: bindings.as_slice(),
                storage_slots: None,
            },
            inputs,
            None,
            outputs,
            scratch,
        )
    }

    #[cfg(test)]
    pub(super) fn new_with_bindings(
        inputs: &'a [TensorView<'a>],
        outputs: &mut [TensorMut<'_>],
        bindings: &'a [ComputeInputBinding],
    ) -> Result<Self> {
        let input_views = if bindings.is_empty() {
            InputViews::Borrowed(inputs)
        } else {
            let expected = bindings
                .iter()
                .filter(|binding| matches!(binding, ComputeInputBinding::Caller(_)))
                .count();
            if inputs.len() != expected
                || bindings.iter().any(|binding| {
                    matches!(binding, ComputeInputBinding::Caller(index) if *index >= inputs.len())
                })
            {
                return Err(EpError::KernelFailed(format!(
                    "plugin Compute expected {expected} positional caller inputs, got {}; preserve the compiled input boundary",
                    inputs.len()
                )));
            }
            InputViews::Bound {
                callers: inputs,
                bindings,
                storage_slots: None,
            }
        };
        Self::build_with_views(
            input_views,
            inputs,
            None,
            outputs,
            HostContextScratch::default(),
        )
    }

    fn build_with_views(
        input_views: InputViews<'a>,
        inputs: &'a [TensorView<'a>],
        caller_slots: Option<&[usize]>,
        outputs: &mut [TensorMut<'_>],
        mut scratch: HostContextScratch,
    ) -> Result<Self> {
        let caller = |input: &TensorView<'a>| -> Result<Option<HostOrtValue>> {
            if input.is_absent() {
                return Ok(None);
            }
            if !input.device.is_host_accessible() {
                return Err(EpError::KernelFailed(format!(
                    "plugin fused-subgraph input is on non-host-accessible device {:?}; fix by inserting a host/device copy boundary before plugin dispatch",
                    input.device
                )));
            }
            if !nxrt_ir::is_contiguous(input.shape, input.strides) {
                return Err(EpError::KernelFailed(
                    "plugin fused-subgraph input is strided; fix by materializing it before plugin dispatch".into(),
                ));
            }
            let ptr = (input.data.0 as *mut u8)
                .wrapping_add(input.byte_offset)
                .cast::<c_void>();
            Ok(Some(HostOrtValue {
                tensor: HostTensorTypeAndShapeInfo::concrete(input.dtype, input.shape)
                    .map_err(EpError::KernelFailed)?,
                storage: HostOrtValueStorage::Borrowed {
                    ptr,
                    len: input.byte_size(),
                },
            }))
        };
        scratch.inputs.clear();
        if let Some(slots) = caller_slots {
            scratch.inputs.reserve(slots.len());
            for &slot in slots {
                scratch.inputs.push(caller(&inputs[slot])?);
            }
        } else {
            scratch.inputs.reserve(inputs.len());
            for input in inputs {
                scratch.inputs.push(caller(input)?);
            }
        }
        let caller_sized_tail_slots = outputs
            .iter()
            .any(|out| out.compact_kv_tail)
            .then(|| outputs.iter().map(|out| out.compact_kv_tail).collect());
        let acquired_bound_outputs = caller_sized_tail_slots
            .as_ref()
            .map(|_| vec![false; outputs.len()]);
        scratch.outputs.clear();
        scratch.outputs.reserve(outputs.len());
        for output in outputs.iter_mut() {
            scratch.outputs.push(borrowed_output(output)?);
        }
        Ok(Self {
            input_views,
            inputs: scratch.inputs,
            outputs: scratch.outputs,
            requested_outputs: None,
            acquired_bound_outputs,
            caller_sized_tail_slots,
            scratch: None,
            device_scratch: None,
            stream: None,
            resources: None,
            native_code: None,
        })
    }

    pub(super) fn into_scratch(mut self) -> HostContextScratch {
        self.inputs.clear();
        self.outputs.clear();
        HostContextScratch {
            inputs: std::mem::take(&mut self.inputs),
            outputs: std::mem::take(&mut self.outputs),
        }
    }

    pub(super) fn require_compact_kv_outputs_acquired(&self) -> Result<()> {
        if let Some(slots) = &self.caller_sized_tail_slots
            && let Some(slot) = slots
                .iter()
                .zip(self.acquired_bound_outputs.as_ref().unwrap())
                .position(|(&required, &acquired)| required && !acquired)
        {
            return Err(EpError::KernelFailed(format!(
                "plugin did not acquire certified compact KV output slot {slot}; discard speculative outputs and check the staged-tail Compute implementation"
            )));
        }
        Ok(())
    }

    pub(super) fn dynamic_with_compiled_bindings(
        inputs: &'a [TensorView<'a>],
        dtypes: &[DataType],
        requested: &[bool],
        bindings: &'a CompiledInputBindings,
    ) -> Result<Self> {
        if dtypes.len() != requested.len() {
            return Err(EpError::KernelFailed(format!(
                "plugin dynamic output count mismatch: {} declared, {} requested",
                dtypes.len(),
                requested.len()
            )));
        }
        let mut context = Self::new_with_compiled_bindings(
            inputs,
            &mut [],
            bindings,
            HostContextScratch::default(),
        )?;
        context.outputs = dtypes
            .iter()
            .map(|&dtype| HostOrtValue {
                tensor: HostTensorTypeAndShapeInfo {
                    dtype: dtype_to_ort(dtype),
                    dims: None,
                    symbols: Vec::new(),
                },
                storage: HostOrtValueStorage::Owned(Vec::new()),
            })
            .collect();
        context.requested_outputs = Some(requested.to_vec());
        Ok(context)
    }

    #[cfg(test)]
    pub(super) fn dynamic(
        inputs: &'a [TensorView<'a>],
        dtypes: &[DataType],
        requested: &[bool],
    ) -> Result<Self> {
        Self::dynamic_with_bindings(inputs, dtypes, requested, &[])
    }
    #[cfg(test)]
    pub(super) fn dynamic_with_bindings(
        inputs: &'a [TensorView<'a>],
        dtypes: &[DataType],
        requested: &[bool],
        bindings: &'a [ComputeInputBinding],
    ) -> Result<Self> {
        if dtypes.len() != requested.len() {
            return Err(EpError::KernelFailed(format!(
                "plugin dynamic output count mismatch: {} declared, {} requested",
                dtypes.len(),
                requested.len()
            )));
        }
        let mut context = Self::new_with_bindings(inputs, &mut [], bindings)?;
        context.outputs = dtypes
            .iter()
            .map(|&dtype| HostOrtValue {
                tensor: HostTensorTypeAndShapeInfo {
                    dtype: dtype_to_ort(dtype),
                    dims: None,
                    symbols: Vec::new(),
                },
                storage: HostOrtValueStorage::Owned(Vec::new()),
            })
            .collect();
        context.requested_outputs = Some(requested.to_vec());
        Ok(context)
    }

    pub(super) fn bind_dynamic_outputs(
        &mut self,
        bound: &mut [Option<TensorMut<'_>>],
    ) -> Result<()> {
        if bound.len() != self.outputs.len() {
            return Err(EpError::KernelFailed(
                "plugin bound output count mismatch".into(),
            ));
        }
        for (slot, output) in bound.iter_mut().enumerate() {
            if let Some(output) = output {
                let requested = self
                    .requested_outputs
                    .as_ref()
                    .is_some_and(|mask| mask[slot]);
                if !requested || self.outputs[slot].tensor.dtype != dtype_to_ort(output.dtype) {
                    return Err(EpError::KernelFailed(format!(
                        "invalid plugin bound output slot {slot}"
                    )));
                }
                self.outputs[slot] = borrowed_output(output)?;
            }
        }
        self.acquired_bound_outputs = Some(vec![false; bound.len()]);
        Ok(())
    }

    pub(super) fn into_dynamic_outputs(self) -> Result<Vec<Option<crate::KernelSizedOutput>>> {
        let requested = self.requested_outputs.ok_or_else(|| {
            EpError::KernelFailed("plugin context was not allocated for dynamic outputs".into())
        })?;
        let acquired = self.acquired_bound_outputs;
        self.outputs.into_iter().zip(requested).enumerate().map(|(index, (value, requested))| {
            if !requested { return Ok(None); }
            let dims = value.tensor.dims.ok_or_else(|| EpError::KernelFailed(format!("plugin did not allocate requested dynamic output {index}; call KernelContext_GetOutput during Compute")))?;
            let shape = dims.iter().map(|&dim| usize::try_from(dim).map_err(|_| EpError::KernelFailed(format!("plugin output {index} has invalid extent {dim}")))).collect::<Result<Vec<_>>>()?;
            let dtype = DataType::from_onnx(value.tensor.dtype as _).ok_or_else(|| EpError::KernelFailed(format!("plugin output {index} has unknown dtype {}", value.tensor.dtype)))?;
            let HostOrtValueStorage::Owned(bytes) = value.storage else {
                if acquired.as_ref().is_some_and(|mask| mask[index]) {
                    return Ok(None);
                }
                return Err(EpError::KernelFailed(format!("plugin did not acquire requested bound output {index}")));
            };
            Ok(Some(crate::KernelSizedOutput { shape, dtype, bytes: bytes.into() }))
        }).collect()
    }

    pub(super) fn prepare_scratch(
        &mut self,
        provider: &'a dyn crate::ExecutionProvider,
        peak: &'a AtomicUsize,
        borrowed: Option<crate::WorkspaceView>,
    ) {
        self.scratch = Some(Mutex::new(HostScratch::new(provider, peak, borrowed)));
    }

    pub(super) fn finish_scratch(&mut self, successful_compute: bool) -> Result<()> {
        let Some(scratch) = self.scratch.take() else {
            return Ok(());
        };
        let poisoned = scratch.is_poisoned();
        let mut scratch = scratch
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        scratch.finish(successful_compute && !poisoned)?;
        if poisoned {
            return Err(EpError::KernelFailed("plugin Host scratch lock was poisoned; loans were retired, but this execution plan must be recreated".into()));
        }
        Ok(())
    }

    fn input_value(&self, index: usize) -> Option<&HostOrtValue> {
        match &self.input_views {
            InputViews::Borrowed(_) => self.inputs.get(index)?.as_ref(),
            InputViews::Bound {
                bindings,
                storage_slots,
                ..
            } => match bindings.get(index)? {
                ComputeInputBinding::Caller(caller_index) => {
                    let storage_index = storage_slots.map_or(*caller_index, |slots| slots[index]);
                    self.inputs.get(storage_index)?.as_ref()
                }
                ComputeInputBinding::Fixed(fixed) => Some(&fixed.owner),
            },
        }
    }

    fn input_count(&self) -> usize {
        match &self.input_views {
            InputViews::Borrowed(_) => self.inputs.len(),
            InputViews::Bound { bindings, .. } => bindings.len(),
        }
    }

    pub(super) fn byte_size(&self) -> usize {
        (0..self.input_count())
            .filter_map(|index| self.input_value(index))
            .map(HostOrtValue::byte_len)
            .chain(self.outputs.iter().map(HostOrtValue::byte_len))
            .sum()
    }
}
