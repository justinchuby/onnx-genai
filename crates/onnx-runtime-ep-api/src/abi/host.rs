use std::collections::{HashMap, HashSet};

use super::memory_info::{self, host_cpu_memory_info};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::ptr;
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicUsize, Ordering},
};

use onnx_genai_ort_sys as ort;
use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, ValueId};

use super::SubgraphClaim;
use super::ffi_helpers::*;
use super::weights::host_ort_value_for_weight;
use crate::error::{EpError, Result};
use crate::provider::EpId;
use crate::tensor::{TensorMut, TensorView};

mod resident_append_fixture;
mod resident_prefix;
#[cfg(feature = "resident-kv-diagnostics")]
pub use resident_append_fixture::{audit_extract_resident_append, audit_resident_update_extents};
pub use resident_prefix::{PluginResidentKv, ResidentVisibility};
#[cfg(feature = "resident-kv-diagnostics")]
pub use resident_prefix::{DiagnosticResidentImage, DiagnosticResidentPair};

#[repr(C)]
pub(super) struct HostStatus {
    code: ort::OrtErrorCode,
    msg: CString,
}

#[repr(C)]
pub(super) struct HostTensorTypeAndShapeInfo {
    pub(super) dtype: ort::ONNXTensorElementDataType,
    pub(super) dims: Option<Vec<i64>>,
    symbols: Vec<CString>,
}

impl HostTensorTypeAndShapeInfo {
    pub(super) fn concrete(dtype: DataType, dims: &[usize]) -> std::result::Result<Self, String> {
        Ok(Self { dtype: dtype_to_ort(dtype), dims: Some(dims.iter().map(|&dim| i64::try_from(dim).map_err(|_| format!("tensor dimension {dim} exceeds ORT's i64 range; reduce the dimensions"))).collect::<std::result::Result<_, _>>()?), symbols: Vec::new() })
    }

    fn for_value(
        graph: &Graph,
        value: &onnx_runtime_ir::Value,
    ) -> std::result::Result<Self, String> {
        let shape = value.tensor_shape();
        let symbols = shape.map(|shape| shape.iter().map(|dim| {
            let name = match dim {
                Dim::Symbolic(id) => graph.symbol_constraints.get(id).and_then(|constraint| constraint.name.as_deref()).unwrap_or(""),
                Dim::Static(_) => "",
            };
            CString::new(name).map_err(|_| format!("value {:?} dimension symbol contains an embedded NUL; use native IR compilation for this symbol", value.id))
        }).collect::<std::result::Result<Vec<_>, _>>()).transpose()?.unwrap_or_default();
        let dims = shape.map(|shape| shape.iter().map(|dim| match dim {
            Dim::Static(dim) => i64::try_from(*dim).map_err(|_| format!("value {:?} dimension {dim} exceeds ORT's i64 range; reduce the shape", value.id)),
            Dim::Symbolic(_) => Ok(-1),
        }).collect::<std::result::Result<Vec<_>, _>>()).transpose()?;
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
    fn for_value(
        graph: &Graph,
        value: &onnx_runtime_ir::Value,
    ) -> std::result::Result<Self, String> {
        use onnx_runtime_ir::onnx::type_proto::Value as Type;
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
        bytes: onnx_runtime_ir::TensorBytes,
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
    Retained(onnx_runtime_ir::TensorBytes),
    Staging(super::device::HostStaging),
    Device(super::device::DeviceBuffer),
    Resident(std::rc::Rc<super::device::DeviceBuffer>),
}

impl HostOrtValue {
    pub(super) fn memory_info(&self) -> *const ort::OrtMemoryInfo {
        match &self.storage {
            HostOrtValueStorage::Device(buffer) => buffer.info,
            HostOrtValueStorage::Resident(buffer) => buffer.info,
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
            HostOrtValueStorage::Retained(_) | HostOrtValueStorage::Resident(_) => ptr::null_mut(),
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
                .downcast_ref::<onnx_runtime_memory_api::MemoryError>()
                .or_else(|| match error.downcast_ref::<EpError>() {
                    Some(EpError::Memory(memory)) => Some(memory),
                    _ => None,
                })
                .or_else(|| {
                    match error
                        .downcast_ref::<onnx_runtime_memory_governor::AllocationTransactionError>()
                    {
                        Some(onnx_runtime_memory_governor::AllocationTransactionError::Memory(
                            memory,
                        )) => Some(memory),
                        _ => None,
                    }
                });
            if let Some(memory) = memory {
                return matches!(
                    memory,
                    onnx_runtime_memory_api::MemoryError::TierExhausted { .. }
                        | onnx_runtime_memory_api::MemoryError::CapacityUnavailable { .. }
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
                    let role = onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: true };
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
                        onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: true },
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
    region: onnx_runtime_ir::ExternalMmapRegion,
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
        let required = onnx_runtime_ir::checked_expected_bytes(dtype, &shape).ok_or_else(|| EpError::KernelFailed("fixed plugin initializer logical byte count overflows; preserve an addressable tensor shape".into()))?;
        if required > region.len {
            return Err(EpError::KernelFailed("fixed plugin initializer logical bytes exceed its retained mapped extent; bind the complete original source storage".into()));
        }
        let strides = onnx_runtime_ir::compute_contiguous_strides(&shape)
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
            onnx_runtime_ir::DeviceId::cpu(),
        )
        .with_backing(crate::TensorBacking::ExternalMmap(self.region))
    }
}
pub(super) enum InputViews<'a> {
    Borrowed(&'a [TensorView<'a>]),
    Bound {
        callers: &'a [TensorView<'a>],
        bindings: &'a [ComputeInputBinding],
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
            Self::Bound { callers, bindings } => {
                let binding: &'a ComputeInputBinding = bindings.get(index)?;
                match binding {
                    ComputeInputBinding::Caller(index) => callers.get(*index).copied(),
                    ComputeInputBinding::Fixed(fixed) => Some(fixed.view()),
                }
            }
        }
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
    if !onnx_runtime_ir::is_contiguous(output.shape, output.strides) {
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
    #[cfg(any(test, feature = "resident-kv-diagnostics"))]
    pub(super) fn resource_only(
        resources: &'a crate::resources::ExecutionResources,
        code: &'a Arc<super::code::NativeCodeImage>,
    ) -> Self {
        Self {
            input_views: InputViews::Borrowed(&[]),
            inputs: Vec::new(),
            outputs: Vec::new(),
            requested_outputs: None,
            acquired_bound_outputs: None,
            scratch: None,
            resources: Some(resources),
            native_code: Some(code),
            stream: None,
            caller_sized_tail_slots: None,
        }
    }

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
            resources: None,
            native_code: None,
            stream: None,
        }
    }

    pub(super) fn device_inputs_mut(&mut self) -> &mut [Option<HostOrtValue>] {
        &mut self.inputs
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

    pub(super) fn new(inputs: &'a [TensorView<'a>], outputs: &mut [TensorMut<'_>]) -> Result<Self> {
        Self::new_with_bindings(inputs, outputs, &[])
    }
    pub(super) fn new_with_bindings(
        inputs: &'a [TensorView<'a>],
        outputs: &mut [TensorMut<'_>],
        bindings: &'a [ComputeInputBinding],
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
            if !onnx_runtime_ir::is_contiguous(input.shape, input.strides) {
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
        let input_views = if bindings.is_empty() {
            InputViews::Borrowed(inputs)
        } else {
            let expected = bindings
                .iter()
                .filter(|binding| matches!(binding, ComputeInputBinding::Caller(_)))
                .count();
            if inputs.len() != expected || bindings.iter().any(|binding| matches!(binding, ComputeInputBinding::Caller(index) if *index >= inputs.len())) {
                return Err(EpError::KernelFailed(format!("plugin Compute expected {expected} positional caller inputs, got {}; preserve the compiled input boundary", inputs.len())));
            }
            InputViews::Bound {
                callers: inputs,
                bindings,
            }
        };
        let inputs = inputs.iter().map(caller).collect::<Result<Vec<_>>>()?;
        let caller_sized_tail_slots = outputs
            .iter()
            .any(|out| out.compact_kv_tail)
            .then(|| outputs.iter().map(|out| out.compact_kv_tail).collect());
        let acquired_bound_outputs = caller_sized_tail_slots
            .as_ref()
            .map(|_| vec![false; outputs.len()]);
        let outputs = outputs
            .iter_mut()
            .map(borrowed_output)
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            input_views,
            inputs,
            outputs,
            requested_outputs: None,
            acquired_bound_outputs,
            caller_sized_tail_slots,
            scratch: None,
            stream: None,
            resources: None,
            native_code: None,
        })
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

    pub(super) fn dynamic(
        inputs: &'a [TensorView<'a>],
        dtypes: &[DataType],
        requested: &[bool],
    ) -> Result<Self> {
        Self::dynamic_with_bindings(inputs, dtypes, requested, &[])
    }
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
            let shape = dims.into_iter().map(|dim| usize::try_from(dim).map_err(|_| EpError::KernelFailed(format!("plugin output {index} has invalid extent {dim}")))).collect::<Result<Vec<_>>>()?;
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
            InputViews::Bound { bindings, .. } => match bindings.get(index)? {
                ComputeInputBinding::Caller(index) => self.inputs.get(*index)?.as_ref(),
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

#[repr(C)]
pub(super) struct HostValueInfo<'resolver> {
    id: ValueId,
    name: CString,
    type_info: HostTypeInfo,
    initializer: Option<LazyInitializer<'resolver>>,
    producer: Option<*const ort::OrtNode>,
    is_constant_initializer: bool,
}

struct LazyInitializer<'resolver> {
    weight: onnx_runtime_ir::WeightRef,
    resolver: Option<&'resolver dyn onnx_runtime_ir::graph_rewrite::InitializerResolver>,
    // Callbacks may request the same OrtValue repeatedly; keep its address stable.
    materialized: std::sync::OnceLock<std::result::Result<Option<Arc<HostInitializer>>, String>>,
}

impl HostValueInfo<'_> {
    fn initializer(&self) -> std::result::Result<Option<&Arc<HostInitializer>>, String> {
        let Some(source) = &self.initializer else {
            return Ok(None);
        };
        source
            .materialized
            .get_or_init(|| {
                host_ort_value_for_weight(&source.weight, source.resolver).map_err(|reason| {
                    format!(
                        "initializer {} ({:?}): {reason}",
                        self.name.to_string_lossy(),
                        self.id
                    )
                })
            })
            .as_ref()
            .map(Option::as_ref)
            .map_err(Clone::clone)
    }
}

#[repr(C)]
pub(super) struct HostOpAttr {
    name: CString,
    attr: Attribute,
}

pub(super) struct HostNodeComputeContext(pub(super) CString);

unsafe extern "C" fn host_node_compute_context_name(
    context: *const ort::OrtNodeComputeContext,
) -> *const c_char {
    if context.is_null() {
        return ptr::null();
    }
    // SAFETY: the context borrows a live HostNodeComputeContext during CreateState.
    unsafe { (*context.cast::<HostNodeComputeContext>()).0.as_ptr() }
}

#[repr(C)]
pub(super) struct HostNode<'resolver> {
    id: NodeId,
    pub(super) verified_function_specialization: Option<std::num::NonZeroU8>,
    pub(super) function_overload: CString,
    name: CString,
    op_type: CString,
    domain: CString,
    since_version: i32,
    inputs: Vec<*const ort::OrtValueInfo>,
    implicit_inputs: Vec<*const ort::OrtValueInfo>,
    outputs: Vec<*const ort::OrtValueInfo>,
    attrs: Vec<HostOpAttr>,
    subgraphs: Vec<(CString, Box<HostGraph<'resolver>>)>,
    /// Value infos this node's `inputs`/`outputs` point into.
    ///
    /// Held here rather than leaked. The boxes must outlive the pointers we
    /// hand the plugin, and tying them to the node does that exactly: they die
    /// when the node does, which is when the compiled plan is dropped. Leaking
    /// them was also correct in the narrow sense and grew without bound in a
    /// process that builds sessions repeatedly.
    #[allow(clippy::vec_box)]
    owned_values: Vec<Box<HostValueInfo<'resolver>>>,
}

#[repr(C)]
pub(super) struct HostGraph<'resolver> {
    pub(super) resource_domain: Option<crate::resources::ResourceDomain>,
    ir_version: i64,
    model_metadata: Arc<[onnx_runtime_ir::onnx::StringStringEntryProto]>,
    opsets: Vec<(CString, i64)>,
    parent: *const ort::OrtNode,
    values: HashMap<ValueId, Box<HostValueInfo<'resolver>>>,
    // Boxed nodes keep the `OrtNode` pointers handed to the plugin stable even
    // if the vector moves during construction.
    #[allow(clippy::vec_box)]
    nodes: Vec<Box<HostNode<'resolver>>>,
    node_index: HashMap<NodeId, usize>,
    inputs: Vec<*const ort::OrtValueInfo>,
    outputs: Vec<*const ort::OrtValueInfo>,
    initializers: Vec<*const ort::OrtValueInfo>,
}

#[derive(Default)]
#[repr(C)]
pub(super) struct HostSupportInfo {
    pub(super) fused_groups: Vec<Vec<NodeId>>,
    initializer_owned_groups: Vec<Vec<NodeId>>,
}

impl HostSupportInfo {
    pub(super) fn owns_initializers_for_complete_claim(&self) -> bool {
        self.fused_groups.len() == 1 && self.initializer_owned_groups == self.fused_groups
    }
    /// A native claim is atomic. Never compile an existing opaque runtime
    /// artifact into a new plugin plan; independent source claims stay eligible.
    pub(super) fn exclude_runtime_artifacts(&mut self, graph: &Graph) -> Result<()> {
        for (index, nodes) in self.fused_groups.iter().enumerate() {
            if let Some(&compiled) = nodes
                .iter()
                .find(|&&id| graph.node(id).has_runtime_artifact())
                && nodes
                    .iter()
                    .any(|&id| !graph.node(id).has_runtime_artifact())
            {
                let node = graph.node(compiled);
                return Err(EpError::KernelFailed(format!(
                    "GetCapability claim #{index} crosses already compiled runtime node #{} '{}' ({}::{}) and fresh source nodes; split fresh claims at the opaque runtime boundary instead of recompiling its artifact or silently falling back to CPU",
                    compiled.0, node.name, node.domain, node.op_type
                )));
            }
        }
        self.fused_groups.retain(|nodes| {
            nodes
                .iter()
                .all(|&id| !graph.node(id).has_runtime_artifact())
        });
        Ok(())
    }
    pub(super) fn into_claims(self, graph: &Graph, ep_id: EpId) -> Vec<SubgraphClaim> {
        let captures = graph.captured_inputs_by_node();
        let mut capture_users: HashMap<ValueId, Vec<NodeId>> = HashMap::new();
        for (&owner, values) in &captures {
            for &value in values {
                capture_users.entry(value).or_default().push(owner);
            }
        }
        self.fused_groups
            .into_iter()
            .map(|node_ids| {
                let node_set: HashSet<_> = node_ids.iter().copied().collect();
                let mut input_values = Vec::new();
                let mut output_values = Vec::new();
                for &node_id in &node_ids {
                    let node = graph.node(node_id);
                    for value_id in node
                        .input_values()
                        .chain(captures.get(&node_id).into_iter().flatten().copied())
                    {
                        let outside = graph
                            .value(value_id)
                            .producer
                            .is_none_or(|p| !node_set.contains(&p));
                        if outside && !input_values.contains(&value_id) {
                            input_values.push(value_id);
                        }
                    }
                    for value_id in node.output_values() {
                        let value = graph.value(value_id);
                        let leaves = value.is_graph_output
                            || value
                                .consumers
                                .nodes()
                                .iter()
                                .any(|n| !node_set.contains(n))
                            || capture_users.get(&value_id).is_some_and(|users| {
                                users.iter().any(|node| !node_set.contains(node))
                            });
                        if leaves && !output_values.contains(&value_id) {
                            output_values.push(value_id);
                        }
                    }
                }
                SubgraphClaim {
                    ep_id,
                    node_ids,
                    input_values,
                    output_values,
                    meta_def: None,
                }
            })
            .collect()
    }
}

/// Model metadata and lexical bindings inherited by one projected scope.
struct HostGraphScope<'a, 'resolver> {
    initializer_resolver:
        Option<&'resolver dyn onnx_runtime_ir::graph_rewrite::InitializerResolver>,
    resource_domain: Option<crate::resources::ResourceDomain>,
    opsets: &'a HashMap<String, u64>,
    values: &'a HashMap<String, *const ort::OrtValueInfo>,
    ir_version: Option<i64>,
    model_metadata: Arc<[onnx_runtime_ir::onnx::StringStringEntryProto]>,
}

// ORT reserves an empty value name for an absent optional input. Every live
// IR value needs a stable nonempty ABI identity, including compiler-created
// intermediates. Compute names from the whole source scope so GetCapability,
// each claim graph and the fused boundary see exactly the same identities.
fn projected_value_names<'a>(
    graph: &Graph,
    outer_names: impl Iterator<Item = &'a String>,
) -> std::result::Result<HashMap<ValueId, CString>, String> {
    let mut used = HashSet::new();
    let mut names = HashMap::new();
    for (id, value) in graph.values.iter() {
        if let Some(name) = value.name.as_ref().filter(|name| !name.is_empty()) {
            if !used.insert(name.clone()) {
                return Err(format!(
                    "cannot expose value {id:?}: duplicate value name {name:?}; give distinct values unique names in this graph scope"
                ));
            }
            names.insert(
                id,
                CString::new(name.as_str())
                    .map_err(|_| format!("value {id:?} name contains an interior NUL byte"))?,
            );
        }
    }
    used.extend(outer_names.cloned());
    for (id, _) in graph.values.iter() {
        if names.contains_key(&id) {
            continue;
        }
        let mut name = format!("__nxrt_value_{}", id.0);
        while used.contains(&name) {
            name.push('_');
        }
        used.insert(name.clone());
        names.insert(
            id,
            CString::new(name).expect("generated value identity contains no NUL"),
        );
    }
    Ok(names)
}

impl<'resolver> HostGraph<'resolver> {
    /// Byte and OrtValue owners outlive every compiled state/info callback.
    /// Payloads were restricted to this projection's actual closed dependencies.
    pub(super) fn fixed_compute_input(&self, value: ValueId) -> Result<Option<HostFixedInput>> {
        let Some(value) = self.values.get(&value) else {
            return Ok(None);
        };
        value
            .initializer()
            .map_err(EpError::KernelFailed)?
            .cloned()
            .map(HostFixedInput::from_owner)
            .transpose()
            .map(Option::flatten)
    }
    pub(super) fn bind_complete_claim(
        &mut self,
        graph: &Graph,
        claim: &mut SubgraphClaim,
    ) -> Result<(SubgraphClaim, Vec<ComputeInputBinding>)> {
        let mut compiled = claim.clone();
        let mut bindings = Vec::new();
        let mut caller = 0;
        let mut inputs = Vec::new();
        for &value in &claim.input_values {
            if graph.is_constant_initializer(value) {
                if let Some(fixed) = self.fixed_compute_input(value)? {
                    inputs.push(value);
                    bindings.push(ComputeInputBinding::Fixed(fixed));
                }
            } else {
                inputs.push(value);
                bindings.push(ComputeInputBinding::Caller(caller));
                caller += 1;
            }
        }
        compiled.input_values = inputs;
        self.inputs = compiled
            .input_values
            .iter()
            .map(|id| value_ptr(&self.values[id]))
            .collect();
        claim
            .input_values
            .retain(|value| !graph.is_constant_initializer(*value));
        if !bindings
            .iter()
            .any(|binding| matches!(binding, ComputeInputBinding::Fixed(_)))
        {
            bindings.clear();
        }
        Ok((compiled, bindings))
    }

    pub(super) fn retain_initializer_owners(&self, out: &mut Vec<Arc<HostInitializer>>) {
        out.extend(self.values.values().filter_map(|value| {
            value
                .initializer
                .as_ref()?
                .materialized
                .get()?
                .as_ref()
                .ok()?
                .clone()
        }));
        for node in &self.nodes {
            for (_, child) in &node.subgraphs {
                child.retain_initializer_owners(out);
            }
        }
    }

    pub(super) fn new(
        graph: &Graph,
        resource_domain: Option<crate::resources::ResourceDomain>,
        initializer_resolver: Option<
            &'resolver dyn onnx_runtime_ir::graph_rewrite::InitializerResolver,
        >,
    ) -> std::result::Result<Self, String> {
        let order = graph.topological_order().map_err(|err| {
            format!("cannot expose graph to plugin because topological ordering failed: {err}")
        })?;
        Self::new_with_order(
            graph,
            order,
            graph.inputs.clone(),
            graph.outputs.clone(),
            0,
            HostGraphScope {
                initializer_resolver,
                opsets: &HashMap::new(),
                values: &HashMap::new(),
                ir_version: None,
                model_metadata: graph.model_metadata_props.clone(),
                resource_domain,
            },
        )
    }

    pub(super) fn new_for_claim(
        graph: &Graph,
        claim: &SubgraphClaim,
        resource_domain: Option<crate::resources::ResourceDomain>,
        initializer_resolver: Option<
            &'resolver dyn onnx_runtime_ir::graph_rewrite::InitializerResolver,
        >,
    ) -> std::result::Result<Self, String> {
        let selected: HashSet<NodeId> = claim.node_ids.iter().copied().collect();
        let order = graph
            .topological_order()
            .map_err(|err| {
                format!("cannot expose claimed subgraph to plugin because topological ordering failed: {err}")
            })?
            .into_iter()
            .filter(|node| selected.contains(node))
            .collect::<Vec<_>>();
        Self::new_with_order(
            graph,
            order,
            claim.input_values.clone(),
            claim.output_values.clone(),
            0,
            HostGraphScope {
                initializer_resolver,
                opsets: &HashMap::new(),
                values: &HashMap::new(),
                ir_version: None,
                model_metadata: graph.model_metadata_props.clone(),
                resource_domain,
            },
        )
    }

    fn new_with_order(
        graph: &Graph,
        order: Vec<NodeId>,
        graph_inputs: Vec<ValueId>,
        graph_outputs: Vec<ValueId>,
        depth: usize,
        inherited: HostGraphScope<'_, 'resolver>,
    ) -> std::result::Result<Self, String> {
        if depth > super::MAX_GRAPH_NESTING {
            return Err(format!(
                "ORT graph nesting depth {depth} exceeds the supported projection limit {}; reduce nested graph depth",
                super::MAX_GRAPH_NESTING
            ));
        }
        let ir_version = graph.ir_version.or(inherited.ir_version);
        let mut scope_opsets = inherited.opsets.clone();
        scope_opsets.extend(graph.opset_imports.clone());
        let names = projected_value_names(graph, inherited.values.keys())?;
        // A claim exposes only its closed initializer dependencies. Keep the
        // complete topology for capability discovery without retaining unrelated
        // file sources in the eventual compiled runtime.
        let captures = graph.captured_inputs_by_node();
        let mut required: HashSet<ValueId> =
            graph_inputs.iter().chain(&graph_outputs).copied().collect();
        for &id in &order {
            let node = graph.node(id);
            required.extend(node.inputs.iter().flatten().copied());
            required.extend(node.outputs.iter().flatten().copied());
            if let Some(values) = captures.get(&id) {
                required.extend(values.iter().copied());
            }
        }
        let mut values: HashMap<ValueId, Box<HostValueInfo>> = HashMap::new();
        for (value_id, value) in graph.values.iter() {
            let initializer = graph
                .initializers
                .get(&value_id)
                .filter(|_| required.contains(&value_id))
                .map(|weight| LazyInitializer {
                    weight: weight.clone(),
                    resolver: inherited.initializer_resolver,
                    materialized: std::sync::OnceLock::new(),
                });
            values.insert(
                value_id,
                Box::new(HostValueInfo {
                    id: value_id,
                    name: names[&value_id].clone(),
                    type_info: HostTypeInfo::for_value(graph, value)?,
                    initializer,
                    producer: None,
                    is_constant_initializer: graph.is_constant_initializer(value_id),
                }),
            );
        }

        let mut lexical_values = inherited.values.clone();
        for (id, value) in graph.values.iter() {
            if let Some(name) = value.name.as_ref().filter(|name| !name.is_empty())
                && (value.producer.is_some()
                    || graph.inputs.contains(&id)
                    || graph.is_initializer(id)
                    || !lexical_values.contains_key(name))
            {
                lexical_values.insert(name.clone(), value_ptr(&values[&id]));
            }
        }
        let mut nodes = Vec::with_capacity(order.len());
        let mut node_index = HashMap::new();
        for node_id in order {
            let node = graph.node(node_id);
            let mut host_node = Box::new(HostNode {
                id: node_id,
                verified_function_specialization: node.verified_function_specialization(),
                function_overload: cstring_lossless(&node.overload, "function overload", node_id)?,
                name: cstring_lossless(&node.name, "node name", node_id)?,
                op_type: cstring_lossless(&node.op_type, "node op_type", node_id)?,
                domain: cstring_lossless(&node.domain, "node domain", node_id)?,
                since_version: {
                    let version = since_version(graph, node);
                    if version > 0 { version } else {
                        scope_opsets.get(&node.domain)
                            .and_then(|version| i32::try_from(*version).ok()).unwrap_or(0)
                    }
                },
                inputs: node
                    .inputs
                    .iter()
                    .map(|slot| {
                        slot.and_then(|v| {
                            graph.value(v).name.as_ref().filter(|name| !name.is_empty()).and_then(|name| lexical_values.get(name).copied())
                                .or_else(|| values.get(&v).map(|value| value_ptr(value)))
                        }).unwrap_or(ptr::null())
                    })
                    .collect(),
                implicit_inputs: {
                    let mut names = std::collections::BTreeSet::new();
                    for ((owner, _), body) in &graph.subgraphs {
                        if *owner == node_id { names.extend(body.required_outer_names()); }
                    }
                    names.into_iter().map(|name| lexical_values.get(&name).copied().ok_or_else(|| format!("node {node_id:?} subgraph captures '{name}' but no enclosing graph defines it; bind that value in the lexical scope")))
                        .collect::<std::result::Result<Vec<_>, String>>()?
                },
                outputs: node
                    .outputs
                    .iter()
                    .map(|slot| {
                        slot.and_then(|v| values.get(&v))
                            .map(|value| value_ptr(value))
                            .unwrap_or(ptr::null())
                    })
                    .collect(),
                attrs: node
                    .attributes
                    .iter()
                    .map(|(name, attr)| {
                        Ok(HostOpAttr {
                            name: CString::new(name.as_str()).map_err(|_| {
                                format!(
                                    "attribute {name:?} on node {node_id:?} contains an interior NUL byte"
                                )
                            })?,
                            // Graph payloads are projected through Node_GetSubgraphs,
                            // not cloned recursively into a second ABI-owned tree.
                            attr: match attr {
                                Attribute::Graph(_) => Attribute::Graph(Box::default()),
                                Attribute::Graphs(_) => return Err(format!(
                                    "node {node_id:?} GRAPH-list attribute '{name}' cannot be represented losslessly by ORT's graph-name API; use native graph compilation"
                                )),
                                _ => attr.clone(),
                            },
                        })
                    })
                    .collect::<std::result::Result<Vec<_>, String>>()?,
                // Empty: these point into `HostGraph::values`, which outlives the
                // node, so the node owns nothing of its own here.
                owned_values: Vec::new(),
                subgraphs: Vec::new(),
            });
            let node_ptr = (&*host_node as *const HostNode).cast::<ort::OrtNode>();
            let mut nested = graph
                .subgraphs
                .iter()
                .filter(|((owner, _), _)| *owner == node_id)
                .collect::<Vec<_>>();
            nested.sort_by(|((_, lhs), _), ((_, rhs), _)| {
                (&lhs.name, lhs.index).cmp(&(&rhs.name, rhs.index))
            });
            for ((_, attribute), body) in nested {
                if attribute.index.is_some() {
                    return Err(format!(
                        "node {node_id:?} graph-list attribute {attribute} cannot be represented \
                         losslessly by the ORT Node_GetSubgraphs attribute-name contract; use \
                         native graph compilation for GRAPH-list patterns"
                    ));
                }
                let body_order = body.topological_order().map_err(|reason| {
                    format!("node {node_id:?} subgraph {attribute} topological ordering: {reason}")
                })?;
                let mut child = Box::new(
                    Self::new_with_order(
                        body,
                        body_order,
                        body.inputs.clone(),
                        body.outputs.clone(),
                        depth + 1,
                        HostGraphScope {
                            initializer_resolver: inherited.initializer_resolver,
                            opsets: &scope_opsets,
                            values: &lexical_values,
                            ir_version,
                            model_metadata: inherited.model_metadata.clone(),
                            resource_domain: inherited.resource_domain.clone(),
                        },
                    )
                    .map_err(|reason| format!("node {node_id:?} subgraph {attribute}: {reason}"))?,
                );
                child.parent = node_ptr;
                host_node.subgraphs.push((
                    cstring_lossless(&attribute.name, "graph attribute name", node_id)?,
                    child,
                ));
            }

            for output in node.output_values() {
                if let Some(value) = values.get_mut(&output) {
                    value.producer = Some(node_ptr);
                }
            }
            node_index.insert(node_id, nodes.len());
            nodes.push(host_node);
        }

        let inputs = graph_inputs
            .iter()
            .filter_map(|v| values.get(v).map(|value| value_ptr(value)))
            .collect();
        let outputs = graph_outputs
            .iter()
            .filter_map(|v| values.get(v).map(|value| value_ptr(value)))
            .collect();
        let initializers = graph
            .initializers
            .keys()
            .filter(|v| required.contains(v))
            .filter_map(|v| values.get(v).map(|value| value_ptr(value)))
            .collect();
        let mut opsets = scope_opsets
            .iter()
            .map(|(domain, version)| {
                Ok((
                    CString::new(domain.as_str())
                        .map_err(|_| format!("opset domain {domain:?} contains NUL"))?,
                    i64::try_from(*version)
                        .map_err(|_| format!("opset version {version} exceeds i64"))?,
                ))
            })
            .collect::<std::result::Result<Vec<_>, String>>()?;
        opsets.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        Ok(Self {
            ir_version: ir_version.unwrap_or(0),
            model_metadata: inherited.model_metadata,
            resource_domain: inherited.resource_domain,
            opsets,
            parent: ptr::null(),
            values,
            nodes,
            node_index,
            inputs,
            outputs,
            initializers,
        })
    }

    pub(super) fn as_ort_graph(&self) -> *const ort::OrtGraph {
        (self as *const HostGraph).cast::<ort::OrtGraph>()
    }
}

impl HostNode<'_> {
    pub(super) fn fused(
        graph: &Graph,
        claim: &SubgraphClaim,
        index: usize,
    ) -> std::result::Result<Box<Self>, String> {
        let value_ptrs = claim
            .input_values
            .iter()
            .map(|value| {
                graph
                    .try_value(*value)
                    .ok_or_else(|| format!("fused plugin input value {value:?} is not live"))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let output_value_ptrs = claim
            .output_values
            .iter()
            .map(|value| {
                graph
                    .try_value(*value)
                    .ok_or_else(|| format!("fused plugin output value {value:?} is not live"))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let names = projected_value_names(graph, std::iter::empty())?;
        let mut inputs = Vec::with_capacity(value_ptrs.len());
        let mut outputs = Vec::with_capacity(output_value_ptrs.len());
        let mut owned_values = Vec::new();
        for value in value_ptrs.into_iter().chain(output_value_ptrs) {
            owned_values.push(Box::new(HostValueInfo {
                id: value.id,
                name: names[&value.id].clone(),
                type_info: HostTypeInfo::for_value(graph, value)?,
                initializer: None,
                producer: None,
                is_constant_initializer: false,
            }));
        }
        for value in owned_values.iter().take(claim.input_values.len()) {
            inputs.push(value_ptr(value));
        }
        for value in owned_values.iter().skip(claim.input_values.len()) {
            outputs.push(value_ptr(value));
        }
        // `owned_values` moves into the node below, so the pointers just taken
        // stay valid for exactly as long as the node that holds them.
        let mut node = Box::new(Self {
            id: NodeId(index as u32),
            verified_function_specialization: None,
            function_overload: CString::default(),
            name: CString::new(format!("native_plugin_fused_{index}")).unwrap(),
            op_type: c"NativePluginFused".to_owned(),
            // Our own domain: this operator is invented here and Microsoft
            // never specified it. Matches `onnx_runtime_ir::RUNTIME_DOMAIN`,
            // spelled literally because a C string is needed here.
            domain: c"pkg.nxrt._private".to_owned(),
            since_version: 1,
            inputs,
            outputs,
            implicit_inputs: Vec::new(),
            attrs: Vec::new(),
            subgraphs: Vec::new(),
            owned_values,
        });
        node.attrs.push(HostOpAttr {
            name: c"native_plugin_fusion_id".to_owned(),
            attr: Attribute::Int(index as i64),
        });
        Ok(node)
    }

    pub(super) fn compute_context(&self) -> HostNodeComputeContext {
        HostNodeComputeContext(self.name.clone())
    }
}

pub(super) fn dtype_to_ort(dtype: DataType) -> ort::ONNXTensorElementDataType {
    dtype.to_onnx() as ort::ONNXTensorElementDataType
}

pub(super) fn since_version(graph: &Graph, node: &Node) -> i32 {
    // Through the IR's resolver, so a plugin is told the same version shape
    // inference and dispatch use. These previously disagreed: this function
    // converted to `i32` and the executor to `u64`, so a version between the
    // two ranges was honoured by one and ignored by the other.
    graph
        .effective_opset(node)
        .and_then(|version| i32::try_from(version).ok())
        .unwrap_or(0)
}

pub(super) fn ort_api_base() -> *const ort::OrtApiBase {
    static API_BASE: OnceLock<ort::OrtApiBase> = OnceLock::new();
    API_BASE.get_or_init(|| ort::OrtApiBase {
        GetApi: Some(host_get_api),
        GetVersionString: Some(host_get_version_string),
    })
}

extern "C" fn host_get_version_string() -> *const c_char {
    c"native-ort-plugin-host".as_ptr()
}

unsafe extern "C" fn host_get_api(version: u32) -> *const ort::OrtApi {
    if version > ort::ORT_API_VERSION {
        return ptr::null();
    }
    ort_api()
}

pub(super) fn ort_api() -> *const ort::OrtApi {
    static API: OnceLock<ort::OrtApi> = OnceLock::new();
    API.get_or_init(|| ort::OrtApi {
        CreateStatus: Some(host_create_status),
        GetErrorCode: Some(host_get_error_code),
        GetErrorMessage: Some(host_get_error_message),
        ReleaseStatus: Some(host_release_status),
        GetEpApi: Some(host_get_ep_api),
        HasSessionConfigEntry: Some(super::session_options::has_entry),
        GetSessionConfigEntry: Some(super::session_options::get_entry),
        GetExecutionProviderApi: Some(super::resources::get_api),
        GetOnnxTypeFromTypeInfo: Some(host_get_onnx_type_from_type_info),
        CastTypeInfoToTensorInfo: Some(host_cast_type_info_to_tensor_info),
        GetTensorElementType: Some(host_get_tensor_element_type),
        GetDimensionsCount: Some(host_get_dimensions_count),
        GetDimensions: Some(host_get_dimensions),
        GetSymbolicDimensions: Some(host_get_symbolic_dimensions),
        TensorTypeAndShape_HasShape: Some(host_has_shape),
        GetTensorShapeElementCount: Some(host_get_tensor_shape_element_count),
        GetTensorTypeAndShape: Some(host_get_tensor_type_and_shape),
        ReleaseTensorTypeAndShapeInfo: Some(host_release_tensor_type_and_shape_info),
        GetTensorData: Some(host_get_tensor_data),
        GetTensorSizeInBytes: Some(host_get_tensor_size_in_bytes),
        GetTensorMemoryInfo: Some(host_get_tensor_memory_info),
        CreateMemoryInfo_V2: Some(memory_info::create),
        ReleaseMemoryInfo: Some(memory_info::release),
        CompareMemoryInfo: Some(memory_info::compare),
        MemoryInfoGetDeviceMemType: Some(memory_info::info_memory_type),
        MemoryInfoGetVendorId: Some(memory_info::info_vendor),
        MemoryInfoGetDeviceType: Some(memory_info::info_kind),
        MemoryInfoGetName: Some(memory_info::info_name),
        MemoryInfoGetId: Some(memory_info::info_id),
        GetStringTensorDataLength: Some(host_string_tensor_data_length),
        GetStringTensorContent: Some(host_string_tensor_content),
        ReleaseValue: Some(host_release_value),
        OpAttr_GetTensorAttributeAsOrtValue: Some(host_tensor_attribute),
        GetTensorMutableData: Some(host_get_tensor_mutable_data),
        GetValueInfoName: Some(host_get_value_info_name),
        GetValueInfoTypeInfo: Some(host_get_value_info_type_info),
        ValueInfo_GetInitializerValue: Some(host_value_info_get_initializer_value),
        ValueInfo_IsConstantInitializer: Some(host_value_info_is_constant_initializer),
        ValueInfo_GetValueProducer: Some(host_value_info_get_value_producer),
        Graph_GetOnnxIRVersion: Some(host_graph_ir_version),
        Graph_GetModelMetadata: Some(host_graph_model_metadata),
        ReleaseModelMetadata: Some(host_release_model_metadata),
        GetAllocatorWithDefaultOptions: Some(host_default_allocator),
        ModelMetadataLookupCustomMetadataMap: Some(host_model_metadata_lookup),
        Graph_GetNumOperatorSets: Some(host_graph_num_opsets),
        Graph_GetOperatorSets: Some(host_graph_opsets),
        Graph_GetNumInputs: Some(host_graph_get_num_inputs),
        Graph_GetInputs: Some(host_graph_get_inputs),
        Graph_GetNumOutputs: Some(host_graph_get_num_outputs),
        Graph_GetOutputs: Some(host_graph_get_outputs),
        Graph_GetNumInitializers: Some(host_graph_get_num_initializers),
        Graph_GetInitializers: Some(host_graph_get_initializers),
        Graph_GetNumNodes: Some(host_graph_get_num_nodes),
        Graph_GetNodes: Some(host_graph_get_nodes),
        Graph_GetParentNode: Some(host_graph_get_parent_node),
        Node_GetId: Some(host_node_get_id),
        Node_GetName: Some(host_node_get_name),
        Node_GetOperatorType: Some(host_node_get_operator_type),
        Node_GetDomain: Some(host_node_get_domain),
        Node_GetSinceVersion: Some(host_node_get_since_version),
        Node_GetNumInputs: Some(host_node_get_num_inputs),
        Node_GetInputs: Some(host_node_get_inputs),
        Node_GetNumImplicitInputs: Some(host_node_get_num_implicit_inputs),
        Node_GetImplicitInputs: Some(host_node_get_implicit_inputs),
        Node_GetNumOutputs: Some(host_node_get_num_outputs),
        Node_GetOutputs: Some(host_node_get_outputs),
        Node_GetNumAttributes: Some(host_node_get_num_attributes),
        Node_GetAttributes: Some(host_node_get_attributes),
        Node_GetAttributeByName: Some(host_node_get_attribute_by_name),
        OpAttr_GetType: Some(host_op_attr_get_type),
        OpAttr_GetName: Some(host_op_attr_get_name),
        ReadOpAttr: Some(host_read_op_attr),
        Node_GetNumSubgraphs: Some(host_node_get_num_subgraphs),
        Node_GetSubgraphs: Some(host_node_get_subgraphs),
        KernelContext_GetInput: Some(host_kernel_context_get_input),
        KernelContext_GetScratchBuffer: Some(host_kernel_context_get_scratch_buffer),
        KernelContext_GetOutput: Some(host_kernel_context_get_output),
        KernelContext_GetInputCount: Some(host_kernel_context_input_count),
        KernelContext_GetOutputCount: Some(host_kernel_context_output_count),
        KernelContext_GetGPUComputeStream: Some(host_kernel_context_gpu_stream),
        KernelContext_GetSyncStream: Some(host_kernel_context_sync_stream),
        SyncStream_GetHandle: Some(host_sync_stream_handle),
        HardwareDevice_Type: Some(super::device::hardware_type),
        HardwareDevice_VendorId: Some(super::device::hardware_vendor),
        HardwareDevice_DeviceId: Some(super::device::hardware_id),
        ..Default::default()
    })
}

fn ort_ep_api() -> *const ort::OrtEpApi {
    static EP_API: OnceLock<ort::OrtEpApi> = OnceLock::new();
    EP_API.get_or_init(|| ort::OrtEpApi {
        CreateEpDevice: Some(super::device::create_ep_device),
        ReleaseEpDevice: Some(super::device::release_ep_device),
        CreateHardwareDevice: Some(super::device::create_hardware_device),
        ReleaseHardwareDevice: Some(super::device::release_hardware_device),
        EpDevice_AddAllocatorInfo: Some(super::device::add_allocator_info),
        NodeComputeContext_NodeName: Some(host_node_compute_context_name),
        EpGraphSupportInfo_AddNodesToFuse: Some(host_ep_graph_support_info_add_nodes_to_fuse),
        MemoryInfo_GetMemoryDevice: Some(memory_info::device_from_info),
        Value_GetMemoryDevice: Some(host_value_get_memory_device),
        MemoryDevice_AreEqual: Some(memory_info::devices_equal),
        MemoryDevice_GetDeviceType: Some(memory_info::kind),
        MemoryDevice_GetMemoryType: Some(memory_info::memory_type),
        MemoryDevice_GetVendorId: Some(memory_info::vendor),
        MemoryDevice_GetDeviceId: Some(memory_info::device_id),
        ..Default::default()
    })
}

// ORT's default allocator here serves small ABI metadata strings only.
// Inference scratch continues through the configured, funded HostScratch seam.
// A size header avoids an unbounded pointer registry and keeps Alloc/Free paired.
const ABI_ALLOC_ALIGNMENT: usize = 16;
const ABI_ALLOC_HEADER: usize = 16;
unsafe extern "C" fn metadata_alloc(_: *mut ort::OrtAllocator, bytes: usize) -> *mut c_void {
    let Some(size) = bytes.max(1).checked_add(ABI_ALLOC_HEADER) else {
        return ptr::null_mut();
    };
    let Ok(layout) = std::alloc::Layout::from_size_align(size, ABI_ALLOC_ALIGNMENT) else {
        return ptr::null_mut();
    };
    // SAFETY: nonzero, addressable layout; the header and payload fit this allocation.
    unsafe {
        let memory = std::alloc::alloc(layout);
        if memory.is_null() {
            return ptr::null_mut();
        }
        memory.cast::<usize>().write(size);
        memory.add(ABI_ALLOC_HEADER).cast()
    }
}
unsafe extern "C" fn metadata_free(_: *mut ort::OrtAllocator, memory: *mut c_void) {
    if memory.is_null() {
        return;
    }
    // SAFETY: the allocator ABI requires a live pointer from metadata_alloc.
    unsafe {
        let base = memory.cast::<u8>().sub(ABI_ALLOC_HEADER);
        let size = base.cast::<usize>().read();
        let layout = std::alloc::Layout::from_size_align_unchecked(size, ABI_ALLOC_ALIGNMENT);
        std::alloc::dealloc(base, layout);
    }
}
unsafe extern "C" fn metadata_allocator_info(
    _: *const ort::OrtAllocator,
) -> *const ort::OrtMemoryInfo {
    host_cpu_memory_info()
}
unsafe extern "C" fn host_default_allocator(out: *mut *mut ort::OrtAllocator) -> ort::OrtStatusPtr {
    if out.is_null() {
        return status_error(
            "GetAllocatorWithDefaultOptions: null output; supply allocator output storage",
        );
    }
    static ALLOCATOR: OnceLock<ort::OrtAllocator> = OnceLock::new();
    let allocator = ALLOCATOR.get_or_init(|| ort::OrtAllocator {
        version: ort::ORT_API_VERSION,
        Alloc: Some(metadata_alloc),
        Free: Some(metadata_free),
        Info: Some(metadata_allocator_info),
        Reserve: Some(metadata_alloc),
        ..Default::default()
    });
    // SAFETY: static callback table remains live; plugins must not mutate it.
    unsafe { *out = (allocator as *const ort::OrtAllocator).cast_mut() };
    ptr::null_mut()
}
struct HostModelMetadata(Arc<[onnx_runtime_ir::onnx::StringStringEntryProto]>);
unsafe extern "C" fn host_graph_model_metadata(
    graph: *const ort::OrtGraph,
    out: *mut *mut ort::OrtModelMetadata,
) -> ort::OrtStatusPtr {
    if graph.is_null() || out.is_null() {
        return status_error(
            "Graph_GetModelMetadata: null graph/output; supply a live graph and metadata output",
        );
    }
    // SAFETY: graph belongs to this Host projection; the Arc makes the returned
    // metadata independent of graph teardown, as required by the release ABI.
    unsafe {
        *out = Box::into_raw(Box::new(HostModelMetadata(
            graph_from_ptr(graph).model_metadata.clone(),
        )))
        .cast()
    };
    ptr::null_mut()
}
unsafe extern "C" fn host_release_model_metadata(metadata: *mut ort::OrtModelMetadata) {
    if !metadata.is_null() {
        // SAFETY: paired with this host's Graph_GetModelMetadata allocation.
        unsafe { drop(Box::from_raw(metadata.cast::<HostModelMetadata>())) };
    }
}
unsafe extern "C" fn host_model_metadata_lookup(
    metadata: *const ort::OrtModelMetadata,
    allocator: *mut ort::OrtAllocator,
    key: *const c_char,
    out: *mut *mut c_char,
) -> ort::OrtStatusPtr {
    if metadata.is_null() || allocator.is_null() || key.is_null() || out.is_null() {
        return status_error(
            "ModelMetadataLookupCustomMetadataMap: null metadata, allocator, key or output; supply live ABI handles",
        );
    }
    // SAFETY: all handles are borrowed for this call; the caller owns the output
    // using the allocator it supplied. Missing keys are represented by null.
    unsafe {
        *out = ptr::null_mut();
        let key = CStr::from_ptr(key).to_bytes();
        let properties = &(*metadata.cast::<HostModelMetadata>()).0;
        let mut matches = properties
            .iter()
            .filter(|entry| entry.key.as_bytes() == key);
        let Some(property) = matches.next() else {
            return ptr::null_mut();
        };
        if matches.next().is_some() {
            return status_error(
                "ModelMetadataLookupCustomMetadataMap: duplicate custom metadata key; provide unique model metadata keys",
            );
        }
        let value = match CString::new(property.value.as_str()) {
            Ok(value) => value,
            Err(_) => {
                return status_error(
                    "ModelMetadataLookupCustomMetadataMap: custom metadata value contains NUL and cannot be returned as a C string; use a NUL-free value",
                );
            }
        };
        let Some(allocate) = (*allocator).Alloc else {
            return status_error(
                "ModelMetadataLookupCustomMetadataMap: allocator has no Alloc callback; supply a valid allocator",
            );
        };
        let destination = allocate(allocator, value.as_bytes_with_nul().len()).cast::<c_char>();
        if destination.is_null() {
            return status_error(
                "ModelMetadataLookupCustomMetadataMap: allocator declined metadata string storage; free memory or provide a working allocator",
            );
        }
        ptr::copy_nonoverlapping(value.as_ptr(), destination, value.as_bytes_with_nul().len());
        *out = destination;
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_get_ep_api() -> *const ort::OrtEpApi {
    ort_ep_api()
}

unsafe extern "C" fn host_create_status(
    code: ort::OrtErrorCode,
    msg: *const c_char,
) -> *mut ort::OrtStatus {
    let msg = if msg.is_null() {
        c"native ORT plugin host error".to_owned()
    } else {
        // SAFETY: ORT ABI requires status messages to be null-terminated strings.
        unsafe { CStr::from_ptr(msg).to_owned() }
    };
    Box::into_raw(Box::new(HostStatus { code, msg })).cast::<ort::OrtStatus>()
}

unsafe extern "C" fn host_get_error_code(input: *const ort::OrtStatus) -> ort::OrtErrorCode {
    if input.is_null() {
        return ort::ORT_INVALID_ARGUMENT;
    }
    // SAFETY: this host's live status handles are Box<HostStatus>, read-only here.
    unsafe { (*input.cast::<HostStatus>()).code }
}
unsafe extern "C" fn host_get_error_message(input: *const ort::OrtStatus) -> *const c_char {
    if input.is_null() {
        return c"status pointer is null; pass a live status before release".as_ptr();
    }
    // SAFETY: the borrowed message lives until ReleaseStatus consumes this handle.
    unsafe { (*input.cast::<HostStatus>()).msg.as_ptr() }
}

unsafe extern "C" fn host_release_status(input: *mut ort::OrtStatus) {
    release_status(input);
}

pub(super) fn release_status(input: *mut ort::OrtStatus) {
    if !input.is_null() {
        // SAFETY: Status pointers returned by this host come from Box<HostStatus>.
        unsafe { drop(Box::from_raw(input.cast::<HostStatus>())) };
    }
}

pub(super) fn status_error(message: &str) -> *mut ort::OrtStatus {
    let sanitized = message.replace('\0', "\\0");
    let c = CString::new(sanitized).expect("sanitized status has no NUL");
    Box::into_raw(Box::new(HostStatus {
        code: ort::ORT_FAIL,
        msg: c,
    }))
    .cast::<ort::OrtStatus>()
}

/// Translate a status from executing a fused subgraph.
///
/// Separate from [`check_status`] because the remedies are different: a load
/// or compile failure points at plugin compatibility, while a failure here
/// means a subgraph the plugin already accepted did not run.
pub(super) fn check_compute_status(
    path: &Path,
    fusion_index: usize,
    status: *mut ort::OrtStatus,
) -> Result<()> {
    if status.is_null() {
        return Ok(());
    }
    // SAFETY: Plugin statuses in this bridge are created by our CreateStatus callback.
    let boxed = unsafe { Box::from_raw(status.cast::<HostStatus>()) };
    Err(EpError::PluginExecutionFailed {
        path: path.to_path_buf(),
        fusion_index,
        code: boxed.code,
        message: boxed.msg.to_string_lossy().into_owned(),
    })
}

pub(super) fn check_status(path: &Path, action: &str, status: *mut ort::OrtStatus) -> Result<()> {
    if status.is_null() {
        return Ok(());
    }
    // SAFETY: Plugin statuses in this bridge are created by our CreateStatus callback.
    let boxed = unsafe { Box::from_raw(status.cast::<HostStatus>()) };
    Err(EpError::EpLoadFailed {
        path: path.to_path_buf(),
        reason: format!(
            "{action} failed with ORT error code {}: {}; fix by checking plugin compatibility, ORT_API_VERSION {}, and the model graph metadata",
            boxed.code,
            boxed.msg.to_string_lossy(),
            ort::ORT_API_VERSION
        ),
    })
}

unsafe extern "C" fn host_get_onnx_type_from_type_info(
    type_info: *const ort::OrtTypeInfo,
    out: *mut ort::ONNXType,
) -> ort::OrtStatusPtr {
    if type_info.is_null() || out.is_null() {
        return status_error(
            "GetOnnxTypeFromTypeInfo failed: out pointer was null; fix the plugin to pass a valid output pointer",
        );
    }
    // SAFETY: out is checked non-null and points to caller storage.
    unsafe {
        *out = type_info_from_ptr(type_info).kind;
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_cast_type_info_to_tensor_info(
    type_info: *const ort::OrtTypeInfo,
    out: *mut *const ort::OrtTensorTypeAndShapeInfo,
) -> ort::OrtStatusPtr {
    if type_info.is_null() || out.is_null() {
        return status_error(
            "CastTypeInfoToTensorInfo failed: null input/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    let host = type_info_from_ptr(type_info);
    // SAFETY: out is checked non-null and the returned pointer borrows type_info.
    unsafe {
        *out = if host.kind == ort::ONNX_TYPE_TENSOR {
            (&host.tensor as *const HostTensorTypeAndShapeInfo)
                .cast::<ort::OrtTensorTypeAndShapeInfo>()
        } else {
            ptr::null()
        };
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_get_tensor_element_type(
    info: *const ort::OrtTensorTypeAndShapeInfo,
    out: *mut ort::ONNXTensorElementDataType,
) -> ort::OrtStatusPtr {
    if info.is_null() || out.is_null() {
        return status_error(
            "GetTensorElementType failed: null tensor-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = tensor_info_from_ptr(info).dtype;
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_has_shape(info: *const ort::OrtTensorTypeAndShapeInfo) -> bool {
    !info.is_null() && tensor_info_from_ptr(info).dims.is_some()
}
unsafe extern "C" fn host_get_symbolic_dimensions(
    info: *const ort::OrtTensorTypeAndShapeInfo,
    out: *mut *const c_char,
    count: usize,
) -> ort::OrtStatusPtr {
    if info.is_null() {
        return status_error(
            "GetSymbolicDimensions: null tensor descriptor; pass live type metadata",
        );
    }
    let info = tensor_info_from_ptr(info);
    let Some(dims) = &info.dims else {
        return status_error(
            "GetSymbolicDimensions: rank is unknown; query TensorTypeAndShape_HasShape first",
        );
    };
    if count < dims.len() || (!dims.is_empty() && out.is_null()) {
        return status_error(
            "GetSymbolicDimensions: output buffer is null or too small; allocate GetDimensionsCount entries",
        );
    }
    for index in 0..dims.len() {
        unsafe {
            *out.add(index) = info
                .symbols
                .get(index)
                .map_or(c"".as_ptr(), |name| name.as_ptr());
        }
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_get_dimensions_count(
    info: *const ort::OrtTensorTypeAndShapeInfo,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if info.is_null() || out.is_null() {
        return status_error(
            "GetDimensionsCount failed: null tensor-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = tensor_info_from_ptr(info).dims.as_ref().map_or(0, Vec::len);
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_get_dimensions(
    info: *const ort::OrtTensorTypeAndShapeInfo,
    dim_values: *mut i64,
    dim_values_length: usize,
) -> ort::OrtStatusPtr {
    if info.is_null() {
        return status_error(
            "GetDimensions failed: tensor-info pointer was null; fix the plugin to pass valid ORT pointers",
        );
    }
    let Some(dims) = &tensor_info_from_ptr(info).dims else {
        return status_error(
            "GetDimensions: tensor rank is unknown; query TensorTypeAndShape_HasShape before reading dimensions",
        );
    };
    if dim_values_length < dims.len() {
        return status_error(
            "GetDimensions failed: output buffer is smaller than rank; fix by allocating GetDimensionsCount entries",
        );
    }
    if !dims.is_empty() && dim_values.is_null() {
        return status_error(
            "GetDimensions failed: output buffer was null for non-scalar tensor; fix the plugin buffer allocation",
        );
    }
    // SAFETY: buffer length was validated against dims.len().
    unsafe {
        if !dims.is_empty() {
            ptr::copy_nonoverlapping(dims.as_ptr(), dim_values, dims.len());
        }
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_get_tensor_shape_element_count(
    info: *const ort::OrtTensorTypeAndShapeInfo,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if info.is_null() || out.is_null() {
        return status_error(
            "GetTensorShapeElementCount failed: null tensor-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    let mut count = 1usize;
    let Some(dims) = &tensor_info_from_ptr(info).dims else {
        return status_error(
            "GetTensorShapeElementCount: tensor rank is unknown; provide concrete shape metadata before requesting a size",
        );
    };
    for &dim in dims {
        if dim < 0 {
            return status_error(
                "GetTensorShapeElementCount failed: symbolic dimension has no concrete element count; fix by avoiding constant reads of symbolic tensors",
            );
        }
        count = match count.checked_mul(dim as usize) {
            Some(c) => c,
            None => {
                return status_error(
                    "GetTensorShapeElementCount failed: shape product overflowed usize; fix the model shape metadata",
                );
            }
        };
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = count;
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_get_tensor_type_and_shape(
    value: *const ort::OrtValue,
    out: *mut *mut ort::OrtTensorTypeAndShapeInfo,
) -> ort::OrtStatusPtr {
    if value.is_null() || out.is_null() {
        return status_error(
            "GetTensorTypeAndShape failed: null value/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    let cloned = Box::new(HostTensorTypeAndShapeInfo {
        dtype: ort_value_from_ptr(value).tensor.dtype,
        dims: ort_value_from_ptr(value).tensor.dims.clone(),
        symbols: ort_value_from_ptr(value).tensor.symbols.clone(),
    });
    // SAFETY: out is checked non-null and receives owned allocation released by ReleaseTensorTypeAndShapeInfo.
    unsafe {
        *out = Box::into_raw(cloned).cast::<ort::OrtTensorTypeAndShapeInfo>();
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_release_tensor_type_and_shape_info(
    input: *mut ort::OrtTensorTypeAndShapeInfo,
) {
    if !input.is_null() {
        // SAFETY: This release function is for allocations from GetTensorTypeAndShape.
        unsafe { drop(Box::from_raw(input.cast::<HostTensorTypeAndShapeInfo>())) };
    }
}

unsafe extern "C" fn host_value_get_memory_device(
    value: *const ort::OrtValue,
) -> *const ort::OrtMemoryDevice {
    if value.is_null() {
        ptr::null()
    } else {
        ort_value_from_ptr(value).memory_info().cast()
    }
}

unsafe extern "C" fn host_get_tensor_memory_info(
    value: *const ort::OrtValue,
    out: *mut *const ort::OrtMemoryInfo,
) -> ort::OrtStatusPtr {
    if value.is_null() || out.is_null() {
        return status_error("GetTensorMemoryInfo: null value/output; pass live tensor storage");
    }
    unsafe {
        *out = ort_value_from_ptr(value).memory_info();
    }
    ptr::null_mut()
}
unsafe extern "C" fn host_kernel_context_get_scratch_buffer(
    context: *const ort::OrtKernelContext,
    info: *const ort::OrtMemoryInfo,
    bytes: usize,
    out: *mut *mut c_void,
) -> ort::OrtStatusPtr {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !out.is_null() {
            unsafe {
                *out = ptr::null_mut();
            }
        }
        if context.is_null() || out.is_null() || info != host_cpu_memory_info() {
            return status_error(
                "KernelContext_GetScratchBuffer: invalid context/output or foreign memory device; supply this Host bridge's CPU memory-info handle and live callback pointers",
            );
        }
        let context = unsafe { &*context.cast::<HostKernelContext>() };
        let Some(scratch) = &context.scratch else {
            return status_error(
                "KernelContext_GetScratchBuffer: no configured Host workspace source; compile the plugin with this session's Host execution provider",
            );
        };
        let mut scratch = match scratch.lock() {
            Ok(scratch) => scratch,
            Err(_) => {
                return status_error(
                    "KernelContext_GetScratchBuffer: scratch ownership lock was poisoned; recreate this plugin execution plan",
                );
            }
        };
        match scratch.allocate(bytes) {
            Ok(ptr) => {
                unsafe {
                    *out = ptr;
                }
                ptr::null_mut()
            }
            Err(error) => status_error(&format!("KernelContext_GetScratchBuffer: {error}")),
        }
    }));
    result.unwrap_or_else(|_| status_error("KernelContext_GetScratchBuffer: Host scratch callback panicked; recreate the plugin execution plan and inspect its workspace provider"))
}

unsafe extern "C" fn host_tensor_attribute(
    attribute: *const ort::OrtOpAttr,
    out: *mut *mut ort::OrtValue,
) -> ort::OrtStatusPtr {
    if attribute.is_null() || out.is_null() {
        return status_error(
            "OpAttr_GetTensorAttributeAsOrtValue: null attribute/output; pass live storage",
        );
    }
    unsafe {
        *out = ptr::null_mut();
    }
    let Attribute::Tensor(tensor) = &attr_from_ptr(attribute).attr else {
        return status_error(
            "OpAttr_GetTensorAttributeAsOrtValue: attribute is not a TENSOR; query its type first",
        );
    };
    let Some(bytes) = tensor.checked_expected_bytes() else {
        return status_error(
            "tensor attribute dimensions or byte length overflow; reduce tensor dimensions",
        );
    };
    let dims = match tensor
        .dims
        .iter()
        .map(|&dim| i64::try_from(dim))
        .collect::<std::result::Result<Vec<_>, _>>()
    {
        Ok(dims) => dims,
        Err(_) => {
            return status_error("tensor attribute dimension exceeds i64; reduce its dimensions");
        }
    };
    let storage = if tensor.dtype == DataType::String {
        if tensor.checked_numel() != Some(tensor.strings.len()) {
            return status_error(
                "tensor attribute string count does not match its shape; supply one string per element",
            );
        }
        HostOrtValueStorage::Strings(tensor.strings.to_vec())
    } else {
        if tensor.dtype == DataType::Undefined || bytes != tensor.data.len() {
            return status_error(
                "tensor attribute dtype/shape does not match its byte payload; correct the tensor data",
            );
        }
        HostOrtValueStorage::Owned(tensor.data.to_vec())
    };
    let value = Box::new(HostOrtValue {
        tensor: HostTensorTypeAndShapeInfo {
            dtype: dtype_to_ort(tensor.dtype),
            dims: Some(dims),
            symbols: Vec::new(),
        },
        storage,
    });
    unsafe {
        *out = Box::into_raw(value).cast();
    }
    ptr::null_mut()
}
unsafe extern "C" fn host_release_value(value: *mut ort::OrtValue) {
    if !value.is_null() {
        unsafe {
            drop(Box::from_raw(value.cast::<HostOrtValue>()));
        }
    }
}
unsafe extern "C" fn host_string_tensor_data_length(
    value: *const ort::OrtValue,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if value.is_null() || out.is_null() {
        return status_error(
            "GetStringTensorDataLength: null value/output; pass live string tensor storage",
        );
    }
    let HostOrtValueStorage::Strings(strings) = &ort_value_from_ptr(value).storage else {
        return status_error("GetStringTensorDataLength requires a string tensor; query its dtype");
    };
    let Some(length) = strings
        .iter()
        .try_fold(0usize, |length, value| length.checked_add(value.len()))
    else {
        return status_error("string tensor byte length overflows usize; reduce its payload");
    };
    unsafe {
        *out = length;
    }
    ptr::null_mut()
}
unsafe extern "C" fn host_string_tensor_content(
    value: *const ort::OrtValue,
    data: *mut c_void,
    bytes: usize,
    offsets: *mut usize,
    count: usize,
) -> ort::OrtStatusPtr {
    if value.is_null() {
        return status_error("GetStringTensorContent: null tensor; pass a live string tensor");
    }
    let HostOrtValueStorage::Strings(strings) = &ort_value_from_ptr(value).storage else {
        return status_error("GetStringTensorContent requires a string tensor; query its dtype");
    };
    let Some(required) = strings
        .iter()
        .try_fold(0usize, |length, value| length.checked_add(value.len()))
    else {
        return status_error("string tensor byte length overflows usize; reduce its payload");
    };
    if bytes < required
        || count < strings.len()
        || (required > 0 && data.is_null())
        || (!strings.is_empty() && offsets.is_null())
    {
        return status_error(
            "GetStringTensorContent: output buffers are null or too small; query byte and element counts and allocate both buffers",
        );
    }
    let mut offset = 0;
    for (index, string) in strings.iter().enumerate() {
        unsafe {
            *offsets.add(index) = offset;
            if !string.is_empty() {
                ptr::copy_nonoverlapping(
                    string.as_ptr(),
                    data.cast::<u8>().add(offset),
                    string.len(),
                );
            }
        }
        offset += string.len();
    }
    ptr::null_mut()
}

/// Standard ORT 1.23+ storage query: return this value's actual byte view,
/// including packed storage, never inferred shape bytes or owner capacity.
unsafe extern "C" fn host_get_tensor_size_in_bytes(
    value: *const ort::OrtValue,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out.is_null() {
            return status_error(
                "GetTensorSizeInBytes failed: output pointer is null; pass writable size storage",
            );
        }
        // SAFETY: the standard C API requires a valid writable output pointer.
        unsafe { *out = 0 };
        if value.is_null() {
            return status_error(
                "GetTensorSizeInBytes failed: tensor value is null; pass a live Host OrtValue",
            );
        }
        // SAFETY: the caller supplies a live value created by this host API.
        let value = ort_value_from_ptr(value);
        if matches!(&value.storage, HostOrtValueStorage::Strings(_)) {
            return status_error(
                "GetTensorSizeInBytes does not support string tensors; use GetStringTensorDataLength and GetStringTensorContent",
            );
        }
        let bytes = value.byte_len();
        // SAFETY: out was checked and references caller-owned size storage.
        unsafe { *out = bytes };
        ptr::null_mut()
    })) {
        Ok(status) => status,
        Err(_) => status_error(
            "GetTensorSizeInBytes failed: tensor storage query panicked; recreate the provider plan and inspect its retained storage owner",
        ),
    }
}

unsafe extern "C" fn host_get_tensor_data(
    value: *const ort::OrtValue,
    out: *mut *const c_void,
) -> ort::OrtStatusPtr {
    if value.is_null() || out.is_null() {
        return status_error(
            "GetTensorData failed: null value/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    if matches!(
        ort_value_from_ptr(value).storage,
        HostOrtValueStorage::Strings(_)
    ) {
        return status_error("GetTensorData: string tensors require GetStringTensorContent");
    }
    // SAFETY: out is checked non-null and data lives as long as the HostOrtValue.
    unsafe {
        *out = ort_value_from_ptr(value).data_ptr();
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_get_tensor_mutable_data(
    value: *mut ort::OrtValue,
    out: *mut *mut c_void,
) -> ort::OrtStatusPtr {
    if value.is_null() || out.is_null() {
        return status_error(
            "GetTensorMutableData failed: null value/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // Reject shared read-only inputs before
    // ever forming &mut HostOrtValue; other readers may be on another thread.
    unsafe {
        *out = ptr::null_mut();
    }
    if matches!(
        &ort_value_from_ptr(value).storage,
        HostOrtValueStorage::Retained(_)
            | HostOrtValueStorage::Strings(_)
            | HostOrtValueStorage::Resident(_)
    ) {
        return status_error(
            "GetTensorMutableData failed: read-only tensor storage has no mutable pointer; read it with GetTensorData or GetStringTensorContent",
        );
    }
    let data = ort_value_from_mut_ptr(value).data_mut_ptr();
    if data.is_null() {
        // Reporting success while handing back null would invite the caller to
        // dereference it: a null status means the out-pointer is usable. This
        // is reached for an initializer served straight from the mapped weight
        // file, which has no writable storage to offer.
        return status_error(
            "GetTensorMutableData failed: this tensor is a read-only initializer backed by the \
             model's weight file, so it has no mutable storage; fix by reading it with \
             GetTensorData instead of asking for a mutable pointer",
        );
    }
    // SAFETY: `out` is non-null, checked above.
    unsafe {
        *out = data;
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_get_value_info_name(
    value_info: *const ort::OrtValueInfo,
    out: *mut *const c_char,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || out.is_null() {
        return status_error(
            "GetValueInfoName failed: null value-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: out is checked non-null and name is owned by HostValueInfo.
    unsafe {
        *out = value_from_ptr(value_info).name.as_ptr();
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_get_value_info_type_info(
    value_info: *const ort::OrtValueInfo,
    type_info: *mut *const ort::OrtTypeInfo,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || type_info.is_null() {
        return status_error(
            "GetValueInfoTypeInfo failed: null value-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    let value = value_from_ptr(value_info);
    // SAFETY: out is checked non-null and returned pointer borrows HostValueInfo.
    unsafe {
        *type_info = (&value.type_info as *const HostTypeInfo).cast::<ort::OrtTypeInfo>();
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_value_info_get_initializer_value(
    value_info: *const ort::OrtValueInfo,
    value: *mut *const ort::OrtValue,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || value.is_null() {
        return status_error(
            "ValueInfo_GetInitializerValue failed: null value-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    unsafe { *value = ptr::null() };
    let info = value_from_ptr(value_info);
    let init = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| info.initializer())) {
        Ok(Ok(init)) => init.map_or(ptr::null(), |owner| owner.as_ort_value()),
        Ok(Err(reason)) => {
            return status_error(&format!("ValueInfo_GetInitializerValue failed: {reason}"));
        }
        Err(_) => {
            return status_error(&format!(
                "ValueInfo_GetInitializerValue failed: initializer resolver panicked for {}; check the model loader and retained initializer backing",
                info.name.to_string_lossy()
            ));
        }
    };
    // SAFETY: out is checked non-null and returned pointer borrows HostValueInfo.
    unsafe {
        *value = init;
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_value_info_is_constant_initializer(
    value_info: *const ort::OrtValueInfo,
    out: *mut bool,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || out.is_null() {
        return status_error(
            "ValueInfo_IsConstantInitializer failed: null value-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = value_from_ptr(value_info).is_constant_initializer;
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_value_info_get_value_producer(
    value_info: *const ort::OrtValueInfo,
    producer: *mut *const ort::OrtNode,
    producer_output_index: *mut usize,
) -> ort::OrtStatusPtr {
    if value_info.is_null() || producer.is_null() {
        return status_error(
            "ValueInfo_GetValueProducer failed: null value-info/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    let value = value_from_ptr(value_info);
    // SAFETY: output pointers are checked or optional.
    unsafe {
        *producer = value.producer.unwrap_or(ptr::null());
        if !producer_output_index.is_null() {
            *producer_output_index = 0;
        }
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_graph_ir_version(
    graph: *const ort::OrtGraph,
    out: *mut i64,
) -> ort::OrtStatusPtr {
    if graph.is_null() || out.is_null() {
        return status_error("Graph_GetOnnxIRVersion: null graph/output pointer");
    }
    unsafe {
        *out = graph_from_ptr(graph).ir_version;
    }
    ptr::null_mut()
}
unsafe extern "C" fn host_graph_num_opsets(
    graph: *const ort::OrtGraph,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if graph.is_null() || out.is_null() {
        return status_error("Graph_GetNumOperatorSets: null graph/output pointer");
    }
    unsafe {
        *out = graph_from_ptr(graph).opsets.len();
    }
    ptr::null_mut()
}
unsafe extern "C" fn host_graph_opsets(
    graph: *const ort::OrtGraph,
    domains: *mut *const c_char,
    versions: *mut i64,
    count: usize,
) -> ort::OrtStatusPtr {
    if graph.is_null() {
        return status_error("Graph_GetOperatorSets: null graph pointer");
    }
    let graph = graph_from_ptr(graph);
    if count < graph.opsets.len()
        || (!graph.opsets.is_empty() && (domains.is_null() || versions.is_null()))
    {
        return status_error(
            "Graph_GetOperatorSets: null or undersized storage; query Graph_GetNumOperatorSets first",
        );
    }
    for (index, (domain, version)) in graph.opsets.iter().enumerate() {
        unsafe {
            *domains.add(index) = domain.as_ptr();
            *versions.add(index) = *version;
        }
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_graph_get_num_inputs(
    graph: *const ort::OrtGraph,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    graph_count(graph, out, |g| g.inputs.len(), "Graph_GetNumInputs")
}
unsafe extern "C" fn host_graph_get_num_outputs(
    graph: *const ort::OrtGraph,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    graph_count(graph, out, |g| g.outputs.len(), "Graph_GetNumOutputs")
}
unsafe extern "C" fn host_graph_get_num_initializers(
    graph: *const ort::OrtGraph,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    graph_count(
        graph,
        out,
        |g| g.initializers.len(),
        "Graph_GetNumInitializers",
    )
}
unsafe extern "C" fn host_graph_get_num_nodes(
    graph: *const ort::OrtGraph,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    graph_count(graph, out, |g| g.nodes.len(), "Graph_GetNumNodes")
}

fn graph_count(
    graph: *const ort::OrtGraph,
    out: *mut usize,
    f: impl FnOnce(&HostGraph) -> usize,
    name: &str,
) -> ort::OrtStatusPtr {
    if graph.is_null() || out.is_null() {
        return status_error(&format!(
            "{name} failed: null graph/output pointer; fix the plugin to pass valid ORT pointers"
        ));
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = f(graph_from_ptr(graph));
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_graph_get_inputs(
    graph: *const ort::OrtGraph,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
) -> ort::OrtStatusPtr {
    graph_values(graph, values, count, |g| &g.inputs, "Graph_GetInputs")
}
unsafe extern "C" fn host_graph_get_outputs(
    graph: *const ort::OrtGraph,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
) -> ort::OrtStatusPtr {
    graph_values(graph, values, count, |g| &g.outputs, "Graph_GetOutputs")
}
unsafe extern "C" fn host_graph_get_initializers(
    graph: *const ort::OrtGraph,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
) -> ort::OrtStatusPtr {
    graph_values(
        graph,
        values,
        count,
        |g| &g.initializers,
        "Graph_GetInitializers",
    )
}

fn graph_values(
    graph: *const ort::OrtGraph,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
    f: impl for<'a> FnOnce(&'a HostGraph<'a>) -> &'a Vec<*const ort::OrtValueInfo>,
    name: &str,
) -> ort::OrtStatusPtr {
    if graph.is_null() {
        return status_error(&format!(
            "{name} failed: graph pointer was null; fix the plugin to pass a valid graph"
        ));
    }
    let src = f(graph_from_ptr(graph));
    if count < src.len() {
        return status_error(&format!(
            "{name} failed: output buffer has {count} entries but graph needs {}; fix by querying the count first",
            src.len()
        ));
    }
    if !src.is_empty() && values.is_null() {
        return status_error(&format!(
            "{name} failed: output buffer pointer was null; fix the plugin allocation"
        ));
    }
    // SAFETY: destination buffer length was validated.
    unsafe {
        ptr::copy_nonoverlapping(src.as_ptr(), values, src.len());
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_graph_get_nodes(
    graph: *const ort::OrtGraph,
    nodes: *mut *const ort::OrtNode,
    count: usize,
) -> ort::OrtStatusPtr {
    if graph.is_null() {
        return status_error(
            "Graph_GetNodes failed: graph pointer was null; fix the plugin to pass a valid graph",
        );
    }
    let graph = graph_from_ptr(graph);
    if count < graph.nodes.len() {
        return status_error(
            "Graph_GetNodes failed: output buffer is smaller than node count; fix by querying Graph_GetNumNodes first",
        );
    }
    if !graph.nodes.is_empty() && nodes.is_null() {
        return status_error(
            "Graph_GetNodes failed: output buffer pointer was null; fix the plugin allocation",
        );
    }
    for (i, node) in graph.nodes.iter().enumerate() {
        // SAFETY: destination buffer length was validated.
        unsafe {
            *nodes.add(i) = (&**node as *const HostNode).cast::<ort::OrtNode>();
        }
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_graph_get_parent_node(
    graph: *const ort::OrtGraph,
    node: *mut *const ort::OrtNode,
) -> ort::OrtStatusPtr {
    if graph.is_null() || node.is_null() {
        return status_error(
            "Graph_GetParentNode failed: output pointer was null; fix the plugin to pass valid storage",
        );
    }
    // The parent node is boxed and owns this graph for the whole callback lifetime.
    unsafe {
        *node = graph_from_ptr(graph).parent;
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_node_get_id(
    node: *const ort::OrtNode,
    id: *mut usize,
) -> ort::OrtStatusPtr {
    if node.is_null() || id.is_null() {
        return status_error(
            "Node_GetId failed: null node/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: id is checked non-null.
    unsafe {
        *id = node_from_ptr(node).id.0 as usize;
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_node_get_name(
    node: *const ort::OrtNode,
    out: *mut *const c_char,
) -> ort::OrtStatusPtr {
    node_str(node, out, |n| n.name.as_ptr(), "Node_GetName")
}
unsafe extern "C" fn host_node_get_operator_type(
    node: *const ort::OrtNode,
    out: *mut *const c_char,
) -> ort::OrtStatusPtr {
    node_str(node, out, |n| n.op_type.as_ptr(), "Node_GetOperatorType")
}
unsafe extern "C" fn host_node_get_domain(
    node: *const ort::OrtNode,
    out: *mut *const c_char,
) -> ort::OrtStatusPtr {
    node_str(node, out, |n| n.domain.as_ptr(), "Node_GetDomain")
}

fn node_str(
    node: *const ort::OrtNode,
    out: *mut *const c_char,
    f: impl FnOnce(&HostNode) -> *const c_char,
    name: &str,
) -> ort::OrtStatusPtr {
    if node.is_null() || out.is_null() {
        return status_error(&format!(
            "{name} failed: null node/output pointer; fix the plugin to pass valid ORT pointers"
        ));
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = f(node_from_ptr(node));
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_node_get_since_version(
    node: *const ort::OrtNode,
    out: *mut i32,
) -> ort::OrtStatusPtr {
    if node.is_null() || out.is_null() {
        return status_error(
            "Node_GetSinceVersion failed: null node/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = node_from_ptr(node).since_version;
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_node_get_num_inputs(
    node: *const ort::OrtNode,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    node_count(node, out, |n| n.inputs.len(), "Node_GetNumInputs")
}
unsafe extern "C" fn host_node_get_num_outputs(
    node: *const ort::OrtNode,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    node_count(node, out, |n| n.outputs.len(), "Node_GetNumOutputs")
}
unsafe extern "C" fn host_node_get_num_attributes(
    node: *const ort::OrtNode,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    node_count(node, out, |n| n.attrs.len(), "Node_GetNumAttributes")
}
unsafe extern "C" fn host_node_get_num_implicit_inputs(
    node: *const ort::OrtNode,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    node_count(
        node,
        out,
        |node| node.implicit_inputs.len(),
        "Node_GetNumImplicitInputs",
    )
}

unsafe extern "C" fn host_node_get_implicit_inputs(
    node: *const ort::OrtNode,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
) -> ort::OrtStatusPtr {
    node_values(
        node,
        values,
        count,
        |node| &node.implicit_inputs,
        "Node_GetImplicitInputs",
    )
}

unsafe extern "C" fn host_node_get_num_subgraphs(
    node: *const ort::OrtNode,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    node_count(node, out, |n| n.subgraphs.len(), "Node_GetNumSubgraphs")
}

fn node_count(
    node: *const ort::OrtNode,
    out: *mut usize,
    f: impl FnOnce(&HostNode) -> usize,
    name: &str,
) -> ort::OrtStatusPtr {
    if node.is_null() || out.is_null() {
        return status_error(&format!(
            "{name} failed: null node/output pointer; fix the plugin to pass valid ORT pointers"
        ));
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = f(node_from_ptr(node));
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_node_get_inputs(
    node: *const ort::OrtNode,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
) -> ort::OrtStatusPtr {
    node_values(node, values, count, |n| &n.inputs, "Node_GetInputs")
}
unsafe extern "C" fn host_node_get_outputs(
    node: *const ort::OrtNode,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
) -> ort::OrtStatusPtr {
    node_values(node, values, count, |n| &n.outputs, "Node_GetOutputs")
}

fn node_values(
    node: *const ort::OrtNode,
    values: *mut *const ort::OrtValueInfo,
    count: usize,
    f: impl for<'a> FnOnce(&'a HostNode<'a>) -> &'a Vec<*const ort::OrtValueInfo>,
    name: &str,
) -> ort::OrtStatusPtr {
    if node.is_null() {
        return status_error(&format!(
            "{name} failed: node pointer was null; fix the plugin to pass a valid node"
        ));
    }
    let src = f(node_from_ptr(node));
    if count < src.len() {
        return status_error(&format!(
            "{name} failed: output buffer has {count} entries but node needs {}; fix by querying the count first",
            src.len()
        ));
    }
    if !src.is_empty() && values.is_null() {
        return status_error(&format!(
            "{name} failed: output buffer pointer was null; fix the plugin allocation"
        ));
    }
    // SAFETY: destination buffer length was validated.
    unsafe {
        ptr::copy_nonoverlapping(src.as_ptr(), values, src.len());
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_node_get_attributes(
    node: *const ort::OrtNode,
    attrs: *mut *const ort::OrtOpAttr,
    count: usize,
) -> ort::OrtStatusPtr {
    if node.is_null() {
        return status_error(
            "Node_GetAttributes failed: node pointer was null; fix the plugin to pass a valid node",
        );
    }
    let node = node_from_ptr(node);
    if count < node.attrs.len() {
        return status_error(
            "Node_GetAttributes failed: output buffer is smaller than attribute count; fix by querying Node_GetNumAttributes first",
        );
    }
    if !node.attrs.is_empty() && attrs.is_null() {
        return status_error(
            "Node_GetAttributes failed: output buffer pointer was null; fix the plugin allocation",
        );
    }
    for (i, attr) in node.attrs.iter().enumerate() {
        // SAFETY: destination buffer length was validated.
        unsafe {
            *attrs.add(i) = (attr as *const HostOpAttr).cast::<ort::OrtOpAttr>();
        }
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_node_get_attribute_by_name(
    node: *const ort::OrtNode,
    name: *const c_char,
    attr: *mut *const ort::OrtOpAttr,
) -> ort::OrtStatusPtr {
    if node.is_null() || name.is_null() || attr.is_null() {
        return status_error(
            "Node_GetAttributeByName failed: null node/name/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: name is checked non-null and follows C ABI.
    let name = unsafe { CStr::from_ptr(name).to_bytes() };
    let found = node_from_ptr(node)
        .attrs
        .iter()
        .find(|a| a.name.as_bytes() == name)
        .map_or(ptr::null(), |a| {
            (a as *const HostOpAttr).cast::<ort::OrtOpAttr>()
        });
    // SAFETY: attr is checked non-null.
    unsafe {
        *attr = found;
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_op_attr_get_type(
    attr: *const ort::OrtOpAttr,
    out: *mut ort::OrtOpAttrType,
) -> ort::OrtStatusPtr {
    if attr.is_null() || out.is_null() {
        return status_error(
            "OpAttr_GetType failed: null attr/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = attr_type(&attr_from_ptr(attr).attr);
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_op_attr_get_name(
    attr: *const ort::OrtOpAttr,
    out: *mut *const c_char,
) -> ort::OrtStatusPtr {
    if attr.is_null() || out.is_null() {
        return status_error(
            "OpAttr_GetName failed: null attr/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    // SAFETY: out is checked non-null.
    unsafe {
        *out = attr_from_ptr(attr).name.as_ptr();
    }
    ptr::null_mut()
}

fn attr_type(attr: &Attribute) -> ort::OrtOpAttrType {
    match attr {
        Attribute::Int(_) => ort::ORT_OP_ATTR_INT,
        Attribute::Ints(_) => ort::ORT_OP_ATTR_INTS,
        Attribute::Float(_) => ort::ORT_OP_ATTR_FLOAT,
        Attribute::Floats(_) => ort::ORT_OP_ATTR_FLOATS,
        Attribute::String(_) => ort::ORT_OP_ATTR_STRING,
        Attribute::Strings(_) => ort::ORT_OP_ATTR_STRINGS,
        Attribute::Tensor(_) => ort::ORT_OP_ATTR_TENSOR,
        Attribute::Graph(_) | Attribute::Graphs(_) => ort::ORT_OP_ATTR_GRAPH,
        _ => ort::ORT_OP_ATTR_UNDEFINED,
    }
}

unsafe extern "C" fn host_read_op_attr(
    attr: *const ort::OrtOpAttr,
    type_: ort::OrtOpAttrType,
    data: *mut c_void,
    len: usize,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if attr.is_null() || out.is_null() {
        return status_error(
            "ReadOpAttr failed: null attr/output pointer; fix the plugin to pass valid ORT pointers",
        );
    }
    let attr = &attr_from_ptr(attr).attr;
    if attr_type(attr) != type_ {
        return status_error(
            "ReadOpAttr failed: requested type does not match attribute type; fix the plugin claim predicate",
        );
    }
    let bytes: Vec<u8> = match attr {
        Attribute::Int(v) => v.to_ne_bytes().to_vec(),
        Attribute::Float(v) => v.to_ne_bytes().to_vec(),
        Attribute::Ints(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
        Attribute::Floats(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
        Attribute::String(v) => v.clone(),
        Attribute::Strings(v) => {
            let mut out = Vec::new();
            for s in v {
                if s.contains(&0) {
                    return status_error(
                        "ReadOpAttr: STRINGS contains an embedded NUL that the ORT delimiter format cannot represent losslessly; use native IR compilation for this attribute",
                    );
                }
                out.extend_from_slice(s);
                out.push(0);
            }
            out
        }
        _ => {
            return status_error(
                "ReadOpAttr failed: this attribute type is not readable by the Stage-1 host; fix by adding an attribute payload projection",
            );
        }
    };
    // SAFETY: out is checked non-null.
    unsafe {
        *out = bytes.len();
    }
    if data.is_null() || len == 0 {
        return ptr::null_mut();
    }
    if len < bytes.len() {
        return status_error(
            "ReadOpAttr failed: output buffer is too small; fix by using returned byte count",
        );
    }
    // SAFETY: buffer length was validated.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_node_get_subgraphs(
    node: *const ort::OrtNode,
    graphs: *mut *const ort::OrtGraph,
    count: usize,
    names: *mut *const c_char,
) -> ort::OrtStatusPtr {
    if node.is_null() {
        return status_error("Node_GetSubgraphs failed: node pointer is null; pass a live node");
    }
    let node = node_from_ptr(node);
    if count < node.subgraphs.len() || (!node.subgraphs.is_empty() && graphs.is_null()) {
        return status_error(
            "Node_GetSubgraphs failed: output storage is null or too small; query Node_GetNumSubgraphs and allocate that many entries",
        );
    }
    for (index, (name, graph)) in node.subgraphs.iter().enumerate() {
        unsafe {
            *graphs.add(index) = graph.as_ort_graph();
            if !names.is_null() {
                *names.add(index) = name.as_ptr();
            }
        }
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_kernel_context_get_input(
    context: *const ort::OrtKernelContext,
    index: usize,
    out: *mut *const ort::OrtValue,
) -> ort::OrtStatusPtr {
    if context.is_null() || out.is_null() {
        return status_error(
            "KernelContext_GetInput failed: null context/output pointer; fix the plugin compute callback",
        );
    }
    let context = unsafe { &*(context.cast::<HostKernelContext>()) };
    if index >= context.input_count() {
        return status_error(
            "KernelContext_GetInput failed: input index is out of range; fix the plugin compiled plan boundary",
        );
    }
    unsafe {
        *out = context.input_value(index).map_or(ptr::null(), |value| {
            (value as *const HostOrtValue).cast::<ort::OrtValue>()
        });
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_kernel_context_sync_stream(
    context: *const ort::OrtKernelContext,
    out: *mut *mut ort::OrtSyncStream,
) -> ort::OrtStatusPtr {
    if context.is_null() || out.is_null() {
        return status_error(
            "KernelContext_GetSyncStream: supply a live context and output pointer",
        );
    }
    let context = unsafe { &*context.cast::<HostKernelContext<'_>>() };
    unsafe {
        *out = context
            .stream
            .as_ref()
            .map_or(ptr::null_mut(), |stream| stream.raw.cast())
    };
    ptr::null_mut()
}

unsafe extern "C" fn host_sync_stream_handle(stream: *mut ort::OrtSyncStream) -> *mut c_void {
    let stream = stream.cast::<ort::OrtSyncStreamImpl>();
    if stream.is_null() {
        return ptr::null_mut();
    }
    unsafe {
        (*stream)
            .GetHandle
            .map_or(ptr::null_mut(), |get| get(stream))
    }
}

unsafe extern "C" fn host_kernel_context_gpu_stream(
    context: *const ort::OrtKernelContext,
    out: *mut *mut c_void,
) -> ort::OrtStatusPtr {
    if out.is_null() {
        return status_error("KernelContext_GetGPUComputeStream: supply an output pointer");
    }
    let mut stream = ptr::null_mut();
    let status = unsafe { host_kernel_context_sync_stream(context, &mut stream) };
    unsafe { *out = host_sync_stream_handle(stream) };
    status
}

unsafe extern "C" fn host_kernel_context_input_count(
    context: *const ort::OrtKernelContext,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if context.is_null() || out.is_null() {
        return status_error("KernelContext_GetInputCount: null context/output pointer");
    }
    unsafe {
        *out = (&*context.cast::<HostKernelContext>()).input_count();
    }
    ptr::null_mut()
}
unsafe extern "C" fn host_kernel_context_output_count(
    context: *const ort::OrtKernelContext,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if context.is_null() || out.is_null() {
        return status_error("KernelContext_GetOutputCount: null context/output pointer");
    }
    unsafe {
        *out = (&*context.cast::<HostKernelContext>()).outputs.len();
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_kernel_context_get_output(
    context: *mut ort::OrtKernelContext,
    index: usize,
    dim_values: *const i64,
    dim_count: usize,
    out: *mut *mut ort::OrtValue,
) -> ort::OrtStatusPtr {
    if context.is_null() || out.is_null() {
        return status_error(
            "KernelContext_GetOutput failed: null context/output pointer; fix the plugin compute callback",
        );
    }
    unsafe { *out = ptr::null_mut() };
    let context = unsafe { &mut *(context.cast::<HostKernelContext>()) };
    let Some(value) = context.outputs.get_mut(index) else {
        return status_error(
            "KernelContext_GetOutput failed: output index is out of range; fix the plugin compiled plan boundary",
        );
    };
    if context
        .requested_outputs
        .as_ref()
        .is_some_and(|requested| !requested[index])
    {
        unsafe { *out = ptr::null_mut() };
        return ptr::null_mut();
    }
    if dim_count != 0 && dim_values.is_null() {
        return status_error(
            "KernelContext_GetOutput failed: null dimensions for a non-scalar output",
        );
    }
    let dims = if dim_count == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(dim_values, dim_count) }
    };
    if value.tensor.dims.is_none() {
        let HostOrtValueStorage::Owned(bytes) = &mut value.storage else {
            return status_error("KernelContext_GetOutput: unresolved output must own its storage");
        };
        let shape = match dims
            .iter()
            .map(|&dim| usize::try_from(dim))
            .collect::<std::result::Result<Vec<_>, _>>()
        {
            Ok(shape) => shape,
            Err(_) => {
                return status_error(
                    "KernelContext_GetOutput: negative output extent; report concrete runtime dimensions",
                );
            }
        };
        let Some(dtype) = DataType::from_onnx(value.tensor.dtype as _) else {
            return status_error(
                "KernelContext_GetOutput: unknown output dtype; declare tensor output types before Compile",
            );
        };
        if matches!(dtype, DataType::String | DataType::Undefined) {
            return status_error(
                "KernelContext_GetOutput: dynamic output requires a fixed-width tensor dtype",
            );
        }
        let Some(size) = onnx_runtime_ir::checked_expected_bytes(dtype, &shape) else {
            return status_error(
                "KernelContext_GetOutput: output byte size overflows; reduce output dimensions",
            );
        };
        if bytes.try_reserve_exact(size).is_err() {
            return status_error(
                "KernelContext_GetOutput: cannot allocate dynamic output payload; reduce the output size",
            );
        }
        bytes.resize(size, 0);
        value.tensor.dims = Some(dims.to_vec());
    }
    if value.tensor.dims.as_deref() != Some(dims) {
        return status_error(
            "KernelContext_GetOutput: requested shape differs from the existing output allocation; resolve output geometry before writing",
        );
    }
    if let Some(acquired) = &mut context.acquired_bound_outputs {
        acquired[index] = true;
    }
    unsafe {
        *out = (value as *mut HostOrtValue).cast::<ort::OrtValue>();
    }
    ptr::null_mut()
}

unsafe extern "C" fn host_ep_graph_support_info_add_nodes_to_fuse(
    support: *mut ort::OrtEpGraphSupportInfo,
    nodes: *const *const ort::OrtNode,
    num_nodes: usize,
    options: *const ort::OrtNodeFusionOptions,
) -> ort::OrtStatusPtr {
    if support.is_null() {
        return status_error(
            "EpGraphSupportInfo_AddNodesToFuse failed: support pointer was null; fix the plugin to pass ORT's support info",
        );
    }
    if num_nodes > 0 && nodes.is_null() {
        return status_error(
            "EpGraphSupportInfo_AddNodesToFuse failed: nodes pointer was null for a non-empty group; fix the plugin claim list",
        );
    }
    let mut group = Vec::with_capacity(num_nodes);
    for i in 0..num_nodes {
        // SAFETY: nodes points to num_nodes entries by ABI contract, validated non-null above.
        let node = unsafe { *nodes.add(i) };
        if node.is_null() {
            return status_error(
                "EpGraphSupportInfo_AddNodesToFuse failed: group contained a null node; fix the plugin claim list",
            );
        }
        group.push(node_from_ptr(node).id);
    }
    let support = support_from_ptr(support);
    if unsafe { options.as_ref() }.is_some_and(|options| {
        options.ort_version_supported >= 23 && options.drop_constant_initializers
    }) {
        support.initializer_owned_groups.push(group.clone());
    }
    support.fused_groups.push(group);
    ptr::null_mut()
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Node, static_shape};

    #[test]
    fn compute_status_preserves_raw_failure_without_classifying_capacity() {
        let path = Path::new("/test/provider.dylib");
        assert!(check_compute_status(path, 7, ptr::null_mut()).is_ok());
        for code in [ort::ORT_INVALID_ARGUMENT, ort::ORT_ENGINE_ERROR, 12345] {
            let message =
                CString::new("out of memory: backend detail, not a replay guarantee").unwrap();
            // SAFETY: callback borrows a live NUL-terminated message and returns
            // a host-owned status consumed exactly once below.
            let status = unsafe { host_create_status(code, message.as_ptr()) };
            let error = check_compute_status(path, 7, status).unwrap_err();
            let rendered = error.to_string();
            match error {
                EpError::PluginExecutionFailed {
                    path: actual_path,
                    fusion_index,
                    code: actual_code,
                    message: actual_message,
                } => {
                    assert_eq!(actual_path, path);
                    assert_eq!(fusion_index, 7);
                    assert_eq!(actual_code, code);
                    assert_eq!(actual_message, message.to_str().unwrap());
                }
                other => panic!("raw plugin execution status lost: {other}"),
            }
            assert!(rendered.contains("/test/provider.dylib"));
            assert!(rendered.contains("subgraph 7"));
            assert!(rendered.contains(&format!("ORT error code {code}")));
            assert!(rendered.contains("backend device diagnostics"));
        }
    }

    // The same C callbacks must describe a CPU tensor in either host. Each
    // handle stays within the API table that created it.
    fn assert_cpu_memory_descriptor(api: &ort::OrtApi, value: *const ort::OrtValue) {
        unsafe {
            let ep_api = &*api.GetEpApi.unwrap()();
            let mut info = ptr::null();
            assert!(api.GetTensorMemoryInfo.unwrap()(value, &mut info).is_null());
            assert!(!info.is_null());
            let device = ep_api.Value_GetMemoryDevice.unwrap()(value);
            let info_device = ep_api.MemoryInfo_GetMemoryDevice.unwrap()(info);
            assert!(!device.is_null() && !info_device.is_null());
            assert!(ep_api.MemoryDevice_AreEqual.unwrap()(device, info_device));
            assert_eq!(
                ep_api.MemoryDevice_GetDeviceType.unwrap()(device),
                ort::OrtMemoryInfoDeviceType_CPU
            );
            assert_eq!(
                ep_api.MemoryDevice_GetMemoryType.unwrap()(device),
                ort::OrtDeviceMemoryType_DEFAULT
            );
            assert_eq!(ep_api.MemoryDevice_GetDeviceId.unwrap()(device), 0);
            assert_eq!(ep_api.MemoryDevice_GetVendorId.unwrap()(device), 0);
        }
    }

    #[test]
    fn host_ort_ep_memory_queries_match_tensor_memory_info() {
        let value = tensor_size_value(HostOrtValueStorage::Owned(vec![]));
        let api = unsafe { &*ort_api() };
        assert_cpu_memory_descriptor(api, ptr::from_ref(&value).cast());
        let ep_api = unsafe { &*api.GetEpApi.unwrap()() };
        unsafe {
            assert!(ep_api.Value_GetMemoryDevice.unwrap()(ptr::null()).is_null());
            assert!(ep_api.MemoryInfo_GetMemoryDevice.unwrap()(ptr::null()).is_null());
            assert!(!ep_api.MemoryDevice_AreEqual.unwrap()(
                ptr::null(),
                ptr::null()
            ));
        }
    }

    #[test]
    #[ignore = "requires the pinned upstream ONNX Runtime shared library"]
    fn upstream_ort_ep_memory_queries_match_tensor_memory_info() {
        let runtime = onnx_runtime_ort_testkit::ort_test_process().unwrap();
        let api = unsafe { &*runtime.api() };
        unsafe {
            let mut allocator = ptr::null_mut();
            assert!(api.GetAllocatorWithDefaultOptions.unwrap()(&mut allocator).is_null());
            let mut value = ptr::null_mut();
            let dims = [0i64];
            assert!(
                api.CreateTensorAsOrtValue.unwrap()(
                    allocator,
                    dims.as_ptr(),
                    dims.len(),
                    DataType::Uint8.to_onnx() as _,
                    &mut value,
                )
                .is_null()
            );
            assert_cpu_memory_descriptor(api, value);
            api.ReleaseValue.unwrap()(value);
        }
    }

    fn tensor_size_value(storage: HostOrtValueStorage) -> HostOrtValue {
        HostOrtValue {
            // Deliberately different geometry: the size callback must expose
            // actual storage so its caller can detect a short/malformed tensor.
            tensor: HostTensorTypeAndShapeInfo::concrete(DataType::Uint8, &[100]).unwrap(),
            storage,
        }
    }
    fn tensor_size(value: &HostOrtValue) -> usize {
        let mut size = usize::MAX;
        let api = unsafe { &*ort_api() };
        let status = unsafe {
            api.GetTensorSizeInBytes.unwrap()((value as *const HostOrtValue).cast(), &mut size)
        };
        assert!(status.is_null());
        size
    }

    #[test]
    fn tensor_size_uses_owned_borrowed_and_retained_view_extents() {
        let mut owned = Vec::with_capacity(64);
        owned.extend([1, 2, 3, 4, 5]);
        assert_eq!(
            tensor_size(&tensor_size_value(HostOrtValueStorage::Owned(owned))),
            5
        );
        // A size query must not read the payload, even for a borrowed view.
        assert_eq!(
            tensor_size(&tensor_size_value(HostOrtValueStorage::Borrowed {
                ptr: std::ptr::dangling_mut::<u8>().cast(),
                len: 9,
            })),
            9
        );
        #[derive(Debug)]
        struct Span {
            owner: Arc<Vec<u8>>,
            range: std::ops::Range<usize>,
        }
        impl onnx_runtime_ir::TensorByteStorage for Span {
            fn as_bytes(&self) -> &[u8] {
                &self.owner[self.range.clone()]
            }
        }
        let original = Arc::new(vec![0; 64]);
        let bytes = onnx_runtime_ir::TensorBytes::from_storage(Span {
            owner: original.clone(),
            range: 13..19,
        });
        assert_eq!(
            tensor_size(&tensor_size_value(HostOrtValueStorage::Retained(bytes))),
            6
        );
        assert_eq!(original.len(), 64);
        let packed = HostOrtValue {
            tensor: HostTensorTypeAndShapeInfo::concrete(DataType::Int4, &[7]).unwrap(),
            storage: HostOrtValueStorage::Owned(vec![0; 4]),
        };
        assert_eq!(tensor_size(&packed), 4);
        for storage in [
            HostOrtValueStorage::Owned(Vec::new()),
            HostOrtValueStorage::Borrowed {
                ptr: ptr::null_mut(),
                len: 0,
            },
            HostOrtValueStorage::Retained(Vec::<u8>::new().into()),
        ] {
            assert_eq!(tensor_size(&tensor_size_value(storage)), 0);
        }
    }

    #[test]
    fn tensor_size_is_available_on_actual_compute_input_subviews_before_data() {
        let source = [11u8, 22, 33, 44, 55, 66];
        let shape = [2usize];
        let stride = [1i64];
        let inputs = [TensorView::new(
            crate::DevicePtr(source.as_ptr().cast()),
            DataType::Uint8,
            &shape,
            &stride,
            onnx_runtime_ir::DeviceId::cpu(),
        )
        .with_byte_offset(3)];
        let mut outputs: [TensorMut<'_>; 0] = [];
        let context = HostKernelContext::new(&inputs, &mut outputs).unwrap();
        let api = unsafe { &*ort_api() };
        let raw = (&context as *const HostKernelContext).cast();
        let mut input = ptr::null();
        let mut size = usize::MAX;
        unsafe {
            assert!(api.KernelContext_GetInput.unwrap()(raw, 0, &mut input).is_null());
            // Size first: neither GetTensorData nor a payload read is needed.
            assert!(api.GetTensorSizeInBytes.unwrap()(input, &mut size).is_null());
            assert_eq!(size, 2);
            let mut data = ptr::null();
            assert!(api.GetTensorData.unwrap()(input, &mut data).is_null());
            assert_eq!(data, source.as_ptr().add(3).cast());
        }
    }

    #[test]
    fn tensor_size_rejects_null_arguments_and_strings_with_actionable_status() {
        let api = unsafe { &*ort_api() };
        let numeric = tensor_size_value(HostOrtValueStorage::Owned(vec![1]));
        let strings = tensor_size_value(HostOrtValueStorage::Strings(vec![b"abc".to_vec()]));
        let mut size = usize::MAX;
        // Reuse one raw pointer: creating a second exclusive reference while
        // building this case array would invalidate the first case's pointer.
        let output = &raw mut size;
        for (value, out, message) in [
            (ptr::null(), output, "tensor value is null"),
            (
                (&numeric as *const HostOrtValue).cast(),
                ptr::null_mut(),
                "output pointer is null",
            ),
            (
                (&strings as *const HostOrtValue).cast(),
                output,
                "does not support string tensors",
            ),
        ] {
            let status = unsafe { api.GetTensorSizeInBytes.unwrap()(value, out) };
            assert!(!status.is_null());
            let detail =
                unsafe { CStr::from_ptr(api.GetErrorMessage.unwrap()(status)) }.to_string_lossy();
            assert!(detail.contains(message), "{detail}");
            unsafe { api.ReleaseStatus.unwrap()(status) };
        }
        assert_eq!(size, 0);
    }

    #[test]
    fn tensor_size_fences_storage_owner_panics() {
        #[derive(Debug)]
        struct PanickingStorage;
        impl onnx_runtime_ir::TensorByteStorage for PanickingStorage {
            fn as_bytes(&self) -> &[u8] {
                panic!("injected retained byte owner query");
            }
        }
        let value = tensor_size_value(HostOrtValueStorage::Retained(
            onnx_runtime_ir::TensorBytes::from_storage(PanickingStorage),
        ));
        let mut size = usize::MAX;
        let api = unsafe { &*ort_api() };
        let status = unsafe {
            api.GetTensorSizeInBytes.unwrap()((&value as *const HostOrtValue).cast(), &mut size)
        };
        assert!(!status.is_null());
        let detail =
            unsafe { CStr::from_ptr(api.GetErrorMessage.unwrap()(status)) }.to_string_lossy();
        assert!(
            detail.contains("GetTensorSizeInBytes") && detail.contains("panicked"),
            "{detail}"
        );
        assert_eq!(size, 0);
        unsafe { api.ReleaseStatus.unwrap()(status) };
    }

    #[test]
    fn mapped_fixed_compute_slots_preserve_compile_order_readonly_storage_and_owner() {
        #[derive(Debug)]
        struct CandidateBytes {
            bytes: Vec<u8>,
            region: onnx_runtime_ir::ExternalMmapRegion,
            dropped: Arc<AtomicUsize>,
        }
        impl onnx_runtime_ir::TensorByteStorage for CandidateBytes {
            fn as_bytes(&self) -> &[u8] {
                &self.bytes
            }
            fn external_mmap_region(&self) -> Option<onnx_runtime_ir::ExternalMmapRegion> {
                Some(self.region)
            }
        }
        impl Drop for CandidateBytes {
            fn drop(&mut self) {
                self.dropped.fetch_add(1, Ordering::SeqCst);
            }
        }
        let inline = HostInitializer::numeric(
            HostTensorTypeAndShapeInfo::concrete(DataType::Uint8, &[4]).unwrap(),
            vec![1u8, 2, 3, 4].into(),
        );
        assert!(HostFixedInput::from_owner(inline).unwrap().is_none());
        let strings = HostInitializer::strings(
            HostTensorTypeAndShapeInfo::concrete(DataType::String, &[1]).unwrap(),
            vec![b"text".to_vec()],
        );
        assert!(HostFixedInput::from_owner(strings).unwrap().is_none());
        for (offset, len, shape) in [(64, 3, 4), (usize::MAX, 4, 4), (64, 4, 5)] {
            let owner = HostInitializer::numeric(
                HostTensorTypeAndShapeInfo::concrete(DataType::Uint8, &[shape]).unwrap(),
                onnx_runtime_ir::TensorBytes::from_storage(CandidateBytes {
                    bytes: vec![1, 2, 3, 4],
                    region: onnx_runtime_ir::ExternalMmapRegion {
                        mapping_id: 17,
                        offset,
                        len,
                    },
                    dropped: Arc::new(AtomicUsize::new(0)),
                }),
            );
            assert!(
                HostFixedInput::from_owner(owner).is_err(),
                "invalid region/shape {offset}/{len}/{shape}"
            );
        }
        for (shape, bytes) in [
            (vec![2], vec![1u8, 2, 99, 99]),
            (vec![i64::MAX as usize, 3, 0], Vec::new()),
        ] {
            let len = bytes.len();
            let owner = HostInitializer::numeric(
                HostTensorTypeAndShapeInfo::concrete(DataType::Uint8, &shape).unwrap(),
                onnx_runtime_ir::TensorBytes::from_storage(CandidateBytes {
                    bytes,
                    region: onnx_runtime_ir::ExternalMmapRegion {
                        mapping_id: 17,
                        offset: 64,
                        len,
                    },
                    dropped: Arc::new(AtomicUsize::new(0)),
                }),
            );
            let fixed = HostFixedInput::from_owner(owner)
                .unwrap()
                .expect("padding and empty logical views preserve mapped fixed binding");
            assert_eq!(fixed.view().shape, shape);
            assert!(fixed.view().byte_size() <= len);
            assert_eq!(fixed.region.len, len);
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        // This descriptor tests only candidate transport. It grants no source
        // authority; actual SourceCatalog certification remains a separate API.
        let region = onnx_runtime_ir::ExternalMmapRegion {
            mapping_id: 17,
            offset: 64,
            len: 4,
        };
        let bytes = onnx_runtime_ir::TensorBytes::from_storage(CandidateBytes {
            bytes: 2f32.to_le_bytes().to_vec(),
            region,
            dropped: dropped.clone(),
        });
        let original = bytes.as_ptr();
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 29);
        let x = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(1)]);
        let y = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(1)]);
        graph.add_input(x);
        graph.add_input(y);
        let w = graph.create_named_value("w", DataType::Float32, vec![Dim::Static(1)]);
        graph.set_initializer(
            w,
            onnx_runtime_ir::WeightRef::Inline(Arc::new(onnx_runtime_ir::TensorData {
                name: None,
                dtype: DataType::Float32,
                dims: vec![1],
                data: bytes,
                strings: Arc::new(Vec::new()),
            })),
        );
        let inline = graph.create_named_value("inline", DataType::Float32, vec![Dim::Static(1)]);
        graph.set_initializer(
            inline,
            onnx_runtime_ir::WeightRef::Inline(Arc::new(onnx_runtime_ir::TensorData::from_raw(
                DataType::Float32,
                vec![1],
                4f32.to_le_bytes().to_vec(),
            ))),
        );
        let a = graph.create_value(DataType::Float32, vec![Dim::Static(1)]);
        let b = graph.create_value(DataType::Float32, vec![Dim::Static(1)]);
        let out = graph.create_value(DataType::Float32, vec![Dim::Static(1)]);
        let nodes = vec![
            graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(w)], vec![a])),
            graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(a), Some(y)], vec![b])),
            graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(b), Some(inline)],
                vec![out],
            )),
        ];
        graph.add_output(out);
        let mut claim = SubgraphClaim {
            ep_id: EpId(0),
            node_ids: nodes,
            input_values: vec![x, inline, w, y],
            output_values: vec![out],
            meta_def: None,
        };
        let mut host = HostGraph::new_for_claim(&graph, &claim, None, None).unwrap();
        let (compiled, bindings) = host.bind_complete_claim(&graph, &mut claim).unwrap();
        assert_eq!(claim.input_values, vec![x, y]);
        assert_eq!(compiled.input_values, vec![x, w, y]);
        let fused = HostNode::fused(&graph, &compiled, 0).unwrap();
        assert_eq!(fused.inputs.len(), 3);
        let ComputeInputBinding::Fixed(fixed) = &bindings[1] else {
            panic!("fixed source slot lost")
        };
        let weak = Arc::downgrade(&fixed.owner);
        assert_eq!(fixed.view().data.0.cast::<u8>(), original);
        assert_eq!(fixed.view().byte_offset, 0);
        assert_eq!(
            fixed.view().backing,
            crate::TensorBacking::ExternalMmap(region)
        );
        drop(fused);
        drop(host);
        drop(graph);
        assert_eq!(dropped.load(Ordering::SeqCst), 0);
        let x = [1f32];
        let y = [3f32];
        let shape = [1];
        let strides = [1];
        let caller = [
            TensorView::new(
                crate::DevicePtr(x.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                onnx_runtime_ir::DeviceId::cpu(),
            ),
            TensorView::new(
                crate::DevicePtr(y.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                onnx_runtime_ir::DeviceId::cpu(),
            ),
        ];
        for dynamic in [false, true] {
            let context = if dynamic {
                HostKernelContext::dynamic_with_bindings(
                    &caller,
                    &[DataType::Float32],
                    &[true],
                    &bindings,
                )
                .unwrap()
            } else {
                HostKernelContext::new_with_bindings(&caller, &mut [], &bindings).unwrap()
            };
            assert_eq!(context.input_views.len(), 3);
            assert_eq!(
                context.inputs.len(),
                2,
                "fixed slots borrow cold OrtValues instead of adding per-Compute Host values"
            );
            assert_eq!(
                context.input_views.get(1).unwrap().data.0.cast::<u8>(),
                original
            );
            assert!(context.input_views.get(3).is_none());
            for (index, expected) in [1f32, 2f32, 3f32].into_iter().enumerate() {
                let mut input = ptr::null();
                assert!(
                    unsafe {
                        host_kernel_context_get_input(
                            (&context as *const HostKernelContext).cast(),
                            index,
                            &mut input,
                        )
                    }
                    .is_null()
                );
                let value = ort_value_from_ptr(input);
                assert_eq!(
                    unsafe { value.data_ptr().cast::<f32>().read_unaligned() },
                    expected
                );
                if index == 1 {
                    assert!(matches!(value.storage, HostOrtValueStorage::Retained(_)));
                    let mut mutable = std::ptr::dangling_mut::<u8>().cast();
                    let status =
                        unsafe { host_get_tensor_mutable_data(input.cast_mut(), &mut mutable) };
                    assert!(!status.is_null());
                    assert!(mutable.is_null());
                    release_status(status);
                }
            }
            assert_eq!(dropped.load(Ordering::SeqCst), 0);
        }
        assert!(weak.upgrade().is_some());
        drop(bindings);
        assert!(weak.upgrade().is_none());
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
    }

    struct ColdResolver(
        Arc<onnx_runtime_loader::WeightStore>,
        std::sync::atomic::AtomicUsize,
    );
    impl onnx_runtime_ir::graph_rewrite::InitializerResolver for ColdResolver {
        fn bytes<'a>(&'a self, weight: &'a onnx_runtime_ir::WeightRef) -> Option<&'a [u8]> {
            self.0.bytes(weight)
        }
        fn retained_bytes(
            &self,
            weight: &onnx_runtime_ir::WeightRef,
        ) -> Option<onnx_runtime_ir::TensorBytes> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.0.retained_bytes(weight)
        }
    }
    struct InitializerProbe {
        owner: std::sync::Weak<HostInitializer>,
        pointer: usize,
        valid: std::sync::atomic::AtomicBool,
        events: Mutex<Vec<&'static str>>,
    }
    impl InitializerProbe {
        fn record(&self, event: &'static str) {
            let valid = self.owner.upgrade().is_some_and(|value| {
                value.data_ptr() as usize == self.pointer
                    && value.byte_len() == 4
                    && unsafe { std::slice::from_raw_parts(value.data_ptr().cast::<u8>(), 4) }
                        == [1, 2, 3, 4]
            });
            self.valid.fetch_and(valid, Ordering::SeqCst);
            self.events.lock().unwrap().push(event);
        }
    }
    #[repr(C)]
    struct InitializerFactory {
        base: ort::OrtEpFactory,
        probe: Arc<InitializerProbe>,
    }
    #[repr(C)]
    struct InitializerEp {
        base: ort::OrtEp,
        probe: Arc<InitializerProbe>,
    }
    unsafe extern "C" fn initializer_release_factory(
        raw: *mut ort::OrtEpFactory,
    ) -> ort::OrtStatusPtr {
        let factory = unsafe { Box::from_raw(raw.cast::<InitializerFactory>()) };
        factory.probe.record("factory");
        ptr::null_mut()
    }
    unsafe extern "C" fn initializer_release_ep(_: *mut ort::OrtEpFactory, raw: *mut ort::OrtEp) {
        let ep = unsafe { Box::from_raw(raw.cast::<InitializerEp>()) };
        ep.probe.record("ep");
    }
    unsafe extern "C" fn initializer_release_infos(
        raw: *mut ort::OrtEp,
        infos: *mut *mut ort::OrtNodeComputeInfo,
        len: usize,
    ) {
        unsafe {
            (&*raw.cast::<InitializerEp>()).probe.record("infos");
            for &info in std::slice::from_raw_parts(infos, len) {
                drop(Box::from_raw(info));
            }
        }
    }
    unsafe extern "C" fn initializer_create_state(
        _: *mut ort::OrtNodeComputeInfo,
        context: *mut ort::OrtNodeComputeContext,
        _: *mut *mut c_void,
    ) -> ort::OrtStatusPtr {
        let ep = unsafe { &*ort_ep_api() };
        let name = unsafe { ep.NodeComputeContext_NodeName.unwrap()(context) };
        if name.is_null() || unsafe { CStr::from_ptr(name) } != c"native_plugin_fused_0" {
            status_error("CreateState fixture expected the compiled fused-node name")
        } else {
            ptr::null_mut()
        }
    }
    unsafe extern "C" fn initializer_compute(
        _: *mut ort::OrtNodeComputeInfo,
        _: *mut c_void,
        _: *mut ort::OrtKernelContext,
    ) -> ort::OrtStatusPtr {
        ptr::null_mut()
    }
    unsafe extern "C" fn initializer_release_state(
        _: *mut ort::OrtNodeComputeInfo,
        state: *mut c_void,
    ) {
        let probe = unsafe { Box::from_raw(state.cast::<Arc<InitializerProbe>>()) };
        probe.record("state");
    }
    #[test]
    #[cfg_attr(
        miri,
        ignore = "requires OS file mappings or the native dynamic loader; exercised by native unit and callback tests"
    )]
    fn cold_initializer_owners_survive_model_projection_and_all_runtime_release_callbacks() {
        use super::super::runtime::{PluginKernelShared, PluginRuntime};
        use onnx_runtime_ir::{TensorData, WeightRef};
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
        };
        for external in [false, true] {
            let manager = ProcessMemoryManager::new().unwrap();
            let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                1024,
                0,
            )));
            let authority = manager
                .register_authority(
                    DeviceKey::HOST,
                    "cold actual books",
                    Arc::new(()),
                    books.clone(),
                )
                .unwrap();
            let domain = crate::resources::ResourceDomain::new(&manager);
            let funding = domain
                .register_funding(authority, "cold original maps")
                .unwrap();
            let token = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path =
                std::env::temp_dir().join(format!("nxrt-cold-{}-{token}.bin", std::process::id()));
            let unused_path = path.with_extension("unused");
            std::fs::write(&path, [0, 0, 1u8, 2, 3, 4, 0, 0]).unwrap();
            std::fs::write(&unused_path, [9u8; 8]).unwrap();
            let mut store = onnx_runtime_loader::WeightStore::with_mapping_admission(Arc::new(
                crate::sources::ResourceMappingAdmission::new(funding).unwrap(),
            ));
            store.map_external(&path).unwrap();
            store.map_external(&unused_path).unwrap();
            let weight = if external {
                WeightRef::External {
                    path: path.clone(),
                    offset: 2,
                    length: 4,
                    dtype: DataType::Uint8,
                    dims: vec![4],
                }
            } else {
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Uint8,
                    vec![4],
                    vec![1, 2, 3, 4],
                )))
            };
            let pointer = store.retained_bytes(&weight).unwrap().as_ptr() as usize;
            let mut graph = Graph::new();
            graph.opset_imports.insert(String::new(), 29);
            let x = graph.create_named_value("x", DataType::Uint8, static_shape([4]));
            graph.add_input(x);
            let w = graph.create_named_value("w", DataType::Uint8, static_shape([4]));
            graph.initializers.insert(w, weight);
            let z = graph.create_named_value("z", DataType::Uint8, static_shape([4]));
            graph.add_output(z);
            let unused = graph.create_named_value("unused", DataType::Uint8, static_shape([4]));
            graph.initializers.insert(
                unused,
                WeightRef::External {
                    path: unused_path.clone(),
                    offset: 0,
                    length: 4,
                    dtype: DataType::Uint8,
                    dims: vec![4],
                },
            );
            let other = graph.create_named_value("other", DataType::Uint8, static_shape([4]));
            graph.add_output(other);
            graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(w)], vec![z]));
            graph.insert_node(Node::new(
                NodeId(1),
                "Add",
                vec![Some(x), Some(unused)],
                vec![other],
            ));
            let resolver = ColdResolver(Arc::new(store), Default::default());
            let host = HostGraph::new(&graph, Some(domain.clone()), Some(&resolver)).unwrap();
            let claim = SubgraphClaim {
                ep_id: EpId(0),
                node_ids: vec![NodeId(0)],
                input_values: vec![x],
                output_values: vec![z],
                meta_def: None,
            };
            let claimed =
                HostGraph::new_for_claim(&graph, &claim, Some(domain.clone()), Some(&resolver))
                    .unwrap();
            let reads = || resolver.1.load(std::sync::atomic::Ordering::Relaxed);
            assert_eq!(reads(), 0);
            let mut first = ptr::null();
            let mut second = ptr::null();
            let initializer = value_ptr(&claimed.values[&w]);
            assert!(
                unsafe { host_value_info_get_initializer_value(initializer, &mut first) }.is_null()
            );
            assert!(
                unsafe { host_value_info_get_initializer_value(initializer, &mut second) }
                    .is_null()
            );
            assert!(!first.is_null());
            assert_eq!(first, second);
            assert_eq!(ort_value_from_ptr(first).data_ptr() as usize, pointer);
            assert_eq!(reads(), usize::from(external));
            if external {
                let missing = HostGraph::new_for_claim(&graph, &claim, None, None).unwrap();
                let initializer = value_ptr(&missing.values[&w]);
                let status =
                    unsafe { host_value_info_get_initializer_value(initializer, &mut second) };
                assert!(!status.is_null());
                assert!(second.is_null());
                let error =
                    check_status(std::path::Path::new("fixture"), "Compile", status).unwrap_err();
                assert!(
                    error.to_string().contains("no retained original backing"),
                    "{error}"
                );
            }
            let fixed = claimed.fixed_compute_input(w).unwrap();
            if external {
                let fixed = fixed.expect("original external initializer is a fixed compute input");
                let view = fixed.view();
                assert_eq!(view.data.0 as usize, pointer);
                assert_eq!(
                    view.backing,
                    crate::TensorBacking::ExternalMmap(fixed.region)
                );
                assert_eq!(fixed.region.offset, 2);
                assert_eq!(fixed.region.len, 4);
                let resources = crate::resources::ExecutionResources::new(domain, vec![])
                    .unwrap()
                    .with_initializer_sources(resolver.0.retained_external_mappings())
                    .unwrap();
                let source = resources.input_source(&view).unwrap().unwrap();
                assert_eq!(source.offset(), 2);
                assert_eq!(source.len(), 4);
                assert_eq!(source.backing_bytes().len(), 8);
            } else {
                assert!(fixed.is_none());
            }
            let mut owners = Vec::new();
            claimed.retain_initializer_owners(&mut owners);
            assert_eq!(
                owners.len(),
                1,
                "unclaimed file owners must not escape compilation"
            );
            assert_eq!(
                owners[0].data_ptr() as usize,
                pointer,
                "projection must retain original bytes without copy or remap"
            );
            assert!(matches!(
                owners[0].storage,
                HostOrtValueStorage::Retained(_)
            ));
            let probe = Arc::new(InitializerProbe {
                owner: Arc::downgrade(&owners[0]),
                pointer,
                valid: std::sync::atomic::AtomicBool::new(true),
                events: Mutex::new(Vec::new()),
            });
            let mut factory = Box::new(InitializerFactory {
                base: unsafe { std::mem::zeroed() },
                probe: probe.clone(),
            });
            factory.base.ReleaseEp = Some(initializer_release_ep);
            let mut ep = Box::new(InitializerEp {
                base: unsafe { std::mem::zeroed() },
                probe: probe.clone(),
            });
            ep.base.ReleaseNodeComputeInfos = Some(initializer_release_infos);
            let infos: Vec<_> = (0..2)
                .map(|_| {
                    Box::into_raw(Box::new(unsafe {
                        std::mem::zeroed::<ort::OrtNodeComputeInfo>()
                    }))
                })
                .collect();
            let runtime = Arc::new(PluginRuntime {
                initializer_owners: owners,
                path: "cold-fixture".into(),
                lib: super::super::code::NativeCodeImage::current_process(),
                factory: Box::into_raw(factory).cast(),
                ep: Box::into_raw(ep).cast(),
                release_factory: Some(initializer_release_factory),
                compute_infos: infos.clone(),
                registered_device: None,
                device: None,
            });
            let (provider, _) = scratch_provider(1024);
            let kernels: Vec<_> = infos
                .into_iter()
                .enumerate()
                .map(|(index, info)| {
                    Arc::new(PluginKernelShared {
                        runtime: runtime.clone(),
                        info,
                        semantic_state: super::super::semantic_state::Declaration::Unknown(
                            "test plugin has no semantic declaration".into(),
                        ),
                        create_state: initializer_create_state,
                        compute_context: HostNode::fused(&graph, &claim, index)
                            .unwrap()
                            .compute_context(),
                        compute: initializer_compute,
                        release_state: Some(initializer_release_state),
                        states: Mutex::new(HashMap::from([(
                            std::thread::current().id(),
                            Box::into_raw(Box::new(probe.clone())).cast(),
                        )])),
                        index,
                        calls: std::sync::atomic::AtomicU64::new(0),
                        device_label: Arc::from("fixture"),
                        dynamic_output_dtypes: None,
                        host_provider: provider.clone(),
                        resource_domain: None,
                        scratch_peak: Arc::new(AtomicUsize::new(0)),
                        input_bindings: Vec::new(),
                        device_contract: None,
                    })
                })
                .collect();
            let mut state = ptr::null_mut();
            check_status(
                Path::new("cold-fixture"),
                "CreateState",
                kernels[0].call_create_state(&mut state),
            )
            .unwrap();
            drop(host);
            drop(claimed);
            drop(graph);
            drop(resolver);
            drop(runtime);
            #[cfg(unix)]
            std::fs::remove_file(&path).unwrap();
            std::fs::remove_file(&unused_path).unwrap();
            assert_eq!(
                books.used(Tier::Host),
                if external { 8 } else { 0 },
                "only the original claimed mapping remains"
            );
            let mut kernels = kernels.into_iter();
            drop(kernels.next().unwrap());
            assert!(
                probe.owner.upgrade().is_some(),
                "remaining compute info still borrows initializer storage"
            );
            drop(kernels.next().unwrap());
            drop(kernels);
            assert!(probe.owner.upgrade().is_none());
            assert!(probe.valid.load(Ordering::SeqCst));
            assert_eq!(
                *probe.events.lock().unwrap(),
                ["state", "state", "infos", "ep", "factory"]
            );
            assert_eq!(books.used(Tier::Host), 0);
            assert_eq!(manager.process_used(Tier::Host), 0);
            #[cfg(not(unix))]
            std::fs::remove_file(&path).unwrap();
        }
    }
    #[test]
    fn external_initializer_projection_without_original_owner_fails_before_any_file_io() {
        let weight = onnx_runtime_ir::WeightRef::External {
            path: "/definitely/missing/nxrt-original-source.bin".into(),
            offset: 0,
            length: 4,
            dtype: DataType::Uint8,
            dims: vec![4],
        };
        let reason = match host_ort_value_for_weight(&weight, None) {
            Ok(_) => panic!("unowned external bytes must not be remapped"),
            Err(reason) => reason,
        };
        assert!(reason.contains("retained original backing") && reason.contains("retained_bytes"));
    }

    #[test]
    fn retained_initializers_reject_short_packed_payloads_and_mutable_aliases() {
        use onnx_runtime_ir::{TensorData, WeightRef};
        for (dtype, dims, data) in [
            (DataType::Float32, vec![2], vec![0; 4]),
            (DataType::Int4, vec![3], vec![0; 1]),
        ] {
            let weight = WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, dims, data)));
            let reason = match host_ort_value_for_weight(&weight, None) {
                Err(reason) => reason,
                Ok(_) => {
                    panic!("short immutable storage must not expose an out-of-bounds ABI pointer")
                }
            };
            assert!(reason.contains("requires") && reason.contains("retained original backing"));
        }
        let weight = WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Uint8,
            vec![4],
            vec![1, 2, 3, 4],
        )));
        let owner = host_ort_value_for_weight(&weight, None).unwrap().unwrap();
        let reader = owner.clone();
        let thread = std::thread::spawn(move || {
            assert_eq!(
                unsafe { std::slice::from_raw_parts(reader.data_ptr().cast::<u8>(), 4) },
                &[1, 2, 3, 4]
            );
        });
        let mut output = std::ptr::NonNull::<c_void>::dangling().as_ptr();
        let status =
            unsafe { host_get_tensor_mutable_data(owner.as_ort_value().cast_mut(), &mut output) };
        assert!(!status.is_null());
        assert!(output.is_null());
        release_status(status);
        thread.join().unwrap();
    }

    #[test]
    fn retained_empty_initializer_accepts_overflowing_prefix_before_zero() {
        let weight =
            onnx_runtime_ir::WeightRef::Inline(Arc::new(onnx_runtime_ir::TensorData::from_raw(
                DataType::Uint8,
                vec![usize::MAX / 2, 3, 0],
                Vec::new(),
            )));
        let value = host_ort_value_for_weight(&weight, None).unwrap().unwrap();
        assert_eq!(value.byte_len(), 0);
        assert!(matches!(value.storage, HostOrtValueStorage::Retained(_)));
    }

    fn model_domain() -> crate::resources::ResourceDomain {
        use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
        let manager = ProcessMemoryManager::new().unwrap();
        let authority = manager
            .register_authority(
                onnx_runtime_memory_api::DeviceKey::HOST,
                "graph model authority",
                Arc::new(()),
                Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                    onnx_runtime_memory_api::DeviceKey::HOST,
                    0,
                    128,
                    0,
                ))),
            )
            .unwrap();
        {
            let domain = crate::resources::ResourceDomain::new(&manager);
            domain
                .register_funding(authority, "graph native resources")
                .unwrap();
            domain
        }
    }

    #[test]
    fn compute_borrows_original_provenance_and_applies_input_output_offsets_once() {
        let source = [10u8, 20, 30, 40, 50];
        let shape = [2usize];
        let stride = [1i64];
        let tag = crate::TensorBacking::ExternalMmap(crate::ExternalMmapRegion {
            mapping_id: 7,
            offset: 4096,
            len: source.len(),
        });
        let inputs = [
            TensorView::new(
                crate::DevicePtr(source.as_ptr().cast()),
                DataType::Uint8,
                &shape,
                &stride,
                onnx_runtime_ir::DeviceId::cpu(),
            )
            .with_byte_offset(1)
            .with_backing(tag),
            TensorView::absent(DataType::Uint8),
        ];
        let mut destination = [0xeeu8; 8];
        let mut outputs = [TensorMut::new(
            crate::DevicePtrMut(destination.as_mut_ptr().cast()),
            DataType::Uint8,
            &shape,
            &stride,
            onnx_runtime_ir::DeviceId::cpu(),
        )
        .with_byte_offset(3)];
        let mut context = HostKernelContext::new(&inputs, &mut outputs).unwrap();
        let InputViews::Borrowed(original) = &context.input_views else {
            panic!("ordinary inputs must borrow their original descriptor slice");
        };
        assert_eq!(
            original.as_ptr(),
            inputs.as_ptr(),
            "no extra per-input provenance allocation/copy"
        );
        assert_eq!(context.input_views.get(0).unwrap().backing, tag);
        assert_eq!(context.input_views.get(0).unwrap().byte_offset, 1);
        let api = unsafe { &*ort_api() };
        let raw = (&mut context as *mut HostKernelContext).cast();
        unsafe {
            let mut count = 0;
            assert!(api.KernelContext_GetInputCount.unwrap()(raw, &mut count).is_null());
            assert_eq!(count, 2);
            let mut input = ptr::null();
            assert!(api.KernelContext_GetInput.unwrap()(raw, 0, &mut input).is_null());
            let mut data = ptr::null();
            assert!(api.GetTensorData.unwrap()(input, &mut data).is_null());
            assert_eq!(std::slice::from_raw_parts(data.cast::<u8>(), 2), &[20, 30]);
            assert!(api.KernelContext_GetInput.unwrap()(raw, 1, &mut input).is_null());
            assert!(input.is_null(), "omitted input keeps its positional slot");
            let dims = [2i64];
            let mut output = ptr::null_mut();
            assert!(
                api.KernelContext_GetOutput.unwrap()(
                    raw,
                    0,
                    dims.as_ptr(),
                    dims.len(),
                    &mut output
                )
                .is_null()
            );
            let mut writable = ptr::null_mut();
            assert!(api.GetTensorMutableData.unwrap()(output, &mut writable).is_null());
            *writable.cast::<u8>() = 77;
            *writable.cast::<u8>().add(1) = 88;
        }
        drop(context);
        assert_eq!(destination, [0xee, 0xee, 0xee, 77, 88, 0xee, 0xee, 0xee]);
    }

    #[test]
    fn status_code_and_message_are_readable_through_public_ort_api() {
        let api = unsafe { &*ort_api() };
        unsafe {
            let status = api.CreateStatus.unwrap()(
                ort::ORT_INVALID_ARGUMENT,
                c"native arena has no prepared Step scope; prepare resources before execution"
                    .as_ptr(),
            );
            assert_eq!(api.GetErrorCode.unwrap()(status), ort::ORT_INVALID_ARGUMENT);
            let text = api.GetErrorMessage.unwrap()(status);
            assert_eq!(
                CStr::from_ptr(text).to_str().unwrap(),
                "native arena has no prepared Step scope; prepare resources before execution"
            );
            assert_eq!(text, api.GetErrorMessage.unwrap()(status));
            api.ReleaseStatus.unwrap()(status);
            api.ReleaseStatus.unwrap()(ptr::null_mut());
            assert_eq!(
                api.GetErrorCode.unwrap()(ptr::null()),
                ort::ORT_INVALID_ARGUMENT
            );
            assert!(!api.GetErrorMessage.unwrap()(ptr::null()).is_null());
        }
    }

    #[test]
    fn live_unnamed_values_have_unique_stable_ort_identities_across_claims() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 29);
        let x = graph.create_named_value("__nxrt_value_1", DataType::Float32, static_shape([2]));
        let middle = graph.create_value(DataType::Float32, static_shape([2]));
        let y = graph.create_named_value("", DataType::Float32, static_shape([2]));
        graph.add_input(x);
        let first = graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(x), Some(x)],
            vec![middle],
        ));
        let last = graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(middle)],
            vec![y],
        ));
        graph.add_output(y);
        let claim = SubgraphClaim {
            ep_id: EpId(0),
            node_ids: vec![first, last],
            input_values: vec![x],
            output_values: vec![y],
            meta_def: None,
        };
        let domain = model_domain();
        let host = HostGraph::new(&graph, Some(domain.clone()), None).unwrap();
        let selected =
            HostGraph::new_for_claim(&graph, &claim, host.resource_domain.clone(), None).unwrap();
        assert!(domain.is_same_domain(host.resource_domain.as_ref().unwrap()));
        assert!(domain.is_same_domain(selected.resource_domain.as_ref().unwrap()));
        let fused = HostNode::fused(&graph, &claim, 0).unwrap();
        let names: HashSet<_> = host
            .values
            .values()
            .map(|value| value.name.as_c_str())
            .collect();
        assert_eq!(names.len(), 3);
        assert!(names.iter().all(|name| !name.is_empty()));
        assert_eq!(host.values[&x].name, c"__nxrt_value_1");
        for id in [x, middle, y] {
            assert_eq!(host.values[&id].name, selected.values[&id].name);
        }
        // SAFETY: fused owns these boundary descriptors throughout this scope.
        unsafe {
            assert_eq!(
                (*fused.inputs[0].cast::<HostValueInfo>()).name,
                host.values[&x].name
            );
            assert_eq!(
                (*fused.outputs[0].cast::<HostValueInfo>()).name,
                host.values[&y].name
            );
            assert_eq!(
                (*host.nodes[1].inputs[0].cast::<HostValueInfo>()).name,
                host.values[&middle].name
            );
        }
        assert!(
            graph.value(middle).name.is_none(),
            "ABI naming must not mutate source IR"
        );
        assert_eq!(graph.value(y).name.as_deref(), Some(""));
    }

    #[test]
    fn empty_named_values_bind_by_id_instead_of_aliasing_the_last_empty_name() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 29);
        let x = graph.create_named_value("", DataType::Float32, static_shape([1]));
        let y = graph.create_named_value("", DataType::Float32, static_shape([1]));
        let z = graph.create_value(DataType::Float32, static_shape([1]));
        graph.add_input(x);
        graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![y]));
        graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(y)], vec![z]));
        graph.add_output(z);
        let host = HostGraph::new(&graph, None, None).unwrap();
        assert_eq!(host.nodes[0].inputs[0], value_ptr(&host.values[&x]));
        assert_eq!(host.nodes[1].inputs[0], value_ptr(&host.values[&y]));
        assert_ne!(host.values[&x].name, host.values[&y].name);
    }

    #[test]
    fn anonymous_scope_values_do_not_shadow_names_captured_by_nested_bodies() {
        let mut root = Graph::new();
        let outer = root.create_named_value("__nxrt_value_0", DataType::Float32, static_shape([1]));
        root.add_input(outer);
        let domain = model_domain();
        let root_host = HostGraph::new(&root, Some(domain.clone()), None).unwrap();
        let lexical = HashMap::from([(
            "__nxrt_value_0".into(),
            value_ptr(&root_host.values[&outer]),
        )]);
        let mut grandchild = Graph::new();
        let capture =
            grandchild.create_named_value("__nxrt_value_0", DataType::Float32, static_shape([1]));
        let result = grandchild.create_value(DataType::Float32, static_shape([1]));
        grandchild.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(capture)],
            vec![result],
        ));
        grandchild.add_output(result);
        let mut child = Graph::new();
        child.opset_imports.insert(String::new(), 29);
        let anonymous = child.create_value(DataType::Float32, static_shape([1]));
        child.add_input(anonymous);
        let condition = child.create_named_value("condition", DataType::Bool, static_shape([]));
        child.add_input(condition);
        let output = child.create_value(DataType::Float32, static_shape([1]));
        let owner = child.insert_node(Node::new(
            NodeId(0),
            "If",
            vec![Some(condition)],
            vec![output],
        ));
        child
            .subgraphs
            .insert((owner, "then_branch".into()), grandchild.clone());
        child
            .subgraphs
            .insert((owner, "else_branch".into()), grandchild);
        child.add_output(output);
        let child_host = HostGraph::new_with_order(
            &child,
            child.topological_order().unwrap(),
            child.inputs.clone(),
            child.outputs.clone(),
            1,
            HostGraphScope {
                initializer_resolver: None,
                opsets: &root.opset_imports,
                values: &lexical,
                ir_version: None,
                model_metadata: root.model_metadata_props.clone(),
                resource_domain: root_host.resource_domain.clone(),
            },
        )
        .unwrap();
        assert!(domain.is_same_domain(child_host.resource_domain.as_ref().unwrap()));
        assert_eq!(child_host.nodes[0].subgraphs.len(), 2);
        for (_, nested) in &child_host.nodes[0].subgraphs {
            assert!(domain.is_same_domain(nested.resource_domain.as_ref().unwrap()));
        }
        assert_ne!(
            child_host.values[&anonymous].name,
            root_host.values[&outer].name
        );
        assert_eq!(
            child_host.nodes[0].implicit_inputs,
            [value_ptr(&root_host.values[&outer])]
        );
    }

    #[test]
    fn duplicate_named_values_fail_before_plugin_topology_can_be_aliased() {
        let mut graph = Graph::new();
        graph.create_named_value("same", DataType::Float32, static_shape([1]));
        graph.create_named_value("same", DataType::Float32, static_shape([1]));
        let reason = HostGraph::new(&graph, None, None).err().unwrap();
        assert!(reason.contains("duplicate value name \"same\""), "{reason}");
    }

    #[test]
    fn model_metadata_callbacks_preserve_owner_lookup_and_allocator_contracts() {
        let mut graph = Graph::new();
        graph.model_metadata_props = [
            ("unicode", "专家"),
            ("empty", ""),
            ("invalid", "a\0b"),
            ("duplicate", "1"),
            ("duplicate", "2"),
        ]
        .into_iter()
        .map(
            |(key, value)| onnx_runtime_ir::onnx::StringStringEntryProto {
                key: key.into(),
                value: value.into(),
            },
        )
        .collect();
        let host = HostGraph::new(&graph, None, None).unwrap();
        // SAFETY: use only this host's valid API handles; every returned status,
        // metadata owner and allocation is released by its paired callback.
        unsafe {
            let api = &*host_get_api(ort::ORT_API_VERSION);
            let mut metadata = ptr::null_mut();
            assert!(
                (api.Graph_GetModelMetadata.unwrap())(host.as_ort_graph(), &mut metadata).is_null()
            );
            drop(host);
            drop(graph);
            let mut allocator = ptr::null_mut();
            assert!((api.GetAllocatorWithDefaultOptions.unwrap())(&mut allocator).is_null());
            for (key, expected) in [
                (c"unicode", Some("专家")),
                (c"empty", Some("")),
                (c"missing", None),
            ] {
                let mut value = ptr::null_mut();
                assert!(
                    (api.ModelMetadataLookupCustomMetadataMap.unwrap())(
                        metadata,
                        allocator,
                        key.as_ptr(),
                        &mut value
                    )
                    .is_null()
                );
                if let Some(expected) = expected {
                    assert_eq!(CStr::from_ptr(value).to_str().unwrap(), expected);
                    ((*allocator).Free.unwrap())(allocator, value.cast());
                } else {
                    assert!(value.is_null());
                }
            }
            for key in [c"invalid", c"duplicate"] {
                let mut value = ptr::null_mut();
                let status = (api.ModelMetadataLookupCustomMetadataMap.unwrap())(
                    metadata,
                    allocator,
                    key.as_ptr(),
                    &mut value,
                );
                assert!(!status.is_null());
                assert!(value.is_null());
                (api.ReleaseStatus.unwrap())(status);
            }
            for bytes in [0, 1, 17, 4096] {
                let memory = ((*allocator).Alloc.unwrap())(allocator, bytes);
                assert!(!memory.is_null());
                assert_eq!(memory as usize % ABI_ALLOC_ALIGNMENT, 0);
                if bytes != 0 {
                    ptr::write_bytes(memory, 0xa5, bytes);
                }
                ((*allocator).Free.unwrap())(allocator, memory);
            }
            assert!(((*allocator).Alloc.unwrap())(allocator, usize::MAX).is_null());
            ((*allocator).Free.unwrap())(allocator, ptr::null_mut());
            (api.ReleaseModelMetadata.unwrap())(metadata);
        }
    }

    #[test]
    fn initializer_constness_uses_ir_mutability_semantics() {
        for (version, expected) in [(Some(3), true), (Some(11), false), (None, false)] {
            let mut graph = Graph::new();
            graph.ir_version = version;
            let value = graph.create_named_value("default", DataType::Float32, static_shape([1]));
            graph.add_input(value);
            graph.add_output(value);
            graph.set_initializer(
                value,
                onnx_runtime_ir::WeightRef::Inline(
                    onnx_runtime_ir::TensorData::from_raw(
                        DataType::Float32,
                        vec![1],
                        2f32.to_le_bytes().to_vec(),
                    )
                    .into(),
                ),
            );
            let host = HostGraph::new(&graph, None, None).unwrap();
            let mut constant = !expected;
            assert!(
                unsafe {
                    host_value_info_is_constant_initializer(
                        value_ptr(&host.values[&value]),
                        &mut constant,
                    )
                }
                .is_null()
            );
            assert_eq!(
                constant, expected,
                "IR {version:?} must not turn an overridable default into a cached constant"
            );
        }
    }

    #[test]
    fn graph_metadata_distinguishes_unknown_rank_scalar_and_named_symbols() {
        let mut graph = Graph::new();
        let unknown = graph.create_named_value("unknown", DataType::Float32, vec![]);
        graph.mark_value_shape_unknown(unknown);
        let scalar = graph.create_named_value("scalar", DataType::Float32, vec![]);
        let n = graph.intern_symbol("n");
        let symbolic = graph.create_named_value(
            "symbolic",
            DataType::Float32,
            vec![Dim::Symbolic(n), Dim::Static(2)],
        );
        let unknown = HostTensorTypeAndShapeInfo::for_value(&graph, graph.value(unknown)).unwrap();
        let scalar = HostTensorTypeAndShapeInfo::for_value(&graph, graph.value(scalar)).unwrap();
        let symbolic =
            HostTensorTypeAndShapeInfo::for_value(&graph, graph.value(symbolic)).unwrap();
        let pointer = |info: &HostTensorTypeAndShapeInfo| {
            (info as *const HostTensorTypeAndShapeInfo).cast::<ort::OrtTensorTypeAndShapeInfo>()
        };
        assert!(!unsafe { host_has_shape(pointer(&unknown)) });
        assert!(unsafe { host_has_shape(pointer(&scalar)) });
        let mut count = usize::MAX;
        assert!(
            unsafe { host_get_tensor_shape_element_count(pointer(&scalar), &mut count) }.is_null()
        );
        assert_eq!(count, 1);
        let error = unsafe { host_get_tensor_shape_element_count(pointer(&unknown), &mut count) };
        assert!(!error.is_null());
        release_status(error);
        let mut names = [ptr::null(); 2];
        assert!(
            unsafe { host_get_symbolic_dimensions(pointer(&symbolic), names.as_mut_ptr(), 2) }
                .is_null()
        );
        assert_eq!(unsafe { CStr::from_ptr(names[0]) }, c"n");
        assert_eq!(unsafe { CStr::from_ptr(names[1]) }, c"");
        assert_eq!(symbolic.dims, Some(vec![-1, 2]));
    }

    #[test]
    fn dynamic_plugin_outputs_allocate_once_and_reject_shape_changes() {
        let mut context = HostKernelContext::dynamic(
            &[],
            &[DataType::Float32, DataType::Float32],
            &[true, false],
        )
        .unwrap();
        let context_ptr = (&raw mut context).cast::<ort::OrtKernelContext>();
        let mut value = ptr::null_mut();
        assert!(
            unsafe {
                host_kernel_context_get_output(context_ptr, 0, [2i64].as_ptr(), 1, &mut value)
            }
            .is_null()
        );
        assert!(!value.is_null());
        assert_eq!(context.outputs[0].byte_len(), 8);
        assert!(
            unsafe {
                host_kernel_context_get_output(context_ptr, 0, [2i64].as_ptr(), 1, &mut value)
            }
            .is_null()
        );
        let error = unsafe {
            host_kernel_context_get_output(context_ptr, 0, [4i64].as_ptr(), 1, &mut value)
        };
        assert!(!error.is_null());
        release_status(error);
        assert!(
            unsafe { host_kernel_context_get_output(context_ptr, 1, ptr::null(), 0, &mut value) }
                .is_null()
        );
        assert!(value.is_null());
        let outputs = context.into_dynamic_outputs().unwrap();
        assert_eq!(outputs[0].as_ref().unwrap().shape, [2]);
        assert!(outputs[1].is_none());
        let context = HostKernelContext::dynamic(&[], &[DataType::Float32], &[true]).unwrap();
        assert!(
            context
                .into_dynamic_outputs()
                .unwrap_err()
                .to_string()
                .contains("did not allocate")
        );
    }

    #[test]
    fn caller_sized_tail_exposes_only_certified_loan_and_requires_exact_acquisition() {
        let mut compact = [0_u16; 2];
        let mut ordinary = [0_u16; 2];
        let view = |ptr: *mut u16| {
            TensorMut::new(
                crate::DevicePtrMut(ptr.cast()),
                DataType::Float16,
                &[1, 1, 2, 1],
                &[2, 2, 1, 1],
                onnx_runtime_ir::DeviceId::cpu(),
            )
        };
        let mut outputs = [
            view(compact.as_mut_ptr()).mark_compact_kv_tail(),
            view(ordinary.as_mut_ptr()),
        ];
        let mut context = HostKernelContext::new(&[], &mut outputs).unwrap();
        let ctx = (&raw mut context).cast::<ort::OrtKernelContext>();
        assert_eq!(unsafe { bound_output_extent(ctx, 0, 2) }, 2);
        assert_eq!(unsafe { bound_output_extent(ctx, 1, 2) }, -1);
        let mut value = ptr::null_mut();
        let error = unsafe {
            host_kernel_context_get_output(ctx, 0, [1_i64, 1, 3, 1].as_ptr(), 4, &mut value)
        };
        assert!(!error.is_null());
        release_status(error);
        assert!(context.require_compact_kv_outputs_acquired().is_err());
        let status = unsafe {
            host_kernel_context_get_output(ctx, 0, [1_i64, 1, 2, 1].as_ptr(), 4, &mut value)
        };
        assert!(status.is_null());
        context.require_compact_kv_outputs_acquired().unwrap();
    }

    #[test]
    fn dynamic_plugin_outputs_honor_bound_storage_and_validate_both_kinds() {
        let mut buffer = [0.0_f32; 2];
        let address = buffer.as_mut_ptr().cast();
        let mut bound = [
            Some(TensorMut::new(
                crate::DevicePtrMut(address),
                DataType::Float32,
                &[2],
                &[1],
                onnx_runtime_ir::DeviceId::cpu(),
            )),
            None,
        ];
        let mut context =
            HostKernelContext::dynamic(&[], &[DataType::Float32, DataType::Float32], &[true, true])
                .unwrap();
        context.bind_dynamic_outputs(&mut bound).unwrap();
        let context_ptr = (&raw mut context).cast::<ort::OrtKernelContext>();
        let mut value = ptr::null_mut();
        // SAFETY: each call receives a live context and the stated number of dimensions.
        let wrong = unsafe {
            host_kernel_context_get_output(context_ptr, 0, [3_i64].as_ptr(), 1, &mut value)
        };
        assert!(!wrong.is_null());
        release_status(wrong);
        assert!(
            unsafe {
                host_kernel_context_get_output(context_ptr, 0, [2_i64].as_ptr(), 1, &mut value)
            }
            .is_null()
        );
        assert!(matches!(
            context.outputs[0].storage,
            HostOrtValueStorage::Borrowed { ptr, len: 8 } if ptr == address
        ));
        assert!(
            unsafe {
                host_kernel_context_get_output(context_ptr, 1, [1_i64].as_ptr(), 1, &mut value)
            }
            .is_null()
        );
        let outputs = context.into_dynamic_outputs().unwrap();
        assert!(outputs[0].is_none());
        assert_eq!(outputs[1].as_ref().unwrap().bytes.len(), 4);

        let mut missing =
            HostKernelContext::dynamic(&[], &[DataType::Float32, DataType::Float32], &[true, true])
                .unwrap();
        missing.bind_dynamic_outputs(&mut bound).unwrap();
        assert!(
            missing
                .into_dynamic_outputs()
                .unwrap_err()
                .to_string()
                .contains("did not acquire")
        );
    }

    #[test]
    fn dynamic_plugin_get_output_handles_zero_rows_and_failed_call_retry() {
        // Each Compute owns its output context; a failed allocation is never
        // published and cannot poison the next call's storage/shape.
        for rows in [4i64, 1, 0, -1, 2] {
            let mut context =
                HostKernelContext::dynamic(&[], &[DataType::Float32], &[true]).unwrap();
            let raw = (&raw mut context).cast::<ort::OrtKernelContext>();
            let mut output = ptr::null_mut();
            let status =
                unsafe { host_kernel_context_get_output(raw, 0, [rows].as_ptr(), 1, &mut output) };
            if rows < 0 {
                assert!(!status.is_null());
                release_status(status);
                assert!(context.into_dynamic_outputs().is_err());
                continue;
            }
            assert!(status.is_null() && !output.is_null());
            let outputs = context.into_dynamic_outputs().unwrap();
            let output = outputs[0].as_ref().unwrap();
            assert_eq!(output.shape, [rows as usize]);
            assert_eq!(output.dtype, DataType::Float32);
            assert_eq!(output.bytes.len(), rows as usize * 4);
        }
    }

    #[test]
    fn dynamic_plugin_output_overflow_never_publishes_a_partial_payload() {
        let mut context = HostKernelContext::dynamic(&[], &[DataType::Float32], &[true]).unwrap();
        let raw = (&raw mut context).cast::<ort::OrtKernelContext>();
        let mut output = ptr::null_mut();
        let status = unsafe {
            host_kernel_context_get_output(raw, 0, [i64::MAX, i64::MAX].as_ptr(), 2, &mut output)
        };
        assert!(!status.is_null());
        release_status(status);
        assert!(output.is_null());
        assert_eq!(context.outputs[0].byte_len(), 0);
        assert!(context.into_dynamic_outputs().is_err());
    }

    #[test]
    fn tensor_attribute_values_own_numeric_and_string_payloads() {
        for tensor in [
            onnx_runtime_ir::TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [1f32, 2.].into_iter().flat_map(f32::to_le_bytes).collect(),
            ),
            onnx_runtime_ir::TensorData {
                name: None,
                dtype: DataType::String,
                dims: vec![2],
                data: vec![].into(),
                strings: vec![b"a\0b".to_vec(), vec![]].into(),
            },
        ] {
            let attr = HostOpAttr {
                name: c"value".into(),
                attr: Attribute::Tensor(tensor.clone()),
            };
            let mut value = ptr::null_mut();
            assert!(
                unsafe { host_tensor_attribute((&raw const attr).cast(), &mut value) }.is_null()
            );
            drop(attr);
            assert_eq!(ort_value_from_ptr(value).tensor.dims, Some(vec![2]));
            if tensor.dtype == DataType::String {
                let mut len = 0;
                assert!(unsafe { host_string_tensor_data_length(value, &mut len) }.is_null());
                assert_eq!(len, 3);
                let mut bytes = vec![0u8; len];
                let mut offsets = [0usize; 2];
                assert!(
                    unsafe {
                        host_string_tensor_content(
                            value,
                            bytes.as_mut_ptr().cast(),
                            len,
                            offsets.as_mut_ptr(),
                            2,
                        )
                    }
                    .is_null()
                );
                assert_eq!(bytes, b"a\0b");
                assert_eq!(offsets, [0, 3]);
            } else {
                assert_eq!(ort_value_from_ptr(value).byte_len(), 8);
                let mut writable = ptr::null_mut();
                assert!(unsafe { host_get_tensor_mutable_data(value, &mut writable) }.is_null());
                assert_ne!(writable.cast::<u8>().cast_const(), tensor.data.as_ptr());
                let original = tensor.data[0];
                unsafe {
                    *writable.cast::<u8>() ^= 0xff;
                }
                assert_eq!(
                    tensor.data[0], original,
                    "mutable ABI storage must not alter the shared IR constant"
                );
            }
            unsafe { host_release_value(value) };
        }
    }

    #[test]
    fn nested_graph_projection_preserves_names_parent_links_and_inherited_opsets() {
        let mut body = Graph::new();
        let x = body.create_named_value("captured", DataType::Float32, static_shape([2]));
        let y = body.create_named_value("result", DataType::Float32, static_shape([2]));
        body.add_output(y);
        body.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
        let mut graph = Graph::new();
        graph.ir_version = Some(11);
        graph.opset_imports.insert(String::new(), 24);
        let cond = graph.create_named_value("cond", DataType::Bool, vec![]);
        let result = graph.create_named_value("result", DataType::Float32, static_shape([2]));
        graph.add_input(cond);
        let captured = graph.create_named_value("captured", DataType::Float32, static_shape([2]));
        graph.add_input(captured);
        graph.add_output(result);
        let node = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![result]));
        graph
            .subgraphs
            .insert((node, "then_branch".into()), body.clone());
        graph.subgraphs.insert((node, "else_branch".into()), body);
        let host = HostGraph::new(&graph, None, None).unwrap();
        let parent = (&*host.nodes[0] as *const HostNode).cast::<ort::OrtNode>();
        // Moving the outer owner must not invalidate child or parent pointers.
        let moved = Box::new(host);
        let mut count = 0;
        assert!(unsafe { host_node_get_num_subgraphs(parent, &mut count) }.is_null());
        assert_eq!(count, 2);
        let mut graphs = vec![ptr::null(); count];
        let mut names = vec![ptr::null(); count];
        assert!(
            unsafe {
                host_node_get_subgraphs(parent, graphs.as_mut_ptr(), count, names.as_mut_ptr())
            }
            .is_null()
        );
        let names = names
            .iter()
            .map(|name| unsafe { CStr::from_ptr(*name) }.to_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(names, ["else_branch", "then_branch"]);
        for body in graphs {
            let mut ir_version = 0;
            assert!(unsafe { host_graph_ir_version(body, &mut ir_version) }.is_null());
            assert_eq!(ir_version, 11, "nested bodies inherit the model IR version");
            let mut reported_parent = ptr::null();
            assert!(unsafe { host_graph_get_parent_node(body, &mut reported_parent) }.is_null());
            assert_eq!(reported_parent, parent);
            let mut body_nodes = [ptr::null(); 1];
            assert!(unsafe { host_graph_get_nodes(body, body_nodes.as_mut_ptr(), 1) }.is_null());
            let mut version = 0;
            assert!(unsafe { host_node_get_since_version(body_nodes[0], &mut version) }.is_null());
            assert_eq!(version, 24);
        }
        let mut root_parent = parent;
        assert!(
            unsafe { host_graph_get_parent_node(moved.as_ort_graph(), &mut root_parent) }.is_null()
        );
        assert!(root_parent.is_null());
        let status =
            unsafe { host_node_get_subgraphs(parent, ptr::null_mut(), 0, ptr::null_mut()) };
        assert!(!status.is_null());
        release_status(status);
        let status = unsafe { host_node_get_num_subgraphs(ptr::null(), &mut count) };
        assert!(!status.is_null());
        release_status(status);
    }

    #[test]
    fn projects_graph_and_records_fused_claim_boundaries() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 21);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
        let z = graph.create_named_value("z", DataType::Float32, static_shape([2]));
        graph.add_input(x);
        graph.add_output(z);
        let n0 = graph.insert_node(Node::new(NodeId(999), "Relu", vec![Some(x)], vec![y]));
        let n1 = graph.insert_node(Node::new(
            NodeId(999),
            "Add",
            vec![Some(y), Some(x)],
            vec![z],
        ));

        let host = HostGraph::new(&graph, None, None).expect("host graph");
        let mut count = 0usize;
        unsafe { host_graph_get_num_nodes(host.as_ort_graph(), &mut count) };
        assert_eq!(count, 2);
        let mut nodes = vec![ptr::null(); count];
        unsafe { host_graph_get_nodes(host.as_ort_graph(), nodes.as_mut_ptr(), count) };
        let mut support = HostSupportInfo::default();
        unsafe {
            host_ep_graph_support_info_add_nodes_to_fuse(
                &mut support as *mut HostSupportInfo as *mut ort::OrtEpGraphSupportInfo,
                nodes.as_ptr(),
                nodes.len(),
                ptr::null(),
            )
        };
        let claims = support.into_claims(&graph, EpId(7));
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].node_ids, vec![n0, n1]);
        assert_eq!(claims[0].input_values, vec![x]);
        assert_eq!(claims[0].output_values, vec![z]);
    }
    struct ScratchProvider {
        pool: onnx_runtime_memory_governor::HostWorkspacePool,
        domain: Option<crate::resources::ResourceDomain>,
        loans: AtomicUsize,
        returns: AtomicUsize,
        reject_return: std::sync::atomic::AtomicBool,
        quarantined: Mutex<Vec<crate::WorkspaceAllocation>>,
    }
    impl crate::ExecutionProvider for ScratchProvider {
        fn resource_domain(&self) -> Option<&crate::resources::ResourceDomain> {
            self.domain.as_ref()
        }

        fn name(&self) -> &str {
            "host_scratch_test"
        }
        fn device_type(&self) -> onnx_runtime_ir::DeviceType {
            onnx_runtime_ir::DeviceType::Cpu
        }
        fn device_id(&self) -> onnx_runtime_ir::DeviceId {
            onnx_runtime_ir::DeviceId::cpu()
        }
        fn initialize(&mut self, _: &crate::EpConfig) -> Result<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> Result<()> {
            Ok(())
        }
        fn supports_op(
            &self,
            _: &Node,
            _: u64,
            _: &[onnx_runtime_ir::Shape],
            _: &[DataType],
            _: &[onnx_runtime_ir::TensorLayout],
        ) -> crate::KernelMatch {
            crate::KernelMatch::unsupported("scratch-only test provider has no kernels")
        }
        fn get_kernel(&self, _: &Node, _: &[Vec<usize>], _: u64) -> Result<Box<dyn crate::Kernel>> {
            unreachable!("scratch-only provider")
        }
        fn allocate(&self, _: usize, _: usize) -> Result<crate::DeviceBuffer> {
            unreachable!("use configured workspace lane")
        }
        fn deallocate(&self, _: crate::DeviceBuffer) -> Result<()> {
            unreachable!("return configured workspace lane")
        }
        fn copy(
            &self,
            _: &crate::DeviceBuffer,
            _: &mut crate::DeviceBuffer,
            _: usize,
        ) -> Result<()> {
            unreachable!("scratch-only provider")
        }
        fn copy_async(
            &self,
            _: &crate::DeviceBuffer,
            _: &mut crate::DeviceBuffer,
            _: usize,
        ) -> Result<crate::Fence> {
            unreachable!("scratch-only provider")
        }
        fn sync(&self) -> Result<()> {
            Ok(())
        }
        fn allocate_workspace(
            &self,
            capacity: crate::CapacityRange,
            alignment: usize,
            role: onnx_runtime_memory_api::MemoryRole,
        ) -> Result<crate::WorkspaceAllocation> {
            self.loans.fetch_add(1, Ordering::Relaxed);
            let owner = self
                .pool
                .checkout(capacity, alignment, role)
                .map_err(|source| EpError::Backend {
                    operation: "test Host workspace admission",
                    source: Box::new(source),
                })?;
            Ok(crate::WorkspaceAllocation::new(
                crate::DeviceBuffer::from_managed_allocation(
                    owner,
                    onnx_runtime_ir::DeviceId::cpu(),
                ),
            ))
        }
        fn deallocate_workspace(&self, allocation: crate::WorkspaceAllocation) -> Result<()> {
            let call = self.returns.fetch_add(1, Ordering::Relaxed) + 1;
            if self.reject_return.load(Ordering::Relaxed) {
                self.quarantined.lock().unwrap().push(allocation);
                return Err(EpError::KernelFailed(format!(
                    "test Host workspace return refused (call #{call}); owner quarantined with funding intact"
                )));
            }
            let buffer = allocation.into_buffer();
            let crate::BoundBufferOwnership::Managed(owner) =
                buffer.into_bound_ownership().unwrap()
            else {
                panic!("managed test owner")
            };
            self.pool.recycle_completed(owner).map_err(|error| {
                EpError::KernelFailed(format!("test Host workspace return: {error}"))
            })
        }
    }
    fn scratch_provider(
        budget: u64,
    ) -> (
        Arc<ScratchProvider>,
        Arc<onnx_runtime_memory_governor::LedgerGovernor>,
    ) {
        use onnx_runtime_memory_governor::{
            HostWorkspacePool, LeaseLedger, LedgerGovernor, ProcessMemoryManager,
        };
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            onnx_runtime_memory_api::DeviceKey::HOST,
            0,
            budget,
            0,
        )));
        let manager = ProcessMemoryManager::new().unwrap();
        let provider = Arc::new(ScratchProvider {
            pool: HostWorkspacePool::governed(&manager, books.clone()).unwrap(),
            domain: None,
            loans: AtomicUsize::new(0),
            returns: AtomicUsize::new(0),
            reject_return: std::sync::atomic::AtomicBool::new(false),
            quarantined: Mutex::new(Vec::new()),
        });
        (provider, books)
    }

    pub(super) fn interval_fixture_provider() -> Arc<dyn crate::provider::ExecutionProvider> {
        scratch_provider(1024).0
    }

    pub(super) fn funded_interval_fixture_provider(
        budget: u64,
    ) -> (
        Arc<dyn crate::provider::ExecutionProvider>,
        Arc<onnx_runtime_memory_governor::LedgerGovernor>,
    ) {
        let (mut provider, books) = scratch_provider(budget);
        let inner = Arc::get_mut(&mut provider).unwrap();
        let (manager, authority) = inner.pool.registered_funding();
        let domain = crate::resources::ResourceDomain::new(manager);
        domain
            .register_funding(authority.clone(), "resident KV fixture")
            .unwrap();
        inner.domain = Some(domain);
        (provider, books)
    }

    #[test]
    #[ignore = "requires the new and old MLX dylibs, ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 and Metal"]
    fn mlx_native_onnx_scatter_admission_roundtrip() {
        use std::rc::Rc;

        use super::super::device::{
            FixtureWriteInterval as Interval, IntervalFixtureInput, IntervalFixtureUnbind,
            execute_interval_fixture as write,
        };
        use crate::{DevicePtr, DevicePtrMut, Kernel};
        use onnx_runtime_ir::{DeviceId, TensorData, WeightRef, static_shape};

        #[repr(C)]
        struct Table {
            create: unsafe extern "C" fn(usize, *mut u64) -> *mut c_void,
            destroy: unsafe extern "C" fn(*mut c_void),
            submit: unsafe extern "C" fn(
                *mut c_void,
                *const ort::OrtApi,
                *const ort::OrtValue,
                *const Interval,
                usize,
                *mut *mut c_void,
            ) -> i32,
            scope: unsafe extern "C" fn(
                *mut c_void,
                *mut u64,
                *mut u64,
                *mut Interval,
                usize,
            ) -> usize,
            wait: unsafe extern "C" fn(*mut c_void) -> i32,
            release: unsafe extern "C" fn(*mut c_void),
            snapshot: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> i32,
            gate: unsafe extern "C" fn(*mut c_void, bool) -> i32,
            acquire_read:
                unsafe extern "C" fn(*mut c_void, u64, u64, *const Interval, usize) -> *mut c_void,
            release_read: unsafe extern "C" fn(*mut c_void),
            bind_read: unsafe extern "C" fn(*const c_void, *mut c_void) -> i32,
            unbind_read: extern "C" fn(),
        }
        type Query = unsafe extern "C" fn() -> *const Table;
        const SYMBOL: &[u8] = b"nxrt_mlx_onnx_interval_set_fixture_v1\0";
        const WRITE_SET: [Interval; 2] = [
            Interval {
                source: 0,
                start: 8,
                bytes: 8,
            },
            Interval {
                source: 8,
                start: 32,
                bytes: 8,
            },
        ];

        struct Owner {
            handle: *mut c_void,
            generation: u64,
            table: *const Table,
            _image: Arc<super::super::code::NativeCodeImage>,
        }
        impl Drop for Owner {
            fn drop(&mut self) {
                // SAFETY: Owns this handle and retains its image through destruction.
                unsafe {
                    ((*self.table).gate)(self.handle, true);
                    ((*self.table).destroy)(self.handle);
                }
            }
        }
        struct Receipt<'a>(&'a Owner, *mut c_void);
        impl Drop for Receipt<'_> {
            fn drop(&mut self) {
                // SAFETY: Owns this receipt and borrows the live table image.
                unsafe { ((*self.0.table).release)(self.1) };
            }
        }
        struct Lease(Rc<Owner>, *mut c_void);
        impl Drop for Lease {
            fn drop(&mut self) {
                // SAFETY: The lease is live and the owner keeps the provider loaded.
                unsafe { ((*self.0.table).release_read)(self.1) };
            }
        }

        let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("set NXRT_MLX_PLUGIN_PATH");
        let old_path =
            std::env::var_os("NXRT_MLX_OLD_PLUGIN_PATH").expect("set NXRT_MLX_OLD_PLUGIN_PATH");
        // SAFETY: Both opt-in test paths designate trusted pinned MLX dylibs.
        let old = unsafe { libloading::Library::new(&old_path) }.unwrap();
        assert!(unsafe { old.get::<Query>(SYMBOL) }.is_err());
        let library = unsafe {
            super::super::PluginLibrary::open(Path::new(&path))
                .unwrap()
                .with_device_execution()
        };
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 18);
        let shape = [1, 2, 1, 2];
        let x = graph.create_named_value("x", DataType::Float32, static_shape(shape));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(shape));
        graph.add_input(x);
        graph.add_output(y);
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
        let (host, _) = scratch_provider(1024);
        let (claim, consumer_kernel) = super::super::PluginExecutionPlan::compile_tensor_body(
            &graph,
            None,
            &library,
            None,
            "resident interval fixture",
            host.clone(),
        )
        .unwrap();
        assert_eq!(claim.node_ids, [NodeId(0)]);
        let input: Vec<u8> = [1.0_f32, -2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        let full = [1, 2, 3, 2];
        let mut scatter = Graph::new();
        scatter.opset_imports.insert(String::new(), 18);
        for (id, label) in [(NodeId(0), "key"), (NodeId(1), "value")] {
            let data = scatter.create_named_value(
                format!("{label}_history"),
                DataType::Float32,
                static_shape(full),
            );
            let indices = scatter.create_named_value(
                format!("{label}_positions"),
                DataType::Int64,
                static_shape(shape),
            );
            let updates = scatter.create_named_value(
                format!("{label}_updates"),
                DataType::Float32,
                static_shape(shape),
            );
            let output = scatter.create_named_value(
                format!("{label}_result"),
                DataType::Float32,
                static_shape(full),
            );
            for port in [data, indices, updates] {
                scatter.add_input(port);
            }
            scatter.add_output(output);
            let mut node = Node::new(
                id,
                "ScatterElements",
                vec![Some(data), Some(indices), Some(updates)],
                vec![output],
            );
            node.attributes.insert("axis".into(), Attribute::Int(2));
            scatter.insert_node(node);
        }
        // Only direct, immutable-for-this-invocation full-width input bindings
        // qualify. Slice is projected from the same Scatter node, not its updates.
        let project = |graph: &Graph,
                       positions: [&[i64]; 2],
                       update_bytes: [&[u8]; 2],
                       next: usize,
                       available: bool| {
            if !available
                || positions[0] != positions[1]
                || graph.nodes.len() != 2
                || graph.outputs.len() != 2
                || graph.inputs.len() != 6
            {
                return None;
            }
            let specs = |id| {
                let value = graph.value(id);
                Some((value.tensor_dtype()?, value.tensor_shape()?))
            };
            let mut projected = Vec::new();
            let mut geometry = None;
            for (index, &output) in graph.outputs.iter().enumerate() {
                let id = graph.value(output).producer?;
                let node = graph.node(id);
                let [Some(data), Some(indices), Some(updates)] = node.inputs.as_slice() else {
                    return None;
                };
                if node.op_type != "ScatterElements"
                    || !node.is_default_domain()
                    || !node.overload.is_empty()
                    || !graph.effective_opset(node).is_some_and(|v| v >= 13)
                    || node.outputs != [Some(output)]
                    || !matches!(node.attr("axis"), Some(Attribute::Int(2 | -2)))
                    || node.attributes.len() != 1
                    || graph.inputs[index * 3..index * 3 + 3] != [*data, *indices, *updates]
                {
                    return None;
                }
                let (DataType::Float32, target) = specs(*data)? else {
                    return None;
                };
                let (DataType::Float32, tail) = specs(*updates)? else {
                    return None;
                };
                if specs(output)? != (DataType::Float32, target)
                    || specs(*indices)? != (DataType::Int64, tail)
                {
                    return None;
                }
                let [
                    Dim::Static(b),
                    Dim::Static(n),
                    Dim::Static(s),
                    Dim::Static(h),
                ] = target.as_slice()
                else {
                    return None;
                };
                let [tb, tn, Dim::Static(rows), th] = tail.as_slice() else {
                    return None;
                };
                let (b, n, s, h, rows) = (*b, *n, *s, *h, *rows);
                let end = next.checked_add(rows)?;
                if tb != &target[0]
                    || tn != &target[1]
                    || th != &target[3]
                    || b == 0
                    || n == 0
                    || h == 0
                    || rows == 0
                    || end > s
                    || positions[index].len()
                        != b.checked_mul(n)?.checked_mul(rows)?.checked_mul(h)?
                    || update_bytes[index].len()
                        != positions[index].len().checked_mul(size_of::<f32>())?
                    || positions[index]
                        .iter()
                        .enumerate()
                        .any(|(lane, &position)| {
                            usize::try_from(position).ok() != Some(next + lane / h % rows)
                        })
                    || geometry
                        .replace(([b, n, s, h], rows))
                        .is_some_and(|previous| previous != ([b, n, s, h], rows))
                {
                    return None;
                }
                projected.push((id, [*data, *indices, *updates], output, tail));
            }
            let (target, rows) = geometry?;
            let projections = projected
                .into_iter()
                .map(|(id, ports, output, tail)| {
                    let mut body = graph.isolate_region(&[id], &ports, &[output]).ok()?;
                    let slice_args = [next, next.checked_add(rows)?, 2]
                        .into_iter()
                        .zip(["starts", "ends", "axes"])
                        .map(|(number, name)| {
                            let port =
                                body.create_named_value(name, DataType::Int64, static_shape([1]));
                            body.set_initializer(
                                port,
                                WeightRef::Inline(
                                    TensorData::from_raw(
                                        DataType::Int64,
                                        vec![1],
                                        i64::try_from(number).ok()?.to_le_bytes().to_vec(),
                                    )
                                    .into(),
                                ),
                            );
                            Some(Some(port))
                        })
                        .collect::<Option<Vec<_>>>()?;
                    let slice =
                        body.create_named_value("resident_tail", DataType::Float32, tail.clone());
                    let inputs = std::iter::once(Some(output)).chain(slice_args).collect();
                    body.insert_node(Node::new(NodeId(2), "Slice", inputs, vec![slice]));
                    body.set_outputs(vec![slice]);
                    Some(body)
                })
                .collect::<Option<Vec<_>>>()?;
            let bindings = positions
                .into_iter()
                .zip(update_bytes)
                .map(|(positions, updates)| {
                    (
                        positions
                            .iter()
                            .flat_map(|position| position.to_ne_bytes())
                            .collect::<Vec<_>>(),
                        updates.to_vec(),
                    )
                })
                .collect::<Vec<_>>();
            Some((target, next, projections, bindings))
        };
        let positions = [1_i64; 4];
        let value_updates = [5.0_f32, 6.0, -7.0, 8.0].map(f32::to_ne_bytes).concat();
        let updates = [input.as_slice(), value_updates.as_slice()];
        assert!(project(&scatter, [&positions, &positions], updates, 1, false).is_none());
        assert!(project(&scatter, [&positions, &[2; 4]], updates, 1, true).is_none());
        assert!(project(&scatter, [&[1, 1, 2, 1]; 2], updates, 1, true).is_none());
        assert!(project(&graph, [&positions; 2], updates, 1, true).is_none());
        assert!(project(&scatter, [&positions; 2], [&input, &input[..8]], 1, true).is_none());
        let mut wrong_geometry = scatter.clone();
        wrong_geometry.inputs.swap(2, 5);
        assert!(project(&wrong_geometry, [&positions; 2], updates, 1, true).is_none());
        let mut wrong_geometry = scatter.clone();
        for port in [wrong_geometry.inputs[3], wrong_geometry.outputs[1]] {
            wrong_geometry
                .value_mut(port)
                .set_tensor_facts(DataType::Float32, static_shape([1, 2, 4, 2]));
        }
        assert!(project(&wrong_geometry, [&positions; 2], updates, 1, true).is_none());

        // Run the unprojected Scatter normally on a plugin without the optional
        // table, including a valid write with a hole in the proposed append.
        let old_library = unsafe {
            super::super::PluginLibrary::open(Path::new(&old_path))
                .unwrap()
                .with_device_execution()
        };
        let ordinary = scatter
            .isolate_region(&[NodeId(0)], &scatter.inputs[..3], &scatter.outputs[..1])
            .unwrap();
        let (_, old_kernel) = super::super::PluginExecutionPlan::compile_tensor_body(
            &ordinary,
            None,
            &old_library,
            None,
            "ordinary ScatterElements",
            host.clone(),
        )
        .unwrap();
        let old_history = [91.0_f32; 12];
        let old_updates = [1.0_f32, -2.0, 3.0, 4.0];
        let full_strides = [12, 6, 2, 1];
        let tail_strides = [4, 2, 2, 1];
        for (indices, expected) in [
            (
                positions,
                [
                    91.0, 91.0, 1.0, -2.0, 91.0, 91.0, 91.0, 91.0, 3.0, 4.0, 91.0, 91.0,
                ],
            ),
            (
                [1, 1, 2, 1],
                [
                    91.0, 91.0, 1.0, -2.0, 91.0, 91.0, 91.0, 91.0, 91.0, 4.0, 3.0, 91.0,
                ],
            ),
        ] {
            let mut result = [0.0_f32; 12];
            let inputs = [
                TensorView::new(
                    DevicePtr(old_history.as_ptr().cast()),
                    DataType::Float32,
                    &full,
                    &full_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(indices.as_ptr().cast()),
                    DataType::Int64,
                    &shape,
                    &tail_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(old_updates.as_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &tail_strides,
                    DeviceId::cpu(),
                ),
            ];
            let mut output = [TensorMut::new(
                DevicePtrMut(result.as_mut_ptr().cast()),
                DataType::Float32,
                &full,
                &full_strides,
                DeviceId::cpu(),
            )];
            old_kernel.execute(&inputs, &mut output).unwrap();
            assert_eq!(result, expected);
        }
        let image = &consumer_kernel.shared.runtime.lib;
        // SAFETY: Query the optional table from the selected runtime image.
        let table = unsafe { image.library().get::<Query>(SYMBOL).unwrap()() };
        assert!(!table.is_null());
        let (target, start, projected, bindings) =
            project(&scatter, [&positions; 2], updates, 1, !table.is_null()).unwrap();
        assert_eq!(target, full);
        let kernels = projected
            .iter()
            .map(|body| {
                let (claim, kernel) = super::super::PluginExecutionPlan::compile_tensor_body(
                    body,
                    None,
                    &library,
                    None,
                    "ScatterElements resident admission fixture",
                    host.clone(),
                )
                .unwrap();
                assert_eq!(claim.node_ids.len(), 2);
                assert!(Arc::ptr_eq(image, &kernel.shared.runtime.lib));
                kernel
            })
            .collect::<Vec<_>>();
        let history = [91.0_f32; 12].map(f32::to_ne_bytes).concat();
        let scatter_inputs = |index: usize| {
            let (positions, updates) = &bindings[index];
            [&history, positions, updates]
                .into_iter()
                .map(|bytes| IntervalFixtureInput::Host(bytes))
                .collect()
        };
        let error = write(
            &consumer_kernel.shared,
            vec![IntervalFixtureInput::Host(&input)],
            &[1, 2, 3, 2],
            2,
            3,
            |_, _| panic!("out-of-bounds BNSH must be rejected before Compute"),
        )
        .unwrap_err();
        assert!(error.to_string().contains("in-bounds"));
        assert_eq!(consumer_kernel.shared.calls.load(Ordering::Relaxed), 0);

        let make_owner = || {
            let mut generation = 0;
            // SAFETY: Size matches the twelve-f32 snapshot and generation is writable.
            let handle = unsafe { ((*table).create)(48, &mut generation) };
            assert!(!handle.is_null() && generation != 0);
            Rc::new(Owner {
                handle,
                generation,
                table,
                _image: Arc::clone(image),
            })
        };
        let run = |kernel: &super::super::PluginCompiledKernel,
                   binding: Rc<Owner>,
                   inputs,
                   wrong_receipt| {
            write(
                &kernel.shared,
                inputs,
                &target,
                2,
                start,
                move |value, intervals| {
                    assert_eq!(intervals, WRITE_SET);
                    let fail = super::super::device::kernel_error;
                    let mut raw = ptr::null_mut();
                    // SAFETY: value belongs to the device context of this same
                    // plugin; pointers are borrowed only for this callback.
                    let status = unsafe {
                        assert_eq!(((*binding.table).gate)(binding.handle, false), 0);
                        let submit = |list: &[Interval], raw: &mut *mut c_void| {
                            ((*binding.table).submit)(
                                binding.handle,
                                ort_api(),
                                ptr::from_ref(value).cast(),
                                list.as_ptr(),
                                list.len(),
                                raw,
                            )
                        };
                        for start in [12, 48] {
                            let overlapping_or_oob = [
                                intervals[0],
                                Interval {
                                    start,
                                    ..intervals[1]
                                },
                            ];
                            assert_eq!(submit(&overlapping_or_oob, &mut raw), 0);
                            assert!(raw.is_null());
                        }
                        submit(intervals, &mut raw)
                    };
                    let receipt = (!raw.is_null()).then_some(Receipt(&binding, raw));
                    let Some(receipt) = receipt else {
                        return Err(fail(format!(
                            "MLX returned no command receipt (status {status})"
                        )));
                    };
                    let (mut allocation, mut submission) = (0, 0);
                    let mut actual = [Interval::default(); 2];
                    // SAFETY: Both the receipt and scope destination are live.
                    let count = unsafe {
                        ((*binding.table).scope)(
                            receipt.1,
                            &mut allocation,
                            &mut submission,
                            actual.as_mut_ptr(),
                            actual.len(),
                        )
                    };
                    // SAFETY: The receipt scope is live; the command is still gated.
                    unsafe {
                        assert!(
                            ((*binding.table).acquire_read)(
                                binding.handle,
                                allocation,
                                submission,
                                actual.as_ptr(),
                                actual.len(),
                            )
                            .is_null()
                        );
                        assert_eq!(((*binding.table).gate)(binding.handle, true), 0);
                    }
                    let mut expected = WRITE_SET;
                    if wrong_receipt {
                        expected[1].start += 4;
                    }
                    if status != 1
                        || allocation != binding.generation
                        || submission != 1
                        || count != expected.len()
                        || actual != expected
                    {
                        let mut retry = ptr::null_mut();
                        // SAFETY: Same live device value and owner; this command
                        // must be rejected while its predecessor is unproven.
                        let retry_status = unsafe {
                            ((*binding.table).submit)(
                                binding.handle,
                                ort_api(),
                                ptr::from_ref(value).cast(),
                                intervals.as_ptr(),
                                intervals.len(),
                                &mut retry,
                            )
                        };
                        assert_eq!(retry_status, 0, "an unproven set must deny rollback writes");
                        assert!(retry.is_null());
                        return Err(fail(format!(
                            "MLX resident write set {allocation}/{submission} {actual:?} cannot prove {expected:?} (status {status})"
                        )));
                    }
                    // SAFETY: Wait on this exact receipt on the submitting thread.
                    if unsafe { ((*binding.table).wait)(receipt.1) } != 0 {
                        return Err(fail(
                            "the Metal command did not prove interval completion".to_string(),
                        ));
                    }
                    Ok(())
                },
            )
        };
        let producer = make_owner();
        let value_owner = make_owner();
        run(&kernels[0], Rc::clone(&producer), scatter_inputs(0), false).unwrap();
        run(
            &kernels[1],
            Rc::clone(&value_owner),
            scatter_inputs(1),
            false,
        )
        .unwrap();
        let mut observed_value = [0.0_f32; 12];
        assert_eq!(
            unsafe {
                ((*table).snapshot)(value_owner.handle, observed_value.as_mut_ptr().cast(), 48)
            },
            0
        );
        assert_eq!(
            observed_value,
            [
                91.0, 91.0, 5.0, 6.0, 91.0, 91.0, 91.0, 91.0, -7.0, 8.0, 91.0, 91.0
            ]
        );
        let superset = [Interval {
            source: 0,
            start: 8,
            bytes: 32,
        }];
        // SAFETY: The fixture table borrows this owner and live scopes.
        let lease = unsafe {
            let acquire = |intervals: &[Interval]| {
                ((*table).acquire_read)(
                    producer.handle,
                    producer.generation,
                    1,
                    intervals.as_ptr(),
                    intervals.len(),
                )
            };
            assert!(acquire(&superset).is_null());
            assert!(acquire(&WRITE_SET[..1]).is_null());
            acquire(&WRITE_SET)
        };
        assert!(!lease.is_null());
        let lease = Lease(producer, lease);
        let consumer_input = IntervalFixtureInput::Device(Box::new(move |token| {
            // SAFETY: The binding owns the lease until the guard unbinds the token.
            if unsafe { ((*lease.0.table).bind_read)(token, lease.1) } != 0 {
                return Err(super::super::device::kernel_error(
                    "could not bind the committed Metal read lease",
                ));
            }
            let unbind = unsafe { (*lease.0.table).unbind_read };
            Ok(IntervalFixtureUnbind(
                Box::new(move || unbind()),
                Some(Box::new(lease)),
            ))
        }));
        let consumer = make_owner();
        run(
            &consumer_kernel,
            Rc::clone(&consumer),
            vec![consumer_input],
            false,
        )
        .unwrap();
        let mut observed = [73.0_f32; 12];
        // SAFETY: Only the final consumer result is copied to Host for its oracle.
        assert_eq!(
            unsafe { ((*table).snapshot)(consumer.handle, observed.as_mut_ptr().cast(), 48) },
            0
        );
        assert_eq!(
            observed,
            [
                91.0, 91.0, 2.0, -4.0, 91.0, 91.0, 91.0, 91.0, 6.0, 8.0, 91.0, 91.0
            ]
        );

        let uncertain = make_owner();
        let error = run(&kernels[0], Rc::clone(&uncertain), scatter_inputs(0), true).unwrap_err();
        assert!(error.to_string().contains("quarantined"));
        // SAFETY: Neither a read nor a new gate may be admitted on this owner.
        unsafe {
            assert!(
                ((*table).acquire_read)(
                    uncertain.handle,
                    uncertain.generation,
                    1,
                    WRITE_SET.as_ptr(),
                    WRITE_SET.len(),
                )
                .is_null()
            );
            assert_ne!(((*table).gate)(uncertain.handle, false), 0);
            observed.fill(73.0);
            assert_ne!(
                ((*table).snapshot)(uncertain.handle, observed.as_mut_ptr().cast(), 48),
                0
            );
            assert_eq!(observed, [73.0; 12]);
        }
        assert_eq!(kernels[0].shared.calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    #[ignore = "requires NXRT_MLX_PLUGIN_PATH, ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 and Metal"]
    fn mlx_native_device_add_readback_and_quarantine() {
        use crate::{DevicePtr, DevicePtrMut, Kernel};
        use onnx_runtime_ir::{DeviceId, static_shape};

        let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("set NXRT_MLX_PLUGIN_PATH");
        // SAFETY: the pinned MLX fixture submits only the Add result and its
        // dependencies; its D2H transfer evaluates that array before returning.
        let library = unsafe {
            super::super::PluginLibrary::open(Path::new(&path))
                .unwrap()
                .with_device_execution()
        };
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 18);
        let shape = [2, 3];
        let strides = [3, 1];
        let x = graph.create_named_value("x", DataType::Float32, static_shape(shape));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(shape));
        graph.add_input(x);
        graph.add_output(y);
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
        let (host, _) = scratch_provider(1024);
        let (claim, kernel) = super::super::PluginExecutionPlan::compile_tensor_body(
            &graph,
            None,
            &library,
            None,
            "device fixture",
            host,
        )
        .unwrap();
        assert_eq!(claim.node_ids, [NodeId(0)]);
        let inputs = [1.0_f32, -2.0, 3.0, 4.0, 0.0, 9.0];
        let run = |output: &mut [f32; 6], inject_failure| {
            let inputs = [TensorView::new(
                DevicePtr(inputs.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            )];
            let mut outputs = [TensorMut::new(
                DevicePtrMut(output.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            )];
            if inject_failure {
                super::super::device::execute(
                    &kernel.shared,
                    kernel.shared.device_contract.as_ref().unwrap(),
                    &inputs,
                    &mut outputs,
                    |staging| {
                        let staging = ptr::from_mut(&mut staging[0]).cast();
                        let mut data = ptr::null();
                        let mut writable = ptr::null_mut();
                        // Match the pinned MLX transfer's destination access.
                        unsafe {
                            assert!(host_get_tensor_data(staging, &mut data).is_null());
                            assert!(host_get_tensor_mutable_data(staging, &mut writable).is_null());
                            assert_eq!(data, writable.cast_const());
                            data.cast_mut().cast::<f32>().write(91.0);
                        }
                        Err(EpError::KernelFailed(
                            "injected post-submit readback failure".into(),
                        ))
                    },
                )
            } else {
                kernel.execute(&inputs, &mut outputs)
            }
        };
        let mut output = [f32::NAN; 6];
        let runtime_owners = Arc::strong_count(&kernel.shared.runtime);
        run(&mut output, false).unwrap();
        assert_eq!(output, [2.0, -4.0, 6.0, 8.0, 0.0, 18.0]);
        assert_eq!(Arc::strong_count(&kernel.shared.runtime), runtime_owners);
        output.fill(73.0);
        let error = run(&mut output, true).unwrap_err().to_string();
        assert!(
            error.contains("injected post-submit readback failure"),
            "{error}"
        );
        assert!(error.contains("completion is unproven"), "{error}");
        assert_eq!(output, [73.0; 6]);
        let error = run(&mut output, false).unwrap_err().to_string();
        assert!(
            error.contains("previous submission has no completion receipt"),
            "{error}"
        );
        assert_eq!(output, [73.0; 6]);
        assert_eq!(kernel.shared.calls.load(Ordering::Relaxed), 1);
        let pinned = Arc::downgrade(&kernel.shared.runtime);
        drop(kernel);
        assert!(
            pinned.upgrade().is_some(),
            "quarantine must retain the plugin runtime and code"
        );
    }

    #[test]
    fn host_scratch_cold_spills_keep_addresses_live_and_warm_uses_one_loan() {
        use onnx_runtime_memory_governor::MemoryGovernor;
        let (provider, books) = scratch_provider(256);
        let peak = Arc::new(AtomicUsize::new(0));
        let provider_owners = Arc::strong_count(&provider);
        let hint_owners = Arc::strong_count(&peak);
        let mut cold = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
        assert_eq!(Arc::strong_count(&provider), provider_owners);
        assert_eq!(Arc::strong_count(&peak), hint_owners);
        let first = cold.allocate(8).unwrap().cast::<u64>();
        unsafe {
            first.write(0x0123456789abcdef);
        }
        let second = cold.allocate(24).unwrap();
        unsafe {
            second.cast::<u8>().write_bytes(0xcd, 24);
        }
        assert_ne!(first as usize, second as usize);
        assert_eq!(
            unsafe { first.read() },
            0x0123456789abcdef,
            "growth must not replace or free a previously returned pointer"
        );
        assert_eq!(provider.loans.load(Ordering::Relaxed), 2);
        cold.finish(true).unwrap();
        assert_eq!(
            peak.load(Ordering::Relaxed),
            48,
            "high water includes each callback's alignment padding"
        );
        assert_eq!(books.used(onnx_runtime_memory_api::Tier::Host), 48);
        let mut warm = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
        assert_eq!(Arc::strong_count(&provider), provider_owners);
        assert_eq!(Arc::strong_count(&peak), hint_owners);
        let before = provider.loans.load(Ordering::Relaxed);
        let first = warm.allocate(8).unwrap();
        let second = warm.allocate(24).unwrap();
        assert_eq!(second as usize - first as usize, 16);
        assert_eq!(
            provider.loans.load(Ordering::Relaxed),
            before + 1,
            "warm callbacks must carve one coarse lane"
        );
        assert_eq!(
            before, 2,
            "exactly one primary loan for the complete warm Compute"
        );
        warm.finish(true).unwrap();
        provider.pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(onnx_runtime_memory_api::Tier::Host), 0);
    }

    #[test]
    fn host_scratch_zero_requests_and_external_backing_do_not_borrow_from_provider() {
        let (provider, _) = scratch_provider(256);
        let peak = Arc::new(AtomicUsize::new(0));
        let mut empty = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
        assert!(!empty.allocate(0).unwrap().is_null());
        empty.finish(true).unwrap();
        assert_eq!(peak.load(Ordering::Relaxed), 0);
        assert_eq!(provider.loans.load(Ordering::Relaxed), 0);
        assert_eq!(provider.returns.load(Ordering::Relaxed), 0);
        let mut backing = [0u128; 4];
        let view = crate::WorkspaceView::new(crate::DevicePtrMut(backing.as_mut_ptr().cast()), 64);
        let mut borrowed = HostScratch::new(provider.as_ref(), peak.as_ref(), Some(view));
        let a = borrowed.allocate(17).unwrap();
        let b = borrowed.allocate(17).unwrap();
        assert_eq!(b as usize - a as usize, 32);
        assert!(
            borrowed
                .allocate(1)
                .unwrap_err()
                .to_string()
                .contains("prepare sufficient")
        );
        borrowed.finish(false).unwrap();
        assert_eq!(provider.loans.load(Ordering::Relaxed), 0);
        assert_eq!(
            peak.load(Ordering::Relaxed),
            0,
            "failed Compute must not publish a capacity hint"
        );
        let provider_owners = Arc::strong_count(&provider);
        let hint_owners = Arc::strong_count(&peak);
        let mut successful = HostScratch::new(provider.as_ref(), peak.as_ref(), Some(view));
        assert_eq!(Arc::strong_count(&provider), provider_owners);
        assert_eq!(Arc::strong_count(&peak), hint_owners);
        successful.allocate(17).unwrap();
        successful.allocate(17).unwrap();
        successful.finish(true).unwrap();
        assert_eq!(peak.load(Ordering::Relaxed), 64);
        assert_eq!(provider.loans.load(Ordering::Relaxed), 0);
        assert_eq!(provider.returns.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn host_scratch_refusal_and_return_failure_preserve_funding_and_report_errors() {
        use onnx_runtime_memory_governor::MemoryGovernor;
        let (provider, books) = scratch_provider(64);
        let peak = Arc::new(AtomicUsize::new(0));
        let mut scratch = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
        scratch.allocate(8).unwrap();
        assert!(scratch.allocate(1024).is_err());
        assert_eq!(books.used(onnx_runtime_memory_api::Tier::Host), 16);
        scratch.finish(false).unwrap();
        assert_eq!(peak.load(Ordering::Relaxed), 0);
        let mut scratch = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
        scratch.allocate(8).unwrap();
        provider.reject_return.store(true, Ordering::Relaxed);
        assert!(
            scratch
                .finish(true)
                .unwrap_err()
                .to_string()
                .contains("returning plugin Host scratch")
        );
        assert_eq!(provider.quarantined.lock().unwrap().len(), 1);
        assert_eq!(
            books.used(onnx_runtime_memory_api::Tier::Host),
            16,
            "failed return must not refund live backing"
        );
        provider.reject_return.store(false, Ordering::Relaxed);
        let loan = provider.quarantined.lock().unwrap().pop().unwrap();
        crate::ExecutionProvider::deallocate_workspace(provider.as_ref(), loan).unwrap();
        provider.pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(onnx_runtime_memory_api::Tier::Host), 0);
    }

    #[test]
    fn host_scratch_returns_every_spill_and_preserves_the_first_return_error() {
        use onnx_runtime_memory_governor::MemoryGovernor;
        let (provider, books) = scratch_provider(256);
        let peak = AtomicUsize::new(0);
        let mut scratch = HostScratch::new(provider.as_ref(), &peak, None);
        scratch.allocate(8).unwrap();
        scratch.allocate(24).unwrap();
        scratch.allocate(40).unwrap();
        assert_eq!(provider.loans.load(Ordering::Relaxed), 3);
        provider.reject_return.store(true, Ordering::Relaxed);
        let error = scratch.finish(true).unwrap_err().to_string();
        assert!(error.contains("call #1"), "{error}");
        assert_eq!(provider.returns.load(Ordering::Relaxed), 3);
        assert_eq!(provider.quarantined.lock().unwrap().len(), 3);
        assert_eq!(peak.load(Ordering::Relaxed), 96);
        assert_eq!(books.used(onnx_runtime_memory_api::Tier::Host), 96);
        drop(scratch);
        assert_eq!(provider.returns.load(Ordering::Relaxed), 3);
        provider.reject_return.store(false, Ordering::Relaxed);
        let loans = std::mem::take(&mut *provider.quarantined.lock().unwrap());
        for loan in loans {
            crate::ExecutionProvider::deallocate_workspace(provider.as_ref(), loan).unwrap();
        }
        provider.pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(onnx_runtime_memory_api::Tier::Host), 0);
    }

    #[test]
    fn poisoned_host_scratch_retires_its_loans_without_publishing_a_hint() {
        use onnx_runtime_memory_governor::MemoryGovernor;
        let (provider, books) = scratch_provider(256);
        let peak = AtomicUsize::new(0);
        let mut context = HostKernelContext::new(&[], &mut []).unwrap();
        context.prepare_scratch(provider.as_ref(), &peak, None);
        let scratch = context.scratch.as_ref().unwrap();
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut scratch = scratch.lock().unwrap();
            scratch.allocate(8).unwrap();
            panic!("injected scratch callback unwind");
        }));
        assert!(unwind.is_err());
        let error = context.finish_scratch(true).unwrap_err().to_string();
        assert!(error.contains("scratch lock was poisoned"), "{error}");
        assert_eq!(provider.returns.load(Ordering::Relaxed), 1);
        assert_eq!(peak.load(Ordering::Relaxed), 0);
        context.finish_scratch(true).unwrap();
        assert_eq!(provider.returns.load(Ordering::Relaxed), 1);
        provider.pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(onnx_runtime_memory_api::Tier::Host), 0);
    }

    #[test]
    fn concurrent_host_scratch_computes_have_disjoint_primary_loans() {
        let (provider, _) = scratch_provider(256);
        let peak = Arc::new(AtomicUsize::new(32));
        let barrier = std::sync::Barrier::new(2);
        let addresses = std::thread::scope(|scope| {
            let tasks = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        let mut scratch = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
                        let address = scratch.allocate(16).unwrap() as usize;
                        barrier.wait();
                        scratch.finish(true).unwrap();
                        address
                    })
                })
                .collect::<Vec<_>>();
            tasks
                .into_iter()
                .map(|task| task.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert_ne!(addresses[0], addresses[1]);
    }

    #[test]
    fn host_scratch_callbacks_validate_memory_info_and_keep_zero_requests_free() {
        let (provider, _) = scratch_provider(256);
        let peak = Arc::new(AtomicUsize::new(0));
        let mut context = HostKernelContext::new(&[], &mut []).unwrap();
        context.prepare_scratch(provider.as_ref(), peak.as_ref(), None);
        let cpu = host_cpu_memory_info();
        let foreign = (&9u8 as *const u8).cast();
        let api = unsafe { &*ort_api() };
        let mut equal = -1;
        assert!(unsafe { api.CompareMemoryInfo.unwrap()(cpu, cpu, &mut equal) }.is_null());
        assert_eq!(equal, 0);
        let status = unsafe { api.CompareMemoryInfo.unwrap()(cpu, foreign, &mut equal) };
        assert!(!status.is_null());
        release_status(status);
        let mut pointer = ptr::null_mut();
        let ctx = (&context as *const HostKernelContext).cast();
        let status =
            unsafe { api.KernelContext_GetScratchBuffer.unwrap()(ctx, foreign, 16, &mut pointer) };
        assert!(!status.is_null() && pointer.is_null());
        release_status(status);
        assert!(
            unsafe { api.KernelContext_GetScratchBuffer.unwrap()(ctx, cpu, 0, &mut pointer) }
                .is_null()
        );
        assert!(!pointer.is_null());
        assert_eq!(provider.loans.load(Ordering::Relaxed), 0);
        context.finish_scratch(true).unwrap();
    }
    #[test]
    fn host_scratch_capacity_hint_is_optional_and_zero_branches_ignore_it() {
        use onnx_runtime_memory_governor::MemoryGovernor;
        let (provider, books) = scratch_provider(64);
        let peak = Arc::new(AtomicUsize::new(1024));
        let mut zero = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
        zero.allocate(0).unwrap();
        zero.finish(true).unwrap();
        assert_eq!(provider.loans.load(Ordering::Relaxed), 0);
        let mut small = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
        small.allocate(8).unwrap();
        small.finish(true).unwrap();
        assert_eq!(
            provider.loans.load(Ordering::Relaxed),
            2,
            "one refused old hint, then actual 16-byte demand"
        );
        assert_eq!(peak.load(Ordering::Relaxed), 16);
        assert_eq!(books.used(onnx_runtime_memory_api::Tier::Host), 16);
        let mut warm = HostScratch::new(provider.as_ref(), peak.as_ref(), None);
        warm.allocate(8).unwrap();
        warm.finish(true).unwrap();
        assert_eq!(
            provider.loans.load(Ordering::Relaxed),
            3,
            "old large hint must not be retried on every small Compute"
        );
    }
    #[test]
    fn host_scratch_capacity_classification_never_hides_a_reclaim_or_context_failure() {
        use onnx_runtime_memory_api::{MemoryError, MemoryRole};
        let refusal = || MemoryError::TierExhausted {
            tier: "host",
            requested: 1024,
            used: 0,
            limit: 64,
            available: 64,
            role: MemoryRole::Workspace { step_scoped: true },
        };
        assert!(HostScratch::capacity_refusal(&EpError::Memory(refusal())));
        let reclaim = EpError::Memory(MemoryError::ReclaimFailed {
            tier: "host",
            requested: 1024,
            source: Box::new(refusal()),
        });
        assert!(
            !HostScratch::capacity_refusal(&reclaim),
            "a failed reclaimer is not an ordinary capacity decline, even if its own cause mentions capacity"
        );
        let allocator = EpError::Memory(MemoryError::AllocationFailed {
            tier: "host",
            requested: 1024,
            reason: "provider context became unavailable".into(),
        });
        assert!(!HostScratch::capacity_refusal(&allocator));
    }
    #[test]
    fn capability_reclaims_keep_fresh_work_and_reject_mixed_opaque_boundaries() {
        use onnx_runtime_ir::{DataType, Node, NodeId, static_shape};
        let mut graph = Graph::new();
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
        let z = graph.create_named_value("z", DataType::Float32, static_shape([2]));
        let mut compiled = Node::new(NodeId(0), "Opaque", vec![Some(x)], vec![y]);
        compiled.name = "already_compiled".into();
        compiled.set_runtime_artifact(Arc::new(17usize));
        let existing = graph.insert_node(compiled);
        let fresh = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(y)], vec![z]));
        let mut independent = HostSupportInfo {
            fused_groups: vec![vec![existing], vec![fresh]],
            ..Default::default()
        };
        independent.exclude_runtime_artifacts(&graph).unwrap();
        assert_eq!(independent.fused_groups, vec![vec![fresh]]);
        let mut mixed = HostSupportInfo {
            fused_groups: vec![vec![existing, fresh]],
            ..Default::default()
        };
        let error = mixed
            .exclude_runtime_artifacts(&graph)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("claim #0")
                && error.contains("already_compiled")
                && error.contains("split fresh claims"),
            "{error}"
        );
        assert_eq!(
            mixed.fused_groups,
            vec![vec![existing, fresh]],
            "a refused capability result is not partially changed"
        );
    }
}
