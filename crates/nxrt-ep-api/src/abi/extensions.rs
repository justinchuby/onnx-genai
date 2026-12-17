//! Unified versioned nxrt extension contract layered on top of the standard
//! ONNX Runtime plugin EP C ABI (`CreateEpFactories` / `ReleaseEpFactory`).
//!
//! Any standard third-party ORT EP plugin loads with zero nxrt extensions.
//! Plugins that opt into nxrt capabilities export a single discovery symbol,
//! [`EP_EXTENSIONS_SYMBOL`] (`nxrt_ep_query_extensions_v1`), which populates a
//! size- and version-negotiated [`NxrtEpExtensionsV1`] table with an explicit
//! capability bitmask. Unknown capability bits and advertised bits with null
//! pointers fail closed at load time.

use std::ffi::{c_char, c_void};
use std::path::Path;

use nxrt_ort_sys as ort;

use super::shared_tensor::SharedTensorApi;
use super::{CreateGovernedFactoryV1, CudaLegacyStreamFenceV1, RetainModelFunction};
use crate::offload::{GlobalOffloadStats, WeightPagingTraceEntry};
use crate::{EpError, Result};

/// Exported C symbol name for the unified nxrt EP extension discovery table.
pub const EP_EXTENSIONS_SYMBOL: &[u8] = b"nxrt_ep_query_extensions_v1\0";

/// Current major/wire version of [`NxrtEpExtensionsV1`].
pub const EP_EXTENSIONS_VERSION: u32 = 1;

/// Plugin provides pre-factory `nxrt.pre_factory.*` option configuration.
pub const CAP_CONFIGURE_V1: u64 = 1 << 0;
/// Plugin provides Native host-governed factory creation (`GovernedDeviceV1`).
pub const CAP_GOVERNED_FACTORY_V1: u64 = 1 << 1;
/// Plugin provides CUDA legacy-stream fencing and optional range validation.
pub const CAP_CUDA_LEGACY_STREAM_FENCE_V1: u64 = 1 << 2;
/// Plugin provides stream-bound external device range validation.
pub const CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1: u64 = 1 << 3;
/// Plugin provides pre-inline ONNX model-local function retention classification.
pub const CAP_RETAIN_MODEL_FUNCTION_V1: u64 = 1 << 4;
/// Plugin provides the versioned dense shared-tensor allocator (`SharedTensorApi` v2).
pub const CAP_SHARED_TENSOR_ALLOCATOR_V1: u64 = 1 << 5;
/// Plugin reports live retained object counts before library teardown.
pub const CAP_QUERY_UNLOAD_READINESS_V1: u64 = 1 << 6;
/// Plugin provides lightweight hardware availability probing without factory creation.
pub const CAP_DEVICE_PROBE_V1: u64 = 1 << 7;
/// Plugin provides weight-offload counter snapshots, resets, and paging traces.
pub const CAP_OFFLOAD_TELEMETRY_V1: u64 = 1 << 8;
/// Plugin provides device-resident greedy argmax without host logits copies.
pub const CAP_DEVICE_ARGMAX_V1: u64 = 1 << 9;
/// Plugin provides owned whole-step device graph capture and replay callbacks.
pub const CAP_DEVICE_GRAPH_V1: u64 = 1 << 10;
/// Plugin provides atomic per-factory configured construction (both standard
/// and governed factories) without mutating process-global plugin config.
pub const CAP_CREATE_CONFIGURED_FACTORY_V1: u64 = 1 << 11;
/// Plugin provides factory-scoped device memory allocation, H2D/D2H/D2D
/// transfers, stream sync, and residency-budget control callbacks.
pub const CAP_DEVICE_RUNTIME_V1: u64 = 1 << 12;
/// Plugin can certify exact input/output device aliases for compiled plans.
pub const CAP_DEVICE_ALIAS_V1: u64 = 1 << 13;
/// Plugin provides explicit, factory-scoped virtual device backing operations.
pub const CAP_DEVICE_BACKING_V1: u64 = 1 << 14;
/// Plugin validates capture of a warmed compute plan and checks replay results.
pub const CAP_DEVICE_COMPUTE_CAPTURE_V1: u64 = 1 << 15;

/// Mask of the initial 7 V1 capabilities present in the base prefix of
/// [`NxrtEpExtensionsV1`] (up to `query_unload_readiness`).
pub const CAP_V1_BASE_MASK: u64 = CAP_CONFIGURE_V1
    | CAP_GOVERNED_FACTORY_V1
    | CAP_CUDA_LEGACY_STREAM_FENCE_V1
    | CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1
    | CAP_RETAIN_MODEL_FUNCTION_V1
    | CAP_SHARED_TENSOR_ALLOCATOR_V1
    | CAP_QUERY_UNLOAD_READINESS_V1;

/// Minimum byte size of an initial V1 [`NxrtEpExtensionsV1`] prefix (through
/// `query_unload_readiness`). Older hosts or plugins using the base V1 layout
/// negotiate cleanly over this prefix.
pub const EP_EXTENSIONS_V1_BASE_SIZE: u32 =
    std::mem::offset_of!(NxrtEpExtensionsV1, probe_device_available) as u32;

/// Mask of every capability bit defined by [`EP_EXTENSIONS_VERSION`]. Any bit
/// set outside this mask is rejected fail-closed.
pub const CAP_KNOWN_MASK: u64 = CAP_V1_BASE_MASK
    | CAP_DEVICE_PROBE_V1
    | CAP_OFFLOAD_TELEMETRY_V1
    | CAP_DEVICE_ARGMAX_V1
    | CAP_DEVICE_GRAPH_V1
    | CAP_CREATE_CONFIGURED_FACTORY_V1
    | CAP_DEVICE_RUNTIME_V1
    | CAP_DEVICE_ALIAS_V1
    | CAP_DEVICE_BACKING_V1
    | CAP_DEVICE_COMPUTE_CAPTURE_V1;

/// Return the largest complete V1 prefix byte size (`<= struct_size`) that ends
/// cleanly on a whole callback-slot boundary (never splitting a function pointer).
#[must_use]
pub const fn negotiated_v1_size(struct_size: u32) -> u32 {
    if struct_size < EP_EXTENSIONS_V1_BASE_SIZE {
        return 0;
    }
    let ptr_size = std::mem::size_of::<Option<ConfigureV1>>() as u32;
    let slot_ends = [
        EP_EXTENSIONS_V1_BASE_SIZE,
        std::mem::offset_of!(NxrtEpExtensionsV1, probe_device_available) as u32 + ptr_size,
        std::mem::offset_of!(NxrtEpExtensionsV1, query_offload_telemetry) as u32 + ptr_size,
        std::mem::offset_of!(NxrtEpExtensionsV1, device_argmax) as u32 + ptr_size,
        std::mem::offset_of!(NxrtEpExtensionsV1, query_device_graph_api) as u32 + ptr_size,
        std::mem::offset_of!(NxrtEpExtensionsV1, create_configured_factory) as u32 + ptr_size,
        std::mem::offset_of!(NxrtEpExtensionsV1, query_device_runtime_api) as u32 + ptr_size,
        std::mem::offset_of!(NxrtEpExtensionsV1, query_device_alias) as u32 + ptr_size,
        std::mem::offset_of!(NxrtEpExtensionsV1, query_device_backing_api) as u32 + ptr_size,
        std::mem::offset_of!(NxrtEpExtensionsV1, query_device_compute_capture_api) as u32
            + ptr_size,
    ];
    let mut best = EP_EXTENSIONS_V1_BASE_SIZE;
    let mut i = 0;
    while i < slot_ends.len() {
        if struct_size >= slot_ends[i] && slot_ends[i] > best {
            best = slot_ends[i];
        }
        i += 1;
    }
    best
}

#[must_use]
pub const fn allowed_v1_capabilities_for_size(struct_size: u32) -> u64 {
    if struct_size < EP_EXTENSIONS_V1_BASE_SIZE {
        return 0;
    }
    let ptr_size = std::mem::size_of::<Option<ConfigureV1>>() as u32;
    let mut mask = CAP_V1_BASE_MASK;
    if struct_size
        >= std::mem::offset_of!(NxrtEpExtensionsV1, probe_device_available) as u32 + ptr_size
    {
        mask |= CAP_DEVICE_PROBE_V1;
    }
    if struct_size
        >= std::mem::offset_of!(NxrtEpExtensionsV1, query_offload_telemetry) as u32 + ptr_size
    {
        mask |= CAP_OFFLOAD_TELEMETRY_V1;
    }
    if struct_size >= std::mem::offset_of!(NxrtEpExtensionsV1, device_argmax) as u32 + ptr_size {
        mask |= CAP_DEVICE_ARGMAX_V1;
    }
    if struct_size
        >= std::mem::offset_of!(NxrtEpExtensionsV1, query_device_graph_api) as u32 + ptr_size
    {
        mask |= CAP_DEVICE_GRAPH_V1;
    }
    if struct_size
        >= std::mem::offset_of!(NxrtEpExtensionsV1, create_configured_factory) as u32 + ptr_size
    {
        mask |= CAP_CREATE_CONFIGURED_FACTORY_V1;
    }
    if struct_size
        >= std::mem::offset_of!(NxrtEpExtensionsV1, query_device_runtime_api) as u32 + ptr_size
    {
        mask |= CAP_DEVICE_RUNTIME_V1;
    }
    if struct_size >= std::mem::offset_of!(NxrtEpExtensionsV1, query_device_alias) as u32 + ptr_size
    {
        mask |= CAP_DEVICE_ALIAS_V1;
    }
    if struct_size
        >= std::mem::offset_of!(NxrtEpExtensionsV1, query_device_backing_api) as u32 + ptr_size
    {
        mask |= CAP_DEVICE_BACKING_V1;
    }
    if struct_size
        >= std::mem::offset_of!(NxrtEpExtensionsV1, query_device_compute_capture_api) as u32
            + ptr_size
    {
        mask |= CAP_DEVICE_COMPUTE_CAPTURE_V1;
    }
    mask
}

/// Pre-factory option configuration hook (`0` = accepted, non-zero = rejected).
pub type ConfigureV1 = unsafe extern "C" fn(
    keys: *const *const c_char,
    values: *const *const c_char,
    count: usize,
) -> u32;

/// Stream-bound external device address range validation hook.
pub type ValidateExternalDeviceRangeV1 = unsafe extern "C" fn(
    stream: *mut ort::OrtSyncStreamImpl,
    address: usize,
    bytes: usize,
) -> *mut ort::OrtStatus;

/// Shared-tensor v2 allocator discovery hook (`0` = populated, `1` = none, `< 0` = error).
pub type GetSharedTensorAllocatorV1 = unsafe extern "C" fn(
    version: u32,
    registration: *const c_char,
    out: *mut SharedTensorApi,
    error: *mut c_char,
    error_capacity: usize,
) -> i32;

/// Unload-readiness probe: writes the number of live plugin-owned objects
/// (factories, allocators, or unreleased tensors) into `live_objects_out` and
/// returns `0` on success or a negative error code on failure.
pub type QueryUnloadReadinessV1 = unsafe extern "C" fn(live_objects_out: *mut u64) -> i32;

/// Lightweight device availability probe (`1` = available, `0` = unavailable, `< 0` = error).
pub type ProbeDeviceAvailableV1 = unsafe extern "C" fn(ordinal: u32) -> i32;

/// Versioned weight-offload telemetry callback table populated by a plugin.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NxrtOffloadTelemetryV1 {
    pub struct_size: u32,
    pub version: u32,
    pub query_stats: Option<unsafe extern "C" fn(out: *mut GlobalOffloadStats) -> i32>,
    pub reset_stats: Option<unsafe extern "C" fn() -> i32>,
    pub query_pinned_hot_set:
        Option<unsafe extern "C" fn(keys_out: *mut u64, bytes_out: *mut u64) -> i32>,
    /// When `out` is null, writes total available entry count to `written_out`
    /// and returns `0`. Otherwise writes up to `capacity` entries and sets
    /// `written_out` to the number written.
    pub query_weight_paging_trace: Option<
        unsafe extern "C" fn(
            out: *mut WeightPagingTraceEntry,
            capacity: usize,
            written_out: *mut usize,
        ) -> i32,
    >,
}

impl Default for NxrtOffloadTelemetryV1 {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            version: EP_EXTENSIONS_VERSION,
            query_stats: None,
            reset_stats: None,
            query_pinned_hot_set: None,
            query_weight_paging_trace: None,
        }
    }
}

/// Discovery callback populating [`NxrtOffloadTelemetryV1`] (`0` = ok).
pub type QueryOffloadTelemetryV1 = unsafe extern "C" fn(out: *mut NxrtOffloadTelemetryV1) -> i32;

/// Device-resident greedy argmax callback on a factory's compute stream.
///
/// Mirrors [`crate::ExecutionProvider::device_argmax`]: writes the greedy
/// result + scratch words into the device-resident `result_ptr` buffer without
/// synchronizing the host (`tie_break`: `0` = `LowestIndex`, `1` = `HighestIndex`).
/// Returns null on success or a host-owned `OrtStatus*` on failure.
pub type DeviceArgmaxV1 = unsafe extern "C" fn(
    factory: *mut ort::OrtEpFactory,
    logits_ptr: *const c_void,
    logits_bytes: usize,
    elements: usize,
    batch: usize,
    dtype_onnx: i32,
    result_ptr: *mut c_void,
    result_bytes: usize,
    tie_break: u32,
) -> *mut ort::OrtStatus;

/// Versioned device-graph capture and replay callback table populated by a plugin.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NxrtDeviceGraphApiV1 {
    pub struct_size: u32,
    pub version: u32,
    pub begin_capture: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            owner: u64,
            slot: u32,
            has_previous: u8,
            previous_generation: u64,
            generation_out: *mut u64,
        ) -> *mut ort::OrtStatus,
    >,
    pub end_capture: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            owner: u64,
            slot: u32,
            generation: u64,
        ) -> *mut ort::OrtStatus,
    >,
    pub abort_capture: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            owner: u64,
            slot: u32,
            generation: u64,
        ) -> *mut ort::OrtStatus,
    >,
    pub replay: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            owner: u64,
            slot: u32,
            generation: u64,
        ) -> *mut ort::OrtStatus,
    >,
    pub replay_segment: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            owner: u64,
            slot: u32,
            generation: u64,
            segment_index: usize,
        ) -> *mut ort::OrtStatus,
    >,
    pub reset: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            owner: u64,
            slot: u32,
            generation: u64,
            had_graph_out: *mut u8,
        ) -> *mut ort::OrtStatus,
    >,
    pub retire_owner: Option<
        unsafe extern "C" fn(factory: *mut ort::OrtEpFactory, owner: u64) -> *mut ort::OrtStatus,
    >,
    pub has_graph: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            owner: u64,
            slot: u32,
            generation: u64,
            has_out: *mut u8,
        ) -> *mut ort::OrtStatus,
    >,
}

impl Default for NxrtDeviceGraphApiV1 {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            version: EP_EXTENSIONS_VERSION,
            begin_capture: None,
            end_capture: None,
            abort_capture: None,
            replay: None,
            replay_segment: None,
            reset: None,
            retire_owner: None,
            has_graph: None,
        }
    }
}

/// Discovery callback populating [`NxrtDeviceGraphApiV1`] (`0` = ok).
pub type QueryDeviceGraphApiV1 = unsafe extern "C" fn(out: *mut NxrtDeviceGraphApiV1) -> i32;

/// Atomic per-factory configured constructor.
///
/// `governed` may be null for a standard factory or non-null for a governed
/// Native device factory. `keys`/`values` carry `count` immutable NUL-terminated
/// UTF-8 configuration pairs applied exclusively to this factory creation
/// (never racing with concurrent factory constructions).
pub type CreateConfiguredFactoryV1 = unsafe extern "C" fn(
    governed: *const super::GovernedDeviceV1,
    registration_name: *const c_char,
    api_base: *const ort::OrtApiBase,
    keys: *const *const c_char,
    values: *const *const c_char,
    count: usize,
    out_factory: *mut *mut ort::OrtEpFactory,
) -> *mut ort::OrtStatus;

/// Versioned device-runtime callback table for device-resident dynamic EP
/// providers (allocation, transfers, sync, and residency budget control).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NxrtDeviceRuntimeApiV1 {
    pub struct_size: u32,
    pub version: u32,
    pub device_ordinal: Option<unsafe extern "C" fn(factory: *mut ort::OrtEpFactory) -> u32>,
    pub allocate: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            size: usize,
            alignment: usize,
            out_ptr: *mut *mut c_void,
        ) -> *mut ort::OrtStatus,
    >,
    pub deallocate: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            ptr: *mut c_void,
            size: usize,
            alignment: usize,
        ) -> *mut ort::OrtStatus,
    >,
    pub copy_from_host: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            src: *const u8,
            dst: *mut c_void,
            len: usize,
        ) -> *mut ort::OrtStatus,
    >,
    pub copy_from_host_at: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            src: *const u8,
            dst: *mut c_void,
            dst_offset: usize,
            len: usize,
        ) -> *mut ort::OrtStatus,
    >,
    pub copy_to_host: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            src: *const c_void,
            dst: *mut u8,
            len: usize,
        ) -> *mut ort::OrtStatus,
    >,
    pub copy_device_to_device: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            src: *const c_void,
            src_offset: usize,
            dst: *mut c_void,
            dst_offset: usize,
            len: usize,
        ) -> *mut ort::OrtStatus,
    >,
    pub sync: Option<unsafe extern "C" fn(factory: *mut ort::OrtEpFactory) -> *mut ort::OrtStatus>,
    pub commits_on_demand: Option<unsafe extern "C" fn(factory: *mut ort::OrtEpFactory) -> u8>,
    pub runtime_identity: Option<unsafe extern "C" fn(factory: *mut ort::OrtEpFactory) -> usize>,
    pub device_allocation_counts: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            allocs_out: *mut u64,
            frees_out: *mut u64,
        ) -> i32,
    >,
    pub wait_for_deferred_releases:
        Option<unsafe extern "C" fn(factory: *mut ort::OrtEpFactory) -> *mut ort::OrtStatus>,
    pub set_weight_residency_budget: Option<
        unsafe extern "C" fn(
            factory: *mut ort::OrtEpFactory,
            budget_bytes: u64,
            previous_out: *mut u64,
            has_previous_out: *mut u8,
        ) -> *mut ort::OrtStatus,
    >,
}

impl Default for NxrtDeviceRuntimeApiV1 {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            version: EP_EXTENSIONS_VERSION,
            device_ordinal: None,
            allocate: None,
            deallocate: None,
            copy_from_host: None,
            copy_from_host_at: None,
            copy_to_host: None,
            copy_device_to_device: None,
            sync: None,
            commits_on_demand: None,
            runtime_identity: None,
            device_allocation_counts: None,
            wait_for_deferred_releases: None,
            set_weight_residency_budget: None,
        }
    }
}

/// Discovery callback populating [`NxrtDeviceRuntimeApiV1`] (`0` = ok).
pub type QueryDeviceRuntimeApiV1 = unsafe extern "C" fn(out: *mut NxrtDeviceRuntimeApiV1) -> i32;

/// Cold query on this image's live compute-info. Indices are in compiled
/// boundary order. 1 authorizes sharing the exact entire dense allocation.
pub type QueryDeviceAliasV1 =
    unsafe extern "C" fn(info: *const ort::OrtNodeComputeInfo, input: usize, output: usize) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NxrtByteRangeV1 {
    pub offset: usize,
    pub bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NxrtDeviceCommitRangeV1 {
    pub allocation: *const c_void,
    pub range: NxrtByteRangeV1,
}

/// Virtual backing for allocations owned by the configured runtime factory.
/// Reserve/commit do not replace an allocation with an eager device buffer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NxrtDeviceBackingApiV1 {
    pub struct_size: u32,
    pub version: u32,
    pub allocate_committed: Option<
        unsafe extern "C" fn(
            *mut ort::OrtEpFactory,
            usize,
            usize,
            *const NxrtByteRangeV1,
            usize,
            *mut *mut c_void,
        ) -> ort::OrtStatusPtr,
    >,
    pub commit_ranges: Option<
        unsafe extern "C" fn(
            *mut ort::OrtEpFactory,
            *const NxrtDeviceCommitRangeV1,
            usize,
        ) -> ort::OrtStatusPtr,
    >,
    pub committed_bytes: Option<
        unsafe extern "C" fn(
            *mut ort::OrtEpFactory,
            *const c_void,
            *mut usize,
        ) -> ort::OrtStatusPtr,
    >,
}

impl Default for NxrtDeviceBackingApiV1 {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            version: EP_EXTENSIONS_VERSION,
            allocate_committed: None,
            commit_ranges: None,
            committed_bytes: None,
        }
    }
}

pub type QueryDeviceBackingApiV1 = unsafe extern "C" fn(out: *mut NxrtDeviceBackingApiV1) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NxrtDeviceReplayUploadV1 {
    pub source: *const u8,
    pub destination: *mut c_void,
    pub bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NxrtDeviceComputeCaptureApiV1 {
    pub struct_size: u32,
    pub version: u32,
    pub begin_warmed_plan: Option<
        unsafe extern "C" fn(
            *mut ort::OrtEpFactory,
            *const ort::OrtNodeComputeInfo,
            u64,
            u32,
            *mut u64,
        ) -> ort::OrtStatusPtr,
    >,
    pub replay_complete: Option<
        unsafe extern "C" fn(
            *mut ort::OrtEpFactory,
            u64,
            u32,
            u64,
            *const NxrtDeviceReplayUploadV1,
            usize,
        ) -> ort::OrtStatusPtr,
    >,
}

impl Default for NxrtDeviceComputeCaptureApiV1 {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            version: EP_EXTENSIONS_VERSION,
            begin_warmed_plan: None,
            replay_complete: None,
        }
    }
}

pub type QueryDeviceComputeCaptureApiV1 =
    unsafe extern "C" fn(out: *mut NxrtDeviceComputeCaptureApiV1) -> i32;

/// Signature of the single optional [`EP_EXTENSIONS_SYMBOL`] entry point.
///
/// The caller initializes `out->struct_size = sizeof(NxrtEpExtensionsV1)` and
/// `out->version = EP_EXTENSIONS_VERSION` before invoking this function.
/// Returns `0` on success, or non-zero after writing a NUL-terminated UTF-8
/// diagnostic into `error_buf[..error_capacity]`.
pub type QueryEpExtensionsV1 = unsafe extern "C" fn(
    out: *mut NxrtEpExtensionsV1,
    error_buf: *mut c_char,
    error_capacity: usize,
) -> i32;

/// Size- and version-negotiated extension table layered on top of ORT's EP ABI.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NxrtEpExtensionsV1 {
    pub struct_size: u32,
    pub version: u32,
    pub capabilities: u64,
    pub configure: Option<ConfigureV1>,
    pub create_governed_factory: Option<CreateGovernedFactoryV1>,
    pub cuda_legacy_stream_fence: Option<CudaLegacyStreamFenceV1>,
    pub validate_external_device_range: Option<ValidateExternalDeviceRangeV1>,
    pub retain_model_function: Option<RetainModelFunction>,
    pub get_shared_tensor_allocator: Option<GetSharedTensorAllocatorV1>,
    pub query_unload_readiness: Option<QueryUnloadReadinessV1>,
    pub probe_device_available: Option<ProbeDeviceAvailableV1>,
    pub query_offload_telemetry: Option<QueryOffloadTelemetryV1>,
    pub device_argmax: Option<DeviceArgmaxV1>,
    pub query_device_graph_api: Option<QueryDeviceGraphApiV1>,
    pub create_configured_factory: Option<CreateConfiguredFactoryV1>,
    pub query_device_runtime_api: Option<QueryDeviceRuntimeApiV1>,
    pub query_device_alias: Option<QueryDeviceAliasV1>,
    pub query_device_backing_api: Option<QueryDeviceBackingApiV1>,
    pub query_device_compute_capture_api: Option<QueryDeviceComputeCaptureApiV1>,
}

impl Default for NxrtEpExtensionsV1 {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            version: EP_EXTENSIONS_VERSION,
            capabilities: 0,
            configure: None,
            create_governed_factory: None,
            cuda_legacy_stream_fence: None,
            validate_external_device_range: None,
            retain_model_function: None,
            get_shared_tensor_allocator: None,
            query_unload_readiness: None,
            probe_device_available: None,
            query_offload_telemetry: None,
            device_argmax: None,
            query_device_graph_api: None,
            create_configured_factory: None,
            query_device_runtime_api: None,
            query_device_alias: None,
            query_device_backing_api: None,
            query_device_compute_capture_api: None,
        }
    }
}

/// Validated, host-owned extension callbacks resolved once at plugin open.
#[derive(Clone, Copy, Default)]
pub struct ResolvedPluginExtensions {
    pub capabilities: u64,
    pub configure: Option<ConfigureV1>,
    pub create_governed_factory: Option<CreateGovernedFactoryV1>,
    pub cuda_legacy_stream_fence: Option<CudaLegacyStreamFenceV1>,
    pub validate_external_device_range: Option<ValidateExternalDeviceRangeV1>,
    pub retain_model_function: Option<RetainModelFunction>,
    pub get_shared_tensor_allocator: Option<GetSharedTensorAllocatorV1>,
    pub query_unload_readiness: Option<QueryUnloadReadinessV1>,
    pub probe_device_available: Option<ProbeDeviceAvailableV1>,
    pub query_offload_telemetry: Option<QueryOffloadTelemetryV1>,
    pub device_argmax: Option<DeviceArgmaxV1>,
    pub query_device_graph_api: Option<QueryDeviceGraphApiV1>,
    pub create_configured_factory: Option<CreateConfiguredFactoryV1>,
    pub query_device_runtime_api: Option<QueryDeviceRuntimeApiV1>,
    pub query_device_alias: Option<QueryDeviceAliasV1>,
    pub query_device_backing_api: Option<QueryDeviceBackingApiV1>,
    pub query_device_compute_capture_api: Option<QueryDeviceComputeCaptureApiV1>,
}

/// Write a NUL-terminated UTF-8 diagnostic into a caller-supplied C buffer.
///
/// # Safety
/// When `buf` is non-null and `capacity > 0`, `buf` must be writable for
/// `capacity` bytes.
pub unsafe fn write_c_error(buf: *mut c_char, capacity: usize, message: &str) {
    if buf.is_null() || capacity == 0 {
        return;
    }
    let bytes = message.as_bytes();
    let copy_len = bytes.len().min(capacity - 1);
    // SAFETY: caller guarantees `buf` is writable for `capacity` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buf, copy_len);
        *buf.add(copy_len) = 0;
    }
}

/// Safely validate a caller-provided [`NxrtEpExtensionsV1`] header via raw
/// pointer reads before writing `table` with [`std::ptr::write`].
///
/// Never materializes `&mut NxrtEpExtensionsV1` prior to checking `struct_size`
/// and `version`, so a caller supplying only the 8-byte header is rejected
/// cleanly without out-of-bounds references or uninitialized-field UB.
///
/// # Safety
/// When `out` is non-null and aligned, at least the leading `struct_size` and
/// `version` header fields (`8` bytes) must be initialized and readable; when
/// `struct_size >= size_of::<NxrtEpExtensionsV1>()`, `out` must be writable for
/// `size_of::<NxrtEpExtensionsV1>()` bytes. When `error_buf` is non-null, it
/// must be writable for `error_capacity` bytes.
pub unsafe fn respond_extensions_v1(
    out: *mut NxrtEpExtensionsV1,
    error_buf: *mut c_char,
    error_capacity: usize,
    table: NxrtEpExtensionsV1,
) -> i32 {
    if out.is_null() {
        // SAFETY: forwarded from caller contract.
        unsafe { write_c_error(error_buf, error_capacity, "out pointer is null") };
        return -1;
    }
    if !out.is_aligned() {
        // SAFETY: forwarded from caller contract.
        unsafe { write_c_error(error_buf, error_capacity, "out pointer is unaligned") };
        return -1;
    }
    let full_size = std::mem::size_of::<NxrtEpExtensionsV1>() as u32;
    // SAFETY: caller guarantees the leading `(struct_size, version)` header is initialized.
    let caller_size = unsafe { std::ptr::addr_of!((*out).struct_size).read() };
    let caller_version = unsafe { std::ptr::addr_of!((*out).version).read() };
    if caller_version != EP_EXTENSIONS_VERSION || caller_size < EP_EXTENSIONS_V1_BASE_SIZE {
        // SAFETY: forwarded from caller contract.
        unsafe {
            write_c_error(
                error_buf,
                error_capacity,
                "unsupported NxrtEpExtensionsV1 version or struct_size",
            );
        }
        return -2;
    }
    let negotiated_size = negotiated_v1_size(caller_size.min(full_size));
    let negotiated_caps = table.capabilities & allowed_v1_capabilities_for_size(negotiated_size);
    let response = NxrtEpExtensionsV1 {
        struct_size: negotiated_size,
        version: EP_EXTENSIONS_VERSION,
        capabilities: negotiated_caps,
        ..table
    };
    // SAFETY: `caller_size >= negotiated_size` and `out` is non-null, aligned, and writable
    // for at least `negotiated_size` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(
            std::ptr::addr_of!(response).cast::<u8>(),
            out.cast::<u8>(),
            negotiated_size as usize,
        );
    }
    0
}

fn read_c_error(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&byte| byte != 0)
        .map(|&byte| byte.to_ne_bytes()[0])
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Validate a plugin-populated [`NxrtEpExtensionsV1`] table fail-closed.
pub fn validate_extensions_table(
    path: &Path,
    table: &NxrtEpExtensionsV1,
) -> Result<ResolvedPluginExtensions> {
    let full_size = std::mem::size_of::<NxrtEpExtensionsV1>() as u32;
    let load_err = |reason: String| EpError::EpLoadFailed {
        path: path.to_path_buf(),
        reason,
    };
    if table.version != EP_EXTENSIONS_VERSION {
        return Err(load_err(format!(
            "nxrt_ep_query_extensions_v1 returned unsupported ABI version {} (expected {}); \
             rebuild the plugin against matching nxrt-ep-api",
            table.version, EP_EXTENSIONS_VERSION
        )));
    }
    if table.struct_size < EP_EXTENSIONS_V1_BASE_SIZE {
        return Err(load_err(format!(
            "nxrt_ep_query_extensions_v1 returned truncated struct_size {} (expected >= {}); \
             rebuild the plugin against matching nxrt-ep-api",
            table.struct_size, EP_EXTENSIONS_V1_BASE_SIZE
        )));
    }
    let allowed_mask = allowed_v1_capabilities_for_size(table.struct_size.min(full_size));
    let unknown_caps = table.capabilities & !allowed_mask;
    if unknown_caps != 0 {
        return Err(load_err(format!(
            "nxrt_ep_query_extensions_v1 advertised unknown capability bitmask 0x{unknown_caps:x} \
             for struct_size {} (allowed mask 0x{allowed_mask:x}); upgrade the nxrt host or rebuild the plugin",
            table.struct_size
        )));
    }

    fn require_slot<T: Copy>(
        path: &Path,
        caps: u64,
        bit: u64,
        name: &str,
        slot: Option<T>,
    ) -> Result<Option<T>> {
        if caps & bit == 0 {
            return Ok(None);
        }
        slot.map(Some).ok_or_else(|| EpError::EpLoadFailed {
            path: path.to_path_buf(),
            reason: format!(
                "nxrt_ep_query_extensions_v1 advertised capability '{name}' (0x{bit:x}) but left \
                 its callback pointer null; populate the callback or clear the capability bit"
            ),
        })
    }

    let caps = table.capabilities;
    Ok(ResolvedPluginExtensions {
        capabilities: caps,
        configure: require_slot(path, caps, CAP_CONFIGURE_V1, "configure", table.configure)?,
        create_governed_factory: require_slot(
            path,
            caps,
            CAP_GOVERNED_FACTORY_V1,
            "create_governed_factory",
            table.create_governed_factory,
        )?,
        cuda_legacy_stream_fence: require_slot(
            path,
            caps,
            CAP_CUDA_LEGACY_STREAM_FENCE_V1,
            "cuda_legacy_stream_fence",
            table.cuda_legacy_stream_fence,
        )?,
        validate_external_device_range: require_slot(
            path,
            caps,
            CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1,
            "validate_external_device_range",
            table.validate_external_device_range,
        )?,
        retain_model_function: require_slot(
            path,
            caps,
            CAP_RETAIN_MODEL_FUNCTION_V1,
            "retain_model_function",
            table.retain_model_function,
        )?,
        get_shared_tensor_allocator: require_slot(
            path,
            caps,
            CAP_SHARED_TENSOR_ALLOCATOR_V1,
            "get_shared_tensor_allocator",
            table.get_shared_tensor_allocator,
        )?,
        query_unload_readiness: require_slot(
            path,
            caps,
            CAP_QUERY_UNLOAD_READINESS_V1,
            "query_unload_readiness",
            table.query_unload_readiness,
        )?,
        probe_device_available: require_slot(
            path,
            caps,
            CAP_DEVICE_PROBE_V1,
            "probe_device_available",
            table.probe_device_available,
        )?,
        query_offload_telemetry: require_slot(
            path,
            caps,
            CAP_OFFLOAD_TELEMETRY_V1,
            "query_offload_telemetry",
            table.query_offload_telemetry,
        )?,
        device_argmax: require_slot(
            path,
            caps,
            CAP_DEVICE_ARGMAX_V1,
            "device_argmax",
            table.device_argmax,
        )?,
        query_device_graph_api: require_slot(
            path,
            caps,
            CAP_DEVICE_GRAPH_V1,
            "query_device_graph_api",
            table.query_device_graph_api,
        )?,
        create_configured_factory: require_slot(
            path,
            caps,
            CAP_CREATE_CONFIGURED_FACTORY_V1,
            "create_configured_factory",
            table.create_configured_factory,
        )?,
        query_device_runtime_api: require_slot(
            path,
            caps,
            CAP_DEVICE_RUNTIME_V1,
            "query_device_runtime_api",
            table.query_device_runtime_api,
        )?,
        query_device_alias: require_slot(
            path,
            caps,
            CAP_DEVICE_ALIAS_V1,
            "query_device_alias",
            table.query_device_alias,
        )?,
        query_device_backing_api: require_slot(
            path,
            caps,
            CAP_DEVICE_BACKING_V1,
            "query_device_backing_api",
            table.query_device_backing_api,
        )?,
        query_device_compute_capture_api: require_slot(
            path,
            caps,
            CAP_DEVICE_COMPUTE_CAPTURE_V1,
            "query_device_compute_capture_api",
            table.query_device_compute_capture_api,
        )?,
    })
}

impl ResolvedPluginExtensions {
    /// Resolve extensions from a loaded plugin library.
    ///
    /// Probes [`EP_EXTENSIONS_SYMBOL`] first; if present, its table is the sole
    /// authority and any protocol violation fails closed. If absent (standard
    /// third-party ORT plugins or legacy C fixtures), falls back to resolving
    /// the legacy individual optional symbols.
    ///
    /// # Safety
    /// The caller must retain `library` alive for as long as any resolved
    /// function pointer is invoked.
    pub(super) unsafe fn from_library(path: &Path, library: &libloading::Library) -> Result<Self> {
        // SAFETY: symbol signature matches `QueryEpExtensionsV1`.
        if let Ok(query) = unsafe { library.get::<QueryEpExtensionsV1>(EP_EXTENSIONS_SYMBOL) } {
            let mut table = NxrtEpExtensionsV1::default();
            let mut error = [0 as c_char; 512];
            // SAFETY: `table` and `error` are live writable stack buffers.
            let status = unsafe { query(&mut table, error.as_mut_ptr(), error.len()) };
            if status != 0 {
                let detail = read_c_error(&error);
                let suffix = if detail.is_empty() {
                    String::new()
                } else {
                    format!(": {detail}")
                };
                return Err(EpError::EpLoadFailed {
                    path: path.to_path_buf(),
                    reason: format!(
                        "nxrt_ep_query_extensions_v1 failed with status {status}{suffix}"
                    ),
                });
            }
            return validate_extensions_table(path, &table);
        }

        // Legacy fallback: probe individual optional symbols for older plugins
        // and C fixtures. Standard ORT plugins have none of these and succeed
        // with an empty `ResolvedPluginExtensions`.
        let mut resolved = Self::default();
        if let Ok(sym) = unsafe { library.get::<ConfigureV1>(b"nxrt_ep_configure_v1\0") } {
            resolved.configure = Some(*sym);
            resolved.capabilities |= CAP_CONFIGURE_V1;
        }
        if let Ok(sym) =
            unsafe { library.get::<CreateGovernedFactoryV1>(super::GOVERNED_FACTORY_V1) }
        {
            resolved.create_governed_factory = Some(*sym);
            resolved.capabilities |= CAP_GOVERNED_FACTORY_V1;
        }
        if let Ok(sym) =
            unsafe { library.get::<CudaLegacyStreamFenceV1>(super::CUDA_LEGACY_STREAM_FENCE_V1) }
        {
            resolved.cuda_legacy_stream_fence = Some(*sym);
            resolved.capabilities |= CAP_CUDA_LEGACY_STREAM_FENCE_V1;
        }
        if let Ok(sym) = unsafe {
            library.get::<ValidateExternalDeviceRangeV1>(
                b"nxrt_ep_validate_external_device_range_v1\0",
            )
        } {
            resolved.validate_external_device_range = Some(*sym);
            resolved.capabilities |= CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1;
        }
        if let Ok(sym) =
            unsafe { library.get::<RetainModelFunction>(super::RETAIN_MODEL_FUNCTION_SYMBOL) }
        {
            resolved.retain_model_function = Some(*sym);
            resolved.capabilities |= CAP_RETAIN_MODEL_FUNCTION_V1;
        }
        if let Ok(sym) = unsafe {
            library.get::<GetSharedTensorAllocatorV1>(b"nxrt_get_shared_tensor_allocator\0")
        } {
            resolved.get_shared_tensor_allocator = Some(*sym);
            resolved.capabilities |= CAP_SHARED_TENSOR_ALLOCATOR_V1;
        }
        Ok(resolved)
    }

    /// Query the plugin's live retained object count when supported.
    ///
    /// # Safety
    /// The owning dynamic library must remain loaded while this callback runs.
    pub(super) unsafe fn query_unload_readiness(&self, path: &Path) -> Result<Option<u64>> {
        let Some(query) = self.query_unload_readiness else {
            return Ok(None);
        };
        let mut live = u64::MAX;
        // SAFETY: `live` is a live writable stack slot and the owning library is pinned.
        let status = unsafe { query(&mut live) };
        if status != 0 {
            return Err(EpError::EpLoadFailed {
                path: path.to_path_buf(),
                reason: format!(
                    "plugin query_unload_readiness returned status {status}; refuse unsafe unload"
                ),
            });
        }
        Ok(Some(live))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn dummy_configure(
        _: *const *const c_char,
        _: *const *const c_char,
        _: usize,
    ) -> u32 {
        0
    }
    unsafe extern "C" fn dummy_governed(
        _: *const super::super::GovernedDeviceV1,
        _: *const c_char,
        _: *const ort::OrtApiBase,
        _: *mut *mut ort::OrtEpFactory,
    ) -> *mut ort::OrtStatus {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn dummy_fence(
        _: super::super::CreateTransportStatus,
        _: u32,
        _: usize,
        _: usize,
    ) -> *mut ort::OrtStatus {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn dummy_validate(
        _: *mut ort::OrtSyncStreamImpl,
        _: usize,
        _: usize,
    ) -> *mut ort::OrtStatus {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn dummy_retain(_: *const u8, _: usize, _: u64) -> u8 {
        0
    }
    unsafe extern "C" fn dummy_shared(
        _: u32,
        _: *const c_char,
        _: *mut SharedTensorApi,
        _: *mut c_char,
        _: usize,
    ) -> i32 {
        1
    }
    unsafe extern "C" fn dummy_unload(out: *mut u64) -> i32 {
        // SAFETY: caller passes a valid writable pointer.
        unsafe { *out = 3 };
        0
    }
    unsafe extern "C" fn dummy_probe(_: u32) -> i32 {
        1
    }
    unsafe extern "C" fn dummy_offload_telemetry(_: *mut NxrtOffloadTelemetryV1) -> i32 {
        0
    }
    unsafe extern "C" fn dummy_device_argmax(
        _: *mut ort::OrtEpFactory,
        _: *const c_void,
        _: usize,
        _: usize,
        _: usize,
        _: i32,
        _: *mut c_void,
        _: usize,
        _: u32,
    ) -> *mut ort::OrtStatus {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn dummy_device_graph(_: *mut NxrtDeviceGraphApiV1) -> i32 {
        0
    }
    unsafe extern "C" fn dummy_configured_factory(
        _: *const super::super::GovernedDeviceV1,
        _: *const c_char,
        _: *const ort::OrtApiBase,
        _: *const *const c_char,
        _: *const *const c_char,
        _: usize,
        _: *mut *mut ort::OrtEpFactory,
    ) -> *mut ort::OrtStatus {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn dummy_device_runtime(_: *mut NxrtDeviceRuntimeApiV1) -> i32 {
        0
    }
    unsafe extern "C" fn dummy_device_alias(
        _: *const ort::OrtNodeComputeInfo,
        _: usize,
        _: usize,
    ) -> i32 {
        0
    }
    unsafe extern "C" fn dummy_device_backing(_: *mut NxrtDeviceBackingApiV1) -> i32 {
        0
    }
    unsafe extern "C" fn dummy_compute_capture(_: *mut NxrtDeviceComputeCaptureApiV1) -> i32 {
        0
    }

    #[test]
    fn empty_table_is_valid_for_pure_ort_plugin() {
        let table = NxrtEpExtensionsV1::default();
        let resolved = validate_extensions_table(Path::new("pure_ort.so"), &table).unwrap();
        assert_eq!(resolved.capabilities, 0);
        assert!(resolved.configure.is_none());
        assert!(resolved.query_unload_readiness.is_none());
    }

    #[test]
    fn full_table_validates_all_capabilities_and_unload_readiness() {
        let table = NxrtEpExtensionsV1 {
            capabilities: CAP_KNOWN_MASK,
            configure: Some(dummy_configure),
            create_governed_factory: Some(dummy_governed),
            cuda_legacy_stream_fence: Some(dummy_fence),
            validate_external_device_range: Some(dummy_validate),
            retain_model_function: Some(dummy_retain),
            get_shared_tensor_allocator: Some(dummy_shared),
            query_unload_readiness: Some(dummy_unload),
            probe_device_available: Some(dummy_probe),
            query_offload_telemetry: Some(dummy_offload_telemetry),
            device_argmax: Some(dummy_device_argmax),
            query_device_graph_api: Some(dummy_device_graph),
            create_configured_factory: Some(dummy_configured_factory),
            query_device_runtime_api: Some(dummy_device_runtime),
            query_device_alias: Some(dummy_device_alias),
            query_device_backing_api: Some(dummy_device_backing),
            query_device_compute_capture_api: Some(dummy_compute_capture),
            ..NxrtEpExtensionsV1::default()
        };
        let resolved = validate_extensions_table(Path::new("full.so"), &table).unwrap();
        assert_eq!(resolved.capabilities, CAP_KNOWN_MASK);
        assert!(resolved.configure.is_some());
        assert!(resolved.create_governed_factory.is_some());
        assert!(resolved.cuda_legacy_stream_fence.is_some());
        assert!(resolved.validate_external_device_range.is_some());
        assert!(resolved.retain_model_function.is_some());
        assert!(resolved.get_shared_tensor_allocator.is_some());
        assert!(resolved.probe_device_available.is_some());
        assert!(resolved.query_offload_telemetry.is_some());
        assert!(resolved.device_argmax.is_some());
        assert!(resolved.query_device_graph_api.is_some());
        assert!(resolved.create_configured_factory.is_some());
        assert!(resolved.query_device_runtime_api.is_some());
        assert!(resolved.query_device_alias.is_some());
        assert!(resolved.query_device_backing_api.is_some());
        assert!(resolved.query_device_compute_capture_api.is_some());
        let live = unsafe { resolved.query_unload_readiness(Path::new("full.so")) }.unwrap();
        assert_eq!(live, Some(3));
    }

    #[test]
    fn unadvertised_callbacks_are_stripped() {
        let table = NxrtEpExtensionsV1 {
            capabilities: 0,
            configure: Some(dummy_configure),
            retain_model_function: Some(dummy_retain),
            ..NxrtEpExtensionsV1::default()
        };
        let resolved = validate_extensions_table(Path::new("stray.so"), &table).unwrap();
        assert!(resolved.configure.is_none());
        assert!(resolved.retain_model_function.is_none());
    }

    #[test]
    fn mismatched_version_and_truncated_struct_size_fail_closed() {
        let bad_ver = NxrtEpExtensionsV1 {
            version: EP_EXTENSIONS_VERSION + 1,
            ..NxrtEpExtensionsV1::default()
        };
        let err = validate_extensions_table(Path::new("bad_ver.so"), &bad_ver)
            .err()
            .expect("wrong version must fail closed")
            .to_string();
        assert!(err.contains("unsupported ABI version"), "{err}");

        let bad_size = NxrtEpExtensionsV1 {
            struct_size: 8,
            ..NxrtEpExtensionsV1::default()
        };
        let err = validate_extensions_table(Path::new("bad_size.so"), &bad_size)
            .err()
            .expect("truncated struct_size must fail closed")
            .to_string();
        assert!(err.contains("truncated struct_size"), "{err}");
    }

    #[test]
    fn unknown_capability_bit_fails_closed() {
        let table = NxrtEpExtensionsV1 {
            capabilities: 1 << 60,
            ..NxrtEpExtensionsV1::default()
        };
        let err = validate_extensions_table(Path::new("unknown_cap.so"), &table)
            .err()
            .expect("unknown capability bit must fail closed")
            .to_string();
        assert!(err.contains("unknown capability bitmask"), "{err}");
    }

    #[test]
    fn advertised_capability_with_null_callback_fails_closed() {
        let table = NxrtEpExtensionsV1 {
            capabilities: CAP_RETAIN_MODEL_FUNCTION_V1,
            retain_model_function: None,
            ..NxrtEpExtensionsV1::default()
        };
        let err = validate_extensions_table(Path::new("null_cb.so"), &table)
            .err()
            .expect("advertised capability with null pointer must fail closed")
            .to_string();
        assert!(err.contains("retain_model_function"), "{err}");
    }

    #[test]
    fn write_and_read_c_error_truncates_safely_with_nul() {
        let mut buf = [0 as c_char; 8];
        unsafe { write_c_error(buf.as_mut_ptr(), buf.len(), "hello world") };
        assert_eq!(read_c_error(&buf), "hello w");
    }

    #[test]
    fn respond_extensions_v1_rejects_header_only_buffer_without_oob_reference() {
        #[repr(C, align(8))]
        struct HeaderOnly {
            struct_size: u32,
            version: u32,
        }
        let mut small = HeaderOnly {
            struct_size: std::mem::size_of::<HeaderOnly>() as u32,
            version: EP_EXTENSIONS_VERSION,
        };
        let mut err = [0 as c_char; 128];
        let status = unsafe {
            respond_extensions_v1(
                std::ptr::addr_of_mut!(small).cast::<NxrtEpExtensionsV1>(),
                err.as_mut_ptr(),
                err.len(),
                NxrtEpExtensionsV1::default(),
            )
        };
        assert_eq!(status, -2);
        assert!(read_c_error(&err).contains("struct_size"));
    }

    #[test]
    fn base_v1_prefix_size_negotiates_cleanly_in_both_directions() {
        // Older V1 hosts receive only their prefix with trailing bits stripped.
        #[repr(C, align(8))]
        struct BaseV1 {
            struct_size: u32,
            version: u32,
            capabilities: u64,
            slots: [usize; 7],
        }
        assert_eq!(
            std::mem::size_of::<BaseV1>() as u32,
            EP_EXTENSIONS_V1_BASE_SIZE
        );
        let mut host_buf = BaseV1 {
            struct_size: EP_EXTENSIONS_V1_BASE_SIZE,
            version: EP_EXTENSIONS_VERSION,
            capabilities: 0,
            slots: [0; 7],
        };
        let full = NxrtEpExtensionsV1 {
            capabilities: CAP_CONFIGURE_V1 | CAP_DEVICE_PROBE_V1 | CAP_DEVICE_ALIAS_V1,
            configure: Some(dummy_configure),
            probe_device_available: Some(dummy_probe),
            query_device_alias: Some(dummy_device_alias),
            ..NxrtEpExtensionsV1::default()
        };
        let rc = unsafe {
            respond_extensions_v1(
                std::ptr::addr_of_mut!(host_buf).cast::<NxrtEpExtensionsV1>(),
                std::ptr::null_mut(),
                0,
                full,
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(host_buf.struct_size, EP_EXTENSIONS_V1_BASE_SIZE);
        assert_eq!(host_buf.capabilities, CAP_CONFIGURE_V1);

        // Newer host validating an older 72-byte plugin response succeeds for
        // base capabilities and rejects trailing capabilities.
        let old_plugin = NxrtEpExtensionsV1 {
            struct_size: EP_EXTENSIONS_V1_BASE_SIZE,
            capabilities: CAP_CONFIGURE_V1,
            configure: Some(dummy_configure),
            ..NxrtEpExtensionsV1::default()
        };
        let resolved = validate_extensions_table(Path::new("old_v1.so"), &old_plugin).unwrap();
        assert_eq!(resolved.capabilities, CAP_CONFIGURE_V1);
        assert!(resolved.configure.is_some());
        assert!(resolved.probe_device_available.is_none());
        assert!(resolved.query_device_alias.is_none());

        let invalid_old = NxrtEpExtensionsV1 {
            struct_size: EP_EXTENSIONS_V1_BASE_SIZE,
            capabilities: CAP_DEVICE_PROBE_V1,
            ..NxrtEpExtensionsV1::default()
        };
        assert!(validate_extensions_table(Path::new("bad_old.so"), &invalid_old).is_err());
    }

    #[test]
    fn device_alias_capability_is_absent_from_the_previous_runtime_prefix() {
        let runtime_prefix = std::mem::offset_of!(NxrtEpExtensionsV1, query_device_alias) as u32;
        let mut out = NxrtEpExtensionsV1 {
            struct_size: runtime_prefix,
            ..Default::default()
        };
        let response = NxrtEpExtensionsV1 {
            capabilities: CAP_DEVICE_RUNTIME_V1 | CAP_DEVICE_ALIAS_V1,
            query_device_runtime_api: Some(dummy_device_runtime),
            query_device_alias: Some(dummy_device_alias),
            ..Default::default()
        };
        assert_eq!(
            unsafe { respond_extensions_v1(&mut out, std::ptr::null_mut(), 0, response) },
            0
        );
        let resolved = validate_extensions_table(Path::new("runtime_prefix.so"), &out).unwrap();
        assert!(resolved.query_device_runtime_api.is_some());
        assert!(resolved.query_device_alias.is_none());
        out.capabilities |= CAP_DEVICE_ALIAS_V1;
        assert!(validate_extensions_table(Path::new("invalid_alias_prefix.so"), &out).is_err());
    }
}
