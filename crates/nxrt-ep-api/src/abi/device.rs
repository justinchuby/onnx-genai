use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    ffi::c_void,
    ptr,
    rc::Rc,
    sync::{Arc, Mutex},
};

use nxrt_ir::{DataType, DeviceId, Dim, Graph, SymbolId, ValueId, checked_expected_bytes};
use nxrt_ort_sys as ort;

use super::{
    cuda_plugin::{CudaPluginBuffer, CudaPluginFactoryHandle},
    extensions::{NxrtDeviceComputeCaptureApiV1, NxrtDeviceReplayUploadV1},
    host::{
        HostKernelContext, HostOrtValue, HostOrtValueStorage, HostTensorTypeAndShapeInfo,
        check_compute_status, status_error,
    },
    memory_info,
    runtime::{PluginKernelShared, PluginRuntime},
};
use crate::tensor::{TensorMut, TensorView};
use crate::{DeviceGraphOwner, DeviceGraphToken, EpError, Result};

struct Hardware {
    kind: ort::OrtHardwareDeviceType,
    vendor: u32,
    id: u32,
    metadata: Option<super::host::HostKeyValuePairs>,
}

static CPU: Hardware = Hardware {
    kind: ort::OrtHardwareDeviceType_CPU,
    vendor: 0,
    id: 0,
    metadata: None,
};

pub(super) fn cpu_hardware_device() -> *const ort::OrtHardwareDevice {
    ptr::from_ref(&CPU).cast()
}

// Platform discovery, not plugin selection. This profile currently enumerates
// only the system default GPU on Apple Silicon, where its vendor is Apple.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn discover() -> Option<Hardware> {
    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut c_void;
    }
    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_release(object: *mut c_void);
    }
    // SAFETY: the Metal Create function returns a retained object or null.
    let device = unsafe { MTLCreateSystemDefaultDevice() };
    if device.is_null() {
        return None;
    }
    unsafe { objc_release(device) };
    Some(Hardware {
        kind: ort::OrtHardwareDeviceType_GPU,
        vendor: 0x106b,
        id: 0,
        metadata: None,
    })
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn discover() -> Option<Hardware> {
    None
}

pub(super) unsafe extern "C" fn hardware_type(
    device: *const ort::OrtHardwareDevice,
) -> ort::OrtHardwareDeviceType {
    unsafe { (*device.cast::<Hardware>()).kind }
}

pub(super) unsafe extern "C" fn hardware_vendor(device: *const ort::OrtHardwareDevice) -> u32 {
    unsafe { (*device.cast::<Hardware>()).vendor }
}

pub(super) unsafe extern "C" fn hardware_id(device: *const ort::OrtHardwareDevice) -> u32 {
    unsafe { (*device.cast::<Hardware>()).id }
}

pub(super) unsafe extern "C" fn hardware_metadata(
    device: *const ort::OrtHardwareDevice,
) -> *const ort::OrtKeyValuePairs {
    if device.is_null() {
        return ptr::null();
    }
    unsafe {
        (*device.cast::<Hardware>())
            .metadata
            .as_ref()
            .map_or(ptr::null(), super::host::HostKeyValuePairs::as_ort)
    }
}

struct EpDevice {
    allocators: Option<Vec<memory_info::RegisteredMemoryInfo>>,
    hardware: *const ort::OrtHardwareDevice,
}

struct Discovery {
    factory: *mut ort::OrtEpFactory,
    hardware: *const ort::OrtHardwareDevice,
    virtual_hardware: Option<HashMap<*const ort::OrtHardwareDevice, (Arc<Hardware>, bool)>>,
    devices: HashMap<*mut ort::OrtEpDevice, Box<EpDevice>>,
}

pub(super) unsafe extern "C" fn create_hardware_device(
    kind: ort::OrtHardwareDeviceType,
    vendor: u32,
    id: u32,
    vendor_name: *const std::ffi::c_char,
    metadata: *const ort::OrtKeyValuePairs,
    out: *mut *mut ort::OrtHardwareDevice,
) -> ort::OrtStatusPtr {
    if out.is_null() {
        return status_error("CreateHardwareDevice: pass a writable output pointer");
    }
    unsafe { *out = ptr::null_mut() };
    if kind != ort::OrtHardwareDeviceType_GPU
        || id > i32::MAX as u32
        || vendor_name.is_null()
        || !metadata.is_null()
    {
        return status_error(
            "CreateHardwareDevice: Native Device requires GPU hardware, a representable ordinal, a vendor name, and no metadata",
        );
    }
    DISCOVERY.with_borrow_mut(|slot| {
        let Some(devices) = slot.as_mut().and_then(|d| d.virtual_hardware.as_mut()) else {
            return status_error("CreateHardwareDevice: enable empty Device enumeration and create hardware during GetSupportedDevices");
        };
        let hardware = Arc::new(Hardware {
            kind,
            vendor,
            id,
            metadata: super::host::HostKeyValuePairs::clone_from_ort(metadata),
        });
        let handle = Arc::as_ptr(&hardware).cast();
        devices.insert(handle, (hardware, true));
        unsafe { *out = handle.cast_mut() };
        ptr::null_mut()
    })
}

pub(super) unsafe extern "C" fn release_hardware_device(device: *mut ort::OrtHardwareDevice) {
    DISCOVERY.with_borrow_mut(|slot| {
        if let Some((_, active)) = slot
            .as_mut()
            .and_then(|d| d.virtual_hardware.as_mut())
            .and_then(|devices| devices.get_mut(&device.cast_const()))
        {
            *active = false;
        }
    });
}

thread_local! {
    static DISCOVERY: RefCell<Option<Discovery>> = const { RefCell::new(None) };
}

pub(super) unsafe extern "C" fn create_ep_device(
    factory: *mut ort::OrtEpFactory,
    hardware: *const ort::OrtHardwareDevice,
    metadata: *const ort::OrtKeyValuePairs,
    options: *const ort::OrtKeyValuePairs,
    out: *mut *mut ort::OrtEpDevice,
) -> ort::OrtStatusPtr {
    if out.is_null() {
        return status_error("CreateEpDevice: pass a writable output pointer");
    }
    unsafe { *out = ptr::null_mut() };
    if !metadata.is_null() || !options.is_null() {
        return status_error(
            "CreateEpDevice: this Native device profile does not support discovery metadata or options; pass null for both",
        );
    }
    DISCOVERY.with_borrow_mut(|slot| {
        let Some(discovery) = slot.as_mut().filter(|d| {
            d.factory == factory && !hardware.is_null() && (d.hardware == hardware
                || d.virtual_hardware.as_ref().and_then(|devices| devices.get(&hardware))
                    .is_some_and(|(_, active)| *active))
        })
        else {
            return status_error("CreateEpDevice: register the discovered hardware from GetSupportedDevices on its calling thread");
        };
        let mut entry = Box::new(EpDevice {
            allocators: Some(Vec::new()),
            hardware,
        });
        let handle = ptr::from_mut(entry.as_mut()).cast();
        discovery.devices.insert(handle, entry);
        unsafe { *out = handle };
        ptr::null_mut()
    })
}

pub(super) unsafe extern "C" fn release_ep_device(device: *mut ort::OrtEpDevice) {
    DISCOVERY.with_borrow_mut(|slot| {
        if let Some(entry) = slot.as_mut().and_then(|d| d.devices.get_mut(&device)) {
            // Keep the handle's address reserved until discovery ends so a
            // late duplicate release cannot retire a new registration.
            entry.allocators.take();
        }
    });
}

pub(super) unsafe extern "C" fn add_allocator_info(
    device: *mut ort::OrtEpDevice,
    info: *const ort::OrtMemoryInfo,
) -> ort::OrtStatusPtr {
    let Some(info) = memory_info::RegisteredMemoryInfo::copy_from(info) else {
        return status_error(
            "EpDevice_AddAllocatorInfo: create a live descriptor with CreateMemoryInfo_V2",
        );
    };
    let (desc, allocator) = memory_info::identity(info.as_ptr()).expect("live registration copy");
    if !matches!(
        desc.memory_type,
        ort::OrtDeviceMemoryType_DEFAULT | ort::OrtDeviceMemoryType_HOST_ACCESSIBLE
    ) || !(allocator == ort::OrtDeviceAllocator
        || (allocator == ort::OrtReadOnlyAllocator
            && desc.memory_type == ort::OrtDeviceMemoryType_DEFAULT))
    {
        return status_error(
            "EpDevice_AddAllocatorInfo: register a supported DEFAULT or HOST_ACCESSIBLE allocator entry",
        );
    }
    DISCOVERY.with_borrow_mut(|slot| {
        let Some(entry) = slot.as_mut().and_then(|d| d.devices.get_mut(&device)) else {
            return status_error("EpDevice_AddAllocatorInfo: register a live device returned by CreateEpDevice in this discovery call");
        };
        let Some(allocators) = entry.allocators.as_mut() else {
            return status_error("EpDevice_AddAllocatorInfo: register a live device returned by CreateEpDevice in this discovery call");
        };
        allocators.retain(|old| {
            !memory_info::identity(old.as_ptr()).is_some_and(|(old, ty)| {
                ty == allocator && old.memory_type == desc.memory_type
            })
        });
        allocators.push(info);
        ptr::null_mut()
    })
}

impl Discovery {
    fn adopt(&mut self, handle: *mut ort::OrtEpDevice) -> Option<Box<EpDevice>> {
        self.devices
            .remove(&handle)
            .filter(|entry| entry.allocators.is_some())
    }
}

pub(super) struct RegisteredDevice {
    hardware: Arc<Hardware>,
    device: Box<EpDevice>,
}

impl RegisteredDevice {
    pub(super) fn open(runtime: &super::runtime::PluginRuntime, empty: bool) -> Result<Self> {
        let hardware = if empty {
            None
        } else {
            Some(Arc::new(discover().ok_or_else(|| runtime.load_error(
            "Native device execution needs a detected system default Metal GPU on Apple Silicon; use the Host profile on this system",
        ))?))
        };
        let hardware_ptr: *const ort::OrtHardwareDevice = hardware
            .as_ref()
            .map_or(ptr::null(), |h| Arc::as_ptr(h).cast());
        let candidates = (!hardware_ptr.is_null()).then_some(hardware_ptr);
        let factory = runtime.factory;
        let get_supported = unsafe { (*factory).GetSupportedDevices }.ok_or_else(|| {
            runtime.load_error("OrtEpFactory.GetSupportedDevices is missing; use a plugin that registers device allocators")
        })?;
        DISCOVERY.with_borrow_mut(|slot| {
            if slot.is_some() {
                return Err(runtime.load_error("nested device discovery is unsupported; register plugins without re-entering discovery"));
            }
            *slot = Some(Discovery { factory, hardware: hardware_ptr, virtual_hardware: empty.then(HashMap::new), devices: HashMap::new() });
            Ok(())
        })?;
        let mut out = ptr::null_mut();
        let mut count = 0;
        let candidates = candidates.as_slice();
        let status = unsafe {
            get_supported(
                factory,
                candidates.as_ptr(),
                candidates.len(),
                &mut out,
                1,
                &mut count,
            )
        };
        let mut discovery = DISCOVERY
            .with_borrow_mut(Option::take)
            .expect("active discovery");
        super::host::check_status(&runtime.path, "OrtEpFactory.GetSupportedDevices", status)?;
        let device = discovery.adopt(out);
        match (count, device) {
            (1, Some(device)) => {
                let hardware = hardware.or_else(|| {
                    discovery.virtual_hardware.as_mut()?.remove(&device.hardware).map(|(owner, _)| owner)
                }).ok_or_else(|| runtime.load_error("GetSupportedDevices returned an EP device without owned hardware"))?;
                Ok(Self { hardware, device })
            }
            _ => Err(runtime.load_error("GetSupportedDevices did not register exactly one EP device for the discovered GPU; select a plugin supporting this device")),
        }
    }

    pub(super) fn hardware(&self) -> *const ort::OrtHardwareDevice {
        Arc::as_ptr(&self.hardware).cast()
    }

    pub(super) fn ordinal(&self) -> u32 {
        self.hardware.id
    }

    pub(super) fn resolve(
        &self,
        explicit: Option<memory_info::MemoryDevice>,
    ) -> Option<*const ort::OrtMemoryInfo> {
        self.device
            .allocators
            .as_ref()?
            .iter()
            .map(memory_info::RegisteredMemoryInfo::as_ptr)
            .find(|&info| {
                memory_info::identity(info).is_some_and(|(desc, ty)| {
                    ty == ort::OrtDeviceAllocator
                        && desc != memory_info::host_cpu_memory_device()
                        && desc.kind == ort::OrtMemoryInfoDeviceType_GPU
                        && desc.vendor == self.hardware.vendor
                        && desc.id == self.hardware.id as i32
                        && explicit
                            .map_or(desc.memory_type == ort::OrtDeviceMemoryType_DEFAULT, |id| {
                                id == desc
                            })
                })
            })
    }
}

pub(super) struct DeviceBoundary {
    pub(super) info: *const ort::OrtMemoryInfo,
    // This is also the allocation scope: unique to a configured factory, or
    // to this runtime when the factory is not shared.
    pub(super) transaction: Arc<Mutex<DeviceTransaction>>,
}

impl DeviceBoundary {
    fn accepts_resident(&self, buffer: &DeviceBuffer) -> bool {
        buffer.info == self.info
            && buffer
                .runtime()
                .device
                .as_ref()
                .is_some_and(|origin| Arc::ptr_eq(&origin.transaction, &self.transaction))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum DeviceTransaction {
    #[default]
    Idle,
    Acquiring,
    Quarantined,
}

fn lock_idle(
    scope: &Mutex<DeviceTransaction>,
) -> Result<std::sync::MutexGuard<'_, DeviceTransaction>> {
    let transaction = scope.lock().map_err(|_| {
        kernel_error(
            "transaction lock is poisoned; restart the process before using this device profile",
        )
    })?;
    match *transaction {
        DeviceTransaction::Idle => Ok(transaction),
        DeviceTransaction::Acquiring => Err(kernel_error(
            "Device invocation is reserved by an external producer; retry after its acquisition completes",
        )),
        DeviceTransaction::Quarantined => Err(kernel_error(
            "a previous submission has no completion receipt; this Device execution boundary is quarantined, restart the process before retrying",
        )),
    }
}

type ValidateExternalRangeV1 =
    unsafe extern "C" fn(*mut ort::OrtSyncStreamImpl, usize, usize) -> *mut ort::OrtStatus;

pub(super) struct InvocationStream {
    pub(super) raw: *mut ort::OrtSyncStreamImpl,
    release: unsafe extern "C" fn(*mut ort::OrtSyncStreamImpl),
    runtime: Arc<PluginRuntime>,
}

impl InvocationStream {
    pub(super) fn validate_external_device_range(
        &self,
        runtime: &Arc<PluginRuntime>,
        address: usize,
        bytes: usize,
    ) -> Result<()> {
        self.validate_external_range_with(runtime, address, bytes, || {
            self.runtime.lib.extensions().validate_external_device_range
        })
    }

    fn validate_external_range_with(
        &self,
        runtime: &Arc<PluginRuntime>,
        address: usize,
        bytes: usize,
        negotiate: impl FnOnce() -> Option<ValidateExternalRangeV1>,
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.runtime, runtime) {
            return Err(kernel_error(
                "external range requires the exact invocation runtime; use its retained stream",
            ));
        }
        let validate = negotiate().ok_or_else(|| {
            kernel_error(
                "plugin lacks external device range validation v1; use plugin-owned storage",
            )
        })?;
        super::host::check_status(
            &runtime.path,
            "nxrt_ep_validate_external_device_range_v1",
            unsafe { validate(self.raw, address, bytes) },
        )
    }

    fn create(runtime: &Arc<PluginRuntime>, boundary: &DeviceBoundary) -> Result<Option<Self>> {
        let factory = unsafe { &*runtime.factory };
        if !factory
            .IsStreamAware
            .is_some_and(|is_aware| unsafe { is_aware(runtime.factory) })
        {
            return Ok(None);
        }

        let mut raw = ptr::null_mut();
        let ep = unsafe { &*runtime.ep };
        let status = if ep.ort_version_supported >= 23
            && let Some(create) = ep.CreateSyncStreamForDevice
        {
            unsafe { create(runtime.ep, boundary.info.cast(), &mut raw) }
        } else {
            let create = factory.CreateSyncStreamForDevice.ok_or_else(|| {
                kernel_error(
                    "stream-aware plugin has no stream creator; supply CreateSyncStreamForDevice",
                )
            })?;
            unsafe { create(runtime.factory, boundary.info.cast(), ptr::null(), &mut raw) }
        };
        let owner = if raw.is_null() {
            None
        } else {
            unsafe { (*raw).Release }.map(|release| Self {
                raw,
                release,
                runtime: Arc::clone(runtime),
            })
        };
        super::host::check_status(&runtime.path, "CreateSyncStreamForDevice", status)?;
        let owner = owner
            .ok_or_else(|| kernel_error("stream creator did not return a stream with Release"))?;
        let table = unsafe { &*raw };
        if !(23..=ort::ORT_API_VERSION).contains(&table.ort_version_supported)
            || table.Flush.is_none()
            || table.GetHandle.is_none()
        {
            return Err(kernel_error(
                "stream requires a compatible ABI, GetHandle, and Flush; use a complete stream-aware plugin",
            ));
        }
        Ok(Some(owner))
    }

    fn flush(&self, index: usize) -> Result<()> {
        let flush = unsafe { (*self.raw).Flush }.expect("validated stream");
        let status = unsafe { flush(self.raw) };
        check_compute_status(&self.runtime.path, index, status)
            .map_err(|e| kernel_error(format!("OrtSyncStreamImpl.Flush: {e}")))
    }
}

impl Drop for InvocationStream {
    fn drop(&mut self) {
        unsafe { (self.release)(self.raw) };
    }
}

pub(super) struct DeviceBuffer {
    pub(super) token: *mut c_void,
    pub(super) len: usize,
    pub(super) info: *const ort::OrtMemoryInfo,
    owner: DeviceBufferOwner,
}

enum DeviceBufferOwner {
    Ort(Rc<DeviceAllocator>),
    ConfiguredCuda {
        allocation: Box<CudaPluginBuffer>,
        runtime: Arc<PluginRuntime>,
    },
}

/// An opaque, completed allocation from a Native plugin invocation.
/// It is thread-local and can be rebound to its originating runtime or another
/// plan using the same configured CUDA factory and registered allocator.
pub struct PluginDeviceTensor(HostOrtValue);

impl PluginDeviceTensor {
    /// Borrow the underlying configured-factory owner, if this tensor was
    /// bound from a CUDA runtime allocation. Use it to grow backing without
    /// replacing the tensor or changing its physical shape.
    pub fn cuda_allocation(&self) -> Option<&CudaPluginBuffer> {
        let HostOrtValueStorage::Resident(buffer) = &self.0.storage else {
            unreachable!("a resident tensor owns a Device allocation");
        };
        match &buffer.owner {
            DeviceBufferOwner::ConfiguredCuda { allocation, .. } => Some(allocation.as_ref()),
            DeviceBufferOwner::Ort(_) => None,
        }
    }
}

/// A Host seed or completed device allocation for a resident invocation.
pub enum PluginDeviceInput<'a> {
    /// Contiguous native-endian bytes of the compiled input's shape and dtype.
    Host(&'a [u8]),
    Resident(&'a PluginDeviceTensor),
    /// Transfer the unique device allocation to this invocation as an input.
    /// The plan must have certified the paired resident output via
    /// [`super::PluginCompiledKernel::prepare_device_invocation_with_aliases`].
    InPlace(PluginDeviceTensor),
    /// Seed a configured in-place pair from native-endian Host bytes. The
    /// upload and its paired output use one new device allocation.
    InPlaceHost(&'a [u8]),
}

/// Pair of indices in the compiled plan's input and output order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PluginDeviceAlias {
    pub input: usize,
    pub output: usize,
}

#[derive(Clone)]
pub(super) struct DeviceAliases {
    by_input: HashMap<usize, usize>,
}

impl DeviceAliases {
    pub(super) fn new(aliases: &[PluginDeviceAlias]) -> Self {
        Self {
            by_input: aliases
                .iter()
                .map(|pair| (pair.input, pair.output))
                .collect(),
        }
    }
}

/// Completion disposition for one compiled output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PluginOutputDisposition {
    Host,
    Resident,
}

/// One completed output, in compiled port order.
pub enum PluginDeviceOutput {
    /// Contiguous native-endian tensor bytes.
    Host(Vec<u8>),
    Resident(PluginDeviceTensor),
}

struct DeviceAllocator {
    raw: *mut ort::OrtAllocator,
    release: unsafe extern "C" fn(*mut ort::OrtEpFactory, *mut ort::OrtAllocator),
    free: unsafe extern "C" fn(*mut ort::OrtAllocator, *mut c_void),
    runtime: Arc<PluginRuntime>,
}

pub(super) struct DeviceScratch {
    allocator: Rc<DeviceAllocator>,
    info: *const ort::OrtMemoryInfo,
    live: HashSet<*mut c_void>,
    buffers: Vec<DeviceBuffer>,
    recording_slot: Option<usize>,
}

impl DeviceScratch {
    pub(super) fn allocate(
        &mut self,
        info: *const ort::OrtMemoryInfo,
        bytes: usize,
    ) -> Result<*mut c_void> {
        if memory_info::identity(info)
            .is_none_or(|identity| Some(identity) != memory_info::identity(self.info))
        {
            return Err(kernel_error(
                "scratch memory descriptor differs from the registered device; request scratch on this invocation's device",
            ));
        }
        if let Some(slot) = &mut self.recording_slot {
            let buffer = self.buffers.get(*slot).filter(|buffer| buffer.len == bytes.max(1))
                .ok_or_else(|| kernel_error(format!(
                    "capture scratch request {slot} changed to {bytes} bytes after warmup; capture only the warmed execution path"
                )))?;
            *slot += 1;
            return Ok(buffer.token);
        }
        let buffer = self.allocator.allocate(
            &TensorSpec {
                dtype: DataType::Uint8,
                shape: vec![bytes],
                len: bytes.max(1),
            },
            self.info,
            &mut self.live,
        )?;
        let token = buffer.token;
        self.buffers.push(buffer);
        Ok(token)
    }
}

impl DeviceBuffer {
    fn runtime(&self) -> &Arc<PluginRuntime> {
        match &self.owner {
            DeviceBufferOwner::Ort(allocator) => &allocator.runtime,
            DeviceBufferOwner::ConfiguredCuda { runtime, .. } => runtime,
        }
    }

    fn bind(self, runtime: &Arc<PluginRuntime>, spec: &TensorSpec) -> Result<HostOrtValue> {
        if !Arc::ptr_eq(self.runtime(), runtime)
            || !runtime
                .device
                .as_ref()
                .is_some_and(|device| device.info == self.info)
            || self.len != spec.len
        {
            return Err(kernel_error(format!(
                "cannot bind {:?} {:?}: expected {} bytes from this plan's registered device allocator, got {} bytes; allocate the tensor from this plan",
                spec.dtype, spec.shape, spec.len, self.len
            )));
        }
        spec.value(HostOrtValueStorage::Device(self))
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if let DeviceBufferOwner::Ort(allocator) = &self.owner {
            unsafe { (allocator.free)(allocator.raw, self.token) };
        }
    }
}

impl Drop for DeviceAllocator {
    fn drop(&mut self) {
        unsafe { (self.release)(self.runtime.factory, self.raw) };
    }
}

pub(super) fn kernel_error(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("Native plugin device execution: {reason}"))
}

#[derive(Clone)]
struct TensorSpec {
    dtype: DataType,
    shape: Vec<usize>,
    len: usize,
}

impl TensorSpec {
    fn new(graph: &Graph, id: ValueId) -> Result<Self> {
        TensorShape::new(graph, id)?.resolve(&HashMap::new(), false)
    }
}

#[derive(Clone)]
struct TensorShape {
    name: Option<String>,
    dtype: DataType,
    dims: Vec<Dim>,
}

impl TensorShape {
    fn new(graph: &Graph, id: ValueId) -> Result<Self> {
        let value = graph.value(id);
        let dtype = value.tensor_dtype().filter(|dtype| {
            (dtype.is_float() || dtype.is_int() || dtype.is_complex())
                && dtype.byte_size() > 0 && !dtype.is_sub_byte()
        }).ok_or_else(|| kernel_error(format!(
            "value {:?} needs a byte-aligned numeric dtype; use the Host profile for this boundary", value.name,
        )))?;
        let dims = value.tensor_shape().ok_or_else(|| {
            kernel_error(format!(
                "value {:?} needs a ranked tensor shape; supply a ranked Device boundary",
                value.name
            ))
        })?;
        Ok(Self {
            name: value.name.clone(),
            dtype,
            dims: dims.clone(),
        })
    }

    fn resolve(&self, extents: &HashMap<SymbolId, usize>, allow_empty: bool) -> Result<TensorSpec> {
        let dtype = self.dtype;
        let shape = self.dims
            .iter()
            .enumerate()
            .map(|(axis, dim)| match *dim {
                Dim::Static(extent) => Ok(extent),
                Dim::Symbolic(symbol) => extents.get(&symbol).copied().ok_or_else(|| {
                    kernel_error(format!(
                        "value {:?} needs a concrete shape: axis {axis} has unresolved symbol {symbol:?}; use a static model or the Host profile",
                        self.name
                    ))
                }),
            })
            .collect::<Result<Vec<_>>>()?;
        let len = checked_expected_bytes(dtype, &shape).filter(|&len| (allow_empty || len > 0) && len <= isize::MAX as usize)
            .ok_or_else(|| kernel_error(format!("value {:?} has an empty or oversized {dtype:?} shape {shape:?}; bind a nonempty addressable tensor", self.name)))?;
        Ok(TensorSpec { dtype, shape, len })
    }
}

impl TensorSpec {
    fn validate(
        &self,
        label: &str,
        dtype: DataType,
        shape: &[usize],
        cpu_contiguous: bool,
    ) -> Result<()> {
        if !cpu_contiguous || self.dtype != dtype || self.shape != shape {
            return Err(kernel_error(format!(
                "{label} expects contiguous, zero-offset CPU {:?} {:?}, got {dtype:?} {shape:?}; materialize the expected Host tensor",
                self.dtype, self.shape,
            )));
        }
        Ok(())
    }

    fn value(&self, storage: HostOrtValueStorage) -> Result<HostOrtValue> {
        Ok(HostOrtValue {
            tensor: HostTensorTypeAndShapeInfo::concrete(self.dtype, &self.shape)
                .map_err(kernel_error)?,
            storage,
        })
    }
}

#[derive(Clone)]
pub(super) struct Partition {
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
    staged_only: bool,
}

#[derive(Clone)]
pub(super) enum DeviceContract {
    Static(Partition),
    Explicit(PartitionTemplate),
}

pub(super) fn has_symbolic_boundary(graph: &Graph) -> bool {
    graph.inputs().iter().chain(graph.outputs()).any(|&id| {
        graph.values().contains(id)
            && graph
                .value(id)
                .tensor_shape()
                .is_some_and(|shape| shape.iter().any(|dim| matches!(dim, Dim::Symbolic(_))))
    })
}

impl DeviceContract {
    pub(super) fn partition_for_host_bindings(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &[TensorMut<'_>],
    ) -> Result<std::borrow::Cow<'_, Partition>> {
        use std::borrow::Cow;
        let Self::Explicit(template) = self else {
            return self.static_partition().map(Cow::Borrowed);
        };
        if template.inputs.len() != inputs.len() || template.outputs.len() != outputs.len() {
            return Err(kernel_error(format!(
                "compiled Device boundary expects {} inputs and {} outputs, got {} and {}; bind every port",
                template.inputs.len(),
                template.outputs.len(),
                inputs.len(),
                outputs.len(),
            )));
        }
        let mut extents = HashMap::new();
        for (port, shape) in template.inputs.iter().chain(&template.outputs).zip(
            inputs
                .iter()
                .map(|input| input.shape)
                .chain(outputs.iter().map(|output| output.shape)),
        ) {
            if port.dims.len() != shape.len() {
                return Err(kernel_error(format!(
                    "rank mismatch at Device port {:?}: expected {}, got {}; bind the compiled geometry",
                    port.name,
                    port.dims.len(),
                    shape.len()
                )));
            }
            for (axis, (&dim, &actual)) in port.dims.iter().zip(shape).enumerate() {
                if let Dim::Symbolic(symbol) = dim
                    && extents
                        .insert(symbol, actual)
                        .is_some_and(|prior| prior != actual)
                {
                    return Err(kernel_error(format!(
                        "conflicting Device extent for {symbol:?} at port {:?} axis {axis}; bind one consistent extent per symbol",
                        port.name,
                    )));
                }
            }
        }
        template.resolve(&extents, true).map(Cow::Owned)
    }

    pub(super) fn static_partition(&self) -> Result<&Partition> {
        match self {
            Self::Static(partition) => Ok(partition),
            Self::Explicit(_) => Err(kernel_error(
                "this Device plan requires explicit invocation extents; prepare a Device invocation and supply the symbol bindings",
            )),
        }
    }

    pub(super) fn resident_output_count(&self) -> Result<usize> {
        match self {
            Self::Static(partition) => {
                partition.require_resident()?;
                Ok(partition.output_count())
            }
            Self::Explicit(template) => Ok(template.outputs.len()),
        }
    }

    pub(super) fn resident_input_count(&self) -> usize {
        match self {
            Self::Static(partition) => partition.input_count(),
            Self::Explicit(template) => template.inputs.len(),
        }
    }

    pub(super) fn invocation_partition(
        &self,
        extents: Option<&HashMap<SymbolId, usize>>,
    ) -> Result<std::borrow::Cow<'_, Partition>> {
        use std::borrow::Cow;
        match (self, extents) {
            (Self::Static(partition), None) => Ok(Cow::Borrowed(partition)),
            (Self::Explicit(template), Some(extents)) => {
                template.resolve(extents, true).map(Cow::Owned)
            }
            (Self::Static(_), Some(_)) => Err(kernel_error(
                "static Device invocation does not accept extents; omit the symbol bindings",
            )),
            (Self::Explicit(_), None) => Err(kernel_error(
                "this Device plan requires explicit invocation extents; supply the symbol bindings",
            )),
        }
    }
}

#[derive(Clone)]
pub(super) struct PartitionTemplate {
    inputs: Vec<TensorShape>,
    outputs: Vec<TensorShape>,
}

impl Partition {
    pub(super) fn staged_only(mut self) -> Self {
        self.staged_only = true;
        self
    }

    pub(super) fn require_resident(&self) -> Result<()> {
        if self.staged_only {
            return Err(kernel_error(
                "staged Device partitions do not expose resident tensors or external bindings; use the strict Device profile",
            ));
        }
        Ok(())
    }
    pub(super) fn input_count(&self) -> usize {
        self.inputs.len()
    }

    pub(super) fn output_count(&self) -> usize {
        self.outputs.len()
    }

    pub(super) fn new(graph: &Graph) -> Result<Self> {
        PartitionTemplate::new(graph)?.resolve(&HashMap::new(), false)
    }

    pub(super) fn bind_cuda_input(
        &self,
        runtime: &Arc<PluginRuntime>,
        index: usize,
        allocation: CudaPluginBuffer,
    ) -> Result<PluginDeviceTensor> {
        self.require_resident()?;
        let spec = self.inputs.get(index).ok_or_else(|| {
            kernel_error(format!(
                "CUDA input {index} is out of range for a {}-input Device invocation",
                self.input_count()
            ))
        })?;
        let factory = runtime.cuda_factory_owner.as_ref().ok_or_else(|| {
            kernel_error(
                "CUDA allocations require a Device graph compiled from their configured factory",
            )
        })?;
        factory.verify_owned(&allocation, "bind_cuda_input", "input")?;
        let info = runtime
            .device
            .as_ref()
            .expect("configured Device boundary")
            .info;
        let descriptor = memory_info::identity(info)
            .ok_or_else(|| {
                kernel_error(
                    "CUDA allocation has no registered device descriptor; recreate the factory",
                )
            })?
            .0;
        let alignment = descriptor.alignment.max(spec.dtype.byte_size());
        if allocation.len() != spec.len || !allocation.as_ptr().addr().is_multiple_of(alignment) {
            return Err(kernel_error(format!(
                "CUDA input {index} with {:?} {:?} needs {} bytes aligned to {alignment}; allocate the exact compiled tensor",
                spec.dtype, spec.shape, spec.len
            )));
        }
        let buffer = DeviceBuffer {
            token: allocation.as_ptr().cast_mut(),
            len: allocation.len(),
            info,
            owner: DeviceBufferOwner::ConfiguredCuda {
                allocation: Box::new(allocation),
                runtime: Arc::clone(runtime),
            },
        };
        buffer.bind(runtime, spec).map(resident_output)
    }
}

impl PartitionTemplate {
    pub(super) fn new(graph: &Graph) -> Result<Self> {
        let inputs: HashSet<_> = graph.inputs().iter().copied().collect();
        let outputs: HashSet<_> = graph.outputs().iter().copied().collect();
        if graph.nodes().is_empty()
            || inputs.is_empty()
            || inputs.len() != graph.inputs().len()
            || outputs.is_empty()
            || outputs.len() != graph.outputs().len()
            || !inputs.is_disjoint(&outputs)
            || !graph.sparse_initializers().is_empty()
            || !graph.subgraphs().is_empty()
            || !graph.model_functions.is_empty()
        {
            return Err(kernel_error(
                "a nonempty graph with distinct explicit inputs and separate outputs is required; use the Host profile for sparse initializers, control flow, or aliases",
            ));
        }
        let constants: HashSet<_> = graph.initializers().keys().copied().collect();
        for (&id, weight) in graph.initializers() {
            if !graph.values().contains(id)
                || inputs.contains(&id)
                || outputs.contains(&id)
                || matches!(weight, nxrt_ir::WeightRef::Unresolved { .. })
            {
                return Err(kernel_error(format!(
                    "initializer {id:?} must have immutable dense backing and cannot alias external I/O; use the Host profile"
                )));
            }
            let spec = TensorSpec::new(graph, id)?;
            if spec.dtype != weight.dtype() || spec.shape != weight.dims() {
                return Err(kernel_error(format!(
                    "initializer {id:?} dtype or dimensions disagree with its static graph type; repair the initializer"
                )));
            }
        }
        let order = graph.topological_order().map_err(|error| {
            kernel_error(format!(
                "invalid Device partition topology: {error}; supply an acyclic graph"
            ))
        })?;
        let mut producers = HashMap::new();
        for id in order {
            let node = graph.node(id);
            if node.has_runtime_artifact()
                || node.inputs().iter().flatten().any(|value| {
                    !inputs.contains(value)
                        && !constants.contains(value)
                        && !producers.contains_key(value)
                })
            {
                return Err(kernel_error(format!(
                    "node {:?} has an opaque artifact or input outside the explicit Device partition; use the Host profile",
                    node.name
                )));
            }
            for &value in node.outputs().iter().flatten() {
                if !graph.values().contains(value)
                    || inputs.contains(&value)
                    || constants.contains(&value)
                {
                    return Err(kernel_error(format!(
                        "node {:?} has an unknown or aliased output; use distinct explicit Device bindings",
                        node.name
                    )));
                }
                if producers.insert(value, id).is_some() {
                    return Err(kernel_error(
                        "Device partition has multiple producers for one value; supply an SSA graph",
                    ));
                }
            }
        }
        // No work may lie outside the dependency closure of the output boundary.
        let mut pending = graph.outputs().to_vec();
        let mut reached = HashSet::new();
        let mut used_inputs = HashSet::new();
        while let Some(value) = pending.pop() {
            if let Some(&id) = producers.get(&value) {
                if reached.insert(id) {
                    pending.extend(graph.node(id).inputs().iter().flatten().copied());
                }
            } else {
                used_inputs.insert(value);
            }
        }
        if reached.len() != graph.nodes().len()
            || used_inputs != inputs.union(&constants).copied().collect()
            || inputs.iter().any(|&id| !graph.values().contains(id))
        {
            return Err(kernel_error(
                "the Device outputs must depend on every node, explicit input and initializer; use one closed region or the Host profile",
            ));
        }
        Ok(Self {
            inputs: graph
                .inputs()
                .iter()
                .map(|&id| TensorShape::new(graph, id))
                .collect::<Result<_>>()?,
            outputs: graph
                .outputs()
                .iter()
                .map(|&id| TensorShape::new(graph, id))
                .collect::<Result<_>>()?,
        })
    }

    pub(super) fn resolve(
        &self,
        extents: &HashMap<SymbolId, usize>,
        allow_empty_inputs: bool,
    ) -> Result<Partition> {
        Ok(Partition {
            staged_only: false,
            inputs: self
                .inputs
                .iter()
                .map(|shape| shape.resolve(extents, allow_empty_inputs))
                .collect::<Result<_>>()?,
            outputs: self
                .outputs
                .iter()
                .map(|shape| shape.resolve(extents, false))
                .collect::<Result<_>>()?,
        })
    }
}

struct Transfer {
    raw: *mut ort::OrtDataTransferImpl,
    release: unsafe extern "C" fn(*mut ort::OrtDataTransferImpl),
    runtime: Arc<PluginRuntime>,
}

impl Transfer {
    fn create(runtime: &Arc<PluginRuntime>) -> Result<Self> {
        let create = unsafe { (*runtime.factory).CreateDataTransfer }.ok_or_else(|| {
            kernel_error("factory has no CreateDataTransfer; use a plugin supporting synchronous device transfers")
        })?;
        let mut raw = ptr::null_mut();
        let status = unsafe { create(runtime.factory, &mut raw) };
        let owner = if let Some(raw) = std::ptr::NonNull::new(raw) {
            unsafe { raw.as_ref().Release }.map(|release| Self {
                raw: raw.as_ptr(),
                release,
                runtime: Arc::clone(runtime),
            })
        } else {
            None
        };
        super::host::check_status(&runtime.path, "OrtEpFactory.CreateDataTransfer", status)?;
        owner.ok_or_else(|| kernel_error("CreateDataTransfer did not return a releasable transfer; use a complete device plugin"))
    }

    fn check_pair(
        &self,
        action: &str,
        src: *const ort::OrtMemoryDevice,
        dst: *const ort::OrtMemoryDevice,
    ) -> Result<()> {
        let table = unsafe { &*self.raw };
        if !(23..=ort::ORT_API_VERSION).contains(&table.ort_version_supported) {
            return Err(kernel_error(format!(
                "{action} transfer ABI {} is not supported; rebuild the plugin with a compatible ORT ABI",
                table.ort_version_supported
            )));
        }
        let can_copy = table
            .CanCopy
            .ok_or_else(|| kernel_error("transfer has no CanCopy; use a complete device plugin"))?;
        if table.CopyTensors.is_none() {
            return Err(kernel_error(
                "transfer has no CopyTensors; use a complete device plugin",
            ));
        }
        if !unsafe { can_copy(self.raw, src, dst) } {
            return Err(kernel_error(format!(
                "{action} was rejected by CanCopy for {:?} -> {:?}; use a plugin supporting this device/Host pair",
                memory_info::memory_device(src),
                memory_info::memory_device(dst)
            )));
        }
        Ok(())
    }

    fn copy(
        &self,
        index: usize,
        action: &str,
        src: &HostOrtValue,
        dst: &mut HostOrtValue,
    ) -> Result<()> {
        self.copy_with_stream(index, action, src, dst, None)
    }

    fn copy_with_stream(
        &self,
        index: usize,
        action: &str,
        src: &HostOrtValue,
        dst: &mut HostOrtValue,
        stream: Option<&InvocationStream>,
    ) -> Result<()> {
        let src_mem = src.memory_info().cast();
        let dst_mem = dst.memory_info().cast();
        let device = self
            .runtime
            .device
            .as_ref()
            .expect("device runtime")
            .info
            .cast();
        let host = memory_info::host_cpu_memory_device();
        let desc = memory_info::memory_device(device);
        let matched = match (
            memory_info::memory_device(src_mem),
            memory_info::memory_device(dst_mem),
        ) {
            (Some(a), Some(b)) => (a == host && Some(b) == desc) || (Some(a) == desc && b == host),
            _ => false,
        };
        if !matched
            || src.tensor.dtype != dst.tensor.dtype
            || src.tensor.dims != dst.tensor.dims
            || src.byte_len() != dst.byte_len()
        {
            return Err(kernel_error(format!(
                "{action} descriptor, shape, dtype or byte extent mismatch; use matching tensors from the registered allocator"
            )));
        }
        let copy =
            unsafe { (*self.raw).CopyTensors }.expect("both copy directions were preflighted");
        let mut source = ptr::from_ref(src).cast();
        let mut destination = ptr::from_mut(dst).cast();
        let mut stream_handle = stream.map(|stream| stream.raw.cast());
        let streams = stream_handle
            .as_mut()
            .map_or(ptr::null_mut(), ptr::from_mut);
        let status = unsafe { copy(self.raw, &mut source, &mut destination, streams, 1) };
        check_compute_status(&self.runtime.path, index, status)
            .map_err(|e| kernel_error(format!("{action}: {e}")))
    }
}

impl Drop for Transfer {
    fn drop(&mut self) {
        unsafe { (self.release)(self.raw) };
    }
}

impl DeviceAllocator {
    fn create(runtime: &Arc<PluginRuntime>, info: *const ort::OrtMemoryInfo) -> Result<Rc<Self>> {
        let factory = unsafe { &*runtime.factory };
        let create = factory.CreateAllocator.ok_or_else(|| kernel_error("factory has no CreateAllocator; use a plugin that provides its registered allocator"))?;
        let release = factory.ReleaseAllocator.ok_or_else(|| {
            kernel_error(
                "factory has no ReleaseAllocator; use a plugin that owns its allocator lifecycle",
            )
        })?;
        let mut raw = ptr::null_mut();
        let status = unsafe { create(runtime.factory, info, ptr::null(), &mut raw) };
        let owner = if raw.is_null() {
            None
        } else if let Some(free) = unsafe { (*raw).Free } {
            Some(Rc::new(Self {
                raw,
                release,
                free,
                runtime: Arc::clone(runtime),
            }))
        } else {
            unsafe { release(runtime.factory, raw) };
            None
        };
        super::host::check_status(&runtime.path, "OrtEpFactory.CreateAllocator", status)?;
        let owner = owner.ok_or_else(|| kernel_error("CreateAllocator did not return an allocator with Free; use a complete device plugin"))?;
        let get_info = unsafe { (*raw).Info }.ok_or_else(|| {
            kernel_error("allocator has no Info callback; return its registered descriptor")
        })?;
        let actual = memory_info::identity(unsafe { get_info(raw) });
        let expected = memory_info::identity(info);
        if actual.is_none() || actual != expected {
            return Err(kernel_error(format!(
                "allocator descriptor {actual:?} differs from registered device descriptor {expected:?}; return the same memory identity including alignment"
            )));
        }
        Ok(owner)
    }

    fn allocate(
        self: &Rc<Self>,
        spec: &TensorSpec,
        info: *const ort::OrtMemoryInfo,
        live: &mut HashSet<*mut c_void>,
    ) -> Result<DeviceBuffer> {
        let alloc = unsafe { (*self.raw).Alloc }.ok_or_else(|| {
            kernel_error("allocator has no Alloc callback; use a complete device plugin")
        })?;
        // Empty inputs still carry a real Device pointer, but no payload.
        let allocation_len = spec.len.max(spec.dtype.byte_size());
        let token = unsafe { alloc(self.raw, allocation_len) };
        if token.is_null() {
            return Err(kernel_error(format!(
                "allocator rejected {} bytes for {:?} {:?}; reduce tensor size or check device memory",
                allocation_len, spec.dtype, spec.shape
            )));
        }
        if !live.insert(token) {
            return Err(kernel_error(
                "allocator returned the same live token twice; use an allocator that keeps input and output storage separate",
            ));
        }
        Ok(DeviceBuffer {
            token,
            len: spec.len,
            info,
            owner: DeviceBufferOwner::Ort(Rc::clone(self)),
        })
    }
}

struct State {
    shared: Arc<PluginKernelShared>,
    raw: *mut c_void,
    release: unsafe extern "C" fn(*mut ort::OrtNodeComputeInfo, *mut c_void),
}

impl State {
    fn create(shared: &Arc<PluginKernelShared>) -> Result<Self> {
        let release = shared.release_state.ok_or_else(|| {
            kernel_error("compute info has no ReleaseState; provide same-thread state teardown")
        })?;
        let mut state = Self {
            shared: Arc::clone(shared),
            raw: ptr::null_mut(),
            release,
        };
        let status = shared.call_create_state(&mut state.raw);
        check_compute_status(&shared.runtime.path, shared.index, status)?;
        Ok(state)
    }
}

impl Drop for State {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.release)(self.shared.info, self.raw) };
        }
    }
}

pub(super) struct HostStaging {
    data: std::ptr::NonNull<u8>,
    layout: std::alloc::Layout,
}

impl HostStaging {
    fn new(spec: &TensorSpec) -> Result<Self> {
        let layout = std::alloc::Layout::from_size_align(spec.len, spec.dtype.byte_size())
            .map_err(|e| {
                kernel_error(format!(
                    "invalid Host staging layout for {:?} {:?}: {e}; reduce the tensor size",
                    spec.dtype, spec.shape
                ))
            })?;
        // TensorSpec proves a nonzero extent. Keep the original writable
        // allocation pointer, not one derived from a shared byte borrow.
        let data = std::ptr::NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) }).ok_or_else(
            || {
                kernel_error(format!(
                    "cannot allocate {} Host staging bytes; reduce the tensor size",
                    spec.len
                ))
            },
        )?;
        Ok(Self { data, layout })
    }

    pub(super) fn ptr(&self) -> *mut u8 {
        self.data.as_ptr()
    }

    pub(super) fn len(&self) -> usize {
        self.layout.size()
    }
}

impl Drop for HostStaging {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr(), self.layout) };
    }
}

#[allow(
    clippy::mem_forget,
    reason = "unfenced device work may retain these owners until process exit"
)]
fn quarantine_submission(
    transaction: &mut DeviceTransaction,
    owners: impl Sized,
    error: EpError,
) -> EpError {
    *transaction = DeviceTransaction::Quarantined;
    // Without completion, owners must survive for the process lifetime.
    let _owners = std::mem::ManuallyDrop::new(owners);
    kernel_error(format!(
        "{error}; withheld the output and quarantined the submission because completion is unproven; restart the process before retrying"
    ))
}

fn compute_and_flush(
    context: &mut HostKernelContext<'_>,
    runtime: &PluginRuntime,
    index: usize,
    compute: impl FnOnce(*mut ort::OrtKernelContext) -> ort::OrtStatusPtr,
) -> Result<()> {
    let status = compute(ptr::from_mut(context).cast());
    check_compute_status(&runtime.path, index, status)?;
    if let Some(stream) = &context.stream {
        stream.flush(index)?;
    }
    Ok(())
}

enum SubmissionInput<'a> {
    Staged(Option<HostOrtValue>),
    Empty,
    Resident(&'a HostOrtValue),
    InPlace(Option<HostOrtValue>),
    InPlaceStaged(Option<HostOrtValue>),
    // The closure owns the producer and its code image before acquisition.
    // It must order producer work on the given stream and return the address
    // of a stable, nonaliasing view matching the compiled input spec.
    External(Box<dyn FnMut(usize) -> Result<usize>>),
}

enum SubmissionCompletion {
    Readback(Vec<HostOrtValue>),
    Resident,
    Selective(Vec<(usize, HostOrtValue)>),
    Capture(NxrtDeviceComputeCaptureApiV1),
}

enum Submission {
    Values(Vec<HostOrtValue>),
    Capture(Box<CapturedDeviceInvocation>),
}

impl Submission {
    fn into_values(self) -> Vec<HostOrtValue> {
        match self {
            Self::Values(values) => values,
            Self::Capture(_) => unreachable!("ordinary submission requested Device values"),
        }
    }
}

fn stage_bytes(spec: &TensorSpec, bytes: &[u8]) -> Result<HostOrtValue> {
    let staging = HostStaging::new(spec)?;
    debug_assert_eq!(staging.len(), bytes.len());
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), staging.ptr(), bytes.len()) };
    spec.value(HostOrtValueStorage::Staging(staging))
}

fn stage_input(spec: &TensorSpec, bytes: &[u8]) -> Result<SubmissionInput<'static>> {
    stage_bytes(spec, bytes).map(|value| SubmissionInput::Staged(Some(value)))
}

fn submit(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    inputs: Vec<SubmissionInput<'_>>,
    mut completion: SubmissionCompletion,
    aliases: Option<&DeviceAliases>,
    before_readback: impl FnOnce(&mut [HostOrtValue]) -> Result<()>,
) -> Result<Submission> {
    let legacy_readback = matches!(completion, SubmissionCompletion::Readback(_));
    let capturing = matches!(completion, SubmissionCompletion::Capture(_));
    let readback = legacy_readback
        || capturing
        || matches!(&completion, SubmissionCompletion::Selective(staging) if !staging.is_empty());
    let runtime = &shared.runtime;
    let boundary = runtime.device.as_ref().expect("device runtime");
    // Producers and unprocessed inputs must drop after the transaction guard.
    let mut producers = Vec::new();
    let mut inputs = inputs;
    let mut transaction = lock_idle(&boundary.transaction)?;
    if shared
        .capture_live
        .load(std::sync::atomic::Ordering::Relaxed)
    {
        return Err(kernel_error(
            "a live CUDA graph pins this compiled plan's kernel state; replay or retire it before running the plan again",
        ));
    }
    let mut live = HashSet::new();
    for (index, (spec, input)) in contract.inputs.iter().zip(&inputs).enumerate() {
        let in_place = matches!(
            input,
            SubmissionInput::InPlace(_) | SubmissionInput::InPlaceStaged(_)
        );
        if in_place != aliases.is_some_and(|aliases| aliases.by_input.contains_key(&index)) {
            return Err(kernel_error(format!(
                "input {index} must be passed as InPlace exactly when its output alias is configured"
            )));
        }
        if let Some(&output) = aliases.and_then(|map| map.by_input.get(&index)) {
            let target = &contract.outputs[output];
            if spec.dtype != target.dtype || spec.shape != target.shape || spec.len != target.len {
                return Err(kernel_error(format!(
                    "in-place input {index} and output {output} must have identical nonempty tensor shapes and dtypes"
                )));
            }
        }
        let resident = match input {
            SubmissionInput::Resident(value) => Some(*value),
            SubmissionInput::InPlace(value) => value.as_ref(),
            _ => None,
        };
        if let Some(value) = resident {
            let HostOrtValueStorage::Resident(buffer) = &value.storage else {
                unreachable!("resident tensor owns a Device allocation");
            };
            let expected = HostTensorTypeAndShapeInfo::concrete(spec.dtype, &spec.shape)
                .map_err(kernel_error)?;
            if in_place && (Rc::strong_count(buffer) != 1 || Rc::weak_count(buffer) != 0) {
                return Err(kernel_error(format!(
                    "in-place input {index} is not exclusively owned; release all other references before transferring it"
                )));
            }
            if !boundary.accepts_resident(buffer)
                || buffer.len != spec.len
                || value.tensor.dtype != expected.dtype
                || value.tensor.dims != expected.dims
                || !live.insert(buffer.token)
            {
                return Err(kernel_error(format!(
                    "resident input must be a distinct completed {:?} {:?} tensor from this exact runtime or the same configured CUDA factory and registered allocator",
                    spec.dtype, spec.shape
                )));
            }
        }
    }
    let stream = InvocationStream::create(runtime, boundary)?;
    if stream.is_none() && (!legacy_readback || contract.output_count() > 1) {
        return Err(kernel_error(
            "resident or multiple-output execution requires a stream-aware plugin with Flush",
        ));
    }
    let allocator = DeviceAllocator::create(runtime, boundary.info)?;
    let mut uploads = Vec::new();
    let mut device_inputs = Vec::with_capacity(inputs.len());
    let mut bound_outputs: HashMap<usize, HostOrtValue> = HashMap::new();
    for (index, (spec, input)) in contract.inputs.iter().zip(&mut inputs).enumerate() {
        let output = aliases.and_then(|map| map.by_input.get(&index)).copied();
        let value = match input {
            SubmissionInput::External(_) => {
                producers.push(index);
                device_inputs.push(None);
                continue;
            }
            SubmissionInput::Resident(value) => {
                let HostOrtValueStorage::Resident(buffer) = &value.storage else {
                    unreachable!("resident tensor owns a Device allocation");
                };
                spec.value(HostOrtValueStorage::Resident(Rc::clone(buffer)))?
            }
            SubmissionInput::InPlace(value) => {
                let mut value = value.take().expect("validated InPlace input");
                let HostOrtValueStorage::Resident(buffer) = value.storage else {
                    unreachable!("validated in-place owner");
                };
                let buffer = Rc::try_unwrap(buffer)
                    .unwrap_or_else(|_| unreachable!("in-place allocation was proven exclusive"));
                let read = read_only_device_value(spec, &buffer)?;
                value.storage = HostOrtValueStorage::Device(buffer);
                bound_outputs.insert(output.expect("validated input alias"), value);
                read
            }
            SubmissionInput::InPlaceStaged(staging) => {
                let output = output.expect("validated input alias");
                let buffer = allocator.allocate(spec, boundary.info, &mut live)?;
                let read = read_only_device_value(spec, &buffer)?;
                bound_outputs.insert(output, buffer.bind(runtime, spec)?);
                uploads.push((
                    index,
                    Some(output),
                    staging.take().expect("unprocessed alias seed"),
                ));
                read
            }
            SubmissionInput::Staged(staging) => {
                uploads.push((
                    index,
                    None,
                    staging.take().expect("unprocessed staged input"),
                ));
                allocator
                    .allocate(spec, boundary.info, &mut live)?
                    .bind(runtime, spec)?
            }
            SubmissionInput::Empty => allocator
                .allocate(spec, boundary.info, &mut live)?
                .bind(runtime, spec)?,
        };
        device_inputs.push(Some(value));
    }
    let upload_action = if legacy_readback {
        "Host-to-device upload"
    } else {
        "resident Host upload"
    };
    let transfer = if readback || !uploads.is_empty() {
        let transfer = Transfer::create(runtime)?;
        let host = memory_info::host_cpu_memory_info().cast();
        if capturing || !uploads.is_empty() {
            transfer.check_pair(upload_action, host, boundary.info.cast())?;
        }
        if readback {
            transfer.check_pair("device-to-Host readback", boundary.info.cast(), host)?;
        }
        Some(transfer)
    } else {
        None
    };
    let outputs = contract
        .outputs
        .iter()
        .enumerate()
        .map(|(index, spec)| {
            if let Some(value) = bound_outputs.remove(&index) {
                return Ok(value);
            }
            allocator
                .allocate(spec, boundary.info, &mut live)?
                .bind(runtime, spec)
        })
        .collect::<Result<_>>()?;
    let mut context = HostKernelContext::device(device_inputs, outputs);
    if stream.is_some() {
        context.device_scratch = Some(std::cell::RefCell::new(DeviceScratch {
            allocator,
            info: boundary.info,
            live,
            buffers: Vec::new(),
            recording_slot: None,
        }));
    }
    let state = State::create(shared)?;
    context.stream = stream;
    if !producers.is_empty() {
        let stream = context.stream.as_ref().ok_or_else(|| {
            kernel_error("external producer requires a stream-aware Device invocation")
        })?;
        let get_handle = unsafe { (*stream.raw).GetHandle }.expect("validated stream");
        let handle = unsafe { get_handle(stream.raw) } as usize;
        if handle == 0 {
            return Err(kernel_error(
                "external producer requires a non-null native invocation stream",
            ));
        }
        let mut addresses = Vec::with_capacity(producers.len());
        *transaction = DeviceTransaction::Acquiring;
        drop(transaction);
        let acquired = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for &index in &producers {
                let SubmissionInput::External(producer) = &mut inputs[index] else {
                    unreachable!("reserved producer input")
                };
                addresses.push((index, producer(handle)?));
            }
            Ok(())
        }))
        .unwrap_or_else(|_| {
            Err(kernel_error(
                "external producer panicked during stream acquisition",
            ))
        });
        transaction = boundary
            .transaction
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let acquired = acquired.and_then(|()| {
            for (index, address) in addresses {
                let spec = &contract.inputs[index];
                let stream = context.stream.as_ref().expect("retained stream");
                stream.validate_external_device_range(runtime, address, spec.len)?;
                let ptr = ptr::without_provenance_mut(address);
                let scratch = context
                    .device_scratch
                    .as_mut()
                    .expect("stream scratch")
                    .get_mut();
                if !scratch.live.insert(ptr) {
                    return Err(kernel_error(
                        "external producer address aliases another invocation binding",
                    ));
                }
                context.device_inputs_mut()[index] =
                    Some(spec.value(HostOrtValueStorage::ExternalDevice {
                        ptr,
                        len: spec.len,
                        info: boundary.info,
                    })?);
            }
            Ok(())
        });
        if let Err(error) = acquired {
            return match context
                .stream
                .as_ref()
                .expect("retained stream")
                .flush(shared.index)
            {
                Ok(()) => {
                    *transaction = DeviceTransaction::Idle;
                    Err(error)
                }
                Err(fence) => Err(quarantine_submission(
                    &mut transaction,
                    (state, context, inputs),
                    kernel_error(format!(
                        "{error}; fencing external acquisition failed: {fence}"
                    )),
                )),
            };
        }
    }
    let submitted = (|| {
        let stream = context.stream.take();
        let uploaded: Result<()> = (|| {
            for (index, output, src) in &uploads {
                let dst = match output {
                    Some(output) => &mut context.device_outputs_mut()[*output],
                    None => context.device_inputs_mut()[*index]
                        .as_mut()
                        .expect("required input"),
                };
                transfer
                    .as_ref()
                    .expect("upload transfer")
                    .copy_with_stream(
                        shared.index,
                        upload_action,
                        src,
                        dst,
                        if legacy_readback {
                            None
                        } else {
                            stream.as_ref()
                        },
                    )?;
            }
            Ok(())
        })();
        context.stream = stream;
        uploaded?;
        compute_and_flush(&mut context, runtime, shared.index, |context| unsafe {
            (shared.compute)(shared.info, state.raw, context)
        })?;
        let written = context.acquired_device_outputs()?;
        let copy = |src: &HostOrtValue, dst: &mut HostOrtValue| {
            transfer.as_ref().expect("readback transfer").copy(
                shared.index,
                "device-to-Host readback",
                src,
                dst,
            )
        };
        match &mut completion {
            SubmissionCompletion::Readback(staging) => {
                before_readback(staging)?;
                for (src, dst) in written.iter().zip(staging) {
                    copy(src, dst)?;
                }
            }
            SubmissionCompletion::Selective(staging) => {
                for (index, dst) in staging {
                    copy(&written[*index], dst)?;
                }
            }
            SubmissionCompletion::Resident | SubmissionCompletion::Capture(_) => {}
        }
        Ok(())
    })();
    if let Err(error) = submitted {
        return Err(quarantine_submission(
            &mut transaction,
            (state, context, transfer, uploads, completion, inputs),
            error,
        ));
    }
    *transaction = DeviceTransaction::Idle;
    shared
        .calls
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if let SubmissionCompletion::Capture(api) = completion {
        return record_device_invocation(
            &mut transaction,
            CapturedDeviceResources {
                state,
                context,
                transfer: transfer.expect("capture retains both transfer directions"),
            },
            contract,
            aliases,
            api,
        )
        .map(|capture| Submission::Capture(Box::new(capture)));
    }
    drop(state);
    drop(transfer);
    Ok(Submission::Values(match completion {
        SubmissionCompletion::Readback(staging) => staging,
        SubmissionCompletion::Resident => context.take_device_outputs(),
        SubmissionCompletion::Selective(staging) => {
            let mut outputs = context.take_device_outputs();
            for (index, host) in staging {
                outputs[index] = host;
            }
            outputs
        }
        SubmissionCompletion::Capture(_) => unreachable!("handled capture above"),
    }))
}

fn read_only_device_value(spec: &TensorSpec, buffer: &DeviceBuffer) -> Result<HostOrtValue> {
    // The paired output owns the allocation throughout Compute, including
    // failed and quarantined submissions. The input exposes no writable pointer.
    spec.value(HostOrtValueStorage::ExternalDevice {
        ptr: buffer.token.cast_const(),
        len: buffer.len,
        info: buffer.info,
    })
}

fn resident_output(value: HostOrtValue) -> PluginDeviceTensor {
    let HostOrtValueStorage::Device(buffer) = value.storage else {
        unreachable!("completed resident output owns a Device allocation");
    };
    PluginDeviceTensor(HostOrtValue {
        tensor: value.tensor,
        storage: HostOrtValueStorage::Resident(Rc::new(buffer)),
    })
}

struct CapturedDeviceResources {
    state: State,
    context: HostKernelContext<'static>,
    transfer: Transfer,
}

/// One captured, fixed-geometry Device invocation. Its bindings, kernel state
/// and warmed scratch are private and stay alive until the graph retires.
pub struct CapturedDeviceInvocation {
    resources: Option<CapturedDeviceResources>,
    contract: Partition,
    aliases: Option<DeviceAliases>,
    factory: CudaPluginFactoryHandle,
    api: NxrtDeviceComputeCaptureApiV1,
    token: DeviceGraphToken,
}

fn retire_capture(factory: &CudaPluginFactoryHandle, token: DeviceGraphToken) -> Result<()> {
    factory.sync()?;
    factory.reset_owned_device_graph(token)?;
    factory.retire_owned_device_graphs(token.owner())
}

fn record_device_invocation(
    transaction: &mut DeviceTransaction,
    mut resources: CapturedDeviceResources,
    contract: &Partition,
    aliases: Option<&DeviceAliases>,
    api: NxrtDeviceComputeCaptureApiV1,
) -> Result<CapturedDeviceInvocation> {
    let shared = &resources.state.shared;
    let factory = shared
        .runtime
        .cuda_factory_owner
        .as_ref()
        .expect("CUDA capture factory")
        .clone();
    let owner = DeviceGraphOwner::new();
    // The submission lock covers warmup and capture on the factory owning
    // both this compute-info and the stream used to warm it.
    let token = match unsafe { factory.begin_warmed_plan_capture(&api, shared.info, owner) } {
        Ok(token) => token,
        Err(error) => {
            if let Err(retire) = factory.retire_owned_device_graphs(owner) {
                return Err(quarantine_submission(
                    transaction,
                    resources,
                    kernel_error(format!(
                        "{error}; could not retire the failed graph attempt: {retire}"
                    )),
                ));
            }
            return Err(error);
        }
    };
    resources.context.reset_device_output_acquisition();
    resources
        .context
        .device_scratch
        .as_mut()
        .expect("retained Device scratch")
        .get_mut()
        .recording_slot = Some(0);
    // Capture the same Compute/State pair with no uploads, allocation growth,
    // readback or flush. The graph records only device work.
    let status = unsafe {
        (shared.compute)(
            shared.info,
            resources.state.raw,
            ptr::from_mut(&mut resources.context).cast(),
        )
    };
    let recorded = check_compute_status(&shared.runtime.path, shared.index, status).and_then(|()| {
        resources.context.acquired_device_outputs()?;
        let scratch = resources.context.device_scratch.as_ref().expect("retained Device scratch").borrow();
        if scratch.recording_slot != Some(scratch.buffers.len()) {
            return Err(kernel_error(
                "CUDA capture used a different scratch sequence than warmup; choose an invariant input and workspace layout",
            ));
        }
        Ok(())
    });
    let result = match recorded {
        Ok(()) => factory.end_owned_device_graph_capture(token),
        Err(error) => {
            if let Err(abort) = factory.abort_owned_device_graph_capture(token) {
                return Err(quarantine_submission(
                    transaction,
                    resources,
                    kernel_error(format!("{error}; could not abort CUDA capture: {abort}")),
                ));
            }
            Err(error)
        }
    };
    if let Err(error) = result {
        return match retire_capture(&factory, token) {
            Ok(()) => Err(error),
            Err(retire) => Err(quarantine_submission(
                transaction,
                resources,
                kernel_error(format!(
                    "{error}; could not retire the CUDA capture: {retire}"
                )),
            )),
        };
    }
    shared
        .capture_live
        .store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(CapturedDeviceInvocation {
        resources: Some(resources),
        contract: contract.clone(),
        aliases: aliases.cloned(),
        factory,
        api,
        token,
    })
}

impl CapturedDeviceInvocation {
    fn resources(&mut self) -> Result<&mut CapturedDeviceResources> {
        self.resources.as_mut().ok_or_else(|| {
            kernel_error("CUDA capture was retired; prepare a new invocation before replay")
        })
    }

    /// Replay the fixed graph, waiting once for completion and checking the
    /// CUDA device error latch before permitting access to any output.
    pub fn replay(&mut self) -> Result<()> {
        self.replay_with_inputs(&[])
    }

    /// Replace any specified non-alias inputs on the captured stream and replay.
    /// Uploads and replay share one completion boundary; recurrent state stays
    /// resident. Unlisted ports keep their previous data.
    pub fn replay_with_inputs(&mut self, inputs: &[(usize, &[u8])]) -> Result<()> {
        let mut seen = HashSet::new();
        let uploads = inputs.iter().map(|&(slot, bytes)| {
            let spec = self.contract.inputs.get(slot).filter(|spec| spec.len == bytes.len() && spec.len > 0)
                .ok_or_else(|| kernel_error(format!("CUDA capture input {slot} requires exactly its compiled nonzero byte count; cannot upload {} bytes", bytes.len())))?;
            if self.aliases.as_ref().is_some_and(|aliases| aliases.by_input.contains_key(&slot)) || !seen.insert(slot) {
                return Err(kernel_error(format!(
                    "CUDA capture input {slot} is repeated or owns in-place state; supply each mutable step input at most once"
                )));
            }
            Ok((slot, stage_bytes(spec, bytes)?))
        }).collect::<Result<Vec<_>>>()?;
        let scope = self.factory.device_transaction();
        let mut guard = lock_idle(&scope)?;
        let resources = self.resources()?;
        let requests = uploads
            .iter()
            .map(|(slot, value)| {
                let HostOrtValueStorage::Staging(source) = &value.storage else {
                    unreachable!("captured Host upload owns staging");
                };
                let dst = resources.context.device_inputs_mut()[*slot]
                    .as_ref()
                    .expect("captured owned input");
                let HostOrtValueStorage::Device(destination) = &dst.storage else {
                    unreachable!("non-alias input was allocated by the captured invocation");
                };
                NxrtDeviceReplayUploadV1 {
                    source: source.ptr().cast_const(),
                    destination: destination.token,
                    bytes: source.len(),
                }
            })
            .collect::<Vec<_>>();
        // Each destination is a distinct fully backed input owned by this
        // captured context. Staging survives either the receipt or quarantine.
        let replay = unsafe {
            self.factory
                .replay_complete(&self.api, self.token, &requests)
        };
        if let Err(error) = replay {
            return Err(quarantine_submission(
                &mut guard,
                (self.resources.take(), uploads),
                error,
            ));
        }
        Ok(())
    }

    /// Commit more physical backing to owned in-place inputs without changing
    /// their capture addresses or geometry. Newly backed bytes still require
    /// initialization before any captured kernel reads them.
    pub fn commit_aliased_backing(
        &mut self,
        ranges: &[(usize, std::ops::Range<usize>)],
    ) -> Result<()> {
        let scope = self.factory.device_transaction();
        let _guard = lock_idle(&scope)?;
        let resources = self.resources.as_ref().ok_or_else(|| {
            kernel_error(
                "CUDA capture was retired; prepare a new invocation before updating backing",
            )
        })?;
        let outputs = resources.context.acquired_device_outputs()?;
        let mut requests = Vec::with_capacity(ranges.len());
        for (input, range) in ranges {
            let output = self.aliases.as_ref().and_then(|map| map.by_input.get(input))
                .ok_or_else(|| kernel_error(format!(
                    "CUDA capture input {input} has no in-place output alias; bind persistent state before growing it"
                )))?;
            let HostOrtValueStorage::Device(buffer) = &outputs[*output].storage else {
                unreachable!("captured outputs are writable Device allocations");
            };
            let DeviceBufferOwner::ConfiguredCuda { allocation, .. } = &buffer.owner else {
                return Err(kernel_error(format!(
                    "CUDA capture input {input} has no growable factory owner; reserve virtual backing before capture"
                )));
            };
            requests.push((allocation.as_ref(), range.clone()));
        }
        self.factory.commit_allocation_ranges(&requests)
    }

    /// Explicitly read a non-alias output as contiguous native-endian bytes.
    /// Aliased state is left on the device and may have only partial backing.
    pub fn read_output(&mut self, slot: usize) -> Result<Vec<u8>> {
        let spec = self.contract.outputs.get(slot).ok_or_else(|| {
            kernel_error(format!(
                "CUDA capture has no output slot {slot}; use its compiled port order"
            ))
        })?;
        if self
            .aliases
            .as_ref()
            .is_some_and(|aliases| aliases.by_input.values().any(|output| *output == slot))
        {
            return Err(kernel_error(format!(
                "CUDA capture output {slot} aliases private device state; read a separate output instead"
            )));
        }
        let mut dst = spec.value(HostOrtValueStorage::Staging(HostStaging::new(spec)?))?;
        let scope = self.factory.device_transaction();
        let mut guard = lock_idle(&scope)?;
        let resources = self.resources()?;
        let src = &resources.context.acquired_device_outputs()?[slot];
        if let Err(error) = resources.transfer.copy(
            resources.state.shared.index,
            "captured Device output readback",
            src,
            &mut dst,
        ) {
            return Err(quarantine_submission(
                &mut guard,
                (self.resources.take(), dst),
                error,
            ));
        }
        let HostOrtValueStorage::Staging(bytes) = dst.storage else {
            unreachable!("Host readback owns its staging")
        };
        Ok(unsafe { std::slice::from_raw_parts(bytes.ptr(), bytes.len()) }.to_vec())
    }

    /// Retire the graph before releasing any binding or workspace it names.
    pub fn close(mut self) -> Result<()> {
        self.retire().map(drop)
    }

    /// Retire the graph and return its last completed outputs as device owners.
    /// This transfers state to another plan without copying its contents.
    pub fn finish(mut self) -> Result<Vec<PluginDeviceTensor>> {
        let resources = self.retire()?.ok_or_else(|| {
            kernel_error("CUDA capture has no completed outputs; recreate the plan")
        })?;
        Ok(resources
            .context
            .take_device_outputs()
            .into_iter()
            .map(resident_output)
            .collect())
    }

    fn retire(&mut self) -> Result<Option<CapturedDeviceResources>> {
        let Some(resources) = self.resources.take() else {
            return Ok(None);
        };
        let scope = self.factory.device_transaction();
        let mut guard = match lock_idle(&scope) {
            Ok(guard) => guard,
            Err(error) => {
                // Retirement cannot run while a producer owns the stream or
                // completion is unknown. Keep the graph's resources pinned.
                let _retained = std::mem::ManuallyDrop::new(resources);
                return Err(error);
            }
        };
        if let Err(error) = retire_capture(&self.factory, self.token) {
            return Err(quarantine_submission(&mut guard, resources, error));
        }
        resources
            .state
            .shared
            .capture_live
            .store(false, std::sync::atomic::Ordering::Relaxed);
        Ok(Some(resources))
    }
}

impl Drop for CapturedDeviceInvocation {
    fn drop(&mut self) {
        if let Err(error) = self.retire() {
            eprintln!("CUDA capture teardown: {error}");
        }
    }
}

pub(super) fn capture_device_invocation(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    inputs: Vec<PluginDeviceInput<'_>>,
    aliases: Option<&DeviceAliases>,
) -> Result<CapturedDeviceInvocation> {
    contract.require_resident()?;
    if inputs
        .iter()
        .any(|input| matches!(input, PluginDeviceInput::Resident(_)))
    {
        return Err(kernel_error(
            "CUDA capture must own all bindings; use Host seeds or transfer an exclusive in-place owner",
        ));
    }
    let factory = shared.runtime.cuda_factory_owner.as_ref().ok_or_else(|| {
        kernel_error("CUDA graph capture requires a plan compiled on its configured CUDA factory")
    })?;
    let api = factory.compute_capture_api()?;
    let result = submit_device_inputs(
        shared,
        contract,
        inputs,
        SubmissionCompletion::Capture(api),
        aliases,
    )?;
    let Submission::Capture(capture) = result else {
        unreachable!("capture returns a pinned invocation")
    };
    Ok(*capture)
}

pub(super) fn execute_prepared_device(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    inputs: Vec<PluginDeviceInput<'_>>,
    host_slots: &[usize],
    aliases: Option<&DeviceAliases>,
) -> Result<Vec<PluginDeviceOutput>> {
    let completion = if host_slots.is_empty() {
        SubmissionCompletion::Resident
    } else {
        let staging = host_slots
            .iter()
            .map(|&index| {
                let spec = &contract.outputs[index];
                Ok((
                    index,
                    spec.value(HostOrtValueStorage::Staging(HostStaging::new(spec)?))?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        SubmissionCompletion::Selective(staging)
    };
    let values = submit_device_inputs(shared, contract, inputs, completion, aliases)?.into_values();
    Ok(values
        .into_iter()
        .map(|value| match &value.storage {
            // SAFETY: successful submission completed all writes and staging owns
            // this initialized byte range until the copy returns.
            HostOrtValueStorage::Staging(bytes) => PluginDeviceOutput::Host(
                unsafe { std::slice::from_raw_parts(bytes.ptr(), bytes.len()) }.to_vec(),
            ),
            _ => PluginDeviceOutput::Resident(resident_output(value)),
        })
        .collect())
}

fn submit_device_inputs(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    inputs: Vec<PluginDeviceInput<'_>>,
    completion: SubmissionCompletion,
    aliases: Option<&DeviceAliases>,
) -> Result<Submission> {
    if inputs.len() != contract.inputs.len() {
        return Err(kernel_error(format!(
            "expected {} resident invocation inputs, got {}",
            contract.inputs.len(),
            inputs.len()
        )));
    }
    let inputs = contract
        .inputs
        .iter()
        .zip(inputs)
        .enumerate()
        .map(|(index, (spec, input))| match input {
            PluginDeviceInput::Resident(PluginDeviceTensor(value)) => {
                Ok(SubmissionInput::Resident(value))
            }
            PluginDeviceInput::InPlace(PluginDeviceTensor(value)) => {
                Ok(SubmissionInput::InPlace(Some(value)))
            }
            PluginDeviceInput::InPlaceHost(bytes) if bytes.len() == spec.len && spec.len > 0 => Ok(
                SubmissionInput::InPlaceStaged(Some(stage_bytes(spec, bytes)?)),
            ),
            PluginDeviceInput::Host([]) if spec.len == 0 => Ok(SubmissionInput::Empty),
            PluginDeviceInput::Host(bytes) if bytes.len() == spec.len => stage_input(spec, bytes),
            PluginDeviceInput::Host(bytes) | PluginDeviceInput::InPlaceHost(bytes) => {
                Err(kernel_error(format!(
                    "Host input {index} needs {} bytes for {:?} {:?}, got {}",
                    spec.len,
                    spec.dtype,
                    spec.shape,
                    bytes.len()
                )))
            }
        })
        .collect::<Result<_>>()?;
    submit(shared, contract, inputs, completion, aliases, |_| Ok(()))
}

pub(super) fn execute_external_to_device(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    producer: Box<dyn FnMut(usize) -> Result<usize>>,
) -> Result<PluginDeviceTensor> {
    submit(
        shared,
        contract,
        vec![SubmissionInput::External(producer)],
        SubmissionCompletion::Resident,
        None,
        |_| Ok(()),
    )
    .map(|result| resident_output(result.into_values().pop().expect("one compiled output")))
}

pub(super) fn execute_external_to_host(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    producer: Box<dyn FnMut(usize) -> Result<usize>>,
) -> Result<Vec<u8>> {
    let spec = &contract.outputs[0];
    let staging = spec.value(HostOrtValueStorage::Staging(HostStaging::new(spec)?))?;
    let mut values = submit(
        shared,
        contract,
        vec![SubmissionInput::External(producer)],
        SubmissionCompletion::Selective(vec![(0, staging)]),
        None,
        |_| Ok(()),
    )?
    .into_values();
    let HostOrtValueStorage::Staging(bytes) = values.pop().expect("one checked output").storage
    else {
        unreachable!("selected Host output");
    };
    Ok(unsafe { std::slice::from_raw_parts(bytes.ptr(), bytes.len()) }.to_vec())
}

pub(super) fn execute(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    inputs: &[TensorView<'_>],
    outputs: &mut [TensorMut<'_>],
    before_readback: impl FnOnce(&mut [HostOrtValue]) -> Result<()>,
) -> Result<()> {
    if outputs.len() != contract.output_count() {
        return Err(kernel_error(format!(
            "expected {} outputs, got {}; bind the complete graph boundary",
            contract.output_count(),
            outputs.len()
        )));
    }
    if inputs.len() != contract.inputs.len() {
        return Err(kernel_error(format!(
            "expected {} inputs, got {}; bind the complete graph boundary",
            contract.inputs.len(),
            inputs.len()
        )));
    }
    let mut output_ranges = Vec::with_capacity(outputs.len());
    for (index, (spec, output)) in contract.outputs.iter().zip(outputs.iter_mut()).enumerate() {
        output.validate()?;
        spec.validate(
            &format!("output {index}"),
            output.dtype,
            output.shape,
            output.device == DeviceId::cpu()
                && output.byte_offset == 0
                && !output.is_absent()
                && output.is_contiguous(),
        )?;
        let start = output.data_ptr_mut::<u8>() as usize;
        let end = start.checked_add(spec.len).ok_or_else(|| {
            kernel_error("output address range overflows; supply a valid Host allocation")
        })?;
        if output_ranges
            .iter()
            .any(|&(other_start, other_end)| start < other_end && other_start < end)
        {
            return Err(kernel_error(format!(
                "output {index} overlaps another output; bind separate Host allocations"
            )));
        }
        output_ranges.push((start, end));
    }
    let mut host_inputs = Vec::with_capacity(inputs.len());
    for (index, (spec, input)) in contract.inputs.iter().zip(inputs).enumerate() {
        input.validate()?;
        spec.validate(
            &format!("input {index}"),
            input.dtype,
            input.shape,
            input.device == DeviceId::cpu()
                && input.byte_offset == 0
                && !input.is_absent()
                && input.is_contiguous(),
        )?;
        if spec.len == 0 {
            host_inputs.push(SubmissionInput::Empty);
            continue;
        }
        let start = input.data_ptr::<u8>() as usize;
        let end = start.checked_add(spec.len).ok_or_else(|| {
            kernel_error("input address range overflows; supply a valid Host allocation")
        })?;
        if output_ranges
            .iter()
            .any(|&(output_start, output_end)| start < output_end && output_start < end)
        {
            return Err(kernel_error(format!(
                "input {index} overlaps the output; bind separate Host allocations"
            )));
        }
        // TensorView promises a live payload, and the exact CPU device and dense
        // geometry were checked above. No plugin address is ever read here.
        let bytes = unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), spec.len) };
        host_inputs.push(stage_input(spec, bytes)?);
    }
    let staging = contract
        .outputs
        .iter()
        .map(|spec| spec.value(HostOrtValueStorage::Staging(HostStaging::new(spec)?)))
        .collect::<Result<_>>()?;
    let staging = submit(
        shared,
        contract,
        host_inputs,
        SubmissionCompletion::Readback(staging),
        None,
        before_readback,
    )?
    .into_values();
    // Publish only after all readbacks have succeeded.
    for (staging, output) in staging.iter().zip(outputs) {
        let HostOrtValueStorage::Staging(bytes) = &staging.storage else {
            unreachable!("the readback staging value owns private Host bytes");
        };
        unsafe { ptr::copy_nonoverlapping(bytes.ptr(), output.data_ptr_mut::<u8>(), bytes.len()) };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::host;
    use super::*;

    #[cfg(unix)]
    #[test]
    #[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
    fn resident_handoff_and_legacy_readback_use_distinct_transfer_modes() {
        #[repr(C)]
        struct Allocator {
            api: ort::OrtAllocator,
            info: *const ort::OrtMemoryInfo,
        }
        unsafe extern "C" fn alloc(_: *mut ort::OrtAllocator, _: usize) -> *mut c_void {
            Box::into_raw(Box::new(0_u32)).cast()
        }
        unsafe extern "C" fn free(_: *mut ort::OrtAllocator, data: *mut c_void) {
            let value = unsafe { Box::from_raw(data.cast::<u32>()) };
            if *value == SCRATCH_MARKER {
                SCRATCH_FREES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        unsafe extern "C" fn info(a: *const ort::OrtAllocator) -> *const ort::OrtMemoryInfo {
            unsafe { (*a.cast::<Allocator>()).info }
        }
        unsafe extern "C" fn create_allocator(
            _: *mut ort::OrtEpFactory,
            info_ptr: *const ort::OrtMemoryInfo,
            _: *const ort::OrtKeyValuePairs,
            out: *mut *mut ort::OrtAllocator,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = Box::into_raw(Box::new(Allocator {
                    api: ort::OrtAllocator {
                        Alloc: Some(alloc),
                        Free: Some(free),
                        Info: Some(info),
                        ..Default::default()
                    },
                    info: info_ptr,
                }))
                .cast();
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn release_allocator(
            _: *mut ort::OrtEpFactory,
            raw: *mut ort::OrtAllocator,
        ) {
            drop(unsafe { Box::from_raw(raw.cast::<Allocator>()) });
        }
        #[repr(C)]
        struct Stream {
            api: ort::OrtSyncStreamImpl,
            pending: [*mut u32; 2],
            scratch: *mut u32,
            producer: *mut u32,
        }
        unsafe extern "C" fn handle(raw: *mut ort::OrtSyncStreamImpl) -> *mut c_void {
            raw.cast()
        }
        unsafe extern "C" fn flush(raw: *mut ort::OrtSyncStreamImpl) -> ort::OrtStatusPtr {
            FLUSHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if FAIL_FLUSH.load(std::sync::atomic::Ordering::Relaxed) {
                return status_error("fake flush could not prove completion");
            }
            let pending = unsafe { (*raw.cast::<Stream>()).pending };
            let scratch = unsafe { (*raw.cast::<Stream>()).scratch };
            let producer = unsafe { (*raw.cast::<Stream>()).producer };
            if !producer.is_null() {
                if unsafe { *producer } != 42 {
                    return status_error("external producer was not retained through flush");
                }
                if pending[0].is_null() {
                    return ptr::null_mut();
                }
            }
            if scratch.is_null() || unsafe { *scratch } != SCRATCH_MARKER {
                return status_error("fake compute scratch was not retained through flush");
            }
            if pending[0].is_null() {
                return status_error("fake compute did not submit to this stream");
            }
            for value in pending.into_iter().filter(|value| !value.is_null()) {
                unsafe { *value += 1 };
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn release_stream(raw: *mut ort::OrtSyncStreamImpl) {
            drop(unsafe { Box::from_raw(raw.cast::<Stream>()) });
        }
        unsafe extern "C" fn create_stream(
            _: *mut ort::OrtEpFactory,
            _: *const ort::OrtMemoryDevice,
            _: *const ort::OrtKeyValuePairs,
            out: *mut *mut ort::OrtSyncStreamImpl,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = Box::into_raw(Box::new(Stream {
                    api: ort::OrtSyncStreamImpl {
                        ort_version_supported: ort::ORT_API_VERSION,
                        GetHandle: Some(handle),
                        Flush: Some(flush),
                        Release: Some(release_stream),
                        ..Default::default()
                    },
                    pending: [ptr::null_mut(); 2],
                    scratch: ptr::null_mut(),
                    producer: ptr::null_mut(),
                }))
                .cast();
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn stream_aware(_: *const ort::OrtEpFactory) -> bool {
            true
        }
        static UPLOADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        const SCRATCH_MARKER: u32 = 0x9fa0_1234;
        static SCRATCH_FREES: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        static FLUSHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static FAIL_FLUSH: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        static FAIL_READBACK: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        static SYNCHRONOUS_COPIES: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        unsafe extern "C" fn can_copy(
            _: *const ort::OrtDataTransferImpl,
            src: *const ort::OrtMemoryDevice,
            dst: *const ort::OrtMemoryDevice,
        ) -> bool {
            let (src, dst) = (
                memory_info::memory_device(src),
                memory_info::memory_device(dst),
            );
            let cpu = Some(memory_info::host_cpu_memory_device());
            (src == cpu && dst.is_some_and(|d| d.vendor == 42))
                || (dst == cpu && src.is_some_and(|d| d.vendor == 42))
        }
        unsafe extern "C" fn copy(
            _: *mut ort::OrtDataTransferImpl,
            src: *mut *const ort::OrtValue,
            dst: *mut *mut ort::OrtValue,
            streams: *mut *mut ort::OrtSyncStream,
            count: usize,
        ) -> ort::OrtStatusPtr {
            if count != 1 || (!streams.is_null() && unsafe { (*streams).is_null() }) {
                return status_error(
                    "fake transfer requires one tensor and a live stream if supplied",
                );
            }
            if streams.is_null() && FAIL_READBACK.load(std::sync::atomic::Ordering::Relaxed) {
                return status_error("fake readback failure");
            }
            let api = unsafe { &*host::ort_api() };
            let (mut src_data, mut dst_data) = (ptr::null(), ptr::null_mut());
            unsafe {
                let status = api.GetTensorData.unwrap()(*src, &mut src_data);
                if !status.is_null() {
                    return status;
                }
                let status = api.GetTensorMutableData.unwrap()(*dst, &mut dst_data);
                if !status.is_null() {
                    return status;
                }
                *dst_data.cast::<u32>() = *src_data.cast::<u32>();
            }
            let counter = if streams.is_null() {
                &SYNCHRONOUS_COPIES
            } else {
                &UPLOADS
            };
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ptr::null_mut()
        }
        unsafe extern "C" fn release_transfer(raw: *mut ort::OrtDataTransferImpl) {
            drop(unsafe { Box::from_raw(raw) });
        }
        unsafe extern "C" fn create_transfer(
            _: *mut ort::OrtEpFactory,
            out: *mut *mut ort::OrtDataTransferImpl,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = Box::into_raw(Box::new(ort::OrtDataTransferImpl {
                    ort_version_supported: ort::ORT_API_VERSION,
                    CanCopy: Some(can_copy),
                    CopyTensors: Some(copy),
                    Release: Some(release_transfer),
                }))
            };
            ptr::null_mut()
        }
        unsafe extern "C" fn create_state(
            _: *mut ort::OrtNodeComputeInfo,
            _: *mut ort::OrtNodeComputeContext,
            _: *mut *mut c_void,
        ) -> ort::OrtStatusPtr {
            ptr::null_mut()
        }
        unsafe extern "C" fn release_state(_: *mut ort::OrtNodeComputeInfo, _: *mut c_void) {}
        unsafe extern "C" fn query_alias(
            info: *const ort::OrtNodeComputeInfo,
            input: usize,
            output: usize,
        ) -> i32 {
            i32::from(info.addr() == 4 && input == 0 && output == 0)
        }
        unsafe extern "C" fn compute(
            info: *mut ort::OrtNodeComputeInfo,
            _: *mut c_void,
            ctx: *mut ort::OrtKernelContext,
        ) -> ort::OrtStatusPtr {
            let api = unsafe { &*host::ort_api() };
            let (mut input, mut output, mut src, mut dst, mut stream) = (
                ptr::null(),
                ptr::null_mut(),
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
            );
            unsafe {
                for status in [
                    api.KernelContext_GetInput.unwrap()(ctx, 0, &mut input),
                    api.KernelContext_GetOutput.unwrap()(ctx, 0, [1_i64].as_ptr(), 1, &mut output),
                    api.GetTensorData.unwrap()(input, &mut src),
                    api.GetTensorMutableData.unwrap()(output, &mut dst),
                    api.KernelContext_GetGPUComputeStream.unwrap()(ctx, &mut stream),
                ] {
                    if !status.is_null() {
                        return status;
                    }
                }
                if matches!(
                    super::super::ffi_helpers::ort_value_from_ptr(input).storage,
                    HostOrtValueStorage::Resident(_) | HostOrtValueStorage::ExternalDevice { .. }
                ) {
                    let mut writable = ptr::null_mut();
                    let status = api.GetTensorMutableData.unwrap()(input.cast_mut(), &mut writable);
                    if status.is_null() || !writable.is_null() {
                        return status_error("fake resident input was writable");
                    }
                    api.ReleaseStatus.unwrap()(status);
                }
                if (info.addr() == 4) != ptr::eq(src, dst.cast_const()) {
                    return status_error("fake compute received incorrect input/output aliasing");
                }
                *dst.cast::<u32>() = *src.cast::<u32>();
                (*stream.cast::<Stream>()).pending[0] = dst.cast();
                let mut descriptor = ptr::null();
                let status = api.GetTensorMemoryInfo.unwrap()(output, &mut descriptor);
                if !status.is_null() {
                    return status;
                }
                let mut scratch = ptr::null_mut();
                let status = api.KernelContext_GetScratchBuffer.unwrap()(
                    ctx,
                    descriptor,
                    size_of::<u32>(),
                    &mut scratch,
                );
                if !status.is_null() {
                    return status;
                }
                if scratch.is_null() || scratch == dst {
                    return status_error("fake scratch must have distinct storage");
                }
                *scratch.cast::<u32>() = SCRATCH_MARKER;
                (*stream.cast::<Stream>()).scratch = scratch.cast();
                let mut count = 0;
                let status = api.KernelContext_GetOutputCount.unwrap()(ctx, &mut count);
                if !status.is_null() {
                    return status;
                }
                if count == 2 && info.addr() != 2 {
                    let mut second = ptr::null_mut();
                    let extent = [if info.addr() == 3 { 2_i64 } else { 1 }];
                    let status = api.KernelContext_GetOutput.unwrap()(
                        ctx,
                        1,
                        extent.as_ptr(),
                        extent.len(),
                        &mut second,
                    );
                    if !status.is_null() {
                        return status;
                    }
                    let mut second_data = ptr::null_mut();
                    let status = api.GetTensorMutableData.unwrap()(second, &mut second_data);
                    if !status.is_null() {
                        return status;
                    }
                    if second_data == dst {
                        return status_error("fake outputs alias");
                    }
                    *second_data.cast::<u32>() = *src.cast::<u32>() + 10;
                    (*stream.cast::<Stream>()).pending[1] = second_data.cast();
                }
            }
            ptr::null_mut()
        }
        let mut memory = ptr::null_mut();
        assert!(
            unsafe {
                memory_info::create(
                    c"Fake".as_ptr(),
                    ort::OrtMemoryInfoDeviceType_GPU,
                    42,
                    0,
                    ort::OrtDeviceMemoryType_DEFAULT,
                    4,
                    ort::OrtDeviceAllocator,
                    &mut memory,
                )
            }
            .is_null()
        );
        let mut factory = ort::OrtEpFactory {
            IsStreamAware: Some(stream_aware),
            CreateSyncStreamForDevice: Some(create_stream),
            CreateAllocator: Some(create_allocator),
            ReleaseAllocator: Some(release_allocator),
            CreateDataTransfer: Some(create_transfer),
            ..Default::default()
        };
        let mut ep = ort::OrtEp::default();
        let factory = ptr::from_mut(&mut factory);
        let ep = ptr::from_mut(&mut ep);
        let image: libloading::Library = libloading::os::unix::Library::this().into();
        let image = super::super::code::NativeCodeImage::with_extensions(
            image,
            super::super::extensions::ResolvedPluginExtensions {
                capabilities: super::super::extensions::CAP_DEVICE_ALIAS_V1,
                query_device_alias: Some(query_alias),
                ..Default::default()
            },
        );
        let runtime = |factory, ep, device| PluginRuntime {
            initializer_owners: vec![],
            path: "fake-resident".into(),
            lib: image.clone(),
            factory,
            ep,
            release_factory: None,
            compute_infos: vec![],
            registered_device: None,
            cuda_factory_owner: None,
            device,
        };
        let shared = |runtime, mode| {
            let spec = TensorSpec {
                dtype: DataType::Uint32,
                shape: vec![1],
                len: 4,
            };
            Arc::new(PluginKernelShared {
                runtime,
                info: ptr::without_provenance_mut(mode),
                semantic_state: super::super::semantic_state::Declaration::Stateless,
                compute_context: super::super::host::HostNodeComputeContext(c"fake".to_owned()),
                create_state,
                compute,
                release_state: Some(release_state),
                states: Mutex::new(HashMap::new()),
                index: 0,
                calls: Default::default(),
                capture_live: Default::default(),
                device_label: "fake".into(),
                dynamic_output_dtypes: None,
                host_provider: Arc::new(super::super::LegacyOrtEp {
                    _inner: runtime_without_device(&image),
                    name: "unused".into(),
                }),
                resource_domain: None,
                scratch_peak: Default::default(),
                input_bindings: super::super::host::CompiledInputBindings::default(),
                context_scratch: Mutex::new(Vec::new()),
                device_contract: Some(DeviceContract::Static(Partition {
                    staged_only: false,
                    inputs: vec![TensorSpec {
                        dtype: DataType::Uint32,
                        shape: vec![1],
                        len: 4,
                    }],
                    outputs: vec![spec; if mode == 0 || mode == 4 { 1 } else { 2 }],
                })),
            })
        };
        fn runtime_without_device(
            image: &Arc<super::super::code::NativeCodeImage>,
        ) -> PluginRuntime {
            PluginRuntime {
                initializer_owners: vec![],
                path: "unused".into(),
                lib: image.clone(),
                factory: ptr::null_mut(),
                ep: ptr::null_mut(),
                release_factory: None,
                compute_infos: vec![],
                registered_device: None,
                cuda_factory_owner: None,
                device: None,
            }
        }
        let boundary = || {
            Some(DeviceBoundary {
                info: memory,
                transaction: Default::default(),
            })
        };
        let owner = Arc::new(runtime(factory, ep, boundary()));
        let mut scratch = DeviceScratch {
            allocator: DeviceAllocator::create(&owner, memory).unwrap(),
            info: memory,
            live: HashSet::new(),
            buffers: Vec::new(),
            recording_slot: None,
        };
        let warmed = scratch.allocate(memory, 4).unwrap();
        scratch.recording_slot = Some(0);
        assert!(
            scratch
                .allocate(memory, 8)
                .unwrap_err()
                .to_string()
                .contains("after warmup")
        );
        assert_eq!(scratch.allocate(memory, 4).unwrap(), warmed);
        assert!(scratch.allocate(memory, 4).is_err());
        assert_eq!(scratch.buffers.len(), 1, "recording must not grow scratch");
        drop(scratch);
        let kernel = super::super::PluginCompiledKernel {
            shared: shared(owner.clone(), 0),
        };
        let resident_only = [PluginOutputDisposition::Resident; 2];
        let invocation = kernel
            .prepare_device_invocation(&resident_only[..1])
            .unwrap();
        let run_single = |input| {
            let mut outputs = invocation.run(vec![input], None)?;
            assert_eq!(outputs.len(), 1);
            let Some(PluginDeviceOutput::Resident(output)) = outputs.pop() else {
                panic!("expected a resident output");
            };
            Ok::<_, EpError>(output)
        };
        let seed = 42_u32.to_ne_bytes();
        let first = run_single(PluginDeviceInput::Host(&seed)).unwrap();
        assert_eq!(SCRATCH_FREES.load(std::sync::atomic::Ordering::Relaxed), 1);
        for _ in 0..2 {
            let second = run_single(PluginDeviceInput::Resident(&first)).unwrap();
            let HostOrtValueStorage::Resident(buffer) = &second.0.storage else {
                unreachable!()
            };
            assert_eq!(unsafe { *buffer.token.cast::<u32>() }, 44);
        }
        assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        let input = 80_u32;
        let mut output = 0_u32;
        let input = TensorView::new(
            crate::tensor::DevicePtr(ptr::from_ref(&input).cast()),
            DataType::Uint32,
            &[1],
            &[1],
            DeviceId::cpu(),
        );
        let out = TensorMut::new(
            crate::tensor::DevicePtrMut(ptr::from_mut(&mut output).cast()),
            DataType::Uint32,
            &[1],
            &[1],
            DeviceId::cpu(),
        );
        execute(
            &kernel.shared,
            kernel
                .shared
                .device_contract
                .as_ref()
                .unwrap()
                .static_partition()
                .unwrap(),
            &[input],
            &mut [out],
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(output, 81);
        assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            2
        );
        let other = super::super::PluginCompiledKernel {
            shared: shared(Arc::new(runtime(factory, ep, boundary())), 0),
        };
        assert!(
            other
                .prepare_device_invocation(&resident_only[..1])
                .unwrap()
                .run(vec![PluginDeviceInput::Resident(&first)], None)
                .err()
                .unwrap()
                .to_string()
                .contains("this exact runtime")
        );
        let sibling = super::super::PluginCompiledKernel {
            shared: shared(
                Arc::new(runtime(
                    factory,
                    ep,
                    Some(DeviceBoundary {
                        info: memory,
                        transaction: owner.device.as_ref().unwrap().transaction.clone(),
                    }),
                )),
                0,
            ),
        };
        let transferred = sibling
            .prepare_device_invocation(&resident_only[..1])
            .unwrap()
            .run(vec![PluginDeviceInput::Resident(&first)], None)
            .unwrap();
        let [PluginDeviceOutput::Resident(result)] = transferred.as_slice() else {
            panic!("the sibling plan must return one completed device tensor");
        };
        let HostOrtValueStorage::Resident(buffer) = &result.0.storage else {
            unreachable!()
        };
        assert_eq!(unsafe { *buffer.token.cast::<u32>() }, 44);
        assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            2,
            "a sibling plan must not stage completed allocations through Host"
        );
        drop(transferred);
        let in_place = super::super::PluginCompiledKernel {
            shared: shared(owner.clone(), 4),
        };
        let shape = in_place
            .shared
            .device_contract
            .as_ref()
            .unwrap()
            .static_partition()
            .unwrap();
        let aliases = [PluginDeviceAlias {
            input: 0,
            output: 0,
        }];
        assert!(
            kernel
                .prepare_device_invocation_with_aliases(&resident_only[..1], &aliases)
                .err()
                .unwrap()
                .to_string()
                .contains("does not authorize")
        );
        assert!(
            in_place
                .prepare_device_invocation_with_aliases(&[PluginOutputDisposition::Host], &aliases)
                .is_err()
        );
        let invocation_alias = in_place
            .prepare_device_invocation_with_aliases(&resident_only[..1], &aliases)
            .unwrap();
        let step = |input| {
            let mut outputs = invocation_alias.run(vec![input], None)?;
            let Some(PluginDeviceOutput::Resident(value)) = outputs.pop() else {
                panic!("in-place execution must return the device owner");
            };
            Ok::<_, EpError>(value)
        };
        let seed = 9_u32.to_ne_bytes();
        assert!(
            step(PluginDeviceInput::Host(&seed))
                .err()
                .unwrap()
                .to_string()
                .contains("InPlace")
        );
        let seed_uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
        let initial = step(PluginDeviceInput::InPlaceHost(&seed)).unwrap();
        let HostOrtValueStorage::Resident(buffer) = &initial.0.storage else {
            unreachable!()
        };
        let address = buffer.token;
        let shared_value = PluginDeviceTensor(
            shape.inputs[0]
                .value(HostOrtValueStorage::Resident(buffer.clone()))
                .unwrap(),
        );
        assert!(
            step(PluginDeviceInput::InPlace(shared_value))
                .err()
                .unwrap()
                .to_string()
                .contains("not exclusively owned")
        );
        let next = step(PluginDeviceInput::InPlace(initial)).unwrap();
        let HostOrtValueStorage::Resident(buffer) = &next.0.storage else {
            unreachable!()
        };
        assert_eq!(
            buffer.token, address,
            "in-place step retains the allocation"
        );
        assert_eq!(unsafe { *buffer.token.cast::<u32>() }, 11);
        assert_eq!(
            UPLOADS.load(std::sync::atomic::Ordering::Relaxed),
            seed_uploads + 1
        );
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            2
        );
        drop(next);
        let multi = super::super::PluginCompiledKernel {
            shared: shared(owner.clone(), 1),
        };
        let seed = 7_u32.to_ne_bytes();
        assert!(
            multi
                .prepare_device_invocation(&resident_only[..1])
                .err()
                .unwrap()
                .to_string()
                .contains("expected 2 output dispositions")
        );
        let flushes = FLUSHES.load(std::sync::atomic::Ordering::Relaxed);
        let resident = multi
            .prepare_device_invocation(&resident_only)
            .unwrap()
            .run(vec![PluginDeviceInput::Host(&seed)], None)
            .unwrap();
        let contents: Vec<_> = resident
            .iter()
            .map(|output| {
                let PluginDeviceOutput::Resident(value) = output else {
                    panic!("expected a resident output");
                };
                let HostOrtValueStorage::Resident(buffer) = &value.0.storage else {
                    unreachable!()
                };
                unsafe { *buffer.token.cast::<u32>() }
            })
            .collect();
        assert_eq!(contents, [8, 18]);
        assert_eq!(
            FLUSHES.load(std::sync::atomic::Ordering::Relaxed),
            flushes + 1
        );
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            2
        );
        drop(resident);
        let dispositions = [
            PluginOutputDisposition::Resident,
            PluginOutputDisposition::Host,
        ];
        let flushes = FLUSHES.load(std::sync::atomic::Ordering::Relaxed);
        let copies = SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed);
        let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
        let mixed_plan = multi.prepare_device_invocation(&dispositions).unwrap();
        let mixed = mixed_plan
            .run(vec![PluginDeviceInput::Host(&seed)], None)
            .unwrap();
        let [
            PluginDeviceOutput::Resident(retained),
            PluginDeviceOutput::Host(logits),
        ] = mixed.as_slice()
        else {
            panic!("mixed outputs must follow the compiled port order");
        };
        assert_eq!(logits, &18_u32.to_ne_bytes());
        assert_eq!(
            FLUSHES.load(std::sync::atomic::Ordering::Relaxed),
            flushes + 1
        );
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            copies + 1
        );
        let next = mixed_plan
            .run(vec![PluginDeviceInput::Resident(retained)], None)
            .unwrap();
        assert!(
            matches!(&next[1], PluginDeviceOutput::Host(bytes) if bytes == &19_u32.to_ne_bytes())
        );
        assert_eq!(
            UPLOADS.load(std::sync::atomic::Ordering::Relaxed),
            uploads + 1
        );
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            copies + 2
        );
        let failed_runtime = Arc::new(runtime(factory, ep, boundary()));
        let failed = super::super::PluginCompiledKernel {
            shared: shared(failed_runtime.clone(), 1),
        };
        FAIL_READBACK.store(true, std::sync::atomic::Ordering::Relaxed);
        let error = failed
            .prepare_device_invocation(&dispositions)
            .unwrap()
            .run(vec![PluginDeviceInput::Host(&seed)], None)
            .err()
            .unwrap()
            .to_string();
        FAIL_READBACK.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(error.contains("fake readback failure"), "{error}");
        assert_eq!(
            *failed_runtime
                .device
                .as_ref()
                .unwrap()
                .transaction
                .lock()
                .unwrap(),
            DeviceTransaction::Quarantined,
        );
        assert_eq!(
            failed
                .shared
                .calls
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        for (mode, expected) in [
            (2, "did not acquire output 1"),
            (3, "requested shape differs"),
        ] {
            let runtime = Arc::new(runtime(factory, ep, boundary()));
            let kernel = super::super::PluginCompiledKernel {
                shared: shared(runtime.clone(), mode),
            };
            let error = kernel
                .prepare_device_invocation(&resident_only)
                .unwrap()
                .run(vec![PluginDeviceInput::Host(&seed)], None)
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains(expected), "{error}");
            assert_eq!(
                *runtime.device.as_ref().unwrap().transaction.lock().unwrap(),
                DeviceTransaction::Quarantined
            );
            assert_eq!(
                kernel
                    .shared
                    .calls
                    .load(std::sync::atomic::Ordering::Relaxed),
                0
            );
        }
        let HostOrtValueStorage::Resident(buffer) = &first.0.storage else {
            unreachable!()
        };
        let weak = Rc::downgrade(buffer);
        assert_eq!(weak.strong_count(), 1, "successful reuse releases its loan");
        let scratch_frees = SCRATCH_FREES.load(std::sync::atomic::Ordering::Relaxed);
        FAIL_FLUSH.store(true, std::sync::atomic::Ordering::Relaxed);
        let error = invocation
            .run(vec![PluginDeviceInput::Resident(&first)], None)
            .err()
            .unwrap()
            .to_string();
        FAIL_FLUSH.store(false, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            SCRATCH_FREES.load(std::sync::atomic::Ordering::Relaxed),
            scratch_frees,
            "quarantine must retain unfenced scratch"
        );
        assert!(
            error.contains("fake flush could not prove completion"),
            "{error}"
        );
        assert_eq!(
            *owner.device.as_ref().unwrap().transaction.lock().unwrap(),
            DeviceTransaction::Quarantined
        );
        let error = sibling
            .prepare_device_invocation(&resident_only[..1])
            .unwrap()
            .run(vec![PluginDeviceInput::Host(&seed)], None)
            .err()
            .expect("unproven completion must prevent a sibling submission");
        assert!(error.to_string().contains("quarantined"), "{error}");
        drop(first);
        assert_eq!(weak.strong_count(), 1, "quarantine retains the allocation");
        drop((multi, kernel, sibling, other, owner));
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/external_device_range.c");
            let dylib = std::env::temp_dir().join(format!(
                "nxrt-external-device-range-{}.so",
                std::process::id()
            ));
            assert!(
                std::process::Command::new("cc")
                    .args(["-shared", "-fPIC"])
                    .arg(fixture)
                    .arg("-o")
                    .arg(&dylib)
                    .status()
                    .unwrap()
                    .success()
            );
            let transport = unsafe { super::super::PluginLibrary::open(&dylib) }.unwrap();
            std::fs::remove_file(&dylib).unwrap();
            let retained = transport.clone().with_session_config(
                super::super::PluginSessionOptions::new([(
                    "nxrt.pre_factory.cuda.wheel_search_paths".into(),
                    "/fixture/site-packages".into(),
                )])
                .unwrap(),
            );
            drop(transport);
            let range = |address, bytes| {
                Some((
                    std::num::NonZeroUsize::new(address).unwrap(),
                    std::num::NonZeroUsize::new(bytes).unwrap(),
                ))
            };
            retained.fence_cuda_legacy_stream(3, None).unwrap();
            retained.fence_cuda_legacy_stream(3, range(42, 4)).unwrap();
            assert!(
                retained
                    .fence_cuda_legacy_stream(3, range(42, 5))
                    .unwrap_err()
                    .to_string()
                    .contains("outside the selected primary context")
            );
            assert!(
                retained
                    .fence_cuda_legacy_stream(2, None)
                    .unwrap_err()
                    .to_string()
                    .contains("could not be fenced")
            );
            let image = retained.image.clone();
            let mut missing = retained;
            missing.image = super::super::code::NativeCodeImage::current_process();
            assert!(
                missing
                    .fence_cuda_legacy_stream(3, None)
                    .unwrap_err()
                    .to_string()
                    .contains("fence v1 unavailable")
            );
            for (error, fail_fence) in [(false, false), (true, false), (false, true), (true, true)]
            {
                let mut exact = runtime(factory, ep, boundary());
                exact.lib = image.clone();
                let exact = Arc::new(exact);
                let shared = shared(exact.clone(), 0);
                let mut value = Rc::new(42_u32);
                let address = Rc::get_mut(&mut value).unwrap() as *mut u32;
                let weak = Rc::downgrade(&value);
                let nested = shared.clone();
                let producer = SubmissionInput::External(Box::new(move |handle| {
                    assert_eq!(*value, 42);
                    assert_eq!(
                        *nested
                            .runtime
                            .device
                            .as_ref()
                            .unwrap()
                            .transaction
                            .try_lock()
                            .unwrap(),
                        DeviceTransaction::Acquiring,
                    );
                    let nested_error = submit(
                        &nested,
                        nested
                            .device_contract
                            .as_ref()
                            .unwrap()
                            .static_partition()
                            .unwrap(),
                        vec![],
                        SubmissionCompletion::Resident,
                        None,
                        |_| Ok(()),
                    )
                    .err()
                    .expect("nested submission must reject the busy stream");
                    assert!(
                        nested_error
                            .to_string()
                            .contains("reserved by an external producer")
                    );
                    unsafe { (*(handle as *mut Stream)).producer = address };
                    if error {
                        Err(kernel_error("fake producer enqueued then failed"))
                    } else {
                        Ok(address as usize)
                    }
                }));
                FAIL_FLUSH.store(fail_fence, std::sync::atomic::Ordering::Relaxed);
                let result = submit(
                    &shared,
                    shared
                        .device_contract
                        .as_ref()
                        .unwrap()
                        .static_partition()
                        .unwrap(),
                    vec![producer],
                    SubmissionCompletion::Resident,
                    None,
                    |_| Ok(()),
                );
                FAIL_FLUSH.store(false, std::sync::atomic::Ordering::Relaxed);
                assert_eq!(
                    *exact.device.as_ref().unwrap().transaction.lock().unwrap(),
                    if fail_fence {
                        DeviceTransaction::Quarantined
                    } else {
                        DeviceTransaction::Idle
                    },
                );
                assert_eq!(weak.strong_count(), usize::from(fail_fence));
                if error || fail_fence {
                    let message = result.err().unwrap().to_string();
                    if error {
                        assert!(
                            message.contains("fake producer enqueued then failed"),
                            "{message}"
                        );
                    }
                    if fail_fence {
                        assert!(
                            message.contains("fake flush could not prove completion"),
                            "{message}"
                        );
                    }
                } else {
                    let outputs = result.unwrap().into_values();
                    let HostOrtValueStorage::Device(buffer) = &outputs[0].storage else {
                        unreachable!()
                    };
                    assert_eq!(unsafe { *buffer.token.cast::<u32>() }, 43);
                }
            }
        }
        unsafe { memory_info::release(memory) };
    }

    #[cfg(unix)]
    #[test]
    #[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
    fn empty_enumeration_adopts_plugin_hardware_until_runtime_teardown() {
        unsafe extern "C" fn discover_fake(
            factory: *mut ort::OrtEpFactory,
            _: *const *const ort::OrtHardwareDevice,
            num: usize,
            out: *mut *mut ort::OrtEpDevice,
            _: usize,
            count: *mut usize,
        ) -> ort::OrtStatusPtr {
            if num != 0 {
                return status_error("fake factory expected no candidates");
            }
            let mut hw = ptr::null_mut();
            let api = unsafe { &*(*host::ort_api()).GetEpApi.unwrap()() };
            unsafe {
                let status = api.CreateHardwareDevice.unwrap()(
                    ort::OrtHardwareDeviceType_GPU,
                    4321,
                    7,
                    c"Fake".as_ptr(),
                    ptr::null(),
                    &mut hw,
                );
                if !status.is_null() {
                    return status;
                }
                let status =
                    api.CreateEpDevice.unwrap()(factory, hw, ptr::null(), ptr::null(), out);
                api.ReleaseHardwareDevice.unwrap()(hw);
                if !status.is_null() {
                    return status;
                }
                let mut info = ptr::null_mut();
                let status = memory_info::create(
                    c"Fake".as_ptr(),
                    ort::OrtMemoryInfoDeviceType_GPU,
                    4321,
                    7,
                    ort::OrtDeviceMemoryType_DEFAULT,
                    64,
                    ort::OrtDeviceAllocator,
                    &mut info,
                );
                if !status.is_null() {
                    return status;
                }
                let status = api.EpDevice_AddAllocatorInfo.unwrap()(*out, info);
                memory_info::release(info);
                if !status.is_null() {
                    return status;
                }
                *count = 1;
                ptr::null_mut()
            }
        }
        let library: libloading::Library = libloading::os::unix::Library::this().into();
        let mut factory = ort::OrtEpFactory {
            GetSupportedDevices: Some(discover_fake),
            ..Default::default()
        };
        let runtime = PluginRuntime {
            initializer_owners: vec![],
            path: "fake-discovery".into(),
            lib: super::super::code::NativeCodeImage::new(library),
            factory: &mut factory,
            ep: ptr::null_mut(),
            release_factory: None,
            compute_infos: vec![],
            registered_device: None,
            cuda_factory_owner: None,
            device: None,
        };
        let registered = RegisteredDevice::open(&runtime, true).unwrap();
        assert_eq!(registered.hardware(), registered.device.hardware);
        assert_eq!(registered.ordinal(), 7);
        assert_eq!(unsafe { hardware_vendor(registered.hardware()) }, 4321);
        let info = registered.resolve(None).unwrap();
        let identity = memory_info::identity(info).unwrap();
        let mut wrong = identity.0;
        wrong.id += 1;
        assert!(registered.resolve(Some(wrong)).is_none());
        drop(registered);
        // Parallel fixtures may already have registered an unrelated
        // descriptor at the freed address.
        assert_ne!(memory_info::identity(info), Some(identity));
    }

    #[cfg(unix)]
    #[test]
    #[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
    fn compute_observes_the_flushed_stream_and_failed_flush_quarantines_it() {
        use std::sync::atomic::{AtomicBool, Ordering};

        #[repr(C)]
        struct FakeStream {
            table: ort::OrtSyncStreamImpl,
            seen_by_compute: bool,
            fail: bool,
            released: Arc<AtomicBool>,
        }
        unsafe extern "C" fn handle(raw: *mut ort::OrtSyncStreamImpl) -> *mut c_void {
            raw.cast()
        }
        unsafe extern "C" fn flush(raw: *mut ort::OrtSyncStreamImpl) -> ort::OrtStatusPtr {
            let stream = unsafe { &*raw.cast::<FakeStream>() };
            if !stream.seen_by_compute || stream.fail {
                status_error("fake stream did not complete")
            } else {
                ptr::null_mut()
            }
        }
        unsafe extern "C" fn release(raw: *mut ort::OrtSyncStreamImpl) {
            let stream = unsafe { Box::from_raw(raw.cast::<FakeStream>()) };
            stream.released.store(true, Ordering::Release);
        }
        let image: libloading::Library = libloading::os::unix::Library::this().into();
        let image = super::super::code::NativeCodeImage::new(image);
        let make_runtime = || {
            Arc::new(PluginRuntime {
                initializer_owners: vec![],
                path: "fake-stream".into(),
                lib: image.clone(),
                factory: ptr::null_mut(),
                ep: ptr::null_mut(),
                release_factory: None,
                compute_infos: vec![],
                registered_device: None,
                cuda_factory_owner: None,
                device: None,
            })
        };
        let runtime = make_runtime();
        let other_runtime = make_runtime();
        for fail in [false, true] {
            let released = Arc::new(AtomicBool::new(false));
            let raw = Box::into_raw(Box::new(FakeStream {
                table: ort::OrtSyncStreamImpl {
                    ort_version_supported: ort::ORT_API_VERSION,
                    GetHandle: Some(handle),
                    Flush: Some(flush),
                    Release: Some(release),
                    ..Default::default()
                },
                seen_by_compute: false,
                fail,
                released: released.clone(),
            }));
            let spec = TensorSpec {
                dtype: DataType::Float32,
                shape: vec![1],
                len: 4,
            };
            let output = spec
                .value(HostOrtValueStorage::Staging(
                    HostStaging::new(&spec).unwrap(),
                ))
                .unwrap();
            let mut context = HostKernelContext::device(vec![], vec![output]);
            context.stream = Some(InvocationStream {
                raw: raw.cast(),
                release,
                runtime: runtime.clone(),
            });
            let stream = context.stream.as_ref().unwrap();
            assert!(
                stream
                    .validate_external_range_with(&other_runtime, 42, 4, || {
                        panic!("must not negotiate across runtimes")
                    })
                    .unwrap_err()
                    .to_string()
                    .contains("exact invocation runtime")
            );
            assert!(
                stream
                    .validate_external_device_range(&runtime, 42, 4)
                    .unwrap_err()
                    .to_string()
                    .contains("lacks external device range validation v1")
            );
            unsafe extern "C" fn validate(
                raw: *mut ort::OrtSyncStreamImpl,
                address: usize,
                bytes: usize,
            ) -> *mut ort::OrtStatus {
                let stream = unsafe { &*raw.cast::<FakeStream>() };
                if stream.table.GetHandle.is_some() && address == 42 && bytes == 4 {
                    ptr::null_mut()
                } else {
                    status_error("unexpected invocation range")
                }
            }
            assert!(
                stream
                    .validate_external_range_with(&runtime, 42, 4, || Some(validate))
                    .is_ok()
            );
            assert!(
                stream
                    .validate_external_range_with(&runtime, 42, 3, || Some(validate))
                    .unwrap_err()
                    .to_string()
                    .contains("unexpected invocation range")
            );
            let result = compute_and_flush(&mut context, &runtime, 0, |context| unsafe {
                let api = &*host::ort_api();
                let mut sync = ptr::null_mut();
                let mut gpu = ptr::null_mut();
                assert!(api.KernelContext_GetSyncStream.unwrap()(context, &mut sync).is_null());
                assert!(
                    api.KernelContext_GetGPUComputeStream.unwrap()(context, &mut gpu).is_null()
                );
                assert_eq!(sync, raw.cast());
                assert_eq!(gpu, raw.cast());
                assert_eq!(api.SyncStream_GetHandle.unwrap()(sync), gpu);
                (*raw).seen_by_compute = true;
                ptr::null_mut()
            });
            if fail {
                let mut quarantined = DeviceTransaction::Idle;
                let error = quarantine_submission(&mut quarantined, context, result.unwrap_err());
                assert_eq!(quarantined, DeviceTransaction::Quarantined);
                assert!(error.to_string().contains("OrtSyncStreamImpl.Flush"));
                assert!(!released.load(Ordering::Acquire));
            } else {
                result.unwrap();
                drop(context);
                assert!(released.load(Ordering::Acquire));
            }
        }
    }

    #[cfg(unix)]
    #[test]
    #[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
    fn opaque_device_binding_keeps_exact_plan_alive_and_checks_extent() {
        unsafe extern "C" fn free(_: *mut ort::OrtAllocator, _: *mut c_void) {}
        unsafe extern "C" fn release(_: *mut ort::OrtEpFactory, _: *mut ort::OrtAllocator) {}

        let mut info = ptr::null_mut();
        assert!(
            unsafe {
                memory_info::create(
                    c"Fake device".as_ptr(),
                    ort::OrtMemoryInfoDeviceType_GPU,
                    123,
                    7,
                    ort::OrtDeviceMemoryType_DEFAULT,
                    64,
                    ort::OrtDeviceAllocator,
                    &mut info,
                )
            }
            .is_null()
        );
        let image: libloading::Library = libloading::os::unix::Library::this().into();
        let image = super::super::code::NativeCodeImage::new(image);
        let runtime = || {
            Arc::new(PluginRuntime {
                initializer_owners: vec![],
                path: "fake-device".into(),
                lib: image.clone(),
                factory: ptr::null_mut(),
                ep: ptr::null_mut(),
                release_factory: None,
                compute_infos: vec![],
                registered_device: None,
                cuda_factory_owner: None,
                device: Some(DeviceBoundary {
                    info,
                    transaction: Default::default(),
                }),
            })
        };
        let owner = runtime();
        let weak = Arc::downgrade(&owner);
        let token = ptr::dangling_mut::<u8>().cast();
        let buffer = |len| DeviceBuffer {
            token,
            len,
            info,
            owner: DeviceBufferOwner::Ort(Rc::new(DeviceAllocator {
                raw: ptr::null_mut(),
                release,
                free,
                runtime: owner.clone(),
            })),
        };
        let spec = TensorSpec {
            dtype: DataType::Float32,
            shape: vec![1],
            len: 4,
        };
        assert!(buffer(4).bind(&runtime(), &spec).is_err());
        assert!(buffer(8).bind(&owner, &spec).is_err());
        let value = buffer(4).bind(&owner, &spec).unwrap();
        assert_eq!(value.memory_info(), info);
        assert!(
            matches!(&value.storage, HostOrtValueStorage::Device(storage) if storage.token == token)
        );
        drop(owner);
        assert!(weak.upgrade().is_some());
        drop(value);
        assert!(weak.upgrade().is_none());
        unsafe { memory_info::release(info) };
    }

    #[test]
    fn registration_resolves_default_and_rejects_alignment_mismatch() {
        let hardware = Arc::new(Hardware {
            kind: ort::OrtHardwareDeviceType_GPU,
            vendor: 123,
            id: 7,
            metadata: None,
        });
        let hardware_ptr = ptr::from_ref(hardware.as_ref()).cast();
        let mut factory = ort::OrtEpFactory::default();
        let factory = ptr::from_mut(&mut factory);
        DISCOVERY.with_borrow_mut(|slot| {
            *slot = Some(Discovery {
                factory,
                hardware: hardware_ptr,
                virtual_hardware: None,
                devices: HashMap::new(),
            });
        });
        let mut device = ptr::null_mut();
        let mut info = ptr::null_mut();
        // SAFETY: all pointers are live test fixtures in this synchronous registration.
        unsafe {
            assert!(
                create_ep_device(factory, hardware_ptr, ptr::null(), ptr::null(), &mut device)
                    .is_null()
            );
            assert!(
                memory_info::create(
                    c"Test GPU".as_ptr(),
                    ort::OrtMemoryInfoDeviceType_GPU,
                    123,
                    7,
                    ort::OrtDeviceMemoryType_DEFAULT,
                    64,
                    ort::OrtDeviceAllocator,
                    &mut info,
                )
                .is_null()
            );
            assert!(add_allocator_info(device, info).is_null());
        }
        let mut discovery = DISCOVERY.with_borrow_mut(Option::take).unwrap();
        let registration = RegisteredDevice {
            hardware,
            device: discovery.adopt(device).unwrap(),
        };
        let mut actual = memory_info::identity(info).unwrap().0;
        assert_eq!(registration.ordinal(), 7);
        let copied = registration.resolve(None).unwrap();
        assert_ne!(copied, info.cast_const());
        assert_eq!(memory_info::identity(copied), memory_info::identity(info));
        assert_eq!(registration.resolve(Some(actual)), Some(copied));
        actual.alignment = 32;
        assert!(registration.resolve(Some(actual)).is_none());
        drop(registration);
        assert!(memory_info::identity(copied).is_none());
        assert!(memory_info::identity(info).is_some());
        unsafe { memory_info::release(info) };
    }

    #[test]
    fn two_registrations_do_not_free_each_other_or_the_caller_descriptor() {
        let hardware = cpu_hardware_device();
        let factory = &mut ort::OrtEpFactory::default();
        let factory = ptr::from_mut(factory);
        DISCOVERY.with_borrow_mut(|slot| {
            *slot = Some(Discovery {
                factory,
                hardware,
                virtual_hardware: None,
                devices: HashMap::new(),
            });
        });
        let mut info = ptr::null_mut();
        let mut handles = [ptr::null_mut(); 2];
        unsafe {
            assert!(
                memory_info::create(
                    c"Fake".as_ptr(),
                    ort::OrtMemoryInfoDeviceType_GPU,
                    123,
                    0,
                    ort::OrtDeviceMemoryType_DEFAULT,
                    64,
                    ort::OrtDeviceAllocator,
                    &mut info,
                )
                .is_null()
            );
            for handle in &mut handles {
                assert!(
                    create_ep_device(factory, hardware, ptr::null(), ptr::null(), handle).is_null()
                );
                assert!(add_allocator_info(*handle, info).is_null());
            }
        }
        let copies = DISCOVERY.with_borrow(|slot| {
            handles.map(|handle| {
                slot.as_ref().unwrap().devices[&handle]
                    .allocators
                    .as_ref()
                    .unwrap()[0]
                    .as_ptr()
            })
        });
        assert_ne!(copies[0], copies[1]);
        unsafe { release_ep_device(handles[0]) };
        assert!(memory_info::identity(copies[0]).is_none());
        assert_eq!(
            memory_info::identity(copies[1]),
            memory_info::identity(info)
        );
        drop(DISCOVERY.with_borrow_mut(Option::take));
        assert!(memory_info::identity(copies[1]).is_none());
        assert!(memory_info::identity(info).is_some());
        unsafe { memory_info::release(info) };
    }

    #[test]
    fn release_ep_device_retires_pending_handle_without_reusing_it() {
        let hardware = cpu_hardware_device();
        let mut factory = ort::OrtEpFactory::default();
        let factory = ptr::from_mut(&mut factory);
        DISCOVERY.with_borrow_mut(|slot| {
            *slot = Some(Discovery {
                factory,
                hardware,
                virtual_hardware: None,
                devices: HashMap::new(),
            });
        });
        let mut released = ptr::null_mut();
        let mut live = ptr::null_mut();
        unsafe {
            let api = &*host::ort_api();
            let ep = &*api.GetEpApi.unwrap()();
            let create = ep.CreateEpDevice.unwrap();
            let release = ep.ReleaseEpDevice.unwrap();
            assert!(create(factory, hardware, ptr::null(), ptr::null(), &mut released).is_null());
            release(released);
            assert!(create(factory, hardware, ptr::null(), ptr::null(), &mut live).is_null());
            assert_ne!(released, live);
            release(released);
            let status = ep.EpDevice_AddAllocatorInfo.unwrap()(
                released,
                memory_info::host_cpu_memory_info(),
            );
            assert!(!status.is_null());
            host::release_status(status);
        }
        let mut discovery = DISCOVERY.with_borrow_mut(Option::take).unwrap();
        assert!(discovery.adopt(released).is_none());
        assert!(discovery.adopt(live).is_some());
        assert!(discovery.adopt(live).is_none());
    }

    #[test]
    fn staging_payload_is_writable_via_the_transfer_abi() {
        let spec = TensorSpec {
            dtype: DataType::Float32,
            shape: vec![1],
            len: 4,
        };
        let owner = HostStaging::new(&spec).unwrap();
        let mut value = spec.value(HostOrtValueStorage::Staging(owner)).unwrap();
        let value_ptr = ptr::from_mut(&mut value).cast();
        unsafe {
            let api = &*host::ort_api();
            let mut data = ptr::null();
            let mut write = ptr::null_mut();
            assert!(api.GetTensorData.unwrap()(value_ptr, &mut data).is_null());
            data.cast_mut().cast::<f32>().write(91.0);
            assert!(api.GetTensorMutableData.unwrap()(value_ptr, &mut write).is_null());
            assert_eq!(write.cast_const(), data);
            assert_eq!(write.cast::<f32>().read(), 91.0);
        }
    }

    #[test]
    fn device_partition_resolves_independent_past_and_successor_extents() {
        use nxrt_ir::{Node, NodeId, static_shape};
        let mut graph = Graph::new();
        let past = graph.intern_symbol("past");
        let present = graph.intern_symbol("present");
        let state_shape = |length| vec![Dim::Static(1), Dim::Symbolic(length), Dim::Static(2)];
        let input = graph.create_named_value("past", DataType::Float32, state_shape(past));
        let token = graph.create_named_value("token", DataType::Float32, static_shape([1, 1, 2]));
        let output = graph.create_named_value("present", DataType::Float32, state_shape(present));
        graph.set_inputs(vec![input, token]);
        graph.set_outputs(vec![output]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Concat",
            vec![Some(input), Some(token)],
            vec![output],
        ));

        assert!(Partition::new(&graph).is_err());
        let template = PartitionTemplate::new(&graph).unwrap();
        assert!(matches!(
            template.resolve(&HashMap::from([(past, 3)]), true),
            Err(error) if error.to_string().contains("\"present\"") && error.to_string().contains("axis 1")
        ));
        let resolved = template
            .resolve(&HashMap::from([(past, 3), (present, 4)]), true)
            .unwrap();
        assert_eq!(resolved.inputs[0].shape, [1, 3, 2]);
        assert_eq!(resolved.inputs[1].shape, [1, 1, 2]);
        assert_eq!(resolved.outputs[0].shape, [1, 4, 2]);
        assert_eq!((resolved.inputs[0].len, resolved.outputs[0].len), (24, 32));
        for (past_extent, present_extent, allow_empty_inputs) in
            [(0, 4, false), (usize::MAX, 4, true), (3, 0, true)]
        {
            assert!(matches!(
                template.resolve(
                    &HashMap::from([(past, past_extent), (present, present_extent)]),
                    allow_empty_inputs,
                ),
                Err(error) if error.to_string().contains("empty or oversized")
            ));
        }
    }

    #[test]
    fn device_partition_accepts_omitted_slots_without_allocating_boundary_values() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 13);
        let input = graph.create_named_value("x", DataType::Float32, nxrt_ir::static_shape([4]));
        let output = graph.create_named_value("y", DataType::Float32, nxrt_ir::static_shape([4]));
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(nxrt_ir::Node::new_with_output_slots(
            nxrt_ir::NodeId(0),
            "Dropout",
            vec![Some(input), None, None],
            vec![Some(output), None],
        ));
        let contract = Partition::new(&graph).unwrap();
        assert_eq!((contract.input_count(), contract.output_count()), (1, 1));
        assert_eq!((contract.inputs[0].len, contract.outputs[0].len), (16, 16));
    }

    #[test]
    fn device_partition_requires_distinct_separate_outputs() {
        use nxrt_ir::{Node, NodeId, static_shape};
        let mut graph = Graph::new();
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
        assert!(Partition::new(&graph).is_ok());
        graph.add_output(x);
        assert!(
            matches!(Partition::new(&graph), Err(e) if e.to_string().contains("separate outputs"))
        );
        let z = graph.create_named_value("z", DataType::Float32, static_shape([2]));
        graph.insert_node(Node::new(NodeId(1), "Identity", vec![Some(x)], vec![z]));
        graph.set_outputs(vec![z, y]);
        assert_eq!(Partition::new(&graph).unwrap().output_count(), 2);
        graph.set_outputs(vec![z, z]);
        assert!(Partition::new(&graph).is_err());
        graph.set_outputs(vec![x]);
        assert!(
            matches!(Partition::new(&graph), Err(e) if e.to_string().contains("separate outputs"))
        );
    }
}
