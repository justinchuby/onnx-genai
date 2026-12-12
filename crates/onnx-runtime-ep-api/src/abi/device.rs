use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    ffi::c_void,
    ptr,
    rc::Rc,
    sync::{Arc, Mutex},
};

use onnx_genai_ort_sys as ort;
use onnx_runtime_ir::{
    DataType, DeviceId, Graph, ValueId, as_static_shape, checked_expected_bytes,
};

use super::{
    host::{
        HostKernelContext, HostOrtValue, HostOrtValueStorage, HostTensorTypeAndShapeInfo,
        check_compute_status, status_error,
    },
    memory_info,
    runtime::{PluginKernelShared, PluginRuntime},
};
use crate::tensor::{TensorMut, TensorView};
use crate::{EpError, Result};

struct Hardware {
    kind: ort::OrtHardwareDeviceType,
    vendor: u32,
    id: u32,
}

static CPU: Hardware = Hardware {
    kind: ort::OrtHardwareDeviceType_CPU,
    vendor: 0,
    id: 0,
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
    if kind != ort::OrtHardwareDeviceType_GPU || id > i32::MAX as u32
        || vendor_name.is_null() || !metadata.is_null()
    {
        return status_error("CreateHardwareDevice: Native Device requires GPU hardware, a representable ordinal, a vendor name, and no metadata");
    }
    DISCOVERY.with_borrow_mut(|slot| {
        let Some(devices) = slot.as_mut().and_then(|d| d.virtual_hardware.as_mut()) else {
            return status_error("CreateHardwareDevice: enable empty Device enumeration and create hardware during GetSupportedDevices");
        };
        let hardware = Arc::new(Hardware { kind, vendor, id });
        let handle = Arc::as_ptr(&hardware).cast();
        devices.insert(handle, (hardware, true));
        unsafe { *out = handle.cast_mut() };
        ptr::null_mut()
    })
}

pub(super) unsafe extern "C" fn release_hardware_device(device: *mut ort::OrtHardwareDevice) {
    DISCOVERY.with_borrow_mut(|slot| {
        if let Some((_, active)) = slot.as_mut()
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
        let hardware = if empty { None } else { Some(Arc::new(discover().ok_or_else(|| runtime.load_error(
            "Native device execution needs a detected system default Metal GPU on Apple Silicon; use the Host profile on this system",
        ))?)) };
        let hardware_ptr: *const ort::OrtHardwareDevice =
            hardware.as_ref().map_or(ptr::null(), |h| Arc::as_ptr(h).cast());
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
        let status = unsafe { get_supported(factory, candidates.as_ptr(), candidates.len(), &mut out, 1, &mut count) };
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
    pub(super) quarantined: Mutex<bool>,
}

pub(super) struct InvocationStream {
    pub(super) raw: *mut ort::OrtSyncStreamImpl,
    release: unsafe extern "C" fn(*mut ort::OrtSyncStreamImpl),
    runtime: Arc<PluginRuntime>,
}

impl InvocationStream {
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
    allocator: Rc<DeviceAllocator>,
}

struct DeviceAllocator {
    raw: *mut ort::OrtAllocator,
    release: unsafe extern "C" fn(*mut ort::OrtEpFactory, *mut ort::OrtAllocator),
    free: unsafe extern "C" fn(*mut ort::OrtAllocator, *mut c_void),
    runtime: Arc<PluginRuntime>,
}

impl DeviceBuffer {
    fn bind(self, runtime: &Arc<PluginRuntime>, spec: &TensorSpec) -> Result<HostOrtValue> {
        if !Arc::ptr_eq(&self.allocator.runtime, runtime)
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
        unsafe { (self.allocator.free)(self.allocator.raw, self.token) };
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
        let value = graph.value(id);
        let dtype = value.tensor_dtype().filter(|dtype| {
            (dtype.is_float() || dtype.is_int() || dtype.is_complex())
                && dtype.byte_size() > 0 && !dtype.is_sub_byte()
        }).ok_or_else(|| kernel_error(format!(
            "value {:?} needs a byte-aligned numeric dtype; use the Host profile for this boundary", value.name,
        )))?;
        let shape = value
            .tensor_shape()
            .and_then(|dims| as_static_shape(dims))
            .ok_or_else(|| {
                kernel_error(format!(
                    "value {:?} needs a concrete shape; use a static model or the Host profile",
                    value.name
                ))
            })?;
        let len = checked_expected_bytes(dtype, &shape).filter(|&len| len > 0 && len <= isize::MAX as usize)
            .ok_or_else(|| kernel_error(format!("value {:?} has an empty or oversized {dtype:?} shape {shape:?}; bind a nonempty addressable tensor", value.name)))?;
        Ok(Self { dtype, shape, len })
    }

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
    output: TensorSpec,
}

impl Partition {
    pub(super) fn new(graph: &Graph) -> Result<Self> {
        let [output] = graph.outputs.as_slice() else {
            return Err(kernel_error(
                "one output is required for a single readback receipt; use the Host profile for multiple outputs",
            ));
        };
        let inputs: HashSet<_> = graph.inputs.iter().copied().collect();
        if graph.nodes.len() != 1
            || inputs.is_empty()
            || inputs.len() != graph.inputs.len()
            || inputs.contains(output)
            || !graph.initializers.is_empty()
            || !graph.sparse_initializers.is_empty()
            || !graph.subgraphs.is_empty()
            || !graph.model_functions.is_empty()
            || !graph.nodes.values().all(|node| {
                !node.has_runtime_artifact()
                    && node.outputs.as_slice() == [Some(*output)]
                    && node.inputs.iter().all(Option::is_some)
                    && node
                        .inputs
                        .iter()
                        .flatten()
                        .copied()
                        .collect::<HashSet<_>>()
                        == inputs
            })
        {
            return Err(kernel_error(
                "one complete node with only explicit inputs and a separate output is required; use the Host profile for initializers, control flow, or aliases",
            ));
        }
        Ok(Self {
            inputs: graph
                .inputs
                .iter()
                .map(|&id| TensorSpec::new(graph, id))
                .collect::<Result<_>>()?,
            output: TensorSpec::new(graph, *output)?,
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
        let status = unsafe { copy(self.raw, &mut source, &mut destination, ptr::null_mut(), 1) };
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
        let token = unsafe { alloc(self.raw, spec.len) };
        if token.is_null() {
            return Err(kernel_error(format!(
                "allocator rejected {} bytes for {:?} {:?}; reduce tensor size or check device memory",
                spec.len, spec.dtype, spec.shape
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
            allocator: Rc::clone(self),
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

fn quarantine_submission(quarantined: &mut bool, owners: impl Sized, error: EpError) -> EpError {
    *quarantined = true;
    // Without completion, owners must survive for the process lifetime.
    std::mem::forget(owners);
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

pub(super) fn execute(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    inputs: &[TensorView<'_>],
    outputs: &mut [TensorMut<'_>],
    before_readback: impl FnOnce(&mut HostOrtValue) -> Result<()>,
) -> Result<()> {
    let [output] = outputs else {
        return Err(kernel_error(
            "expected one output; bind the complete graph boundary",
        ));
    };
    if inputs.len() != contract.inputs.len() {
        return Err(kernel_error(format!(
            "expected {} inputs, got {}; bind the complete graph boundary",
            contract.inputs.len(),
            inputs.len()
        )));
    }
    output.validate()?;
    contract.output.validate(
        "output",
        output.dtype,
        output.shape,
        output.device == DeviceId::cpu()
            && output.byte_offset == 0
            && !output.is_absent()
            && output.is_contiguous(),
    )?;
    let runtime = &shared.runtime;
    let boundary = runtime.device.as_ref().expect("device runtime");
    let mut quarantined = boundary.quarantined.lock().map_err(|_| {
        kernel_error(
            "transaction lock is poisoned; restart the process before using this device profile",
        )
    })?;
    if *quarantined {
        return Err(kernel_error(
            "a previous submission has no completion receipt; this plan is quarantined, restart the process before retrying",
        ));
    }
    let mut host_inputs = Vec::with_capacity(inputs.len());
    let output_start = output.data_ptr_mut::<u8>() as usize;
    let output_end = output_start
        .checked_add(contract.output.len)
        .ok_or_else(|| {
            kernel_error("output address range overflows; supply a valid Host allocation")
        })?;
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
        let start = input.data_ptr::<u8>() as usize;
        let end = start.checked_add(spec.len).ok_or_else(|| {
            kernel_error("input address range overflows; supply a valid Host allocation")
        })?;
        if start < output_end && output_start < end {
            return Err(kernel_error(format!(
                "input {index} overlaps the output; bind separate Host allocations"
            )));
        }
        let bytes = HostStaging::new(spec)?;
        // TensorView promises a live payload, and the exact CPU device and dense
        // geometry were checked above. No plugin address is ever read here.
        unsafe { ptr::copy_nonoverlapping(input.data_ptr::<u8>(), bytes.ptr(), spec.len) };
        host_inputs.push(spec.value(HostOrtValueStorage::Staging(bytes))?);
    }
    let mut staging = contract
        .output
        .value(HostOrtValueStorage::Staging(HostStaging::new(
            &contract.output,
        )?))?;
    let transfer = Transfer::create(runtime)?;
    let host_mem = memory_info::host_cpu_memory_info().cast();
    transfer.check_pair("Host-to-device upload", host_mem, boundary.info.cast())?;
    transfer.check_pair("device-to-Host readback", boundary.info.cast(), host_mem)?;
    let allocator = DeviceAllocator::create(runtime, boundary.info)?;
    let mut live = HashSet::new();
    let device_inputs = contract
        .inputs
        .iter()
        .map(|spec| {
            allocator
                .allocate(spec, boundary.info, &mut live)?
                .bind(runtime, spec)
                .map(Some)
        })
        .collect::<Result<_>>()?;
    let device_output = allocator
        .allocate(&contract.output, boundary.info, &mut live)?
        .bind(runtime, &contract.output)?;
    let mut context = HostKernelContext::device(device_inputs, device_output);
    context.stream = InvocationStream::create(runtime, boundary)?;
    let state = State::create(shared)?;
    let submitted = (|| {
        for (src, dst) in host_inputs.iter().zip(context.device_inputs_mut()) {
            transfer.copy(
                shared.index,
                "Host-to-device upload",
                src,
                dst.as_mut().expect("required input"),
            )?;
        }
        compute_and_flush(&mut context, runtime, shared.index, |context| unsafe {
            (shared.compute)(shared.info, state.raw, context)
        })?;
        let written = context.acquired_device_output().ok_or_else(|| kernel_error(
            "Compute did not acquire the sole output; fix the plugin to write through KernelContext_GetOutput",
        ))?;
        before_readback(&mut staging)?;
        transfer.copy(
            shared.index,
            "device-to-Host readback",
            written,
            &mut staging,
        )
    })();
    if let Err(error) = submitted {
        return Err(quarantine_submission(
            &mut quarantined,
            (state, context, transfer, host_inputs, staging),
            error,
        ));
    }
    // The out-of-place, stateless partition exposes only this one dependent
    // output. A synchronous readback proves this result, not a global fence.
    let HostOrtValueStorage::Staging(bytes) = &staging.storage else {
        unreachable!("the readback staging value owns private Host bytes");
    };
    unsafe { ptr::copy_nonoverlapping(bytes.ptr(), output.data_ptr_mut::<u8>(), bytes.len()) };
    shared
        .calls
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

#[cfg(test)]
#[path = "device_interval_tests.rs"]
mod interval_tests;

#[cfg(test)]
mod tests {
    use super::super::host;
    use super::*;

    #[cfg(unix)]
    #[test]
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
                    ort::OrtHardwareDeviceType_GPU, 4321, 7, c"Fake".as_ptr(), ptr::null(), &mut hw,
                );
                if !status.is_null() {
                    return status;
                }
                let status = api.CreateEpDevice.unwrap()(factory, hw, ptr::null(), ptr::null(), out);
                api.ReleaseHardwareDevice.unwrap()(hw);
                if !status.is_null() {
                    return status;
                }
                let mut info = ptr::null_mut();
                let status = memory_info::create(
                    c"Fake".as_ptr(), ort::OrtMemoryInfoDeviceType_GPU, 4321, 7,
                    ort::OrtDeviceMemoryType_DEFAULT, 64, ort::OrtDeviceAllocator, &mut info,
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
            device: None,
        };
        let registered = RegisteredDevice::open(&runtime, true).unwrap();
        assert_eq!(registered.hardware(), registered.device.hardware);
        assert_eq!(registered.ordinal(), 7);
        assert_eq!(unsafe { hardware_vendor(registered.hardware()) }, 4321);
        let info = registered.resolve(None).unwrap();
        let mut wrong = memory_info::identity(info).unwrap().0;
        wrong.id += 1;
        assert!(registered.resolve(Some(wrong)).is_none());
        drop(registered);
        assert!(memory_info::identity(info).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn compute_observes_the_flushed_stream_and_failed_flush_quarantines_it() {
        #[repr(C)]
        struct FakeStream {
            table: ort::OrtSyncStreamImpl,
            seen_by_compute: bool,
            fail: bool,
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
            drop(unsafe { Box::from_raw(raw.cast::<FakeStream>()) });
        }
        let image: libloading::Library = libloading::os::unix::Library::this().into();
        let runtime = Arc::new(PluginRuntime {
            initializer_owners: vec![],
            path: "fake-stream".into(),
            lib: super::super::code::NativeCodeImage::new(image),
            factory: ptr::null_mut(),
            ep: ptr::null_mut(),
            release_factory: None,
            compute_infos: vec![],
            registered_device: None,
            device: None,
        });
        for fail in [false, true] {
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
            let mut context = HostKernelContext::device(vec![], output);
            context.stream = Some(InvocationStream {
                raw: raw.cast(),
                release,
                runtime: runtime.clone(),
            });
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
                let mut quarantined = false;
                let error = quarantine_submission(&mut quarantined, context, result.unwrap_err());
                assert!(quarantined && error.to_string().contains("OrtSyncStreamImpl.Flush"));
                assert!(unsafe { (*raw).seen_by_compute });
            } else {
                result.unwrap();
            }
        }
    }

    #[cfg(unix)]
    #[test]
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
                device: Some(DeviceBoundary {
                    info,
                    quarantined: Mutex::new(false),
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
            allocator: Rc::new(DeviceAllocator {
                raw: ptr::null_mut(),
                release,
                free,
                runtime: owner.clone(),
            }),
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
            assert!(memory_info::create(
                c"Fake".as_ptr(), ort::OrtMemoryInfoDeviceType_GPU, 123, 0,
                ort::OrtDeviceMemoryType_DEFAULT, 64, ort::OrtDeviceAllocator, &mut info,
            ).is_null());
            for handle in &mut handles {
                assert!(create_ep_device(factory, hardware, ptr::null(), ptr::null(), handle).is_null());
                assert!(add_allocator_info(*handle, info).is_null());
            }
        }
        let copies = DISCOVERY.with_borrow(|slot| handles.map(|handle| {
            slot.as_ref().unwrap().devices[&handle].allocators.as_ref().unwrap()[0].as_ptr()
        }));
        assert_ne!(copies[0], copies[1]);
        unsafe { release_ep_device(handles[0]) };
        assert!(memory_info::identity(copies[0]).is_none());
        assert_eq!(memory_info::identity(copies[1]), memory_info::identity(info));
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
    fn device_partition_requires_one_separate_output() {
        use onnx_runtime_ir::{Node, NodeId, static_shape};
        let mut graph = Graph::new();
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
        graph.inputs = vec![x];
        graph.outputs = vec![y];
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
        assert!(Partition::new(&graph).is_ok());
        graph.outputs.push(x);
        assert!(matches!(Partition::new(&graph), Err(e) if e.to_string().contains("one output")));
        graph.outputs = vec![x];
        assert!(
            matches!(Partition::new(&graph), Err(e) if e.to_string().contains("separate output"))
        );
    }
}
