use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::rc::Rc;
use std::sync::Arc;

use libloading::Library;
use nxrt_ep_api::{EpError, Result};

use crate::ffi::{load_library, symbol};

pub(crate) type Handle = *mut c_void;

#[derive(Clone, Copy)]
#[repr(i32)]
pub(crate) enum CopyKind {
    HostToDevice = 1,
    DeviceToHost = 2,
    DeviceToDevice = 3,
}

struct HipApi {
    _library: Library,
    get_device_count: unsafe extern "C" fn(*mut c_int) -> c_int,
    get_device: unsafe extern "C" fn(*mut c_int) -> c_int,
    set_device: unsafe extern "C" fn(c_int) -> c_int,
    error_string: unsafe extern "C" fn(c_int) -> *const c_char,
    malloc: unsafe extern "C" fn(*mut Handle, usize) -> c_int,
    free: unsafe extern "C" fn(Handle) -> c_int,
    stream_create_with_flags: unsafe extern "C" fn(*mut Handle, c_uint) -> c_int,
    stream_destroy: unsafe extern "C" fn(Handle) -> c_int,
    stream_synchronize: unsafe extern "C" fn(Handle) -> c_int,
    memcpy_async: unsafe extern "C" fn(Handle, *const c_void, usize, CopyKind, Handle) -> c_int,
    module_load_data: unsafe extern "C" fn(*mut Handle, *const c_void) -> c_int,
    module_unload: unsafe extern "C" fn(Handle) -> c_int,
    module_get_function: unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> c_int,
    module_launch_kernel: unsafe extern "C" fn(
        Handle,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        Handle,
        *mut Handle,
        *mut Handle,
    ) -> c_int,
}

impl HipApi {
    fn load(path: &Path) -> Result<Self> {
        let library = load_library(path)?;
        // SAFETY: These signatures match the ROCm HIP runtime C ABI.
        unsafe {
            Ok(Self {
                get_device_count: symbol(&library, c"hipGetDeviceCount")?,
                get_device: symbol(&library, c"hipGetDevice")?,
                set_device: symbol(&library, c"hipSetDevice")?,
                error_string: symbol(&library, c"hipGetErrorString")?,
                malloc: symbol(&library, c"hipMalloc")?,
                free: symbol(&library, c"hipFree")?,
                stream_create_with_flags: symbol(&library, c"hipStreamCreateWithFlags")?,
                stream_destroy: symbol(&library, c"hipStreamDestroy")?,
                stream_synchronize: symbol(&library, c"hipStreamSynchronize")?,
                memcpy_async: symbol(&library, c"hipMemcpyAsync")?,
                module_load_data: symbol(&library, c"hipModuleLoadData")?,
                module_unload: symbol(&library, c"hipModuleUnload")?,
                module_get_function: symbol(&library, c"hipModuleGetFunction")?,
                module_launch_kernel: symbol(&library, c"hipModuleLaunchKernel")?,
                _library: library,
            })
        }
    }

    fn check(&self, status: c_int, operation: &str, ordinal: c_int) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        // SAFETY: HIP returns a static, null-terminated string for this status.
        let message = unsafe { (self.error_string)(status) };
        let message = if message.is_null() {
            "unknown HIP error".into()
        } else {
            unsafe { CStr::from_ptr(message) }.to_string_lossy()
        };
        Err(EpError::KernelFailed(format!(
            "AMD GPU {ordinal}: {operation} failed ({status}: {message}); check ROCm device visibility, access, and available VRAM"
        )))
    }

    fn select(&self, ordinal: c_int) -> Result<DeviceGuard<'_>> {
        let mut previous = 0;
        // SAFETY: The output is writable, and both calls operate on this thread.
        unsafe {
            self.check((self.get_device)(&mut previous), "hipGetDevice", ordinal)?;
            if previous != ordinal {
                self.check((self.set_device)(ordinal), "hipSetDevice", ordinal)?;
            }
        }
        Ok(DeviceGuard {
            api: self,
            restore: (previous != ordinal).then_some(previous),
            _thread: PhantomData,
        })
    }
}

pub(crate) struct DeviceGuard<'a> {
    api: &'a HipApi,
    restore: Option<c_int>,
    _thread: PhantomData<Rc<()>>,
}

impl Drop for DeviceGuard<'_> {
    fn drop(&mut self) {
        if let Some(ordinal) = self.restore {
            // SAFETY: The non-Send guard restores its own thread's HIP selection.
            if let Err(error) = self.api.check(
                unsafe { (self.api.set_device)(ordinal) },
                "restore hipSetDevice",
                ordinal,
            ) {
                tracing::error!(%error);
            }
        }
    }
}

pub(crate) struct HipDevice {
    api: HipApi,
    stream: NonNull<c_void>,
    ordinal: c_int,
}

// SAFETY: HIP streams are thread-safe for enqueue and synchronization. Each
// caller selects the owning GPU on its own thread and holds a live device borrow.
unsafe impl Send for HipDevice {}
// SAFETY: Same invariant as Send; no host dereference of the stream pointer.
unsafe impl Sync for HipDevice {}

impl HipDevice {
    pub(crate) fn load(path: &Path, ordinal: u32) -> Result<Arc<Self>> {
        let ordinal = c_int::try_from(ordinal).map_err(|_| {
            EpError::KernelFailed(format!(
                "AMD GPU ordinal {ordinal} exceeds the HIP ordinal range; select a visible GPU"
            ))
        })?;
        let api = HipApi::load(path)?;
        let mut count = 0;
        // SAFETY: The output pointer is writable, and the library remains loaded.
        api.check(
            unsafe { (api.get_device_count)(&mut count) },
            "hipGetDeviceCount",
            ordinal,
        )?;
        if ordinal >= count {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU ordinal {ordinal} is unavailable ({count} visible); select a visible ROCm GPU"
            )));
        }
        let mut stream = ptr::null_mut();
        {
            let _guard = api.select(ordinal)?;
            // SAFETY: Select the owning device and create a new nonblocking HIP stream.
            let status = unsafe { (api.stream_create_with_flags)(&mut stream, 1) };
            api.check(status, "hipStreamCreateWithFlags", ordinal)?;
        }
        let stream = NonNull::new(stream).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "AMD GPU {ordinal}: HIP returned a null stream after creation; check the ROCm runtime installation"
            ))
        })?;
        Ok(Arc::new(Self {
            api,
            stream,
            ordinal,
        }))
    }

    pub(crate) fn select(&self) -> Result<DeviceGuard<'_>> {
        self.api.select(self.ordinal)
    }

    pub(crate) fn stream(&self) -> Handle {
        self.stream.as_ptr()
    }

    pub(crate) fn allocate(&self, bytes: usize) -> Result<NonNull<c_void>> {
        let _guard = self.select()?;
        let mut ptr = ptr::null_mut();
        // SAFETY: HIP writes the allocation address through a valid local.
        let status = unsafe { (self.api.malloc)(&mut ptr, bytes.max(1)) };
        if status != 0 {
            self.api
                .check(status, &format!("hipMalloc({bytes} bytes)"), self.ordinal)?;
        }
        NonNull::new(ptr).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "AMD GPU {}: hipMalloc({bytes} bytes) returned a null pointer; check available VRAM and the ROCm runtime",
                self.ordinal
            ))
        })
    }

    /// `ptr` must be a live, exclusively owned allocation on this device.
    pub(crate) unsafe fn free(&self, ptr: Handle) -> Result<()> {
        let _guard = self.select()?;
        self.api
            .check(unsafe { (self.api.free)(ptr) }, "hipFree", self.ordinal)
    }

    /// The ranges must be valid, nonoverlapping, and in the memory domains of `kind`.
    pub(crate) unsafe fn copy(
        &self,
        src: *const c_void,
        dst: Handle,
        bytes: usize,
        kind: CopyKind,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let _guard = self.select()?;
        let status = unsafe { (self.api.memcpy_async)(dst, src, bytes, kind, self.stream()) };
        let enqueue = self.api.check(status, "hipMemcpyAsync", self.ordinal);
        let completion = self.synchronize_selected();
        enqueue.and(completion)
    }

    pub(crate) fn synchronize_selected(&self) -> Result<()> {
        // SAFETY: The stream remains live and the caller has selected its GPU.
        self.api.check(
            unsafe { (self.api.stream_synchronize)(self.stream()) },
            "hipStreamSynchronize",
            self.ordinal,
        )
    }
}

pub(crate) struct HipKernel {
    device: Arc<HipDevice>,
    module: NonNull<c_void>,
    function: NonNull<c_void>,
}

// SAFETY: A loaded module and its function are immutable until the final owner
// drops. Each invocation pins the module, selects its device, and synchronizes.
unsafe impl Send for HipKernel {}
// SAFETY: HIP permits concurrent host enqueues through a live loaded function.
unsafe impl Sync for HipKernel {}

impl HipKernel {
    pub(crate) fn load(device: Arc<HipDevice>, code: &[u8], name: &CStr) -> Result<Self> {
        let guard = device.select()?;
        let mut module = ptr::null_mut();
        let mut function = ptr::null_mut();
        // SAFETY: Code is a live HIPRTC image. Both out pointers are writable.
        let status = unsafe { (device.api.module_load_data)(&mut module, code.as_ptr().cast()) };
        device
            .api
            .check(status, "hipModuleLoadData", device.ordinal)?;
        let module = NonNull::new(module).ok_or_else(|| {
            EpError::KernelFailed(
                "HIP loaded a null module; check the ROCm runtime installation".into(),
            )
        })?;
        // SAFETY: The module and NUL-terminated function name remain live.
        let status = unsafe {
            (device.api.module_get_function)(&mut function, module.as_ptr(), name.as_ptr())
        };
        let function = device
            .api
            .check(status, "hipModuleGetFunction", device.ordinal)
            .and_then(|()| {
                NonNull::new(function).ok_or_else(|| EpError::KernelFailed(format!(
                "HIP resolved a null function for {name:?}; check the ROCm runtime installation"
            )))
            });
        let function = match function {
            Ok(function) => function,
            Err(error) => {
                // SAFETY: The module has not escaped and the correct device is selected.
                let status = unsafe { (device.api.module_unload)(module.as_ptr()) };
                if let Err(cleanup) = device.api.check(status, "hipModuleUnload", device.ordinal) {
                    tracing::error!(%cleanup);
                }
                return Err(error);
            }
        };
        drop(guard);
        Ok(Self {
            device,
            module,
            function,
        })
    }

    /// Arguments must match the loaded function ABI; GPU buffers must live
    /// through launch completion and output ranges must be exclusively writable.
    pub(crate) unsafe fn launch(
        &self,
        blocks: u32,
        threads: u32,
        args: &mut [Handle],
    ) -> Result<()> {
        unsafe { self.launch_with_shared(blocks, threads, 0, args) }
    }

    /// Same requirements as `launch`; shared bytes must cover the kernel's
    /// dynamically sized thread-block storage.
    pub(crate) unsafe fn launch_with_shared(
        &self,
        blocks: u32,
        threads: u32,
        shared: u32,
        args: &mut [Handle],
    ) -> Result<()> {
        let _guard = self.device.select()?;
        let status = unsafe {
            (self.device.api.module_launch_kernel)(
                self.function.as_ptr(),
                blocks,
                1,
                1,
                threads,
                1,
                1,
                shared,
                self.device.stream(),
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        let launch = self
            .device
            .api
            .check(status, "hipModuleLaunchKernel", self.device.ordinal);
        let completion = self.device.synchronize_selected();
        launch.and(completion)
    }
}

pub(crate) fn ptr_arg<T>(arg: &mut T) -> *mut c_void {
    std::ptr::from_mut(arg).cast()
}

pub(crate) fn overlaps(x: usize, n: usize, y: usize, m: usize) -> bool {
    n != 0 && m != 0 && if x <= y { y - x < n } else { x - y < m }
}

impl Drop for HipKernel {
    fn drop(&mut self) {
        let result = self.device.select().and_then(|_guard| {
            // SAFETY: This is the last owner, with no in-flight invocation.
            self.device.api.check(
                unsafe { (self.device.api.module_unload)(self.module.as_ptr()) },
                "hipModuleUnload",
                self.device.ordinal,
            )
        });
        if let Err(error) = result {
            tracing::error!(%error);
        }
    }
}

impl Drop for HipDevice {
    fn drop(&mut self) {
        let result = self.select().and_then(|_guard| {
            // SAFETY: Last owner of the stream; safe callers return only after synchronization.
            self.api.check(
                unsafe { (self.api.stream_destroy)(self.stream()) },
                "hipStreamDestroy",
                self.ordinal,
            )
        });
        if let Err(error) = result {
            tracing::error!(%error);
        }
    }
}
