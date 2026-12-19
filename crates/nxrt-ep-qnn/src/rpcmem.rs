//! Optional `rpcmem` zero-copy shared-memory allocator and `QnnMem_register` /
//! `QnnMem_deRegister` RAII wrapper for Hexagon HTP.
//!
//! Dynamically probes `libcdsprpc.so` / `cdsprpc.dll` at runtime (`RULES.md` Rule 9).
//! When unavailable (e.g. desktop macOS, Windows builds without FastRPC ION/DMA-BUF
//! `rpcmem_to_fd`, or GPU backends), callers transparently fall back to
//! `QNN_TENSORMEMTYPE_RAW` client buffers.

use std::ffi::c_void;
use std::sync::Arc;

use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_HTP_MEM_SHARED_BUFFER, QNN_MEM_INVALID_FD, QNN_MEM_TYPE_CUSTOM, QNN_MEM_TYPE_ION,
    QNN_SUCCESS, Qnn_ContextHandle_t, Qnn_DataType_t, Qnn_MemDescriptor_t,
    Qnn_MemDescriptor_t__bindgen_ty_1, Qnn_MemHandle_t, Qnn_MemIonInfo_t, Qnn_MemShape_t,
    QnnHtpMem_SharedBufferConfig_t, QnnMemHtp_Descriptor_t, QnnMemHtp_Descriptor_t__bindgen_ty_1,
};
use crate::runtime::QnnRuntime;

#[cfg(windows)]
mod windows;

/// `RPCMEM_HEAP_ID_SYSTEM = 25`, `RPCMEM_DEFAULT_FLAGS = 1` (Qualcomm FastRPC ABI).
const RPCMEM_HEAP_ID_SYSTEM: i32 = 25;
const RPCMEM_DEFAULT_FLAGS: u32 = 1;

type RpcMemAllocFn = unsafe extern "C" fn(heap_id: i32, flags: u32, size: i32) -> *mut c_void;
type RpcMemFreeFn = unsafe extern "C" fn(ptr: *mut c_void);
type RpcMemToFdFn = unsafe extern "C" fn(ptr: *mut c_void) -> i32;

#[cfg(all(windows, target_arch = "aarch64"))]
type RpcMemRegisterFn = unsafe extern "C" fn(ptr: *mut c_void, size: usize, fd: i32, attrs: i32);

/// Dynamically loaded `rpcmem` allocator (`libcdsprpc.so` / `cdsprpc.dll`).
pub struct RpcMemLoader {
    alloc: RpcMemAllocFn,
    free: RpcMemFreeFn,
    to_fd: RpcMemToFdFn,
    _lib: libloading::Library,
}

// SAFETY: `rpcmem_alloc`/`rpcmem_free`/`rpcmem_to_fd` are thread-safe C functions
// backed by `_lib` for the lifetime of `RpcMemLoader`.
unsafe impl Send for RpcMemLoader {}
unsafe impl Sync for RpcMemLoader {}

impl std::fmt::Debug for RpcMemLoader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RpcMemLoader").finish_non_exhaustive()
    }
}

impl RpcMemLoader {
    /// Probe the platform FastRPC library for `rpcmem_*` symbols. Returns `None`
    /// cleanly when unavailable.
    pub fn try_load() -> Option<Arc<Self>> {
        #[cfg(windows)]
        if let Some(loader) = windows::load_driver_rpcmem() {
            return Some(loader);
        }
        #[cfg(target_os = "windows")]
        let candidates = ["libcdsprpc.dll", "cdsprpc.dll"];
        #[cfg(not(target_os = "windows"))]
        let candidates = ["libcdsprpc.so", "libcdsprpc.so.1"];

        for name in candidates {
            // SAFETY: probing standard platform FastRPC library.
            let Ok(lib) = (unsafe { libloading::Library::new(name) }) else {
                continue;
            };
            if let Ok(loader) = Self::from_library(lib) {
                return Some(loader);
            }
        }
        None
    }

    fn from_library(lib: libloading::Library) -> std::result::Result<Arc<Self>, libloading::Error> {
        // SAFETY: query the allocator's documented C symbols. The handle
        // stays owned alongside the pointers copied out of it.
        let (alloc, free, to_fd) = unsafe {
            (
                *lib.get::<RpcMemAllocFn>(b"rpcmem_alloc\0")?,
                *lib.get::<RpcMemFreeFn>(b"rpcmem_free\0")?,
                *lib.get::<RpcMemToFdFn>(b"rpcmem_to_fd\0")?,
            )
        };
        Ok(Arc::new(Self {
            alloc,
            free,
            to_fd,
            _lib: lib,
        }))
    }

    #[cfg(all(windows, target_arch = "aarch64"))]
    pub(crate) fn read_only_importer(self: Arc<Self>) -> Option<ReadOnlyRpcMem> {
        // SAFETY: this is the FastRPC import ABI from the same DLL as to_fd.
        let register = unsafe {
            *self
                ._lib
                .get::<RpcMemRegisterFn>(b"remote_register_buf_attr2\0")
                .ok()?
        };
        Some(ReadOnlyRpcMem {
            register,
            loader: self,
        })
    }

    /// Allocate a zero-copy `rpcmem` buffer of `bytes` bytes.
    pub fn allocate(self: &Arc<Self>, bytes: usize) -> Option<RpcMemBuffer> {
        let size_i32 = i32::try_from(bytes).ok()?;
        if size_i32 <= 0 {
            return None;
        }
        // SAFETY: valid positive byte size for `rpcmem_alloc`.
        let ptr = unsafe { (self.alloc)(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size_i32) };
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `ptr` was just returned by `rpcmem_alloc`.
        let fd = unsafe { (self.to_fd)(ptr) };
        if fd < 0 || fd == QNN_MEM_INVALID_FD {
            // SAFETY: release allocation that failed fd lookup.
            unsafe { (self.free)(ptr) };
            return None;
        }
        Some(RpcMemBuffer {
            loader: Arc::clone(self),
            ptr,
            fd,
            len: bytes,
        })
    }
}

#[cfg(all(windows, target_arch = "aarch64"))]
pub(crate) struct ReadOnlyRpcMem {
    register: RpcMemRegisterFn,
    loader: Arc<RpcMemLoader>,
}

#[cfg(all(windows, target_arch = "aarch64"))]
impl ReadOnlyRpcMem {
    const ATTRS: i32 = 256 | 512; // RPCMEM_ATTR_IMPORT_BUFFER | RPCMEM_ATTR_READ_ONLY

    /// `ptr..ptr+len` must remain mapped until a successful release.
    pub(crate) unsafe fn import(&self, ptr: *mut c_void, len: usize) -> i32 {
        // SAFETY: the caller keeps the immutable host mapping alive.
        unsafe {
            (self.register)(ptr, len, 0, Self::ATTRS);
            (self.loader.to_fd)(ptr)
        }
    }

    /// `ptr` and `len` must match an import no longer borrowed by QNN.
    pub(crate) unsafe fn release(&self, ptr: *mut c_void, len: usize) -> bool {
        // SAFETY: the caller identified a live import and finished all of its uses.
        unsafe {
            (self.register)(ptr, len, -1, Self::ATTRS);
            (self.loader.to_fd)(ptr) == -1
        }
    }
}

/// Owned `rpcmem` host+DSP shared allocation with valid DMA/ION file descriptor.
pub struct RpcMemBuffer {
    loader: Arc<RpcMemLoader>,
    ptr: *mut c_void,
    fd: i32,
    len: usize,
}

// SAFETY: `RpcMemBuffer` owns an exclusive allocation whose address is thread-portable.
unsafe impl Send for RpcMemBuffer {}
unsafe impl Sync for RpcMemBuffer {}

impl RpcMemBuffer {
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.cast()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.cast()
    }

    pub fn fd(&self) -> i32 {
        self.fd
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for RpcMemBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `self.loader.alloc` and is freed once.
            unsafe { (self.loader.free)(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// A QNN memory handle registered via `QnnMem_register` against a live `QnnContext`.
/// Automatically calls `QnnMem_deRegister` on drop.
pub struct RegisteredQnnMem {
    runtime: Arc<QnnRuntime>,
    handle: Qnn_MemHandle_t,
    /// Optional backing `rpcmem` buffer kept alive until after `QnnMem_deRegister`.
    _backing: Option<RpcMemBuffer>,
}

// SAFETY: `Qnn_MemHandle_t` is an opaque QNN backend handle synchronized by callers.
unsafe impl Send for RegisteredQnnMem {}
unsafe impl Sync for RegisteredQnnMem {}

/// Slice parameters for registering a custom HTP shared buffer (`QNN_HTP_MEM_SHARED_BUFFER`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HtpSharedBufferSlice {
    pub fd: i32,
    pub offset: u64,
    pub total_size: u64,
}

impl RegisteredQnnMem {
    /// Register an ION/rpcmem file descriptor directly with `QnnMem_register`.
    ///
    /// # Safety
    /// `context` must be a valid, live `Qnn_ContextHandle_t` belonging to `runtime` that
    /// outlives the returned `RegisteredQnnMem`.
    pub unsafe fn register_ion(
        runtime: Arc<QnnRuntime>,
        context: Qnn_ContextHandle_t,
        mut dims: Vec<u32>,
        data_type: Qnn_DataType_t,
        fd: i32,
        backing: Option<RpcMemBuffer>,
    ) -> Result<Self> {
        let register_fn =
            runtime
                .vtable()
                .memRegister
                .ok_or_else(|| QnnError::MissingVtableEntry {
                    backend: runtime.backend(),
                    entry: "memRegister",
                })?;

        let descriptor = Qnn_MemDescriptor_t {
            memShape: Qnn_MemShape_t {
                numDim: dims.len() as u32,
                dimSize: if dims.is_empty() {
                    std::ptr::null_mut()
                } else {
                    dims.as_mut_ptr()
                },
                shapeConfig: std::ptr::null(),
            },
            dataType: data_type,
            memType: QNN_MEM_TYPE_ION,
            __bindgen_anon_1: Qnn_MemDescriptor_t__bindgen_ty_1 {
                ionInfo: Qnn_MemIonInfo_t { fd },
            },
        };
        let mut handle: Qnn_MemHandle_t = std::ptr::null_mut();
        // SAFETY: `context` is valid per caller contract; `descriptor` and `dims` stay alive.
        let status = unsafe { register_fn(context, &descriptor, 1, &mut handle) };
        if status != QNN_SUCCESS {
            return Err(QnnError::from_status(
                runtime.backend(),
                "QnnMem_register(ION)",
                status,
                format!("fd={fd}, dims={dims:?}"),
            ));
        }
        Ok(Self {
            runtime,
            handle,
            _backing: backing,
        })
    }

    /// Register a shared-buffer slice (`QnnMemHtp_Descriptor_t`) via
    /// `QnnMem_register(QNN_MEM_TYPE_CUSTOM)`.
    ///
    /// # Safety
    /// `context` must be a valid, live `Qnn_ContextHandle_t` belonging to `runtime` that
    /// outlives the returned `RegisteredQnnMem`.
    pub unsafe fn register_htp_shared_buffer(
        runtime: Arc<QnnRuntime>,
        context: Qnn_ContextHandle_t,
        mut dims: Vec<u32>,
        data_type: Qnn_DataType_t,
        slice: HtpSharedBufferSlice,
        backing: Option<RpcMemBuffer>,
    ) -> Result<Self> {
        let register_fn =
            runtime
                .vtable()
                .memRegister
                .ok_or_else(|| QnnError::MissingVtableEntry {
                    backend: runtime.backend(),
                    entry: "memRegister",
                })?;

        let mut htp_desc = QnnMemHtp_Descriptor_t {
            type_: QNN_HTP_MEM_SHARED_BUFFER,
            size: slice.total_size,
            __bindgen_anon_1: QnnMemHtp_Descriptor_t__bindgen_ty_1 {
                sharedBufferConfig: QnnHtpMem_SharedBufferConfig_t {
                    fd: slice.fd,
                    offset: slice.offset,
                },
            },
        };
        let descriptor = Qnn_MemDescriptor_t {
            memShape: Qnn_MemShape_t {
                numDim: dims.len() as u32,
                dimSize: if dims.is_empty() {
                    std::ptr::null_mut()
                } else {
                    dims.as_mut_ptr()
                },
                shapeConfig: std::ptr::null(),
            },
            dataType: data_type,
            memType: QNN_MEM_TYPE_CUSTOM,
            __bindgen_anon_1: Qnn_MemDescriptor_t__bindgen_ty_1 {
                customInfo: (&mut htp_desc as *mut QnnMemHtp_Descriptor_t).cast(),
            },
        };
        let mut handle: Qnn_MemHandle_t = std::ptr::null_mut();
        // SAFETY: `context` is valid per caller contract; `htp_desc`, `descriptor`, and `dims` stay alive.
        let status = unsafe { register_fn(context, &descriptor, 1, &mut handle) };
        if status != QNN_SUCCESS {
            return Err(QnnError::from_status(
                runtime.backend(),
                "QnnMem_register(HTP_SHARED_BUFFER)",
                status,
                format!(
                    "fd={}, offset={}, total_size={}",
                    slice.fd, slice.offset, slice.total_size
                ),
            ));
        }
        Ok(Self {
            runtime,
            handle,
            _backing: backing,
        })
    }

    pub fn raw_handle(&self) -> Qnn_MemHandle_t {
        self.handle
    }
}

impl Drop for RegisteredQnnMem {
    fn drop(&mut self) {
        if !self.handle.is_null()
            && let Some(deregister_fn) = self.runtime.vtable().memDeRegister
        {
            let h = self.handle;
            // SAFETY: `h` was returned by `memRegister` on `self.runtime` and is deregistered once.
            let _ = unsafe { deregister_fn(&h, 1) };
            self.handle = std::ptr::null_mut();
        }
    }
}
