use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::os::windows::fs::OpenOptionsExt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use memmap2::{Mmap, MmapOptions};
use windows_sys::Win32::Storage::FileSystem::FILE_SHARE_READ;

use crate::config::QnnBackendKind;
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_BACKEND_ID_HTP, QNN_CONTEXT_CALLBACK_DMA_BUFFER, QNN_CONTEXT_CALLBACK_DMA_BUFFER_VERSION_1,
    QNN_CONTEXT_ERROR_ABORTED, QNN_CONTEXT_ERROR_INVALID_ARGUMENT, QNN_CONTEXT_ERROR_MEM_ALLOC,
    QNN_SUCCESS, Qnn_ContextBinaryCallback_t, Qnn_ContextBinaryCallback_t__bindgen_ty_1,
    Qnn_ContextBinaryDataRequest_t, Qnn_ContextBinaryDmaBufferCallback_t,
    Qnn_ContextBinaryDmaBufferCallback_t__bindgen_ty_1, Qnn_ContextBinaryDmaBufferCallbackV1_t,
    Qnn_ContextBinaryDmaDataMem_t, Qnn_ContextBinaryDmaDataResponse_t, Qnn_ContextHandle_t,
    Qnn_ErrorHandle_t, Qnn_MemDmaBufInfo_t, Qnn_ProfileHandle_t,
};
use crate::rpcmem::{ReadOnlyRpcMem, RpcMemLoader};
use crate::runtime::QnnRuntime;

type FreeContext =
    unsafe extern "C" fn(Qnn_ContextHandle_t, Qnn_ProfileHandle_t) -> Qnn_ErrorHandle_t;

pub(crate) struct MappedContext(Option<LiveContext>);

struct LiveContext {
    _runtime: Arc<QnnRuntime>,
    file: Arc<ContextFile>,
    free: FreeContext,
    handle: Qnn_ContextHandle_t,
}

impl MappedContext {
    pub(crate) fn load(runtime: Arc<QnnRuntime>, path: &Path) -> Result<Self> {
        let invalid = |reason: &str| QnnError::InvalidConfig {
            field: "context_binary",
            reason: format!(
                "cannot DMA-map QNN context '{}': {reason}; use from_binary_file for copied loading",
                path.display(),
            ),
        };
        if runtime.backend() != QnnBackendKind::Htp {
            return Err(invalid("file-backed DMA is supported only by HTP"));
        }
        if runtime.config().htp.share_resources {
            return Err(invalid(
                "resource sharing requires an asynchronous context group",
            ));
        }
        let create = runtime
            .vtable()
            .contextCreateFromBinaryWithCallback
            .ok_or_else(|| {
                let core = runtime.api_version().coreApiVersion;
                invalid(&format!(
                    "QNN core API {}.{}.{} does not expose contextCreateFromBinaryWithCallback; install an HTP QAIRT runtime exposing the v2.40 callback table",
                    core.major, core.minor, core.patch,
                ))
            })?;
        let free = runtime
            .vtable()
            .contextFree
            .ok_or_else(|| invalid("the QAIRT runtime does not expose contextFree"))?;
        let rpc = runtime
            .rpcmem()
            .cloned()
            .or_else(RpcMemLoader::try_load)
            .and_then(RpcMemLoader::read_only_importer)
            .ok_or_else(|| invalid("the active FastRPC driver cannot import read-only buffers"))?;

        let io = |source| QnnError::Io {
            path: path.to_path_buf(),
            source,
        };
        let file = OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(path)
            .map_err(io)?;
        let metadata = file.metadata().map_err(io)?;
        if !metadata.is_file() || metadata.len() == 0 || metadata.len() > isize::MAX as u64 {
            return Err(invalid(
                "expected a nonempty regular file that fits the host address space",
            ));
        }
        // SAFETY: Windows sharing denies writers/deletion, and `_file` stays
        // open through unmapping. FastRPC imports these pages read-only.
        let map = unsafe { MmapOptions::new().map(&file) }.map_err(io)?;
        let (binary, blob) = runtime
            .inspect_context_binary_details(&map, false)
            .map_err(|error| invalid(&format!("cannot inspect the compiled binary: {error}")))?;
        if binary.backend_id != QNN_BACKEND_ID_HTP
            || (blob.major, blob.minor, blob.patch) < (3, 3, 3)
        {
            return Err(invalid(&format!(
                "the file's backend ID {} and blob version {}.{}.{} are not HTP blob v3.3.3 or later; regenerate the context with the installed HTP SDK",
                binary.backend_id, blob.major, blob.minor, blob.patch,
            )));
        }
        let file = Arc::<ContextFile>::new_cyclic(|state| ContextFile {
            callback: dma_callback(state.as_ptr().cast_mut().cast()),
            path: path.to_path_buf(),
            rpc,
            registry: Mutex::new(Registry::default()),
            interrupted: AtomicBool::new(false),
            map,
            _file: file,
        });
        let mut handle = ptr::null_mut();
        // SAFETY: the Arc owns the pinned callback, read-only view, and driver
        // through the call and until QNN no longer uses them.
        let status = unsafe {
            create(
                runtime.backend_handle(),
                runtime.device_handle(),
                ptr::null_mut(),
                &file.callback,
                file.map.as_ptr().cast(),
                file.map.len() as u64,
                &mut handle,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        let live = LiveContext {
            _runtime: Arc::clone(&runtime),
            file: Arc::clone(&file),
            free,
            handle,
        };
        let mapped = if status != QNN_SUCCESS && !handle.is_null() {
            // Only a successful creation transfers a valid handle. Do not free
            // an unowned handle or unmap backing that the backend may still use.
            let _ = Box::leak(Box::new(live));
            tracing::error!(path = %path.display(), status,
                "QNN returned a handle after failed creation; retaining its DMA backing and runtime until process exit");
            Self(None)
        } else {
            Self(Some(live))
        };
        let (imported, dma_ranges, failure) = {
            let registry = file
                .registry
                .lock()
                .map_err(|_| invalid("a DMA callback was interrupted"))?;
            (
                registry.imported,
                registry.regions.len(),
                registry.failure.clone(),
            )
        };
        if status != QNN_SUCCESS {
            let mut detail = runtime.format_error_detail(status);
            if let Some(failure) = &failure {
                detail.push_str(&format!("; DMA callback: {failure}"));
            }
            return Err(QnnError::from_status(
                runtime.backend(),
                "QnnContext_createFromBinaryWithCallback",
                status,
                format!(
                    "'{}': {detail}; use from_binary_file for copied loading",
                    path.display()
                ),
            ));
        }
        if file.interrupted.load(Ordering::Relaxed) {
            return Err(invalid("a DMA callback terminated unexpectedly"));
        }
        if handle.is_null() || !imported || failure.is_some() {
            return Err(invalid(failure.as_deref().unwrap_or(
                "the backend did not return a valid context with successful file imports",
            )));
        }
        tracing::debug!(path = %path.display(), dma_ranges, "Loaded read-only DMA-mapped QNN context");
        Ok(mapped)
    }

    pub(crate) fn handle(&self) -> Qnn_ContextHandle_t {
        self.0.as_ref().expect("mapped context is live").handle
    }
}

impl Drop for MappedContext {
    fn drop(&mut self) {
        let Some(live) = self.0.take() else { return };
        if !live.handle.is_null() {
            // SAFETY: this owner frees the context once, with all callbacks still live.
            let status = unsafe { (live.free)(live.handle, ptr::null_mut()) };
            if status != QNN_SUCCESS {
                let live = Box::leak(Box::new(live));
                tracing::error!(path = %live.file.path.display(), status,
                    "QNN could not free a mapped context; retaining its DMA backing and runtime until process exit");
                return;
            }
        }
        if !live.file.release_remaining() {
            let live = Box::leak(Box::new(live));
            tracing::error!(path = %live.file.path.display(),
                "FastRPC did not release all DMA ranges after QNN teardown; retaining the mapping until process exit");
        }
    }
}

struct ContextFile {
    callback: Qnn_ContextBinaryCallback_t,
    path: PathBuf,
    rpc: ReadOnlyRpcMem,
    registry: Mutex<Registry>,
    interrupted: AtomicBool,
    map: Mmap,
    _file: File,
}

// SAFETY: the callback pointer points back to this pinned Arc allocation.
// QNN may call it on another thread; the file is read-only and the registry
// serializes FastRPC calls and range ownership.
unsafe impl Send for ContextFile {}
unsafe impl Sync for ContextFile {}

#[derive(Default)]
struct Registry {
    regions: BTreeMap<usize, Imported>,
    failure: Option<String>,
    imported: bool,
}

struct Imported {
    len: usize,
    fd: i32,
    leases: usize,
}

struct CallbackError {
    status: Qnn_ErrorHandle_t,
    reason: String,
}

impl CallbackError {
    fn invalid(reason: impl Into<String>) -> Self {
        Self {
            status: QNN_CONTEXT_ERROR_INVALID_ARGUMENT.into(),
            reason: reason.into(),
        }
    }

    fn driver(reason: impl Into<String>) -> Self {
        Self {
            status: QNN_CONTEXT_ERROR_MEM_ALLOC.into(),
            reason: reason.into(),
        }
    }
}

fn checked_range(
    req: Qnn_ContextBinaryDataRequest_t,
    file_len: usize,
) -> std::result::Result<(usize, usize), CallbackError> {
    let offset = usize::try_from(req.offset)
        .map_err(|_| CallbackError::invalid("DMA offset is not addressable"))?;
    let len = usize::try_from(req.size)
        .map_err(|_| CallbackError::invalid("DMA length is not addressable"))?;
    if req.isBackendMappingNeeded != 1
        || len == 0
        || offset.checked_add(len).is_none_or(|end| end > file_len)
    {
        return Err(CallbackError::invalid(format!(
            "out-of-range or non-DMA file import: offset={offset}, length={len}"
        )));
    }
    Ok((offset, len))
}

impl ContextFile {
    fn ptr_at(&self, offset: usize) -> *mut c_void {
        self.map.as_ptr().wrapping_add(offset).cast_mut().cast()
    }

    fn provide(
        &self,
        req: Qnn_ContextBinaryDataRequest_t,
    ) -> std::result::Result<Qnn_ContextBinaryDmaDataResponse_t, CallbackError> {
        let (offset, len) = checked_range(req, self.map.len())?;
        let mut registry = self
            .registry
            .lock()
            .map_err(|_| CallbackError::driver("DMA registry was interrupted"))?;
        let data = self.ptr_at(offset);
        let fd = if let Some(entry) = registry.regions.get_mut(&offset) {
            if entry.len != len {
                return Err(CallbackError::invalid(format!(
                    "inconsistent DMA lengths for file offset {offset}"
                )));
            }
            entry.leases = entry
                .leases
                .checked_add(1)
                .ok_or_else(|| CallbackError::invalid("DMA lease count overflow"))?;
            entry.fd
        } else {
            // SAFETY: the checked range belongs to the read-only, file-pinned view.
            let fd = unsafe { self.rpc.import(data, len) };
            if fd < 0 {
                return Err(CallbackError::driver(format!(
                    "FastRPC rejected file range {offset}+{len}"
                )));
            }
            registry
                .regions
                .insert(offset, Imported { len, fd, leases: 1 });
            fd
        };
        registry.imported = true;
        Ok(Qnn_ContextBinaryDmaDataResponse_t {
            dmaBuffer: Qnn_MemDmaBufInfo_t { fd, data },
            dataStartOffset: 0,
            alignedSize: req.size,
        })
    }

    fn release(
        &self,
        data: Qnn_ContextBinaryDmaDataMem_t,
    ) -> std::result::Result<(), CallbackError> {
        let offset = (data.dmaBuffer.data as usize)
            .checked_sub(self.map.as_ptr() as usize)
            .ok_or_else(|| {
                CallbackError::invalid("DMA release address precedes the mapped file")
            })?;
        let mut registry = self
            .registry
            .lock()
            .map_err(|_| CallbackError::driver("DMA registry was interrupted"))?;
        let Some(entry) = registry.regions.get_mut(&offset) else {
            return Err(CallbackError::invalid(format!(
                "no DMA import at file offset {offset}"
            )));
        };
        if entry.len as u64 != data.memSize || entry.fd != data.dmaBuffer.fd {
            return Err(CallbackError::invalid(format!(
                "DMA release does not match the import at offset {offset}"
            )));
        }
        if entry.leases > 1 {
            entry.leases -= 1;
            return Ok(());
        }
        // SAFETY: QNN released the last lease for this checked import.
        if !unsafe { self.rpc.release(self.ptr_at(offset), entry.len) } {
            return Err(CallbackError::driver(format!(
                "FastRPC did not release the import at file offset {offset}"
            )));
        }
        registry.regions.remove(&offset);
        Ok(())
    }

    fn release_remaining(&self) -> bool {
        let Ok(mut registry) = self.registry.lock() else {
            return false;
        };
        // SAFETY: called only once QNN has no live context borrowing the file.
        registry
            .regions
            .retain(|&offset, entry| !unsafe { self.rpc.release(self.ptr_at(offset), entry.len) });
        registry.regions.is_empty()
    }
}

fn dma_callback(notify: *mut c_void) -> Qnn_ContextBinaryCallback_t {
    Qnn_ContextBinaryCallback_t {
        type_: QNN_CONTEXT_CALLBACK_DMA_BUFFER,
        __bindgen_anon_1: Qnn_ContextBinaryCallback_t__bindgen_ty_1 {
            dmaBufferCallback: Qnn_ContextBinaryDmaBufferCallback_t {
                version: QNN_CONTEXT_CALLBACK_DMA_BUFFER_VERSION_1,
                __bindgen_anon_1: Qnn_ContextBinaryDmaBufferCallback_t__bindgen_ty_1 {
                    v1: Qnn_ContextBinaryDmaBufferCallbackV1_t {
                        dataProvide: Some(provide_dma),
                        dataRelease: Some(release_dma),
                        notifyParam: notify,
                    },
                },
            },
        },
    }
}

unsafe extern "C" fn provide_dma(
    req: Qnn_ContextBinaryDataRequest_t,
    response: *mut Qnn_ContextBinaryDmaDataResponse_t,
    notify: *mut c_void,
) -> Qnn_ErrorHandle_t {
    // SAFETY: QNN passes the state owned by the live context back to the callback.
    unsafe {
        with_callback(notify, |file| {
            if response.is_null() {
                return Err(CallbackError::invalid("QNN passed a null DMA response"));
            }
            response.write(file.provide(req)?);
            Ok(())
        })
    }
}

unsafe extern "C" fn release_dma(
    data: Qnn_ContextBinaryDmaDataMem_t,
    notify: *mut c_void,
) -> Qnn_ErrorHandle_t {
    // SAFETY: QNN passes the state owned by the live context back to the callback.
    unsafe { with_callback(notify, |file| file.release(data)) }
}

unsafe fn with_callback(
    notify: *mut c_void,
    f: impl FnOnce(&ContextFile) -> std::result::Result<(), CallbackError>,
) -> Qnn_ErrorHandle_t {
    // SAFETY: QNN supplies our pinned Arc address and does not outlive its owner.
    let Some(file) = (unsafe { notify.cast::<ContextFile>().as_ref() }) else {
        return QNN_CONTEXT_ERROR_INVALID_ARGUMENT.into();
    };
    catch_unwind(AssertUnwindSafe(|| match f(file) {
        Ok(()) => QNN_SUCCESS,
        Err(error) => {
            if let Ok(mut registry) = file.registry.lock() {
                registry.failure.get_or_insert(error.reason);
            }
            error.status
        }
    }))
    .unwrap_or_else(|_| {
        file.interrupted.store(true, Ordering::Relaxed);
        QNN_CONTEXT_ERROR_ABORTED.into()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_context_requires_advertised_dma_callback() {
        let (runtime, _) = crate::mock::mock_runtime(crate::QnnConfig::htp(), false, false, false);
        let error =
            crate::QnnSharedContext::from_mapped_binary_file(runtime, Path::new("absent.bin"))
                .expect_err("a runtime without the DMA callback cannot open a mapped context");
        assert!(
            matches!(error, QnnError::InvalidConfig { field: "context_binary", reason }
            if reason.contains("contextCreateFromBinaryWithCallback") && reason.contains("from_binary_file"))
        );
    }

    #[test]
    fn dma_import_range_must_be_inside_the_file_and_nonempty() {
        let req = |offset, size, is_backend_mapping_needed| Qnn_ContextBinaryDataRequest_t {
            offset,
            size,
            isBackendMappingNeeded: is_backend_mapping_needed,
        };
        assert!(matches!(checked_range(req(8, 24, 1), 32), Ok((8, 24))));
        for invalid in [
            req(8, 25, 1),
            req(0, 0, 1),
            req(0, 1, 0),
            req(u64::MAX - 2, 4, 1),
        ] {
            assert!(checked_range(invalid, 32).is_err());
        }
    }
}
