//! Code residency is independent of compiled plans and native allocation owners.
use crate::{EpError, Result};
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

pub(super) struct NativeCodeImage {
    library: libloading::Library,
    extensions: super::extensions::ResolvedPluginExtensions,
    loader_handle: usize,
    callback_resident: AtomicBool,
}
/// Retains code only, never a compiled plan or its cached arrays. Native context
/// ownership is a separate responsibility of the backing's NativeResourceLease.
pub(super) struct NativeCodePin {
    _image: Arc<NativeCodeImage>,
}
impl NativeCodeImage {
    pub(super) fn new(library: libloading::Library) -> Arc<Self> {
        Self::with_extensions(
            library,
            super::extensions::ResolvedPluginExtensions::default(),
        )
    }

    pub(super) fn with_extensions(
        library: libloading::Library,
        extensions: super::extensions::ResolvedPluginExtensions,
    ) -> Arc<Self> {
        // Round-trip one owned loader reference to obtain its identity. Rebuild
        // exactly that reference; do not create a second owner from a borrowed handle.
        #[cfg(unix)]
        let (library, loader_handle) = {
            let native: libloading::os::unix::Library = library.into();
            let handle = native.into_raw();
            // SAFETY: ownership was transferred by into_raw immediately above.
            (
                libloading::Library::from(unsafe {
                    libloading::os::unix::Library::from_raw(handle)
                }),
                handle as usize,
            )
        };
        #[cfg(windows)]
        let (library, loader_handle) = {
            let native: libloading::os::windows::Library = library.into();
            let handle = native.into_raw();
            // SAFETY: ownership was transferred by into_raw immediately above.
            (
                libloading::Library::from(unsafe {
                    libloading::os::windows::Library::from_raw(handle)
                }),
                handle as usize,
            )
        };
        Arc::new(Self {
            library,
            extensions,
            loader_handle,
            callback_resident: AtomicBool::new(false),
        })
    }
    pub(super) fn library(&self) -> &libloading::Library {
        &self.library
    }
    pub(super) fn extensions(&self) -> &super::extensions::ResolvedPluginExtensions {
        &self.extensions
    }
    pub(super) fn retain_for_callback(self: &Arc<Self>) -> Result<NativeCodePin> {
        // A last scope release may occur *inside* plugin code, before returning
        // to it. Dropping the last Library there could unmap that return address.
        // ORT's plugin ABI has no post-callback quiescence handshake. Opted-in
        // async exports therefore keep one loader reference per handle resident
        // to process exit. Model data/state still drop normally. Do not replace
        // this with a Runtime Arc: cached arrays could form a strong cycle.
        if !self.callback_resident.load(Ordering::Acquire) {
            static RESIDENT: OnceLock<Mutex<HashMap<usize, Arc<NativeCodeImage>>>> =
                OnceLock::new();
            let mut resident = RESIDENT.get_or_init(|| Mutex::new(HashMap::new())).lock().map_err(|_| EpError::KernelFailed(
                "native callback code residency lock was poisoned; recreate the process before exporting asynchronous scopes".into()))?;
            resident
                .entry(self.loader_handle)
                .or_insert_with(|| self.clone());
            self.callback_resident.store(true, Ordering::Release);
        }
        Ok(NativeCodePin {
            _image: self.clone(),
        })
    }
    #[cfg(test)]
    pub(super) fn current_process() -> Arc<Self> {
        #[cfg(unix)]
        let library = libloading::os::unix::Library::this().into();
        #[cfg(windows)]
        let library = libloading::os::windows::Library::this().unwrap().into();
        Self::new(library)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct CallbackOwner {
        _image: Arc<NativeCodeImage>,
        _pin: NativeCodePin,
    }
    unsafe extern "C" fn release_inside_callback(context: *mut std::ffi::c_void) {
        // SAFETY: the fixture passes the unique Box from this test exactly once.
        unsafe {
            drop(Box::from_raw(context.cast::<CallbackOwner>()));
        }
    }
    #[test]
    #[ignore = "requires NXRT_NATIVE_CODE_TEST_LIBRARY compiled from .github/tests/native_code_callback.c"]
    fn callback_can_release_last_export_and_return_to_resident_code() {
        let path = std::env::var_os("NXRT_NATIVE_CODE_TEST_LIBRARY")
            .expect("set NXRT_NATIVE_CODE_TEST_LIBRARY to the compiled callback fixture");
        // SAFETY: fixture library is explicitly supplied by the validation harness.
        let image = NativeCodeImage::new(unsafe { libloading::Library::new(path) }.unwrap());
        type Call = unsafe extern "C" fn(
            unsafe extern "C" fn(*mut std::ffi::c_void),
            *mut std::ffi::c_void,
        ) -> u32;
        // SAFETY: the fixture's exported C signature matches Call.
        let call = unsafe {
            *image
                .library()
                .get::<Call>(b"nxrt_callback_roundtrip\0")
                .unwrap()
        };
        let weak = Arc::downgrade(&image);
        let pin = image.retain_for_callback().unwrap();
        let context = Box::into_raw(Box::new(CallbackOwner {
            _image: image,
            _pin: pin,
        }))
        .cast();
        // SAFETY: the callback consumes context once; the native fixture executes
        // more of its own code after that callback returns.
        assert_eq!(unsafe { call(release_inside_callback, context) }, 42);
        assert!(
            weak.upgrade().is_some(),
            "code must not unload while returning from the final scope-release callback"
        );
    }
}
