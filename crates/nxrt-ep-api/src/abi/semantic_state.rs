//! Cold declarations from the selected image's actual compiled compute-info.
use super::code::NativeCodeImage;
use nxrt_ort_sys::OrtNodeComputeInfo;
use std::{ffi::c_char, mem::size_of, sync::Arc};

pub const STATE_UNKNOWN: u32 = 0;
pub const STATELESS: u32 = 1;
const VERSION: u32 = 1;

pub type SemanticStateQueryV1 =
    unsafe extern "C" fn(*const OrtNodeComputeInfo, *mut u32, *mut c_char, usize) -> i32;
type Query = SemanticStateQueryV1;

/// Versioned ABI table defined by `nxrt_semantic_state.h`.
#[repr(C)]
pub struct SemanticStateApiV1 {
    struct_size: u32,
    version: u32,
    query: Option<Query>,
}
type Api = SemanticStateApiV1;
type GetApi = unsafe extern "C" fn(u32, *mut *const Api, *mut c_char, usize) -> i32;

impl SemanticStateApiV1 {
    pub const fn new(query: SemanticStateQueryV1) -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            version: VERSION,
            query: Some(query),
        }
    }

    /// Publish this image's static semantic-state v1 ABI table.
    ///
    /// # Safety
    /// Non-null output pointers must be writable for the pointer slot and for
    /// `capacity` bytes of error storage, respectively.
    pub unsafe fn respond(
        &'static self,
        version: u32,
        out: *mut *const Self,
        error: *mut c_char,
        capacity: usize,
    ) -> i32 {
        if out.is_null() || version != VERSION {
            if !out.is_null() {
                unsafe { out.write(std::ptr::null()) };
            }
            unsafe {
                super::extensions::write_c_error(
                    error,
                    capacity,
                    "semantic-state API requires a writable output slot and ABI version 1",
                )
            };
            return -1;
        }
        unsafe { out.write(self) };
        0
    }
}

#[derive(Clone, Debug)]
pub(super) enum Declaration {
    Stateless,
    Unknown(Arc<str>),
}
impl Declaration {
    pub(super) fn require_stateless(&self) -> crate::Result<()> {
        match self {
            Self::Stateless => Ok(()),
            Self::Unknown(cause) => Err(crate::EpError::KernelFailed(format!(
                "plugin compiled plan has no complete portable semantic-state inventory: {cause}; use a plugin implementing nxrt_semantic_state.h for this actual plan or select a provider with a complete state participant"
            ))),
        }
    }
}
fn message(error: &[u8], fallback: &str) -> String {
    let end = error.iter().position(|&b| b == 0).unwrap_or(error.len());
    if end == 0 {
        fallback.into()
    } else {
        String::from_utf8_lossy(&error[..end]).into_owned()
    }
}

/// Function pointers are used only while `image` remains retained by the
/// compiling runtime. No callback survives into Run or cached declarations.
pub(super) fn load(image: &NativeCodeImage) -> Result<Query, Arc<str>> {
    // SAFETY: optional versioned symbol in the explicitly selected native image.
    let getter = unsafe {
        image
            .library()
            .get::<GetApi>(b"nxrt_get_semantic_state_api\0")
    }
    .map_err(|_| Arc::from("selected plugin image does not export nxrt_get_semantic_state_api"))?;
    let mut table = std::ptr::null();
    let mut error = [0u8; 512];
    // SAFETY: initialized bounded outputs; image pins the getter and its table.
    let status = unsafe { getter(VERSION, &mut table, error.as_mut_ptr().cast(), error.len()) };
    if status != 0 {
        return Err(format!(
            "semantic-state API lookup failed ({status}): {}",
            message(&error, "plugin supplied no diagnostic")
        )
        .into());
    }
    // SAFETY: the selected plugin promises a readable table header on success.
    unsafe { validate(table) }
}
unsafe fn validate(table: *const Api) -> Result<Query, Arc<str>> {
    if table.is_null() {
        return Err("semantic-state API lookup returned a null table".into());
    }
    // Read only the size prefix before touching the rest of a versioned table.
    let bytes = unsafe { std::ptr::read_unaligned(table.cast::<u32>()) };
    if (bytes as usize) < size_of::<Api>() {
        return Err("semantic-state API table is smaller than v1".into());
    }
    let api = unsafe { std::ptr::read_unaligned(table) };
    if api.version != VERSION {
        return Err(format!(
            "semantic-state API version {} is unsupported; require v1",
            api.version
        )
        .into());
    }
    api.query
        .ok_or_else(|| Arc::from("semantic-state API has no query callback"))
}
/// # Safety
/// `info` must be a live Compile result belonging to the image used by `load`.
pub(super) unsafe fn query(
    api: &Result<Query, Arc<str>>,
    info: *const OrtNodeComputeInfo,
) -> Declaration {
    let callback = match api {
        Ok(callback) => callback,
        Err(cause) => return Declaration::Unknown(cause.clone()),
    };
    let mut kind = STATE_UNKNOWN;
    let mut error = [0u8; 512];
    // SAFETY: caller supplies this same image's live Compile result; callback
    // is resolved once cold while the owning runtime and code are retained.
    let status = unsafe { callback(info, &mut kind, error.as_mut_ptr().cast(), error.len()) };
    if status != 0 {
        return Declaration::Unknown(
            format!(
                "actual compute-info semantic query failed ({status}): {}",
                message(&error, "plugin supplied no diagnostic")
            )
            .into(),
        );
    }
    match kind {
        STATELESS => Declaration::Stateless,
        STATE_UNKNOWN => Declaration::Unknown(
            message(
                &error,
                "plugin declares this actual compiled plan's semantic state unknown",
            )
            .into(),
        ),
        other => Declaration::Unknown(
            format!("actual compute-info semantic query returned invalid kind {other}").into(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    static QUERY_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static QUERIED_INFO: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    unsafe extern "C" fn stateless(
        info: *const OrtNodeComputeInfo,
        kind: *mut u32,
        _: *mut c_char,
        _: usize,
    ) -> i32 {
        QUERY_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        QUERIED_INFO.store(info as usize, std::sync::atomic::Ordering::Relaxed);
        if info.is_null() {
            return -1;
        }
        unsafe {
            *kind = 1;
        }
        0
    }
    unsafe extern "C" fn unknown(
        _: *const OrtNodeComputeInfo,
        kind: *mut u32,
        _: *mut c_char,
        _: usize,
    ) -> i32 {
        unsafe {
            *kind = 0;
        }
        0
    }
    unsafe extern "C" fn invalid(
        _: *const OrtNodeComputeInfo,
        kind: *mut u32,
        _: *mut c_char,
        _: usize,
    ) -> i32 {
        unsafe {
            *kind = 77;
        }
        0
    }
    unsafe extern "C" fn failed(
        _: *const OrtNodeComputeInfo,
        kind: *mut u32,
        _: *mut c_char,
        _: usize,
    ) -> i32 {
        unsafe {
            *kind = 1;
        }
        -7
    }
    fn observed(api: &Result<Query, Arc<str>>, info: *const OrtNodeComputeInfo) -> Declaration {
        // SAFETY: test callbacks only inspect/record the opaque pointer and
        // write bounded outputs; no uninitialized compute-info is read.
        unsafe { query(api, info) }
    }
    #[test]
    fn actual_callback_declarations_and_failures_are_fail_closed() {
        let info = std::mem::MaybeUninit::<OrtNodeComputeInfo>::uninit();
        let declaration = observed(&Ok(stateless as Query), info.as_ptr());
        declaration.require_stateless().unwrap();
        declaration.require_stateless().unwrap();
        assert_eq!(
            QUERY_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "cached inventory checks do not query native code again"
        );
        assert_eq!(
            QUERIED_INFO.load(std::sync::atomic::Ordering::Relaxed),
            info.as_ptr() as usize
        );
        assert!(
            observed(&Ok(unknown as Query), info.as_ptr())
                .require_stateless()
                .unwrap_err()
                .to_string()
                .contains("unknown")
        );
        assert!(
            observed(&Ok(invalid as Query), info.as_ptr())
                .require_stateless()
                .is_err()
        );
        assert!(
            observed(&Ok(failed as Query), info.as_ptr())
                .require_stateless()
                .unwrap_err()
                .to_string()
                .contains("-7")
        );
        assert!(
            observed(&Err(Arc::from("missing export")), info.as_ptr())
                .require_stateless()
                .unwrap_err()
                .to_string()
                .contains("missing export")
        );
    }
    #[test]
    fn versioned_table_rejects_null_short_version_and_missing_callback() {
        assert!(unsafe { validate(std::ptr::null()) }.is_err());
        for api in [
            Api {
                struct_size: 4,
                version: 1,
                query: Some(stateless),
            },
            Api {
                struct_size: size_of::<Api>() as u32,
                version: 2,
                query: Some(stateless),
            },
            Api {
                struct_size: size_of::<Api>() as u32,
                version: 1,
                query: None,
            },
        ] {
            assert!(unsafe { validate(&api) }.is_err());
        }
        let api = Api {
            struct_size: size_of::<Api>() as u32,
            version: 1,
            query: Some(stateless),
        };
        assert!(unsafe { validate(&api) }.is_ok());
    }
}
