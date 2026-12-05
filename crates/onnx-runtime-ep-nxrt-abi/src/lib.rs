//! # `onnx-runtime-ep-nxrt-abi`
//!
//! Stable versioned C ABI for native nxrt execution-provider plugins (§524).
//!
//! This crate defines the binary interface that an nxrt EP plugin exposes as a
//! `cdylib`. The host (`onnx-runtime-ep-nxrt-host`) `dlopen`s the library,
//! negotiates the ABI version, and obtains vtable-based handles for factory,
//! EP, and kernel objects.
//!
//! # Design principles (improvements over ORT plugin ABI)
//!
//! 1. **Explicit ownership**: every pointer-returning function documents who
//!    owns the result. Borrowed pointers are valid only within the callback
//!    frame unless stated otherwise. Owned pointers have a paired release fn.
//! 2. **Fail closed**: incompatible major version → hard rejection with an
//!    actionable error message. Unknown capability bits → rejected.
//! 3. **Panic containment**: every `extern "C"` entry catches panics. Status-
//!    returning functions produce an error code; void-returning ones swallow.
//! 4. **Forward compatibility**: struct-size-based versioning + capability
//!    flags. Adding fields never corrupts older consumers.
//!
//! # Exported symbols
//!
//! A conforming nxrt plugin `cdylib` exports exactly two symbols:
//! - [`NXRT_SYMBOL_NEGOTIATE`] (`NxrtNegotiate`) — version handshake
//! - [`NXRT_SYMBOL_CREATE_EP_FACTORIES`] (`NxrtCreateEpFactories`) — factory creation
//!
//! The host calls `NxrtNegotiate` first. If it succeeds, the host calls
//! `NxrtCreateEpFactories`. Factories and EPs are released through vtable
//! function pointers — no separate release symbol needed.

#![deny(clippy::mem_forget)]

pub mod status;
pub mod testing;
pub mod version;
pub mod vtable;

pub use status::{NXRT_STATUS_MESSAGE_MAX, NxrtStatus, NxrtStatusCode};
pub use testing::{NxrtCreateFactoriesOverride, NxrtNegotiateOverride};
pub use version::{
    NXRT_ABI_VERSION_MAJOR, NXRT_ABI_VERSION_MINOR, NXRT_CAP_ALLOCATOR,
    NXRT_CAP_DEVICE_ENUMERATION, NXRT_CAP_EP_CONTEXT, NXRT_CAP_KNOWN_MASK, NXRT_CAP_STREAM_SYNC,
    NxrtNegotiateRequest, NxrtNegotiateResponse, NxrtVersionRange, validate_negotiation,
};
pub use vtable::{
    NxrtAllocatorVtable, NxrtEpFactoryVtable, NxrtEpVtable, NxrtKernelVtable, NxrtNodeCapability,
    NxrtTensorDesc,
};

// ─── Exported symbol name constants ─────────────────────────────────────────

/// Symbol for version negotiation: `NxrtNegotiate`.
pub const NXRT_SYMBOL_NEGOTIATE: &[u8] = b"NxrtNegotiate";

/// Symbol for factory creation: `NxrtCreateEpFactories`.
pub const NXRT_SYMBOL_CREATE_EP_FACTORIES: &[u8] = b"NxrtCreateEpFactories";

// ─── Function pointer types for the two exported symbols ────────────────────

/// Signature of `NxrtNegotiate`.
///
/// # Ownership
///
/// `request` is borrowed for the duration of the call (caller owns).
/// `response_out` is a caller-provided buffer the plugin writes into.
///
/// # Contract
///
/// Returns [`NxrtStatusCode::Ok`] if negotiation succeeds. On failure the
/// plugin fills `response_out` with the range it supports and returns
/// [`NxrtStatusCode::VersionMismatch`].
pub type NxrtNegotiateFn = unsafe extern "C" fn(
    request: *const NxrtNegotiateRequest,
    response_out: *mut NxrtNegotiateResponse,
) -> NxrtStatus;

/// Signature of `NxrtCreateEpFactories`.
///
/// # Ownership
///
/// Each `*mut NxrtEpFactoryVtable` written to `out_factories` is **owned by
/// the caller** (the host) — the host must eventually call the factory's
/// `release` vtable function to free it.
///
/// # Contract
///
/// Writes up to `max_factories` factory pointers into `out_factories` and
/// sets `*out_num` to the count written. Returns a status.
pub type NxrtCreateEpFactoriesFn = unsafe extern "C" fn(
    out_factories: *mut *mut NxrtEpFactoryVtable,
    max_factories: usize,
    out_num: *mut usize,
) -> NxrtStatus;

// ─── Export macro ───────────────────────────────────────────────────────────

/// Generates a **custom** `NxrtNegotiate` entry point driven by an
/// [`NxrtNegotiateOverride`]. Use for negative-test fixture plugins.
///
/// # Usage
///
/// ```rust,ignore
/// use onnx_runtime_ep_nxrt_abi::export_nxrt_ep_negotiate_custom;
/// use onnx_runtime_ep_nxrt_abi::testing::NxrtNegotiateOverride;
///
/// export_nxrt_ep_negotiate_custom!(NxrtNegotiateOverride::wrong_major(99));
/// ```
#[macro_export]
macro_rules! export_nxrt_ep_negotiate_custom {
    ($override_expr:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn NxrtNegotiate(
            request: *const $crate::NxrtNegotiateRequest,
            response_out: *mut $crate::NxrtNegotiateResponse,
        ) -> $crate::NxrtStatus {
            let over = $override_expr;
            let result = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| unsafe {
                over.execute(request, response_out)
            }));
            match result {
                ::std::result::Result::Ok(status) => status,
                ::std::result::Result::Err(_) => {
                    $crate::NxrtStatus::from_code($crate::NxrtStatusCode::InternalError)
                }
            }
        }
    };
}

/// Generates a **custom** `NxrtCreateEpFactories` entry point driven by an
/// [`NxrtCreateFactoriesOverride`]. Use for negative-test fixture plugins.
///
/// # Usage
///
/// ```rust,ignore
/// use onnx_runtime_ep_nxrt_abi::export_nxrt_ep_create_custom;
/// use onnx_runtime_ep_nxrt_abi::testing::NxrtCreateFactoriesOverride;
///
/// export_nxrt_ep_create_custom!(NxrtCreateFactoriesOverride::error(NxrtStatusCode::DeviceError));
/// ```
#[macro_export]
macro_rules! export_nxrt_ep_create_custom {
    ($override_expr:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn NxrtCreateEpFactories(
            out_factories: *mut *mut $crate::NxrtEpFactoryVtable,
            max_factories: ::core::primitive::usize,
            out_num: *mut ::core::primitive::usize,
        ) -> $crate::NxrtStatus {
            let over = $override_expr;
            let out_factories_raw = out_factories;
            let out_num_raw = out_num;
            let result = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| unsafe {
                over.execute(out_factories_raw, max_factories, out_num_raw)
            }));
            match result {
                ::std::result::Result::Ok(status) => status,
                ::std::result::Result::Err(_) => {
                    if !out_num_raw.is_null() {
                        unsafe { *out_num_raw = 0 };
                    }
                    $crate::NxrtStatus::from_code_with_message(
                        $crate::NxrtStatusCode::InternalError,
                        "NxrtCreateEpFactories: panicked (fail-closed)",
                    )
                }
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbol_names_are_non_empty() {
        assert!(!NXRT_SYMBOL_NEGOTIATE.is_empty());
        assert!(!NXRT_SYMBOL_CREATE_EP_FACTORIES.is_empty());
    }

    #[test]
    fn custom_negotiate_override_through_validate() {
        // Proves the testing override + validate_negotiation path works
        // (this is what Pris's fixture will use via the macro).
        let over = NxrtNegotiateOverride::wrong_major(99);
        let req = NxrtNegotiateRequest::current();
        let mut resp = NxrtNegotiateResponse::zeroed();
        let status = unsafe { over.execute(&req, &mut resp) };
        assert!(status.is_ok());
        assert_eq!(resp.agreed_major, 99);
        let result = validate_negotiation(&NxrtVersionRange::current(), &resp);
        assert!(result.is_err());
    }

    #[test]
    fn custom_create_override_zero_factories() {
        let over = NxrtCreateFactoriesOverride::zero();
        let mut num: usize = 99;
        let status = unsafe { over.execute(std::ptr::null_mut(), 0, &mut num) };
        assert!(status.is_ok());
        assert_eq!(num, 0);
    }
}
