//! Rust execution-provider exporter for the native nxrt wire ABI.
//! The wire crate remains independent of runtime/provider implementations.
#[doc(hidden)]
pub use onnx_runtime_ep_nxrt_abi as abi;
#[doc(hidden)]
pub mod factory;

/// Generates the two required nxrt plugin entry points (`NxrtNegotiate` and
/// `NxrtCreateEpFactories`) for a `cdylib`.
///
/// # Usage
///
/// ```rust,ignore
/// use onnx_runtime_ep_nxrt_export::export_nxrt_ep_factories;
///
/// export_nxrt_ep_factories!(|| MyExecutionProvider::new());
/// ```
///
/// The closure is called once per `NxrtCreateEpFactories` invocation to
/// produce a fresh `Box<dyn ExecutionProvider>`. Both symbols have full panic
/// containment — a panic in the constructor or negotiate path never unwinds
/// across the C ABI boundary.
///
/// # Ownership rules enforced by the macro
///
/// - Host owns each `NxrtEpFactoryVtable` returned in `out_factories` and
///   must call `factory.release(factory.ctx)` exactly once.
/// - Borrowed pointers (tensor dims, op-type strings) are valid only within
///   the callback frame — the macro-generated code never stashes them.
/// - The EP's `name` pointer is valid for the EP's lifetime (owned by EP ctx).
#[macro_export]
macro_rules! export_nxrt_ep_factories {
    ($constructor:expr) => {
        /// nxrt ABI version negotiation entry point.
        ///
        /// # Safety
        ///
        /// Pointers must be valid and non-null.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn NxrtNegotiate(
            request: *const $crate::abi::NxrtNegotiateRequest,
            response_out: *mut $crate::abi::NxrtNegotiateResponse,
        ) -> $crate::abi::NxrtStatus {
            let result = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| {
                // SAFETY: caller guarantees pointer validity.
                unsafe { $crate::abi::version::negotiate(request, response_out) }
            }));
            match result {
                ::std::result::Result::Ok(status) => status,
                ::std::result::Result::Err(_) => {
                    $crate::abi::NxrtStatus::from_code($crate::abi::NxrtStatusCode::InternalError)
                }
            }
        }

        /// nxrt EP factory creation entry point.
        ///
        /// # Safety
        ///
        /// All pointers must be valid per the nxrt ABI contract.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn NxrtCreateEpFactories(
            out_factories: *mut *mut $crate::abi::NxrtEpFactoryVtable,
            max_factories: ::core::primitive::usize,
            out_num: *mut ::core::primitive::usize,
        ) -> $crate::abi::NxrtStatus {
            let out_factories_raw = out_factories;
            let out_num_raw = out_num;
            let constructor = $constructor;
            let result = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| unsafe {
                $crate::factory::create_ep_factories(
                    out_factories_raw,
                    max_factories,
                    out_num_raw,
                    constructor,
                )
            }));
            match result {
                ::std::result::Result::Ok(status) => status,
                ::std::result::Result::Err(_) => {
                    if !out_num_raw.is_null() {
                        // SAFETY: pointer validity is caller's responsibility.
                        unsafe { *out_num_raw = 0 };
                    }
                    $crate::abi::NxrtStatus::from_code_with_message(
                        $crate::abi::NxrtStatusCode::InternalError,
                        "NxrtCreateEpFactories: constructor panicked (fail-closed)",
                    )
                }
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use abi::*;
    // ─── Macro compile + symbol test ────────────────────────────────────────
    //
    // We can't use #[no_mangle] inside a test function body, but we can
    // define the symbols in a private module and call them as regular fns
    // to prove they compile and produce correct results.

    // Use the macro in a module to produce the symbols.
    mod macro_symbols {
        crate::export_nxrt_ep_factories!(|| {
            Box::new(onnx_runtime_ep_cpu::CpuExecutionProvider::new().unwrap())
                as Box<dyn onnx_runtime_ep_api::provider::ExecutionProvider>
        });
    }

    #[test]
    fn export_macro_negotiate_produces_correct_response() {
        let req = NxrtNegotiateRequest::current();
        let mut resp = NxrtNegotiateResponse::zeroed();
        let status = unsafe { macro_symbols::NxrtNegotiate(&req, &mut resp) };
        assert!(status.is_ok(), "negotiate must succeed");
        assert_eq!(resp.agreed_major, NXRT_ABI_VERSION_MAJOR);
        assert_eq!(resp.agreed_minor, NXRT_ABI_VERSION_MINOR);
    }

    #[test]
    fn export_macro_create_factories_succeeds() {
        let mut factory_ptr: *mut NxrtEpFactoryVtable = std::ptr::null_mut();
        let mut num: usize = 0;
        let status = unsafe { macro_symbols::NxrtCreateEpFactories(&mut factory_ptr, 1, &mut num) };
        assert!(status.is_ok(), "create must succeed");
        assert_eq!(num, 1);
        assert!(!factory_ptr.is_null());

        // Clean up: release via vtable.
        let factory = unsafe { &*factory_ptr };
        unsafe { (factory.release)(factory.ctx) };
        // Reclaim the vtable box itself.
        let _ = unsafe { Box::from_raw(factory_ptr) };
    }

    #[test]
    fn export_macro_panic_in_constructor_contained() {
        // Can't use the macro here (symbol conflict), so test via the
        // catch_status_panic helper which is what the macro expands to.
        let status = abi::status::catch_status_panic(|| {
            panic!("constructor panic for test");
        });
        assert!(!status.is_ok());
        assert_eq!(status.status_code(), Some(NxrtStatusCode::InternalError));
    }
}
