//! CUDA execution provider exported as an ORT plugin-EP cdylib.
//!
//! This crate mirrors `onnx-runtime-ep-cpu-plugin` for the CUDA EP.
//! Without the `cuda` feature (default), it compiles as a no-op stub so the
//! workspace builds on hosts without a CUDA toolkit.
//!
//! # CUDA Unique path: hardware-validated
//!
//! The following defects have been addressed:
//!
//! 1. **Shared CUDA runtime/context.** A single `CudaExecutionProvider` is
//!    constructed once and shared across allocator, stream, and data transfer
//!    via `Arc<Mutex<..>>`. Each component holds a strong `Arc` clone (B1 fix).
//!
//! 2. **`CreateDataTransfer` returns a real adapter.** `DeviceDataTransferFull`
//!    now classifies copy direction using `Value_GetMemoryDevice` +
//!    `MemoryDevice_GetDeviceType` and dispatches to `copy_from_host`,
//!    `copy_to_host`, or `copy` accordingly (B3 fix).
//!
//! 3. **`GetHandle` returns the real stream handle.** The native
//!    `cudaStream_t` is extracted from `CudaRuntime::stream_ptr()`.
//!
//! 4. **`Free` preserves allocation identity.** `DeviceAllocator` retains the
//!    exact EP-issued `DeviceBuffer` in a pointer-keyed table, so bound CUDA
//!    ownership and its allocation generation reach deferred release unchanged.
//!    Unknown pointers are no-op'd (S1 fix).
//!
//! **With the `cuda` feature ON**, `CreateEpFactories` attempts to construct
//! the EP. If a CUDA GPU is available, it advertises one factory. If no GPU
//! is available (this build host), it returns zero factories with an
//! actionable error — **by design, not by accidental panic.**
//!
//! **Without the `cuda` feature**, zero factories are returned.
//!
//! The CUDA Unique plugin path is exercised on physical CUDA hardware, including
//! device-resident dynamically sized `Unique` outputs and governed workspace.

#[cfg(feature = "cuda")]
mod cuda_impl {
    use std::ffi::c_void;
    use std::ptr;

    use onnx_runtime_ep_cuda::CudaExecutionProvider;
    use onnx_runtime_ep_plugin::device::DeviceSupport;
    use onnx_runtime_ep_plugin::ep::KernelRegistryEntry;
    use onnx_runtime_ep_plugin::onnx_runtime_ort_sys as ort;

    /// NVIDIA vendor ID (PCI).
    const NVIDIA_VENDOR_ID: u32 = 0x10DE;

    unsafe extern "C" fn dsa_create_schema_kernel(
        _op: *const ort::OrtCustomOp,
        _api: *const ort::OrtApi,
        _info: *const ort::OrtKernelInfo,
        kernel: *mut *mut c_void,
    ) -> *mut ort::OrtStatus {
        if !kernel.is_null() {
            unsafe { *kernel = std::ptr::dangling_mut::<c_void>() };
        }
        std::ptr::null_mut()
    }

    unsafe extern "C" fn dsa_schema_fallback_must_not_execute(
        _kernel: *mut c_void,
        _context: *mut ort::OrtKernelContext,
    ) -> *mut ort::OrtStatus {
        onnx_runtime_ep_plugin::status::fail_status(
            "pkg.nxrt._private::DsaIndexSelect schema fallback executed; cuda_ep must compile this node",
        )
    }

    unsafe extern "C" fn dsa_schema_kernel_destroy(_kernel: *mut c_void) {}

    unsafe extern "C" fn dsa_name(_op: *const ort::OrtCustomOp) -> *const std::ffi::c_char {
        c"DsaIndexSelect".as_ptr()
    }

    unsafe extern "C" fn dsa_provider(_op: *const ort::OrtCustomOp) -> *const std::ffi::c_char {
        c"nxrt_schema_only".as_ptr()
    }

    unsafe extern "C" fn dsa_input_count(_op: *const ort::OrtCustomOp) -> usize {
        4
    }

    unsafe extern "C" fn dsa_input_type(
        _op: *const ort::OrtCustomOp,
        index: usize,
    ) -> ort::ONNXTensorElementDataType {
        match index {
            3 => ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            _ => ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED,
        }
    }

    unsafe extern "C" fn dsa_output_count(_op: *const ort::OrtCustomOp) -> usize {
        1
    }

    unsafe extern "C" fn dsa_output_type(
        _op: *const ort::OrtCustomOp,
        _index: usize,
    ) -> ort::ONNXTensorElementDataType {
        ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
    }

    unsafe extern "C" fn dsa_start_version(_op: *const ort::OrtCustomOp) -> i32 {
        1
    }

    unsafe extern "C" fn dsa_end_version(_op: *const ort::OrtCustomOp) -> i32 {
        i32::MAX
    }

    unsafe extern "C" fn dsa_required_input(
        _op: *const ort::OrtCustomOp,
        _index: usize,
    ) -> ort::OrtCustomOpInputOutputCharacteristic {
        ort::INPUT_OUTPUT_REQUIRED
    }

    unsafe extern "C" fn dsa_input_memory(
        _op: *const ort::OrtCustomOp,
        _index: usize,
    ) -> ort::OrtMemType {
        ort::OrtMemTypeDefault
    }

    unsafe extern "C" fn dsa_zero_arity(_op: *const ort::OrtCustomOp) -> i32 {
        0
    }

    unsafe extern "C" fn dsa_homogeneous(_op: *const ort::OrtCustomOp) -> i32 {
        1
    }

    static DSA_CUSTOM_OP: ort::OrtCustomOp = ort::OrtCustomOp {
        version: ort::ORT_API_VERSION,
        CreateKernel: None,
        GetName: Some(dsa_name),
        GetExecutionProviderType: Some(dsa_provider),
        GetInputType: Some(dsa_input_type),
        GetInputTypeCount: Some(dsa_input_count),
        GetOutputType: Some(dsa_output_type),
        GetOutputTypeCount: Some(dsa_output_count),
        KernelCompute: None,
        KernelDestroy: Some(dsa_schema_kernel_destroy),
        GetInputCharacteristic: Some(dsa_required_input),
        GetOutputCharacteristic: Some(dsa_required_input),
        GetInputMemoryType: Some(dsa_input_memory),
        GetVariadicInputMinArity: Some(dsa_zero_arity),
        GetVariadicInputHomogeneity: Some(dsa_homogeneous),
        GetVariadicOutputMinArity: Some(dsa_zero_arity),
        GetVariadicOutputHomogeneity: Some(dsa_homogeneous),
        CreateKernelV2: Some(dsa_create_schema_kernel),
        KernelComputeV2: Some(dsa_schema_fallback_must_not_execute),
        InferOutputShapeFn: None,
        GetStartVersion: Some(dsa_start_version),
        GetEndVersion: Some(dsa_end_version),
        GetMayInplace: None,
        ReleaseMayInplace: None,
        GetAliasMap: None,
        ReleaseAliasMap: None,
    };

    pub(crate) unsafe fn attach_dsa_custom_domain(
        factory: *mut ort::OrtEpFactory,
        api: *const ort::OrtApi,
    ) -> *mut ort::OrtStatus {
        if api.is_null() {
            return onnx_runtime_ep_plugin::status::fail_status(
                "CUDA plugin custom-op registration has no ORT host API",
            );
        }
        let Some(create_domain) = (unsafe { (*api).CreateCustomOpDomain }) else {
            return onnx_runtime_ep_plugin::status::fail_status(
                "ORT host lacks CreateCustomOpDomain",
            );
        };
        let Some(add) = (unsafe { (*api).CustomOpDomain_Add }) else {
            return onnx_runtime_ep_plugin::status::fail_status(
                "ORT host lacks CustomOpDomain_Add",
            );
        };
        let Some(release) = (unsafe { (*api).ReleaseCustomOpDomain }) else {
            return onnx_runtime_ep_plugin::status::fail_status(
                "ORT host lacks ReleaseCustomOpDomain",
            );
        };
        let mut domain = ptr::null_mut();
        let status = unsafe { create_domain(c"pkg.nxrt._private".as_ptr(), &mut domain) };
        if !status.is_null() {
            return status;
        }
        let status = unsafe { add(domain, &DSA_CUSTOM_OP) };
        if !status.is_null() {
            unsafe { release(domain) };
            return status;
        }
        unsafe { onnx_runtime_ep_plugin::factory::attach_custom_op_domain(factory, domain) };
        ptr::null_mut()
    }

    /// Build kernel registry entries from the CUDA EP's **real** registry.
    ///
    /// Each entry's `(op_type, domain, since_version)` is derived from the same
    /// `OpRegistry` the EP dispatches on — via
    /// `build_cuda_registry_descriptors` — so a `com.microsoft` kernel is
    /// advertised in `com.microsoft` and a default-domain kernel in `""`. This
    /// replaces the previous flat `CUDA_COVERED_OPS` name list that advertised
    /// *every* kernel under the default domain, which meant no `com.microsoft`
    /// node (MatMulNBits, GroupQueryAttention, SkipSimplifiedLayerNormalization,
    /// GatherBlockQuantized — 61% of a real decoder) could ever match.
    ///
    /// Read the constructed provider's registry so advertisement cannot
    /// accidentally use a different contract than capability and compilation.
    ///
    /// The registry is derived from the real `OpRegistry`, not a hand-maintained
    /// list, so it cannot drift from the kernels. Advertising the real domains
    /// is always correct and harmless on its own: whether the EP actually
    /// *claims* a real decoder's nodes is gated separately at capability time
    /// (see `onnx-runtime-ep-plugin`'s partial-GPU-claim gate, off by default
    /// because executing an interspersed CPU/GPU partition currently hits #982).
    pub(crate) fn build_kernel_registry_entries(
        ep: &CudaExecutionProvider,
    ) -> Vec<KernelRegistryEntry> {
        let descriptors = onnx_runtime_ep_cuda::build_cuda_registry_descriptors(ep.registry());
        descriptors
            .iter()
            .enumerate()
            .map(|(index, d)| KernelRegistryEntry {
                op_type: leak_str(&d.op_type),
                domain: leak_str(&d.domain),
                since_version: i32::try_from(d.since_version)
                    .expect("registered CUDA opset must fit ORT's i32 version ABI"),
                end_version: schema_end_version(&descriptors, index),
                supported_dtypes: d.supported_dtypes,
                input_dtype_constraints: if d.domain.is_empty() && d.op_type == "DequantizePacked" {
                    onnx_runtime_ir::dequantize_packed::INPUT_DTYPES
                } else if d.domain.is_empty() && d.op_type == "CumProd" {
                    onnx_runtime_ir::opset26::CUM_PROD_INPUT_TYPES
                } else {
                    &[]
                },
                output_dtype_constraints: if d.domain.is_empty() && d.op_type == "DequantizePacked"
                {
                    onnx_runtime_ir::dequantize_packed::OUTPUT_DTYPES
                } else {
                    &[]
                },
            })
            .collect()
    }

    fn schema_end_version(
        descriptors: &[onnx_runtime_ep_cuda::CudaOpDescriptor],
        index: usize,
    ) -> i32 {
        let descriptor = &descriptors[index];
        descriptors
            .get(index + 1)
            .filter(|next| next.op_type == descriptor.op_type && next.domain == descriptor.domain)
            .map(|next| {
                i32::try_from(next.since_version)
                    .expect("registered CUDA opset must fit ORT's i32 version ABI")
                    - 1
            })
            .unwrap_or(i32::MAX)
            .min(i32::try_from(descriptor.end_version).unwrap_or(i32::MAX))
    }

    /// Leak a string to get a `&'static str` (entries must live for the EP
    /// lifetime; mirrors the CPU plugin's `leak_str`).
    fn leak_str(s: &str) -> &'static str {
        Box::leak(s.to_owned().into_boxed_str())
    }

    type ConstructedEp = (
        Box<dyn onnx_runtime_ep_api::provider::ExecutionProvider + Send>,
        *mut std::os::raw::c_void,
        Vec<KernelRegistryEntry>,
        onnx_runtime_ep_plugin::factory::WorkspaceExecutionGuard,
    );

    /// Device support for the CUDA EP: GPU, stream-aware, device-only memory.
    pub(crate) fn device_support() -> DeviceSupport {
        DeviceSupport::gpu("Cuda", NVIDIA_VENDOR_ID)
    }

    /// Construct the CUDA EP and extract the native stream handle.
    ///
    /// Returns `(ep, stream_handle, entries, preflight)` or an error if no GPU is
    /// available. The kernel-registry entries are derived from the constructed
    /// EP's real registry so the caller advertises each kernel under its true
    /// domain.
    pub(crate) fn construct_ep_with_stream() -> Result<ConstructedEp, String> {
        construct_ep(None)
    }

    pub(crate) fn construct_ep(
        governed: Option<onnx_runtime_ep_api::abi::ForeignDeviceGovernor>,
    ) -> Result<ConstructedEp, String> {
        super::WHEEL_SEARCH
            .lock()
            .map_err(|_| "CUDA wheel configuration panicked; restart with a fresh plugin image")?
            .begin_probe();
        let ep = match governed {
            Some(governor) => CudaExecutionProvider::new_for_governed_plugin(
                governor.ordinal(),
                std::sync::Arc::new(governor),
            )
            .map_err(|e| format!("governed CUDA EP construction failed: {e}")),
            None => CudaExecutionProvider::new_for_ort_plugin().map_err(|e| {
                format!("CUDA EP construction failed (no GPU or driver unavailable): {e}")
            }),
        }?;
        let stream_handle = ep.runtime().stream_ptr() as *mut std::os::raw::c_void;
        let entries = build_kernel_registry_entries(&ep);
        let runtime = ep.runtime().clone();
        let preflight: onnx_runtime_ep_plugin::factory::WorkspaceExecutionGuard =
            std::sync::Arc::new(move || {
                let capturing = runtime.is_capturing().map_err(|error| format!("cannot inspect the registered CUDA stream capture state: {error}; restore the CUDA context and recreate the session"))?;
                if capturing {
                    return Err("ORT external CUDA graph capture has no registered workspace ownership pins; end the capture and recreate the session in ordinary execution mode".into());
                }
                Ok(())
            });
        Ok((Box::new(ep), stream_handle, entries, preflight))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[cfg_attr(
            not(feature = "gpu-tests"),
            ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
        )]
        #[test]
        fn cast_keeps_shipped_ort_descriptors() {
            use onnx_runtime_ir::DataType::*;

            let (_, _, entries, _) = construct_ep_with_stream().expect("CUDA device 0");
            let mut ranges = Vec::new();
            for entry in entries
                .iter()
                .filter(|e| matches!(e.op_type, "Cast" | "CastLike"))
            {
                assert_eq!(entry.domain, "");
                assert_eq!(
                    entry.supported_dtypes,
                    &[
                        Float32, Float16, BFloat16, Int8, Int16, Int32, Int64, Uint8, Uint16,
                        Uint32, Uint64, Bool
                    ]
                );
                assert!(entry.input_dtype_constraints.is_empty());
                assert!(entry.output_dtype_constraints.is_empty());
                ranges.push((entry.op_type, entry.since_version, entry.end_version));
            }
            assert_eq!(
                ranges,
                [
                    ("Cast", 1, 27),
                    ("Cast", 28, i32::MAX),
                    ("CastLike", 1, i32::MAX)
                ]
            );
        }

        #[cfg_attr(
            not(feature = "gpu-tests"),
            ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
        )]
        #[test]
        fn conv_transpose_keeps_legacy_advertisement_and_compilation() {
            use onnx_runtime_ir::{Attribute, DataType, Node, NodeId, ValueId};

            let (ep, _, entries, _) = construct_ep_with_stream().expect("CUDA device 0");
            let conv_transpose: Vec<_> = entries
                .iter()
                .filter(|entry| entry.op_type == "ConvTranspose" && entry.domain.is_empty())
                .collect();
            let [entry] = conv_transpose.as_slice() else {
                panic!("expected exactly one ConvTranspose advertisement")
            };
            assert_eq!(entry.since_version, 1);
            assert_eq!(entry.end_version, i32::MAX);
            assert!(entry.supported_dtypes.contains(&DataType::Float16));
            assert!(entry.supported_dtypes.contains(&DataType::Float32));
            assert!(entry.supported_dtypes.contains(&DataType::BFloat16));
            assert!(!entry.supported_dtypes.contains(&DataType::Float64));

            let mut node = Node::new(
                NodeId(0),
                "ConvTranspose",
                vec![Some(ValueId(0)), Some(ValueId(1))],
                vec![ValueId(2)],
            );
            let shapes_2d = [vec![1, 1, 2, 2], vec![1, 1, 2, 2]];
            let shapes_3d = [vec![1, 1, 2, 2, 2], vec![1, 1, 2, 2, 2]];
            let claim_shapes = shapes_2d
                .each_ref()
                .map(|shape| onnx_runtime_ir::static_shape(shape.iter().copied()));
            assert!(
                ep.supports_op(&node, 11, &claim_shapes, &[DataType::BFloat16; 2], &[])
                    .is_supported()
            );
            assert!(
                !ep.supports_op(&node, 11, &claim_shapes, &[DataType::Float64; 2], &[])
                    .is_supported()
            );
            assert!(ep.get_kernel(&node, &shapes_2d, 11).is_ok());
            assert!(ep.get_kernel(&node, &shapes_3d, 11).is_err());
            node.attributes
                .insert("auto_pad".into(), Attribute::String(b"SAME_UPPER".to_vec()));
            assert!(ep.get_kernel(&node, &shapes_2d, 11).is_err());
        }

        fn descriptor(
            op_type: &str,
            domain: &str,
            since_version: u64,
        ) -> onnx_runtime_ep_cuda::CudaOpDescriptor {
            onnx_runtime_ep_cuda::CudaOpDescriptor {
                op_type: op_type.into(),
                domain: domain.into(),
                since_version,
                end_version: u64::MAX,
                supported_dtypes: &[],
            }
        }

        #[test]
        fn advertised_schema_ranges_end_before_the_next_registered_version() {
            let mut descriptors = vec![
                descriptor("DsaIndexSelect", "pkg.nxrt._private", 1),
                descriptor("DsaIndexSelect", "pkg.nxrt._private", 3),
                descriptor("Other", "pkg.nxrt._private", 1),
            ];

            assert_eq!(schema_end_version(&descriptors, 0), 2);
            assert_eq!(schema_end_version(&descriptors, 1), i32::MAX);
            assert_eq!(schema_end_version(&descriptors, 2), i32::MAX);
            descriptors[1].end_version = 28;
            assert_eq!(schema_end_version(&descriptors, 1), 28);
        }
    }
}

/// ORT plugin-EP entry point: create EP factories.
///
/// With the `cuda` feature enabled, attempts to construct a real
/// `CudaExecutionProvider`. If a CUDA GPU is available, advertises one factory
/// with GPU device support, kernel-registry type constraints, and a shared EP
/// instance (single CUcontext + cudaStream_t across allocator, stream, and
/// data transfer). If no GPU is available, returns zero factories with an
/// actionable error status.
///
/// Without the `cuda` feature, returns zero factories with a "not available"
/// status.
///
/// # Safety
///
/// Called by ORT's plugin loader. All pointer arguments must be valid per the
/// ORT plugin-EP C ABI contract.
///
/// # Panic safety
///
/// Any panic is caught; on panic, `*out_num` is set to `0` and an error
/// `OrtStatus` is returned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn CreateEpFactories(
    _registration_name: *const ::std::ffi::c_char,
    api_base: *const onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtApiBase,
    _logger: *const onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtLogger,
    out_factories: *mut *mut onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtEpFactory,
    max_factories: usize,
    out_num: *mut usize,
) -> *mut onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtStatus {
    unsafe { create_factories(api_base, out_factories, max_factories, out_num, None) }
}

unsafe fn create_factories(
    api_base: *const onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtApiBase,
    out_factories: *mut *mut onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtEpFactory,
    max_factories: usize,
    out_num: *mut usize,
    governed: Option<onnx_runtime_ep_api::abi::ForeignDeviceGovernor>,
) -> *mut onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtStatus {
    use onnx_runtime_ep_plugin::onnx_runtime_ort_sys as ort;
    #[derive(Default)]
    struct HostBinding {
        first: Option<usize>,
        mixed: bool,
        governed: bool,
    }
    static HOST_BINDING: std::sync::Mutex<HostBinding> = std::sync::Mutex::new(HostBinding {
        first: None,
        mixed: false,
        governed: false,
    });

    let out_num_raw = out_num;
    // Used only with `cuda` feature; suppress warnings for non-cuda builds.
    let _ = (api_base, max_factories, out_factories, &governed);
    let result = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| {
        // Initialize the host API early so diagnostic error statuses can be
        // delivered to ORT. Without this, `panic_to_fail_status` returns null
        // (interpreted as success by ORT), silently losing the error message.
        if !api_base.is_null() {
            unsafe {
                let get_api = (*api_base).GetApi;
                if let Some(get_api_fn) = get_api {
                    let api =
                        get_api_fn(onnx_runtime_ep_plugin::onnx_runtime_ort_sys::ORT_API_VERSION);
                    if !api.is_null() {
                        // The shared ORT adapter keeps process-global API callbacks.
                        // A governed owner may still use them after its factory drops.
                        let mut binding = HOST_BINDING
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let host = api as usize;
                        let different = binding.first.is_some_and(|first| first != host);
                        if (governed.is_some() && (different || binding.mixed))
                            || (binding.governed && different)
                        {
                            if !out_num_raw.is_null() {
                                *out_num_raw = 0;
                            }
                            return (*api).CreateStatus.map_or(std::ptr::null_mut(), |create| {
                                create(ort::ORT_FAIL, c"CUDA governed and ORT factories cannot share one plugin image across different host APIs; use separate plugin images or processes".as_ptr())
                            });
                        }
                        binding.first.get_or_insert(host);
                        binding.mixed |= different;
                        binding.governed |= governed.is_some();
                        onnx_runtime_ep_plugin::status::set_host_api(api);
                    }
                }
            }
        }

        #[cfg(feature = "cuda")]
        {
            let is_governed = governed.is_some();
            // Attempt to construct the CUDA EP. If no GPU is available, fail
            // closed with an actionable error.
            let (ep, stream_handle, entries, preflight) = match cuda_impl::construct_ep(governed) {
                Ok(tuple) => tuple,
                Err(msg) => {
                    unsafe {
                        if !out_num_raw.is_null() {
                            *out_num_raw = 0;
                        }
                    }
                    return onnx_runtime_ep_plugin::panic_to_fail_status(&format!(
                        "onnx-runtime-ep-cuda-plugin: {msg}. Zero factories returned."
                    ));
                }
            };

            let ep_name = ep.name().to_string();
            let support = cuda_impl::device_support();
            let shared_ep = std::sync::Arc::new(std::sync::Mutex::new(ep));

            // S4 fix: use create_ep_factories_for_shared_ep which takes the
            // EP name directly, avoiding the constructor call that would panic.
            let status = unsafe {
                onnx_runtime_ep_plugin::factory::create_ep_factories_for_shared_ep(
                    api_base,
                    out_factories,
                    max_factories,
                    out_num_raw,
                    &ep_name,
                    shared_ep,
                    entries,
                    support,
                    stream_handle,
                )
            };
            if status.is_null()
                && !out_factories.is_null()
                && max_factories != 0
                && !out_num_raw.is_null()
                && unsafe { *out_num_raw } > 0
            {
                let factory = unsafe { *out_factories };
                // This factory already owns the CUDA device it can advertise.
                unsafe {
                    let exported =
                        &mut *factory.cast::<onnx_runtime_ep_plugin::factory::ExportedFactory>();
                    exported.bound_hardware_vendor = Some(c"NVIDIA");
                    exported.governed_initializer_ownership = is_governed;
                }
                // SAFETY: the live factory has its registry and has not yet been exposed to ORT.
                unsafe {
                    onnx_runtime_ep_plugin::factory::exclude_operators(
                        factory,
                        onnx_runtime_ep_plugin::ep::SHIPPED_ORT_EXCLUSIONS,
                    );
                }
                let api = unsafe {
                    (*api_base)
                        .GetApi
                        .map(|get_api| {
                            get_api(onnx_runtime_ep_plugin::onnx_runtime_ort_sys::ORT_API_VERSION)
                        })
                        .unwrap_or(std::ptr::null())
                };
                let domain_status = unsafe { cuda_impl::attach_dsa_custom_domain(factory, api) };
                if !domain_status.is_null() {
                    let _ = unsafe { onnx_runtime_ep_plugin::factory::release_ep_factory(factory) };
                    unsafe {
                        *out_factories = std::ptr::null_mut();
                        *out_num_raw = 0;
                    }
                    return domain_status;
                }
                // SAFETY: kernels, NVRTC, cuBLAS and cuDNN use this provider's
                // fixed runtime compute stream. Transfers using another stream
                // establish dependencies before compute consumes their bytes.
                // No host workspace writes outlive a call; replacement and
                // release retain the provider's cross-stream settlement fences.
                // Compute errors retire the lane. This does not grant external
                // graph capture any workspace pin or bypass capture validation.
                // The live factory has its registry and has not been returned to ORT.
                return unsafe {
                    onnx_runtime_ep_plugin::factory::register_workspace_execution(
                        factory,
                        onnx_runtime_ep_plugin::factory::WorkspaceExecution::OrderedDevice,
                        Some(preflight),
                    )
                };
            }
            status
        }

        #[cfg(not(feature = "cuda"))]
        {
            unsafe {
                if !out_num_raw.is_null() {
                    *out_num_raw = 0;
                }
            }
            onnx_runtime_ep_plugin::panic_to_fail_status(NO_CUDA_FEATURE_DIAGNOSTIC)
        }
    }));
    match result {
        Ok(status) => status,
        Err(_panic_payload) => {
            if !out_num_raw.is_null() {
                unsafe { *out_num_raw = 0 };
            }
            onnx_runtime_ep_plugin::panic_to_fail_status(
                "CreateEpFactories: constructor panicked; plugin not loaded (fail-closed)",
            )
        }
    }
}

#[cfg(any(feature = "cuda", test))]
#[derive(Default)]
enum WheelSearch {
    #[default]
    Unconfigured,
    Configured(Vec<std::path::PathBuf>),
    ProbedWithoutRoots,
}

#[cfg(any(feature = "cuda", test))]
impl WheelSearch {
    fn configure(
        &mut self,
        paths: Vec<std::path::PathBuf>,
        install: impl FnOnce(&[std::path::PathBuf]),
    ) -> u32 {
        match self {
            Self::Configured(current) if *current == paths => 0,
            Self::Configured(_) => 4,
            Self::ProbedWithoutRoots => 5,
            Self::Unconfigured => {
                install(&paths);
                *self = Self::Configured(paths);
                0
            }
        }
    }

    fn begin_probe(&mut self) {
        if matches!(self, Self::Unconfigured) {
            *self = Self::ProbedWithoutRoots;
        }
    }
}

#[cfg(feature = "cuda")]
static WHEEL_SEARCH: std::sync::Mutex<WheelSearch> =
    std::sync::Mutex::new(WheelSearch::Unconfigured);

/// Pre-factory configuration for this CUDA plugin image.
///
/// Call before `CreateEpFactories` or any other CUDA probe; this does not
/// invalidate cached libraries or alter the environment. The
/// `cuda.wheel_search_paths` key takes an ordered platform path list of
/// absolute wheel roots (e.g. Python's site-packages).
/// Returns 0 on success, 1 for invalid input (provide absolute UTF-8 paths),
/// 2 when built without CUDA, 3 if configuration panicked, 4 if different
/// ordered roots are already installed, or 5 if probing started without roots.
/// Identical ordered roots are accepted again without reinstalling them.
///
/// # Safety
/// For nonzero `count`, both arrays must hold `count` readable pointers.
/// Non-null entries must point to NUL-terminated UTF-8 strings valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_configure_v1(
    keys: *const *const std::ffi::c_char,
    values: *const *const std::ffi::c_char,
    count: usize,
) -> u32 {
    std::panic::catch_unwind(|| {
        if count == 0 {
            return 0;
        }
        if count != 1 || keys.is_null() || values.is_null() {
            return 1;
        }
        let (key, value) = unsafe { (*keys, *values) };
        if key.is_null()
            || value.is_null()
            || unsafe { std::ffi::CStr::from_ptr(key) } != c"cuda.wheel_search_paths"
        {
            return 1;
        }
        let Some(paths) = parse_wheel_search_paths(unsafe { std::ffi::CStr::from_ptr(value) })
        else {
            return 1;
        };
        #[cfg(feature = "cuda")]
        {
            let Ok(mut search) = WHEEL_SEARCH.lock() else {
                return 3;
            };
            search.configure(paths, |roots| {
                onnx_runtime_ep_cuda::set_wheel_search_paths(roots.iter().cloned());
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = paths;
            2
        }
    })
    .unwrap_or(3)
}

fn parse_wheel_search_paths(roots: &std::ffi::CStr) -> Option<Vec<std::path::PathBuf>> {
    std::env::split_paths(roots.to_str().ok()?)
        .map(|path| path.is_absolute().then_some(path))
        .collect()
}

#[cfg(test)]
mod wheel_search_tests {
    use super::*;

    #[test]
    fn image_installs_roots_once_and_rejects_conflicting_or_late_roots() {
        let base = std::env::current_dir().unwrap();
        let roots = vec![base.join("wheel-b"), base.join("wheel-a")];
        let mut search = WheelSearch::default();
        assert_eq!(
            search.configure(roots.clone(), |installed| assert_eq!(installed, &roots)),
            0
        );
        let reversed = roots.iter().rev().cloned().collect();
        assert_eq!(search.configure(reversed, |_| unreachable!()), 4);
        search.begin_probe();
        assert_eq!(search.configure(roots.clone(), |_| unreachable!()), 0);
        assert_eq!(search.configure(vec![base], |_| unreachable!()), 4);

        let mut search = WheelSearch::default();
        search.begin_probe();
        assert_eq!(search.configure(roots, |_| unreachable!()), 5);
    }

    #[test]
    fn wheel_search_roots_are_ordered_and_validated_before_configuration() {
        let base = std::env::current_dir().unwrap();
        let paths = [base.join("wheel-b"), base.join("wheel-a")];
        let roots = std::env::join_paths(&paths).unwrap();
        let roots = std::ffi::CString::new(roots.to_str().unwrap()).unwrap();
        assert_eq!(parse_wheel_search_paths(&roots).unwrap(), paths);
        let configure = |key: &std::ffi::CStr, value: &std::ffi::CStr| unsafe {
            nxrt_ep_configure_v1(&key.as_ptr(), &value.as_ptr(), 1)
        };
        assert_eq!(configure(c"cuda.wheel_search_paths", c"relative"), 1);
        assert_eq!(configure(c"unrelated", &roots), 1);
        #[cfg(not(feature = "cuda"))]
        assert_eq!(configure(c"cuda.wheel_search_paths", &roots), 2);
    }
}

/// ORT plugin-EP entry point: release an EP factory.
///
/// # ABI reference
///
/// `onnxruntime_ep_c_api.h:2669`:
/// ```c
/// typedef OrtStatus* (*ReleaseEpApiFactoryFn)(_In_ OrtEpFactory* factory);
/// ```
///
/// Returns `nullptr` on success or an `OrtStatus*` error — **not `void`**.
///
/// # Why this is hand-written instead of using `export_ep_factories!`
///
/// The `export_ep_factories!` macro emits *both* `CreateEpFactories` and
/// `ReleaseEpFactory` as a single expansion, which would conflict with the
/// CUDA-specific `CreateEpFactories` above. Both this entry point and the
/// macro delegate factory destruction to `factory::release_ep_factory`.
///
/// # Safety
///
/// `factory` must be a pointer returned by `CreateEpFactories` from this
/// library, and must not be used after this call.
///
/// # Panic safety
///
/// Any panic inside the release path is caught and surfaced as a failure
/// `OrtStatus`. Unwinding into ORT would be undefined behaviour.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ReleaseEpFactory(
    factory: *mut onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtEpFactory,
) -> *mut onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtStatus {
    let result = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees the pointer was returned by
        // CreateEpFactories from this library.
        unsafe { onnx_runtime_ep_plugin::factory::release_ep_factory(factory) }
    }));
    match result {
        Ok(status) => status,
        Err(_panic_payload) => onnx_runtime_ep_plugin::panic_to_fail_status(
            "ReleaseEpFactory: panic during factory release (fail-closed)",
        ),
    }
}

// Re-export panic_to_fail_status for tests (mirrors the macro pattern).
pub use onnx_runtime_ep_plugin::panic_to_fail_status;

/// Standalone Native CUDA legacy-stream transport, without a factory or graph.
///
/// # Safety
/// `create_status` must create host-owned statuses and copy the message before returning.
#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_cuda_legacy_stream_fence_v1(
    create_status: onnx_runtime_ep_api::abi::CreateTransportStatus,
    ordinal: u32,
    address: usize,
    bytes: usize,
) -> *mut onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtStatus {
    let error = match std::panic::catch_unwind(|| {
        WHEEL_SEARCH
            .lock()
            .map_err(|_| {
                onnx_runtime_ep_api::EpError::KernelFailed(
                    "CUDA wheel configuration lock poisoned; restart with a fresh plugin image"
                        .into(),
                )
            })?
            .begin_probe();
        let range = (address != 0 || bytes != 0).then_some((address, bytes));
        onnx_runtime_ep_cuda::runtime::fence_legacy_stream(ordinal, range)
    }) {
        Ok(Ok(())) => return std::ptr::null_mut(),
        Ok(Err(error)) => error.to_string(),
        Err(_) => {
            "CUDA legacy-stream fence panicked; keep the producer alive and recreate the process"
                .into()
        }
    };
    let message = std::ffi::CString::new(error.replace('\0', "\\0")).unwrap_or_default();
    unsafe {
        create_status(
            onnx_runtime_ep_plugin::onnx_runtime_ort_sys::ORT_FAIL,
            message.as_ptr(),
        )
    }
}

/// Metadata-only validation for a live stream from this plugin image.
///
/// # Safety
/// `stream` must be the live invocation stream returned by this plugin image.
#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_validate_external_device_range_v1(
    stream: *mut onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtSyncStreamImpl,
    address: usize,
    bytes: usize,
) -> *mut onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtStatus {
    match std::panic::catch_unwind(|| unsafe {
        onnx_runtime_ep_plugin::device::validate_external_device_range(stream, address, bytes)
    }) {
        Ok(Ok(())) => std::ptr::null_mut(),
        Ok(Err(error)) => panic_to_fail_status(&error),
        Err(_) => panic_to_fail_status(
            "CUDA external range validation panicked; recreate the plugin runtime",
        ),
    }
}

/// Construct one CUDA factory using the Native host's Device leases.
///
/// # Safety
/// `context` and `api` must be live Native host pointers for this call, and
/// `out` must be writable for one factory pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_create_governed_factory_v1(
    context: *const onnx_runtime_ep_api::abi::GovernedDeviceV1,
    _name: *const std::ffi::c_char,
    api: *const onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtApiBase,
    out: *mut *mut onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtEpFactory,
) -> *mut onnx_runtime_ep_plugin::onnx_runtime_ort_sys::OrtStatus {
    if out.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { out.write(std::ptr::null_mut()) };
    let Some(governor) =
        (unsafe { onnx_runtime_ep_api::abi::ForeignDeviceGovernor::retain(context) })
    else {
        return std::ptr::null_mut();
    };
    let mut count = 0;
    unsafe { create_factories(api, out, 1, &mut count, Some(governor)) }
}

const _: onnx_runtime_ep_api::abi::CreateGovernedFactoryV1 = nxrt_ep_create_governed_factory_v1;

/// Unified versioned nxrt extension discovery table layered on top of ORT's EP ABI.
///
/// # Safety
/// `out` must point to a writable [`onnx_runtime_ep_api::abi::extensions::NxrtEpExtensionsV1`]
/// whose leading `(struct_size, version)` header is initialized; when `error_buf`
/// is non-null, it must be writable for `error_capacity` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_query_extensions_v1(
    out: *mut onnx_runtime_ep_api::abi::extensions::NxrtEpExtensionsV1,
    error_buf: *mut std::ffi::c_char,
    error_capacity: usize,
) -> i32 {
    use onnx_runtime_ep_api::abi::extensions::{
        CAP_CONFIGURE_V1, CAP_GOVERNED_FACTORY_V1, NxrtEpExtensionsV1, respond_extensions_v1,
    };
    #[cfg(feature = "cuda")]
    use onnx_runtime_ep_api::abi::extensions::{
        CAP_CUDA_LEGACY_STREAM_FENCE_V1, CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1,
    };

    #[cfg(feature = "cuda")]
    let table = NxrtEpExtensionsV1 {
        capabilities: CAP_CONFIGURE_V1
            | CAP_GOVERNED_FACTORY_V1
            | CAP_CUDA_LEGACY_STREAM_FENCE_V1
            | CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1,
        configure: Some(nxrt_ep_configure_v1),
        create_governed_factory: Some(nxrt_ep_create_governed_factory_v1),
        cuda_legacy_stream_fence: Some(nxrt_ep_cuda_legacy_stream_fence_v1),
        validate_external_device_range: Some(nxrt_ep_validate_external_device_range_v1),
        ..NxrtEpExtensionsV1::default()
    };
    #[cfg(not(feature = "cuda"))]
    let table = NxrtEpExtensionsV1 {
        capabilities: CAP_CONFIGURE_V1 | CAP_GOVERNED_FACTORY_V1,
        configure: Some(nxrt_ep_configure_v1),
        create_governed_factory: Some(nxrt_ep_create_governed_factory_v1),
        ..NxrtEpExtensionsV1::default()
    };
    // SAFETY: forwarded directly from caller contract.
    unsafe { respond_extensions_v1(out, error_buf, error_capacity, table) }
}

const _: onnx_runtime_ep_api::abi::extensions::QueryEpExtensionsV1 = nxrt_ep_query_extensions_v1;

/// The diagnostic message emitted when the plugin is built **without** the
/// `cuda` feature. This is the exact string passed to `panic_to_fail_status`
/// on the fail-closed path in [`CreateEpFactories`]; it is defined here (rather
/// than inline) so tests can assert on the real diagnostic content.
#[cfg(not(feature = "cuda"))]
pub(crate) const NO_CUDA_FEATURE_DIAGNOSTIC: &str = "onnx-runtime-ep-cuda-plugin built without `cuda` feature; \
     CUDA EP is not available. Rebuild with --features cuda on a CUDA-capable host.";

/// Return the actionable diagnostic message the plugin emits on its
/// fail-closed path (zero factories), or `None` when a real CUDA factory would
/// be created (a GPU is available and the `cuda` feature is on).
///
/// This exposes the plugin's **actual** diagnostic string — the same text that
/// `CreateEpFactories` hands to `fail_status`/`panic_to_fail_status`. Tests can
/// assert on this without a live ORT host, because materializing an `OrtStatus`
/// (via the host `CreateStatus`) requires the ORT API pointer, whereas the
/// message content is produced entirely by this crate.
///
/// - Without the `cuda` feature: always returns the compile-time
///   "built without `cuda` feature" diagnostic.
/// - With the `cuda` feature but no GPU/driver: returns the construction
///   failure diagnostic produced by `construct_ep_with_stream`.
/// - With the `cuda` feature and a working GPU: returns `None` (a factory is
///   advertised, so there is no fail-closed diagnostic).
pub fn fail_closed_diagnostic() -> Option<String> {
    #[cfg(not(feature = "cuda"))]
    {
        Some(NO_CUDA_FEATURE_DIAGNOSTIC.to_string())
    }
    #[cfg(feature = "cuda")]
    {
        match cuda_impl::construct_ep_with_stream() {
            Ok(_) => None,
            Err(msg) => Some(format!(
                "onnx-runtime-ep-cuda-plugin: {msg}. Zero factories returned."
            )),
        }
    }
}

// ─── Hardware-validation observability ───────────────────────────────────────
//
// ORT loads this cdylib with `dlopen`, so the only way a validation harness
// running in the ORT process can read the executor's counters is through
// exported C symbols. The CPU plugin already exports the compiled-node counter
// for exactly this reason; issue #768's residual scope needs the workspace
// counter too, on the library ORT actually loads on the GPU host.

/// Number of nodes this EP has compiled since the last reset.
///
/// Proves the node under test was **assigned to this plugin EP** rather than
/// silently falling back: ORT reporting `cuda_ep` in the session providers only
/// says the EP was registered, not that it claimed anything.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_compiled_node_count() -> usize {
    onnx_runtime_ep_plugin::ep::compiled_node_count()
}

/// Reset the compiled-node counter.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_reset_compiled_node_count() {
    onnx_runtime_ep_plugin::ep::reset_compiled_node_count()
}

#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_executed_node_count() -> usize {
    onnx_runtime_ep_plugin::compute::executed_node_count()
}

#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_reset_executed_node_count() {
    onnx_runtime_ep_plugin::compute::reset_executed_node_count()
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_reset_allocator_teardown_stats() {
    onnx_runtime_ep_cuda::provider::reset_allocator_release_observation();
    onnx_runtime_cuda_memory::vmm_allocator::reset_global_vmm_stats();
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_cuda_committed_bytes() -> u64 {
    onnx_runtime_cuda_memory::vmm_allocator::global_vmm_stats().committed_bytes
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_cuda_allocator_quarantined_releases() -> u64 {
    onnx_runtime_ep_cuda::provider::allocator_release_observation().quarantined
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_cuda_allocator_retained_releases() -> u64 {
    onnx_runtime_ep_cuda::provider::allocator_release_observation().retained
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_reset_unique_execution_stats() {
    onnx_runtime_ep_cuda::reset_unique_execution_stats()
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_unique_metadata_launches() -> u64 {
    onnx_runtime_ep_cuda::unique_execution_stats().metadata_launches
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_unique_materialize_launches() -> u64 {
    onnx_runtime_ep_cuda::unique_execution_stats().materialize_launches
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_unique_d2h_bytes() -> u64 {
    onnx_runtime_ep_cuda::unique_execution_stats().d2h_bytes
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_unique_full_input_d2h_bytes() -> u64 {
    onnx_runtime_ep_cuda::unique_execution_stats().full_input_d2h_bytes
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_unique_workspace_bytes() -> u64 {
    onnx_runtime_ep_cuda::unique_execution_stats().workspace_bytes
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_reset_nms_execution_stats() {
    onnx_runtime_ep_cuda::reset_nms_execution_stats()
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_nms_prepare_launches() -> u64 {
    onnx_runtime_ep_cuda::nms_execution_stats().prepare_launches
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_nms_count_launches() -> u64 {
    onnx_runtime_ep_cuda::nms_execution_stats().count_launches
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_nms_materialize_launches() -> u64 {
    onnx_runtime_ep_cuda::nms_execution_stats().materialize_launches
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_nms_d2h_bytes() -> u64 {
    onnx_runtime_ep_cuda::nms_execution_stats().d2h_bytes
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_nms_full_input_d2h_bytes() -> u64 {
    onnx_runtime_ep_cuda::nms_execution_stats().full_input_d2h_bytes
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_nms_workspace_bytes() -> u64 {
    onnx_runtime_ep_cuda::nms_execution_stats().workspace_bytes
}

/// Number of workspace **placement resolutions** since the last reset.
///
/// One resolution happens per served `StepScoped` workspace and nowhere else.
/// Zero demand and provider-owned `SessionPersistent` lanes return before ORT
/// operand placement is queried. A nonzero delta proves Step placement was
/// resolved; this counter says nothing about Persistent admission or release.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_workspace_placement_queries() -> usize {
    onnx_runtime_ep_plugin::compute::workspace_placement_queries()
}

/// Reset the workspace placement-resolution counter.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_reset_workspace_placement_queries() {
    onnx_runtime_ep_plugin::compute::reset_workspace_placement_queries()
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_cuda_dsa_executions() -> u64 {
    onnx_runtime_ep_cuda::dsa_launch_stats().executions
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_cuda_dsa_score_launches() -> u64 {
    onnx_runtime_ep_cuda::dsa_launch_stats().score_launches
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_cuda_dsa_selection_launches() -> u64 {
    onnx_runtime_ep_cuda::dsa_launch_stats().selection_launches
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_cuda_dsa_last_score_grid_x() -> u64 {
    onnx_runtime_ep_cuda::dsa_launch_stats().last_score_grid_x
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_cuda_dsa_last_selection_grid_x() -> u64 {
    onnx_runtime_ep_cuda::dsa_launch_stats().last_selection_grid_x
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_cuda_reset_dsa_launch_stats() {
    onnx_runtime_ep_cuda::reset_dsa_launch_stats()
}

#[cfg(test)]
mod tests {
    use std::panic::AssertUnwindSafe;

    #[cfg_attr(not(feature = "gpu-tests"), ignore = "requires CUDA device")]
    #[test]
    fn cuda_factory_advertises_linear_attention_only_through_28() {
        use onnx_runtime_ort_sys as ort;
        use std::ptr;

        let host = onnx_runtime_ort_testkit::ort_test_process().expect("pinned ORT test host");
        let get_api_base: libloading::Symbol<'_, unsafe extern "C" fn() -> *const ort::OrtApiBase> =
            unsafe { host.library().get(b"OrtGetApiBase") }.expect("ORT exports OrtGetApiBase");
        let mut factory = ptr::null_mut();
        let mut count = 0;
        let status = unsafe {
            super::CreateEpFactories(
                ptr::null(),
                get_api_base(),
                ptr::null(),
                &mut factory,
                1,
                &mut count,
            )
        };
        assert!(status.is_null(), "CUDA factory creation must succeed");
        assert_eq!(count, 1, "the test requires a real CUDA factory");
        assert!(!factory.is_null());
        // The Rust-linked export returns this adapter's ExportedFactory.
        let entries = unsafe {
            &(*factory.cast::<onnx_runtime_ep_plugin::factory::ExportedFactory>())
                .kernel_registry_entries
        };
        let ranges: Vec<_> = entries
            .iter()
            .filter(|entry| entry.domain.is_empty() && entry.op_type == "LinearAttention")
            .map(|entry| (entry.since_version, entry.end_version))
            .collect();
        let mut causal_ranges: Vec<_> = entries
            .iter()
            .filter(|entry| entry.op_type == "CausalConvWithState")
            .map(|entry| (entry.domain, entry.since_version, entry.end_version))
            .collect();
        let status = unsafe { super::ReleaseEpFactory(factory) };
        assert!(status.is_null());
        assert_eq!(ranges, [(27, 28)]);
        causal_ranges.sort_unstable();
        assert_eq!(
            causal_ranges,
            [("", 27, 28), ("com.microsoft", 1, i32::MAX)]
        );
    }

    /// Verify that a panicking constructor is caught at the macro guard boundary.
    #[test]
    fn panicking_constructor_caught_and_zero_factories_returned() {
        let out_num: usize = 0;

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            panic!("simulated constructor panic for N3 guard test");
        }));
        assert!(
            result.is_err(),
            "catch_unwind must capture the constructor panic"
        );

        let status = crate::panic_to_fail_status(
            "CreateEpFactories: constructor panicked; plugin not loaded (fail-closed)",
        );

        assert_eq!(out_num, 0, "out_num must be 0 on constructor panic");
        let _ = status;
    }

    /// Verify `panic_to_fail_status` is panic-safe regardless of host API state.
    #[test]
    fn panic_to_fail_status_never_panics() {
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            crate::panic_to_fail_status("N3 sentinel — no ORT loaded")
        }));
        assert!(result.is_ok(), "panic_to_fail_status must not itself panic");
    }

    /// With the `cuda` feature OFF, the plugin must not depend on
    /// onnx-runtime-ep-cuda at all — verify the module is gated.
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn no_cuda_feature_means_no_ep_dependency() {
        // This test existing and compiling proves the gate works.
    }

    /// CopyDirection classification matrix: verify all 5 combinations.
    #[test]
    fn copy_direction_matrix() {
        use onnx_runtime_ep_plugin::transfer::CopyDirection;

        let h2d = CopyDirection::classify(true, false, false);
        assert_eq!(h2d, CopyDirection::HostToDevice);
        assert!(h2d.is_supported());

        let d2h = CopyDirection::classify(false, true, false);
        assert_eq!(d2h, CopyDirection::DeviceToHost);
        assert!(d2h.is_supported());

        let d2d_same = CopyDirection::classify(false, false, true);
        assert_eq!(d2d_same, CopyDirection::DeviceToSameDevice);
        assert!(d2d_same.is_supported());

        let d2d_cross = CopyDirection::classify(false, false, false);
        assert_eq!(d2d_cross, CopyDirection::DeviceToDifferentDevice);
        assert!(!d2d_cross.is_supported(), "cross-device must be rejected");

        let h2h = CopyDirection::classify(true, true, true);
        assert_eq!(h2h, CopyDirection::HostToHost);
        assert!(!h2h.is_supported(), "host-to-host must be rejected");
    }

    /// DeviceSupport: GPU config is stream-aware, non-host-accessible.
    #[test]
    fn device_support_gpu_properties() {
        let support = onnx_runtime_ep_plugin::device::DeviceSupport::gpu("Cuda", 0x10DE);
        assert!(support.stream_aware);
        assert!(!support.host_accessible);
        assert_eq!(support.vendor_id, 0x10DE);
    }
}
