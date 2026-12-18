use super::env_config::{
    default_cpu_ort_intra_op_threads_for_available_on, effective_intra_op_threads,
    resolve_execution_provider_entry,
};
use super::*;

#[test]
fn recognizes_cuda_provider_names() {
    let available = vec!["CUDAExecutionProvider".to_string()];
    assert!(provider_is_available("CUDAExecutionProvider", &available));
    assert!(provider_is_available("CUDA", &available));
}

#[test]
fn fixed_capacity_present_binding_uses_capabilities_or_opt_in() {
    let resolve = |name: &str| resolve_execution_provider(&ep_selection(name));
    assert!(fixed_capacity_present_binding_supported(
        &[resolve("cpu")],
        false
    ));
    assert!(fixed_capacity_present_binding_supported(
        &[resolve("cuda")],
        false
    ));
    assert!(fixed_capacity_present_binding_supported(
        &[resolve("webgpu")],
        false
    ));
    assert!(fixed_capacity_present_binding_supported(
        &[resolve("metal")],
        false
    ));
    assert!(!fixed_capacity_present_binding_supported(
        &[resolve("coreml")],
        false
    ));
    assert!(!fixed_capacity_present_binding_supported(
        &[resolve("qnn")],
        false
    ));
    // The operator opt-in overrides the conservative default.
    assert!(fixed_capacity_present_binding_supported(
        &[resolve("coreml")],
        true
    ));
}

#[test]
fn resolves_cpu_to_host_defaults() {
    let resolved = resolve_execution_provider(&ep_selection("cpu"));
    assert!(resolved.caps.is_host());
    assert!(
        resolved
            .caps
            .has(capability::FIXED_CAPACITY_PRESENT_BINDING)
    );
    assert!(!resolved.is_strict());
    assert!(matches!(
        resolved.strategy,
        ep_compat::AppendStrategy::HostDefault
    ));
}

#[test]
fn resolves_qnn_to_conservative_plugin_npu() {
    let resolved = resolve_execution_provider(&ep_selection("qnn"));
    assert_eq!(resolved.caps.name, "qnn");
    assert_eq!(resolved.caps.hardware, HardwareKind::Npu);
    assert!(
        !resolved
            .caps
            .has(capability::FIXED_CAPACITY_PRESENT_BINDING)
    );
    assert!(!resolved.caps.has(capability::DEVICE_KV));
    assert!(!resolved.caps.has(capability::GRAPH_CAPTURE));
    assert!(resolved.is_strict());
    match &resolved.strategy {
        ep_compat::AppendStrategy::PluginLibrary {
            lib,
            registration_name,
            options,
            device,
        } => {
            let expected_plugin = if cfg!(windows) {
                "onnxruntime_providers_qnn.dll"
            } else if cfg!(target_os = "macos") {
                "libonnxruntime_providers_qnn.dylib"
            } else {
                "libonnxruntime_providers_qnn.so"
            };
            let expected_backend = if cfg!(windows) {
                "QnnHtp.dll"
            } else if cfg!(target_os = "macos") {
                "libQnnHtp.dylib"
            } else {
                "libQnnHtp.so"
            };
            assert_eq!(
                lib.file_name().and_then(|name| name.to_str()),
                Some(expected_plugin)
            );
            assert_eq!(registration_name, "onnxruntime_qnn_ep");
            assert_eq!(device.as_deref(), Some("NPU"));
            assert_eq!(
                options
                    .iter()
                    .find(|(key, _)| key == "backend_path")
                    .map(|(_, value)| value.as_str()),
                Some(expected_backend)
            );
        }
        other => panic!("expected QNN PluginLibrary, got {other:?}"),
    }
}

#[test]
fn qnn_options_do_not_replace_explicit_backend_selection() {
    for (key, value) in [
        ("backend_type", "htp"),
        ("backend_path", "/ep/libQnnHtp.so"),
    ] {
        let mut selection = ep_selection("qnn");
        selection.options.insert(key.to_owned(), value.to_owned());
        let bridge = resolve_execution_provider(&selection)
            .native_plugin_bridge()
            .unwrap();
        assert_eq!(bridge.options, [(key.to_owned(), value.to_owned())]);
    }
}

#[test]
fn resolves_cuda_to_nvidia_gpu_capabilities() {
    let resolved = resolve_execution_provider(&ep_selection("cuda"));
    assert!(resolved.caps.is_gpu());
    assert!(resolved.caps.is_nvidia());
    assert!(resolved.caps.device_id().is_some());
    for flag in [
        capability::FIXED_CAPACITY_PRESENT_BINDING,
        capability::GRAPH_CAPTURE,
        capability::DEVICE_KV,
        capability::DEVICE_SAMPLING,
    ] {
        assert!(resolved.caps.has(flag), "cuda should advertise {flag}");
    }
    #[cfg(feature = "cuda")]
    assert!(matches!(
        resolved.strategy,
        ep_compat::AppendStrategy::CudaTyped { .. }
    ));
    #[cfg(not(feature = "cuda"))]
    assert!(matches!(
        resolved.strategy,
        ep_compat::AppendStrategy::CudaUnavailable
    ));
}

#[test]
fn cuda_selection_device_id_option_overrides_environment_default() {
    let mut selection = ep_selection("cuda");
    selection
        .options
        .insert("device_id".to_string(), "3".to_string());

    let resolved = resolve_execution_provider(&selection);

    assert_eq!(resolved.caps.device_id(), Some(3));
    #[cfg(feature = "cuda")]
    assert!(matches!(
        resolved.strategy,
        ep_compat::AppendStrategy::CudaTyped { device_id: 3 }
    ));
}

#[test]
fn convenience_selection_uses_env_name_normalization() {
    let cuda = ep_selection("CUDA");
    assert_eq!(cuda, EpSelection::new("CUDA"));
    assert!(resolve_execution_provider(&cuda).caps.is_nvidia());

    let cpu = ep_selection(" cpu ");
    assert_eq!(cpu, EpSelection::new(" cpu "));
    assert!(resolve_execution_provider(&cpu).caps.is_host());
}

#[test]
fn rejects_unrecognized_ep_names_without_conservative_append() {
    let resolved = resolve_execution_provider(&ep_selection("openvino"));
    assert_eq!(resolved.caps.hardware, HardwareKind::Other);
    assert!(!resolved.caps.is_gpu());
    assert!(!resolved.caps.is_host());
    assert!(
        !resolved
            .caps
            .has(capability::FIXED_CAPACITY_PRESENT_BINDING)
    );
    assert!(!resolved.is_strict());
    match &resolved.strategy {
        ep_compat::AppendStrategy::UnsupportedName { name } => {
            assert_eq!(name, "openvino");
        }
        other => panic!("expected UnsupportedName, got {other:?}"),
    }

    let error = append_execution_provider(
        &Environment::new("unsupported-ep-test").expect("environment"),
        std::ptr::null_mut(),
        &resolved,
        false,
        false,
        &CudaAttentionMode::Auto,
        &["CPUExecutionProvider".to_string()],
    )
    .expect_err("unrecognized provider names must be rejected");
    let message = error.to_string();
    assert!(message.contains("Unrecognized ONNX_GENAI_EP value 'openvino'"));
    assert!(message.contains("Known values are"));
    assert!(message.contains("plugin:<library>"));
}

#[test]
fn named_generic_forwards_opaque_provider_options() {
    let mut selection = ep_selection("openvino");
    selection
        .options
        .insert("device_type".to_owned(), "GPU".to_owned());
    selection
        .options
        .insert("precision".to_owned(), "FP16".to_owned());
    let resolved = resolve_execution_provider(&selection);
    assert_eq!(
        named_provider_options(&resolved),
        vec![("device_type", "GPU"), ("precision", "FP16")]
    );
    assert!(resolved.is_unsupported_name());
}

#[test]
fn invalid_plugin_requests_are_preserved_as_session_creation_errors() {
    let bare = nxrt_runtime_config::RuntimeConfig::from_fn(|name| match name {
        "ONNX_GENAI_EP" => Some("plugin".to_owned()),
        _ => None,
    });
    let resolved = resolve_execution_provider_entry(&bare.execution_providers[0]);
    let error = append_execution_provider(
        &Environment::new("bare-plugin-test").expect("environment"),
        std::ptr::null_mut(),
        &resolved,
        false,
        false,
        &CudaAttentionMode::Auto,
        &["CPUExecutionProvider".to_string()],
    )
    .expect_err("bare plugin without a library must fail instead of disappearing");
    assert!(error.to_string().contains("plugin:<library>"), "{error}");

    let inline = nxrt_runtime_config::RuntimeConfig::from_fn(|name| match name {
        "ONNX_GENAI_EP" => Some("plugin:".to_owned()),
        _ => None,
    });
    let resolved = resolve_execution_provider_entry(&inline.execution_providers[0]);
    let error = append_execution_provider(
        &Environment::new("empty-inline-plugin-test").expect("environment"),
        std::ptr::null_mut(),
        &resolved,
        false,
        false,
        &CudaAttentionMode::Auto,
        &["CPUExecutionProvider".to_string()],
    )
    .expect_err("inline plugin with an empty library must fail instead of disappearing");
    assert!(error.to_string().contains("plugin:<library>"), "{error}");
}

#[test]
fn resolves_webgpu_and_coreml_separator_aliases() {
    for name in ["webgpu", "web-gpu", "web_gpu"] {
        let resolved = resolve_execution_provider(&ep_selection(name));
        assert!(
            resolved.caps.is_gpu(),
            "{name} should resolve to WebGPU GPU caps"
        );
        assert!(
            resolved.transitional_webgpu,
            "{name} should be the WebGPU transitional EP"
        );
        assert!(
            resolved.caps.has(capability::DEVICE_KV),
            "{name} should keep WebGPU device-KV"
        );
        assert_eq!(resolved.caps.name, "webgpu");
    }
    for name in ["coreml", "core-ml", "core_ml"] {
        let resolved = resolve_execution_provider(&ep_selection(name));
        assert_eq!(
            resolved.caps.hardware,
            HardwareKind::Npu,
            "{name} should resolve to CoreML"
        );
        assert_eq!(resolved.caps.name, "coreml");
        assert!(matches!(
            resolved.strategy,
            ep_compat::AppendStrategy::NamedGeneric { .. }
        ));
    }
}

#[test]
fn strict_providers_include_cuda_and_plugins() {
    // CUDA and plugin libraries are strict. Other recognized built-ins are not
    // strict, but they still cannot fall back to CPU unless explicitly opted in.
    let cuda = SessionOptions::with_execution_provider(ep_selection("cuda"));
    assert!(requested_non_cpu_provider(&cuda));
    assert!(requested_strict_provider(&cuda));

    let metal = SessionOptions::with_execution_provider(ep_selection("metal"));
    assert!(requested_non_cpu_provider(&metal));
    assert!(requested_strict_provider(&metal));

    let qnn = SessionOptions::with_execution_provider(ep_selection("qnn"));
    assert!(requested_non_cpu_provider(&qnn));
    assert!(requested_strict_provider(&qnn));

    let webgpu = SessionOptions::with_execution_provider(ep_selection("webgpu"));
    assert!(requested_non_cpu_provider(&webgpu));
    assert!(!requested_strict_provider(&webgpu));

    let cpu = SessionOptions::cpu();
    assert!(!requested_non_cpu_provider(&cpu));
    assert!(!requested_strict_provider(&cpu));
}

#[test]
fn cpu_fallback_requires_explicit_opt_in_and_supported_provider_name() {
    let default_webgpu = SessionOptions::with_execution_provider(ep_selection("webgpu"));
    assert!(!cpu_fallback_allowed(&default_webgpu));

    let fallback_webgpu =
        SessionOptions::with_execution_provider(ep_selection("webgpu")).with_cpu_fallback(true);
    assert!(cpu_fallback_allowed(&fallback_webgpu));

    let unsupported =
        SessionOptions::with_execution_provider(ep_selection("openvino")).with_cpu_fallback(true);
    assert!(
        !cpu_fallback_allowed(&unsupported),
        "unknown provider names must error instead of falling back"
    );
}

#[test]
fn unavailable_named_provider_errors_instead_of_falling_back() {
    let resolved = resolve_execution_provider(&ep_selection("webgpu"));
    let error = append_execution_provider(
        &Environment::new("webgpu-unavailable-test").expect("environment"),
        std::ptr::null_mut(),
        &resolved,
        false,
        false,
        &CudaAttentionMode::Auto,
        &["CPUExecutionProvider".to_string()],
    )
    .expect_err("unavailable requested provider must fail clearly");
    let message = error.to_string();
    assert!(message.contains("WebGpuExecutionProvider"));
    assert!(message.contains("was requested"));
    assert!(message.contains("Available providers"));
    assert!(message.contains("ONNX_GENAI_EP=cpu"));
    assert!(message.contains("ONNX_GENAI_EP_FALLBACK=1"));
}

#[test]
fn ordered_cpu_alternative_preserves_non_ep_options() {
    let mut options = SessionOptions::with_execution_provider(ep_selection("coreml"));
    options
        .execution_providers
        .push(resolve_execution_provider(&ep_selection("cpu")));
    options.optimization_level = 0;
    options.intra_op_num_threads = 3;
    options.inter_op_num_threads = 2;
    options
        .session_config_entries
        .push(("custom.entry".to_string(), "kept".to_string()));

    let cpu_candidate = options.for_execution_providers(vec![cpu_provider()], false);

    assert_eq!(cpu_candidate.optimization_level, 0);
    assert_eq!(cpu_candidate.intra_op_num_threads, 3);
    assert_eq!(cpu_candidate.inter_op_num_threads, 2);
    assert!(cpu_candidate.has_session_config("custom.entry"));
    assert!(!cpu_candidate.graph_capture);
    assert!(!cpu_candidate.webgpu_disable_validation);
}

#[test]
fn provider_owned_session_config_is_recomputed_for_candidates() {
    let mut qnn = SessionOptions::with_execution_provider(ep_selection("qnn"));
    qnn.session_config_entries
        .push(("ep.context_enable".to_string(), "1".to_string()));
    qnn.session_config_entries
        .push(("ep.context_file_path".to_string(), "qnn.ctx".to_string()));
    qnn.session_config_entries.push((
        "session.disable_cpu_ep_fallback".to_string(),
        "1".to_string(),
    ));
    qnn.session_config_entries
        .push(("custom.entry".to_string(), "kept".to_string()));

    let cpu_candidate = qnn.for_execution_providers(vec![cpu_provider()], false);

    assert!(cpu_candidate.has_session_config("custom.entry"));
    assert!(!cpu_candidate.has_session_config("ep.context_enable"));
    assert!(cpu_candidate.has_session_config("ep.context_file_path"));
    assert!(!cpu_candidate.has_session_config("session.disable_cpu_ep_fallback"));
}

#[test]
fn same_provider_candidate_preserves_qnn_context_session_config() {
    let mut qnn = SessionOptions::with_execution_provider(ep_selection("qnn"));
    qnn.session_config_entries
        .push(("ep.context_enable".to_string(), "1".to_string()));
    qnn.session_config_entries
        .push(("ep.context_file_path".to_string(), "qnn.ctx".to_string()));
    qnn.session_config_entries.push((
        "session.disable_cpu_ep_fallback".to_string(),
        "1".to_string(),
    ));
    qnn.session_config_entries
        .push(("custom.entry".to_string(), "kept".to_string()));

    let qnn_candidate = qnn.for_execution_providers(
        vec![resolve_execution_provider(&ep_selection("qnn"))],
        false,
    );

    assert!(qnn_candidate.has_session_config("custom.entry"));
    assert!(qnn_candidate.has_session_config("ep.context_enable"));
    assert!(qnn_candidate.has_session_config("ep.context_file_path"));
    assert!(qnn_candidate.has_session_config("session.disable_cpu_ep_fallback"));
}

#[test]
fn inline_plugin_preserves_explicit_ort_session_options_only_for_their_scope() {
    let config = nxrt_runtime_config::RuntimeConfig::from_fn(|name| {
        match name {
        "ONNX_GENAI_EP" => Some(
            "plugin:qnn.dll|device=NPU|opt.backend_path=QnnHtp.dll,plugin:other.dll|device=GPU,cpu".into(),
        ),
        "ONNX_GENAI_ORT_SESSION_OPTIONS" => Some(
            "session.disable_cpu_ep_fallback=1,ep.context_enable=1,ep.context_file_path=qnn.ctx,ep.context_embed_mode=0".into(),
        ),
        _ => None,
    }
    });
    let providers: Vec<_> = config
        .execution_providers
        .iter()
        .map(resolve_execution_provider_entry)
        .collect();
    let options = SessionOptions {
        execution_providers: providers.clone(),
        session_config_entries: config.session_config_entries,
        ..SessionOptions::with_execution_provider(ep_selection("cpu"))
    };

    let primary = options.for_execution_providers(vec![providers[0].clone()], true);
    assert_eq!(
        primary.session_config_entries,
        options.session_config_entries
    );
    assert!(!primary.allow_cpu_fallback);

    let alternative = options.for_execution_providers(vec![providers[1].clone()], true);
    assert!(!alternative.has_session_config("ep.context_enable"));
    assert!(!alternative.has_session_config("ep.context_embed_mode"));
    assert!(alternative.has_session_config("ep.context_file_path"));
    assert!(alternative.has_session_config("session.disable_cpu_ep_fallback"));
    assert!(!alternative.allow_cpu_fallback);

    let cpu = options.for_execution_providers(vec![providers[2].clone()], false);
    assert!(!cpu.has_session_config("session.disable_cpu_ep_fallback"));

    let mut candidates = execution_provider_candidates(&options);
    prune_failed_provider_from_candidates(&mut candidates, &providers[0]);
    assert!(candidates[0].providers[0].same_configuration_as(&providers[1]));
    assert!(candidates.iter().all(|candidate| {
        candidate
            .providers
            .iter()
            .all(|ep| !ep.same_configuration_as(&providers[0]))
    }));
}

#[test]
fn ordered_candidates_keep_accelerator_chain_before_cpu() {
    let mut options = SessionOptions::with_execution_provider(ep_selection("webgpu"));
    options
        .execution_providers
        .push(resolve_execution_provider(&ep_selection("coreml")));
    options
        .execution_providers
        .push(resolve_execution_provider(&ep_selection("cpu")));

    let candidates = execution_provider_candidates(&options);
    let names = candidates
        .iter()
        .map(|candidate| provider_names(&candidate.providers))
        .collect::<Vec<_>>();

    assert_eq!(
        names,
        vec![
            "webgpu, coreml",
            "webgpu, coreml",
            "coreml",
            "coreml",
            "cpu"
        ]
    );
    assert!(
        !candidates[0].allow_cpu_nodes,
        "CPU node fallback must not be allowed while accelerator alternatives remain"
    );
    assert!(
        candidates[1].allow_cpu_nodes,
        "CPU node fallback is only considered after the full accelerator chain failed without CPU"
    );
    assert!(
        candidates[4].whole_session_cpu_fallback,
        "CPU is only the final whole-session alternative"
    );
}

#[test]
fn mid_chain_append_failure_prunes_only_the_failing_provider() {
    let mut options = SessionOptions::with_execution_provider(ep_selection("webgpu"));
    options
        .execution_providers
        .push(resolve_execution_provider(&ep_selection("coreml")));
    options
        .execution_providers
        .push(resolve_execution_provider(&ep_selection("cpu")));
    let mut candidates = execution_provider_candidates(&options);

    prune_failed_provider_from_candidates(&mut candidates, &options.execution_providers[1]);

    let surviving = candidates
        .iter()
        .filter(|candidate| !candidate.providers.is_empty())
        .map(|candidate| {
            (
                provider_names(&candidate.providers),
                candidate.allow_cpu_nodes,
                candidate.whole_session_cpu_fallback,
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        surviving,
        vec![
            ("webgpu".to_string(), false, false),
            ("webgpu".to_string(), true, false),
            ("cpu".to_string(), false, true),
        ],
        "a CoreML append failure after WebGPU must keep WebGPU viable before CPU"
    );
}

#[test]
fn implicit_node_cpu_fallback_is_disabled_unless_explicitly_allowed() {
    let webgpu = SessionOptions::with_execution_provider(ep_selection("webgpu"));
    assert!(implicit_cpu_ep_fallback_disabled(&webgpu));

    let allowed =
        SessionOptions::with_execution_provider(ep_selection("webgpu")).with_cpu_fallback(true);
    assert!(!implicit_cpu_ep_fallback_disabled(&allowed));

    let cpu = SessionOptions::cpu();
    assert!(!implicit_cpu_ep_fallback_disabled(&cpu));
}

#[test]
fn append_chain_error_reports_the_mid_chain_provider_that_failed() {
    // Exercise chain attribution independently of which accelerator EPs the
    // runtime ships. An available CoreML EP would dereference a null handle.
    let env = Environment::new("mid-chain-provider-error-test").expect("environment");
    let mut options = SessionOptions::cpu();
    let raw = RawSessionOptions::new(&env, &options).expect("valid CPU session options");
    let missing = "missing-ep-for-append-chain-test";
    options
        .execution_providers
        .push(resolve_execution_provider(&ep_selection(missing)));

    let error = append_execution_providers(&env, raw.ptr.as_ptr(), &options)
        .expect_err("the unsupported second provider must fail on every host");

    assert_eq!(error.provider_index, 1);
    assert_eq!(error.provider_name, missing);
    assert!(
        error.source.to_string().contains(missing),
        "failure must be attributed to the second provider, not the working CPU prefix: {error:?}"
    );
}

#[test]
fn execution_provider_status_surfaces_cpu_and_skipped_providers() {
    let status = ExecutionProviderStatus {
        active: vec!["cpu".to_string()],
        skipped: vec![SkippedExecutionProvider {
            name: "webgpu".to_string(),
            reason: "unavailable".to_string(),
        }],
        whole_session_cpu_fallback: true,
        node_cpu_fallback_allowed: false,
        node_cpu_fallback_used: None,
    };

    assert_eq!(
        status.summary(),
        "cpu (CPU session fallback); skipped: webgpu"
    );

    let mixed = ExecutionProviderStatus {
        active: vec!["webgpu".to_string()],
        skipped: Vec::new(),
        whole_session_cpu_fallback: false,
        node_cpu_fallback_allowed: true,
        node_cpu_fallback_used: None,
    };
    assert_eq!(
        mixed.summary(),
        "webgpu (CPU node fallback allowed; actual placement unavailable)"
    );
}

#[test]
fn explicit_intra_op_threads_override_auto_default() {
    let options = SessionOptions::cpu().with_intra_op_threads(3);
    assert_eq!(effective_intra_op_threads(&options), 3);
}

#[test]
fn windows_arm64_cpu_ort_default_uses_half_concurrency_capped() {
    assert_eq!(
        default_cpu_ort_intra_op_threads_for_available_on(12, true),
        Some(6)
    );
    assert_eq!(
        default_cpu_ort_intra_op_threads_for_available_on(8, true),
        Some(4)
    );
    assert_eq!(
        default_cpu_ort_intra_op_threads_for_available_on(2, true),
        Some(1)
    );
    assert_eq!(
        default_cpu_ort_intra_op_threads_for_available_on(64, true),
        Some(16)
    );
}

#[test]
fn cpu_ort_auto_default_is_disabled_off_windows_arm64() {
    assert_eq!(
        default_cpu_ort_intra_op_threads_for_available_on(12, false),
        None
    );
}

#[cfg(feature = "cuda")]
#[test]
fn unfused_cuda_attention_uses_math_provider_option() {
    assert_eq!(
        cuda_provider_options("3".to_string(), true, false, &CudaAttentionMode::Unfused),
        vec![
            ("device_id".to_string(), "3".to_string()),
            ("enable_cuda_graph".to_string(), "1".to_string()),
            ("sdpa_kernel".to_string(), "16".to_string()),
        ]
    );
    assert_eq!(
        cuda_provider_options("0".to_string(), false, false, &CudaAttentionMode::Auto),
        vec![("device_id".to_string(), "0".to_string())]
    );
    assert_eq!(
        cuda_provider_options("0".to_string(), false, false, &CudaAttentionMode::Fused),
        vec![("device_id".to_string(), "0".to_string())]
    );
}

#[cfg(feature = "cuda")]
#[test]
fn managed_cuda_allocator_forces_a_unified_cuda_stream() {
    assert_eq!(
        cuda_provider_options("0".to_string(), false, true, &CudaAttentionMode::Auto),
        vec![
            ("device_id".to_string(), "0".to_string()),
            ("use_ep_level_unified_stream".to_string(), "1".to_string()),
        ]
    );
}

#[cfg(feature = "cuda")]
#[test]
fn unavailable_cuda_error_is_actionable() {
    let error = cuda_provider_unavailable_error(&["CPUExecutionProvider".to_string()]);
    let message = error.to_string();
    assert!(message.contains("CUDAExecutionProvider was requested"));
    assert!(message.contains(cuda_provider_library_name()));
    assert!(message.contains(cuda_library_search_path()));
    assert!(message.contains("ONNX_GENAI_EP=cpu"));
}

#[cfg(not(target_os = "macos"))]
#[test]
fn auto_default_providers_are_macos_only() {
    // MLX/Metal auto-selection is gated to macOS; every other platform keeps
    // the plain CPU default regardless of environment.
    assert!(super::options::auto_default_execution_providers().is_none());
}

#[cfg(not(feature = "cuda"))]
#[test]
fn cuda_request_requires_compile_time_feature() {
    let resolved = resolve_execution_provider(&ep_selection("cuda"));
    let error = append_execution_provider(
        &Environment::new("cuda-feature-test").expect("environment"),
        std::ptr::null_mut(),
        &resolved,
        false,
        false,
        &CudaAttentionMode::Auto,
        &[],
    )
    .expect_err("CUDA must be rejected without the cargo feature");
    assert!(
        error
            .to_string()
            .contains("CUDA support not compiled in; rebuild with --features cuda")
    );
}

#[test]
fn graph_capture_withdraws_concurrent_run_regardless_of_provider() {
    // Capture/replay is per-session state keyed by gpu_graph_id, so it is the
    // session - not the provider - that stops being concurrently runnable. CUDA
    // otherwise declares the capability, which is what makes this worth
    // asserting: the provider says yes and the session still has to say no.
    let cuda = resolve_execution_provider(&ep_selection("cuda"));
    assert_eq!(
        concurrent_run_support(std::slice::from_ref(&cuda), false),
        ConcurrentRunSupport::Supported
    );
    let captured = concurrent_run_support(&[cuda], true);
    let reason = captured
        .reason()
        .expect("a capturing session must refuse concurrent runs");
    assert!(
        reason.contains("gpu_graph_id"),
        "must name the mechanism: {reason}"
    );
    assert!(
        reason.contains("its own session"),
        "must say what to do instead: {reason}"
    );
}

#[test]
fn a_provider_without_the_capability_withdraws_it_for_the_whole_session() {
    for name in ["webgpu", "coreml", "qnn"] {
        let resolved = resolve_execution_provider(&ep_selection(name));
        let support = concurrent_run_support(std::slice::from_ref(&resolved), false);
        let reason = support.reason().unwrap_or_else(|| {
            panic!("'{name}' does not declare concurrent Run and must refuse it")
        });
        assert!(reason.contains(name), "must name the provider: {reason}");
    }
    // A session that resolved nothing has nothing declaring the guarantee, so
    // it fails closed rather than defaulting to permissive.
    assert!(concurrent_run_support(&[], false).reason().is_some());
}

#[test]
fn a_mixed_provider_set_is_only_as_concurrent_as_its_least_capable_member() {
    let providers = [
        resolve_execution_provider(&ep_selection("cuda")),
        resolve_execution_provider(&ep_selection("webgpu")),
        resolve_execution_provider(&ep_selection("cpu")),
    ];
    let reason = concurrent_run_support(&providers, false)
        .reason()
        .expect("one non-concurrent provider must withdraw it for the session")
        .to_string();
    assert!(
        reason.contains("webgpu"),
        "must name the offender: {reason}"
    );
}

#[test]
fn snapshot_resource_paths_preserve_explicit_configuration() {
    let options = SessionOptions {
        session_config_entries: vec![
            (
                "session.model_external_initializers_file_folder_path".into(),
                "chosen-weights".into(),
            ),
            ("ep.context_file_path".into(), "chosen-context.onnx".into()),
        ],
        ..SessionOptions::default()
    };
    let expected = options.session_config_entries.clone();
    let options = options.for_model_snapshot(Path::new("model.onnx")).unwrap();
    assert_eq!(options.session_config_entries, expected);
}

#[test]
fn snapshot_resource_defaults_are_absolute_model_paths() {
    let mut options = SessionOptions::default();
    options.session_config_entries.clear();
    let options = options
        .for_model_snapshot(Path::new("模型/model.onnx"))
        .unwrap();
    let absolute = std::env::current_dir().unwrap().join("模型/model.onnx");
    assert!(options.session_config_entries.contains(&(
        "session.model_external_initializers_file_folder_path".into(),
        absolute.parent().unwrap().to_str().unwrap().into()
    )));
    assert!(options.session_config_entries.contains(&(
        "ep.context_file_path".into(),
        absolute.to_str().unwrap().into()
    )));
}

#[cfg(unix)]
#[test]
fn snapshot_non_utf8_paths_fail_without_lossy_resource_redirection() {
    use std::os::unix::ffi::OsStringExt;
    let path = std::path::PathBuf::from(std::ffi::OsString::from_vec(b"model-\xff.onnx".to_vec()));
    let mut options = SessionOptions::default();
    options.session_config_entries.clear();
    let error = options.for_model_snapshot(&path).unwrap_err().to_string();
    assert!(error.contains("ep.context_file_path"), "{error}");
    assert!(error.contains("UTF-8"), "{error}");
    assert!(error.contains("rename"), "{error}");
}

#[test]
fn stable_binding_accepts_a_session_input_with_matching_cpu_placement() {
    let bytes = nxrt_loader::proto::textproto_to_binary(
        r#"
        ir_version: 9
        opset_import { domain: "" version: 13 }
        graph {
            name: "binding_placement"
            input { name: "x" type { tensor_type { elem_type: 7 shape { dim { dim_value: 1 } } } } }
            node { op_type: "Identity" input: "x" output: "y" }
            output { name: "y" type { tensor_type { elem_type: 7 shape { dim { dim_value: 1 } } } } }
        }
        "#,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let env = Environment::new("stable-binding-placement").unwrap();
    let mut session =
        Session::from_model_bytes(&env, "binding-placement", &bytes, SessionOptions::cpu())
            .unwrap();
    assert!(session.uncaptured_run_options().unwrap().is_none());
    session.graph_capture = true;
    let options = session.uncaptured_run_options().unwrap().unwrap();
    let get_entry = crate::error::api().unwrap().GetRunConfigEntry.unwrap();
    // SAFETY: `options` owns the run settings and the key is a C string.
    let graph_id = unsafe { get_entry(options.ptr.as_ptr(), c"gpu_graph_id".as_ptr()) };
    assert!(!graph_id.is_null());
    // SAFETY: ORT's config value is borrowed from the live run options.
    assert_eq!(unsafe { std::ffi::CStr::from_ptr(graph_id) }, c"-1");
    let input = Value::from_slice_i64(&[2], &[1]).unwrap();
    assert!(
        session
            .inputs_match_binding_placement([("x", &input)])
            .unwrap()
    );
    let output = Value::empty(&[1], DataType::Int64).unwrap();
    let mut binding = crate::IoBinding::new(&session).unwrap();
    binding.bind_input("x", &input).unwrap();
    binding.bind_output("y", &output).unwrap();
    for token in [2, 8] {
        input.write_i64_prefix(&[token]).unwrap();
        session.run_with_binding(&binding).unwrap();
        assert_eq!(output.to_vec_i64().unwrap(), [token]);
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0]
                .to_vec_i64()
                .unwrap(),
            [token]
        );
    }
    let error = session
        .inputs_match_binding_placement([("missing", &input)])
        .unwrap_err();
    assert!(error.to_string().contains("unknown input 'missing'"));
}

#[test]
fn admitted_snapshot_loads_relative_external_weights_after_source_replacement() {
    let directory = tempfile::tempdir().unwrap();
    let model_path = directory.path().join("模型.onnx");
    let limits = nxrt_loader::OnnxLoadLimits::default();
    let bytes = nxrt_loader::proto::textproto_to_binary(r#"
        ir_version: 9
        opset_import { domain: "" version: 13 }
        graph {
            name: "external_snapshot"
            initializer {
                name: "weight" dims: 2 data_type: 1 data_location: EXTERNAL
                external_data { key: "location" value: "weights.bin" }
                external_data { key: "offset" value: "4" }
                external_data { key: "length" value: "8" }
            }
            node { op_type: "Identity" input: "weight" output: "out" }
            output { name: "out" type { tensor_type { elem_type: 1 shape { dim { dim_value: 2 } } } } }
        }
    "#, &limits).unwrap();
    std::fs::write(&model_path, bytes).unwrap();
    let weights: Vec<_> = [99.0f32, 1.25, -2.5]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    std::fs::write(directory.path().join("weights.bin"), weights).unwrap();
    let options = SessionOptions {
        execution_providers: vec![resolve_execution_provider(&ep_selection("cpu"))],
        allow_cpu_fallback: false,
        auto_selected: false,
        intra_op_num_threads: 1,
        session_config_entries: Vec::new(),
        ..SessionOptions::default()
    };
    let env = Environment::new("admitted-external-snapshot").unwrap();
    let session = Session::new(&env, &model_path, options.clone()).unwrap();
    assert_eq!(
        session.run(&[]).unwrap()[0].to_vec_f32().unwrap(),
        [1.25, -2.5]
    );
    let snapshot = AdmittedModelSnapshot::read(&model_path, options.clone()).unwrap();
    std::fs::write(&model_path, b"replacement is not an ONNX model").unwrap();
    let retained = Session::from_admitted_snapshot(&env, snapshot).unwrap();
    assert_eq!(
        retained.run(&[]).unwrap()[0].to_vec_f32().unwrap(),
        [1.25, -2.5]
    );
    assert!(Session::new(&env, &model_path, options).is_err());
}

#[test]
fn snapshot_context_generation_keeps_default_output_separate_from_source() {
    let options = SessionOptions {
        session_config_entries: vec![("ep.context_enable".into(), "1".into())],
        ..SessionOptions::default()
    };
    let options = options
        .for_model_snapshot(Path::new("decoder.onnx"))
        .unwrap();
    let context = options
        .session_config_entries
        .iter()
        .find(|(key, _)| key == "ep.context_file_path")
        .unwrap();
    assert_eq!(
        Path::new(&context.1),
        std::env::current_dir()
            .unwrap()
            .join("decoder.onnx_ctx.onnx")
    );
}

#[test]
fn snapshot_resource_paths_reach_actual_cpu_session_candidate() {
    let mut options = SessionOptions::cpu();
    options.session_config_entries.clear();
    let options = options.for_model_snapshot(Path::new("model.onnx")).unwrap();
    let expected = options.session_config_entries.clone();
    let attempts = std::cell::Cell::new(0);
    let result = create_session_with_provider_fallback(&options, |candidate| {
        attempts.set(attempts.get() + 1);
        for key in [
            "ep.context_file_path",
            "session.model_external_initializers_file_folder_path",
        ] {
            assert_eq!(
                candidate
                    .session_config_entries
                    .iter()
                    .find(|(name, _)| name == key),
                expected.iter().find(|(name, _)| name == key)
            );
        }
        // Stop at the exact production callback boundary before an ORT call.
        Err(SessionAttemptError::Other(OrtError::InvalidArgument(
            "snapshot candidate observed".into(),
        )))
    });
    assert_eq!(attempts.get(), 1);
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("snapshot candidate observed")
    );
}
