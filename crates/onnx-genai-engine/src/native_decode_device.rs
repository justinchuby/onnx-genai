//! Which device a native decode session should run on.
//!
//! Deliberately **not** inside `native_decode`, which is gated on the
//! `native-backend` feature. This enum is configuration — a plain choice made
//! by a caller, with no dependency on the backend that honours it — and
//! ungated code needs to name it: `EngineConfig` stores it, and the pipeline
//! passes it to functions whose bodies are gated even though their signatures
//! are not.
//!
//! Keeping it behind the feature made those signatures fail to compile whenever
//! `native-backend` was off, which is how a CUDA-only CI job started failing on
//! a type it never uses.

pub use onnx_runtime_ep_api::abi::StrictDevicePluginSpec;

/// Explicit retained Host capacities for one native plugin session.
///
/// Minimum capacity is required; preferred capacity is a single non-reclaiming
/// cold admission attempt. The selected plugin rounds both bounds before
/// admitting one actual arena; no backing is created for a declined preference.
/// Cloning this configuration prepares independent arenas for each new session;
/// it does not share backing or create another memory budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NativePluginHostArenaCapacities {
    pub weights: onnx_runtime_ep_api::CapacityRange,
    pub session_workspace: onnx_runtime_ep_api::CapacityRange,
    pub step_workspace: onnx_runtime_ep_api::CapacityRange,
}

/// Host ownership supplied to a native plugin session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativePluginHostResources {
    /// Admit original external model mappings through the Engine's Host domain.
    MappedWeights,
    /// Admit original mappings and prepare the plugin's own Host arenas.
    Arenas(NativePluginHostArenaCapacities),
}

/// Device requested for a native decode session.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum NativeDecodeDevice {
    #[default]
    Cpu,
    Cuda {
        index: Option<u32>,
    },
    /// Place eligible exported expert programs on a strict tensor-body plugin.
    /// Optionally offload other supported graph partitions to the same target,
    /// retaining CPU fallback for unsupported operations. The cache byte
    /// limit applies to each exporting operation, not the entire model or VRAM.
    HybridExperts {
        library: std::path::PathBuf,
        registration_name: Option<String>,
        /// Immutable options copied by the plugin factory before graph compilation.
        session_options: onnx_runtime_ep_api::abi::PluginSessionOptions,
        provider_name: String,
        /// The device label understood by the selected plugin.
        device_label: String,
        /// Actual retained Host arenas are required for certified mapped source
        /// imports and bounded plugin scratch under this Engine's Host domain.
        host_arenas: NativePluginHostArenaCapacities,
        cache: onnx_runtime_ep_api::ExpertCachePolicy,
        /// Let the plugin claim non-expert graph partitions after sparse/routed
        /// normalization. False keeps graph execution on the CPU primary.
        offload_graph: bool,
    },
    Plugin {
        library: std::path::PathBuf,
        registration_name: Option<String>,
        /// Immutable options copied by the plugin factory before graph compilation.
        session_options: onnx_runtime_ep_api::abi::PluginSessionOptions,
        provider_name: String,
        /// Require every executable node to be admitted by the selected plugin.
        require_full_graph: bool,
        /// Explicit model port, axis and extent bindings for fixed-shape decoder compilation.
        dimension_overrides: Vec<(String, usize, usize)>,
        /// None preserves the plugin's existing unscoped execution path.
        /// Some admits original mappings under the Engine's governed Host domain.
        plugin_host_resources: Option<NativePluginHostResources>,
    },
    /// Strict Device execution for static workflow components or explicitly
    /// authored buffered decoder state.
    TrustedDevicePlugin(StrictDevicePluginSpec),
}

impl NativeDecodeDevice {
    #[cfg(feature = "native-backend")]
    pub(crate) fn require_retained_state_support(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !matches!(self, Self::TrustedDevicePlugin(_)),
            "this execution path does not support trusted Device retained state; use buffered named-session decode or select a Host plugin"
        );
        Ok(())
    }
    /// The CUDA device ordinal this decode session targets, if any.
    ///
    /// An unspecified index defaults to ordinal 0 (matching the load path,
    /// which passes `index.unwrap_or(0)` to the CUDA execution provider).
    /// Returns `None` for non-CUDA devices. Used to resolve fractional VRAM
    /// limits against the device's *real* total memory instead of the
    /// provisional capacity constant.
    #[must_use]
    pub fn cuda_index(&self) -> Option<u32> {
        match self {
            NativeDecodeDevice::Cuda { index } => Some(index.unwrap_or(0)),
            NativeDecodeDevice::Cpu
            | NativeDecodeDevice::HybridExperts { .. }
            | NativeDecodeDevice::Plugin { .. }
            | NativeDecodeDevice::TrustedDevicePlugin(_) => None,
        }
    }

    /// Whether bare GGUF graph import can admit original keyed mappings and
    /// run directly on this decode device in the current build.
    #[cfg(feature = "native-backend")]
    #[must_use]
    pub(crate) fn supports_bare_gguf_import(&self) -> bool {
        match self {
            NativeDecodeDevice::Cpu
            | NativeDecodeDevice::HybridExperts { .. }
            | NativeDecodeDevice::Plugin { .. } => true,
            NativeDecodeDevice::Cuda { .. } => cfg!(feature = "native-cuda"),
            NativeDecodeDevice::TrustedDevicePlugin(_) => false,
        }
    }

    /// Whether this decode session route supplies the host-bound `valid_tokens`
    /// step input used by padded recurrent/QSA prefill buckets.
    #[cfg(feature = "native-backend")]
    #[must_use]
    pub(crate) fn admits_host_valid_tokens(&self) -> bool {
        match self {
            NativeDecodeDevice::Cpu
            | NativeDecodeDevice::HybridExperts { .. }
            | NativeDecodeDevice::Plugin { .. } => true,
            NativeDecodeDevice::Cuda { .. } | NativeDecodeDevice::TrustedDevicePlugin(_) => false,
        }
    }
}

/// Compile expert bodies against the same CPU Host owner used by the enclosing
/// graph. Exported complete expert programs use a strict target. When requested,
/// an enclosing plugin also claims supported graph partitions and delegates the
/// remainder to that CPU provider. Expert target refusal never retries on CPU.
#[cfg(feature = "native-backend")]
pub(crate) fn hybrid_expert_execution_provider(
    device: &NativeDecodeDevice,
    cpu: std::sync::Arc<onnx_runtime_ep_cpu::CpuExecutionProvider>,
) -> anyhow::Result<(
    std::sync::Arc<dyn onnx_runtime_ep_api::ExecutionProvider>,
    std::sync::Arc<onnx_runtime_ep_api::resources::ExecutionResources>,
)> {
    use anyhow::Context;
    let NativeDecodeDevice::HybridExperts {
        library,
        registration_name,
        provider_name,
        device_label,
        host_arenas,
        cache,
        offload_graph,
        session_options,
    } = device
    else {
        anyhow::bail!(
            "hybrid expert preparation requires NativeDecodeDevice::HybridExperts; retain the selected explicit device"
        );
    };
    validate_hybrid_expert_configuration(device)?;
    let resources = prepare_plugin_host_resources(
        cpu.as_ref(), library, Some(NativePluginHostResources::Arenas(*host_arenas)),
    )?
        .context("hybrid expert placement requires actual plugin Host arenas and original mapped-source funding")?;
    let min_net_score = onnx_genai_runtime_config::runtime_config().plugin_fusion_min_net_score;
    let target = onnx_runtime_session::PluginExecutionProvider::new(
        onnx_runtime_session::plugin_interop::NativePluginSpec::host(
            library.clone(),
            registration_name.clone(),
            provider_name.clone(),
            device_label.clone(),
            session_options.clone(),
            onnx_runtime_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        cpu.clone(),
    )
    .map(|ep| ep.with_fusion_min_net_score(min_net_score))
    .with_context(|| format!("initialize strict hybrid expert target {provider_name:?} on {device_label:?} from '{}'", library.display()))?;
    let provider = cpu
        .fork_with_all_expert_body_provider(
            std::sync::Arc::new(target),
            onnx_runtime_ep_api::ExpertPlacementPolicy::Cached(*cache),
        )
        .context("install target expert cache on the original CPU execution provider")?;
    let provider: std::sync::Arc<dyn onnx_runtime_ep_api::ExecutionProvider> = if *offload_graph {
        std::sync::Arc::new(
            onnx_runtime_session::PluginExecutionProvider::new(
                onnx_runtime_session::plugin_interop::NativePluginSpec::host(
                    library.clone(),
                    registration_name.clone(),
                    provider_name.clone(),
                    device_label.clone(),
                    session_options.clone(),
                    onnx_runtime_session::plugin_interop::HostPluginPlacement::AllowCpuFallback,
                )?,
                provider,
            )
            .map(|ep| ep.with_fusion_min_net_score(min_net_score))
            .with_context(|| format!(
                "initialize graph offload for hybrid target {provider_name:?} on {device_label:?} from '{}'",
                library.display()
            ))?,
        )
    } else {
        provider
    };
    Ok((provider, std::sync::Arc::new(resources)))
}

#[cfg(any(feature = "native-backend", test))]
pub(crate) fn validate_hybrid_expert_configuration(
    device: &NativeDecodeDevice,
) -> anyhow::Result<()> {
    let NativeDecodeDevice::HybridExperts {
        library,
        provider_name,
        device_label,
        ..
    } = device
    else {
        return Ok(());
    };
    anyhow::ensure!(
        !library.as_os_str().is_empty() && library.is_file(),
        "hybrid expert target plugin library '{}' is missing; configure a loadable tensor-body plugin before loading the model",
        library.display()
    );
    anyhow::ensure!(
        !provider_name.trim().is_empty() && !device_label.trim().is_empty(),
        "hybrid expert provider_name {provider_name:?} and device_label {device_label:?} must be nonempty; specify the selected plugin's actual provider and device"
    );
    Ok(())
}

/// Build the explicit `onnx-runtime-session` runtime policy from `RuntimeConfig`.
#[cfg(feature = "native-backend")]
pub(crate) fn session_runtime_policy() -> onnx_runtime_session::SessionRuntimePolicy {
    let config = onnx_genai_runtime_config::runtime_config();
    onnx_runtime_session::SessionRuntimePolicy::default()
        .with_require_cuda(config.require_cuda)
        .with_log_growing_symbols(config.log_growing_symbols)
}

/// Construct the Session bridge with the same placement policy for decoder
/// and workflow components.
#[cfg(feature = "native-backend")]
pub(crate) fn plugin_execution_provider(
    library: std::path::PathBuf,
    registration_name: Option<String>,
    provider_name: String,
    require_full_graph: bool,
    cpu: std::sync::Arc<dyn onnx_runtime_ep_api::ExecutionProvider>,
    session_options: onnx_runtime_ep_api::abi::PluginSessionOptions,
) -> onnx_runtime_ep_api::Result<onnx_runtime_session::PluginExecutionProvider> {
    use onnx_runtime_session::plugin_interop::HostPluginPlacement;
    let min_net_score = onnx_genai_runtime_config::runtime_config().plugin_fusion_min_net_score;
    onnx_runtime_session::PluginExecutionProvider::new(
        onnx_runtime_session::plugin_interop::NativePluginSpec::host(
            library,
            registration_name,
            provider_name.clone(),
            provider_name,
            session_options,
            if require_full_graph {
                HostPluginPlacement::Exclusive
            } else {
                HostPluginPlacement::AllowCpuFallback
            },
        )?,
        cpu,
    )
    .map(|ep| ep.with_fusion_min_net_score(min_net_score))
}

#[cfg(feature = "native-backend")]
pub(crate) fn plugin_host_funding(
    cpu: &dyn onnx_runtime_ep_api::ExecutionProvider,
) -> anyhow::Result<(
    &onnx_runtime_ep_api::resources::ResourceDomain,
    onnx_runtime_ep_api::resources::ResourceFunding,
)> {
    use anyhow::Context;
    use onnx_runtime_memory_api::DeviceKey;
    let domain = cpu.resource_domain().context("native plugin Host resources require governed CPU Host resources; supply the Engine's actual Host resources or leave plugin_host_resources unset for unscoped execution")?;
    let funding = domain.funding(DeviceKey::HOST).context("native plugin Host resources require the same model domain's actual Host funding; register its original Host authority before loading")?;
    if let Some(proof) = cpu.host_payload_funding() {
        anyhow::ensure!(
            funding.matches_host_payload(&proof),
            "explicit plugin arenas and CPU Host payloads require the same actual process manager and Host authority; bind the provider's original governed resources before loading"
        );
    }
    Ok((domain, funding))
}

/// Prepare a plugin's explicit retained capacity before model compilation.
/// The unscoped path must not install an empty envelope: resource-enabled
/// plugins interpret envelope presence as requiring their native scopes.
#[cfg(feature = "native-backend")]
pub(crate) fn prepare_plugin_host_resources(
    cpu: &dyn onnx_runtime_ep_api::ExecutionProvider,
    library: &std::path::Path,
    selection: Option<NativePluginHostResources>,
) -> anyhow::Result<Option<onnx_runtime_ep_api::resources::ExecutionResources>> {
    use anyhow::Context;
    use onnx_runtime_ep_api::{
        abi::native_arena::NativeArenaFactory,
        resources::{ExecutionResources, ResourceClass},
    };
    let Some(selection) = selection else {
        return Ok(None);
    };
    let (domain, funding) = plugin_host_funding(cpu)?;
    let NativePluginHostResources::Arenas(capacities) = selection else {
        return Ok(Some(ExecutionResources::new(domain.clone(), vec![])?));
    };
    let factory = NativeArenaFactory::load(library).with_context(||format!("load native arena factory from plugin '{}'; select a resource-enabled plugin exporting nxrt_get_native_arena_factory", library.display()))?;
    let scopes = factory.prepare_scopes(&funding, &[
        (ResourceClass::Weights, capacities.weights),
        (ResourceClass::SessionWorkspace, capacities.session_workspace),
        (ResourceClass::StepWorkspace, capacities.step_workspace),
    ]).with_context(|| format!("prepare plugin Host arena group from '{}'; reduce the required minima or make actual Host capacity available", library.display()))?;
    Ok(Some(ExecutionResources::new(domain.clone(), scopes)?))
}

#[cfg(all(test, feature = "native-backend"))]
mod tests {
    use super::*;
    use onnx_runtime_ep_cpu::{CpuExecutionProvider, CpuMemoryResources, backend::CpuBackend};

    #[test]
    fn native_plugin_requires_exclusive_claim_only_in_strict_mode() {
        use onnx_runtime_ep_api::ExecutionProvider;
        use std::sync::Arc;

        let cpu: Arc<dyn ExecutionProvider> = Arc::new(CpuExecutionProvider::new().unwrap());
        for require_full_graph in [false, true] {
            let provider = plugin_execution_provider(
                "unused-plugin-library".into(),
                Some("test-plugin".into()),
                "plugin".into(),
                require_full_graph,
                Arc::clone(&cpu),
                Default::default(),
            )
            .unwrap();
            assert_eq!(
                provider.requires_exclusive_graph_claim(),
                require_full_graph
            );
        }
    }

    #[test]
    fn unscoped_plugin_never_requires_funding_or_loads_a_factory() {
        let cpu = CpuExecutionProvider::with_resources_and_backend(
            CpuMemoryResources::default(),
            CpuBackend::Generic,
        );
        let missing = std::path::Path::new("/nonexistent/nxrt-arena-plugin.dylib");
        assert!(
            prepare_plugin_host_resources(&cpu, missing, None)
                .unwrap()
                .is_none()
        );
        let result = prepare_plugin_host_resources(
            &cpu,
            missing,
            Some(NativePluginHostResources::Arenas(
                NativePluginHostArenaCapacities {
                    weights: onnx_runtime_ep_api::CapacityRange::exact(64),
                    session_workspace: onnx_runtime_ep_api::CapacityRange::exact(64),
                    step_workspace: onnx_runtime_ep_api::CapacityRange::exact(64),
                },
            )),
        );
        let Err(error) = result else {
            panic!("ungoverned resources must never invent funding");
        };
        assert!(
            error.to_string().contains("governed CPU Host resources"),
            "{error:#}"
        );
    }
    #[test]
    fn governed_plugin_reports_missing_native_factory_at_cold_preparation() {
        use onnx_runtime_memory_api::DeviceKey;
        use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
        use std::sync::Arc;
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024,
            0,
        )));
        let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books).unwrap();
        let cpu = CpuExecutionProvider::with_resources_and_backend(
            CpuMemoryResources::default()
                .with_buffer_memory(memory)
                .unwrap(),
            CpuBackend::Generic,
        );
        let missing = std::path::Path::new("/nonexistent/nxrt-arena-plugin.dylib");
        let sources = prepare_plugin_host_resources(
            &cpu,
            missing,
            Some(NativePluginHostResources::MappedWeights),
        )
        .unwrap()
        .expect("mapped weights require the existing Host resource envelope");
        assert!(sources.uses_domain(plugin_host_funding(&cpu).unwrap().0));
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
        let result = prepare_plugin_host_resources(
            &cpu,
            missing,
            Some(NativePluginHostResources::Arenas(
                NativePluginHostArenaCapacities {
                    weights: onnx_runtime_ep_api::CapacityRange::exact(64),
                    session_workspace: onnx_runtime_ep_api::CapacityRange::exact(64),
                    step_workspace: onnx_runtime_ep_api::CapacityRange::exact(64),
                },
            )),
        );
        let Err(error) = result else {
            panic!("an unavailable native factory must abort cold preparation");
        };
        assert!(
            error.to_string().contains("native arena factory"),
            "{error:#}"
        );
    }
}
