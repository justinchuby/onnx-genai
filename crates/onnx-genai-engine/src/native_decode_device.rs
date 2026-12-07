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

/// Explicit retained Host capacities for one native plugin session.
///
/// The selected plugin rounds and admits each actual arena at cold load time.
/// Cloning this configuration prepares independent arenas for each new session;
/// it does not share backing or create another memory budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NativePluginHostArenaCapacities {
    pub weights: u64,
    pub session_workspace: u64,
    pub step_workspace: u64,
}

/// Device requested for a native decode session.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum NativeDecodeDevice {
    #[default]
    Cpu,
    Cuda {
        index: Option<u32>,
    },
    Plugin {
        library: std::path::PathBuf,
        registration_name: Option<String>,
        provider_name: String,
        /// Require every executable node to be admitted by the selected plugin.
        require_full_graph: bool,
        /// None preserves the plugin's existing unscoped execution path.
        /// Some requires actual governed Host resources and all three arenas.
        host_arenas: Option<NativePluginHostArenaCapacities>,
    },
}

impl NativeDecodeDevice {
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
            NativeDecodeDevice::Cpu | NativeDecodeDevice::Plugin { .. } => None,
        }
    }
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
) -> onnx_runtime_ep_api::Result<onnx_runtime_session::PluginExecutionProvider> {
    let provider = onnx_runtime_session::PluginExecutionProvider::new(
        library,
        registration_name,
        provider_name.clone(),
        provider_name,
        cpu,
    )?;
    Ok(if require_full_graph {
        provider.without_cpu_fallback()
    } else {
        provider
    })
}

/// Prepare a plugin's explicit retained capacity before model compilation.
/// The unscoped path must not install an empty envelope: resource-enabled
/// plugins interpret envelope presence as requiring their native scopes.
#[cfg(feature = "native-backend")]
pub(crate) fn prepare_plugin_host_arenas(
    cpu: &dyn onnx_runtime_ep_api::ExecutionProvider,
    library: &std::path::Path,
    capacities: Option<NativePluginHostArenaCapacities>,
) -> anyhow::Result<Option<onnx_runtime_ep_api::resources::ExecutionResources>> {
    use anyhow::Context;
    use onnx_runtime_ep_api::{
        abi::native_arena::NativeArenaFactory,
        resources::{ExecutionResources, ResourceClass},
    };
    use onnx_runtime_memory_api::DeviceKey;
    let Some(capacities) = capacities else {
        return Ok(None);
    };
    let domain = cpu.resource_domain().context("explicit native plugin Host arenas require governed CPU Host resources; supply the Engine's actual Host resources or leave host_arenas unset for unscoped execution")?;
    let funding = domain.funding(DeviceKey::HOST).context("explicit native plugin arenas require the same model domain's actual Host funding; register its original Host authority before loading")?;
    if let Some(proof) = cpu.host_payload_funding() {
        anyhow::ensure!(
            funding.matches_host_payload(&proof),
            "explicit plugin arenas and CPU Host payloads require the same actual process manager and Host authority; bind the provider's original governed resources before loading"
        );
    }
    let factory = NativeArenaFactory::load(library).with_context(||format!("load native arena factory from plugin '{}'; select a resource-enabled plugin exporting nxrt_get_native_arena_factory", library.display()))?;
    let mut scopes = Vec::with_capacity(3);
    for (class, requested) in [
        (ResourceClass::Weights, capacities.weights),
        (
            ResourceClass::SessionWorkspace,
            capacities.session_workspace,
        ),
        (ResourceClass::StepWorkspace, capacities.step_workspace),
    ] {
        scopes.push(factory.prepare_scope(&funding, class, requested).with_context(||format!("prepare plugin {class:?} Host arena ({requested} requested bytes) from '{}'; check the selected native factory and available actual Host capacity before loading the model", library.display()))?);
    }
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
                Some("ml_drift:metal".into()),
                "metal".into(),
                require_full_graph,
                Arc::clone(&cpu),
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
            prepare_plugin_host_arenas(&cpu, missing, None)
                .unwrap()
                .is_none()
        );
        let result = prepare_plugin_host_arenas(
            &cpu,
            missing,
            Some(NativePluginHostArenaCapacities {
                weights: 64,
                session_workspace: 64,
                step_workspace: 64,
            }),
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
        let result = prepare_plugin_host_arenas(
            &cpu,
            std::path::Path::new("/nonexistent/nxrt-arena-plugin.dylib"),
            Some(NativePluginHostArenaCapacities {
                weights: 64,
                session_workspace: 64,
                step_workspace: 64,
            }),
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
