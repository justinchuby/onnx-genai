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
    /// Strict Device execution for static, stateless workflow components only.
    TrustedDevicePlugin(TrustedDevicePlugin),
}

/// An explicitly trusted plugin configuration for synchronous Device execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrustedDevicePlugin {
    library: std::path::PathBuf,
    registration_name: Option<String>,
    provider_name: String,
    device_label: String,
    session_options: onnx_runtime_ep_api::abi::PluginSessionOptions,
    empty_enumeration: bool,
    explicit_device_extents: bool,
    governed_device: Option<onnx_runtime_ep_api::abi::GovernedDeviceMemory>,
}

impl TrustedDevicePlugin {
    /// Bind a trusted image and its options to one Device profile.
    ///
    /// # Safety
    /// The image loaded from `library` must be trusted for the lifetime of this
    /// configuration and its clones. All invocation work must be ordered before
    /// the supplied stream's flush (if applicable) and synchronous readback.
    /// No detached work may retain boundary allocations or compute state past
    /// readback. These guarantees must hold for the selected registration,
    /// device and options.
    pub unsafe fn new(
        library: std::path::PathBuf,
        registration_name: Option<String>,
        provider_name: String,
        device_label: String,
        session_options: onnx_runtime_ep_api::abi::PluginSessionOptions,
        empty_enumeration: bool,
    ) -> Self {
        Self {
            library,
            registration_name,
            provider_name,
            device_label,
            session_options,
            empty_enumeration,
            explicit_device_extents: false,
            governed_device: None,
        }
    }

    /// Allow authored append-growing state to use symbolic Device geometry.
    ///
    /// # Safety
    /// The selected plugin must compile symbolic boundaries and validate concrete
    /// output shapes before writing, as required by the explicit Device ABI.
    pub unsafe fn with_explicit_device_extents(mut self) -> Self {
        self.explicit_device_extents = true;
        self
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn explicit_device_extents(&self) -> bool {
        self.explicit_device_extents
    }

    /// Require a Native factory funded by this explicitly bound host authority.
    pub fn require_governed_factory(
        mut self,
        memory: onnx_runtime_ep_api::abi::GovernedDeviceMemory,
    ) -> Self {
        self.governed_device = Some(memory);
        self
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn provider_name(&self) -> &str {
        &self.provider_name
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn library(&self) -> &std::path::Path {
        &self.library
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn execution_provider(
        &self,
        cpu: std::sync::Arc<dyn onnx_runtime_ep_api::ExecutionProvider>,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_session::PluginExecutionProvider> {
        // SAFETY: Only the unsafe constructor can mint this immutable configuration.
        let provider = unsafe {
            onnx_runtime_session::PluginExecutionProvider::new_trusted_device(
                self.library.clone(),
                self.registration_name.clone(),
                self.provider_name.clone(),
                self.device_label.clone(),
                cpu,
                self.session_options.clone(),
                self.empty_enumeration,
            )
        }?;
        match &self.governed_device {
            Some(memory) => provider.require_governed_factory(memory.clone()),
            None => Ok(provider),
        }
    }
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
    let target = onnx_runtime_session::PluginExecutionProvider::new(
        library.clone(),
        registration_name.clone(),
        provider_name.clone(),
        device_label.clone(),
        cpu.clone(),
        session_options.clone(),
    ).with_context(|| format!("initialize strict hybrid expert target {provider_name:?} on {device_label:?} from '{}'", library.display()))?
        .without_cpu_fallback();
    let provider = cpu
        .fork_with_all_expert_body_provider(
            std::sync::Arc::new(target),
            onnx_runtime_ep_api::ExpertPlacementPolicy::Cached(*cache),
        )
        .context("install target expert cache on the original CPU execution provider")?;
    let provider: std::sync::Arc<dyn onnx_runtime_ep_api::ExecutionProvider> = if *offload_graph {
        std::sync::Arc::new(
            onnx_runtime_session::PluginExecutionProvider::new(
                library.clone(),
                registration_name.clone(),
                provider_name.clone(),
                device_label.clone(),
                provider,
                session_options.clone(),
            ).with_context(|| format!(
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
    let provider = onnx_runtime_session::PluginExecutionProvider::new(
        library,
        registration_name,
        provider_name.clone(),
        provider_name,
        cpu,
        session_options,
    )?;
    Ok(if require_full_graph {
        provider.without_cpu_fallback()
    } else {
        provider
    })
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
                Some("ml_drift:metal".into()),
                "metal".into(),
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
    #[ignore = "requires a built Drift Metal plugin and backend library"]
    fn engine_external_kv_runs_declared_workflow_and_releases_scheduler() -> anyhow::Result<()> {
        use crate::{
            Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest,
            NativeDecodeExtent, NativeExternalKvDecoder,
        };
        use onnx_runtime_ep_api::abi::shared_tensor::PluginSharedTensor;
        use prost::Message;

        let plugin = std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN")
            .ok_or_else(|| anyhow::anyhow!("set NXRT_ML_DRIFT_TEST_PLUGIN to the Drift plugin"))?;
        let plugin_path = std::path::Path::new(&plugin);
        let cpu: std::sync::Arc<dyn onnx_runtime_ep_api::ExecutionProvider> =
            std::sync::Arc::new(CpuExecutionProvider::new()?);
        let selected_provider = |registration: &str| {
            plugin_execution_provider(
                plugin_path.to_path_buf(),
                Some(registration.into()),
                "ml_drift".into(),
                true,
                cpu.clone(),
                Default::default(),
            )
        };
        let allocator = selected_provider("ml_drift:metal")?
            .shared_tensor_allocator()?
            .expect("the selected Metal registration must expose shared tensors");
        let mismatch = selected_provider("ml_drift:opencl")?.shared_tensor_allocator();
        assert!(
            mismatch
                .err()
                .expect("reject backend mismatch")
                .to_string()
                .contains("points to 'metal'")
        );
        assert!(
            allocator
                .allocate(onnx_runtime_ir::DataType::Int64, &[1])
                .err()
                .expect("reject unsupported storage")
                .to_string()
                .contains("dense FP32")
        );
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        let package = tempfile::tempdir()?;
        let model = package.path().join("model.onnx");
        let source = std::fs::read_to_string(fixture.join("model.onnx.textproto"))?;
        std::fs::write(
            &model,
            onnx_std::textproto::from_textproto(&source)?
                .to_proto()?
                .encode_to_vec(),
        )?;
        let metadata = std::fs::read_to_string(fixture.join("inference_metadata.yaml"))?
            .replace("artifact: model.onnx.textproto", "artifact: model.onnx");
        std::fs::write(package.path().join("inference_metadata.yaml"), metadata)?;
        std::fs::copy(
            fixture.join("tokenizer.json"),
            package.path().join("tokenizer.json"),
        )?;
        let mut engine = Engine::from_dir(
            package.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        let decoder_parts = || {
            let kv_inputs = vec![
                "past_key_values.0.key".into(),
                "past_key_values.0.value".into(),
            ];
            let kv_outputs = vec!["present.0.key".into(), "present.0.value".into()];
            let mut axes = vec![
                ("input_ids".into(), 1, NativeDecodeExtent::Query),
                ("position_ids".into(), 1, NativeDecodeExtent::Query),
                ("attention_mask".into(), 1, NativeDecodeExtent::QueryAndPast),
            ];
            for (past, present) in kv_inputs.iter().zip(&kv_outputs) {
                axes.push((String::clone(past), 2, NativeDecodeExtent::Past));
                axes.push((String::clone(present), 2, NativeDecodeExtent::QueryAndPast));
            }
            let dimensions = axes
                .iter()
                .map(|(name, _, _)| (name.clone(), 0, 1))
                .collect();
            (
                NativeDecodeDevice::Plugin {
                    library: plugin.clone().into(),
                    registration_name: Some("ml_drift:metal".into()),
                    session_options: Default::default(),
                    provider_name: "metal".into(),
                    require_full_graph: true,
                    dimension_overrides: dimensions,
                    plugin_host_resources: None,
                },
                onnx_genai_metadata::DecoderAbi {
                    token_input: Some("input_ids".into()),
                    position_ids_input: Some("position_ids".into()),
                    attention_mask_input: Some("attention_mask".into()),
                    logits_output: Some("logits".into()),
                    kv_inputs: Some(kv_inputs),
                    kv_outputs: Some(kv_outputs),
                    ..Default::default()
                },
                axes,
            )
        };
        let make_decoder = || {
            let (device, abi, axes) = decoder_parts();
            NativeExternalKvDecoder::new(model.clone(), device, abi, axes)
        };
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
        request.options.greedy = true;
        request.options.max_new_tokens = 3;
        request.options.stop_on_eos = false;
        let error = engine
            .generate_with_external_kv(
                request.clone(),
                make_decoder()?,
                |_, _| -> anyhow::Result<PluginSharedTensor> {
                    anyhow::bail!("injected KV allocation error")
                },
                None,
            )
            .expect_err("allocation error must reach the caller");
        assert!(
            format!("{error:#}").contains("injected KV allocation error"),
            "{error:#}"
        );
        assert_eq!(engine.scheduler.running_count(), 0);

        let cache_lengths = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let lengths = cache_lengths.clone();
        let decoder = make_decoder()?.with_profile_cache(std::num::NonZeroUsize::new(3).unwrap());
        let probe = decoder.request_factory()();
        let inspect = decoder.request_factory();
        let idle_at_allocate = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let idle = idle_at_allocate.clone();
        engine.configure_external_kv(decoder, move |dtype, shape| {
            assert_eq!(dtype, onnx_runtime_ir::DataType::Float32);
            lengths.lock().unwrap().push(shape[2]);
            idle.lock().unwrap().push(inspect().idle_profiles());
            Ok(allocator.allocate(dtype, shape)?)
        })?;
        let mut events = Vec::new();
        let mut admissions = 0;
        let result = engine.generate_with_callbacks(
            request.clone(),
            Some(&mut || admissions += 1),
            Some(&mut |event| {
                events.push(event.token_id);
                Ok(())
            }),
        )?;
        assert_eq!(admissions, 1);
        assert_eq!(result.token_ids, vec![1, 1, 1]);
        assert_eq!(events, result.token_ids);
        assert_eq!(*cache_lengths.lock().unwrap(), [1, 1, 2, 2, 3, 3]);
        assert_eq!(engine.scheduler.running_count(), 0);

        assert_eq!(probe.idle_profiles(), [(1, 0), (1, 1), (1, 2)]);
        idle_at_allocate.lock().unwrap().clear();
        assert_eq!(
            engine.generate(request.clone())?.token_ids,
            result.token_ids
        );
        assert_eq!(
            idle_at_allocate.lock().unwrap()[0],
            [(1, 1), (1, 2)],
            "the next request checks out the existing prefill executor before allocation"
        );
        assert_eq!(probe.idle_profiles(), [(1, 0), (1, 1), (1, 2)]);

        let (device, _, axes) = decoder_parts();
        let unsupported = Engine::from_dir(
            package.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                native_shared_kv_axes: Some(axes.clone()),
                ..Default::default()
            },
        )
        .err()
        .expect("CPU must reject requested device-owned KV");
        assert!(format!("{unsupported:#}").contains("requires a native plugin"));
        let mut loaded = Engine::from_dir(
            package.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(device),
                native_shared_kv_axes: Some(axes),
                ..Default::default()
            },
        )?;
        assert!(loaded.external_kv_request.is_some());
        assert_eq!(
            loaded.generate(request.clone())?.token_ids,
            result.token_ids
        );
        assert_eq!(loaded.scheduler.running_count(), 0);
        drop(loaded);

        let (device, abi, axes) = decoder_parts();
        engine.configure_plugin_shared_kv(device, abi, axes, None)?;
        // A configured Engine has already admitted the graph and its immutable weights.
        std::fs::rename(&model, package.path().join("admitted-model.onnx"))?;
        let second = engine.generate(request)?;
        assert_eq!(second.token_ids, result.token_ids);
        assert_eq!(
            *cache_lengths.lock().unwrap(),
            [1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3]
        );
        assert_eq!(engine.scheduler.running_count(), 0);
        Ok(())
    }

    fn check_smol_engine_package(
        model: &std::path::Path,
        tokenizer: &std::path::Path,
        device: NativeDecodeDevice,
        abi: &onnx_genai_metadata::DecoderAbi,
        axes: Vec<(String, usize, crate::NativeDecodeExtent)>,
        prompt: &[crate::TokenId],
        expected: &[crate::TokenId],
    ) -> anyhow::Result<()> {
        use anyhow::Context;
        use onnx_genai_metadata::{
            ComponentImplementation,
            decoder_workflow::{DecoderFacts, decoder_workflow},
        };

        let package = tempfile::tempdir()?;
        let artifact = "decoder.onnx";
        let destination = package.path().join(artifact);
        if std::fs::hard_link(model, &destination).is_err() {
            std::fs::copy(model, &destination)
                .context("copy SmolLM2 ONNX into the test package")?;
        }
        std::fs::copy(tokenizer, package.path().join("tokenizer.json"))
            .context("copy the pinned SmolLM2 tokenizer into the test package")?;
        let workflow = decoder_workflow(
            abi,
            ComponentImplementation::Onnx {
                artifact: artifact.into(),
            },
            &DecoderFacts {
                max_sequence_length: None,
                port_contracts: crate::graph_port_contracts(
                    &destination,
                    &onnx_runtime_loader::OnnxLoadLimits::default(),
                )?,
            },
        )?;
        let metadata = serde_yaml::to_string(&serde_json::json!({
            "pipeline": { "workflow": workflow },
        }))?;
        std::fs::write(package.path().join("inference_metadata.yaml"), metadata)?;

        let mut cases = vec![("Drift Metal", device, Some(axes))];
        if let Some(mlx) = std::env::var_os("NXRT_ML_DRIFT_TEST_MLX_PLUGIN") {
            cases.push((
                "MLX",
                NativeDecodeDevice::Plugin {
                    library: mlx.into(),
                    registration_name: None,
                    session_options: Default::default(),
                    provider_name: "mlx".into(),
                    require_full_graph: true,
                    dimension_overrides: Vec::new(),
                    plugin_host_resources: None,
                },
                None,
            ));
        }

        for (name, device, axes) in cases {
            let profile_cache = axes
                .as_ref()
                .and_then(|_| std::num::NonZeroUsize::new(expected.len()));
            let mut engine = crate::Engine::from_dir(
                package.path(),
                crate::EngineConfig {
                    decode_backend: crate::EngineDecodeBackend::Native,
                    native_device: Some(device),
                    native_shared_kv_axes: axes,
                    native_shared_kv_profile_cache: profile_cache,
                    ..Default::default()
                },
            )
            .with_context(|| format!("load the SmolLM2 package through strict {name}"))?;
            let graph = engine
                .native_session
                .as_ref()
                .context("Engine must hold its native decoder")?
                .compiled_graph();
            assert_eq!(
                graph.nodes.len(),
                1,
                "{name} must claim the decoder in full"
            );
            assert_eq!(
                graph.nodes.values().next().unwrap().op_type,
                "NativePluginFused"
            );
            let mut request =
                crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(prompt.to_vec()));
            request.options.greedy = true;
            request.options.stop_on_eos = false;
            request.options.cold_start = true;
            request.options.max_new_tokens = expected.len();
            let start = std::time::Instant::now();
            let output = engine.generate(request.clone()).with_context(|| {
                format!("generate SmolLM2 through standard Engine and strict {name}")
            })?;
            let elapsed = start.elapsed();
            assert_eq!(output.token_ids, expected, "{name} greedy parity");
            assert_eq!(engine.scheduler.running_count(), 0);
            println!(
                "{name} Engine SmolLM2 tokens {:?}; request {:.3} ms; timings {:?}",
                output.token_ids,
                elapsed.as_secs_f64() * 1000.0,
                output.timings,
            );
            if profile_cache.is_some() {
                let start = std::time::Instant::now();
                let warm = engine
                    .generate(request)
                    .context("generate with resident Drift profiles")?;
                assert_eq!(warm.token_ids, expected);
                assert_eq!(warm.prefix_cache_hit_len, 0);
                println!(
                    "{name} Engine SmolLM2 with cached profiles: request {:.3} ms; timings {:?}",
                    start.elapsed().as_secs_f64() * 1000.0,
                    warm.timings
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the SmolLM2 ONNX export, a Drift plugin, and a configured backend"]
    fn drift_native_decoder_runs_prefill_and_cached_decode() -> anyhow::Result<()> {
        use crate::NativeDecodeSession;
        use crate::native_decode::{NativeDecodeExtent, NativeExternalKvDecoder};
        use onnx_runtime_ep_drift_plugin::shared_tensor::SharedBackend;
        use onnx_runtime_ir::DataType;

        let model = std::env::var("NXRT_ML_DRIFT_TEST_DECODER")?;
        let plugin = std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").ok_or_else(|| {
            anyhow::anyhow!("set NXRT_ML_DRIFT_TEST_PLUGIN to the built Drift plugin")
        })?;
        let backend = std::env::var("NXRT_ML_DRIFT_TEST_DEVICE").unwrap_or_else(|_| "metal".into());
        let device = match backend.as_str() {
            "metal" => onnx_runtime_ir::DeviceType::Mlx,
            "webgpu" => onnx_runtime_ir::DeviceType::WebGpu,
            "opencl" | "opengl_es" => onnx_runtime_ir::DeviceType::Custom(0),
            _ => anyhow::bail!("unsupported NXRT_ML_DRIFT_TEST_DEVICE {backend:?}"),
        };
        let shared_backend = if std::env::var("NXRT_ML_DRIFT_TEST_SHARED_KV").as_deref() == Ok("1")
        {
            anyhow::ensure!(
                backend == "metal",
                "shared KV hardware check requires the Metal backend"
            );
            let path = std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY").ok_or_else(|| {
                anyhow::anyhow!("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the Metal backend")
            })?;
            // SAFETY: this is the same trusted backend selected by the test plugin.
            Some(unsafe { SharedBackend::load(std::path::Path::new(&path)) }?)
        } else {
            None
        };
        let tokens = [1, 42, 314, 209, 15, 7, 91, 12];
        let mut ports = Vec::new();
        let mut kv_ports = Vec::new();
        {
            let (graph, _) = onnx_runtime_loader::load_model_with_weights(
                std::path::Path::new(&model),
                &onnx_runtime_loader::OnnxLoadLimits::default(),
            )?;
            for &id in graph.inputs.iter().chain(&graph.outputs) {
                if graph.initializers.contains_key(&id) {
                    continue;
                }
                let port = graph.value(id).name.as_deref().unwrap_or_default();
                let (axis, extent) = match port {
                    "input_ids" | "position_ids" | "logits" => (1, NativeDecodeExtent::Query),
                    "attention_mask" => (1, NativeDecodeExtent::QueryAndPast),
                    name if name.starts_with("past_key_values.") => {
                        let suffix = name.strip_prefix("past_key_values.").unwrap();
                        kv_ports.push((name.to_string(), format!("present.{suffix}")));
                        (2, NativeDecodeExtent::Past)
                    }
                    name if name.starts_with("present.") => (2, NativeDecodeExtent::QueryAndPast),
                    _ => anyhow::bail!("unexpected SmolLM2 test port {port:?}"),
                };
                ports.push((port.to_string(), axis, extent));
            }
        }
        let (kv_inputs, kv_outputs) = kv_ports.into_iter().unzip();
        let abi = onnx_genai_metadata::DecoderAbi {
            token_input: Some("input_ids".into()),
            attention_mask_input: Some("attention_mask".into()),
            position_ids_input: Some("position_ids".into()),
            logits_output: Some("logits".into()),
            kv_inputs: Some(kv_inputs),
            kv_outputs: Some(kv_outputs),
            ..Default::default()
        };
        use onnx_runtime_memory_api::DeviceKey;
        use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
        use std::sync::Arc;
        let manager = ProcessMemoryManager::new()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            256 * 1024 * 1024,
            0,
        )));
        let scope = crate::ProcessorAllocationScope::external_host(books, &manager)?;
        let template = NativeDecodeDevice::Plugin {
            library: plugin.into(),
            registration_name: Some(format!("ml_drift:{backend}")),
            session_options: Default::default(),
            provider_name: backend.clone(),
            require_full_graph: true,
            dimension_overrides: ports
                .iter()
                .map(|(port, _, _)| (port.clone(), 0, 1))
                .collect(),
            plugin_host_resources: None,
        };
        let mut external = if shared_backend.is_some() {
            Some(NativeExternalKvDecoder::new(
                model.clone().into(),
                template.clone(),
                abi.clone(),
                ports.clone(),
            )?)
        } else {
            None
        };
        let load = |query: usize, past: usize| -> anyhow::Result<NativeDecodeSession> {
            let dimension_overrides = ports
                .iter()
                .flat_map(|(port, axis, extent)| {
                    let length = match extent {
                        NativeDecodeExtent::Query => query,
                        NativeDecodeExtent::Past => past,
                        NativeDecodeExtent::QueryAndPast => query + past,
                    };
                    [(port.clone(), 0, 1), (port.clone(), *axis, length)]
                })
                .collect();
            let mut decoder = NativeDecodeSession::load_with_io(
                &model,
                {
                    let mut selected = template.clone();
                    if let NativeDecodeDevice::Plugin {
                        dimension_overrides: dims,
                        ..
                    } = &mut selected
                    {
                        *dims = dimension_overrides;
                    }
                    selected
                },
                Some(&abi),
                None,
            )?;
            let graph = decoder.compiled_graph();
            assert_eq!(graph.nodes.len(), 1);
            let node = graph.nodes.values().next().unwrap();
            assert_eq!(node.op_type, "NativePluginFused");
            let placement = node.device.expect("Drift partition placement");
            // The registration also verifies the native backend name.
            assert_eq!(placement.device_type, device);
            decoder.bind_semantic_payload_scope(scope.clone())?;
            Ok(decoder)
        };
        let argmax = |row: &[f32]| {
            row.iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(token, _)| token)
        };
        let mut reference =
            NativeDecodeSession::load_with_io(&model, NativeDecodeDevice::Cpu, Some(&abi), None)?;
        let mut previous = None;
        let mut query = tokens.to_vec();
        let mut past = 0;
        let mut selected_tokens = Vec::new();
        for stage in ["prefill", "decode 1", "decode 2"] {
            let actual = if let Some((cursor, allocator)) =
                external.as_mut().zip(shared_backend.as_ref())
            {
                if stage == "decode 1" {
                    let previous_graph = std::ptr::from_ref(
                        cursor
                            .compiled_graph()
                            .expect("prefill has a committed profile"),
                    );
                    let error = cursor
                        .forward(&query, |_, _| {
                            anyhow::bail!("injected shared KV allocation failure")
                        })
                        .err()
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "expected allocation failure to leave the prefix uncommitted"
                            )
                        })?;
                    assert!(format!("{error:#}").contains("injected shared KV allocation failure"));
                    assert_eq!(cursor.prefix_len(), past);
                    assert_eq!(
                        cursor.compiled_graph().map(std::ptr::from_ref),
                        Some(previous_graph)
                    );
                    assert_eq!(
                        cursor.cached_buffers().count(),
                        abi.kv_inputs.as_ref().unwrap().len()
                    );
                }
                let logits = {
                    use crate::decode_loop::DecodeLoopBackend;
                    let mut backend = crate::native_decode::ExternalKvLoop {
                        decoder: cursor,
                        prompt: &tokens,
                        pending: query.clone(),
                        allocate: |dtype, shape: &[usize]| {
                            anyhow::ensure!(
                                dtype == DataType::Float32,
                                "Drift shared Metal cache needs FP32, got {dtype:?}"
                            );
                            Ok(allocator.allocate(shape.to_vec())?)
                        },
                    };
                    assert_eq!(backend.context_len(), past + query.len());
                    assert_eq!(backend.processor_prompt_tokens(), tokens);
                    let row = backend.next_logits()?;
                    let token = argmax(&row).expect("complete vocabulary row");
                    backend.commit_token(u32::try_from(token)?)?;
                    assert_eq!(backend.context_len(), past + query.len() + 1);
                    crate::LogitsBatch::from_rows(vec![row])
                };
                assert_eq!(cursor.prefix_len(), past + query.len());
                let graph = cursor
                    .compiled_graph()
                    .expect("successful external forward compiled its graph");
                assert_eq!(graph.nodes.len(), 1);
                let node = graph.nodes.values().next().unwrap();
                assert_eq!(node.op_type, "NativePluginFused");
                assert_eq!(
                    node.device.expect("Drift partition placement").device_type,
                    device
                );

                assert!(
                    cursor
                        .binding_transfer_stats()
                        .iter()
                        .all(|stats| *stats == Default::default())
                );
                assert!(
                    cursor
                        .cached_buffers()
                        .all(|(_, tensor)| tensor.transfers() == (0, 1))
                );
                println!(
                    "Drift Metal {stage}: {} shared KV outputs and no host binding transfers",
                    cursor.cached_buffers().count()
                );
                logits
            } else {
                let mut decoder = load(query.len(), past)?;
                if let Some(snapshot) = previous.take() {
                    decoder.restore_owned_past_snapshot(snapshot)?;
                }
                let logits = decoder.decode(&query, past)?;
                if stage != "decode 2" {
                    previous = Some(decoder.snapshot_past()?);
                }
                logits
            };
            let expected = reference.decode(&query, past)?;
            let actual = actual
                .last()
                .ok_or_else(|| anyhow::anyhow!("Drift returned no logits"))?;
            let expected = expected
                .last()
                .ok_or_else(|| anyhow::anyhow!("CPU returned no logits"))?;
            assert_eq!(actual.len(), expected.len());
            let token = argmax(actual).ok_or_else(|| anyhow::anyhow!("Drift logits are empty"))?;
            assert_eq!(Some(token), argmax(expected));
            let max_error = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_error < 0.005, "{stage} logit max error {max_error}");
            println!(
                "Drift {backend} {stage}: one partition, greedy token {token}, max logit error {max_error}"
            );
            past += query.len();
            let token = u32::try_from(token)?;
            selected_tokens.push(token);
            query = vec![token];
        }
        if let Some(tokenizer) = std::env::var_os("NXRT_ML_DRIFT_TEST_TOKENIZER") {
            anyhow::ensure!(
                shared_backend.is_some(),
                "set NXRT_ML_DRIFT_TEST_SHARED_KV=1 for the Metal Engine package test"
            );
            check_smol_engine_package(
                std::path::Path::new(&model),
                std::path::Path::new(&tokenizer),
                template,
                &abi,
                ports,
                &tokens,
                &selected_tokens,
            )?;
        }
        Ok(())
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
