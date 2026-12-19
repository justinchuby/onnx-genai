use super::*;
use std::path::PathBuf;

static NATIVE_CUDA_PROVIDER_CONSTRUCTION_ATTEMPTS: AtomicU64 = AtomicU64::new(0);

fn with_declared_state_extents(
    mut builder: nxrt_session::SessionBuilder,
    io: Option<&DecoderAbi>,
) -> nxrt_session::SessionBuilder {
    if let Some(io) = io {
        for port in io.state_groups.iter().flat_map(|group| &group.ports) {
            if let nxrt_metadata::ShapeRecurrence::Growing { axis, .. }
            | nxrt_metadata::ShapeRecurrence::Bounded { axis, .. } = &port.recurrence
            {
                builder = builder
                    .varying_boundary_extent(&port.input, *axis)
                    .varying_boundary_extent(&port.output, *axis);
            }
        }
    }
    builder
}

/// Typed refusal returned when an adjacent model package declares metadata that
/// native decode cannot safely admit.
#[derive(Debug)]
pub enum NativeDecodeMetadataRefusal {
    UnsupportedSchema {
        path: PathBuf,
        source: nxrt_metadata::UnsupportedSchemaVersion,
    },
    InvalidDocument {
        path: PathBuf,
        source: nxrt_metadata::MetadataError,
    },
    InvalidContract {
        path: PathBuf,
        errors: Vec<String>,
    },
}

impl std::fmt::Display for NativeDecodeMetadataRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedSchema { path, source } => write!(
                formatter,
                "native decode refused unsupported inference metadata '{}': {source}. Upgrade \
                 the runtime or re-emit the package within the supported schema range before \
                 selecting an execution provider",
                path.display()
            ),
            Self::InvalidDocument { path, source } => write!(
                formatter,
                "native decode refused inference metadata '{}': {source}. Fix or remove the \
                 malformed sidecar; an existing sidecar is never treated as absent",
                path.display()
            ),
            Self::InvalidContract { path, errors } => write!(
                formatter,
                "native decode refused inference metadata '{}': {}. Re-emit a complete supported \
                 contract before selecting an execution provider",
                path.display(),
                errors.join("; ")
            ),
        }
    }
}

impl std::error::Error for NativeDecodeMetadataRefusal {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::UnsupportedSchema { source, .. } => Some(source),
            Self::InvalidDocument { source, .. } => Some(source),
            Self::InvalidContract { .. } => None,
        }
    }
}

/// Number of native CUDA provider-construction attempts that crossed metadata
/// and typed state admission.
pub fn native_cuda_provider_construction_attempts() -> u64 {
    NATIVE_CUDA_PROVIDER_CONSTRUCTION_ATTEMPTS.load(AtomicOrdering::Relaxed)
}

use crate::native_model_source::NativeModelSource;

/// An explicit decoder contract, independent of global runtime defaults.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DecoderLoadPolicy {
    Configured,
    StrictEagerCuda,
}

#[derive(Clone)]
pub(crate) struct NativeDecodeLoadOptions<'a> {
    pub(crate) onnx_load_limits: &'a nxrt_loader::OnnxLoadLimits,
    pub(crate) state_scope: crate::ProcessorAllocationScope,
    pub(crate) parameter_overlay_sources: &'a [nxrt_ir::parameter_overlay::ParameterSource],
    pub(crate) external_mapping_admission:
        Option<Arc<dyn nxrt_memory_api::source_mapping::ExternalMappingAdmission>>,
    pub(crate) keyed_weight_files: &'a [nxrt_session::KeyedWeightFile],
    pub(crate) cpu_resources: nxrt_ep_cpu::CpuMemoryResources,
    #[cfg(feature = "native-cuda")]
    pub(crate) cuda_offload_policy: Option<nxrt_ep_api::offload::DeviceOffloadPolicy>,
    #[cfg(feature = "native-cuda")]
    pub(crate) cuda_memory_governor: Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>,
    #[cfg(feature = "native-cuda")]
    pub(crate) process_memory_manager: nxrt_memory_governor::ProcessMemoryManager,
    pub(crate) io: Option<&'a DecoderAbi>,
    pub(crate) metadata_max_len: Option<usize>,
    pub(crate) key_sequence_lengths_policy: crate::decode::KeySequenceLengthsPolicy,
    pub(crate) decode_precision: DecodePrecision,
    /// Persistent decode batch extent requested by the caller (`--max-batch`),
    /// or `None` to defer to `ONNX_GENAI_NATIVE_DECODE_BATCH` (#1064).
    pub(crate) decode_batch: Option<usize>,
}

#[cfg(feature = "native-cuda")]
pub(super) struct CudaOwnerLoadRecipe {
    device: NativeDecodeDevice,
    limits: nxrt_loader::OnnxLoadLimits,
    state_scope: crate::ProcessorAllocationScope,
    cpu_resources: nxrt_ep_cpu::CpuMemoryResources,
    policy: nxrt_ep_api::offload::DeviceOffloadPolicy,
    governor: Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>,
    manager: nxrt_memory_governor::ProcessMemoryManager,
    io: Option<DecoderAbi>,
    metadata_max_len: Option<usize>,
    key_sequence_lengths_policy: crate::decode::KeySequenceLengthsPolicy,
    precision: DecodePrecision,
    batch: Option<usize>,
}

#[cfg(feature = "native-cuda")]
fn cuda_offload_policy_from_env() -> nxrt_ep_api::offload::DeviceOffloadPolicy {
    let mut policy = nxrt_ep_api::offload::DeviceOffloadPolicy::from_env();
    policy.dynamic_kv_weight_lending =
        nxrt_runtime_config::runtime_config().dynamic_kv_weight_lending;
    policy
}

#[cfg(feature = "native-cuda")]
impl NativeDecodeSession {
    pub(crate) fn attach_cuda_owner_leases(
        &mut self,
        leases: crate::engine::memory_plan::CudaOwnerLeases,
    ) {
        self.cuda_owner_leases = Some(leases);
    }

    pub(crate) fn supports_independent_cuda_owner(&self) -> bool {
        self.cuda.is_some()
            && self
                .cuda_owner_recipe
                .as_ref()
                .is_some_and(|recipe| !recipe.policy.enabled)
    }

    #[allow(
        dead_code,
        reason = "cold candidate constructor for the CUDA owner parking coordinator"
    )]
    pub(crate) fn prepare_cuda_owner_candidate(&self) -> anyhow::Result<Self> {
        anyhow::ensure!(
            self.supports_independent_cuda_owner(),
            "independent CUDA owners require a governed CUDA loader and static weight placement; a shared elastic residency budget cannot fund a second owner"
        );
        let recipe = self.cuda_owner_recipe.as_ref().context(
            "CUDA decoder has no replayable load recipe; load it through the governed Engine constructor",
        )?;
        let original = self.cuda_owner_leases.as_ref().context(
            "CUDA decoder has no owner-affine device funding; rebuild it through the governed Engine constructor",
        )?;
        anyhow::ensure!(
            self.commits_on_demand() || original.has_fixed_device_claim(),
            "independent CUDA owner has no admitted static weight claim to size its peer; reload with an explicit device budget or governed mapped allocation"
        );
        let leases = original.reserve_peer().context(
            "reserve a separate CUDA decoder owner before construction; close an inactive owner or raise the device budget",
        )?;
        let mut candidate = Self::load_with_resources(
            NativeModelSource::BoundGraph {
                graph: Box::new(self.session.graph().clone()),
                weights: Arc::clone(self.session.initializer_store()),
            },
            recipe.device.clone(),
            NativeDecodeLoadOptions {
                onnx_load_limits: &recipe.limits,
                state_scope: recipe.state_scope.clone(),
                external_mapping_admission: None,
                parameter_overlay_sources: &[],
                keyed_weight_files: &[],
                cpu_resources: recipe.cpu_resources.clone(),
                cuda_offload_policy: Some(recipe.policy),
                cuda_memory_governor: Arc::clone(&recipe.governor),
                process_memory_manager: recipe.manager.clone(),
                io: recipe.io.as_ref(),
                metadata_max_len: recipe.metadata_max_len,
                key_sequence_lengths_policy: recipe.key_sequence_lengths_policy,
                decode_precision: recipe.precision,
                decode_batch: recipe.batch,
            },
        )
        .context("construct an independent CUDA decoder without changing the active owner")?;
        let runtime_identity = |decoder: &Self| {
            decoder
                .cuda
                .as_ref()?
                .bindings
                .first()?
                .allocator()
                .runtime_identity()
        };
        let candidate_runtime = runtime_identity(&candidate)
            .context("cold CUDA candidate did not construct an independent device runtime")?;
        anyhow::ensure!(
            runtime_identity(self).is_some_and(|original| original != candidate_runtime)
                && candidate.session.device_id() == self.session.device_id()
                && candidate.commits_on_demand() == self.commits_on_demand()
                && candidate.native_decode_batch() == self.native_decode_batch()
                && candidate.recurrent_state_reservation()?
                    == self.recurrent_state_reservation()?,
            "CUDA candidate does not match its funded device, allocator or recurrent geometry; restore the original loader configuration"
        );
        let hard_max = self
            .cuda_kv_debug_stats()
            .context("original CUDA binding capacity is unavailable")?
            .hard_max_len;
        anyhow::ensure!(
            candidate
                .cuda_kv_debug_stats()
                .is_some_and(|stats| stats.hard_max_len == hard_max)
                && candidate.kv_reservation(hard_max)? == self.kv_reservation(hard_max)?,
            "CUDA candidate KV geometry does not match the admitted device budget; restore the original KV capacity configuration"
        );
        leases.adopt_provider_pool(&candidate).context(
            "admit the independent CUDA owner's provider residency pool before publication",
        )?;
        candidate.declare_target_verification(self.target_verification)?;
        candidate.declare_conditioning_outputs(&self.conditioning_outputs)?;
        candidate.set_prefill_chunk_size(self.prefill_chunk_size.map(NonZeroUsize::get));
        candidate.set_trace_context(self.trace.clone());
        candidate.attach_cuda_owner_leases(leases);
        Ok(candidate)
    }
}

/// Resolve native `inference_metadata.{yaml,yml,json}` adjacent to the graph.
/// `Ok(None)` means no native sidecar is present; direct graph callers retain
/// their explicit/graph-derived ABI path. A malformed existing declaration is
/// a typed refusal, never treated as absent.
fn resolve_io_metadata_from_model_path(
    path: &Path,
) -> anyhow::Result<Option<nxrt_metadata::InferenceMetadata>> {
    let Some(root) = (if path.is_dir() {
        Some(path)
    } else {
        path.parent()
    }) else {
        return Ok(None);
    };
    let metadata_path = nxrt_metadata::find_metadata_path(root);
    let metadata = nxrt_metadata::load_metadata_from_dir(root).map_err(|source| {
        let path = metadata_path
            .clone()
            .unwrap_or_else(|| root.join("inference_metadata.yaml"));
        match source {
            nxrt_metadata::MetadataError::UnsupportedSchema(source) => {
                anyhow::Error::new(NativeDecodeMetadataRefusal::UnsupportedSchema { path, source })
            }
            source => {
                anyhow::Error::new(NativeDecodeMetadataRefusal::InvalidDocument { path, source })
            }
        }
    })?;
    if let Some(metadata) = metadata {
        validate_resolved_metadata(
            &metadata,
            metadata_path.unwrap_or_else(|| root.join("inference_metadata.yaml")),
        )?;
        return Ok(Some(metadata));
    }
    Ok(None)
}

pub(super) fn native_decoder_weight_files(
    path: &Path,
) -> anyhow::Result<Vec<nxrt_session::KeyedWeightFile>> {
    let metadata = resolve_io_metadata_from_model_path(path)?;
    let graph_weights = metadata
        .as_ref()
        .map(|metadata| {
            crate::keyed_weights::GraphWeightFiles::resolve(
                path.parent().unwrap_or_else(|| std::path::Path::new(".")),
                metadata,
            )
        })
        .transpose()?
        .unwrap_or_default();
    Ok(graph_weights
        .for_graph(path)?
        .map(|files| files.containers.clone())
        .unwrap_or_default())
}

fn validate_resolved_metadata(
    metadata: &nxrt_metadata::InferenceMetadata,
    path: PathBuf,
) -> anyhow::Result<()> {
    match nxrt_metadata::version::gate(metadata.schema_version.as_deref()) {
        Ok(_) => {}
        Err(nxrt_metadata::SchemaVersionError::Unsupported(source)) => {
            let document = nxrt_metadata::SchemaDocumentContext::File(path.clone());
            return Err(anyhow::Error::new(
                NativeDecodeMetadataRefusal::UnsupportedSchema {
                    path,
                    source: source.with_document(document),
                },
            ));
        }
        Err(nxrt_metadata::SchemaVersionError::Invalid(reason)) => {
            return Err(anyhow::Error::new(
                NativeDecodeMetadataRefusal::InvalidContract {
                    path,
                    errors: vec![reason],
                },
            ));
        }
    }
    nxrt_metadata::validate_metadata(metadata).map_err(|errors| {
        anyhow::Error::new(NativeDecodeMetadataRefusal::InvalidContract {
            path: path.clone(),
            errors,
        })
    })?;
    let compressed_groups = metadata
        .pipeline
        .as_ref()
        .and_then(|pipeline| pipeline.workflow.serving.as_ref())
        .into_iter()
        .flat_map(|serving| &serving.state_service.groups)
        .filter(|(_, group)| group.kind == nxrt_metadata::StateKind::CompressedAttention)
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    if !compressed_groups.is_empty() {
        let resolved = metadata.decoder_io().ok_or_else(|| {
            anyhow::Error::new(NativeDecodeMetadataRefusal::InvalidContract {
                path: path.clone(),
                errors: vec![format!(
                    "compressed-attention state groups {compressed_groups:?} do not resolve to \
                     one canonical decoder ABI; use the workflow engine for a multi-component \
                     package instead of silently loading one artifact without its state contract"
                )],
            })
        })?;
        if !resolved
            .state_groups
            .iter()
            .any(|group| group.kind == nxrt_metadata::StateKind::CompressedAttention)
        {
            return Err(anyhow::Error::new(
                NativeDecodeMetadataRefusal::InvalidContract {
                    path,
                    errors: vec![format!(
                        "compressed-attention state groups {compressed_groups:?} were present but \
                         absent from the resolved decoder ABI; native decode refuses rather than \
                         disabling declared state"
                    )],
                },
            ));
        }
    }
    Ok(())
}

impl NativeDecodeSession {
    /// Load a decoder-with-past model using an adjacent native inference metadata
    /// sidecar for its ABI. Without one, only the existing explicit or structural
    /// graph ABI paths apply. Capture settings are unchanged.
    pub fn load_with_resolved_io(
        path: impl AsRef<Path>,
        device: NativeDecodeDevice,
    ) -> anyhow::Result<Self> {
        let path = path.as_ref();
        let metadata = resolve_io_metadata_from_model_path(path)?;
        let io = metadata.as_ref().and_then(|metadata| metadata.decoder_io());
        let options = NativeDecodeCudaOptions {
            metadata_max_len: metadata
                .as_ref()
                .and_then(|metadata| metadata.model.as_ref())
                .and_then(|model| model.max_sequence_length),
            ..NativeDecodeCudaOptions::default()
        };
        Self::load_with_cuda_options_and_io(path, device, options, io, None, None, None)
    }

    pub(crate) fn load_with_resources(
        source: NativeModelSource,
        device: NativeDecodeDevice,
        options: NativeDecodeLoadOptions<'_>,
    ) -> anyhow::Result<Self> {
        Self::load_placed(source, device, options, None)
    }
    pub(crate) fn load_placed(
        source: NativeModelSource,
        device: NativeDecodeDevice,
        options: NativeDecodeLoadOptions<'_>,
        placement: Option<&dyn HostPlacement>,
    ) -> anyhow::Result<Self> {
        Self::load_placed_with_policy(
            source,
            device,
            options,
            placement,
            DecoderLoadPolicy::Configured,
        )
    }

    pub(crate) fn load_strict_eager_cuda(
        source: NativeModelSource,
        device: NativeDecodeDevice,
        options: NativeDecodeLoadOptions<'_>,
    ) -> anyhow::Result<Self> {
        Self::load_placed_with_policy(
            source,
            device,
            options,
            None,
            DecoderLoadPolicy::StrictEagerCuda,
        )
    }

    fn load_placed_with_policy(
        source: NativeModelSource,
        device: NativeDecodeDevice,
        options: NativeDecodeLoadOptions<'_>,
        placement: Option<&dyn HostPlacement>,
        policy: DecoderLoadPolicy,
    ) -> anyhow::Result<Self> {
        let strict_eager_cuda = policy == DecoderLoadPolicy::StrictEagerCuda;
        anyhow::ensure!(
            !strict_eager_cuda
                || (matches!(&device, NativeDecodeDevice::Cuda { .. }) && placement.is_none()),
            "strict eager CUDA decoding requires a Native CUDA device without Host placement"
        );
        #[cfg(feature = "native-cuda")]
        let cuda_owner_recipe = (matches!(&device, NativeDecodeDevice::Cuda { .. })
            && !strict_eager_cuda)
            .then(|| CudaOwnerLoadRecipe {
                device: device.clone(),
                limits: *options.onnx_load_limits,
                state_scope: options.state_scope.clone(),
                cpu_resources: options.cpu_resources.clone(),
                policy: options
                    .cuda_offload_policy
                    .unwrap_or_else(cuda_offload_policy_from_env),
                governor: Arc::clone(&options.cuda_memory_governor),
                manager: options.process_memory_manager.clone(),
                io: options.io.cloned(),
                metadata_max_len: options.metadata_max_len,
                key_sequence_lengths_policy: options.key_sequence_lengths_policy,
                precision: options.decode_precision,
                batch: options.decode_batch,
            });
        anyhow::ensure!(
            options.parameter_overlay_sources.is_empty() || device == NativeDecodeDevice::Cpu,
            "ordinary Native parameter overlays require the Native CPU request-owned factor capability; select Native CPU or omit adapter discovery, rather than implicitly falling back across providers"
        );
        csa::refuse_compressed_records_on_cuda(
            options
                .io
                .map(|io| io.state_groups.as_slice())
                .unwrap_or_default(),
            matches!(&device, NativeDecodeDevice::Cuda { .. }),
        )?;
        if matches!(&device, NativeDecodeDevice::Cuda { .. }) {
            NATIVE_CUDA_PROVIDER_CONSTRUCTION_ATTEMPTS.fetch_add(1, AtomicOrdering::Relaxed);
        }
        let cpu_owner_isolation = matches!(&device, NativeDecodeDevice::Cpu);
        let preference = match device {
            NativeDecodeDevice::Cpu => DevicePreference::Cpu,
            NativeDecodeDevice::Cuda { index } => DevicePreference::Gpu { index },
            NativeDecodeDevice::Plugin { .. }
            | NativeDecodeDevice::TrustedDevicePlugin(_)
            | NativeDecodeDevice::HybridExperts { .. } => DevicePreference::Cpu,
        };
        let program_context = crate::native_model_source::NativeExecutorContext {
            device: device.clone(),
            cpu_resources: options.cpu_resources.clone(),
            limits: *options.onnx_load_limits,
        };
        let builder = InferenceSession::builder();
        let source = if device == NativeDecodeDevice::Cpu
            && options.parameter_overlay_sources.is_empty()
            && let Some(io) = options.io
        {
            use crate::native_model_source::NativeModelSource;
            match source {
                NativeModelSource::BoundGraph { graph, weights } => {
                    let lowered =
                        paged_gqa::CompactGqaBinding::lower_admitted_compact_gqa(&graph, io)?;
                    NativeModelSource::BoundGraph {
                        graph: lowered.map_or(graph, Box::new),
                        weights,
                    }
                }
                NativeModelSource::KeyedGraph(graph) => {
                    let lowered =
                        paged_gqa::CompactGqaBinding::lower_admitted_compact_gqa(&graph, io)?;
                    NativeModelSource::KeyedGraph(lowered.map_or(graph, Box::new))
                }
                file => file,
            }
        } else {
            source
        };
        let optimization = source.optimization_for("basic");
        let mut builder = source
            .configure(builder, options.keyed_weight_files)
            .load_limits(*options.onnx_load_limits)
            .device(preference)
            .decode_precision(options.decode_precision)
            // Constant-fold before weight-placement analysis runs: quantized
            // MoE exporters (e.g. mobius's QMoE gate/up-row interleave) emit
            // Reshape/Transpose chains over literal weight initializers,
            // relying on the runtime to fold them into a single initializer
            // at load time — exactly what stock ORT's own graph optimizer
            // does. `Basic` is structure-preserving (ConstantFolding +
            // DeadNodeElimination only), so this never changes model outputs.
            //
            // Fresh file/keyed sources take this production load policy. An
            // already loaded BoundGraph keeps its graph/store identity and
            // selects no optimization instead. See the tracked follow-up on
            // `MAX_WEIGHT_FOLD_ELEMS` in
            // `nxrt-optimizer::constant_folding` for the tradeoff.
            .option("optimization", optimization);
        if matches!(&device, NativeDecodeDevice::Cuda { .. }) {
            builder = with_declared_state_extents(builder, options.io);
        }
        let header_funding = options
            .state_scope
            .host_resource_funding()
            .context("prepare governed Host storage for Native sibling executor headers")?;
        builder =
            builder.sibling_executor_storage(nxrt_session::SiblingStoragePolicy::HostFunding(
                nxrt_session::HostExecutorFunding::new(header_funding)
                    .context("validate actual Host funding for Native sibling executor headers")?,
            ));
        if let Some(admission) = options.external_mapping_admission {
            builder = builder.external_weight_mapping_admission(admission);
        }
        let host = Arc::new(
            nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(options.cpu_resources)
                .context("initialize session CPU execution provider and fallback resources")?,
        );
        let cpu: Arc<dyn nxrt_ep_api::ExecutionProvider> = host.clone();
        if !strict_eager_cuda {
            builder = builder.cpu_fallback_provider(Arc::clone(&cpu));
        }

        let (cpu, placement_run) = if let Some(policy) = placement {
            anyhow::ensure!(
                device == NativeDecodeDevice::Cpu && options.parameter_overlay_sources.is_empty(),
                "Host placement requires Native CPU with immutable weights. Disable adapters and select --device cpu"
            );
            let (provider, run) = policy.attach(cpu)?;
            let funding = options.state_scope.host_resource_funding()?;
            anyhow::ensure!(
                provider.device_id().is_host_accessible()
                    && provider
                        .host_payload_funding()
                        .is_some_and(|proof| funding.matches_host_payload(&proof)),
                "provider '{}' must retain the supplied CPU owner and its Host allocation authority",
                provider.name()
            );
            (provider, Some(run))
        } else {
            (cpu, None)
        };
        if device == NativeDecodeDevice::Cpu {
            if let Some(domain) = cpu.resource_domain() {
                builder = builder.execution_resources(Arc::new(
                    nxrt_ep_api::resources::ExecutionResources::new(domain.clone(), vec![])?,
                ));
            }
            builder = builder.execution_provider(Arc::clone(&cpu));
        }
        if matches!(&device, NativeDecodeDevice::HybridExperts { .. }) {
            let (provider, resources) =
                crate::native_decode_device::hybrid_expert_execution_provider(&device, host)?;
            builder = builder
                .execution_provider(provider)
                .execution_resources(resources);
        }
        // A Plugin installs an envelope only after all its explicit native
        // arenas are prepared below; None retains its unscoped execution path.

        #[cfg(feature = "native-cuda")]
        if let NativeDecodeDevice::Cuda { index } = device {
            let policy = options
                .cuda_offload_policy
                .unwrap_or_else(cuda_offload_policy_from_env);
            let ep = nxrt_ep_cuda::CudaExecutionProvider::
                initialized_with_offload_policy_governor_and_manager(
                    index.unwrap_or(0),
                    policy,
                    options.cuda_memory_governor,
                    options.process_memory_manager,
                )
                .context("initialize native CUDA execution provider")?;
            builder = builder.execution_provider(Arc::new(ep));
        }
        let mut shared_state_allocator = None;
        let mut plugin_ep: Option<Arc<dyn nxrt_ep_api::ExecutionProvider>> = None;
        let resident_provider = if let NativeDecodeDevice::TrustedDevicePlugin(config) = &device {
            anyhow::ensure!(
                options.io.is_some(),
                "trusted Device decoder requires authored decoder I/O and recurrent state metadata"
            );
            let provider = Arc::new(
                nxrt_session::PluginExecutionProvider::new(config.clone(), Arc::clone(&cpu))?
                    .with_fusion_min_net_score(
                        nxrt_runtime_config::runtime_config().plugin_fusion_min_net_score,
                    ),
            );
            builder = builder.execution_provider(provider.clone());
            Some((provider, config.spec().profile().uses_symbolic_geometry()))
        } else {
            None
        };
        if let NativeDecodeDevice::Plugin {
            library,
            registration_name,
            session_options,
            provider_name,
            require_full_graph,
            dimension_overrides,
            plugin_host_resources,
        } = device
        {
            if let Some(resources) = crate::native_decode_device::prepare_plugin_host_resources(
                cpu.as_ref(),
                &library,
                plugin_host_resources,
            )? {
                builder = builder.execution_resources(Arc::new(resources));
            }
            let ep = crate::native_decode_device::plugin_execution_provider(
                library,
                registration_name,
                provider_name,
                require_full_graph,
                Arc::clone(&cpu),
                session_options.clone(),
            )
            .context("initialize native plugin execution provider")?;
            shared_state_allocator = ep
                .shared_tensor_allocator()?
                .filter(|allocator| allocator.is_host_accessible());
            for (port, axis, extent) in dimension_overrides {
                builder = builder.dimension_override(port, axis, extent);
            }
            let ep_arc: Arc<dyn nxrt_ep_api::ExecutionProvider> = Arc::new(ep);
            plugin_ep = Some(Arc::clone(&ep_arc));
            builder = builder.execution_provider(ep_arc);
        }
        let runtime_policy = crate::native_decode_device::session_runtime_policy();
        builder = builder.runtime_policy(if strict_eager_cuda {
            runtime_policy.with_require_cuda(true)
        } else {
            runtime_policy
        });
        let (session, parameter_inputs) = if options.parameter_overlay_sources.is_empty() {
            (
                builder.build().context("load native decoder model")?,
                Vec::new(),
            )
        } else {
            builder.build_with_parameter_overlays(options.parameter_overlay_sources)
                .context("resolve and lower ordinary Native decoder parameter overlays before optimizer/provider compilation")?
        };

        if let Some(run) = placement_run.as_ref() {
            run.commit(session.graph(), &options.state_scope)?;
        }
        Self::validate_key_sequence_lengths_contract(
            &session,
            options.key_sequence_lengths_policy,
        )?;
        let mut native = Self::from_session_with_shared_allocator(
            session,
            NativeDecodeCudaOptions {
                kv_max_len: None,
                metadata_max_len: options.metadata_max_len,
                graph_capture: strict_eager_cuda.then_some(false),
                weight_offload_enabled: {
                    #[cfg(feature = "native-cuda")]
                    {
                        options.cuda_offload_policy.map(|policy| policy.enabled)
                    }
                    #[cfg(not(feature = "native-cuda"))]
                    {
                        None
                    }
                },
                weight_offload_stable_va: {
                    #[cfg(feature = "native-cuda")]
                    {
                        options
                            .cuda_offload_policy
                            .map(|policy| policy.enabled && policy.managed_no_spill)
                    }
                    #[cfg(not(feature = "native-cuda"))]
                    {
                        None
                    }
                },
                decode_batch: options.decode_batch,
            },
            options.io,
            Some(options.state_scope),
            shared_state_allocator,
            plugin_ep,
        )?;
        native.program_context = Some(program_context);
        #[cfg(feature = "native-cuda")]
        {
            native.cuda_owner_recipe = cuda_owner_recipe;
        }
        native.parameter_inputs = parameter_inputs;
        native.cpu_owner_isolation = cpu_owner_isolation;
        native.placement_run = placement_run;
        if let Some((provider, explicit_extents)) = resident_provider {
            native.configure_resident_plan(
                &provider,
                options
                    .io
                    .context("trusted Device decoder is missing authored decoder I/O metadata")?,
                explicit_extents,
            )?;
        }
        Ok(native)
    }

    fn validate_key_sequence_lengths_contract(
        session: &InferenceSession,
        policy: crate::decode::KeySequenceLengthsPolicy,
    ) -> anyhow::Result<()> {
        for (_, node) in session.graph().nodes().iter() {
            // This registry is semantic, not name inference: each supported attention
            // schema declares the input position carrying key-sequence lengths.
            // Add future attention schemas here when their native kernel lands.
            let key_sequence_lengths_index = match (node.domain(), node.op_type.as_str()) {
                ("com.microsoft", "GroupQueryAttention") => 5,
                _ => continue,
            };
            let Some(value_id) = node
                .inputs()
                .get(key_sequence_lengths_index)
                .and_then(|input| *input)
            else {
                continue;
            };
            let value = session.graph().value(value_id);
            if value.shape().is_empty()
                && policy == crate::decode::KeySequenceLengthsPolicy::Canonical
            {
                bail!(
                    "attention key-sequence lengths input '{}' is scalar, but metadata does not declare model.attention.key_sequence_lengths.scalar_broadcast: unit_batch; the default contract requires contiguous int32 [batch_size]",
                    value.name.as_deref().unwrap_or("<anonymous>")
                );
            }
        }
        Ok(())
    }

    /// Load with an explicit CUDA KV capacity. `None` resolves in order:
    /// `ONNX_GENAI_CUDA_KV_MAX_LEN`, then `model.max_sequence_length` from
    /// inference metadata, then unbounded growth until the device refuses
    /// allocation. No free-memory ceiling is derived; the hard maximum comes
    /// only from an explicit override or the model's declared context limit.
    pub fn load_with_cuda_kv_max_len(
        path: impl AsRef<Path>,
        device: NativeDecodeDevice,
        cuda_kv_max_len: Option<usize>,
    ) -> anyhow::Result<Self> {
        let path = path.as_ref();
        let metadata = resolve_io_metadata_from_model_path(path)?;
        let metadata_max_len = metadata
            .as_ref()
            .and_then(|metadata| metadata.model.as_ref())
            .and_then(|model| model.max_sequence_length);
        let io = metadata.as_ref().and_then(|metadata| metadata.decoder_io());
        Self::load_with_cuda_options_and_io(
            path,
            device,
            NativeDecodeCudaOptions {
                decode_batch: None,
                kv_max_len: cuda_kv_max_len,
                metadata_max_len,
                graph_capture: None,
                weight_offload_enabled: None,
                weight_offload_stable_va: None,
            },
            io,
            None,
            None,
            None,
        )
    }

    /// Load with explicit native-CUDA decode options. When graph capture is
    /// unspecified (`None`) and `ONNX_GENAI_CUDA_GRAPH` is unset, capture is
    /// auto-enabled whenever the decode topology is structurally graph-safe
    /// (CUDA device with owned, device-resident KV), and transparently declines
    /// to eager execution otherwise. An explicit `ONNX_GENAI_CUDA_GRAPH=0`/`=1`
    /// or a programmatic `graph_capture` value always overrides the
    /// auto-decision.
    pub fn load_with_cuda_options(
        path: impl AsRef<Path>,
        device: NativeDecodeDevice,
        options: NativeDecodeCudaOptions,
    ) -> anyhow::Result<Self> {
        let path = path.as_ref();
        let metadata = resolve_io_metadata_from_model_path(path)?;
        let mut options = options;
        if options.metadata_max_len.is_none() {
            options.metadata_max_len = metadata
                .as_ref()
                .and_then(|metadata| metadata.model.as_ref())
                .and_then(|model| model.max_sequence_length);
        }
        let io = metadata.as_ref().and_then(|metadata| metadata.decoder_io());
        Self::load_with_cuda_options_and_io(path, device, options, io, None, None, None)
    }

    /// Load a decoder-with-past model, threading the pipeline-declared
    /// [`DecoderAbi`] so `sequence_source` (e.g. `inputs_embeds`), the KV pairs,
    /// and routed step inputs are bound from metadata rather than guessed from
    /// tensor shapes. The pipeline's native device-KV decoder (inc2b) uses this so
    /// an `inputs_embeds` decoder with no token input loads correctly.
    pub fn load_with_io(
        path: impl AsRef<Path>,
        device: NativeDecodeDevice,
        io: Option<&DecoderAbi>,
        metadata_max_len: Option<usize>,
    ) -> anyhow::Result<Self> {
        Self::load_with_cuda_options_and_io(
            path,
            device,
            NativeDecodeCudaOptions {
                metadata_max_len,
                ..NativeDecodeCudaOptions::default()
            },
            io,
            None,
            None,
            None,
        )
    }

    /// Test-support (leverb-phase0): load with an explicit [`DecoderAbi`] and
    /// custom CUDA options but no offload governor. Lets the `#[ignore]`d Lever-B
    /// probe drive a real metadata-declared decoder (e.g. glm-4-9b, whose two
    /// rank-2 int64 inputs are ambiguous under shape-only autoderive) directly at
    /// the `NativeDecodeSession` layer, without standing up a full pipeline.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn load_with_cuda_options_and_io_spec(
        path: impl AsRef<Path>,
        device: NativeDecodeDevice,
        options: NativeDecodeCudaOptions,
        io: Option<&DecoderAbi>,
    ) -> anyhow::Result<Self> {
        Self::load_with_cuda_options_and_io(path, device, options, io, None, None, None)
    }

    fn load_with_cuda_options_and_io(
        path: impl AsRef<Path>,
        device: NativeDecodeDevice,
        options: NativeDecodeCudaOptions,
        io: Option<&DecoderAbi>,
        #[cfg(feature = "native-cuda")] cuda_governor: Option<
            Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>,
        >,
        #[cfg(not(feature = "native-cuda"))] _cuda_governor: Option<()>,
        #[cfg(feature = "native-cuda")] cuda_manager: Option<
            nxrt_memory_governor::ProcessMemoryManager,
        >,
        #[cfg(not(feature = "native-cuda"))] _cuda_manager: Option<()>,
        #[cfg(feature = "native-cuda")] cuda_offload_policy: Option<
            nxrt_ep_api::offload::DeviceOffloadPolicy,
        >,
        #[cfg(not(feature = "native-cuda"))] _cuda_offload_policy: Option<()>,
    ) -> anyhow::Result<Self> {
        device.require_retained_state_support()?;
        csa::refuse_compressed_records_on_cuda(
            io.map(|io| io.state_groups.as_slice()).unwrap_or_default(),
            matches!(&device, NativeDecodeDevice::Cuda { .. }),
        )?;
        #[cfg(feature = "native-cuda")]
        let mut options = options;
        // Issue #716: the managed no-spill authority path installs the VMM arena
        // and physical granule pool, so weight page-ins run on reserved-once
        // stable virtual addresses. Record that here — where the effective
        // offload policy is known — so the decode session can keep whole-step
        // CUDA graph capture ON while offload is active.
        #[cfg(feature = "native-cuda")]
        if let Some(policy) = cuda_offload_policy {
            options.weight_offload_stable_va = Some(policy.enabled && policy.managed_no_spill);
        }
        let requested_cuda = matches!(&device, NativeDecodeDevice::Cuda { .. });
        if requested_cuda {
            NATIVE_CUDA_PROVIDER_CONSTRUCTION_ATTEMPTS.fetch_add(1, AtomicOrdering::Relaxed);
        }
        let cpu_owner_isolation = matches!(&device, NativeDecodeDevice::Cpu);
        let preference = match device {
            NativeDecodeDevice::Cpu => DevicePreference::Cpu,
            NativeDecodeDevice::Cuda { index } => DevicePreference::Gpu { index },
            NativeDecodeDevice::Plugin { .. }
            | NativeDecodeDevice::TrustedDevicePlugin(_)
            | NativeDecodeDevice::HybridExperts { .. } => DevicePreference::Cpu,
        };
        let path = path.as_ref();
        let mut builder = InferenceSession::builder()
            .model(path)
            .device(preference)
            // See the identical `.option("optimization", "basic")` rationale
            // in `load_with_resources` above.
            .option("optimization", "basic");
        if requested_cuda {
            builder = with_declared_state_extents(builder, io);
        }
        for file in native_decoder_weight_files(path)? {
            builder = builder.keyed_weight_file(file);
        }
        let host = Arc::new(
            nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(Default::default())
                .context("initialize standalone CPU execution provider and fallback")?,
        );
        let cpu: Arc<dyn nxrt_ep_api::ExecutionProvider> = host.clone();
        builder = builder.cpu_fallback_provider(Arc::clone(&cpu));
        if device == NativeDecodeDevice::Cpu {
            if let Some(domain) = cpu.resource_domain() {
                builder = builder.execution_resources(Arc::new(
                    nxrt_ep_api::resources::ExecutionResources::new(domain.clone(), vec![])?,
                ));
            }
            builder = builder.execution_provider(Arc::clone(&cpu));
        }
        if matches!(&device, NativeDecodeDevice::HybridExperts { .. }) {
            let (provider, resources) =
                crate::native_decode_device::hybrid_expert_execution_provider(&device, host)?;
            builder = builder
                .execution_provider(provider)
                .execution_resources(resources);
        }
        // A Plugin installs an envelope only after all its explicit native
        // arenas are prepared below; None retains its unscoped execution path.

        #[cfg(feature = "native-cuda")]
        if let (NativeDecodeDevice::Cuda { index }, Some(governor)) = (&device, cuda_governor) {
            let policy = cuda_offload_policy.unwrap_or_else(cuda_offload_policy_from_env);
            let ep = match cuda_manager {
                Some(manager) => nxrt_ep_cuda::CudaExecutionProvider::
                    initialized_with_offload_policy_governor_and_manager(
                        index.unwrap_or(0),
                        policy,
                        governor,
                        manager,
                    ),
                None => nxrt_ep_cuda::CudaExecutionProvider::
                    initialized_with_offload_policy_and_governor(
                        index.unwrap_or(0),
                        policy,
                        governor,
                    ),
            }
            .context("initialize governed native CUDA execution provider")?;
            builder = builder.execution_provider(Arc::new(ep));
        }
        let mut plugin_ep: Option<Arc<dyn nxrt_ep_api::ExecutionProvider>> = None;
        let mut shared_state_allocator = None;
        if let NativeDecodeDevice::Plugin {
            library,
            registration_name,
            session_options,
            provider_name,
            require_full_graph,
            dimension_overrides,
            plugin_host_resources,
        } = device
        {
            if let Some(resources) = crate::native_decode_device::prepare_plugin_host_resources(
                cpu.as_ref(),
                &library,
                plugin_host_resources,
            )? {
                builder = builder.execution_resources(Arc::new(resources));
            }
            let ep = crate::native_decode_device::plugin_execution_provider(
                library,
                registration_name,
                provider_name,
                require_full_graph,
                Arc::clone(&cpu),
                session_options.clone(),
            )
            .context("initialize native plugin execution provider")?;
            shared_state_allocator = ep
                .shared_tensor_allocator()?
                .filter(|allocator| allocator.is_host_accessible());
            for (port, axis, extent) in dimension_overrides {
                builder = builder.dimension_override(port, axis, extent);
            }
            let ep_arc: Arc<dyn nxrt_ep_api::ExecutionProvider> = Arc::new(ep);
            plugin_ep = Some(Arc::clone(&ep_arc));
            builder = builder.execution_provider(ep_arc);
        }
        builder = builder.runtime_policy(crate::native_decode_device::session_runtime_policy());
        let session = builder.build().context("load native decoder model")?;
        if requested_cuda && let Some(report) = session.execution_provider_fallback_report() {
            tracing::warn!(
                model = %path.display(),
                fallback = %report,
                "native CUDA decoder fell back to CPU"
            );
        }
        Self::from_session_with_shared_allocator(
            session,
            options,
            io,
            None,
            shared_state_allocator,
            plugin_ep,
        )
        .map(|mut session| {
            session.cpu_owner_isolation = cpu_owner_isolation;
            session
        })
    }

    /// Wrap an already-built native session, validating its decoder-with-past I/O.
    pub fn from_session(session: InferenceSession) -> anyhow::Result<Self> {
        Self::from_session_with_cuda_options(session, NativeDecodeCudaOptions::default())
    }

    /// Wrap an already-built native session with an explicit [`DecoderAbi`],
    /// used when the graph's ports cannot be disambiguated by shape/dtype alone
    /// (e.g. the synthetic decoder whose `input_ids`/`attention_mask`/
    /// `position_ids` are all `[-1, -1]` Int64). The declared spec is
    /// authoritative.
    pub fn from_session_with_io(
        session: InferenceSession,
        io: &DecoderAbi,
    ) -> anyhow::Result<Self> {
        Self::from_session_with_cuda_options_and_io(
            session,
            NativeDecodeCudaOptions::default(),
            Some(io),
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn from_session_with_cuda_kv_max_len_and_io(
        session: InferenceSession,
        cuda_kv_max_len: Option<usize>,
        io: Option<&DecoderAbi>,
    ) -> anyhow::Result<Self> {
        Self::from_session_with_cuda_options_and_io(
            session,
            NativeDecodeCudaOptions {
                decode_batch: None,
                kv_max_len: cuda_kv_max_len,
                metadata_max_len: None,
                graph_capture: None,
                weight_offload_enabled: None,
                weight_offload_stable_va: None,
            },
            io,
            None,
        )
    }

    pub(crate) fn from_session_with_cuda_options(
        session: InferenceSession,
        cuda_options: NativeDecodeCudaOptions,
    ) -> anyhow::Result<Self> {
        Self::from_session_with_cuda_options_and_io(session, cuda_options, None, None)
    }

    /// Derive the recurrent-hybrid ABI from actual session graph ports when no
    /// explicit ABI exists. Only a nonempty recurrent state-pair result is used;
    /// dense-only decoders retain their existing shape-inference path rather
    /// than acquiring guessed token/position bindings.
    fn derive_fallback_io(session: &InferenceSession) -> Option<DecoderAbi> {
        let to_graph_tensor = |meta: &nxrt_session::IoMeta| nxrt_ir::graph_io::GraphTensorInfo {
            name: meta.name.clone(),
            dtype: crate::engine::ir_dtype_name(meta.dtype).to_owned(),
            dimensions: meta
                .shape
                .iter()
                .map(|dim| match dim {
                    Dim::Static(value) => Some(*value),
                    Dim::Symbolic(_) => None,
                })
                .collect(),
        };
        let graph = nxrt_ir::graph_io::ModelGraphInfo {
            inputs: session.inputs().iter().map(to_graph_tensor).collect(),
            outputs: session.outputs().iter().map(to_graph_tensor).collect(),
        };
        nxrt_model_io::interop::derive_decoder_abi_from_graph(&graph).filter(|derived| {
            derived
                .state_pairs
                .as_ref()
                .is_some_and(|pairs| !pairs.is_empty())
        })
    }

    pub(crate) fn from_session_with_cuda_options_and_io(
        session: InferenceSession,
        cuda_options: NativeDecodeCudaOptions,
        io: Option<&DecoderAbi>,
        state_scope: Option<crate::ProcessorAllocationScope>,
    ) -> anyhow::Result<Self> {
        Self::from_session_with_shared_allocator(session, cuda_options, io, state_scope, None, None)
    }

    fn from_session_with_shared_allocator(
        mut session: InferenceSession,
        cuda_options: NativeDecodeCudaOptions,
        io: Option<&DecoderAbi>,
        state_scope: Option<crate::ProcessorAllocationScope>,
        shared_state_allocator: Option<
            Arc<nxrt_ep_api::abi::shared_tensor::PluginSharedTensorAllocator>,
        >,
        plugin_ep: Option<Arc<dyn nxrt_ep_api::ExecutionProvider>>,
    ) -> anyhow::Result<Self> {
        // Auto-derive a decoder I/O spec from the graph ports when the model
        // package declares none. Declared `io` always wins; this fallback is
        // additive and engages ONLY for hybrid linear-attention decoders (models
        // exposing recurrent `conv_state`/`recurrent_state` state pairs the
        // shape-inference path cannot classify). Pure-dense decoders derive no
        // state pairs and keep their existing `io = None` load path unchanged, so
        // no currently-loadable model changes behavior. See #384.
        let derived_io: Option<DecoderAbi> = if io.is_none() {
            Self::derive_fallback_io(&session)
        } else {
            None
        };
        let io = io.or(derived_io.as_ref());
        let mut io_span = nxrt_ort::prof_span!("native.inspect_decode_io");
        let input_names = session
            .inputs()
            .iter()
            .map(|meta| meta.name.clone())
            .collect::<Vec<_>>();
        let output_names = session
            .outputs()
            .iter()
            .map(|meta| meta.name.clone())
            .collect::<Vec<_>>();
        let role_inputs = role_tensor_info(session.inputs());
        let role_outputs = role_tensor_info(session.outputs());

        let sequence_source = io
            .and_then(|io| io.sequence_source)
            .unwrap_or(SequenceInputKind::TokenIds);
        let token_input = if sequence_source == SequenceInputKind::TokenIds {
            Some(declared_or_detected_input(
                &role_inputs,
                io.and_then(|io| io.token_input.as_deref()),
                StructuralRole::IntegerSequence,
                "the decode ABI's",
                "token_input",
            )?)
        } else {
            io.and_then(|io| io.token_input.as_deref())
                .map(|name| {
                    declared_or_detected_input(
                        &role_inputs,
                        Some(name),
                        StructuralRole::IntegerSequence,
                        "the decode ABI's",
                        "token_input",
                    )
                })
                .transpose()?
        };
        let inputs_embeds_input = if sequence_source == SequenceInputKind::InputsEmbeds {
            Some(declared_or_detected_input(
                &role_inputs,
                io.and_then(|io| io.inputs_embeds_input.as_deref()),
                StructuralRole::EmbeddingSequence,
                "the decode ABI's",
                "inputs_embeds_input",
            )?)
        } else {
            io.and_then(|io| io.inputs_embeds_input.as_deref())
                .map(|name| {
                    declared_or_detected_input(
                        &role_inputs,
                        Some(name),
                        StructuralRole::EmbeddingSequence,
                        "the decode ABI's",
                        "inputs_embeds_input",
                    )
                })
                .transpose()?
        };
        let attention_mask = optional_declared_or_detected_input(
            &role_inputs,
            io.and_then(|io| io.attention_mask_input.as_deref()),
            StructuralRole::None,
            "the decode ABI's",
            "attention_mask_input",
        )?;
        let position_ids = optional_declared_or_detected_input(
            &role_inputs,
            io.and_then(|io| io.position_ids_input.as_deref()),
            StructuralRole::None,
            "the decode ABI's",
            "position_ids_input",
        )?;
        let position_rank = declared_position_rank(&role_inputs, position_ids.as_deref())?;
        let position_dtype = position_ids.as_deref().map(|name| {
            let info = role_inputs.iter().find(|info| info.name == name)
                .with_context(|| format!("declared Native position input '{name}' is missing; correct the decoder ABI"))?;
            anyhow::ensure!(matches!(info.dtype, DataType::Int32 | DataType::Int64),
                "Native position input '{name}' has dtype {:?}; declare Int32 or Int64 coordinates", info.dtype);
            Ok::<_, anyhow::Error>(info.dtype)
        }).transpose()?.unwrap_or(DataType::Int64);
        anyhow::ensure!(
            session.device_id().device_type != DeviceType::Cuda
                || position_dtype == DataType::Int64,
            "Native CUDA position input {position_ids:?} declares {position_dtype:?}; persistent CUDA position writes currently require Int64; select Native CPU for Int32 coordinates"
        );
        let logits = declared_or_detected_output(
            &role_outputs,
            io.and_then(|io| io.logits_output.as_deref()),
            StructuralRole::ScoreOutput,
            "the decode ABI's",
            "logits_output",
        )?;
        let hidden_output = optional_declared_or_detected_output(
            &role_outputs,
            io.and_then(|io| io.hidden_output.as_deref()),
            StructuralRole::None,
            "the decode ABI's",
            "hidden_output",
        )?;
        let kv_ownership = io
            .and_then(|io| io.kv_ownership)
            .unwrap_or(KvOwnership::Owned);
        if kv_ownership != KvOwnership::Owned {
            bail!(
                "native target decoder requires metadata kv_ownership 'owned'; got '{kv_ownership:?}'. Shared KV is valid for proposer graphs that reference this target's cache"
            );
        }
        let (mut kv_inputs, mut present_outputs) = match io {
            Some(io) => match (&io.kv_inputs, &io.kv_outputs) {
                (Some(inputs), Some(outputs)) => (inputs.clone(), outputs.clone()),
                (None, None) => (Vec::new(), Vec::new()),
                _ => bail!(
                    "native target decoder metadata must declare kv_inputs and kv_outputs together"
                ),
            },
            None => (Vec::new(), Vec::new()),
        };
        // Every append-updated group, including compressed record groups, is
        // already lowered positionally by the canonical workflow recognizer.
        let append_state_count = kv_inputs.len();

        // Fixed loop-carried recurrent states (hybrid linear-attention
        // `conv_state` / `recurrent_state`) are declared through `io.state_pairs`
        // rather than the growable `kv_inputs`/`kv_outputs` lists. The native
        // decode loop binds any past→present pair the same way — it seeds each
        // past input (recurrent states are seeded at their full static extent by
        // `make_empty_input_tensor`) and copies the present output back each step
        // (`replace` semantics fall out naturally from the wholesale tensor swap).
        // So fold the declared state pairs into the same lists and record each
        // pair by name in `present_to_past` below.
        let mut state_pairs: Vec<(String, String)> = Vec::new();
        if let Some(pairs) = io.and_then(|io| io.state_pairs.as_ref()) {
            for pair in pairs {
                kv_inputs.push(pair.input.clone());
                present_outputs.push(pair.output.clone());
                state_pairs.push((pair.output.clone(), pair.input.clone()));
            }
        }
        // Validate the canonical compressed-attention groups against the graph's
        // typed IO and retain only the record-axis properties the executor needs.
        // Carries have already lowered into `state_pairs`; append-updated records
        // have already lowered into `kv_inputs`/`present_outputs`.
        let compressed_state = csa::resolve_compressed_state(
            session.inputs(),
            session.outputs(),
            io.map(|io| io.state_groups.as_slice()).unwrap_or_default(),
        )?;
        if session.device_id().is_host_accessible()
            && !compressed_state.required_aliasing_groups().is_empty()
        {
            bail!(
                "native host decode cannot honor required present/past aliasing for \
                 compressed-attention state groups {:?}; use a device state loader that \
                 explicitly binds those groups in place",
                compressed_state.required_aliasing_groups()
            );
        }
        csa::refuse_compressed_records_on_cuda(
            io.map(|io| io.state_groups.as_slice()).unwrap_or_default(),
            session.device_id().device_type == DeviceType::Cuda,
        )?;
        let csa_record_specs = compressed_state
            .records()
            .map(|spec| CsaRecordBindingSpec {
                group: spec.group.clone(),
                past: spec.input.clone(),
                present: spec.output.clone(),
                role: spec.role,
                ratio: spec.ratio,
                batch_axis: spec.batch_axis,
                sequence_axis: spec.sequence_axis,
                dtype: spec.dtype,
                record_width_bytes: spec.record_width_bytes,
            })
            .collect::<Vec<_>>();
        let csa_carry_specs = compressed_state
            .carries()
            .map(|spec| CsaCarryBindingSpec {
                group: spec.group.clone(),
                past: spec.input.clone(),
                present: spec.output.clone(),
                role: spec.role,
                batch_axis: spec.batch_axis,
                dtype: spec.dtype,
            })
            .collect::<Vec<_>>();
        // Only the fixed carries and hybrid recurrent states are wholesale-swap
        // "fixed" state; the growable CSA record buffers are explicitly excluded
        // so the CUDA/accounting/growth paths treat them as growable, matching
        // the CPU present->past handoff.
        let mut fixed_state_inputs = state_pairs
            .iter()
            .map(|(_, input)| input.clone())
            .collect::<HashSet<_>>();

        if kv_inputs.is_empty() || present_outputs.is_empty() {
            bail!(
                "native decode requires explicit decoder state; declare kv_inputs and kv_outputs (or state_pairs)"
            );
        }

        let mut present_to_past = HashMap::new();
        // Append-updated pairs are positional; replacement groups carry
        // explicit names.
        present_to_past.extend(
            present_outputs
                .iter()
                .take(append_state_count)
                .cloned()
                .zip(kv_inputs.iter().take(append_state_count).cloned()),
        );
        present_to_past.extend(state_pairs.iter().cloned());
        if present_to_past.len() != kv_inputs.len() {
            bail!(
                "native decoder has incomplete past/present pairs; past inputs: {kv_inputs:?}, present outputs: {present_outputs:?}"
            );
        }
        compressed_state.verify_pairing(&present_to_past)?;
        let state_bindings =
            state_bindings::NativeStateBindings::resolve(&session, io, &present_to_past)?;
        // Enforce the declared context; an invariant replacement does not
        // identify any physical axis that we could resize or copy.
        let fixed_attention_context = cuda_options.metadata_max_len.filter(|_| {
            session.device_id().is_host_accessible()
                && io.is_some_and(|io| {
                    io.state_groups.iter().any(|group| {
                        group.kind == nxrt_metadata::StateKind::FullAttention
                            && group.update == Some(nxrt_metadata::StateUpdate::Replace)
                            && !group.ports.is_empty()
                            && group.ports.iter().all(|port| {
                                matches!(port.recurrence, nxrt_metadata::ShapeRecurrence::Invariant)
                                    && state_bindings.get(&port.input).is_some()
                            })
                    })
                })
        });
        fixed_state_inputs.extend(state_bindings.replacements().cloned());
        if !session.device_id().is_host_accessible() && state_bindings.requires_host_seed() {
            bail!(
                "this Native device state loader cannot install nonzero, low-rank or bounded replacement initializers; select Native CPU or implement the declared initializer binding on this device before loading"
            );
        }

        let logits_indices = io.and_then(|io| io.logits_indices_input.as_deref());
        if let Some(name) = logits_indices {
            let info = session.inputs().iter().find(|input| input.name == name)
                .with_context(|| format!("declared Native logits-indices input '{name}' is missing; correct the decoder ABI"))?;
            anyhow::ensure!(
                info.dtype == DataType::Int64
                    && info.shape.len() == 1
                    && !kv_inputs.iter().any(|input| input == name),
                "Native logits-indices input '{name}' must be a rank-one INT64 non-state tensor"
            );
        }

        let valid_tokens = io.and_then(|io| io.valid_tokens_input.as_deref());
        if let Some(name) = valid_tokens {
            let info = session.inputs().iter().find(|input| input.name == name)
                .with_context(|| format!("declared Native valid-tokens input '{name}' is missing; correct the decoder ABI"))?;
            anyhow::ensure!(
                info.dtype == DataType::Int64
                    && info.shape.len() == 1
                    && !kv_inputs.iter().any(|input| input == name),
                "Native valid-tokens input '{name}' must be a rank-one INT64 non-state tensor"
            );
            anyhow::ensure!(
                session.device_id().is_host_accessible(),
                "Native valid-tokens input '{name}' requires the host-bound execution path"
            );
        }

        let mut declared_sources = HashMap::new();
        for (name, source) in [
            (token_input.as_deref(), NativeStepInputSource::TokenIds),
            (
                inputs_embeds_input.as_deref(),
                NativeStepInputSource::InputsEmbeds,
            ),
            (
                attention_mask.as_deref(),
                NativeStepInputSource::AttentionMask,
            ),
            (position_ids.as_deref(), NativeStepInputSource::PositionIds),
            (logits_indices, NativeStepInputSource::LogitsIndices),
            (valid_tokens, NativeStepInputSource::ValidTokens),
        ] {
            let Some(name) = name else {
                continue;
            };
            if let Some(existing) = declared_sources.insert(name.to_owned(), source) {
                bail!(
                    "native target decoder metadata assigns input '{name}' to both {existing:?} and {source:?}; each generated step-input role must name a distinct graph port"
                );
            }
        }
        let default_inputs = session
            .graph()
            .overridable_initializer_inputs()
            .filter_map(|id| session.graph().value(id).name.as_deref())
            .collect::<HashSet<_>>();
        let step_inputs = input_names
            .iter()
            .filter(|name| !kv_inputs.contains(name))
            .map(|name| NativeStepInputBinding {
                has_default: default_inputs.contains(name.as_str()),
                name: name.clone(),
                source: declared_sources
                    .get(name)
                    .copied()
                    .unwrap_or(NativeStepInputSource::Routed),
            })
            .collect::<Vec<_>>();
        let required_sequence_source = match sequence_source {
            SequenceInputKind::TokenIds => NativeStepInputSource::TokenIds,
            SequenceInputKind::InputsEmbeds => NativeStepInputSource::InputsEmbeds,
        };
        if !step_inputs
            .iter()
            .any(|binding| binding.source == required_sequence_source)
        {
            bail!(
                "native target decoder metadata sequence_source '{sequence_source:?}' has no matching declared graph input"
            );
        }
        io_span.set_arg("inputs", input_names.len() as u64);
        io_span.set_arg("outputs", output_names.len() as u64);
        io_span.set_arg("kv_pairs", present_to_past.len() as u64);
        io_span.set_arg("step_inputs", step_inputs.len() as u64);
        drop(io_span);

        let cuda = if session.device_id().device_type == DeviceType::Cuda {
            // Inc3a: the CUDA native decoder accepts a metadata-declared
            // `inputs_embeds` sequence source (a fused VLM decoder). Inc3b: it
            // also accepts generic `Routed` non-KV ports — bound as owned per-
            // step device uploads (see `decode_cuda_eager_step_inputs`), so no
            // load-time refusal is needed. Vision cross-KV remains out of scope
            // (blocked on the vision Attention float-mask fixes), but those ports
            // are not declared on a text-decoder contract, so nothing to gate
            // here.
            let attention_mask = attention_mask.as_deref();
            // Resolve the sequence input: token ids (Int64 `[1, 1]`) by default,
            // or a float `inputs_embeds` `[1, 1, hidden]` for a fused decoder.
            let inputs_embeds = if sequence_source == SequenceInputKind::InputsEmbeds {
                let name = inputs_embeds_input.as_deref().context(
                    "native CUDA target decode declares inputs_embeds but is missing its embedding input binding",
                )?;
                let meta = session
                    .inputs()
                    .iter()
                    .find(|meta| meta.name == name)
                    .with_context(|| {
                        format!("missing CUDA inputs_embeds input metadata for '{name}'")
                    })?;
                if !matches!(
                    meta.dtype,
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16
                ) {
                    bail!(
                        "native CUDA inputs_embeds input '{name}' must be f32, f16 or bf16, got {:?} {:?}",
                        meta.dtype,
                        meta.shape
                    );
                }
                let hidden = match meta.shape.iter().copied().next_back() {
                    Some(Dim::Static(value)) => value,
                    _ => bail!(
                        "native CUDA inputs_embeds input '{name}' needs a static hidden dimension, got shape {:?}",
                        meta.shape
                    ),
                };
                Some(CudaEmbedsBinding {
                    name,
                    dtype: meta.dtype,
                    hidden,
                })
            } else {
                None
            };
            // Inc3c: resolve every routed (non-KV, non-generated) port to a fixed
            // single-token device binding so the capture path can replay the step.
            // Dynamic dims (batch / sequence) collapse to 1; static feature dims
            // are kept. The eager path (default) ignores these bindings.
            let routed = step_inputs
                .iter()
                .filter(|binding| binding.source == NativeStepInputSource::Routed)
                .map(|binding| {
                    let meta = session
                        .inputs()
                        .iter()
                        .find(|meta| meta.name == binding.name)
                        .with_context(|| {
                            format!("missing CUDA routed input metadata for '{}'", binding.name)
                        })?;
                    let shape = meta
                        .shape
                        .iter()
                        .map(|dim| match dim {
                            Dim::Static(value) => *value,
                            _ => 1,
                        })
                        .collect::<Vec<usize>>();
                    Ok(CudaRoutedBinding {
                        name: binding.name.as_str(),
                        dtype: meta.dtype,
                        shape,
                    })
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            let token_input = if inputs_embeds.is_some() {
                ""
            } else {
                token_input
                    .as_deref()
                    .context("native CUDA target decode is missing its token input binding")?
            };
            let bytes_per_token = DecodeCudaState::kv_bytes_per_token(
                &session,
                &present_to_past,
                &fixed_state_inputs,
                &csa_record_specs,
            )?;
            let device_memory = cuda_device_memory_snapshot(session.device_id().index as i32).ok();
            let max_len = match cuda_options.kv_max_len {
                Some(0) => bail!("CUDA KV max length must be greater than zero"),
                Some(value) => Some(value),
                None => None,
            };
            let env_max_len = if max_len.is_some() {
                None
            } else {
                cuda_kv_max_len_from_env()?
            };
            let capacity = resolve_cuda_kv_capacity(
                max_len,
                env_max_len,
                cuda_options.metadata_max_len,
                bytes_per_token,
                device_memory,
            )?;
            let runtime_config = nxrt_runtime_config::runtime_config();
            // Live weight offload is a CUDA-EP feature and is mutually exclusive
            // with graph capture; when the CUDA EP isn't compiled in there is no
            // pager, so offload is unconditionally off here.
            #[cfg(feature = "native-cuda")]
            let weight_offload_enabled = cuda_options
                .weight_offload_enabled
                .unwrap_or_else(|| nxrt_ep_api::offload::DeviceOffloadPolicy::from_env().enabled);
            #[cfg(not(feature = "native-cuda"))]
            let weight_offload_enabled = false;
            // Issue #716: offload no longer forces capture OFF when it runs on
            // the stable-VA VMM paging path. Pass the three-state Option through
            // so the decline message can distinguish "policy proved unstable"
            // (`Some(false)`) from "no policy supplied, conservative default"
            // (`None`) — collapsing them to a bool here is what let a plumbing
            // gap read as a runtime limitation.
            let weight_offload_stable_va = cuda_options.weight_offload_stable_va;
            let graph_capture = resolve_graph_capture_decision(
                cuda_options.graph_capture,
                runtime_config.cuda_graph.is_some(),
                runtime_config.cuda_graph.unwrap_or(false),
                GraphCaptureStructuralSafety {
                    device_is_cuda: true,
                    kv_ownership,
                },
                weight_offload_enabled,
                weight_offload_stable_va,
            );
            let mut span = nxrt_ort::prof_span!("native.cuda_kv_alloc");
            span.set_arg("max_len", capacity.max_len as u64);
            span.set_arg("kv_pairs", present_to_past.len() as u64);
            span.set_arg("graph_capture", graph_capture.is_enabled());
            let kv_layout = crate::native_decode::cuda::resolve_cuda_kv_layout(
                io.and_then(|io| io.kv_layout.as_ref()),
            );
            Some(DecodeCudaState::new(
                &mut session,
                DecodeCudaIo {
                    input_ids: token_input,
                    inputs_embeds,
                    attention_mask,
                    position_ids: position_ids.as_deref(),
                    logits_indices,
                    logits: &logits,
                    routed,
                },
                &present_to_past,
                &fixed_state_inputs,
                &csa_record_specs,
                &csa_carry_specs,
                capacity,
                graph_capture,
                position_rank,
                kv_layout,
                cuda_options.decode_batch,
            )?)
        } else {
            None
        };

        let requested_slot_batch = if cuda.is_none() {
            crate::config::resolve_native_decode_batch(cuda_options.decode_batch)?
        } else {
            1
        };
        // Slots swap the past map, not session-owned KV or mutable node state.
        // Choose their backing before allocating optional persistent buffers.
        let requested_slot_batch = if requested_slot_batch >= 2 {
            match super::node_state::has_execution_state(&mut session) {
                Ok(false) => requested_slot_batch,
                Ok(true) => {
                    tracing::debug!("declining native slot batching: graph has mutable node state");
                    1
                }
                Err(error) => {
                    tracing::debug!(
                        %error,
                        "declining native slot batching: could not inventory graph state"
                    );
                    1
                }
            }
        } else {
            requested_slot_batch
        };
        let use_slot_owned_cpu_state = requested_slot_batch >= 2
            && session.device_id().device_type == DeviceType::Cpu
            && present_to_past.values().all(|past| {
                state_bindings
                    .get(past)
                    .is_some_and(|binding| binding.exact_cpu_update.is_some())
            });
        let use_persistent_cpu_kv =
            !use_slot_owned_cpu_state && session.device_id().device_type != DeviceType::Cuda;

        // Persistent in-place CPU KV: eligible only for pure-attention decoders
        // (no recurrent state pairs, which are replaced wholesale each step and
        // cannot be appended in place) running on the CPU device. Any ineligible
        // KV geometry declines transparently with debug diagnostics.
        let cpu_kv = if use_persistent_cpu_kv
            && state_bindings.replacements().next().is_none()
            && state_pairs.is_empty()
        {
            let max_len = cpu_inplace_kv_max_len_from_env()?;
            let mut span = nxrt_ort::prof_span!("native.cpu_kv_alloc");
            span.set_arg("max_len", max_len as u64);
            span.set_arg("kv_pairs", present_to_past.len() as u64);
            DecodeCpuKvState::new(
                &mut session,
                &present_to_past,
                max_len,
                state_scope.as_ref(),
            )?
        } else {
            if use_persistent_cpu_kv && !present_to_past.is_empty() {
                tracing::debug!(
                    replacement_states = state_bindings.replacements().count(),
                    recurrent_state_pairs = state_pairs.len(),
                    "declining native CPU in-place KV cache: decoder has recurrent or replacement state pairs"
                );
            }
            None
        };

        let has_plugin_fused = graph_has_plugin_fused(session.graph());
        let uses_decode_pool = graph_uses_decode_pool(session.graph());
        let compact_gqa = paged_gqa::CompactGqaBinding::resolve(session.graph())?;
        let cpu_kv = if use_persistent_cpu_kv
            && cpu_kv.is_none()
            && !has_plugin_fused
            && compact_gqa.is_empty()
            && compressed_state.is_empty()
            && !state_bindings.has_bounded_replacement()
            && io
                .and_then(|abi| super::prefix_window::Binding::resolve(session.graph(), abi))
                .is_none()
        {
            let max_len = cpu_inplace_kv_max_len_from_env()?;
            DecodeCpuKvState::new_storage_attention(
                &mut session,
                &present_to_past,
                &state_bindings,
                max_len,
                state_scope.as_ref(),
            )?
        } else {
            cpu_kv
        };
        let mut compressed_state_stats = CompressedStatePathStats {
            manifest_lookups: u64::from(!compressed_state.is_empty()),
            ..CompressedStatePathStats::default()
        };
        if let Some(cuda) = &cuda {
            let device_allocations = u64::try_from(compressed_state.device_binding_count())
                .context("compressed-state device binding count exceeds u64")?;
            let (device_zero_fills, device_zero_fill_bytes) = cuda.csa_initialization_census();
            compressed_state_stats.device_allocations = device_allocations;
            compressed_state_stats.device_zero_fills = device_zero_fills;
            compressed_state_stats.device_zero_fill_bytes = device_zero_fill_bytes;
            compressed_state_stats.telemetry_updates = u64::from(device_allocations > 0);
        }
        let prefix_window = if session.device_id().device_type == DeviceType::Cpu
            && cpu_kv.is_none()
            && !has_plugin_fused
            && compact_gqa.is_empty()
        {
            io.and_then(|abi| super::prefix_window::Binding::resolve(session.graph(), abi))
        } else {
            None
        };
        for compact in &compact_gqa {
            anyhow::ensure!(
                session.device_id().device_type == DeviceType::Cpu
                    && cpu_kv.is_none()
                    && compact
                        .past
                        .iter()
                        .all(|name| present_to_past.values().any(|past| past == name)),
                "private compact GQA requires paired Host state ports on the non-aliasing Native CPU path; lower an admitted sliding-attention decoder"
            );
        }
        let has_sparse_indexed_attention = has_plugin_fused && {
            let mut saw_attention = false;
            let mut all_sparse = true;
            for node in session.graph().nodes().values() {
                let Some(body) = nxrt_session::plugin_interop::plugin_shape_graph(node) else {
                    continue;
                };
                for attn in body.nodes().values() {
                    if !attn.is_default_domain() || attn.op_type != "Attention" {
                        continue;
                    }
                    saw_attention = true;
                    let is_sparse_vis = attn
                        .inputs()
                        .get(3)
                        .copied()
                        .flatten()
                        .and_then(|mask| body.value(mask).producer())
                        .map(|pid| body.node(pid))
                        .filter(|unsq| unsq.is_default_domain() && unsq.op_type == "Unsqueeze")
                        .and_then(|unsq| unsq.inputs().first().copied().flatten())
                        .and_then(|vis| body.value(vis).producer())
                        .map(|pid| body.node(pid))
                        .filter(|gt| gt.is_default_domain() && gt.op_type == "Greater")
                        .and_then(|gt| gt.inputs().first().copied().flatten())
                        .and_then(|cnt| body.value(cnt).producer())
                        .map(|pid| body.node(pid))
                        .is_some_and(|sc| {
                            sc.is_default_domain()
                                && sc.op_type == "ScatterElements"
                                && sc.attr("reduction").and_then(|v| v.as_str()) == Some("add")
                        });
                    if !is_sparse_vis {
                        all_sparse = false;
                        break;
                    }
                }
            }
            saw_attention && all_sparse
        };
        let mut decoder = Self {
            program_context: None,
            target_verification: nxrt_metadata::TargetVerification::Sequential,
            state_identity: None,
            fixed_prefix_identity: None,
            physical_output_origin: Arc::new(()),
            cpu_owner_isolation: false,
            placement_run: None,
            prefill_worker: None,
            prefill_load: None,
            fixed_pipeline: None,
            semantic_payload_scope: state_scope,
            shared_state_allocator,
            shared_state_pool: None,
            shared_prefix_outputs: false,
            device_sampler: has_plugin_fused
                .then_some(plugin_ep)
                .flatten()
                .map(device_sampler::DeviceLogitsSampler::new),
            prefill_progress: None,
            kv_dirty_rows: 0,
            requested_slot_batch,
            snapshot_funding: None,
            #[cfg(feature = "native-cuda")]
            cuda_owner_recipe: None,
            #[cfg(feature = "native-cuda")]
            cuda_owner_leases: None,
            session,
            resident_plan: None,
            compact_gqa,
            prefix_window,
            step_inputs,
            request_bindings: None,
            parameter_inputs: Vec::new(),
            conditioning_identity: None,
            exact_source_ports: io
                .into_iter()
                .flat_map(|abi| {
                    abi.encoder_hidden_states_input
                        .iter()
                        .chain(abi.cross_kv_inputs.iter().flatten())
                })
                .cloned()
                .collect(),
            logits,
            conditioning_outputs: hidden_output.iter().cloned().collect::<Vec<_>>().into(),
            hidden_output,
            kv_inputs,
            present_to_past,
            state_bindings,
            fixed_attention_context,
            compressed_state,
            compressed_state_stats,
            past: NativePastMap::empty(),
            cuda,
            cpu_kv,
            cpu_step_cache: cpu::CpuStepInputCache::default(),
            trace: TraceContext::noop(),
            current_len: 0,
            last_conditioning: None,
            last_verify_traces: None,
            last_mtp_hidden: None,
            last_mtp_hidden_rows: None,
            last_tap_features: None,
            verify_trace_commits: 0,
            uses_decode_pool,
            has_plugin_fused,
            has_sparse_indexed_attention,
            #[cfg(target_os = "macos")]
            retained_host_kv_allocator: None,
            position_rank,
            position_dtype,
            decode_inline: DecodeInlineState::Untried,
            prefill_chunk_size: None,
            interactive_prefill_chunk_cap: None,
            prefill_query_padding: true,
            #[cfg(test)]
            fail_next_reset: false,
            #[cfg(test)]
            panic_next_reset: false,
            #[cfg(test)]
            fail_past_restores: 0,
            #[cfg(test)]
            panic_past_restores: false,
            #[cfg(test)]
            fail_rewind_after: None,
        };
        if decoder.session.device_id().is_host_accessible() {
            decoder.past = decoder.initial_replacement_map()?;
        }
        Ok(decoder)
    }
}
