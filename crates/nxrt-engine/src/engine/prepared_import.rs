//! Sealed in-memory bare-container capability used by Engine and Server front doors.
use super::*;
use crate::{ModelLoadControl, ModelLoadPhase};
use anyhow::ensure;
use nxrt_model_io::gguf_source::GgufSourceSelection;
use std::{path::Path, sync::Arc};

/// Source digests bind GGUF weights by key. Also bind the executable graph and
/// resolved tokenizer. Bump the shared tag when execution or tokenization
/// semantics change without changing either representation.
#[cfg(feature = "native-backend")]
pub(super) fn hash_gguf_program(
    hash: &mut sha2::Sha256,
    graph: &nxrt_ir::Graph,
    tokenizer: &Tokenizer,
) -> anyhow::Result<()> {
    use crate::state_identity::{hash_tokenizer_program, part};
    part(hash, b"nxrt.gguf-program.v1");
    part(
        hash,
        &nxrt_loader::encoder::keyed_graph_digest(graph)
            .context("identify generated GGUF graph before weight binding")?,
    );
    let program = serde_json::to_value(tokenizer.inner())
        .context("serialize GGUF tokenizer for prepared model identity")?;
    hash_tokenizer_program(hash, tokenizer, &program)
}

#[cfg(feature = "native-backend")]
pub(super) fn hash_gguf_components(
    hash: &mut sha2::Sha256,
    graphs: &std::collections::BTreeMap<String, crate::pipeline::NativeComponentGraph>,
) -> anyhow::Result<()> {
    use crate::state_identity::part;
    part(hash, &(graphs.len() as u64).to_le_bytes());
    for (name, component) in graphs {
        part(hash, name.as_bytes());
        // Bind each graph to the actual ordered group it reads. The same
        // initializer name may occur in both decoder and companion files.
        part(hash, &(component.weights.len() as u64).to_le_bytes());
        for file in &component.weights {
            let source = file.admitted_source().with_context(|| format!(
                "GGUF component {name:?} has a path-only weight binding; prepare it with the admitted source group"
            ))?;
            part(hash, &source.digest());
        }
        part(
            hash,
            &nxrt_loader::encoder::keyed_graph_digest(&component.graph)
                .with_context(|| format!("identify prepared GGUF component {name:?}"))?,
        );
    }
    Ok(())
}

#[cfg(feature = "native-backend")]
#[derive(Clone, Copy, Debug)]
pub(super) struct PreparedAudioGeometry {
    pub(super) max_context: usize,
    pub(super) sample_rate: u32,
    pub(super) hop_length: usize,
    pub(super) total_frame_stride: usize,
}
/// Concrete public media edges declared by a prepared paired graph product.
#[derive(Debug, Clone, Copy)]
pub struct ImageInputContract {
    pub encoded_input: &'static str,
    pub insertion_input: &'static str,
    pub context_limit: usize,
    geometry: ImageFeatureGeometry,
}

#[derive(Debug, Clone, Copy)]
enum ImageFeatureGeometry {
    #[cfg_attr(not(feature = "native-backend"), allow(dead_code))]
    Fixed(usize),
    #[cfg(feature = "native-backend")]
    Unpadded(nxrt_mobius::gguf::clip::UnpaddedImageContract),
}

impl ImageInputContract {
    #[cfg(feature = "native-backend")]
    pub(super) fn paired(
        feature_positions: usize,
        context_limit: usize,
        unpadded: Option<nxrt_mobius::gguf::clip::UnpaddedImageContract>,
    ) -> Self {
        Self {
            encoded_input: "image.encoded",
            insertion_input: "image.insert_at",
            context_limit,
            geometry: unpadded.map_or(
                ImageFeatureGeometry::Fixed(feature_positions),
                ImageFeatureGeometry::Unpadded,
            ),
        }
    }

    /// Place the projector's lexical end marker after its last feature row.
    pub fn suffix_with_end_marker<'a>(&self, suffix: &'a str) -> std::borrow::Cow<'a, str> {
        #[cfg(feature = "native-backend")]
        if let ImageFeatureGeometry::Unpadded(profile) = self.geometry
            && let Some(marker) = profile.end_marker
            && !suffix.starts_with(marker)
        {
            return std::borrow::Cow::Owned(format!("{marker}{suffix}"));
        }
        std::borrow::Cow::Borrowed(suffix)
    }

    /// Returns a count known before retrieving the image, if its grid is fixed.
    pub fn fixed_feature_positions(&self) -> Option<usize> {
        match self.geometry {
            ImageFeatureGeometry::Fixed(positions) => Some(positions),
            #[cfg(feature = "native-backend")]
            ImageFeatureGeometry::Unpadded(_) => None,
        }
    }

    /// Projected rows for the actual admitted image geometry, including separators.
    pub fn feature_positions_for(&self, encoded: &[u8]) -> anyhow::Result<usize> {
        let _ = encoded;
        match self.geometry {
            ImageFeatureGeometry::Fixed(positions) => Ok(positions),
            #[cfg(feature = "native-backend")]
            ImageFeatureGeometry::Unpadded(profile) => {
                use nxrt_preprocess::image::{ImageGridPlan, encoded_image_dimensions};
                let plan = ImageGridPlan::for_longest_edge_resize(
                    encoded_image_dimensions(encoded)?,
                    profile.patch_size,
                    profile.merge_size,
                    profile.max_edge,
                )?;
                Ok(plan.merged_feature_count()
                    + if profile.row_break {
                        plan.merged_grid().1 - 1
                    } else {
                        0
                    })
            }
        }
    }
}

/// A resolved model source. Its private imported product keeps the original
/// admitted mapping, executable graph and typed contracts together.
pub struct PreparedModel {
    directory: ModelDirectory,
    original_source: std::path::PathBuf,
    control: ModelLoadControl,
    provider: Option<crate::memory_authority::SharedMemoryAuthorityProvider>,
    #[cfg(feature = "native-backend")]
    imported: Option<Arc<PreparedImport>>,
    #[cfg(feature = "native-backend")]
    file_workflow: Option<Arc<crate::pipeline::PreparedFileWorkflow>>,
    gguf_metadata_cache: std::sync::OnceLock<std::collections::BTreeMap<String, String>>,
}
impl PreparedModel {
    /// Return `ai.ggml.gguf.*` model metadata properties carried by this prepared
    /// model, reading from the in-memory translated IR graph when imported from
    /// GGUF or from the ONNX `ModelProto.metadata_props` for file-backed ONNX
    /// models (cached after the first read, including an empty result).
    pub fn gguf_model_metadata(&self) -> std::collections::BTreeMap<String, String> {
        self.gguf_metadata_cache
            .get_or_init(|| {
                const PREFIX: &str = "ai.ggml.gguf.";
                let mut out = std::collections::BTreeMap::new();
                #[cfg(feature = "native-backend")]
                if let Some(imported) = &self.imported {
                    for entry in imported.graph.model_metadata_props.iter() {
                        if let Some(stripped) = entry.key.strip_prefix(PREFIX) {
                            out.insert(stripped.to_owned(), entry.value.clone());
                        }
                    }
                    return out;
                }
                if self.directory.model_path.is_file()
                    && self
                        .directory
                        .model_path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
                    && let Ok(props) = nxrt_loader::read_model_metadata_props_with_prefix(
                        &self.directory.model_path,
                        PREFIX,
                    )
                {
                    for (k, v) in props {
                        if let Some(stripped) = k.strip_prefix(PREFIX) {
                            out.insert(stripped.to_owned(), v);
                        }
                    }
                }
                out
            })
            .clone()
    }

    #[cfg(all(test, feature = "native-backend"))]
    pub(crate) fn admitted_gguf_sources_for_test(
        &self,
    ) -> anyhow::Result<&[nxrt_loader::AdmittedWeightSource]> {
        Ok(&self
            .import()
            .context("test requires a prepared bare GGUF source")?
            .sources)
    }

    /// Opt in to a standalone all-visible, fixed-capacity Host decoder with one
    /// admitted growth transition. This owner is independent of every Engine
    /// conversation. The default prepared graph is not changed. The larger
    /// capacity must fit within this model's prepared context ceiling.
    #[cfg(feature = "native-backend")]
    pub fn open_fixed_capacity_host_decoder(
        &self,
        initial: std::num::NonZeroUsize,
        larger: std::num::NonZeroUsize,
    ) -> anyhow::Result<crate::native_decode::FixedCapacityHostDecoder> {
        self.checkpoint(ModelLoadPhase::BuildGraph)?;
        let imported = self.import().context(
            "fixed-capacity Host growth requires an original bare GGUF source; prepare the complete GGUF group",
        )?;
        ensure!(
            imported.device == crate::NativeDecodeDevice::Cpu
                && imported.adapter_product.is_none()
                && imported.paired_workflow.is_none()
                && imported.companion_sources.is_empty()
                && imported.config_sources.is_empty()
                && imported.image_geometry.is_none()
                && imported.audio_geometry.is_none(),
            "fixed-capacity Host growth requires a Native CPU token-only GGUF without adapters, companion inputs, or custom model configuration; retain the ordinary decoder for this source"
        );
        ensure!(
            larger.get() <= imported.effective_context,
            "fixed-capacity Host growth {initial} -> {larger} exceeds the prepared context ceiling {}; prepare the model with a context limit of at least {larger}, or request a smaller destination within this ceiling",
            imported.effective_context,
        );
        let mut options = imported.build_options;
        options.cache_dtype = nxrt_ir::DataType::Float16;
        let (cpu, scope) = imported.planning.exclusive_cpu_resources()
            .context("admit exclusive fixed-capacity Host execution on the prepared source's memory authority")?;
        let decoder = crate::native_decode::FixedCapacityHostDecoder::open(
            &imported.sources,
            options,
            (initial.get(), larger.get()),
            cpu,
            scope,
            imported.mapping.clone(),
            imported.onnx_load_limits,
        )?;
        self.checkpoint(ModelLoadPhase::PublishModel)?;
        Ok(decoder)
    }

    /// Open an independent decoder over the already-admitted bare GGUF graph.
    /// The caller selects a Host-staged provider, using the supplied CPU
    /// provider for staging and fallback. The original source ownership and
    /// native decoder state stay under this prepared model's Host authority.
    #[cfg(feature = "native-backend")]
    pub fn open_host_staged_decoder(
        &self,
        dimensions: &[(String, usize, usize)],
        make_provider: impl FnOnce(
            Arc<dyn nxrt_ep_api::ExecutionProvider>,
        ) -> anyhow::Result<Arc<dyn nxrt_ep_api::ExecutionProvider>>,
    ) -> anyhow::Result<crate::native_decode::NativeDecodeSession> {
        self.checkpoint(ModelLoadPhase::BuildGraph)?;
        let imported = self.import().context(
            "Host-staged decoder requires an admitted bare GGUF source; prepare the complete GGUF group",
        )?;
        ensure!(
            imported.device == crate::NativeDecodeDevice::Cpu
                && imported.adapter_product.is_none()
                && imported.paired_workflow.is_none()
                && imported.companion_sources.is_empty(),
            "Host-staged decoder requires a GGUF prepared for Native CPU without adapters \
             or companion graphs; supply a token-only source and select the in-process \
             provider when opening the decoder"
        );
        imported.verify_sources_unchanged()?;
        let io = imported.metadata.decoder_io().context(
            "prepared GGUF has no decoder I/O contract; prepare a causal decoder, not an encoder or decision graph",
        )?;
        let (cpu, scope) = imported.planning.exclusive_cpu_resources()?;
        let cpu: Arc<dyn nxrt_ep_api::ExecutionProvider> = Arc::new(
            nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(cpu)
                .context("initialize the prepared decoder's Host execution resources")?,
        );
        let domain = cpu
            .resource_domain()
            .context("missing prepared CPU resource domain")?;
        let funding = scope.host_resource_funding()?;
        let provider =
            make_provider(Arc::clone(&cpu)).context("initialize Host-staged decoder provider")?;
        ensure!(
            provider.device_id().is_host_accessible()
                && provider
                    .host_payload_funding()
                    .is_some_and(|proof| funding.matches_host_payload(&proof)),
            "provider '{}' does not stage tensors under the prepared Host authority; \
             retain and delegate the supplied CPU allocation owner",
            provider.name()
        );
        let mut builder = nxrt_session::InferenceSession::builder()
            .model_graph_with_keyed_weights(imported.graph.clone(), imported.keyed_files.clone())
            .external_weight_mapping_admission(imported.mapping.clone())
            .load_limits(imported.onnx_load_limits)
            .option("optimization", "basic")
            .execution_resources(Arc::new(nxrt_ep_api::resources::ExecutionResources::new(
                domain.clone(),
                vec![],
            )?))
            .sibling_executor_storage(nxrt_session::SiblingStoragePolicy::HostFunding(
                nxrt_session::HostExecutorFunding::new(funding)?,
            ))
            .cpu_fallback_provider(cpu)
            .execution_provider(provider)
            .runtime_policy(crate::native_decode_device::session_runtime_policy());
        for (port, axis, extent) in dimensions {
            builder = builder.dimension_override(port, *axis, *extent);
        }
        let mut decoder =
            crate::native_decode::NativeDecodeSession::from_session_with_cuda_options_and_io(
                builder
                    .build()
                    .context("build the prepared Host-staged decoder graph")?,
                crate::native_decode::NativeDecodeCudaOptions {
                    metadata_max_len: Some(imported.effective_context),
                    ..Default::default()
                },
                Some(io),
                Some(scope),
            )?;
        if imported.fixed_attention && dimensions.is_empty() {
            decoder.fixed_prefix_identity = Some(imported.identity);
        }
        self.checkpoint(ModelLoadPhase::PublishModel)?;
        Ok(decoder)
    }

    #[cfg(feature = "native-backend")]
    pub(super) fn hosted_workflow(&self) -> Option<crate::pipeline::HostedWorkflowSource<'_>> {
        self.file_workflow
            .as_deref()
            .map(crate::pipeline::HostedWorkflowSource::Files)
            .or_else(|| {
                self.imported
                    .as_ref()
                    .and_then(|imported| imported.paired_workflow.as_deref())
                    .filter(|product| product.uses_hosted_decoder())
                    .map(crate::pipeline::HostedWorkflowSource::Keyed)
            })
    }
    #[cfg(feature = "native-backend")]
    pub(super) fn from_file_workflow(
        original_source: &Path,
        product: crate::pipeline::PreparedFileWorkflow,
        provider: Option<&crate::memory_authority::SharedMemoryAuthorityProvider>,
        control: ModelLoadControl,
    ) -> anyhow::Result<Arc<Self>> {
        let source = crate::pipeline::HostedWorkflowSource::Files(&product);
        let name = source.hosted_decoder()?;
        let directory = source.directory();
        let tokenizer_asset = directory
            .tokenizer_assets
            .per_component
            .get(name)
            .or(directory.tokenizer_assets.shared.as_ref())
            .context("original hosted decoder tokenizer disappeared from its prepared directory")?
            .clone();
        let model = ModelDirectory {
            root: directory.root.clone(),
            model_path: directory
                .model_paths
                .get(name)
                .with_context(|| format!("original hosted decoder '{name}' has no source path"))?
                .clone(),
            tokenizer_asset,
            metadata_path: directory.metadata_path.clone(),
        };
        Ok(Arc::new(Self {
            directory: model,
            original_source: original_source.to_path_buf(),
            control,
            provider: provider.cloned(),
            imported: None,
            file_workflow: Some(Arc::new(product)),
            gguf_metadata_cache: std::sync::OnceLock::new(),
        }))
    }
    #[cfg(feature = "native-backend")]
    pub(super) fn native_source(&self) -> crate::native_model_source::NativeModelSource {
        match &self.imported {
            Some(imported) => crate::native_model_source::NativeModelSource::KeyedGraph(Box::new(
                imported.graph.clone(),
            )),
            None => crate::native_model_source::NativeModelSource::File(
                self.directory.model_path.clone(),
            ),
        }
    }
    pub(super) fn metadata_hints(
        &self,
        limits: &nxrt_loader::OnnxLoadLimits,
    ) -> anyhow::Result<MetadataHints> {
        #[cfg(feature = "native-backend")]
        if let Some(imported) = &self.imported {
            return Ok(MetadataHints::scan(
                imported
                    .graph
                    .model_metadata_props
                    .iter()
                    .map(|entry| onnx_std::HintEntry {
                        scope: onnx_std::HintScope::Model,
                        source: onnx_std::HintSource::OnnxMetadata,
                        key: entry.key.clone(),
                        value: entry.value.clone(),
                    }),
            ));
        }
        load_model_metadata_hints(&self.directory.model_path, limits)
    }
    #[cfg(feature = "native-backend")]
    pub(super) fn native_graph_io(
        &self,
        kv_inputs: &[String],
        kv_outputs: &[String],
        limits: &nxrt_loader::OnnxLoadLimits,
    ) -> anyhow::Result<nxrt_model_io::GraphIoMetadata> {
        match &self.imported {
            Some(imported) => Ok(nxrt_model_io::graph_io_from_ir(&imported.graph)?),
            None => Ok(nxrt_model_io::graph_io_from_model_path_for_kv_pairs(
                &self.directory.model_path,
                kv_inputs,
                kv_outputs,
                limits,
            )?),
        }
    }
    /// Borrow actual prepared workflow contracts without reading source siblings.
    pub fn pipeline_directory(&self) -> Option<&nxrt_model_io::PipelineModelDirectory> {
        #[cfg(feature = "native-backend")]
        if let Some(workflow) = &self.file_workflow {
            return Some(&workflow.directory);
        }
        #[cfg(feature = "native-backend")]
        if let Some(workflow) = self
            .imported
            .as_ref()
            .and_then(|imported| imported.paired_workflow.as_ref())
        {
            return Some(&workflow.directory);
        }
        None
    }
    pub(crate) fn has_prepared_audio_span(&self) -> bool {
        #[cfg(feature = "native-backend")]
        {
            self.import()
                .and_then(|imported| imported.audio_geometry)
                .is_some()
        }
        #[cfg(not(feature = "native-backend"))]
        {
            false
        }
    }

    pub fn image_input_contract(&self) -> Option<ImageInputContract> {
        #[cfg(feature = "native-backend")]
        if let Some(imported) = &self.imported {
            return imported.image_geometry;
        }
        None
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn windowed_image_worker(
        &self,
    ) -> Option<&crate::multimodal::windowed_image::WindowedImageWorker> {
        self.import()
            .and_then(|imported| imported.windowed_image.as_ref())
    }

    /// Whether this model was explicitly prepared for the Native CPU still-image worker.
    #[cfg(feature = "native-backend")]
    pub fn has_windowed_image_worker(&self) -> bool {
        self.windowed_image_worker()
            .is_some_and(|worker| worker.kv_tier() == nxrt_memory_api::Tier::Host)
    }

    /// Validate the decoder's actual reserved image roles and the lower bound
    /// on prefill rows before acquiring the encoded image.
    /// The caller renders the typed image and empty-part control with the
    /// same template and settings. This checks their token boundaries; it
    /// does not attest who rendered the supplied strings.
    #[cfg(feature = "native-backend")]
    pub fn prepare_windowed_chat_prompt(
        self: &Arc<Self>,
        rendered: &str,
        empty_image_control: &str,
        max_prompt_rows: usize,
    ) -> anyhow::Result<crate::multimodal::windowed_image::PreparedWindowedChatPrompt> {
        let worker = self.windowed_image_worker().context(
            "windowed chat image requires the explicit Native CPU worker and its original mmproj",
        )?;
        let tokenizer = self.tokenizer()?;
        let encode = |prompt| {
            tokenizer.encode_with_options(
                prompt,
                nxrt_model_io::TokenizationOptions {
                    add_special: false,
                    parse_special: true,
                },
            )
        };
        worker.prepare_chat_prompt(
            Arc::clone(self),
            encode(rendered).context("tokenize the complete typed image chat prompt")?,
            &encode(empty_image_control).context("tokenize the complete empty image control")?,
            max_prompt_rows,
        )
    }

    pub fn model_directory(&self) -> &ModelDirectory {
        &self.directory
    }
    pub(super) fn original_source(&self) -> &Path {
        &self.original_source
    }
    pub fn load_control(&self) -> &ModelLoadControl {
        &self.control
    }
    pub fn checkpoint(&self, phase: ModelLoadPhase) -> anyhow::Result<()> {
        self.control.check(phase)?;
        #[cfg(feature = "native-backend")]
        if let Some(imported) = &self.imported {
            imported.verify_sources_unchanged()?;
        }
        Ok(())
    }
    /// Identity of the prepared program, tokenizer, metadata and original
    /// sources. Reuse the digest computed during import for placement checks.
    #[cfg(feature = "native-backend")]
    pub fn import_identity(&self) -> Option<[u8; 32]> {
        self.import().map(|source| source.identity)
    }

    pub fn is_imported(&self) -> bool {
        #[cfg(feature = "native-backend")]
        {
            self.imported.is_some()
        }
        #[cfg(not(feature = "native-backend"))]
        {
            false
        }
    }
    pub fn chat_template(&self) -> Option<&nxrt_model_io::ChatTemplate> {
        #[cfg(feature = "native-backend")]
        if let Some(imported) = &self.imported {
            return imported.chat_template.as_ref();
        }
        None
    }
    pub(super) fn validate_authority(
        &self,
        config: &EngineConfig,
        provider: Option<&crate::memory_authority::SharedMemoryAuthorityProvider>,
    ) -> anyhow::Result<()> {
        let windowed_peak_kv_bytes = config.gguf_import.windowed_image_peak_kv_bytes()?;
        #[cfg(not(feature = "native-cuda"))]
        ensure!(
            config
                .gguf_import
                .windowed_cuda_image_max_peak_kv_bytes
                .is_none(),
            "disposable windowed CUDA image generation requires a build with native-cuda; select the Native CPU worker or rebuild with native-cuda"
        );
        #[cfg(feature = "native-cuda")]
        if config
            .gguf_import
            .windowed_cuda_image_max_peak_kv_bytes
            .is_some()
        {
            ensure!(
                config.native_shared_kv_axes.is_none()
                    && config.host_placement.is_none()
                    && config.host_prefill.is_none()
                    && config.fixed_pipeline.is_none()
                    && config.startup_lora.is_empty()
                    && config.draft_model.is_none()
                    && matches!(config.speculative_mode, crate::SpeculativeMode::None)
                    && matches!(config.kv_connector.backend, crate::KvConnectorBackend::Null)
                    && crate::config::resolve_native_decode_batch(config.native_decode_batch)? == 1,
                "disposable windowed CUDA images require a dedicated single-sequence decoder without shared KV, split placement, adapters, speculation, or an external KV connector"
            );
        }
        ensure!(
            self.is_imported() || windowed_peak_kv_bytes.is_none(),
            "windowed image worker requires a prepared original GGUF decoder and its mmproj; the selected package has no such worker"
        );
        ensure!(
            self.is_imported() || !config.gguf_import.has_source_configs(),
            "prepared package has no GGUF JSON source configuration consumer; remove --hf-config/--gguf-source-config or prepare the original GGUF source with those explicit configurations"
        );
        #[cfg(feature = "native-backend")]
        if self.file_workflow.is_some() {
            ensure!(
                config.decode_backend == EngineDecodeBackend::Native
                    && config
                        .native_device
                        .as_ref()
                        .is_none_or(|device| device == &crate::NativeDecodeDevice::Cpu),
                "prepared original hosted workflow requires its actual Native CPU placement; prepare a different source plan before selecting another backend/device"
            );
        }
        if self.is_imported() {
            #[cfg(feature = "native-backend")]
            {
                let imported = self.imported.as_ref().unwrap();
                if !config.startup_lora.is_empty() {
                    imported.adapter_product.as_ref().context("prepared GGUF has no complete original GGUF linear adapter source product; prepare a fresh model with the actual startup sources before enabling LoRA")?.validate_capacity(config.startup_lora.len())?;
                }
                let requested = config_selections(&config.gguf_import)?;
                ensure!(
                    requested.len() == imported.config_sources.len(),
                    "prepared GGUF configuration role set changed (admitted {:?}, requested {:?}); prepare a fresh capability instead of adding/removing an admitted config role",
                    imported.config_sources.keys().collect::<Vec<_>>(),
                    requested.keys().collect::<Vec<_>>()
                );
                for (role, admitted) in &imported.config_sources {
                    ensure!(
                        requested
                            .get(role)
                            .is_some_and(|path| path == &admitted.selection
                                || path == admitted.source.source().path()),
                        "prepared GGUF configuration selection for role {role:?} changed (admitted {}, requested {:?}); prepare a fresh capability for the selected source",
                        admitted.selection.display(),
                        requested.get(role)
                    );
                }
                let requested = config
                    .mmproj
                    .as_ref()
                    .map(GgufSourceSelection::absolute)
                    .transpose()?;
                let known = &imported.companion_selection;
                let canonical = if imported.companion_sources.is_empty() {
                    None
                } else {
                    Some(GgufSourceSelection::exact(
                        imported
                            .companion_sources
                            .iter()
                            .map(|s| s.source().path().to_path_buf())
                            .collect(),
                    )?)
                };
                let canonical_entry = imported
                    .companion_sources
                    .first()
                    .map(|s| GgufSourceSelection::Discover(s.source().path().to_path_buf()));
                ensure!(
                    requested == *known || requested == canonical || requested == canonical_entry,
                    "prepared model companion source selection changed; prepare a fresh capability instead of adding/removing/replacing its admitted member role"
                );
                ensure!(
                    config.decode_backend != EngineDecodeBackend::Ort
                        && config.native_device.as_ref().is_none_or(
                            |requested| requested == &self.imported.as_ref().unwrap().device
                        ),
                    "prepared GGUF capability requires its admitted Native placement {:?}, received backend {:?} and device {:?}; leave the device unset to inherit it, or prepare a fresh capability for a different target/cache configuration",
                    imported.device,
                    config.decode_backend,
                    config.native_device
                );
                let imported = self.imported.as_ref().unwrap();
                let effective_context =
                    config.context_limit.map_or(imported.source_context, |cap| {
                        imported.source_context.min(cap.get())
                    });
                ensure!(
                    effective_context == imported.effective_context,
                    "prepared GGUF effective context {} differs from requested {effective_context}; prepare a fresh capability for the new context ceiling",
                    imported.effective_context
                );
                ensure!(
                    config
                        .gguf_import
                        .kv_storage
                        .is_none_or(|storage| storage == imported.kv_storage)
                        && imported.fixed_attention == config.gguf_import.fixed_attention
                        && imported
                            .windowed_image
                            .as_ref()
                            .map(|worker| worker.max_peak_kv_bytes())
                            == windowed_peak_kv_bytes
                        && imported.windowed_image.as_ref().is_none_or(|worker| {
                            (worker.kv_tier() == nxrt_memory_api::Tier::Device)
                                == config
                                    .gguf_import
                                    .windowed_cuda_image_max_peak_kv_bytes
                                    .is_some()
                        }),
                    "prepared GGUF KV storage, attention layout or windowed image policy differs from the load policy; prepare a fresh capability for the new graph or limit"
                );
            }
            #[cfg(not(feature = "native-backend"))]
            let _ = config;
            ensure!(
                match (&self.provider, provider) {
                    (None, None) => true,
                    (Some(original), Some(actual)) => Arc::ptr_eq(original, actual),
                    _ => false,
                },
                "prepared GGUF capability belongs to a different Host/process authority provider; prepare and load with the same authority instead of transferring an admitted mapping into another governor"
            );
        }
        Ok(())
    }
    /// Borrow the sealed imported model's typed inference facts without reading
    /// any files. Ordinary package/file models and non-Native builds return None.
    pub fn inference_metadata(&self) -> Option<&InferenceMetadata> {
        #[cfg(feature = "native-backend")]
        if let Some(workflow) = &self.file_workflow {
            return workflow.directory.metadata.as_ref();
        }
        #[cfg(feature = "native-backend")]
        if let Some(imported) = &self.imported {
            return Some(&imported.metadata);
        }
        None
    }

    pub fn tokenizer(&self) -> anyhow::Result<Tokenizer> {
        #[cfg(feature = "native-backend")]
        if let Some(workflow) = &self.file_workflow {
            return Ok(crate::pipeline::HostedWorkflowSource::Files(workflow)
                .tokenizer()
                .clone());
        }
        #[cfg(feature = "native-backend")]
        if let Some(imported) = &self.imported {
            return Ok(imported.tokenizer.clone());
        }
        self.directory
            .tokenizer_asset
            .load()
            .map_err(anyhow::Error::new)
    }
    pub(crate) fn resolve(
        path: &Path,
        config: &EngineConfig,
        session_options: &SessionOptions,
        selection: &nxrt_ort::ModelPackageSelection,
        provider: Option<&crate::memory_authority::SharedMemoryAuthorityProvider>,
        control: ModelLoadControl,
    ) -> anyhow::Result<Arc<Self>> {
        #[cfg(not(feature = "native-backend"))]
        let _ = (config, session_options);
        control.check(ModelLoadPhase::OpenSource)?;
        ensure!(
            config.mmproj.is_none() || path.is_file(),
            "mmproj companion configuration requires an explicit GGUF decoder file; authored packages already declare their own component sources"
        );
        ensure!(
            !config.gguf_import.has_source_configs() || path.is_file(),
            "explicit --hf-config/--gguf-source-config requires an original GGUF decoder file; authored packages declare their own semantic metadata, so remove these options for package loads"
        );
        if path.is_file() {
            #[cfg(feature = "native-backend")]
            {
                return Self::resolve_gguf(
                    &GgufSourceSelection::Discover(path.to_path_buf()),
                    config,
                    session_options,
                    provider,
                    control,
                );
            }
            #[cfg(not(feature = "native-backend"))]
            anyhow::bail!(
                "regular-file GGUF import '{}' requires the native-backend build and explicit Native CPU execution; export an ONNX package for the ORT reference",
                path.display()
            );
        }
        #[cfg(feature = "native-backend")]
        if let Some(product) = crate::pipeline::PreparedFileWorkflow::resolve(
            path,
            config,
            session_options,
            selection,
        )? {
            control.check(ModelLoadPhase::OpenSource)?;
            return Self::from_file_workflow(path, product, provider, control);
        }
        let directory=ModelDirectory::load_with_package_selection(path,selection)
            .with_context(||format!("resolve model source '{}'; provide a complete package directory or an explicitly supported immutable GGUF file",path.display()))?;
        control.check(ModelLoadPhase::OpenSource)?;
        Ok(Arc::new(Self {
            directory,
            original_source: path.to_path_buf(),
            control,
            provider: provider.cloned(),
            #[cfg(feature = "native-backend")]
            imported: None,
            #[cfg(feature = "native-backend")]
            file_workflow: None,
            gguf_metadata_cache: std::sync::OnceLock::new(),
        }))
    }
    pub(super) fn resolve_gguf(
        selection: &GgufSourceSelection,
        config: &EngineConfig,
        session_options: &SessionOptions,
        provider: Option<&crate::memory_authority::SharedMemoryAuthorityProvider>,
        control: ModelLoadControl,
    ) -> anyhow::Result<Arc<Self>> {
        control.check(ModelLoadPhase::OpenSource)?;
        #[cfg(feature = "native-backend")]
        {
            let imported = Arc::new(PreparedImport::prepare(
                selection,
                config,
                session_options,
                provider,
                &control,
            )?);
            Ok(Arc::new(Self {
                directory: imported.directory.clone(),
                original_source: imported.directory.model_path.clone(),
                control,
                provider: provider.cloned(),
                imported: Some(imported),
                file_workflow: None,
                gguf_metadata_cache: std::sync::OnceLock::new(),
            }))
        }
        #[cfg(not(feature = "native-backend"))]
        {
            let _ = (config, session_options, provider);
            anyhow::bail!(
                "GGUF source '{}' requires a native-backend build; select Native CPU instead of the ORT reference",
                selection.anchor().display()
            )
        }
    }
    #[cfg(feature = "native-backend")]
    pub(super) fn startup_adapter_product(
        &self,
        count: usize,
    ) -> anyhow::Result<Option<&super::gguf_adapters::ImportedAdapterProduct>> {
        if count == 0 {
            return Ok(None);
        }
        match self.imported.as_ref() {
            None => Ok(None),
            Some(imported) => {
                let product=imported.adapter_product.as_ref().context("prepared original source has no complete original GGUF linear adapter scope; prepare a fresh model with its actual startup factor files before enabling LoRA")?;
                product.validate_capacity(count)?;
                Ok(Some(product))
            }
        }
    }
    #[cfg(feature = "native-backend")]
    pub(super) fn import(&self) -> Option<&Arc<PreparedImport>> {
        self.imported.as_ref()
    }
}

/// Standard DFlash2 / EAGLE-3 target tap layers exported on 40-layer Qwen4Exp
/// hybrid trunks under the Union Tap Plan.
#[cfg(feature = "native-backend")]
pub(crate) const QWEN4_DFLASH2_DEFAULT_TAPS: &[usize] = &[20, 24, 28, 32, 36];

#[cfg(feature = "native-backend")]
struct AdmittedConfig {
    selection: std::path::PathBuf,
    source: nxrt_loader::AdmittedWeightSource,
}

#[cfg(feature = "native-backend")]
pub(crate) struct PreparedImport {
    pub(super) directory: ModelDirectory,
    pub(super) metadata: InferenceMetadata,
    pub(super) tokenizer: Tokenizer,
    chat_template: Option<nxrt_model_io::ChatTemplate>,
    pub(crate) sources: Vec<nxrt_loader::AdmittedWeightSource>,
    pub(crate) keyed_files: Vec<nxrt_loader::KeyedWeightFile>,
    pub(super) planning: super::governor::HostPlanningDomain,
    pub(super) mapping: Arc<dyn nxrt_memory_api::source_mapping::ExternalMappingAdmission>,
    pub(crate) identity: [u8; 32],
    pub(super) adapter_product: Option<super::gguf_adapters::ImportedAdapterProduct>,
    pub(super) paired_workflow: Option<Arc<crate::pipeline::PreparedWorkflow>>,
    pub(super) companion_sources: Vec<nxrt_loader::AdmittedWeightSource>,
    // A semantic JSON source is not a weight file and never enters mmproj roles.
    config_sources: std::collections::BTreeMap<String, AdmittedConfig>,
    // Preserve the admitted request spelling alongside the canonical source.
    // Later workers compare known paths without reopening a replaced/unlinked file.
    pub(super) companion_selection: Option<GgufSourceSelection>,
    pub(super) image_geometry: Option<ImageInputContract>,
    pub(super) audio_geometry: Option<PreparedAudioGeometry>,
    pub(super) windowed_image: Option<crate::multimodal::windowed_image::WindowedImageWorker>,
    fixed_attention: bool,
    pub(super) residuals: Vec<nxrt_ir::ValueId>,
    pub(super) kv_storage: super::ImportedKvStorage,
    pub(super) source_context: usize,
    pub(super) effective_context: usize,
    /// Ordered trunk layer indices actually exported in `hidden_tap_features`.
    pub(crate) exported_tap_layers: Vec<usize>,
    build_options: nxrt_mobius::gguf::BuildOptions,
    pub(super) onnx_load_limits: nxrt_loader::OnnxLoadLimits,
    // Placement is resolved once against the actual preparation options. A
    // later worker must not re-probe a changed environment or accelerator.
    pub(super) device: crate::NativeDecodeDevice,
    /// Source-preserving executable IR. Clones share constant payloads; the
    /// admitted GGUF capability supplies external initializers at session load.
    pub(super) graph: nxrt_ir::Graph,
}
#[cfg(feature = "native-backend")]
impl PreparedImport {
    pub(crate) fn metadata(&self) -> &InferenceMetadata {
        &self.metadata
    }

    pub(super) fn verify_sources_unchanged(&self) -> anyhow::Result<()> {
        for source in self.sources.iter().chain(&self.companion_sources) {
            source.verify_unchanged()?;
        }
        for (role, config) in &self.config_sources {
            config
                .source
                .verify_unchanged()
                .with_context(|| format!("verify prepared GGUF configuration role {role:?}"))?;
        }
        Ok(())
    }

    fn prepare(
        selection: &GgufSourceSelection,
        config: &EngineConfig,
        session_options: &SessionOptions,
        provider: Option<&crate::memory_authority::SharedMemoryAuthorityProvider>,
        control: &ModelLoadControl,
    ) -> anyhow::Result<Self> {
        let path = selection.anchor();
        use nxrt_metadata::TokenizerArtifactFormat;
        use nxrt_mobius::gguf;
        use sha2::{Digest, Sha256};
        ensure!(
            config.decode_backend != EngineDecodeBackend::Ort,
            "bare GGUF source '{}' requires Native graph import with original Host source ownership; ORT is an explicit reference backend and cannot consume this admitted keyed-source capability",
            path.display()
        );
        let device = resolve_native_decode_device(config.native_device.clone(), session_options)
            .context("resolve Native device before admitting the bare GGUF source")?;
        super::governor::ensure_native_decode_device_available(&device)
            .context("verify Native device availability before admitting the bare GGUF source")?;
        ensure!(
            device.supports_bare_gguf_import(),
            "bare GGUF graph import has no original keyed source admission for {device:?}; select Native CPU, CUDA, HybridExperts, or Plugin, or use a package supporting that device; no CPU fallback was performed"
        );
        ensure!(
            config.startup_lora.is_empty() || config.mmproj.is_none(),
            "direct GGUF startup adapters require an ordinary decoder complete-source product; paired producer workflows need their explicit composite adapter contract"
        );
        ensure!(
            config.package_variant.is_none(),
            "a bare GGUF file has no package variants; remove package_variant or select an authored model package"
        );
        let planning = super::governor::HostPlanningDomain::resolve(
            &config.limits,
            device.cuda_index(),
            provider,
        )?;
        let mapping = planning.mapping_admission();
        let policy = &config.gguf_import;
        let selection_mmproj = config.mmproj.as_ref();
        let windowed_peak_kv_bytes = policy.windowed_image_peak_kv_bytes()?;
        let windowed_cuda = policy.windowed_cuda_image_max_peak_kv_bytes.is_some();
        if windowed_peak_kv_bytes.is_some() {
            ensure!(
                selection_mmproj.is_some()
                    && policy
                        .kv_storage
                        .is_none_or(|storage| storage == super::ImportedKvStorage::Float32)
                    && !policy.fixed_attention
                    && !policy.has_source_configs()
                    && config.native_decode_batch.unwrap_or(1) == 1
                    && matches!(config.speculative_mode, crate::SpeculativeMode::None)
                    && config.draft_model.is_none(),
                "windowed image worker requires one sequence, Float32 append KV, the original decoder and its mmproj, and no extra source configuration or speculation"
            );
            ensure!(
                if windowed_cuda {
                    matches!(
                        config.native_device.as_ref(),
                        Some(crate::NativeDecodeDevice::Cuda { .. })
                    ) && crate::config::resolve_native_decode_batch(config.native_decode_batch)?
                        == 1
                } else {
                    device == crate::NativeDecodeDevice::Cpu
                },
                "windowed Host KV requires Native CPU; disposable windowed Device KV requires an explicit single-sequence Native CUDA device"
            );
        }
        if selection_mmproj.is_some() {
            ensure!(
                matches!(config.speculative_mode, crate::SpeculativeMode::None)
                    && config.draft_model.is_none(),
                "paired GGUF workflow has no authored speculative propose/verify branch; remove the draft/speculative override or select a package declaring that combined workflow"
            );
            ensure!(
                matches!(config.kv_connector.backend, crate::KvConnectorBackend::Null),
                "paired GGUF workflow has no declared external KV transfer participant; select the null connector or use a package declaring that capability"
            );
        }
        let companion_sources = selection_mmproj
            .map(|selection| {
                super::gguf_sources::admit(selection, &mapping, policy, control, "mmproj.gguf")
            })
            .transpose()?
            .unwrap_or_default();
        let companion_group = selection_mmproj
            .map(|selection| {
                let group = nxrt_loader::AdmittedGgufGroup::from_sources(
                    &companion_sources,
                    policy.max_shards.get(),
                    policy.header_bytes.get(),
                    || {
                        control
                            .check(ModelLoadPhase::ResolveModel)
                            .map_err(|e| Box::new(e) as nxrt_loader::SourceCheckError)
                    },
                )
                .with_context(|| {
                    format!("index mmproj companion {}", selection.anchor().display())
                })?;
                super::gguf_sources::validate_source_order(selection, &group)?;
                // Explicit windowed input selects only the checked vision
                // role. The automatic path must still reject unsupported
                // audio in a legacy combined companion.
                let frontend = windowed_peak_kv_bytes
                    .is_none()
                    .then(|| gguf::mmproj_frontend(&group.index().index))
                    .transpose()
                    .with_context(|| {
                        format!(
                            "select mmproj source frontend for {}",
                            selection.anchor().display()
                        )
                    })?;
                Ok::<_, anyhow::Error>((group, frontend))
            })
            .transpose()?;
        let audio_frontend = matches!(
            companion_group.as_ref().and_then(|(_, frontend)| *frontend),
            Some(gguf::MmprojFrontend::RealtimeAudio)
        );
        let selections = config_selections(policy)?;
        super::prepared_audio::validate_config_roles(&selections, audio_frontend)?;
        let mut config_sources = std::collections::BTreeMap::new();
        let mut parsed_configs = std::collections::BTreeMap::new();
        for (role, path) in selections {
            let parent = path
                .parent()
                .context("explicit model configuration has no containing source directory")?;
            let member = path
                .file_name()
                .context("explicit model configuration needs a regular file name")?;
            let opened = nxrt_loader::OpenedWeightSource::open_confined(
                parent,
                std::path::Path::new(member),
                "gguf-source-config.json",
            )
            .with_context(|| {
                format!(
                    "open explicitly selected GGUF configuration role {role:?} at {}",
                    path.display()
                )
            })?;
            ensure!(
                opened.length() <= policy.metadata_bytes.get() as u64,
                "GGUF configuration role {role:?} at '{}' has {} bytes, above coarse metadata_bytes={}; select the original small config or raise that construction bound",
                path.display(),
                opened.length(),
                policy.metadata_bytes
            );
            let source = opened
                .admit_and_map(mapping.clone(), || {
                    control
                        .check(ModelLoadPhase::ResolveModel)
                        .map_err(|error| Box::new(error) as nxrt_loader::SourceCheckError)
                })
                .with_context(|| {
                    format!(
                        "admit GGUF configuration role {role:?} at {}",
                        path.display()
                    )
                })?;
            let parsed = gguf::CompanionModelConfig::parse(
                source.bytes(),
                source.source().path().display().to_string(),
                policy.metadata_bytes.get(),
            )
            .with_context(|| format!("parse GGUF configuration role {role:?}"))?;
            parsed_configs.insert(role.clone(), parsed);
            config_sources.insert(
                role,
                AdmittedConfig {
                    selection: path,
                    source,
                },
            );
        }
        let sources =
            super::gguf_sources::admit(selection, &mapping, policy, control, "source.gguf")?;
        let group = nxrt_loader::AdmittedGgufGroup::from_sources(
            &sources,
            policy.max_shards.get(),
            policy.header_bytes.get(),
            || {
                control
                    .check(ModelLoadPhase::ResolveModel)
                    .map_err(|e| Box::new(e) as nxrt_loader::SourceCheckError)
            },
        )?;
        super::gguf_sources::validate_source_order(selection, &group)?;
        let index = &group.index().index;
        let source = &sources[group.index().source_order[0]];
        let root = source
            .source()
            .path()
            .parent()
            .context("GGUF metadata source has no containing directory")?;
        let checkpoint = |phase| -> anyhow::Result<()> {
            control.check(phase)?;
            for source in sources.iter().chain(&companion_sources) {
                source.verify_unchanged()?
            }
            for source in config_sources.values() {
                source.source.verify_unchanged()?;
            }
            Ok(())
        };
        checkpoint(ModelLoadPhase::ResolveModel)?;
        let format = if index.metadata.contains_key("tokenizer.huggingface.json") {
            TokenizerArtifactFormat::GgufHuggingFaceJson
        } else {
            TokenizerArtifactFormat::GgufVocabulary
        };
        let asset = nxrt_model_io::TokenizerAsset {
            path: source.source().path().to_path_buf(),
            format,
        };
        let tokenizer_product = asset.load_from_gguf_source(source)?;
        let windowed_delimiters = windowed_peak_kv_bytes
            .map(|_| {
                crate::multimodal::windowed_image::ImagePromptTokens::from_decoder(
                    &group,
                    &tokenizer_product,
                )
            })
            .transpose()?;
        let tokenizer = tokenizer_product.tokenizer;
        let chat_template = match (
            index.metadata.get("tokenizer.chat_template"),
            index.metadata.get("tokenizer.chat_template.tool_use"),
        ) {
            (None, None) => None,
            (Some(nxrt_loader::GgufMetadataValue::String(template)), tool_use) => {
                let primary_eos = tokenizer_product.primary_eos_token_id;
                ensure!(
                    primary_eos.is_some(),
                    "GGUF tokenizer.chat_template requires an actual resolved primary EOS id; declare tokenizer.ggml.eos_token_id for embedded JSON instead of guessing among EOG spellings"
                );
                let bos = tokenizer_product
                    .facts
                    .bos_token_id
                    .and_then(|id| tokenizer.inner().id_to_token(id));
                let eos = primary_eos.and_then(|id| tokenizer.inner().id_to_token(id));
                let mut tmpl = nxrt_model_io::ChatTemplate::from_source_with_special_tokens(
                    *template, bos, eos,
                );
                if let Some(tool_val) = tool_use {
                    let nxrt_loader::GgufMetadataValue::String(tool_src) = tool_val else {
                        anyhow::bail!(
                            "GGUF tokenizer.chat_template.tool_use must be STRING, got {tool_val:?}"
                        );
                    };
                    tmpl = tmpl.with_tool_source(*tool_src);
                }
                Some(tmpl)
            }
            (None, Some(nxrt_loader::GgufMetadataValue::String(tool_src))) => {
                let primary_eos = tokenizer_product.primary_eos_token_id;
                ensure!(
                    primary_eos.is_some(),
                    "GGUF tokenizer.chat_template.tool_use requires an actual resolved primary EOS id; declare tokenizer.ggml.eos_token_id"
                );
                let bos = tokenizer_product
                    .facts
                    .bos_token_id
                    .and_then(|id| tokenizer.inner().id_to_token(id));
                let eos = primary_eos.and_then(|id| tokenizer.inner().id_to_token(id));
                Some(
                    nxrt_model_io::ChatTemplate::from_source_with_special_tokens(
                        *tool_src, bos, eos,
                    )
                    .with_tool_source(*tool_src),
                )
            }
            (Some(value), _) => anyhow::bail!(
                "GGUF tokenizer.chat_template must be STRING, got {value:?}; provide an authored executable Jinja template rather than an unsupported representation"
            ),
            (None, Some(value)) => {
                anyhow::bail!("GGUF tokenizer.chat_template.tool_use must be STRING, got {value:?}")
            }
        };
        let codec = tokenizer.inner().byte_decoder_info();
        let byte_level = codec.byte_level || codec.byte_fallback;
        ensure!(
            config.kv_cache_dtype == KvDType::F32,
            "bare GGUF import requires the F32 logical paged KV codec; select kv_cache_dtype=F32 and use gguf_import.kv_storage for explicit F32/F16/BF16/FP8 graph storage"
        );
        let kv_storage = match policy.kv_storage {
            Some(storage) => storage,
            None if windowed_peak_kv_bytes.is_some() => super::ImportedKvStorage::Float32,
            None => super::ImportedKvStorage::default_for_gguf_architecture(
                match index.metadata.get("general.architecture") {
                    Some(nxrt_loader::GgufMetadataValue::String(architecture)) => {
                        Some(*architecture)
                    }
                    _ => None,
                },
            ),
        };
        let dtype = match kv_storage {
            super::ImportedKvStorage::Float32 => nxrt_ir::DataType::Float32,
            super::ImportedKvStorage::Float16 => nxrt_ir::DataType::Float16,
            super::ImportedKvStorage::Bfloat16 => nxrt_ir::DataType::BFloat16,
            super::ImportedKvStorage::Float8E4M3Fn => nxrt_ir::DataType::Float8E4M3FN,
        };
        checkpoint(ModelLoadPhase::BuildGraph)?;
        let sequence_source = if config.mmproj.is_some() {
            nxrt_metadata::SequenceInputKind::InputsEmbeds
        } else {
            nxrt_metadata::SequenceInputKind::TokenIds
        };
        let options = gguf::BuildOptions {
            sequence_source,
            context_limit: config.context_limit,
            cache_dtype: dtype,
            max_layers: config.onnx_load_limits.expanded_nodes.get(),
            max_tensors: policy.max_fact_values.get(),
            max_nodes: config.onnx_load_limits.expanded_nodes.get(),
            max_inline_bytes: policy.graph_bytes.get(),
        };
        let decoder_config = if audio_frontend {
            None // The selected audio frontend consumes the entire original Omni config.
        } else {
            parsed_configs.get(HF_CONFIG)
        };
        let module = if windowed_peak_kv_bytes.is_some() {
            gguf::resolve_mrope(&group, options)
        } else {
            gguf::resolve(&group, options, decoder_config)
        }
        .context("resolve original GGUF semantic roles once")?;
        if policy.fixed_attention {
            ensure!(
                sequence_source == nxrt_metadata::SequenceInputKind::TokenIds
                    && !module.is_non_causal_encoder()
                    && module.decision_config().is_none()
                    && config.mmproj.is_none()
                    && config.context_limit.is_some()
                    && config.native_decode_batch.unwrap_or(1) == 1,
                "fixed attention needs an explicit context limit and a single token-only decoder without a companion. Disable fixed attention or supply a supported input"
            );
        }
        let source_context = module.source_context();
        let logits_indices = (sequence_source == nxrt_metadata::SequenceInputKind::TokenIds
            && module.supports_logits_indices())
        .then_some("logits_indices");
        let attention_mask = (sequence_source == nxrt_metadata::SequenceInputKind::TokenIds
            && module.supports_attention_mask())
        .then_some("attention_mask");
        if let Some(decision_cfg) = module.decision_config().cloned() {
            ensure!(
                config.mmproj.is_none() && config.startup_lora.is_empty(),
                "bare GGUF decision import does not yet combine with mmproj or startup LoRAs; load the decision GGUF directly"
            );
            let ordered_sources: Vec<_> = group
                .index()
                .source_order
                .iter()
                .map(|&ordinal| sources[ordinal].clone())
                .collect();
            let digests: Vec<[u8; 32]> = ordered_sources.iter().map(|s| s.digest()).collect();
            let source_bytes = ordered_sources.iter().try_fold(0u64, |total, source| {
                total
                    .checked_add(source.source().length())
                    .context("decision GGUF source group length overflows")
            })?;
            let keyed_files = group.keyed_files();
            let (graph, metadata, workflow, identity, effective_context) =
                super::prepared_decision::build_decision_workflow(
                    &module,
                    &decision_cfg,
                    &tokenizer,
                    &tokenizer_product.facts,
                    byte_level,
                    nxrt_mobius::builder::Limits {
                        max_nodes: options.max_nodes,
                        max_inline_bytes: options.max_inline_bytes,
                    },
                    policy.metadata_bytes,
                    root,
                    keyed_files.clone(),
                    Arc::clone(&mapping),
                    source_bytes,
                    &format!(
                        "cache_dtype={:?}|kv_storage={:?}|ctx={:?}|device={:?}",
                        options.cache_dtype, kv_storage, options.context_limit, device
                    ),
                    &digests,
                )?;
            drop(module);
            drop(group);
            checkpoint(ModelLoadPhase::ParseMetadata)?;
            let directory = ModelDirectory {
                root: root.to_path_buf(),
                model_path: source.source().path().to_path_buf(),
                tokenizer_asset: asset,
                metadata_path: None,
            };
            return Ok(Self {
                paired_workflow: Some(Arc::new(workflow)),
                companion_sources: Vec::new(),
                config_sources,
                companion_selection: None,
                image_geometry: None,
                audio_geometry: None,
                windowed_image: None,
                adapter_product: None,
                directory,
                metadata,
                tokenizer,
                chat_template,
                sources: ordered_sources,
                build_options: options,
                onnx_load_limits: config.onnx_load_limits,
                keyed_files,
                planning,
                mapping,
                identity,
                fixed_attention: policy.fixed_attention,
                residuals: Vec::new(),
                kv_storage,
                source_context,
                effective_context,
                exported_tap_layers: Vec::new(),
                device,
                graph,
            });
        }
        if module.is_non_causal_encoder() && !module.is_masked_diffusion() {
            ensure!(
                config.mmproj.is_none() && config.startup_lora.is_empty(),
                "bare GGUF encoder/embedding import does not combine with mmproj or startup LoRAs; load the encoder GGUF directly"
            );
            let ordered_sources: Vec<_> = group
                .index()
                .source_order
                .iter()
                .map(|&ordinal| sources[ordinal].clone())
                .collect();
            let digests: Vec<[u8; 32]> = ordered_sources.iter().map(|s| s.digest()).collect();
            let source_bytes = ordered_sources.iter().try_fold(0u64, |total, source| {
                total
                    .checked_add(source.source().length())
                    .context("encoder GGUF source group length overflows")
            })?;
            let keyed_files = group.keyed_files();
            let (graph, metadata, workflow, identity, effective_context) =
                super::prepared_embedding::build_embedding_workflow(
                    &module,
                    &tokenizer,
                    &tokenizer_product.facts,
                    byte_level,
                    nxrt_mobius::builder::Limits {
                        max_nodes: options.max_nodes,
                        max_inline_bytes: options.max_inline_bytes,
                    },
                    policy.metadata_bytes,
                    root,
                    keyed_files.clone(),
                    Arc::clone(&mapping),
                    source_bytes,
                    &format!(
                        "cache_dtype={:?}|kv_storage={:?}|ctx={:?}|device={:?}",
                        options.cache_dtype, kv_storage, options.context_limit, device
                    ),
                    &digests,
                )?;
            drop(module);
            drop(group);
            checkpoint(ModelLoadPhase::ParseMetadata)?;
            let directory = ModelDirectory {
                root: root.to_path_buf(),
                model_path: source.source().path().to_path_buf(),
                tokenizer_asset: asset,
                metadata_path: None,
            };
            return Ok(Self {
                paired_workflow: Some(Arc::new(workflow)),
                companion_sources: Vec::new(),
                config_sources,
                companion_selection: None,
                image_geometry: None,
                audio_geometry: None,
                windowed_image: None,
                adapter_product: None,
                directory,
                metadata,
                tokenizer,
                chat_template,
                sources: ordered_sources,
                build_options: options,
                onnx_load_limits: config.onnx_load_limits,
                keyed_files,
                planning,
                mapping,
                identity,
                fixed_attention: policy.fixed_attention,
                residuals: Vec::new(),
                kv_storage,
                source_context,
                effective_context,
                exported_tap_layers: Vec::new(),
                device,
                graph,
            });
        }
        let fixed_qsa = matches!(&device, crate::NativeDecodeDevice::Plugin { .. });
        let profile_context = options
            .context_limit
            .map_or(source_context, |limit| source_context.min(limit.get()));
        let fixed_sparse_qsa = fixed_qsa && (1..=1_048_576).contains(&profile_context);
        let valid_tokens = (device.admits_host_valid_tokens()
            && logits_indices.is_some()
            && module.supports_valid_tokens_for_qsa(
                fixed_qsa,
                fixed_sparse_qsa,
                options.max_inline_bytes,
            ))
        .then_some("valid_tokens");
        let export_mtp_hidden = (valid_tokens.is_some() || module.supports_unpadded_mtp_hidden())
            && (config.speculative_pool.needs_mtp_hidden()
                || matches!(
                    config.speculative_mode,
                    crate::SpeculativeMode::GgufMtp { .. } | crate::SpeculativeMode::Dmtp { .. }
                ));
        let export_verify_trajectories = valid_tokens.is_some()
            && (!matches!(config.speculative_mode, crate::SpeculativeMode::None)
                || config.draft_model.is_some()
                || config.speculative_pool.needs_verify_traces()
                || std::env::var_os("ONNX_GENAI_EXPORT_VERIFY_TRACES").is_some());
        // Union tap plan: collect any tap layers declared by startup DFlash2 /
        // EAGLE-3 sidecars alongside the default Qwen4 DFlash2 taps
        // `[20, 24, 28, 32, 36]` so switching or hot-attaching requires zero
        // trunk reload.
        let mut union_taps: Vec<usize> = Vec::new();
        if valid_tokens.is_some()
            && let Some(trunk_layers) = module.hybrid_trunk_layers()
        {
            let want_taps = config.speculative_pool.needs_layer_taps()
                || matches!(
                    config.speculative_mode,
                    crate::SpeculativeMode::DFlash2 { .. }
                        | crate::SpeculativeMode::Dmtp { .. }
                        | crate::SpeculativeMode::GgufEagle3 { .. }
                );
            if want_taps {
                if trunk_layers > 36 {
                    union_taps.extend_from_slice(QWEN4_DFLASH2_DEFAULT_TAPS);
                }
                for sidecar_path in [
                    config.speculative_pool.dflash_sidecar.as_deref(),
                    config.speculative_pool.eagle3_sidecar.as_deref(),
                ]
                .into_iter()
                .flatten()
                {
                    if let Ok(file) = std::fs::File::open(sidecar_path)
                        && let Ok(file_len) = file.metadata().map(|m| m.len())
                    {
                        use std::io::Read as _;
                        let cap = policy.header_bytes.get().min(16 * 1024 * 1024);
                        let mut buf = Vec::new();
                        let _ = file.take(cap as u64).read_to_end(&mut buf);
                        if let Ok(hdr) = nxrt_loader::gguf_index(&buf, file_len) {
                            for key in [
                                "dflash.target_layers",
                                "eagle3.target_layers",
                                "eagle3.extract_layers",
                            ] {
                                if let Some(nxrt_loader::GgufMetadataValue::Array(arr)) =
                                    hdr.metadata.get(key)
                                {
                                    for item in arr.iter().flatten() {
                                        let idx = match item {
                                            nxrt_loader::GgufMetadataValue::Uint32(v) => {
                                                Some(v as usize)
                                            }
                                            nxrt_loader::GgufMetadataValue::Uint64(v) => {
                                                usize::try_from(v).ok()
                                            }
                                            nxrt_loader::GgufMetadataValue::Int32(v) if v >= 0 => {
                                                Some(v as usize)
                                            }
                                            nxrt_loader::GgufMetadataValue::Int64(v) if v >= 0 => {
                                                usize::try_from(v).ok()
                                            }
                                            _ => None,
                                        };
                                        if let Some(layer) = idx
                                            && layer < trunk_layers
                                            && !union_taps.contains(&layer)
                                        {
                                            union_taps.push(layer);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                union_taps.sort_unstable();
                union_taps.dedup();
            }
        }
        let hidden_tap_layers: &[usize] = &union_taps;
        let limits = nxrt_mobius::builder::Limits {
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        };
        let (mut product, residuals) = if policy.fixed_attention {
            module.build_fixed_attention_with_residuals(limits, logits_indices)
        } else {
            module
                .build_with_attention_mask_and_hybrid_extras(
                    sequence_source,
                    limits,
                    logits_indices,
                    attention_mask,
                    valid_tokens,
                    fixed_qsa,
                    fixed_sparse_qsa,
                    gguf::HybridExportExtras {
                        export_mtp_hidden,
                        hidden_tap_layers,
                        export_verify_trajectories,
                    },
                )
                .map(|model| (model, Vec::new()))
        }
        .context("construct the actual Native task graph from the admitted GGUF source")?;
        let effective_context = product.max_sequence_length;
        drop(module); // The task owns its graph/constants; release construction scratch before companion preparation.
        checkpoint(ModelLoadPhase::BuildGraph)?;
        let tokenizer_vocab = tokenizer.inner().get_vocab_size(true);
        let embedding_rows = product.input_vocab;
        let output_rows = product.output_vocab;
        ensure!(
            tokenizer.contiguous_token_id_prefix_len() >= output_rows
                && tokenizer
                    .maximum_token_id()
                    .is_some_and(|id| u64::from(id) < embedding_rows as u64),
            "GGUF tokenizer inventory has {tokenizer_vocab} entries/{} contiguous output IDs and maximum input ID {:?}, input embeddings have {embedding_rows} rows and logits have {output_rows}; cover every generated output ID and provide embedding rows for all actual tokenizer IDs (sparse input-only IDs are permitted)",
            tokenizer.contiguous_token_id_prefix_len(),
            tokenizer.maximum_token_id()
        );

        let mut facts = product.metadata_facts();
        // This sealed product already owns the actual header-derived tokenizer.
        // There is no package-relative tokenizer artifact to materialize or
        // reopen: omit artifacts rather than inventing a source.gguf filename.
        let mut package = serde_json::json!({"tokenizer":{
            "vocab_size":tokenizer_vocab,
            "byte_level":byte_level,
            "special_tokens":tokenizer_product.facts,
        }});
        if let Some(protocol) = chat_template.as_ref().and_then(|template| {
            nxrt_metadata::ToolProtocol::from_chat_template_source(
                template.tool_source().unwrap_or_else(|| template.source()),
            )
        }) {
            let (identity, version) = protocol.declaration();
            package["tool_protocol"] = serde_json::json!({
                "identity": identity,
                "version": version,
            });
        }
        facts.insert("package".into(), package);
        // This is a newly generated admitted IR product, not a file workflow.
        // Its actual keyed source travels in the prepared capability; declaring
        // a relative graph_weights path here would invent a second file source.
        facts.insert(
            "schema_version".into(),
            serde_json::json!(nxrt_metadata::SUPPORTED_SCHEMA_VERSION.to_string()),
        );
        checkpoint(ModelLoadPhase::ParseMetadata)?;
        // A paired InputsEmbeds graph cannot be published as a bare decoder
        // ABI. Its actual producer/ports/workflow are completed by attach below.
        // No discarded TokenIds graph or fabricated graph-info is constructed.
        let (metadata, metadata_document) = if config.mmproj.is_some() {
            let document = serde_json::Value::Object(facts);
            let metadata = serde_json::from_value::<InferenceMetadata>(document.clone())
                .context("stage typed paired source facts before complete workflow assembly")?;
            (metadata, document)
        } else {
            // Direct GGUF causal decoders (dense & hybrid Qwen4/LFM3/etc.) are
            // strictly causal and prefix-equivalent for batched verification.
            if let Some(model_obj) = facts
                .entry("model")
                .or_insert_with(|| serde_json::json!({}))
                .as_object_mut()
            {
                model_obj
                    .entry("target_verification")
                    .or_insert_with(|| serde_json::json!("prefix_equivalent"));
            }
            let metadata = nxrt_mobius::metadata::decoder_metadata(
                product.decoder_abi(),
                0,
                &product.graph_info()?,
                nxrt_metadata::ComponentImplementation::Graph,
                facts,
                &tokenizer_product.facts,
            )?;
            metadata.check_json_size(policy.metadata_bytes.get())?;
            let document = metadata.document().clone();
            (metadata.into_metadata(), document)
        };
        let adapter_product = if config.startup_lora.is_empty() {
            None
        } else {
            let product = super::gguf_adapters::ImportedAdapterProduct::prepare(
                &mut product,
                &metadata,
                config.startup_lora.len(),
            )
            .context("admit original GGUF complete original GGUF linear adapter source roles")?;
            Some(product)
        };
        let mut hash = Sha256::new();
        crate::state_identity::part(&mut hash, b"nxrt.direct-gguf.v5");
        hash_gguf_program(&mut hash, &product.graph, &tokenizer)?;
        if let Some(product) = &adapter_product {
            crate::state_identity::part(&mut hash, product.identity());
        }
        crate::state_identity::part(&mut hash, &(config_sources.len() as u64).to_le_bytes());
        for (role, config) in &config_sources {
            crate::state_identity::part(&mut hash, role.as_bytes());
            crate::state_identity::part(&mut hash, &config.source.digest());
        }
        for &ordinal in &group.index().source_order {
            crate::state_identity::part(&mut hash, &sources[ordinal].digest());
        }
        crate::state_identity::canonical(&mut hash, &metadata_document)?;
        let identity: [u8; 32] = hash.finalize().into();
        checkpoint(ModelLoadPhase::ParseMetadata)?;
        let directory = ModelDirectory {
            root: root.to_path_buf(),
            // The physical source is identity/display data, never an ONNX
            // artifact to reopen. Execution consumes `graph` below.
            model_path: source.source().path().to_path_buf(),
            tokenizer_asset: asset,
            metadata_path: None,
        };

        let (graph, paired_product) = if config.mmproj.is_some() {
            (product.graph.clone(), Some(product))
        } else {
            (product.graph, None)
        };
        let ordered_sources = group
            .index()
            .source_order
            .iter()
            .map(|&ordinal| sources[ordinal].clone())
            .collect();
        let keyed_files = group.keyed_files();
        drop(group);
        let mut imported = Self {
            paired_workflow: None,
            companion_sources: companion_group
                .as_ref()
                .map(|(group, _)| {
                    group
                        .index()
                        .source_order
                        .iter()
                        .map(|&i| companion_sources[i].clone())
                        .collect()
                })
                .unwrap_or_default(),
            config_sources,
            companion_selection: selection_mmproj
                .map(GgufSourceSelection::absolute)
                .transpose()?,
            image_geometry: None,
            audio_geometry: None,
            windowed_image: None,
            adapter_product,
            directory,
            metadata,
            tokenizer,
            chat_template,
            sources: ordered_sources,
            build_options: options,
            onnx_load_limits: config.onnx_load_limits,
            keyed_files,
            planning,
            mapping,
            identity,
            residuals,
            fixed_attention: policy.fixed_attention,
            kv_storage,
            source_context,
            effective_context,
            exported_tap_layers: union_taps,
            device,
            graph,
        };
        if let Some((group, frontend)) = companion_group {
            let product = paired_product.context("paired task graph was not retained")?;
            if let Some(max_peak_kv_bytes) = windowed_peak_kv_bytes {
                let worker = crate::multimodal::windowed_image::WindowedImageWorker::new(
                    &group,
                    crate::multimodal::windowed_image::WindowedImageOptions {
                        build: options,
                        load_limits: config.onnx_load_limits,
                        max_encoded_bytes: std::num::NonZeroUsize::new(
                            crate::multimodal::MAX_ENCODED_MEDIA_BYTES,
                        )
                        .expect("positive media byte ceiling"),
                        max_peak_kv_bytes,
                    },
                    if windowed_cuda {
                        nxrt_memory_api::Tier::Device
                    } else {
                        nxrt_memory_api::Tier::Host
                    },
                    windowed_delimiters
                        .context("windowed worker lost its decoder-owned delimiters")?,
                    &product,
                )?;
                super::prepared_image::attach_windowed_image(
                    &mut imported,
                    product,
                    metadata_document,
                    worker,
                    config,
                )?;
            } else {
                match frontend
                    .context("ordinary paired GGUF load lost its admitted mmproj frontend")?
                {
                    gguf::MmprojFrontend::Vision => super::prepared_image::attach(
                        &mut imported,
                        product,
                        metadata_document,
                        &group,
                        config,
                        control,
                    )?,
                    gguf::MmprojFrontend::Audio => super::prepared_image::attach_audio(
                        &mut imported,
                        product,
                        metadata_document,
                        &group,
                        config,
                        control,
                    )?,
                    gguf::MmprojFrontend::VisionAndAudio => {
                        super::prepared_image::attach_vision_and_audio(
                            &mut imported,
                            product,
                            metadata_document,
                            &group,
                            config,
                            control,
                        )?
                    }
                    gguf::MmprojFrontend::RealtimeAudio => super::prepared_audio::attach(
                        &mut imported,
                        product,
                        metadata_document,
                        &group,
                        &parsed_configs,
                        options,
                        policy.metadata_bytes.get(),
                    )?,
                }
            }
            control.check(ModelLoadPhase::BuildGraph)?;
            imported.verify_sources_unchanged()?;
        }
        Ok(imported)
    }
}

#[cfg(all(test, feature = "native-backend"))]
#[path = "prepared_import_tests.rs"]
mod tests;

#[cfg(feature = "native-backend")]
pub(super) const HF_CONFIG: &str = "hf_config";

#[cfg(feature = "native-backend")]
fn config_selections(
    policy: &super::GgufImportPolicy,
) -> anyhow::Result<std::collections::BTreeMap<String, std::path::PathBuf>> {
    ensure!(
        !policy.auxiliary_configs.contains_key(HF_CONFIG),
        "GGUF config role {HF_CONFIG:?} is reserved for --hf-config; supply the original model configuration through --hf-config, not --gguf-source-config"
    );
    policy.auxiliary_configs.iter().map(|(role, path)| (role.as_str(), path))
        .chain(policy.hf_config.iter().map(|path| (HF_CONFIG, path)))
        .map(|(role, path)| {
            ensure!(path.file_name().is_some(), "GGUF configuration role {role:?} requires an explicit file path, received {}", path.display());
            let absolute = if path.is_absolute() {
                path.clone()
            } else {
                std::env::current_dir().context("resolve explicitly selected relative GGUF configuration from the current directory")?.join(path)
            };
            Ok((role.to_owned(), absolute))
        }).collect()
}
