//! Sealed in-memory bare-container capability used by Engine and Server front doors.
use super::*;
use crate::{ModelLoadControl, ModelLoadPhase};
use anyhow::ensure;
use std::{path::Path, sync::Arc};

// Rust normalizes CRLF source lines. Hash that same text representation so
// identical compiler sources remain portable across Git checkout policies.
#[cfg(feature = "native-backend")]
pub(super) fn hash_compiler_source(hash: &mut sha2::Sha256, label: &str, bytes: &[u8]) {
    use sha2::Digest;
    crate::state_identity::part(hash, label.as_bytes());
    let crlf = bytes.windows(2).filter(|pair| *pair == b"\r\n").count();
    hash.update(((bytes.len() - crlf) as u64).to_le_bytes());
    let mut start = 0;
    for (offset, pair) in bytes.windows(2).enumerate() {
        if pair == b"\r\n" {
            hash.update(&bytes[start..offset]);
            start = offset + 1;
        }
    }
    hash.update(&bytes[start..]);
}

/// Concrete public media edges declared by a prepared paired graph product.
#[derive(Debug, Clone, Copy)]
pub struct ImageInputContract {
    pub encoded_input: &'static str,
    pub insertion_input: &'static str,
    pub feature_positions: usize,
    pub context_limit: usize,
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
}
impl PreparedModel {
    #[cfg(all(test, feature = "native-backend"))]
    pub(crate) fn admitted_gguf_sources_for_test(
        &self,
    ) -> anyhow::Result<&[onnx_runtime_loader::AdmittedWeightSource]> {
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
                && imported.model_config_source.is_none()
                && imported.image_geometry.is_none(),
            "fixed-capacity Host growth requires a Native CPU token-only GGUF without adapters, companion inputs, or custom model configuration; retain the ordinary decoder for this source"
        );
        ensure!(
            larger.get() <= imported.effective_context,
            "fixed-capacity Host growth {initial} -> {larger} exceeds the prepared context ceiling {}; prepare the model with a context limit of at least {larger}, or request a smaller destination within this ceiling",
            imported.effective_context,
        );
        let mut options = imported.build_options;
        options.cache_dtype = onnx_runtime_ir::DataType::Float16;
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

    #[cfg(feature = "native-backend")]
    pub(super) fn hosted_workflow(&self) -> Option<crate::pipeline::HostedWorkflowSource<'_>> {
        self.file_workflow
            .as_deref()
            .map(crate::pipeline::HostedWorkflowSource::Files)
            .or_else(|| {
                self.imported
                    .as_ref()
                    .and_then(|imported| imported.paired_workflow.as_deref())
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
        limits: &onnx_runtime_loader::OnnxLoadLimits,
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
        limits: &onnx_runtime_loader::OnnxLoadLimits,
    ) -> anyhow::Result<onnx_genai_model_io::GraphIoMetadata> {
        match &self.imported {
            Some(imported) => Ok(onnx_genai_model_io::graph_io_from_ir(&imported.graph)?),
            None => Ok(onnx_genai_model_io::graph_io_from_model_path_for_kv_pairs(
                &self.directory.model_path,
                kv_inputs,
                kv_outputs,
                limits,
            )?),
        }
    }
    /// Borrow actual prepared workflow contracts without reading source siblings.
    pub fn pipeline_directory(&self) -> Option<&onnx_genai_model_io::PipelineModelDirectory> {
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
    pub fn image_input_contract(&self) -> Option<ImageInputContract> {
        #[cfg(feature = "native-backend")]
        if let Some((feature_positions, context_limit)) = self
            .imported
            .as_ref()
            .and_then(|imported| imported.image_geometry)
        {
            return Some(ImageInputContract {
                encoded_input: "image.encoded",
                insertion_input: "image.insert_at",
                feature_positions,
                context_limit,
            });
        }
        None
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
            for source in &imported.sources {
                source.verify_unchanged()?;
            }
            for source in &imported.companion_sources {
                source.verify_unchanged()?;
            }
            if let Some(source) = &imported.model_config_source {
                source.verify_unchanged()?;
            }
        }
        Ok(())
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
    pub fn chat_template(&self) -> Option<&onnx_genai_model_io::ChatTemplate> {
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
        ensure!(
            self.is_imported() || config.gguf_import.hf_config.is_none(),
            "prepared package has no GGUF companion model configuration consumer; remove hf_config or prepare the original GGUF source with that explicit configuration"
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
                let requested_config = config
                    .gguf_import
                    .hf_config
                    .as_deref()
                    .map(absolute_model_config_selection)
                    .transpose()?;
                let canonical_config = imported
                    .model_config_source
                    .as_ref()
                    .map(|source| source.source().path());
                ensure!(
                    requested_config == imported.model_config_selection
                        || requested_config.as_deref() == canonical_config,
                    "prepared GGUF model configuration selection changed; prepare a fresh capability for the new source instead of adding/removing/replacing its admitted config role"
                );
                let requested = config
                    .mmproj
                    .as_ref()
                    .map(crate::GgufSourceSelection::absolute)
                    .transpose()?;
                let known = &imported.companion_selection;
                let canonical = if imported.companion_sources.is_empty() {
                    None
                } else {
                    Some(crate::GgufSourceSelection::exact(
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
                    .map(|s| crate::GgufSourceSelection::Discover(s.source().path().to_path_buf()));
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
                    self.imported.as_ref().unwrap().kv_storage == config.gguf_import.kv_storage,
                    "prepared GGUF KV storage differs from the load policy; prepare a fresh capability for the new graph storage rather than reusing stale generated metadata"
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
        selection: &onnx_genai_ort::ModelPackageSelection,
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
            config.gguf_import.hf_config.is_none() || path.is_file(),
            "explicit HF configuration requires an original GGUF decoder file; authored packages declare their own semantic metadata, so remove hf_config for package loads"
        );
        if path.is_file() {
            #[cfg(feature = "native-backend")]
            {
                return Self::resolve_gguf(
                    &crate::GgufSourceSelection::Discover(path.to_path_buf()),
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
        }))
    }
    pub(super) fn resolve_gguf(
        selection: &crate::GgufSourceSelection,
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

#[cfg(feature = "native-backend")]
pub(crate) struct PreparedImport {
    pub(super) directory: ModelDirectory,
    pub(super) metadata: InferenceMetadata,
    pub(super) tokenizer: Tokenizer,
    chat_template: Option<onnx_genai_model_io::ChatTemplate>,
    pub(crate) sources: Vec<onnx_runtime_loader::AdmittedWeightSource>,
    pub(crate) keyed_files: Vec<onnx_runtime_loader::KeyedWeightFile>,
    pub(super) planning: super::governor::HostPlanningDomain,
    pub(super) mapping: Arc<dyn onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission>,
    pub(crate) identity: [u8; 32],
    pub(super) adapter_product: Option<super::gguf_adapters::ImportedAdapterProduct>,
    pub(super) paired_workflow: Option<Arc<crate::pipeline::PreparedWorkflow>>,
    pub(super) companion_sources: Vec<onnx_runtime_loader::AdmittedWeightSource>,
    // A semantic JSON source is not a weight file and never enters mmproj roles.
    pub(super) model_config_source: Option<onnx_runtime_loader::AdmittedWeightSource>,
    pub(super) model_config_selection: Option<std::path::PathBuf>,
    // Preserve the admitted request spelling alongside the canonical source.
    // Later workers compare known paths without reopening a replaced/unlinked file.
    pub(super) companion_selection: Option<crate::GgufSourceSelection>,
    pub(super) image_geometry: Option<(usize, usize)>,
    kv_storage: super::ImportedKvStorage,
    pub(super) source_context: usize,
    pub(super) effective_context: usize,
    build_options: onnx_genai_mobius::gguf::BuildOptions,
    onnx_load_limits: onnx_runtime_loader::OnnxLoadLimits,
    // Placement is resolved once against the actual preparation options. A
    // later worker must not re-probe a changed environment or accelerator.
    pub(super) device: crate::NativeDecodeDevice,
    /// Source-preserving executable IR. Clones share constant payloads; the
    /// admitted GGUF capability supplies external initializers at session load.
    pub(super) graph: onnx_runtime_ir::Graph,
}
#[cfg(feature = "native-backend")]
impl PreparedImport {
    pub(crate) fn metadata(&self) -> &InferenceMetadata {
        &self.metadata
    }
    fn prepare(
        selection: &crate::GgufSourceSelection,
        config: &EngineConfig,
        session_options: &SessionOptions,
        provider: Option<&crate::memory_authority::SharedMemoryAuthorityProvider>,
        control: &ModelLoadControl,
    ) -> anyhow::Result<Self> {
        let path = selection.anchor();
        use onnx_genai_metadata::TokenizerArtifactFormat;
        use onnx_genai_mobius::gguf;
        use sha2::{Digest, Sha256};
        ensure!(
            config.decode_backend != EngineDecodeBackend::Ort,
            "bare GGUF source '{}' requires Native graph import with original Host source ownership; ORT is an explicit reference backend and cannot consume this admitted keyed-source capability",
            path.display()
        );
        let device = resolve_native_decode_device(config.native_device.clone(), session_options)
            .context("resolve Native device before admitting the bare GGUF source")?;
        ensure!(
            matches!(
                device,
                crate::NativeDecodeDevice::Cpu
                    | crate::NativeDecodeDevice::HybridExperts { .. }
                    | crate::NativeDecodeDevice::Plugin { .. }
            ),
            "bare GGUF graph import has no original keyed source admission for {device:?}; select Native CPU, HybridExperts, or Plugin, or use a package supporting that device; no CPU fallback was performed"
        );
        ensure!(
            config.startup_lora.is_empty() || config.mmproj.is_none(),
            "direct GGUF startup adapters require an ordinary decoder complete-source product; paired producer workflows need their explicit composite adapter contract"
        );
        ensure!(
            config.package_variant.is_none(),
            "a bare GGUF file has no package variants; remove package_variant or select an authored model package"
        );
        let planning =
            super::governor::HostPlanningDomain::resolve(&config.limits, None, provider)?;
        let mapping = planning.mapping_admission();
        let policy = &config.gguf_import;
        let model_config_selection = policy
            .hf_config
            .as_deref()
            .map(absolute_model_config_selection)
            .transpose()?;
        let model_config_source = if let Some(path) = &model_config_selection {
            let parent = path
                .parent()
                .context("explicit model configuration has no containing source directory")?;
            let member = path
                .file_name()
                .context("explicit model configuration needs a regular file name")?;
            let opened = onnx_runtime_loader::OpenedWeightSource::open_confined(
                parent,
                std::path::Path::new(member),
                "model-config.json",
            )
            .with_context(|| {
                format!(
                    "open explicitly selected original model configuration {}",
                    path.display()
                )
            })?;
            ensure!(
                opened.length() <= policy.metadata_bytes.get() as u64,
                "model configuration '{}' has {} bytes, above coarse metadata_bytes={}; select the original small config or raise that construction bound",
                path.display(),
                opened.length(),
                policy.metadata_bytes
            );
            Some(opened.admit_and_map(mapping.clone(), || {
                control
                    .check(ModelLoadPhase::ResolveModel)
                    .map_err(|error| Box::new(error) as onnx_runtime_loader::SourceCheckError)
            })?)
        } else {
            None
        };
        let model_config = model_config_source
            .as_ref()
            .map(|source| {
                gguf::CompanionModelConfig::parse(
                    source.bytes(),
                    source.source().path().display().to_string(),
                    policy.metadata_bytes.get(),
                )
            })
            .transpose()?;
        let sources =
            super::gguf_sources::admit(selection, &mapping, policy, control, "source.gguf")?;
        let group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
            &sources,
            policy.max_shards.get(),
            policy.header_bytes.get(),
            || {
                control
                    .check(ModelLoadPhase::ResolveModel)
                    .map_err(|e| Box::new(e) as onnx_runtime_loader::SourceCheckError)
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
            for source in &sources {
                source.verify_unchanged()?
            }
            if let Some(source) = &model_config_source {
                source.verify_unchanged()?;
            }
            Ok(())
        };
        checkpoint(ModelLoadPhase::ResolveModel)?;
        let format = if index.metadata.contains_key("tokenizer.huggingface.json") {
            TokenizerArtifactFormat::GgufHuggingFaceJson
        } else {
            TokenizerArtifactFormat::GgufVocabulary
        };
        let asset = onnx_genai_model_io::TokenizerAsset {
            path: source.source().path().to_path_buf(),
            format,
        };
        let tokenizer_product = asset.load_from_gguf_source(source)?;
        let tokenizer = tokenizer_product.tokenizer;
        let chat_template = match index.metadata.get("tokenizer.chat_template") {
            None => None,
            Some(onnx_runtime_loader::GgufMetadataValue::String(template)) => {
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
                Some(
                    onnx_genai_model_io::ChatTemplate::from_source_with_special_tokens(
                        *template, bos, eos,
                    ),
                )
            }
            value => anyhow::bail!(
                "GGUF tokenizer.chat_template must be STRING, got {value:?}; provide an authored executable Jinja template rather than an unsupported representation"
            ),
        };
        let byte_level = matches!(
            tokenizer.inner().get_model(),
            onnx_genai_model_io::RuntimeModel::GgufByteBpe(_)
        ) || tokenizer
            .inner()
            .get_decoder()
            .is_some_and(crate::tokenization::has_byte_decoder);
        ensure!(
            config.kv_cache_dtype == KvDType::F32,
            "bare GGUF import requires the F32 logical paged KV codec; select kv_cache_dtype=F32 and use gguf_import.kv_storage for explicit F32/F16/BF16 graph storage"
        );
        let dtype = match policy.kv_storage {
            super::ImportedKvStorage::Float32 => onnx_runtime_ir::DataType::Float32,
            super::ImportedKvStorage::Float16 => onnx_runtime_ir::DataType::Float16,
            super::ImportedKvStorage::Bfloat16 => onnx_runtime_ir::DataType::BFloat16,
        };
        checkpoint(ModelLoadPhase::BuildGraph)?;
        let sequence_source = if config.mmproj.is_some() {
            onnx_genai_metadata::SequenceInputKind::InputsEmbeds
        } else {
            onnx_genai_metadata::SequenceInputKind::TokenIds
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
        let module = gguf::resolve(&group, options, model_config.as_ref())
            .context("resolve original GGUF semantic roles once")?;
        let source_context = module.source_context();
        let logits_indices = (matches!(device, crate::NativeDecodeDevice::Plugin { .. })
            && module.supports_logits_indices())
        .then_some("logits_indices");
        let fixed_qsa = matches!(&device, crate::NativeDecodeDevice::Plugin { provider_name, .. } if provider_name == "metal")
            && std::env::var_os("NXRT_DRIFT_FIXED_QSA_CACHE").is_none_or(|value| value != "0");
        let profile_context = options
            .context_limit
            .map_or(source_context, |limit| source_context.min(limit.get()));
        let sparse_override = std::env::var_os("NXRT_DRIFT_FIXED_SPARSE_QSA");
        let fixed_sparse_qsa =
            fixed_qsa && prefer_fixed_sparse_qsa(profile_context, sparse_override.as_deref());
        let mut product = module
            .build_with_qsa_profiles(
                sequence_source,
                onnx_genai_mobius::builder::Limits {
                    max_nodes: options.max_nodes,
                    max_inline_bytes: options.max_inline_bytes,
                },
                logits_indices,
                fixed_qsa,
                fixed_sparse_qsa,
            )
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
        facts.insert(
            "package".into(),
            serde_json::json!({"tokenizer":{
                "vocab_size":tokenizer_vocab,
                "byte_level":byte_level,
                "special_tokens":tokenizer_product.facts,
            }}),
        );
        // This is a newly generated admitted IR product, not a file workflow.
        // Its actual keyed source travels in the prepared capability; declaring
        // a relative graph_weights path here would invent a second file source.
        facts.insert(
            "schema_version".into(),
            serde_json::json!(onnx_genai_metadata::SUPPORTED_SCHEMA_VERSION.to_string()),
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
            let metadata = onnx_genai_mobius::metadata::decoder_metadata(
                product.decoder_abi(),
                0,
                &product.graph_info()?,
                onnx_genai_metadata::ComponentImplementation::Graph,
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
        for (label, bytes) in gguf::compiler_source_inputs()
            .into_iter()
            .chain(onnx_genai_mobius::compiler_source_inputs())
        {
            hash_compiler_source(&mut hash, label, bytes);
        }
        if let Some(product) = &adapter_product {
            crate::state_identity::part(&mut hash, product.identity());
            hash_compiler_source(
                &mut hash,
                "engine/gguf_adapters.rs",
                include_bytes!("gguf_adapters.rs"),
            );
        }
        crate::state_identity::part(&mut hash, b"nxrt.direct-gguf.v3");
        match &model_config_source {
            Some(source) => {
                crate::state_identity::part(&mut hash, b"model-config.present");
                crate::state_identity::part(&mut hash, &source.digest());
            }
            None => crate::state_identity::part(&mut hash, b"model-config.absent"),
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
            companion_sources: Vec::new(),
            model_config_source,
            model_config_selection,
            companion_selection: None,
            image_geometry: None,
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
            kv_storage: policy.kv_storage,
            source_context,
            effective_context,
            device,
            graph,
        };
        if let Some(selection) = config.mmproj.as_ref() {
            super::prepared_image::attach(
                &mut imported,
                paired_product.context("paired task graph was not retained")?,
                metadata_document,
                selection,
                config,
                control,
            )?;
        }
        Ok(imported)
    }
}

#[cfg(all(test, feature = "native-backend"))]
#[path = "prepared_import_tests.rs"]
mod tests;

#[cfg(feature = "native-backend")]
fn absolute_model_config_selection(path: &Path) -> anyhow::Result<std::path::PathBuf> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(std::env::current_dir().context("resolve explicitly selected relative model configuration from the current directory")?.join(path))
    }
}

// Fixed sparse state reserves its full context on session start. Limit the
// default to the validated Metal decode capacity (Split-K FlashDecoding +
// rolling bitonic TopK validated through 16K).
fn prefer_fixed_sparse_qsa(context: usize, override_value: Option<&std::ffi::OsStr>) -> bool {
    override_value.map_or((1..=16384).contains(&context), |value| value != "0")
}
