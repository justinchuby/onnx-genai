//! Sealed two-root bare-container capability used by Engine and Server front doors.
use super::*;
use crate::{ModelLoadControl, ModelLoadPhase};
use anyhow::ensure;
use std::{path::Path, sync::Arc};

/// A resolved model source. Its fields are private: a cache directory alone does
/// not authorize another source root or constitute a self-contained package.
pub struct PreparedModel {
    directory: ModelDirectory,
    original_source: std::path::PathBuf,
    control: ModelLoadControl,
    provider: Option<crate::memory_authority::SharedMemoryAuthorityProvider>,
    #[cfg(feature = "native-backend")]
    imported: Option<Arc<PreparedImport>>,
}
impl PreparedModel {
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
            imported.source.verify_unchanged()?;
            imported._cache.verify()?;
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
    pub fn chat_template(&self) -> Option<&onnx_genai_ort::ChatTemplate> {
        #[cfg(feature = "native-backend")]
        if let Some(imported) = &self.imported {
            return imported.chat_template.as_ref();
        }
        None
    }
    pub(super) fn failed_load(self: Arc<Self>, cause: anyhow::Error) -> anyhow::Error {
        #[cfg(feature = "native-backend")]
        {
            if let Ok(prepared) = Arc::try_unwrap(self)
                && let Some(imported) = prepared.imported
                && let Ok(imported) = Arc::try_unwrap(imported)
            {
                let PreparedImport { _cache: cache, .. } = imported;
                if let Ok(mut cache) = Arc::try_unwrap(cache)
                    && let Err(cleanup) = cache.cleanup()
                {
                    return cleanup
                        .context(format!("original prepared GGUF load failed: {cause:#}"));
                }
            }
        }
        cause
    }
    pub(super) fn validate_authority(
        &self,
        config: &EngineConfig,
        provider: Option<&crate::memory_authority::SharedMemoryAuthorityProvider>,
    ) -> anyhow::Result<()> {
        if self.is_imported() {
            #[cfg(feature = "native-backend")]
            {
                ensure!(
                    config.decode_backend != EngineDecodeBackend::Ort
                        && config.native_device.as_ref().is_none_or(
                            |requested| requested == &self.imported.as_ref().unwrap().device
                        ),
                    "prepared GGUF capability requires its original Native CPU placement; leave the device unset or select CPU instead of changing backend/device after preparation"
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
    pub fn tokenizer(&self) -> anyhow::Result<Tokenizer> {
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
        if path.is_file() {
            #[cfg(feature = "native-backend")]
            {
                let imported = Arc::new(PreparedImport::prepare(
                    path,
                    config,
                    session_options,
                    provider,
                    &control,
                )?);
                return Ok(Arc::new(Self {
                    directory: imported.directory.clone(),
                    original_source: path.to_path_buf(),
                    control,
                    provider: provider.cloned(),
                    imported: Some(imported),
                }));
            }
            #[cfg(not(feature = "native-backend"))]
            anyhow::bail!(
                "regular-file GGUF import '{}' requires the native-backend build and explicit Native CPU execution; export an ONNX package for the ORT reference",
                path.display()
            );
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
        }))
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
    chat_template: Option<onnx_genai_ort::ChatTemplate>,
    pub(crate) source: onnx_runtime_loader::AdmittedWeightSource,
    pub(super) planning: super::governor::HostPlanningDomain,
    pub(super) mapping: Arc<dyn onnx_runtime_loader::ExternalMappingAdmission>,
    pub(crate) identity: [u8; 32],
    kv_storage: super::ImportedKvStorage,
    // Placement is resolved once against the actual preparation options. A
    // later worker must not re-probe a changed environment or accelerator.
    pub(super) device: crate::NativeDecodeDevice,
    // Generated files and their Disk owner outlive all graph/path consumers.
    _cache: Arc<super::import_cache::ImportCacheEntry>,
}
#[cfg(feature = "native-backend")]
impl PreparedImport {
    pub(crate) fn metadata(&self) -> &InferenceMetadata {
        &self.metadata
    }
    pub(crate) fn directory(&self) -> &ModelDirectory {
        &self.directory
    }
    fn prepare(
        path: &Path,
        config: &EngineConfig,
        session_options: &SessionOptions,
        provider: Option<&crate::memory_authority::SharedMemoryAuthorityProvider>,
        control: &ModelLoadControl,
    ) -> anyhow::Result<Self> {
        use crate::ProcessorAllocationRole;
        use onnx_genai_metadata::TokenizerArtifactFormat;
        use onnx_genai_ort::graph_recipe::{
            self, catalog::GRAPH_RECIPE_CATALOG, gguf_facts::FactLimits,
        };
        use sha2::{Digest, Sha256};
        ensure!(
            config.decode_backend != EngineDecodeBackend::Ort,
            "bare GGUF source '{}' requires Native CPU graph import; ORT is an explicit reference backend and cannot consume this admitted keyed-source capability",
            path.display()
        );
        let device = resolve_native_decode_device(config.native_device.clone(), session_options)
            .context("resolve Native device before admitting the bare GGUF source")?;
        ensure!(
            device == crate::NativeDecodeDevice::Cpu,
            "bare GGUF graph import has Native CPU execution capability, but the requested or automatically resolved device is {device:?}; select --device cpu or use a package supporting that device; no CPU fallback was performed"
        );
        ensure!(
            config.startup_lora.is_empty(),
            "bare GGUF decoder import does not yet declare an adapter service/source-role product; remove --lora/--lora-scaled or use an authored package with proved Native adapter mappings"
        );
        ensure!(
            config.package_variant.is_none(),
            "a bare GGUF file has no package variants; remove package_variant or select an authored model package"
        );
        let planning = super::governor::HostPlanningDomain::resolve_for_import(
            &config.limits,
            provider,
            &config.gguf_import.cache_root,
        )?;
        let mapping = planning.mapping_admission();
        let scope = planning.import_scope()?;
        let absolute = std::path::absolute(path).context("resolve explicit GGUF source path")?;
        let root = absolute
            .parent()
            .context("GGUF source has no containing directory")?;
        let member = Path::new(
            absolute
                .file_name()
                .context("GGUF source needs a physical filename")?,
        );
        let source =
            onnx_runtime_loader::OpenedWeightSource::open_confined(root, member, "source.gguf")?
                .admit_and_map(Arc::clone(&mapping), || {
                    control
                        .check(ModelLoadPhase::HashSource)
                        .map_err(|e| Box::new(e) as onnx_runtime_loader::SourceCheckError)
                })?;
        let checkpoint = |phase| -> anyhow::Result<()> {
            control.check(phase)?;
            source.verify_unchanged()?;
            Ok(())
        };
        let policy = &config.gguf_import;
        let index = source.gguf_index_with_limits(policy.header_bytes.get(), || {
            control
                .check(ModelLoadPhase::ResolveRecipe)
                .map_err(|e| Box::new(e) as onnx_runtime_loader::SourceCheckError)
        })?;
        checkpoint(ModelLoadPhase::ResolveRecipe)?;
        let recipe = graph_recipe::catalog::select_graph_recipe(&index)?;
        let format = if index.metadata.contains_key("tokenizer.huggingface.json") {
            TokenizerArtifactFormat::GgufHuggingFaceJson
        } else {
            TokenizerArtifactFormat::GgufVocabulary
        };
        let asset = onnx_genai_ort::TokenizerAsset {
            path: source.source().path().to_path_buf(),
            format,
        };
        let tokenizer_product = asset.load_from_gguf_header(&index)?;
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
                    onnx_genai_ort::ChatTemplate::from_source_with_special_tokens(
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
            onnx_genai_ort::RuntimeModel::GgufByteBpe(_)
        ) || tokenizer
            .inner()
            .get_decoder()
            .is_some_and(crate::tokenization::has_byte_decoder);
        let mut facts = recipe.facts(
            &index,
            FactLimits {
                max_values: policy.max_fact_values.get(),
                max_text_bytes: policy.max_fact_text_bytes.get(),
            },
        )?;
        ensure!(
            config.kv_cache_dtype == KvDType::F32,
            "bare GGUF import currently requires the F32 logical paged KV codec; select kv_cache_dtype=F32 and use gguf_import.kv_storage for explicit F32/F16/BF16 graph storage"
        );
        let dtype = policy.kv_storage.onnx_code();
        let tokenizer_vocab = tokenizer.inner().get_vocab_size(true);
        let embedding_rows = facts["tensors"]["token_embd.weight"]["shape"][0]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .context("GGUF recipe requires an addressable input embedding row count")?;
        let output_key = if facts["tensors"].get("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output_rows = facts["tensors"][output_key]["shape"][0]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .context("GGUF recipe requires an addressable output vocabulary row count")?;
        ensure!(
            tokenizer.contiguous_token_id_prefix_len() >= output_rows
                && tokenizer
                    .maximum_token_id()
                    .is_some_and(|id| u64::from(id) < embedding_rows as u64),
            "GGUF tokenizer inventory has {tokenizer_vocab} entries/{} contiguous output IDs and maximum input ID {:?}, input embeddings have {embedding_rows} rows and logits have {output_rows}; cover every generated output ID and provide embedding rows for all actual tokenizer IDs (sparse input-only IDs are permitted)",
            tokenizer.contiguous_token_id_prefix_len(),
            tokenizer.maximum_token_id()
        );

        facts["policy"] = serde_json::json!({"cache_dtype":dtype,"graph_artifact":"decoder.onnx","source_artifact":"source.gguf","tokenizer_format":match format {TokenizerArtifactFormat::GgufHuggingFaceJson=>"gguf_hugging_face_json",_=>"gguf_vocabulary"},"tokenizer_byte_level":byte_level,"tokenizer_vocab_size":tokenizer_vocab,"special_tokens":tokenizer_product.facts});
        facts["policy"]["limits"] = serde_json::json!({"graph_bytes":policy.graph_bytes.get(),"metadata_bytes":policy.metadata_bytes.get(),"header_bytes":policy.header_bytes.get(),"max_fact_values":policy.max_fact_values.get(),"max_fact_text_bytes":policy.max_fact_text_bytes.get(),"render_operations":policy.render_operations.get()});
        // These are real, pre-admitted numeric scratch capacities. Facts/JSON,
        // tokenizer, textproto/protobuf/IR constructors retain an opaque boundary.
        let mut graph_text =
            scope.allocate::<u8>(policy.graph_bytes.get(), ProcessorAllocationRole::Scratch)?;
        checkpoint(ModelLoadPhase::RenderGraph)?;
        let length = graph_recipe::render_graph_recipe_into(
            recipe.graph_source(),
            &facts,
            policy.render_operations,
            graph_text.as_mut_slice(),
        )?;
        checkpoint(ModelLoadPhase::RenderGraph)?;
        let binary = onnx_runtime_loader::proto::textproto_to_binary(
            std::str::from_utf8(&graph_text.as_slice()[..length])?,
            &config.onnx_load_limits,
        )?;
        ensure!(
            binary.len() <= policy.graph_bytes.get(),
            "generated GGUF ONNX binary has {} bytes exceeding graph_bytes={}; raise the explicit graph output limit",
            binary.len(),
            policy.graph_bytes
        );
        let io = onnx_genai_ort::graph_io_from_model_bytes(&binary, &config.onnx_load_limits)?;
        let mut recipe_scratch = scope.allocate::<u8>(
            policy.metadata_bytes.get(),
            ProcessorAllocationRole::Scratch,
        )?;
        let mut metadata_output = scope.allocate::<u8>(
            policy.metadata_bytes.get(),
            ProcessorAllocationRole::Scratch,
        )?;
        checkpoint(ModelLoadPhase::ParseMetadata)?;
        let (metadata, metadata_bytes) = graph_recipe::metadata::render_decoder_metadata_into(
            recipe.metadata_source(),
            &facts,
            policy.render_operations,
            &io,
            "decoder.onnx",
            recipe_scratch.as_mut_slice(),
            metadata_output.as_mut_slice(),
        )?;
        checkpoint(ModelLoadPhase::ParseMetadata)?;
        let mut hash = Sha256::new();
        let source_digest = source.digest();
        let policy_identity = serde_json::to_vec(&facts["policy"])?;
        for bytes in [
            b"nxrt.prepared-gguf.v1".as_slice(),
            source_digest.as_slice(),
            GRAPH_RECIPE_CATALOG.as_bytes(),
            recipe.id().as_bytes(),
            recipe.graph_source().as_bytes(),
            recipe.metadata_source().as_bytes(),
            policy_identity.as_slice(),
            binary.as_slice(),
            &metadata_output.as_slice()[..metadata_bytes],
        ] {
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        }
        let identity: [u8; 32] = hash.finalize().into();
        let key = identity
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let disk_bytes = u64::try_from(binary.len())?
            .checked_add(u64::try_from(metadata_bytes)?)
            .context("generated GGUF cache length overflow")?;
        let cache_root = policy.cache_root.join(planning.import_cache_partition());
        let cache = super::import_cache::ImportCacheEntry::publish(
            &cache_root,
            &key,
            &binary,
            &metadata_output.as_slice()[..metadata_bytes],
            || planning.import_disk(disk_bytes),
            control,
        )?;
        if let Err(cause) = checkpoint(ModelLoadPhase::PublishCache) {
            if let Ok(mut owner) = Arc::try_unwrap(cache)
                && let Err(cleanup) = owner.cleanup()
            {
                return Err(
                    cleanup.context(format!("original GGUF source validation failed: {cause:#}"))
                );
            }
            return Err(cause);
        }
        let directory = ModelDirectory {
            root: cache.root.clone(),
            model_path: cache.root.join("decoder.onnx"),
            tokenizer_asset: asset,
            metadata_path: Some(cache.root.join("inference_metadata.json")),
            genai_config_path: None,
        };
        Ok(Self {
            directory,
            metadata,
            tokenizer,
            chat_template,
            source,
            planning,
            mapping,
            identity,
            kv_storage: policy.kv_storage,
            device,
            _cache: cache,
        })
    }
}

#[cfg(all(test, feature = "native-backend"))]
#[path = "prepared_import_tests.rs"]
mod tests;
