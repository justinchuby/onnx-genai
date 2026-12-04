//! Sealed in-memory bare-container capability used by Engine and Server front doors.
use super::*;
use crate::{ModelLoadControl, ModelLoadPhase};
use anyhow::ensure;
use std::{path::Path, sync::Arc};

// Rust normalizes CRLF source lines. Hash that same text representation so
// identical compiler sources remain portable across Git checkout policies.
#[cfg(feature = "native-backend")]
fn hash_compiler_source(hash: &mut sha2::Sha256, label: &str, bytes: &[u8]) {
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

/// A resolved model source. Its private imported product keeps the original
/// admitted mapping, executable graph and typed contracts together.
pub struct PreparedModel {
    directory: ModelDirectory,
    original_source: std::path::PathBuf,
    control: ModelLoadControl,
    provider: Option<crate::memory_authority::SharedMemoryAuthorityProvider>,
    #[cfg(feature = "native-backend")]
    imported: Option<Arc<PreparedImport>>,
}
impl PreparedModel {
    #[cfg(feature = "native-backend")]
    pub(super) fn native_source(&self) -> crate::native_decode::NativeDecodeModelSource {
        match &self.imported {
            Some(imported) => crate::native_decode::NativeDecodeModelSource::KeyedGraph(Box::new(
                imported.graph.clone(),
            )),
            None => crate::native_decode::NativeDecodeModelSource::File(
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
    ) -> anyhow::Result<onnx_genai_ort::GraphIoMetadata> {
        match &self.imported {
            Some(imported) => Ok(onnx_genai_ort::graph_io_from_ir(&imported.graph)?),
            None => Ok(onnx_genai_ort::graph_io_from_model_path_for_kv_pairs(
                &self.directory.model_path,
                kv_inputs,
                kv_outputs,
                limits,
            )?),
        }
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
            imported.source.verify_unchanged()?;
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
    /// Borrow the sealed imported model's typed inference facts without reading
    /// any files. Ordinary package/file models and non-Native builds return None.
    pub fn inference_metadata(&self) -> Option<&InferenceMetadata> {
        #[cfg(feature = "native-backend")]
        if let Some(imported) = &self.imported {
            return Some(&imported.metadata);
        }
        None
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
        path: &Path,
        config: &EngineConfig,
        session_options: &SessionOptions,
        provider: Option<&crate::memory_authority::SharedMemoryAuthorityProvider>,
        control: &ModelLoadControl,
    ) -> anyhow::Result<Self> {
        use onnx_genai_metadata::TokenizerArtifactFormat;
        use onnx_genai_mobius::gguf;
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
        let planning =
            super::governor::HostPlanningDomain::resolve(&config.limits, None, provider)?;
        let mapping = planning.mapping_admission();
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
                .check(ModelLoadPhase::ResolveModel)
                .map_err(|e| Box::new(e) as onnx_runtime_loader::SourceCheckError)
        })?;
        checkpoint(ModelLoadPhase::ResolveModel)?;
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
        let product = gguf::build(
            &index,
            gguf::BuildOptions {
                cache_dtype: dtype,
                max_layers: config.onnx_load_limits.expanded_nodes.get(),
                max_tensors: policy.max_fact_values.get(),
                max_nodes: config.onnx_load_limits.expanded_nodes.get(),
                max_inline_bytes: policy.graph_bytes.get(),
            },
        )
        .context("construct a Native executable graph from the admitted GGUF source")?;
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
        facts.insert(
            "package".into(),
            serde_json::json!({"tokenizer":{
                "vocab_size":tokenizer_vocab,
                "byte_level":byte_level,
                "artifacts":[{"location":"source.gguf","format":match format {
                    TokenizerArtifactFormat::GgufHuggingFaceJson => "gguf_hugging_face_json",
                    _ => "gguf_vocabulary",
                }}],
                "special_tokens":tokenizer_product.facts,
            }}),
        );
        facts.insert(
            "graph_weights".into(),
            serde_json::json!({
                "decoder": [{"path":"source.gguf","format":"gguf"}]
            }),
        );
        checkpoint(ModelLoadPhase::ParseMetadata)?;
        let metadata = onnx_genai_mobius::metadata::decoder_metadata(
            product.decoder_abi(),
            0,
            &product.graph_info()?,
            "decoder",
            facts,
            &tokenizer_product.facts,
        )?;
        metadata.check_json_size(policy.metadata_bytes.get())?;
        let mut hash = Sha256::new();
        for (label, bytes) in gguf::compiler_source_inputs()
            .into_iter()
            .chain(onnx_genai_mobius::compiler_source_inputs())
        {
            hash_compiler_source(&mut hash, label, bytes);
        }
        crate::state_identity::part(&mut hash, b"nxrt.direct-gguf.v1");
        crate::state_identity::part(&mut hash, &source.digest());
        crate::state_identity::canonical(&mut hash, metadata.document())?;
        let metadata = metadata.into_metadata();
        let identity: [u8; 32] = hash.finalize().into();
        checkpoint(ModelLoadPhase::ParseMetadata)?;
        let directory = ModelDirectory {
            root: root.to_path_buf(),
            // The physical source is identity/display data, never an ONNX
            // artifact to reopen. Execution consumes `graph` below.
            model_path: source.source().path().to_path_buf(),
            tokenizer_asset: asset,
            metadata_path: None,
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
            graph: product.graph,
        })
    }
}

#[cfg(all(test, feature = "native-backend"))]
#[path = "prepared_import_tests.rs"]
mod tests;
