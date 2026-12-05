//! Independent decoder admission reuses the ordinary package/ABI authorities.
use super::{NativeDraftExecutor, NativeDraftVocabulary};
use crate::engine::load::{
    admit_inference_metadata, load_inference_metadata, maybe_fill_hybrid_io_from_graph,
};
use crate::native_decode::{NativeDecodeDevice, NativeDecodeLoadOptions, NativeDecodeSession};
use crate::{Engine, EngineConfig, NativeStateFilePolicy, ProcessorAllocationScope};
use anyhow::Context;
use onnx_genai_model_io::ModelDirectory;
use onnx_genai_model_io::Tokenizer;
use std::sync::Arc;

/// Actual auxiliary resources supplied by the owning Engine. This does not
/// claim ownership of inline/IR weights outside the existing loader profile.
pub(crate) struct NativeDraftLoadResources {
    pub(crate) onnx_load_limits: onnx_runtime_loader::OnnxLoadLimits,
    pub(crate) cpu: onnx_runtime_ep_cpu::CpuMemoryResources,
    pub(crate) mapping:
        Option<Arc<dyn onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission>>,
    pub(crate) scope: ProcessorAllocationScope,
    #[cfg(feature = "native-cuda")]
    pub(crate) governor: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>,
    #[cfg(feature = "native-cuda")]
    pub(crate) process: onnx_runtime_memory_governor::ProcessMemoryManager,
}

impl NativeDraftExecutor {
    pub(crate) fn load_package(
        directory: &ModelDirectory,
        target: &NativeDecodeSession,
        target_tokenizer: &Tokenizer,
        target_vocabulary: usize,
        config: &EngineConfig,
        resources: NativeDraftLoadResources,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            target.is_cpu_executor(),
            "independent Native Draft currently requires an explicitly selected CPU target/proposer profile; select Native CPU rather than implicitly transferring target state across devices"
        );
        NativeDraftVocabulary::graph_size(target, Some(target_vocabulary), "target")?;
        let mut metadata = load_inference_metadata(directory, &config.onnx_load_limits)
            .with_context(|| {
                format!(
                    "resolve independent Native Draft metadata at {}",
                    directory.root.display()
                )
            })?;
        admit_inference_metadata(&metadata)
            .context("admit independent Native Draft package semantics")?;
        let workflow = &metadata.pipeline.as_ref().context(
            "independent Native Draft package must declare its decoder workflow; export canonical inference metadata",
        )?.workflow;
        anyhow::ensure!(
            Engine::decode_core_covers(workflow, metadata.speculative.as_ref()),
            "independent Native Draft package '{}' requires composite execution beyond its declared decoder; export a complete independent decoder artifact rather than skipping workflow effects",
            directory.root.display()
        );
        maybe_fill_hybrid_io_from_graph(
            &mut metadata,
            &directory.model_path,
            &config.onnx_load_limits,
        )?;
        let tokenizer = directory.tokenizer_asset.load().with_context(|| {
            format!(
                "load independent Native Draft tokenizer {}",
                directory.tokenizer_asset.path.display()
            )
        })?;
        let graph_weights =
            crate::keyed_weights::GraphWeightFiles::resolve(&directory.root, &metadata)?;
        let files = graph_weights.for_graph(&directory.model_path)?;
        let mut decoder = NativeDecodeSession::load_with_resources(
            crate::native_model_source::NativeModelSource::File(
                (directory.model_path).to_path_buf(),
            ),
            NativeDecodeDevice::Cpu,
            NativeDecodeLoadOptions {
                onnx_load_limits: &resources.onnx_load_limits,
                state_scope: resources.scope.clone(),
                parameter_overlay_sources: &[],
                external_mapping_admission: resources.mapping,
                keyed_weight_files: files.map_or(&[], |files| files.containers.as_slice()),
                cpu_resources: resources.cpu,
                #[cfg(feature = "native-cuda")]
                cuda_offload_policy: None,
                #[cfg(feature = "native-cuda")]
                cuda_memory_governor: resources.governor,
                #[cfg(feature = "native-cuda")]
                process_memory_manager: resources.process,
                io: metadata.decoder_io(),
                metadata_max_len: metadata
                    .model
                    .as_ref()
                    .and_then(|model| model.max_sequence_length),
                key_sequence_lengths_policy: crate::decode::key_sequence_lengths_policy(&metadata),
                decode_precision: config.decode_precision,
                decode_batch: config.native_decode_batch,
            },
        )
        .with_context(|| {
            format!(
                "load independent Native Draft decoder {}",
                directory.model_path.display()
            )
        })?;
        let width = NativeDraftVocabulary::graph_size(
            &decoder,
            metadata.model.as_ref().and_then(|model| model.vocab_size),
            "proposer",
        )?;
        let vocabulary = NativeDraftVocabulary::from_tokenizers(
            target_vocabulary,
            width,
            target_tokenizer,
            &tokenizer,
        )?;
        decoder.set_prefill_chunk_size(
            metadata
                .model
                .as_ref()
                .and_then(|model| model.runtime_configurable.as_ref())
                .and_then(|runtime| runtime.chunked_prefill.as_ref())
                .and_then(|chunked| chunked.chunk_size),
        );
        if config.native_state_files != NativeStateFilePolicy::Disabled {
            decoder.state_identity = Some(
                crate::state_identity::decoder_identity(
                    directory,
                    &metadata,
                    &tokenizer,
                    config.decode_precision,
                    decoder.inference_session().graph(),
                    &graph_weights,
                    &config.onnx_load_limits,
                )
                .context("resolve independent Native Draft portable artifact identity")?,
            );
        }
        Self::new(
            decoder,
            vocabulary,
            resources.scope,
            metadata
                .model
                .as_ref()
                .and_then(|model| model.max_sequence_length),
        )
    }
}
