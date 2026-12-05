//! Resolve the actual CPU EAGLE graph, governed embedding table and hidden ABI.
use super::*;
use crate::Eagle3Config;
use crate::model_f32_weights::F32WeightAllocator;
use std::io::Read;

pub(crate) struct NativeEagleLoadResources {
    pub(crate) onnx_load_limits: onnx_runtime_loader::OnnxLoadLimits,
    pub(crate) portable_files: bool,
    pub(crate) target_output_vocabulary: usize,
    pub(crate) cpu: onnx_runtime_ep_cpu::CpuMemoryResources,
    pub(crate) mapping:
        Option<Arc<dyn onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission>>,
    pub(crate) scope: ProcessorAllocationScope,
}
impl NativeEagleExecutor {
    pub(crate) fn load_package(
        config: &Eagle3Config,
        target: &mut NativeDecodeSession,
        graph_weights: &crate::keyed_weights::GraphWeightFiles,
        resources: NativeEagleLoadResources,
    ) -> anyhow::Result<Self> {
        crate::config::validate_eagle3_config(config)?;
        anyhow::ensure!(
            target.is_cpu_executor(),
            "Native EAGLE requires the explicitly selected CPU target/head profile; choose Native CPU rather than implicitly transferring hidden state across devices"
        );
        let target_vocab = super::super::native_proposer::NativeDraftVocabulary::graph_size(
            target,
            Some(resources.target_output_vocabulary),
            "EAGLE target",
        )?;
        anyhow::ensure!(
            config.vocab_size >= target_vocab,
            "Native EAGLE embedding table has {} rows but actual target logits expose {target_vocab} output IDs; supply an embedding row for every possible target seed",
            config.vocab_size
        );
        let head = NativeProposerGraph::load(crate::pipeline::NativeProposerGraphLoad {
            onnx_load_limits: &resources.onnx_load_limits,
            component_name: "eagle_head",
            path: &config.head_model,
            package_root: config
                .head_model
                .parent()
                .unwrap_or_else(|| std::path::Path::new(".")),
            graph_weights,
            device: &crate::NativeDecodeDevice::Cpu,
            resources: resources.cpu.clone(),
            mapping_admission: resources.mapping,
            portable_files: resources.portable_files,
        })
        .with_context(|| {
            format!(
                "load independently configured Native EAGLE graph {}",
                config.head_model.display()
            )
        })?;
        let adapter = head.executor();
        let signature=Eagle3DecodeSession::detect(adapter.as_ref())?.context("Native EAGLE graph omits its required embedding/fused/recycled/logits/hidden port contract; export a complete EAGLE head")?;
        anyhow::ensure!(
            signature.hidden_size == config.hidden_size,
            "Native EAGLE actual head hidden width {} differs from configured {}; repair the declared embedding/target hidden contract",
            signature.hidden_size,
            config.hidden_size
        );
        let fused=config.hidden_size.checked_mul(config.target_hidden_outputs.len()).context("Native EAGLE declared feature inventory/hidden width overflows; reduce its exported geometry")?;
        anyhow::ensure!(
            signature.fused_hidden_size == fused,
            "Native EAGLE head fused input width {} differs from {} declared feature rows of width {}; repair the graph/configuration before target binding",
            signature.fused_hidden_size,
            config.target_hidden_outputs.len(),
            config.hidden_size
        );
        for name in &config.target_hidden_outputs {
            let output=target.inference_session().outputs().iter().find(|port|port.name==*name).with_context(||format!("Native EAGLE target graph omits declared hidden output '{name}'; export every configured anchor port"))?;
            let dtype = match output.dtype {
                onnx_runtime_ir::DataType::Float32 => onnx_genai_model_io::DataType::Float32,
                onnx_runtime_ir::DataType::Float16 => onnx_genai_model_io::DataType::Float16,
                onnx_runtime_ir::DataType::BFloat16 => onnx_genai_model_io::DataType::BFloat16,
                other => anyhow::bail!(
                    "Native EAGLE target hidden output '{name}' dtype {other:?} is unsupported; export a floating activation port matching the head"
                ),
            };
            anyhow::ensure!(
                dtype == signature.activation_dtype
                    && output.shape.last()
                        == Some(&onnx_runtime_ir::Dim::Static(config.hidden_size)),
                "Native EAGLE target hidden port '{name}' shape/dtype {:?}/{dtype:?} does not match actual head width {}/{:?}; export matching explicit anchor ports",
                output.shape,
                signature.hidden_size,
                signature.activation_dtype
            );
        }
        let embedder = LinearEmbedder::from_weights(
            F32WeightAllocator::from_cpu_resources(&resources.cpu).read_matrix(
                &config.embedding_weights,
                config.vocab_size,
                config.hidden_size,
            )?,
            config.vocab_size,
            config.hidden_size,
        )?;
        let map=config.token_map.as_ref().map(|path|->anyhow::Result<_>{
            let mut file=std::fs::File::open(path).with_context(||format!("open Native EAGLE vocabulary map {}",path.display()))?;
            let bytes=file.metadata()?.len();
            anyhow::ensure!(bytes.is_multiple_of(8),"Native EAGLE vocabulary map '{}' has {bytes} bytes, which is not a sequence of signed 64-bit IDs; export a complete little-endian token map",path.display());
            let mut ids=resources.scope.allocate::<TokenId>(usize::try_from(bytes/8)?,ProcessorAllocationRole::SemanticState)?;
            for id in ids.as_mut_slice() {let mut scalar=[0u8;8];file.read_exact(&mut scalar).with_context(||format!("read Native EAGLE vocabulary map '{}' without truncation",path.display()))?;let value=i64::from_le_bytes(scalar);*id=TokenId::try_from(value).with_context(||format!("Native EAGLE vocabulary map '{}' contains invalid target ID {value}; export valid target IDs",path.display()))?;}
            Ok(ids)
        }).transpose()?;
        // Admit every actual head participant before changing target bindings.
        let model = Self::new(
            head,
            embedder,
            map.as_ref().map(|ids| ids.as_slice()),
            config.target_hidden_outputs.clone(),
            Eagle3DecodeOptions {
                kv_mode: config.kv_mode,
                batch_size: 1,
            },
            resources.scope,
        )?;
        target.declare_conditioning_outputs(&config.target_hidden_outputs)?;
        Ok(model)
    }
}
