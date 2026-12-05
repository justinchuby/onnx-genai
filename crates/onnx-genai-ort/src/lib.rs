//! Safe Rust wrapper over the ONNX Runtime C API.
//!
//! This provides a thin, safe layer over ORT's C API, giving us:
//! - Full control over IoBinding (for zero-copy KV cache passing)
//! - Latest ORT features (opset 24, tensor scatter)
//! - Support for all Execution Providers (CUDA, DirectML, QNN, CoreML, etc.)
//!
//! Design: reference the `ort` crate (pyke) for patterns, but use latest ORT directly.

#[cfg(all(
    feature = "cuda",
    not(any(
        feature = "cuda-12060",
        feature = "cuda-12080",
        feature = "cuda-12090",
        feature = "cuda-13000"
    ))
))]
compile_error!(
    "onnx-genai CUDA build: no CUDA version selected. Enable exactly one of cuda-12060 | cuda-12080 | cuda-12090 | cuda-13000."
);

#[cfg(any(
    all(feature = "cuda-12060", feature = "cuda-12080"),
    all(feature = "cuda-12060", feature = "cuda-12090"),
    all(feature = "cuda-12060", feature = "cuda-13000"),
    all(feature = "cuda-12080", feature = "cuda-12090"),
    all(feature = "cuda-12080", feature = "cuda-13000"),
    all(feature = "cuda-12090", feature = "cuda-13000")
))]
compile_error!(
    "onnx-genai CUDA build: multiple CUDA versions selected; cudarc bindings cannot compile with more than one. Enable exactly one of cuda-12060 | cuda-12080 | cuda-12090 | cuda-13000 (and set default-features = false on inter-crate deps if you override the default)."
);

pub mod allocator;
pub mod binding;
pub mod chat_template;
#[cfg(feature = "cuda")]
pub mod cuda_rt;
pub mod decode;
pub mod decode_contract;
#[cfg(feature = "cuda")]
pub mod device_sampler;
pub mod eagle3;
pub mod env;
pub mod error;
mod gguf_byte_bpe;
mod gguf_sentencepiece;
pub mod governed_allocator;
pub mod io_roles;
pub mod loader;
#[cfg(feature = "cuda")]
mod managed_cuda_allocator;
pub mod mtp;
mod pipeline_admission;
pub mod profile;
pub mod runtime_capability;
pub mod session;
mod session_owner;
pub mod thread_affinity;
mod token_event_decode;
pub mod tokenizer;
mod tokenizer_asset;
mod tokenizer_model;
pub mod value;

pub use allocator::{Allocator, AllocatorType, MemoryInfo, MemoryType};
pub use binding::IoBinding;
pub use chat_template::{
    ChatMessage, ChatRole, ChatTemplate, TemplateAssistantBlock, TemplateContent,
    TemplateContentBlocks, TemplateContentPart, TemplateFunction, TemplateFunctionCall,
    TemplateLimitError, TemplateLimits, TemplateToolOutput,
};
pub use decode::{
    BatchStepLogits, BatchedDecodeSession, BatchedSharedBufferDecodeSession,
    BatchedStaticCacheDecodeSession, DecodeKvMode, DecodeSession, DecodeSessionOptions,
    DeviceSampleParams, LogitsD2hStats, SharedBufferBatchOptions, StaticCacheBindingMode,
    StaticCacheBufferInfo, StaticCacheDecodeOptions, StaticCacheDecodeSession,
    StaticCacheSignature,
};
pub use eagle3::{
    Eagle3DecodeOptions, Eagle3DecodeSession, Eagle3DraftKvMode, Eagle3HeadSignature,
    Eagle3PastSnapshot, Eagle3PastTensor, Eagle3StepOutput,
};
pub use env::Environment;
pub use error::{OrtError, Result};
pub use gguf_byte_bpe::GgufByteBpe;
pub use gguf_sentencepiece::ScoredSentencePiece;
pub use loader::{
    ModelDirectory, ModelPackageMetadata, PipelineModelDirectory, PipelineModels,
    PipelineTokenizerAssets, graph_io_from_ir, graph_io_from_model_bytes, graph_io_from_model_path,
    graph_io_from_model_path_for_kv_pairs, graph_io_from_model_path_for_names, model_weight_bytes,
};
#[cfg(feature = "cuda")]
pub use managed_cuda_allocator::{ManagedCudaAllocatorConfig, ManagedCudaAllocatorStats};
pub use mtp::{
    MtpDecodeOptions, MtpDecodeSession, MtpDraftKvMode, MtpHeadSignature, MtpPastSnapshot,
    MtpStepOutput, MtpTensorView,
};
pub use onnx_genai_runtime_config::EpSelection;
pub use onnx_model_package::{
    SelectionRequest as ModelPackageSelection, is_model_package_directory,
};
pub use session::{
    ConcurrentRunSupport, CudaAttentionMode, EpCapabilities, ExecutionProviderStatus, GraphIo,
    GraphIoMetadata, HardwareKind, ResolvedEp, RunPhaseError, Session, SessionOptions,
    SkippedExecutionProvider, TensorInfo, USE_ENV_ALLOCATORS, available_execution_providers,
    capability, ep_selection, resolve_execution_provider, selectable_execution_providers,
};
pub use thread_affinity::{OwnerThread, ThreadAccess, ThreadAffinity, ThreadAffinityError};
pub use token_event_decode::{
    SpecialTokenVisibility, TokenEventBoundaryAction, TokenEventBoundaryCurrent,
    TokenEventBoundaryRole, TokenEventBoundaryState, TokenEventDecodeContract,
    TokenEventDecodePolicy, TokenEventKind, TokenEventPiece, TokenEventPrefixState,
    TokenEventPrependScheme,
};
pub use tokenizer::{TokenIdInventory, TokenizationOptions, Tokenizer, TokenizerProgram};
pub use tokenizer_asset::{PreparedGgufTokenizer, TokenizerAsset};
pub use tokenizer_model::{RuntimeModel, RuntimeTrainer};
pub use value::{DataType, Value};

/// Human-readable report of the ONNX Runtime shared library selected for this process.
///
/// Calling this resolves ORT if it has not already been loaded, so it is suitable
/// for CLI diagnostics such as `onnx-genai version`.
#[must_use]
pub fn onnxruntime_library_report() -> String {
    let previous_report_setting = onnx_genai_ort_sys::set_ort_selection_report_enabled(false);
    let load_error = onnx_genai_ort_sys::ort_load_error();
    onnx_genai_ort_sys::set_ort_selection_report_enabled(previous_report_setting);
    match load_error {
        Some(error) => format!("failed to load ({error})"),
        None => {
            let path = onnx_genai_ort_sys::loaded_ort_path()
                .map(|path| path.display().to_string())
                .unwrap_or_else(|| "<unknown path>".to_owned());
            let version = onnx_genai_ort_sys::loaded_ort_version()
                .unwrap_or_else(|| "unknown version".to_owned());
            let api = onnx_genai_ort_sys::loaded_ort_api_version()
                .map_or_else(|| "unknown".to_owned(), |api| api.to_string());
            let reason = onnx_genai_ort_sys::loaded_ort_reason()
                .unwrap_or_else(|| "dynamic loader default search path".to_owned());
            format!("{version} (API {api}) from {path} ({reason})")
        }
    }
}

mod proposer_graph;
pub use proposer_graph::ProposerGraphExecution;

pub use pipeline_admission::validate_prepared_graph_admission;
