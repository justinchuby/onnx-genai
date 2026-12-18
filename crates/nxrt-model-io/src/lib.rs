//! Backend-neutral model text, tokenization and workflow I/O. No ORT runtime.
mod error;
pub use error::{ModelIoError, Result};
mod adapter_storage;
pub mod chat_template;
mod gguf_byte_bpe;
pub mod gguf_inspection;
pub mod gguf_lora;
mod gguf_sentencepiece;
pub mod peft_lora;
pub mod token_event_decode;
pub mod tokenizer;
pub mod tokenizer_asset;
pub mod tokenizer_model;
pub use adapter_storage::{DecodedPair, ScalarFactorStorage};
pub use chat_template::{
    ChatMessage, ChatRole, ChatTemplate, TemplateAssistantBlock, TemplateContent,
    TemplateContentBlocks, TemplateContentPart, TemplateFunction, TemplateFunctionCall,
    TemplateLimitError, TemplateLimits, TemplateToolOutput,
};
pub use gguf_byte_bpe::GgufByteBpe;
pub use gguf_sentencepiece::ScoredSentencePiece;
pub use token_event_decode::{
    SpecialTokenVisibility, TokenEventBoundaryAction, TokenEventBoundaryCurrent,
    TokenEventBoundaryRole, TokenEventBoundaryState, TokenEventDecodeContract,
    TokenEventDecodePolicy, TokenEventKind, TokenEventPiece, TokenEventPrefixState,
    TokenEventPrependScheme,
};
pub use tokenizer::{TokenIdInventory, TokenizationOptions, Tokenizer, TokenizerProgram};
pub use tokenizer_asset::{PreparedGgufTokenizer, TokenizerAsset};
pub use tokenizer_model::{RuntimeModel, RuntimeTrainer};
pub mod dtype;
pub use dtype::DataType;
pub mod ports;
pub use ports::{GraphIo, GraphIoMetadata, TensorInfo};

pub mod value;
pub use value::{ForeignTensorStorage, Value};
mod placement;
pub use placement::{AllocatorType, MemoryPlacement, MemoryType, TensorPlacement};
pub mod decode_contract;
pub mod io_roles;
pub mod model_assets;
pub mod pipeline_admission;
pub use model_assets::{
    DiscoveredModelDirectory, ModelDirectory, ModelPackageMetadata, PipelineModelDirectory,
    PipelineTokenizerAssets, discover_model_directories, graph_io_from_ir,
    graph_io_from_model_bytes, graph_io_from_model_path, graph_io_from_model_path_for_kv_pairs,
    graph_io_from_model_path_for_names, model_weight_bytes,
};
pub use pipeline_admission::validate_prepared_graph_admission;

mod decoder_abi;
pub mod interop;
mod proposer_graph;
