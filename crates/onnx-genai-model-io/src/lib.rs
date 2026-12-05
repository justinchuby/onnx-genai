//! Backend-neutral model text, tokenization and workflow I/O. No ORT runtime.
mod error;
pub use error::{ModelIoError, Result};
pub mod chat_template;
mod gguf_byte_bpe;
mod gguf_sentencepiece;
pub mod token_event_decode;
pub mod tokenizer;
pub mod tokenizer_asset;
pub mod tokenizer_model;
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
mod dtype;
pub use dtype::DataType;
pub mod ports;
pub use ports::{GraphIo, GraphIoMetadata, TensorInfo};
