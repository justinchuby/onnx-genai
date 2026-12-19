//! # nxrt
//!
//! A Rust inference runtime for generative AI models built on ONNX Runtime.
//!
//! Reference implementation of the ONNX inference metadata standard
//! ([onnx/onnx#8184](https://github.com/onnx/onnx/issues/8184)).

pub use nxrt_engine::reasoning_spans as reasoning;

/// Building blocks for a transport using the same owner-thread paths as nxrt-server.
pub mod serving {
    /// Async model owners, scheduling, sessions and chat. Enable the serving feature.
    #[cfg(feature = "serving")]
    pub use nxrt_serving::{
        self as runtime, Chat, ChatCompletionRequest, ChatMessage, ChatMessageContent,
        ChatResponse, ChatStream, Generation, Runtime, RuntimeBuilder, RuntimeConfig,
        RuntimeHealth, RuntimeHealthSnapshot,
    };

    pub use nxrt_engine::multimodal::MultimodalInput;
    #[cfg(feature = "native-backend")]
    pub use nxrt_engine::multimodal::windowed_image::PreparedWindowedChatImage;
    pub use nxrt_engine::{
        BatchOccupancy, BatchReceiver, BatchingCapability, CommittedTokenBatch,
        ContinuousBatchAdmission, ContinuousBatchEvent, ContinuousBatchHandle,
        ContinuousBatchManager, GenerationControl, GenerationMedia, ServingCallbacks,
        ServingRequest, TokenBatchPermit, TokenBatchSink, ToolCallPolicy,
    };
}

/// Advanced lower-level crate access for embedders needing direct control over
/// internal engine, ORT, KV, metadata, preprocessing, or scheduler APIs.
pub mod advanced {
    pub use nxrt_engine as engine;
    pub use nxrt_kv as kv;
    pub use nxrt_metadata as metadata;
    pub use nxrt_ort as ort;
    pub use nxrt_preprocess as preprocess;
    pub use nxrt_scheduler as scheduler;
}

pub use nxrt_engine::{
    BackendConfig, CategoricalSampler, Constraint, ConstraintProcessor, DecoderAdmissionPolicy,
    DryConfig, Engine, EngineConfig, EngineDecodeBackend, FinishReason, GenerateConstraint,
    GenerateOptions, GeneratePrompt, GenerateRequest, GenerateResult, GenerateToken,
    GenerateTokenCallback, GenerationBudgetCap, GrammarActivation, GrammarTrigger, GreedySampler,
    LogitProcessor, MirostatConfig, MirostatVersion, NativeDecodeDevice, ProcessorChain,
    ProcessorChainBuilder, ProcessorContext, ProcessorSignal, Sampler, SamplingOverrides,
    SessionForkError, SessionForkParticipant, SessionForkParticipantKind, SessionForkPlan,
    SessionId, SessionPosition, SpeculativeAcceptContext, SpeculativeProposal, SpeculativeProposer,
    SpeculativeProposerContext, StopSequence, TokenId, XtcConfig, validate_json_prefix,
};

#[cfg(test)]
mod facade_tests {
    #[test]
    fn facade_reexports_reasoning_and_engine_config() {
        let markers = crate::reasoning::ReasoningMarkers::from_chat_template("<think>...</think>")
            .expect("facade must re-export reasoning span markers");
        assert_eq!(markers.start, "<think>");
        assert_eq!(markers.end, "</think>");
        let _config = crate::EngineConfig::default();
    }
}
