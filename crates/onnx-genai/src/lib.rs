//! # onnx-genai
//!
//! A Rust inference runtime for generative AI models built on ONNX Runtime.
//!
//! Reference implementation of the ONNX inference metadata standard
//! ([onnx/onnx#8184](https://github.com/onnx/onnx/issues/8184)).

pub use onnx_genai_engine::reasoning_spans as reasoning;

/// Advanced lower-level crate access for embedders needing direct control over
/// internal engine, ORT, KV, metadata, preprocessing, or scheduler APIs.
pub mod advanced {
    pub use onnx_genai_engine as engine;
    pub use onnx_genai_kv as kv;
    pub use onnx_genai_metadata as metadata;
    pub use onnx_genai_ort as ort;
    pub use onnx_genai_preprocess as preprocess;
    pub use onnx_genai_scheduler as scheduler;
}

pub use onnx_genai_engine::{
    BackendConfig, CategoricalSampler, Constraint, ConstraintProcessor, DecoderAdmissionPolicy,
    DryConfig, Engine, EngineConfig, FinishReason, GenerateConstraint, GenerateOptions,
    GeneratePrompt, GenerateRequest, GenerateResult, GenerateToken, GenerateTokenCallback,
    GenerationBudgetCap, GrammarActivation, GrammarTrigger, GreedySampler, LogitProcessor,
    MirostatConfig, MirostatVersion, ProcessorChain, ProcessorChainBuilder, ProcessorContext,
    ProcessorSignal, Sampler, SamplingOverrides, SessionForkError, SessionForkParticipant,
    SessionForkParticipantKind, SessionForkPlan, SessionId, SessionPosition,
    SpeculativeAcceptContext, SpeculativeProposal, SpeculativeProposer, SpeculativeProposerContext,
    StopSequence, TokenId, XtcConfig, validate_json_prefix,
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
