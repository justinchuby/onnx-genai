//! The one registry for optional, versioned semantic extensions.
//!
//! Core schema conformance is deliberately not represented here. A reader that
//! accepts a schema version owns its SSA, state, shape, and output invariants;
//! those cannot be switched on with a package flag. This registry is only for
//! independently implemented semantic modules whose exact identity and version
//! a package declares through a typed extension surface.

use crate::version::{
    CANONICAL_SPECULATION_SCHEMA_VERSION, COMPRESSED_STATE_SCHEMA_VERSION, DFLASH_SCHEMA_VERSION,
    INITIAL_SCHEMA_VERSION, PUBLICATION_MODE_SCHEMA_VERSION, SchemaVersion,
    TOKEN_CONTEXT_SCHEMA_VERSION, TOOL_PROTOCOL_SCHEMA_VERSION,
};

/// One immutable identifier/version pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ExtensionId {
    pub identity: &'static str,
    pub version: &'static str,
}

impl ExtensionId {
    pub const fn new(identity: &'static str, version: &'static str) -> Self {
        Self { identity, version }
    }

    pub fn wire_name(self) -> String {
        format!("{}@{}", self.identity, self.version)
    }

    pub fn matches_wire_name(self, value: &str) -> bool {
        value
            .strip_suffix(self.version)
            .is_some_and(|identity| identity.strip_suffix('@') == Some(self.identity))
    }
}

/// The only legal fallback for an extension requirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackClass {
    /// A package that declares the extension cannot run without this exact pair.
    SemanticRequired,
    /// Runtime policy may decline this path and preserve semantics generically.
    ///
    /// No package extension may use this class. It is included so generated
    /// guidance can state the boundary explicitly.
    OptimizationOptional,
}

impl FallbackClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SemanticRequired => "semantic-required (fail closed)",
            Self::OptimizationOptional => "optimization-optional (generic/isolated fallback)",
        }
    }
}

/// Current implementation coverage for the registry row, not a package claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupportStatus {
    /// The named consumer implements the exact pair.
    Implemented,
    /// The declaration is valid but the consumer admits only a documented subset.
    Partial,
    /// The schema recognizes the pair but the current consumer refuses it.
    KnownButUnavailable,
}

impl SupportStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Implemented => "implemented",
            Self::Partial => "partial; see admission consumer",
            Self::KnownButUnavailable => "known, but unavailable (fail closed)",
        }
    }
}

/// Typed metadata surface that declares an extension requirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtensionSurface {
    ToolProtocol,
    ComponentContract,
    ComponentAdapter,
    PackageAdapter,
    AdapterLoader,
    Speculative,
    StateCheckpoint,
}

impl ExtensionSurface {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ToolProtocol => "tool protocol",
            Self::ComponentContract => "component contract",
            Self::ComponentAdapter => "component adapter ABI",
            Self::PackageAdapter => "package adapter service",
            Self::AdapterLoader => "adapter artifact loader",
            Self::Speculative => "speculative execution contract",
            Self::StateCheckpoint => "state checkpoint adapter",
        }
    }
}

/// A built-in optional semantic extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtensionDescriptor {
    pub id: ExtensionId,
    pub surface: ExtensionSurface,
    pub schema_floor: SchemaVersion,
    pub declaration: &'static str,
    pub normative_reference: &'static str,
    pub admission_consumer: &'static str,
    pub fallback: FallbackClass,
    pub status: SupportStatus,
}

/// Runtime support offered by the consumer that owns one extension surface.
///
/// Registry membership and consumer support are separate facts. An exact pair
/// may be standardized but unavailable in this build, or implemented only for
/// a narrower backend/profile than the package requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtensionConsumerSupport {
    Supported {
        scope: &'static str,
    },
    Unsupported {
        scope: &'static str,
        reason: &'static str,
        guidance: &'static str,
    },
}

/// Proof that one exact registry pair is supported by its declared consumer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmittedExtension {
    pub descriptor: &'static ExtensionDescriptor,
    pub consumer: &'static str,
    pub scope: &'static str,
}

/// Exact-pair extension admission failure.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExtensionAdmissionError {
    #[error(
        "{path} requires extension '{identity}@{version}' on the {surface} surface, but identity \
         '{identity}' is not registered there. Registered exact pairs for this surface: \
         {supported}. {guidance}"
    )]
    UnknownIdentity {
        path: String,
        identity: String,
        version: String,
        surface: &'static str,
        supported: String,
        guidance: &'static str,
    },
    #[error(
        "{path} requires extension '{identity}@{version}' on the {surface} surface, but that \
         version is not registered. Registered versions for '{identity}': {supported_versions}. \
         {guidance}"
    )]
    UnknownVersion {
        path: String,
        identity: String,
        version: String,
        surface: &'static str,
        supported_versions: String,
        guidance: &'static str,
    },
    #[error(
        "{path} requires extension '{identity}@{version}' on the {surface} surface, but the exact \
         pair is registered for {registered_surface}. Declare it only at \
         '{registered_declaration}', or use a registered {surface} pair. {guidance}"
    )]
    WrongSurface {
        path: String,
        identity: String,
        version: String,
        surface: &'static str,
        registered_surface: &'static str,
        registered_declaration: &'static str,
        guidance: &'static str,
    },
    #[error(
        "{path} requires known extension '{identity}@{version}', but its authoritative registry \
         status is '{status}' at consumer '{consumer}' (scope: {scope}). Refusing before \
         artifact/session/state allocation. {guidance}"
    )]
    RegistryUnavailable {
        path: String,
        identity: String,
        version: String,
        status: &'static str,
        consumer: &'static str,
        scope: &'static str,
        guidance: &'static str,
    },
    #[error(
        "{path} requires extension '{identity}@{version}', but consumer '{consumer}' does not \
         support the requested backend/profile (scope: {scope}): {reason}. Refusing before \
         artifact/session/state allocation. {guidance}"
    )]
    ConsumerUnavailable {
        path: String,
        identity: String,
        version: String,
        consumer: &'static str,
        scope: &'static str,
        reason: &'static str,
        guidance: &'static str,
    },
}

const V1: SchemaVersion = INITIAL_SCHEMA_VERSION;

pub const TAGGED_JSON_V1: ExtensionId = ExtensionId::new("tagged-json", "v1");
pub const TAGGED_FUNCTION_XML_V1: ExtensionId = ExtensionId::new("tagged-function-xml", "v1");
pub const CHANNEL_XML_V1: ExtensionId = ExtensionId::new("channel-xml", "v1");
pub const FUNCTION_KEY_JSON_V1: ExtensionId = ExtensionId::new("function-key-json", "v1");
pub const ATEM_XML_V1: ExtensionId = ExtensionId::new("atem-xml", "v1");
pub const TOKEN_CONTEXT_V1: ExtensionId = ExtensionId::new("onnx-genai.token-context", "1");
pub const AUXILIARY_COMPUTE_V1: ExtensionId =
    ExtensionId::new("onnx-genai.auxiliary-compute", "1.0");
pub const SPECULATIVE_V1: ExtensionId = ExtensionId::new("onnx-genai.speculative", "1");
pub const DFLASH_FLAT_BLOCK_V1: ExtensionId = ExtensionId::new("onnx-genai.dflash-flat-block", "1");
pub const DFLASH_FLAT_BLOCK_V2: ExtensionId = ExtensionId::new("onnx-genai.dflash-flat-block", "2");
pub const GRAMMAR_GUIDANCE_V1: ExtensionId = ExtensionId::new("onnx-genai.grammar-guidance", "1");
pub const TELEMETRY_V1: ExtensionId = ExtensionId::new("onnx-genai.telemetry", "1");
pub const PARAMETER_OVERLAY_V1: ExtensionId = ExtensionId::new("onnx-genai.parameter-overlay", "1");
pub const IMAGE_PREPROCESS_V1: ExtensionId = ExtensionId::new("onnx-genai.image-preprocess", "1");
pub const IMAGE_PREPROCESS_V2: ExtensionId = ExtensionId::new("onnx-genai.image-preprocess", "2");
/// Ordered encoded images with explicit int64 byte boundaries and local outputs.
pub const IMAGE_PREPROCESS_V3: ExtensionId = ExtensionId::new("onnx-genai.image-preprocess", "3");

/// Whether program output names belong to the workflow or the invoked component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreprocessingOutputScope {
    WorkflowValue,
    ComponentPort,
}
impl PreprocessingOutputScope {
    pub fn for_adapter(abi: &str, version: &str) -> Result<Self, String> {
        match (abi, version) {
            (
                "onnx-genai.image-preprocess"
                | "onnx-genai.audio-preprocess"
                | "onnx-genai.video-preprocess",
                "1",
            ) => Ok(Self::WorkflowValue),
            ("onnx-genai.image-preprocess" | "onnx-genai.audio-preprocess", "2")
            | ("onnx-genai.image-preprocess", "3") => Ok(Self::ComponentPort),
            _ => Err(format!(
                "preprocessing adapter '{abi}@{version}' has no supported output-name scope; select a registered adapter version"
            )),
        }
    }
    pub fn output_name<'a>(self, port: &'a str, workflow_value: &'a str) -> &'a str {
        match self {
            Self::WorkflowValue => workflow_value,
            Self::ComponentPort => port,
        }
    }
}
pub const VIDEO_PREPROCESS_V1: ExtensionId = ExtensionId::new("onnx-genai.video-preprocess", "1");
pub const AUDIO_PREPROCESS_V1: ExtensionId = ExtensionId::new("onnx-genai.audio-preprocess", "1");
pub const AUDIO_PREPROCESS_V2: ExtensionId = ExtensionId::new("onnx-genai.audio-preprocess", "2");
pub const TEXT_ASSEMBLY_V1: ExtensionId = ExtensionId::new("onnx-genai.text-assembly", "1");
pub const STREAMING_AUDIO_V1: ExtensionId = ExtensionId::new("onnx-genai.streaming-audio", "1");
pub const ADAPTERS_V1: ExtensionId = ExtensionId::new("onnx-genai.adapters", "1");
pub const ADAPTERS_JSON_V1: ExtensionId = ExtensionId::new("onnx-genai.adapters.json", "1");
pub const ORT_LORA_ADAPTER_V1: ExtensionId = ExtensionId::new("onnxruntime.lora-adapter", "1");
pub const ADAPTERS_GGUF_V1: ExtensionId = ExtensionId::new("onnx-genai.adapters.gguf", "1");
pub const ADAPTERS_HF_PEFT_V1: ExtensionId = ExtensionId::new("onnx-genai.adapters.hf-peft", "1");
pub const ADAPTERS_SAFETENSORS_V1: ExtensionId =
    ExtensionId::new("onnx-genai.adapters.safetensors", "1");
pub const KV_CHECKPOINT_V1: ExtensionId = ExtensionId::new("onnx-genai.kv-checkpoint", "1");

/// Every built-in optional semantic extension, declared once.
///
/// Entries describe existing typed extension surfaces and current consumers.
/// They are neither a catalogue of core schema semantics nor a hardware/backend
/// feature list.
pub const BUILTIN_EXTENSIONS: &[ExtensionDescriptor] = &[
    ExtensionDescriptor {
        id: AUXILIARY_COMPUTE_V1,
        surface: ExtensionSurface::ComponentContract,
        schema_floor: PUBLICATION_MODE_SCHEMA_VERSION,
        declaration: "pipeline.workflow.components.<name>.contract + parameters.purpose + optional state_history: empty on state_initialization",
        normative_reference: "§15: logical decoder execution observation",
        admission_consumer: "onnx_genai_metadata::execution_semantics::auxiliary_compute_contract",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: TAGGED_JSON_V1,
        surface: ExtensionSurface::ToolProtocol,
        schema_floor: TOOL_PROTOCOL_SCHEMA_VERSION,
        declaration: "package.tool_protocol",
        normative_reference: "§4.3a, §15",
        admission_consumer: "onnx_genai_metadata::tool_protocol::resolve",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: TAGGED_FUNCTION_XML_V1,
        surface: ExtensionSurface::ToolProtocol,
        schema_floor: TOOL_PROTOCOL_SCHEMA_VERSION,
        declaration: "package.tool_protocol",
        normative_reference: "§4.3a, §15",
        admission_consumer: "onnx_genai_metadata::tool_protocol::resolve",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: FUNCTION_KEY_JSON_V1,
        surface: ExtensionSurface::ToolProtocol,
        schema_floor: TOOL_PROTOCOL_SCHEMA_VERSION,
        declaration: "package.tool_protocol",
        normative_reference: "docs/genai/INFERENCE_METADATA_DECISIONS.md#function-name-as-key-json-function-key-jsonv1",
        admission_consumer: "onnx_genai_metadata::tool_protocol::resolve",
        fallback: FallbackClass::SemanticRequired,
        // Template/history, request bounds and staged parser share this contract.
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: CHANNEL_XML_V1,
        surface: ExtensionSurface::ToolProtocol,
        schema_floor: TOOL_PROTOCOL_SCHEMA_VERSION,
        declaration: "package.tool_protocol",
        normative_reference: "docs/genai/INFERENCE_METADATA_DECISIONS.md#channel-xmlv1",
        admission_consumer: "onnx_genai_metadata::tool_protocol::channel_xml::ChannelXmlCursor",
        fallback: FallbackClass::SemanticRequired,
        // Engine constraints/publication and chat transports consume the same
        // seeded canonical cursor. Realtime separately admits its output contract.
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: ATEM_XML_V1,
        surface: ExtensionSurface::ToolProtocol,
        schema_floor: TOOL_PROTOCOL_SCHEMA_VERSION,
        declaration: "package.tool_protocol",
        normative_reference: "§4.3a, §15",
        admission_consumer: "onnx_genai_metadata::tool_protocol::resolve",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: TOKEN_CONTEXT_V1,
        surface: ExtensionSurface::ComponentContract,
        schema_floor: TOKEN_CONTEXT_SCHEMA_VERSION,
        declaration: "pipeline.workflow.components.<name>.contract",
        normative_reference: "§12, §15",
        admission_consumer: "onnx_genai_metadata::validate_token_context_component",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: SPECULATIVE_V1,
        surface: ExtensionSurface::Speculative,
        schema_floor: CANONICAL_SPECULATION_SCHEMA_VERSION,
        declaration: "speculative.identity + speculative.version",
        normative_reference: "§13",
        admission_consumer: "onnx_genai_engine::WorkflowExecutionAdmission",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Partial,
    },
    ExtensionDescriptor {
        id: DFLASH_FLAT_BLOCK_V1,
        surface: ExtensionSurface::Speculative,
        schema_floor: DFLASH_SCHEMA_VERSION,
        declaration: "speculative.proposal_execution { kind: dflash_flat_block, version }",
        normative_reference: "§13",
        admission_consumer: "onnx_genai_engine::WorkflowExecutionAdmission",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Partial,
    },
    ExtensionDescriptor {
        id: DFLASH_FLAT_BLOCK_V2,
        surface: ExtensionSurface::Speculative,
        schema_floor: DFLASH_SCHEMA_VERSION,
        declaration: "speculative.proposal_execution { kind: dflash_flat_block, version }",
        normative_reference: "§13",
        admission_consumer: "onnx_genai_engine::WorkflowExecutionAdmission",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::KnownButUnavailable,
    },
    ExtensionDescriptor {
        id: GRAMMAR_GUIDANCE_V1,
        surface: ExtensionSurface::ComponentAdapter,
        schema_floor: V1,
        declaration: "pipeline.workflow.components.<name>.implementation { kind: adapter }",
        normative_reference: "§7",
        admission_consumer: "onnx_genai_engine::pipeline::workflow",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: TELEMETRY_V1,
        surface: ExtensionSurface::ComponentAdapter,
        schema_floor: V1,
        declaration: "pipeline.workflow.components.<name>.implementation { kind: adapter }",
        normative_reference: "§7",
        admission_consumer: "onnx_genai_engine::pipeline::workflow",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: PARAMETER_OVERLAY_V1,
        surface: ExtensionSurface::ComponentAdapter,
        schema_floor: V1,
        declaration: "pipeline.workflow.components.<name>.implementation { kind: adapter }",
        normative_reference: "§7, §9",
        admission_consumer: "onnx_genai_engine::pipeline::workflow",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: IMAGE_PREPROCESS_V1,
        surface: ExtensionSurface::ComponentAdapter,
        schema_floor: V1,
        declaration: "pipeline.workflow.components.<name>.implementation { kind: adapter }",
        normative_reference: "§10, §15",
        admission_consumer: "onnx_genai_engine::pipeline::workflow",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: IMAGE_PREPROCESS_V2,
        surface: ExtensionSurface::ComponentAdapter,
        schema_floor: crate::version::MULTIMODAL_RERANKING_SCHEMA_VERSION,
        declaration: "pipeline.workflow.components.<name>.implementation { kind: adapter }",
        normative_reference: "§10.5, §15",
        admission_consumer: "onnx_genai_engine::pipeline::workflow",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: IMAGE_PREPROCESS_V3,
        surface: ExtensionSurface::ComponentAdapter,
        schema_floor: crate::version::MULTIMODAL_RERANKING_SCHEMA_VERSION,
        declaration: "pipeline.workflow.components.<name>.implementation { kind: adapter }; encoded:uint8[bytes], offsets:int64[images+1]",
        normative_reference: "§10.5, §15",
        admission_consumer: "onnx_genai_engine::pipeline::workflow",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: VIDEO_PREPROCESS_V1,
        surface: ExtensionSurface::ComponentAdapter,
        schema_floor: V1,
        declaration: "pipeline.workflow.components.<name>.implementation { kind: adapter }",
        normative_reference: "§10, §15",
        admission_consumer: "onnx_genai_engine::pipeline::workflow",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: AUDIO_PREPROCESS_V1,
        surface: ExtensionSurface::ComponentAdapter,
        schema_floor: V1,
        declaration: "pipeline.workflow.components.<name>.implementation { kind: adapter }",
        normative_reference: "§10, §15",
        admission_consumer: "onnx_genai_engine::pipeline::workflow",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: AUDIO_PREPROCESS_V2,
        surface: ExtensionSurface::ComponentAdapter,
        schema_floor: V1,
        declaration: "pipeline.workflow.components.<name>.implementation { kind: adapter }",
        normative_reference: "§10.8, §15",
        admission_consumer: "onnx_genai_engine::pipeline::workflow",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: TEXT_ASSEMBLY_V1,
        surface: ExtensionSurface::ComponentAdapter,
        schema_floor: V1,
        declaration: "pipeline.workflow.components.<name>.implementation { kind: adapter }",
        normative_reference: "§7",
        admission_consumer: "onnx_genai_engine::pipeline::workflow",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: STREAMING_AUDIO_V1,
        surface: ExtensionSurface::ComponentAdapter,
        schema_floor: crate::version::REALTIME_SCHEMA_VERSION,
        declaration: "pipeline.workflow.components.<name>.implementation { kind: adapter }",
        normative_reference: "docs/genai/MOBIUS_WORKFLOW_PRODUCER.md#streaming-audio; tensor state and explicit scalar parameters",
        admission_consumer: "onnx_genai_engine::pipeline::workflow::streaming_audio",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: ADAPTERS_V1,
        surface: ExtensionSurface::PackageAdapter,
        schema_floor: V1,
        declaration: "adapters.application_capability",
        normative_reference: "§9",
        admission_consumer: "onnx_genai_metadata::validate_adapter_service",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: ADAPTERS_JSON_V1,
        surface: ExtensionSurface::AdapterLoader,
        schema_floor: V1,
        declaration: "adapters.artifacts.<name>.weights[].loader_capability",
        normative_reference: "§9",
        admission_consumer: "onnx_genai_metadata::validate_adapter_service",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: ORT_LORA_ADAPTER_V1,
        surface: ExtensionSurface::AdapterLoader,
        schema_floor: V1,
        declaration: "adapters.artifacts.<name>.weights[].loader_capability",
        normative_reference: "§9",
        admission_consumer: "onnx_genai_metadata::validate_adapter_service",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: ADAPTERS_GGUF_V1,
        surface: ExtensionSurface::AdapterLoader,
        schema_floor: crate::version::GGUF_ADAPTER_SCHEMA_VERSION,
        declaration: "adapters.artifacts.<name>.weights[].loader_capability",
        normative_reference: "§9",
        admission_consumer: "onnx_genai_metadata::validate_adapter_service",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: ADAPTERS_HF_PEFT_V1,
        surface: ExtensionSurface::AdapterLoader,
        schema_floor: V1,
        declaration: "adapters.artifacts.<name>.weights[].loader_capability",
        normative_reference: "§9",
        admission_consumer: "onnx_genai_metadata::validate_adapter_service",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: ADAPTERS_SAFETENSORS_V1,
        surface: ExtensionSurface::AdapterLoader,
        schema_floor: V1,
        declaration: "adapters.artifacts.<name>.weights[].loader_capability",
        normative_reference: "§9",
        admission_consumer: "onnx_genai_metadata::validate_adapter_service",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::Implemented,
    },
    ExtensionDescriptor {
        id: KV_CHECKPOINT_V1,
        surface: ExtensionSurface::StateCheckpoint,
        schema_floor: V1,
        declaration: "pipeline.workflow.serving.state_service.groups.<name>.checkpoint",
        normative_reference: "§12.6",
        admission_consumer: "onnx_genai_metadata::validation::validate_checkpoint_extension",
        fallback: FallbackClass::SemanticRequired,
        status: SupportStatus::KnownButUnavailable,
    },
];

/// The schema-version obligations a conforming reader owns without negotiation.
pub const CORE_CONFORMANCE: &[(SchemaVersion, &str)] = &[
    (
        V1,
        "typed workflow SSA/dataflow, tensor shape as the sole rank authority, typed state, effects, and validation invariants",
    ),
    (
        crate::version::BATCHING_SCHEMA_VERSION,
        "batch layouts, padding/ownership levels, and video preprocessing syntax",
    ),
    (
        crate::version::TOKEN_AUTHORITY_SCHEMA_VERSION,
        "package-owned numeric token authority and explicit EOS policy",
    ),
    (
        TOOL_PROTOCOL_SCHEMA_VERSION,
        "the typed tool-protocol declaration surface (the selected protocol remains an extension)",
    ),
    (
        TOKEN_CONTEXT_SCHEMA_VERSION,
        "the typed token-context declaration surface (the module remains an extension)",
    ),
    (
        crate::version::OUTPUT_PROTOCOL_SCHEMA_VERSION,
        "output families, stream identities, and typed revision operations",
    ),
    (
        CANONICAL_SPECULATION_SCHEMA_VERSION,
        "the typed canonical speculative declaration surface (the selected proposer remains an extension)",
    ),
    (
        PUBLICATION_MODE_SCHEMA_VERSION,
        "the workflow declares `commit_only` or `provisional_revisions`, and the runtime reconciles revisions transactionally with one typed `commit` or `abort_to_baseline` outcome",
    ),
    (
        COMPRESSED_STATE_SCHEMA_VERSION,
        "typed compressed-attention record/carry groups with explicit cadence, format, roles, batch geometry, and fail-closed validation",
    ),
    (
        crate::version::PREFERRED_ENDING_SCHEMA_VERSION,
        "preferred `eot_token_id` is a member of the package EOS set, with explicit ending-role inheritance and authoritative request EOS overrides",
    ),
    (
        crate::version::DECISION_SCHEMA_VERSION,
        "Non-generative decision profiles: explicit prompting, tokenizer inputs, calibrated probability heads and answer policies; no architecture inference.",
    ),
    (
        crate::version::DECISION_INPUT_SCHEMA_VERSION,
        "Decision request policies declare defaults, payloads, supported question kinds, option/score bounds, ordering and legend semantics explicitly.",
    ),
    (
        crate::version::MULTIMODAL_RERANKING_SCHEMA_VERSION,
        "Reranking v2 profiles declare ordered query/document encoded-image inputs; reusable image preprocessing v2 names component-local output ports.",
    ),
    (
        crate::version::REALTIME_SCHEMA_VERSION,
        "Realtime v1 profiles declare session-owned bounded audio/text quanta, native rates, frame bounds, control operations and actual per-quantum usage.",
    ),
    (
        crate::version::MULTIMODAL_DECISION_SCHEMA_VERSION,
        "Decision v2 profiles declare ordered encoded-image inputs and authoritative text/media token usage; decision v1 remains text-only.",
    ),
    (
        crate::version::DECISION_AUDIO_SCHEMA_VERSION,
        "Decision v3 profiles declare typed mixed state-media inputs and an explicit spoken-question audio endpoint with authoritative per-variant usage.",
    ),
    (
        crate::version::AUDIO_FEATURE_INPUT_SCHEMA_VERSION,
        "Externally executed audio programs bind explicitly named float32 feature media inputs; analysis semantics and clip bounds come from the selected program output.",
    ),
    (
        crate::version::GRAPH_WEIGHTS_SCHEMA_VERSION,
        "Each ONNX graph can declare immutable GGUF/SafeTensors containers with explicit tensor-key mappings; geometry and executable semantics stay in the graph.",
    ),
    (
        crate::version::INFILL_CONTEXT_SCHEMA_VERSION,
        "Explicit infill control roles, ordering and additional terminators are package facts; native /infill renders authored ordered file context even for an empty list, with no filesystem lookup or guessed separators.",
    ),
    (
        crate::version::GGUF_ADAPTER_SCHEMA_VERSION,
        "GGUF LoRA sources declare exact source/target bindings, factor storage and explicit alpha/rank composition; the loader is a semantic-required extension and unsupported adapter variants fail closed.",
    ),
    (
        crate::version::GGUF_FACTOR_STORAGE_SCHEMA_VERSION,
        "Per-binding GGUF A/B storage is explicit, including mixed Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q2_K/Q3_K/Q4_K/Q5_K/Q6_K and scalar factors; original decoded geometry, exact encodings, finite F32 normalization and source integrity remain authoritative.",
    ),
    (
        crate::version::SIGNED_ADAPTER_ALPHA_SCHEMA_VERSION,
        "Ordinary adapter alpha/rank preserves finite nonzero source signs in artifact, binding, target and slice policies; negative alpha requires explicit v1.21, while GGUF zero/missing source alpha requires explicit Baked unity and nonfinite values remain invalid.",
    ),
    (
        SchemaVersion::new(1, 22),
        concat!(
            "Adapter targets distinguish explicit mappings from unresolved ordinary-linear discovery intent. Source identity and stored factor axes are explicit, request selections invent no workflow SSA inputs, and only a separately resolved execution catalogue may apply adapters; missing topology, ambiguity and unsupported composites fail closed. ",
            "Prepared visual decoder inputs declare the image_features PortRole explicitly; tensor geometry and dtype remain runtime facts, while opaque carried state cannot be inferred from port names or treated as image features.",
        ),
    ),
    (
        crate::version::TOKENIZER_ARTIFACT_FORMAT_SCHEMA_VERSION,
        "Tokenizer artifact formats explicitly select standalone Hugging Face JSON, GGUF embedded Hugging Face JSON, or GGUF vocabulary without filename inference; omitted format retains standalone JSON semantics, and container formats require v1.23 with unknown formats and selector fields rejected.",
    ),
    (
        crate::version::MTP_CONDITIONING_STATE_SCHEMA_VERSION,
        "Accepted-prefix MTP recurrence owning target_hidden_input declares exactly one conditioning.state owner and target_hidden_on_cold_or_reset initialization; cold/reset uses the matching-position target seed and aligned steps use actual carried output, while KV-only state cannot imply conditioning ownership. Typed validation and model/pipeline loaders enforce the v1.24 feature floor.",
    ),
    (
        crate::version::DECISION_SET_SCHEMA_VERSION,
        "Decision v4 decision.set declares joint or packed question sets, independently tokenized recipe pieces, typed spans/roles, attention scopes, actual output-label groups and atomic results; generic workflow storage_policy private_host requires supported synchronous governed Host execution. Existing decision v1-v3 contracts retain their semantics.",
    ),
    (
        SchemaVersion::new(1, 26),
        "Named workflows share one canonical component and adapter registry, select their actual interfaces explicitly, and retain independent mutable execution state. Prepared Graph components require admitted graph and original weight capabilities rather than fabricated ONNX files; ordinary file packages retain actual artifacts.",
    ),
    (
        crate::version::WORLD_MODEL_WORKFLOW_SCHEMA_VERSION,
        "World-model, video+audio, and robotics policy workflows declare generic runtime input roles (num_frames, fps, enable_audio, action_input, action_domain_id, action_chunk_size, condition_frame_indices, video_media), observable present_as guards on video_media/action_input, required pixel value_range on video outputs, and the action output role without hardcoding model families.",
    ),
];

/// Look up a built-in extension by its exact declared identity and version.
pub fn find(identity: &str, version: &str) -> Option<&'static ExtensionDescriptor> {
    BUILTIN_EXTENSIONS
        .iter()
        .find(|descriptor| descriptor.id.identity == identity && descriptor.id.version == version)
}

/// Admit one exact extension pair through the authoritative registry and the
/// consumer that implements its declared surface.
///
/// This is the shared distinction between syntax, registry knowledge, and
/// runtime support. Callers must never interpret [`find`] success as execution
/// support.
pub fn admit_exact(
    surface: ExtensionSurface,
    identity: &str,
    version: &str,
    path: impl Into<String>,
    support: ExtensionConsumerSupport,
    guidance: &'static str,
) -> Result<AdmittedExtension, Box<ExtensionAdmissionError>> {
    let path = path.into();
    let exact = find(identity, version);
    let descriptor = match exact {
        Some(descriptor) if descriptor.surface == surface => descriptor,
        Some(descriptor) => {
            return Err(Box::new(ExtensionAdmissionError::WrongSurface {
                path,
                identity: identity.to_string(),
                version: version.to_string(),
                surface: surface.as_str(),
                registered_surface: descriptor.surface.as_str(),
                registered_declaration: descriptor.declaration,
                guidance,
            }));
        }
        None => {
            let versions = BUILTIN_EXTENSIONS
                .iter()
                .filter(|descriptor| {
                    descriptor.surface == surface && descriptor.id.identity == identity
                })
                .map(|descriptor| descriptor.id.version)
                .collect::<Vec<_>>();
            if !versions.is_empty() {
                return Err(Box::new(ExtensionAdmissionError::UnknownVersion {
                    path,
                    identity: identity.to_string(),
                    version: version.to_string(),
                    surface: surface.as_str(),
                    supported_versions: versions.join(", "),
                    guidance,
                }));
            }
            let supported = BUILTIN_EXTENSIONS
                .iter()
                .filter(|descriptor| descriptor.surface == surface)
                .map(|descriptor| descriptor.id.wire_name())
                .collect::<Vec<_>>();
            return Err(Box::new(ExtensionAdmissionError::UnknownIdentity {
                path,
                identity: identity.to_string(),
                version: version.to_string(),
                surface: surface.as_str(),
                supported: if supported.is_empty() {
                    "none".to_string()
                } else {
                    supported.join(", ")
                },
                guidance,
            }));
        }
    };

    let scope = match support {
        ExtensionConsumerSupport::Supported { scope }
        | ExtensionConsumerSupport::Unsupported { scope, .. } => scope,
    };
    let consumer = descriptor.admission_consumer;
    if descriptor.status == SupportStatus::KnownButUnavailable {
        return Err(Box::new(ExtensionAdmissionError::RegistryUnavailable {
            path,
            identity: identity.to_string(),
            version: version.to_string(),
            status: descriptor.status.as_str(),
            consumer,
            scope,
            guidance,
        }));
    }
    if let ExtensionConsumerSupport::Unsupported {
        reason, guidance, ..
    } = support
    {
        return Err(Box::new(ExtensionAdmissionError::ConsumerUnavailable {
            path,
            identity: identity.to_string(),
            version: version.to_string(),
            consumer,
            scope,
            reason,
            guidance,
        }));
    }
    Ok(AdmittedExtension {
        descriptor,
        consumer,
        scope,
    })
}

/// Render the committed, discoverable extension registry.
pub fn extension_registry_markdown() -> String {
    use std::fmt::Write;

    let mut document = String::from(
        "# Metadata extension registry\n\n\
This generated document is the complete built-in registry for **optional, \
versioned semantic modules**. Its source is \
`onnx_genai_metadata::extensions::BUILTIN_EXTENSIONS`; do not edit this file \
by hand. The normative rules live in \
[`INFERENCE_METADATA_DECISIONS.md`](INFERENCE_METADATA_DECISIONS.md).\n\n\
## Core conformance is not a capability\n\n\
A reader that accepts a schema version must implement that version's typed \
SSA/dataflow, shape/rank, state, output, transaction, and validation rules. \
Those obligations are not package flags and are never advertised or negotiated \
as extensions.\n\n\
| Schema floor | Reader obligations added at that floor |\n\
| --- | --- |\n",
    );
    for (version, obligations) in CORE_CONFORMANCE {
        writeln!(document, "| `{version}` | {obligations} |")
            .expect("writing to String cannot fail");
    }

    document.push_str(
        "\n## Optional semantic extensions\n\n\
Packages declare an extension only through its typed declaration location. The \
reader selects the exact identity/version at the named admission consumer; \
otherwise it rejects before execution. `partial` and `unavailable` rows are \
not fallback permission.\n\n\
| Identity | Surface | Schema floor | Declaration location | Normative reference | Admission consumer | Fallback | Current status |\n\
| --- | --- | --- | --- | --- | --- | --- | --- |\n",
    );
    for descriptor in BUILTIN_EXTENSIONS {
        writeln!(
            document,
            "| `{}@{}` | {} | `{}` | `{}` | {} | `{}` | {} | {} |",
            descriptor.id.identity,
            descriptor.id.version,
            descriptor.surface.as_str(),
            descriptor.schema_floor,
            descriptor.declaration,
            descriptor.normative_reference,
            descriptor.admission_consumer,
            descriptor.fallback.as_str(),
            descriptor.status.as_str(),
        )
        .expect("writing to String cannot fail");
    }

    document.push_str(
        "\n## Open extension surfaces\n\n\
The registry lists built-ins only. A producer may use a namespaced external \
identity at a typed surface (`component.contract`, `implementation.adapter`, \
`package.tool_protocol`, constraint dialect, profile kind, or checkpoint \
adapter), with an exact version. A runtime that has no matching implementation \
must fail closed; parsing a string is not admission.\n\n\
## Runtime optimizations and policies\n\n\
Continuous batching, graph capture, scheduling, placement, storage tiering, \
allocation budgets, and kernel selection are runtime decisions, not package \
extension identifiers. Typed component/state contracts determine whether an \
optimization preserves semantics; if it does not run, the runtime uses a \
generic or isolated path where one is semantically valid. They therefore have \
the `optimization-optional` fallback class and do not appear in the table \
above.\n\n\
## Author and reader guidance\n\n\
Authors: use a core schema field for standard semantics, a typed exact \
identity/version for an optional module, and no metadata field for deployment \
policy. Readers: gate the schema version first, resolve each required semantic \
extension exactly at its declared consumer, and reject unknown or ambiguous \
pairs before mutation. Do not infer behavior from model, vendor, backend, \
filename, tensor name, or optimization availability.\n",
    );
    document
}

/// Render the registry as its committed byte representation: UTF-8 with LF
/// line endings and exactly one final newline.
pub fn extension_registry_markdown_bytes() -> Vec<u8> {
    let document = extension_registry_markdown();
    assert!(
        !document.as_bytes().contains(&b'\r'),
        "extension registry renderer must emit LF, never CR or CRLF"
    );
    assert!(
        document.ends_with('\n') && !document.ends_with("\n\n"),
        "extension registry renderer must emit exactly one final LF"
    );
    document.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_are_exact_semantic_requirements() {
        assert!(BUILTIN_EXTENSIONS.iter().all(|descriptor| {
            descriptor.fallback == FallbackClass::SemanticRequired
                && !descriptor.id.identity.is_empty()
                && !descriptor.id.version.is_empty()
                && descriptor.schema_floor <= crate::version::SUPPORTED_SCHEMA_VERSION
        }));
    }

    #[test]
    fn generated_registry_has_no_core_capability_entries() {
        let registry = extension_registry_markdown();
        for core in [
            "workflow_ssa",
            "typed_emit",
            "continuous_batching",
            "streaming_emit",
        ] {
            assert!(
                !registry.contains(&format!("`{core}@")),
                "{core} is core or runtime policy, not an extension"
            );
        }
    }
}
