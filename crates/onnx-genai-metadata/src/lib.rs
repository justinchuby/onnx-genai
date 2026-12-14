//! ONNX inference metadata parser and types.
//!
//! Implements the spec from <https://github.com/onnx/onnx/issues/8184>

/// The spelling of the base schema version that emitters stamp.
///
/// It stays `v1` because that is what every writer in this repository already
/// stamps and what 19 in-tree documents already say. Readers normalize the
/// spellings in the wild — absent, `v1`, `1`, `1.0` — onto
/// [`INITIAL_SCHEMA_VERSION`], so changing what is emitted would rewrite bytes
/// and semantic identities to say something no reader distinguishes.
///
/// A package that uses a field a later version introduced states that later
/// version instead, and must: see [`version`] and its typed feature-floor
/// constants, including [`COMPRESSED_STATE_SCHEMA_VERSION`].
pub const SCHEMA_VERSION: &str = "v1";

pub mod cache;
mod decoder_abi;
pub mod decoder_workflow;
pub mod execution_semantics;
pub mod extensions;
mod graph_cardinality;
pub mod identity;
pub mod lowering;
pub mod parser;
pub mod realtime;
pub mod schema;
pub mod session_state;
pub mod state_plan;
pub mod task_profiles;
pub mod tool_protocol;
pub mod transcription;
pub mod validation;
pub mod version;

pub use cache::{CacheDependencies, cache_dependencies};
pub use decoder_abi::{decoder_abi, named_state_kv_layout};
pub use graph_cardinality::{
    DecoderEvidence, GraphCardinality, WorkflowClassification, classify_workflow,
    is_single_decoder_workflow, sole_decoder_component,
};
pub use identity::{IDENTITY_SCHEME, semantic_identity, semantic_identity_of_str};
pub use parser::{
    METADATA_FILE_NAMES, MtpProposerSpec, SpeculatorConfigSource, SpeculatorDescriptor,
    SpeculatorProposerKind, SpeculatorProposerStatus, find_metadata_path,
    inspect_legacy_speculator_for_migration, load_metadata, load_metadata_from_dir,
    load_metadata_package, load_metadata_with_identity, load_pipeline_spec, parse_metadata,
    parse_metadata_json, resolve_package_artifact,
};
// Explicit root allowlist of curated schema types (never `pub use schema::*`
// so newly added internal schema items stay scoped under `schema::*`).
pub use schema::{
    AdapterArtifact, AdapterCacheContract, AdapterEvictionPolicy, AdapterFactorStorage,
    AdapterFactorStoragePair, AdapterPlanningContract, AdapterProvenance, AdapterScaleEncoding,
    AdapterSelectionContract, AdapterServiceContract, AdapterSourceParameterIdentity,
    AdapterSourceParameterStorage, AdapterTargetBinding, AdapterTargetRequest,
    AdapterWeightArtifact, AdapterWeightFormat, AdapterWorkflowSelectionPorts, AttentionConfig,
    AudioPreprocessingProgram, AudioTransform, BatchLayout, CandidateTreeTopology,
    ComponentBatchCapacity, ComponentContract, ComponentImplementation, ComponentPorts,
    CompressedRecordFormat, CompressionRatio, CompressionRecurrence, DFlashBlockLayout,
    DFlashConditioning, DFlashOutputProjection, DFlashOutputs, DFlashProjectionLayout,
    DFlashSharedWeights, DFlashStateCommit, DFlashStructure, DecisionAttentionDirection,
    DecisionBooleanCriteria, DecisionBooleanOrder, DecisionChoices, DecisionConfidence,
    DecisionInputPolicy, DecisionInstructions, DecisionKind, DecisionLegend, DecisionOption,
    DecisionOrder, DecisionPieceText, DecisionScore, DecisionSetExecution, DecisionSetMediaOrder,
    DecisionSetSpec, DecisionSpanCodes, DecisionVariants, DecoderAbi, DecoderStateGroup,
    DecoderStateInitializer, DecoderStateInitializerOrigin, DecoderStatePort, DeviceKind,
    EffectContract, EffectRetryClass, EncodedMediaKind, EquivalenceClass, GenerationContract,
    GenerationDefaults, GenerationOverride, GenerationOverrideConstraint, HardwareRequirements,
    InferenceMetadata, InfillOrder, KeyedWeightFileSpec, KeyedWeightFormat, KvCacheLayout,
    KvNamedLayout, KvOwnership, KvStrideDim, LiteralValue, LoopStatePair, LoraTargetDescriptor,
    LoraTargetManifest, LoraTargetSlice, MediaContainer, MediaDelivery, MediaEncoding,
    MediaOutputContract, ModelCapabilities, MtpConditioningInitialization, MtpHiddenLayout,
    MtpHiddenStateLayout, MtpKernelStateLifetime, MtpProposalState, MtpWeightSource, OutputStage,
    OwnershipLevel, PACK_OFFSETS_CONTENT, PACK_OWNER_CONTENT, PackageFacts, PackedSpokenPolicy,
    PipelineSpec, PixelValueRange, PoolingKind, PortRole, PositionProgram, PreprocessingSpec,
    ProfileRequirement, QuantizationIntent, RealtimeInputs, RealtimeMode, RealtimeSelections,
    RealtimeSpec, RealtimeTextFraming, RuntimeConfigurable, RuntimeInputRole, ScalarValue,
    SemanticInputRole, SequenceInputKind, SequenceLengthScalarBroadcast, SessionContinuation,
    SessionLeaseContract, SessionMutationPolicy, ShapeRecurrence, SpeculativeAcceptedPath,
    SpeculativeContract, SpeculativeProposalExecution, SpeculativeRecurrenceBinding,
    SpeculativeValueRef, SpeculativeVerification, SpeculativeVocabulary, SpeculatorConfig,
    StateAliasing, StateGroupCapabilities, StateGroupProperties, StateKind, StateManagement,
    StatePortAccess, StatePortAlias, StatePortRole, StateReleaseBoundary, StateReuse, StateUpdate,
    StaticCacheIoSpec, TargetVerification, TaskProfile, TensorContract, TensorDimension,
    TokenEmbeddingSource, TokenFacts, TokenizerArtifactFormat, TokenizerFacts,
    ToolProtocolDeclaration, VisionOutputBinding, VisionPreprocessingProgram, VisionSizeSpec,
    VisionTransform, WorkflowBranchOutput, WorkflowCarry, WorkflowComponent, WorkflowEmitMode,
    WorkflowInput, WorkflowInputSource, WorkflowLoopCarry, WorkflowLoopCarrySource,
    WorkflowLoopIteration, WorkflowLoopTermination, WorkflowManifest, WorkflowNode, WorkflowOutput,
    WorkflowOutputFamily, WorkflowOutputRole, WorkflowPublicationMode, WorkflowSpec,
    WorkflowStateCell, WorkflowStateClass, WorkflowStateScope, WorkflowStep, WorkflowStoragePolicy,
    WorkflowView,
};
pub use session_state::{
    SessionStateCarrier, SessionStateFacts, classify_session_state, session_group_aliases,
};
pub use tool_protocol::{
    MAX_TOOL_CALL_ID_BYTES, MAX_TOOL_CALLS, MAX_TOOL_NAME_BYTES, MAX_TOOL_PAYLOAD_BYTES, ToolCall,
    ToolCallFragment, ToolCallStream, ToolContentParts, ToolParseOutcome, ToolProtocol,
    ToolProtocolError, resolve as resolve_tool_protocol,
};
pub use validation::{
    PipelineValidationError, validate, validate_metadata, validate_pipeline_spec,
};
pub use version::{
    AUDIO_FEATURE_INPUT_SCHEMA_VERSION, AUTOMATIC_ADAPTER_TARGETS_SCHEMA_VERSION,
    BATCHING_SCHEMA_VERSION, CANONICAL_SPECULATION_SCHEMA_VERSION, COMPRESSED_STATE_SCHEMA_VERSION,
    DECISION_AUDIO_SCHEMA_VERSION, DECISION_INPUT_SCHEMA_VERSION, DECISION_SCHEMA_VERSION,
    DFLASH_SCHEMA_VERSION, GGUF_ADAPTER_SCHEMA_VERSION, GGUF_FACTOR_STORAGE_SCHEMA_VERSION,
    GRAPH_WEIGHTS_SCHEMA_VERSION, INFILL_CONTEXT_SCHEMA_VERSION, INITIAL_SCHEMA_VERSION,
    MULTIMODAL_DECISION_SCHEMA_VERSION, MULTIMODAL_RERANKING_SCHEMA_VERSION,
    OUTPUT_PROTOCOL_SCHEMA_VERSION, PUBLICATION_MODE_SCHEMA_VERSION,
    SIGNED_ADAPTER_ALPHA_SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS,
    SchemaDocumentContext, SchemaFamily, SchemaVersion, SchemaVersionError,
    SupportedSchemaVersions, TOKEN_AUTHORITY_SCHEMA_VERSION, TOOL_PROTOCOL_SCHEMA_VERSION,
    UnsupportedSchemaVersion, WORLD_MODEL_WORKFLOW_SCHEMA_VERSION,
};

/// Generates the inference-metadata JSON Schema with deterministic object-key ordering.
pub fn inference_metadata_schema_json() -> Result<String, serde_json::Error> {
    let schema = schemars::generate::SchemaSettings::draft2020_12()
        .into_generator()
        .into_root_schema_for::<InferenceMetadata>();
    let mut value = serde_json::to_value(schema)?;
    sort_json_object_keys(&mut value);
    serde_json::to_string_pretty(&value)
}

fn sort_json_object_keys(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(object) => {
            for value in object.values_mut() {
                sort_json_object_keys(value);
            }
            object.sort_keys();
        }
        serde_json::Value::Array(array) => {
            for value in array {
                sort_json_object_keys(value);
            }
        }
        _ => {}
    }
}

/// Error type for metadata operations.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum MetadataError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Parse error: {0}")]
    Parse(String),
    #[error(transparent)]
    UnsupportedSchema(UnsupportedSchemaVersion),
}

impl MetadataError {
    fn with_document_path(self, path: &std::path::Path) -> Self {
        match self {
            Self::UnsupportedSchema(error) => Self::UnsupportedSchema(
                error.with_document(SchemaDocumentContext::File(path.to_path_buf())),
            ),
            other => other,
        }
    }
}

pub mod decision;
mod decision_policy;
