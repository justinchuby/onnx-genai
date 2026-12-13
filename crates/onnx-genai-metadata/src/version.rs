//! Schema version normalization and the gate that runs before typed parsing.
//!
//! Four spellings of the first schema version are in the wild — absent, `v1`,
//! `1`, and `1.0` — because nothing ever forced a canonical one. They all mean
//! the same document, so a reader normalizes rather than compares strings.
//!
//! The gate matters more than the normalization. Every structure in this schema
//! denies unknown fields, so a reader that met a newer document would report the
//! first field it did not recognize: `unknown field 'batch_capacity'`, which
//! sends a reader looking for a typo in a document that is perfectly correct and
//! merely newer. Reading the version *before* handing the bytes to `serde` turns
//! that into the true statement — this document is newer than this runtime —
//! which is the difference between an upgrade and a bug hunt.

use std::fmt;
use std::path::PathBuf;

/// A `<major>.<minor>` inference-metadata schema version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SchemaVersion {
    pub major: u32,
    pub minor: u32,
}

impl SchemaVersion {
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }
}

impl fmt::Display for SchemaVersion {
    /// The canonical spelling: `v<major>.<minor>`, which is what a document that
    /// needs a version this build knows about should write.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "v{}.{}", self.major, self.minor)
    }
}

/// Public identity of a versioned document family.
///
/// This is intentionally independent of models, vendors, and execution
/// providers so callers can handle an unsupported document before selecting
/// any runtime backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaFamily {
    InferenceMetadata,
}

impl fmt::Display for SchemaFamily {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InferenceMetadata => formatter.write_str("inference-metadata"),
        }
    }
}

/// Inclusive version interval understood by this build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupportedSchemaVersions {
    pub minimum: SchemaVersion,
    pub maximum: SchemaVersion,
}

/// Payload-free context identifying where an unsupported document came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchemaDocumentContext {
    InMemory,
    File(PathBuf),
}

/// Stable typed refusal for a well-formed document from an unsupported schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedSchemaVersion {
    pub family: SchemaFamily,
    pub observed: SchemaVersion,
    pub supported: SupportedSchemaVersions,
    pub document: SchemaDocumentContext,
}

impl fmt::Display for UnsupportedSchemaVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.observed.major != self.supported.maximum.major {
            write!(
                formatter,
                "{} document from {} declares unsupported schema version {}, and this build reads \
                 major version {} ({} through {}). A major version is a different contract, not \
                 a longer one. The document is not malformed: use a runtime that declares {}.x \
                 support",
                self.family,
                self.document,
                self.observed,
                self.supported.maximum.major,
                self.supported.minimum,
                self.supported.maximum,
                self.observed.major
            )
        } else {
            write!(
                formatter,
                "{} document from {} declares unsupported schema version {}, and this build reads \
                 up to {}. The document is not malformed: upgrade the runtime, or re-emit the \
                 package within {} through {} without newer fields",
                self.family,
                self.document,
                self.observed,
                self.supported.maximum,
                self.supported.minimum,
                self.supported.maximum
            )
        }
    }
}

impl std::error::Error for UnsupportedSchemaVersion {}

impl UnsupportedSchemaVersion {
    pub fn with_document(mut self, document: SchemaDocumentContext) -> Self {
        self.document = document;
        self
    }

    fn inference_metadata(observed: SchemaVersion) -> Self {
        Self {
            family: SchemaFamily::InferenceMetadata,
            observed,
            supported: SUPPORTED_SCHEMA_VERSIONS,
            document: SchemaDocumentContext::InMemory,
        }
    }
}

impl fmt::Display for SchemaDocumentContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InMemory => formatter.write_str("an in-memory source"),
            Self::File(path) => write!(formatter, "file '{}'", path.display()),
        }
    }
}

/// Version-gate error before typed document parsing.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SchemaVersionError {
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Unsupported(UnsupportedSchemaVersion),
}

/// The version an absent, `v1`, `1`, or `1.0` document means.
pub const INITIAL_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 0);

/// The newest version this build can read.
pub const SUPPORTED_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 27);

/// Every inference-metadata schema version this build reads.
pub const SUPPORTED_SCHEMA_VERSIONS: SupportedSchemaVersions = SupportedSchemaVersions {
    minimum: INITIAL_SCHEMA_VERSION,
    maximum: SUPPORTED_SCHEMA_VERSION,
};

/// The version that first carried encoder batching, padding, ownership levels,
/// and the video preprocessing program.
pub const BATCHING_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 1);

/// The version that introduced top-level numeric token authority.
pub const TOKEN_AUTHORITY_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 2);

/// The version that introduced the exact package tool-call protocol declaration.
pub const TOOL_PROTOCOL_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 3);

/// The version that introduced the graph-internal token-context contract.
pub const TOKEN_CONTEXT_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 4);

/// The version that made workflow-native, versioned speculative contracts the
/// only portable speculative authority.
pub const CANONICAL_SPECULATION_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 6);
/// The version that introduced the generalized DFlash flat-block contract.
pub const DFLASH_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 6);

/// The version that introduced output publication families and typed revision
/// envelopes.
pub const OUTPUT_PROTOCOL_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 5);

/// The version that made transaction-scoped publication visibility explicit.
pub const PUBLICATION_MODE_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 7);

/// The version that introduced typed compressed-attention record/carry groups.
pub const COMPRESSED_STATE_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 8);

/// The version that introduced a preferred ending role within the EOS set.
pub const PREFERRED_ENDING_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 9);

/// The version that introduced model-authored non-generative decision profiles.
pub const DECISION_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 10);

/// The version that introduced explicit decision request policies.
pub const DECISION_INPUT_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 11);

/// The version that introduced ordered multimodal reranking input contracts.
pub const MULTIMODAL_RERANKING_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 12);

/// The version that introduced session-scoped realtime quantum contracts.
pub const REALTIME_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 13);

/// The version that introduced explicit decision image inputs and usage outputs.
pub const MULTIMODAL_DECISION_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 14);

/// The version introducing typed mixed decision media and spoken questions.
pub const DECISION_AUDIO_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 15);

/// The version introducing external named audio feature input programs.
pub const AUDIO_FEATURE_INPUT_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 16);

/// The version introducing graph-scoped keyed weight container declarations.
pub const GRAPH_WEIGHTS_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 17);

/// The version introducing explicit per-factor GGUF storage, including Q8_0.
pub const GGUF_FACTOR_STORAGE_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 20);
/// Signed nonzero adapter alpha retains its sign in ordinary alpha/rank scaling.
pub const SIGNED_ADAPTER_ALPHA_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 21);
/// Explicit semantic role for prepared visual decoder inputs.
pub const IMAGE_FEATURE_PORT_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 22);

/// Runtime target discovery with explicit source identity/storage contracts.
pub const AUTOMATIC_ADAPTER_TARGETS_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 22);

/// The version introducing explicitly bound GGUF LoRA adapters.
pub const GGUF_ADAPTER_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 19);

/// The version introducing explicit FIM control and extra-context serialization.
pub const INFILL_CONTEXT_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 18);

/// Explicit tokenizer container representations.
pub const TOKENIZER_ARTIFACT_FORMAT_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 23);
/// Authored joint/packed decision-head recipes and typed set ports.
pub const DECISION_SET_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 25);

/// Explicit cold/reset ownership for a recurrent MTP target-conditioning port.
pub const MTP_CONDITIONING_STATE_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 24);

/// Generic world-model, video+audio, and robotics action workflow roles.
pub const WORLD_MODEL_WORKFLOW_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 27);

/// A serialized feature whose presence is bounded by one schema version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaFeature {
    MtpConditioningState,
    WorldModelWorkflows,
    TokenizerArtifactFormats,
    OutputProtocols,
    PublicationMode,
    CompressedStateGroups,
    PreferredEnding,
    DecisionProfiles,
    DecisionInputPolicies,
    MultimodalReranking,
    RealtimeSessions,
    MultimodalDecisions,
    DecisionAudio,
    DecisionSets,
    PrivateHostWorkflows,
    NamedWorkflows,
    PreparedGraphs,
    BoundedReplacementState,
    AudioFeatureInputs,
    GraphWeights,
    InfillContext,
    GgufAdapter,
    GgufFactorStorage,
    SignedAdapterAlpha,
    AutomaticAdapterTargets,
    ImageFeaturePorts,
}

impl SchemaFeature {
    pub const fn minimum_version(self) -> SchemaVersion {
        match self {
            Self::MtpConditioningState => MTP_CONDITIONING_STATE_SCHEMA_VERSION,
            Self::WorldModelWorkflows => WORLD_MODEL_WORKFLOW_SCHEMA_VERSION,
            Self::TokenizerArtifactFormats => TOKENIZER_ARTIFACT_FORMAT_SCHEMA_VERSION,
            Self::OutputProtocols => OUTPUT_PROTOCOL_SCHEMA_VERSION,
            Self::PublicationMode => PUBLICATION_MODE_SCHEMA_VERSION,
            Self::CompressedStateGroups => COMPRESSED_STATE_SCHEMA_VERSION,
            Self::PreferredEnding => PREFERRED_ENDING_SCHEMA_VERSION,
            Self::DecisionProfiles => DECISION_SCHEMA_VERSION,
            Self::DecisionInputPolicies => DECISION_INPUT_SCHEMA_VERSION,
            Self::MultimodalReranking => MULTIMODAL_RERANKING_SCHEMA_VERSION,
            Self::RealtimeSessions => REALTIME_SCHEMA_VERSION,
            Self::MultimodalDecisions => MULTIMODAL_DECISION_SCHEMA_VERSION,
            Self::DecisionAudio => DECISION_AUDIO_SCHEMA_VERSION,
            Self::DecisionSets => DECISION_SET_SCHEMA_VERSION,
            Self::PrivateHostWorkflows => SchemaVersion::new(1, 25),
            Self::NamedWorkflows => SchemaVersion::new(1, 26),
            Self::PreparedGraphs => SchemaVersion::new(1, 26),
            Self::BoundedReplacementState => SchemaVersion::new(1, 26),
            Self::AudioFeatureInputs => AUDIO_FEATURE_INPUT_SCHEMA_VERSION,
            Self::GraphWeights => GRAPH_WEIGHTS_SCHEMA_VERSION,
            Self::InfillContext => INFILL_CONTEXT_SCHEMA_VERSION,
            Self::GgufAdapter => GGUF_ADAPTER_SCHEMA_VERSION,
            Self::GgufFactorStorage => GGUF_FACTOR_STORAGE_SCHEMA_VERSION,
            Self::SignedAdapterAlpha => SIGNED_ADAPTER_ALPHA_SCHEMA_VERSION,
            Self::AutomaticAdapterTargets => AUTOMATIC_ADAPTER_TARGETS_SCHEMA_VERSION,
            Self::ImageFeaturePorts => IMAGE_FEATURE_PORT_SCHEMA_VERSION,
        }
    }

    const fn description(self) -> &'static str {
        match self {
            Self::MtpConditioningState => {
                "explicit MTP recurrent conditioning cold/reset seed ownership"
            }
            Self::WorldModelWorkflows => {
                "generic video, joint-audio, and robotics action workflow input/output roles"
            }
            Self::TokenizerArtifactFormats => "explicit tokenizer asset container formats",
            Self::OutputProtocols => {
                "workflow output families, logical streams, and typed revision operations"
            }
            Self::PublicationMode => {
                "workflow transaction publication mode and typed commit/abort reconciliation"
            }
            Self::DecisionInputPolicies => "explicit decision request policies",
            Self::MultimodalReranking => "ordered multimodal reranking inputs",
            Self::RealtimeSessions => "session-scoped realtime audio/text quanta",
            Self::MultimodalDecisions => "ordered decision image inputs and authoritative usage",
            Self::DecisionAudio => "typed mixed decision media and spoken instructions",
            Self::DecisionSets => "typed joint/packed decision sets and head bindings",
            Self::PrivateHostWorkflows => "explicit private synchronous Host workflow storage",
            Self::NamedWorkflows => "named programs with one shared component registry",
            Self::PreparedGraphs => "admitted in-memory component graph sources",
            Self::BoundedReplacementState => "bounded-shape whole replacement state",
            Self::InfillContext => "explicit FIM control tokens and caller-supplied file context",
            Self::GgufAdapter => "explicit GGUF LoRA adapter factor bindings",
            Self::GgufFactorStorage => "per-binding GGUF scalar and packed factor storage",
            Self::SignedAdapterAlpha => "signed nonzero ordinary adapter alpha/rank scaling",
            Self::AutomaticAdapterTargets => {
                "runtime ordinary-linear adapter target discovery with explicit source identity and storage"
            }
            Self::ImageFeaturePorts => "explicit image_features semantic decoder port roles",
            Self::GraphWeights => "graph-scoped GGUF and SafeTensors initializer bindings",
            Self::AudioFeatureInputs => {
                "externally executed audio programs bound to feature media inputs"
            }
            Self::DecisionProfiles => "model-authored non-generative decision profiles",
            Self::PreferredEnding => "preferred end-of-turn token role within the package EOS set",
            Self::CompressedStateGroups => {
                "typed compressed-attention record/carry groups, roles, cadence, and formats"
            }
        }
    }

    const fn declaration(self) -> &'static str {
        match self {
            Self::MtpConditioningState => {
                "Declare the one conditioning state and target_hidden_on_cold_or_reset initialization event in schema v1.24 or newer"
            }
            Self::WorldModelWorkflows => {
                "Declare world-model runtime input roles (num_frames, fps, enable_audio, action_input, action_domain_id, action_chunk_size, condition_frame_indices, video_media) and action output role in schema v1.27 or newer"
            }
            Self::TokenizerArtifactFormats => {
                "Declare each canonical tokenizer artifact location and format in schema v1.23 or newer"
            }
            Self::AutomaticAdapterTargets => {
                "Declare adapters.targets.kind: discover with component, source_identity and source_storage; select an executor that resolves and applies the catalogue"
            }
            Self::ImageFeaturePorts => {
                "Declare image_features as an explicit component port role in schema v1.22 or newer"
            }
            Self::OutputProtocols => {
                "Declare exactly one of `{ kind: materialized }`, `{ kind: events }`, or \
                 `{ kind: revisions, version: \"1\" }`"
            }
            Self::PublicationMode => {
                "Declare `publication_mode: commit_only` or \
                 `publication_mode: provisional_revisions`"
            }
            Self::DecisionProfiles => "Declare decision prompting and answer policies explicitly",
            Self::GgufAdapter => {
                "Declare exact GGUF adapter source prefixes and ONNX target bindings"
            }
            Self::SignedAdapterAlpha => {
                "Declare the signed nonzero alpha explicitly and retain its original source sign"
            }
            Self::GgufFactorStorage => {
                "Declare both factor_storage.a and factor_storage.b and the canonical GGUF loader capability"
            }
            Self::InfillContext => {
                "Declare package.infill control tokens and extra-context template explicitly"
            }
            Self::GraphWeights => {
                "Declare each graph artifact and its keyed weight paths, formats and explicit renames"
            }
            Self::AudioFeatureInputs => {
                "Declare the audio program output with the same name as its feature media input"
            }
            Self::MultimodalDecisions => {
                "Declare decision v2 image endpoints and prompt_tokens output explicitly"
            }
            Self::DecisionInputPolicies => "Declare decision.input_policy explicitly",
            Self::BoundedReplacementState => {
                "Declare a bounded state recurrence and whole replacement; prefix rewind requires an exact snapshot or accepted-token replay"
            }
            Self::PreparedGraphs => {
                "Use actual Graph component declarations only with an admitted prepared product; a file package must retain real ONNX artifact paths"
            }
            Self::NamedWorkflows => {
                "Declare additional_workflows without local components and select them explicitly from decision.workflow"
            }
            Self::PrivateHostWorkflows => {
                "Declare pipeline.workflow.storage_policy: private_host and use a synchronous governed Host executor"
            }
            Self::DecisionSets => {
                "Declare decision v4 set recipe, attention, labels and actual head outputs explicitly"
            }
            Self::DecisionAudio => {
                "Declare decision v3 media kinds/endpoints and spoken-instruction audio explicitly"
            }
            Self::RealtimeSessions => {
                "Declare realtime session inputs, rates and output bindings explicitly"
            }
            Self::MultimodalReranking => {
                "Declare reranking query_images/document_images endpoints explicitly"
            }
            Self::PreferredEnding => "Declare eot_token_id as a member of eos_token_id",
            Self::CompressedStateGroups => {
                "Declare compressed records and fixed carries as complete paired \
                 `compressed_attention` groups"
            }
        }
    }
}

/// Numeric validation is separate: only finite negative values invoke the
/// new semantic floor; zero/nonfinite values retain their own field errors.
pub(crate) fn gate_signed_adapter_alpha(
    version: SchemaVersion,
    alpha: f64,
    path: &str,
) -> Result<(), String> {
    if alpha.is_finite() && alpha < 0.0 {
        gate_feature_use(version, SchemaFeature::SignedAdapterAlpha, path)
    } else {
        Ok(())
    }
}

/// Enforce a feature use against the document's authored schema version.
///
/// Parser tree checks and typed validation/admission call this same gate so a
/// field cannot be accepted merely by entering through a different API.
pub fn gate_feature_use(
    version: SchemaVersion,
    feature: SchemaFeature,
    path: &str,
) -> Result<(), String> {
    let required = feature.minimum_version();
    if version >= required {
        return Ok(());
    }
    match feature {
        SchemaFeature::MtpConditioningState => Err(format!(
            "{path} declares recurrent target-conditioning cold/reset ownership and requires minimum schema version {required}; declare schema_version '{required}' or newer with its explicit initialization event, or omit the conditioning policy and retain KV-only proposal semantics"
        )),
        SchemaFeature::WorldModelWorkflows => Err(format!(
            "{path} uses world-model video/audio/action workflow roles and requires minimum schema version {required}; declare schema_version '{required}' or newer, or omit the v1.27 world-model roles"
        )),
        SchemaFeature::TokenizerArtifactFormats => Err(format!(
            "{path} requires minimum schema version {required}; declare schema_version '{required}' and its explicit tokenizer source format, or omit the format field for a standalone JSON tokenizer"
        )),
        SchemaFeature::ImageFeaturePorts => Err(format!(
            "{path} uses image_features, which requires minimum schema version {required}; declare schema_version '{required}' or newer and the explicit visual feature port role, or remove the role instead of retaining an older header"
        )),
        SchemaFeature::OutputProtocols => Err(format!(
            "{path} is not legal in authored schema version {version}; {} require minimum schema \
             version {required}. Remove the v1.5-only declaration to retain legacy output \
             semantics, or migrate/re-emit the package with `schema_version: \"{required}\"` and \
             explicit output families",
            feature.description()
        )),
        SchemaFeature::PublicationMode => Err(format!(
            "{path} is not legal in authored schema version {version}; \
             `pipeline.workflow.publication_mode` begins and is required in schema version \
             {required}. Remove `pipeline.workflow.publication_mode` to keep a pre-{required} \
             document, or upgrade `schema_version` to \"{required}\" and author a valid mode \
             (`commit_only` or `provisional_revisions`)"
        )),
        SchemaFeature::AutomaticAdapterTargets => Err(format!(
            "{path} declares runtime target discovery/request selection and requires minimum schema version {required}; re-emit with schema_version '{required}' and explicit source identity/storage contracts, or retain explicit targets and workflow selection ports"
        )),
        SchemaFeature::SignedAdapterAlpha => Err(format!(
            "{path} uses negative adapter alpha and requires minimum schema version {required}; re-emit with schema_version '{required}' and retain the signed source alpha instead of rewriting saved factors"
        )),
        SchemaFeature::GgufFactorStorage => Err(format!(
            "{path} requires minimum schema version {required}; re-emit with schema_version '{required}', explicit A/B factor_storage and onnx-genai.adapters.gguf@1, or omit the storage override"
        )),
        SchemaFeature::GgufAdapter => Err(format!(
            "{path} requires minimum schema version {required}; re-emit the package with schema_version '{required}' and explicit GGUF LoRA target bindings, or choose a supported adapter format"
        )),
        SchemaFeature::InfillContext => Err(format!(
            "{path} requires minimum schema version {required}; re-emit with schema_version '{required}' and an explicit FIM declaration, or omit package.infill"
        )),
        SchemaFeature::GraphWeights => Err(format!(
            "{path} requires minimum schema version {required}; re-emit the package with schema_version '{required}' and explicit graph-scoped weight bindings, or use ordinary ONNX external data"
        )),
        SchemaFeature::AudioFeatureInputs => Err(format!(
            "{path} requires minimum schema version {required}; declare the named external audio feature binding in schema_version '{required}', or use an encoded-input workflow adapter"
        )),
        SchemaFeature::BoundedReplacementState => Err(format!(
            "{path} declares varying whole replacement state and requires minimum schema version {required}; declare schema_version '{required}' and a bounded recurrence, or retain invariant replacement state"
        )),
        SchemaFeature::PreparedGraphs => Err(format!(
            "{path} requires minimum schema version {required}; declare schema_version '{required}' and provide actual admitted prepared graphs, or retain a file-backed component instead of inventing an ONNX path"
        )),
        SchemaFeature::NamedWorkflows => Err(format!(
            "{path} declares named shared-component workflows and requires minimum schema version {required}; declare schema_version '{required}' with explicit additional_workflows and decision.workflow selection, or omit those fields and keep the default workflow"
        )),
        SchemaFeature::PrivateHostWorkflows => Err(format!(
            "{path} requires minimum schema version {required}; declare private Host workflow storage in schema_version '{required}', or keep the ordinary reusable workflow contract"
        )),
        SchemaFeature::DecisionSets => Err(format!(
            "{path} requires minimum schema version {required}; author a decision v4 set recipe with typed spans, explicit attention/label ports and real head-logit output, or keep the independent v1-v3 contract"
        )),
        SchemaFeature::DecisionAudio => Err(format!(
            "{path} requires minimum schema version {required}; declare typed decision v3 media/spoken inputs in schema_version '{required}', or omit the audio contract"
        )),
        SchemaFeature::MultimodalDecisions => Err(format!(
            "{path} requires minimum schema version {required}; declare decision v2 image endpoints and token usage in schema_version '{required}', or use a text-only decision v1 profile"
        )),
        SchemaFeature::RealtimeSessions => Err(format!(
            "{path} requires minimum schema version {required}; author a realtime v1 quantum contract in schema_version '{required}', or remove the realtime profile"
        )),
        SchemaFeature::MultimodalReranking => Err(format!(
            "{path} requires minimum schema version {required}; declare reranking v2 with ordered image endpoints in schema_version '{required}', or use a text-only v1 profile"
        )),
        SchemaFeature::DecisionInputPolicies => Err(format!(
            "{path} requires minimum schema version {required}; author explicit decision.input_policy in schema_version '{required}', or omit it in older decision documents"
        )),
        SchemaFeature::DecisionProfiles => Err(format!(
            "{path} requires minimum schema version {required}; re-emit the package with schema_version '{required}' and an explicit decision workflow, or remove the decision declaration"
        )),
        SchemaFeature::PreferredEnding => Err(format!(
            "{path} is not legal in authored schema version {version}; {} requires minimum schema version {required}. Remove eot_token_id or re-emit the package with schema_version '{required}' and an ending role in its EOS set",
            feature.description()
        )),
        SchemaFeature::CompressedStateGroups => Err(format!(
            "{path} is not legal in authored schema version {version}; {} require minimum schema \
             version {required}. Remove the compressed-attention state declaration to retain \
             legacy state semantics, or migrate/re-emit the package with `schema_version: \
             \"{required}\"` and complete typed record/carry groups",
            feature.description()
        )),
    }
}

/// Bidirectional gate for a field that became mandatory when its feature was
/// introduced and was absent from the older contract.
pub fn gate_feature_field(
    version: SchemaVersion,
    feature: SchemaFeature,
    path: &str,
    authored: bool,
) -> Result<(), String> {
    let required = feature.minimum_version();
    match (version >= required, authored) {
        (false, true) => gate_feature_use(version, feature, path),
        (true, false) => Err(format!(
            "{path} is required in authored schema version {version}; {} begin at schema version \
             {required}. {}.",
            feature.description(),
            feature.declaration()
        )),
        _ => Ok(()),
    }
}

/// Normalize a declared `schema_version` spelling.
///
/// `None` is the initial version: a document written before anyone thought to
/// state one is a `1.0` document, and always was.
pub fn normalize(spelling: Option<&str>) -> Result<SchemaVersion, String> {
    let Some(raw) = spelling else {
        return Ok(INITIAL_SCHEMA_VERSION);
    };
    let trimmed = raw.trim();
    let digits = trimmed.strip_prefix('v').unwrap_or(trimmed);
    let unreadable = || {
        format!(
            "schema_version '{raw}' is not a version this reader can compare. Write it as \
             'v<major>.<minor>' — '{SUPPORTED_SCHEMA_VERSION}' is the newest this build reads — \
             or leave it out to mean '{INITIAL_SCHEMA_VERSION}'"
        )
    };
    if digits.is_empty() {
        return Err(unreadable());
    }
    let (major, minor) = match digits.split_once('.') {
        Some((major, minor)) => (major, minor),
        None => (digits, "0"),
    };
    let major: u32 = major.parse().map_err(|_| unreadable())?;
    let minor: u32 = minor.parse().map_err(|_| unreadable())?;
    Ok(SchemaVersion::new(major, minor))
}

/// Refuse a document this build is too old to read, before `serde` sees it.
pub fn gate(spelling: Option<&str>) -> Result<SchemaVersion, SchemaVersionError> {
    let version = normalize(spelling).map_err(SchemaVersionError::Invalid)?;
    if version.major != SUPPORTED_SCHEMA_VERSION.major {
        return Err(SchemaVersionError::Unsupported(
            UnsupportedSchemaVersion::inference_metadata(version),
        ));
    }
    if version.minor > SUPPORTED_SCHEMA_VERSION.minor {
        return Err(SchemaVersionError::Unsupported(
            UnsupportedSchemaVersion::inference_metadata(version),
        ));
    }
    Ok(version)
}

/// The declared `schema_version` of an untyped document.
///
/// `Ok(None)` means the key is absent, which is the initial version. A key that
/// is present but is not a string — `1.1` written unquoted is a YAML float, and
/// `1` an integer — cannot be compared, and is refused here rather than left to
/// `serde`: the point of reading the version first is that the answer names the
/// version, and "invalid type: floating point `1.1`" does not.
pub fn declared_in(document: &serde_yaml::Value) -> Result<Option<&str>, String> {
    let Some(value) = document.get("schema_version") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    match value.as_str() {
        Some(spelling) => Ok(Some(spelling)),
        None => Err(format!(
            "schema_version must be a quoted string such as '{SUPPORTED_SCHEMA_VERSION}'. This \
             document writes it unquoted, so it reads as a number rather than a version, and \
             '1.10' and '1.1' would be the same document"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_spelling_of_the_first_version_means_the_first_version() {
        for spelling in [None, Some("v1"), Some("1"), Some("1.0"), Some("v1.0")] {
            assert_eq!(
                normalize(spelling).expect("a known spelling normalizes"),
                INITIAL_SCHEMA_VERSION,
                "{spelling:?}"
            );
        }
    }

    #[test]
    fn a_canonical_version_prints_the_way_a_document_should_write_it() {
        assert_eq!(SchemaVersion::new(12, 34).to_string(), "v12.34");
        assert_eq!(INITIAL_SCHEMA_VERSION.to_string(), "v1.0");
    }

    #[test]
    fn surrounding_space_is_not_a_different_version() {
        assert_eq!(
            normalize(Some(" 1.3 ")).expect("space normalizes away"),
            TOOL_PROTOCOL_SCHEMA_VERSION
        );
    }

    #[test]
    fn a_spelling_no_one_can_compare_says_how_to_write_one() {
        let error = normalize(Some("latest")).expect_err("'latest' is not a version");
        assert!(
            error.contains("'v<major>.<minor>'")
                && error.contains(&SUPPORTED_SCHEMA_VERSION.to_string()),
            "{error}"
        );
        assert!(normalize(Some("v1.2.3")).is_err());
        assert!(normalize(Some("1.x")).is_err());
        assert!(normalize(Some("v")).is_err());
        assert!(normalize(Some("")).is_err());
    }

    #[test]
    fn a_version_that_is_not_a_string_cannot_be_a_version() {
        let document: serde_yaml::Value =
            serde_yaml::from_str("schema_version: 1.1\n").expect("a tree");
        let error = declared_in(&document).expect_err("an unquoted version is a number");
        assert!(error.contains("quoted string"), "{error}");

        let absent: serde_yaml::Value = serde_yaml::from_str("model: {}\n").expect("a tree");
        assert_eq!(declared_in(&absent).expect("absence is readable"), None);
    }

    #[test]
    fn a_newer_minor_is_refused_by_number_rather_than_by_field_name() {
        let newer = SchemaVersion::new(
            SUPPORTED_SCHEMA_VERSION.major,
            SUPPORTED_SCHEMA_VERSION.minor + 1,
        );
        let spelling = newer.to_string();
        let error = gate(Some(&spelling)).expect_err("the next minor is newer than this build");
        let error = error.to_string();
        assert!(
            error.contains(&format!("declares unsupported schema version {newer}")),
            "{error}"
        );
        assert!(
            error.contains(&format!("reads up to {SUPPORTED_SCHEMA_VERSION}")),
            "{error}"
        );
    }

    #[test]
    fn a_different_major_is_a_different_contract() {
        let error = gate(Some("2.0")).expect_err("2.0 is a different contract");
        assert!(matches!(
            error,
            SchemaVersionError::Unsupported(UnsupportedSchemaVersion {
                observed: SchemaVersion { major: 2, minor: 0 },
                ..
            })
        ));
    }

    #[test]
    fn an_older_or_equal_minor_passes_the_gate() {
        assert_eq!(gate(None).expect("absent"), INITIAL_SCHEMA_VERSION);
        assert_eq!(gate(Some("v1")).expect("v1"), INITIAL_SCHEMA_VERSION);
        assert_eq!(gate(Some("1.1")).expect("1.1"), BATCHING_SCHEMA_VERSION);
        assert_eq!(
            gate(Some("1.3")).expect("1.3"),
            TOOL_PROTOCOL_SCHEMA_VERSION
        );
        assert_eq!(
            gate(Some("1.4")).expect("1.4"),
            TOKEN_CONTEXT_SCHEMA_VERSION
        );
        assert_eq!(
            gate(Some("1.5")).expect("1.5"),
            OUTPUT_PROTOCOL_SCHEMA_VERSION
        );
        assert_eq!(
            gate(Some("1.6")).expect("1.6"),
            CANONICAL_SPECULATION_SCHEMA_VERSION
        );
        assert_eq!(
            gate(Some("1.7")).expect("1.7"),
            PUBLICATION_MODE_SCHEMA_VERSION
        );
        assert_eq!(
            gate(Some("1.8")).expect("1.8"),
            COMPRESSED_STATE_SCHEMA_VERSION
        );
        assert_eq!(
            gate(Some("1.9")).expect("1.9"),
            PREFERRED_ENDING_SCHEMA_VERSION
        );
        assert_eq!(gate(Some("1.10")).expect("1.10"), DECISION_SCHEMA_VERSION);
        assert_eq!(
            gate(Some("1.11")).expect("1.11"),
            DECISION_INPUT_SCHEMA_VERSION
        );
        assert_eq!(
            gate(Some("1.16")).expect("1.16"),
            AUDIO_FEATURE_INPUT_SCHEMA_VERSION
        );
        assert_eq!(
            gate(Some("1.19")).expect("1.19"),
            GGUF_ADAPTER_SCHEMA_VERSION
        );
        assert_eq!(
            gate(Some("1.20")).expect("1.20"),
            GGUF_FACTOR_STORAGE_SCHEMA_VERSION
        );
        assert_eq!(
            gate(Some("1.21")).expect("1.21"),
            SIGNED_ADAPTER_ALPHA_SCHEMA_VERSION
        );
        assert_eq!(
            gate(Some(&SUPPORTED_SCHEMA_VERSION.to_string())).expect("latest supported minor"),
            SUPPORTED_SCHEMA_VERSION
        );
    }

    #[test]
    fn output_protocol_family_gate_is_bidirectional() {
        let path = "pipeline.workflow.outputs.answer.family";
        gate_feature_field(
            SchemaVersion::new(1, 4),
            SchemaFeature::OutputProtocols,
            path,
            false,
        )
        .expect("legacy output omits the later field");
        let below = gate_feature_field(
            SchemaVersion::new(1, 4),
            SchemaFeature::OutputProtocols,
            path,
            true,
        )
        .expect_err("older schema cannot opt into a later field");
        assert_eq!(
            below,
            "pipeline.workflow.outputs.answer.family is not legal in authored schema version \
             v1.4; workflow output families, logical streams, and typed revision operations \
             require minimum schema version v1.5. Remove the v1.5-only declaration to retain \
             legacy output semantics, or migrate/re-emit the package with `schema_version: \
             \"v1.5\"` and explicit output families"
        );

        let missing = gate_feature_field(
            SchemaVersion::new(1, 5),
            SchemaFeature::OutputProtocols,
            path,
            false,
        )
        .expect_err("the introducing version requires its field");
        assert!(
            missing.contains(path) && missing.contains("required"),
            "{missing}"
        );
        gate_feature_field(
            SchemaVersion::new(1, 5),
            SchemaFeature::OutputProtocols,
            path,
            true,
        )
        .expect("v1.5 accepts its authored field");
    }

    #[test]
    fn publication_mode_gate_is_bidirectional() {
        let path = "pipeline.workflow.publication_mode";
        gate_feature_field(
            SchemaVersion::new(1, 6),
            SchemaFeature::PublicationMode,
            path,
            false,
        )
        .expect("a legacy workflow omits the later field");
        let below = gate_feature_field(
            SchemaVersion::new(1, 6),
            SchemaFeature::PublicationMode,
            path,
            true,
        )
        .expect_err("v1.6 cannot opt into the v1.7 field");
        assert_eq!(
            below,
            "pipeline.workflow.publication_mode is not legal in authored schema version v1.6; \
             `pipeline.workflow.publication_mode` begins and is required in schema version v1.7. \
             Remove `pipeline.workflow.publication_mode` to keep a pre-v1.7 document, or upgrade \
             `schema_version` to \"v1.7\" and author a valid mode (`commit_only` or \
             `provisional_revisions`)"
        );
        let missing = gate_feature_field(
            SchemaVersion::new(1, 7),
            SchemaFeature::PublicationMode,
            path,
            false,
        )
        .expect_err("v1.7 must state its publication mode");
        assert!(
            missing.contains(path) && missing.contains("publication_mode"),
            "{missing}"
        );
    }
}
