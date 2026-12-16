//! Package-level facts, task profiles, sharding, and speculative contracts.
//!
//! These sections carry the portable facts a caller needs to interpret a
//! request correctly. They never carry deployment policy: budgets, placement,
//! execution providers, transfers, cache identity, and trust remain runtime and
//! distribution concerns.

use super::*;
use std::collections::BTreeSet;

/// Reverse-DNS extension identifier regex pattern matching `is_valid_extension_id`.
pub(super) const EXTENSION_ID_PATTERN: &str = r"^[a-z][a-z0-9_-]*(\.[a-z][a-z0-9_-]*)+$";

/// Deserialize a reverse-DNS extension map while rejecting duplicate keys so a
/// later `ignorable` entry can never silently overwrite an earlier `required` entry.
pub(super) fn deserialize_extension_map<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, MetadataExtension>, D::Error>
where
    D: Deserializer<'de>,
{
    struct ExtensionMapVisitor;

    impl<'de> serde::de::Visitor<'de> for ExtensionMapVisitor {
        type Value = BTreeMap<String, MetadataExtension>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a map of unique reverse-DNS extension identifiers")
        }

        fn visit_map<A>(self, mut access: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut map = BTreeMap::new();
            while let Some((key, value)) = access.next_entry::<String, MetadataExtension>()? {
                if map.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate extension identifier '{key}'; declare each reverse-DNS \
                         extension at most once"
                    )));
                }
                map.insert(key, value);
            }
            Ok(map)
        }
    }

    deserializer.deserialize_map(ExtensionMapVisitor)
}

/// Whether a reader that does not implement an extension must fail closed or skip it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExtensionRequirement {
    /// A reader that does not implement this exact `(id, version)` pair must refuse the package.
    Required,
    /// A reader that does not implement this exact `(id, version)` pair must skip it safely.
    Ignorable,
}

/// One reverse-DNS, versioned, requirement-explicit metadata extension.
///
/// Extensions allow domain profiles, experimental techniques, and accelerator
/// hints to evolve independently of core `v1` without bumping a linear minor
/// version or relaxing `deny_unknown_fields` on core structs.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetadataExtension {
    /// Exact version of this extension's own contract (e.g. `"1"`, `"1.0"`).
    #[schemars(length(min = 1), regex(pattern = r".*\S.*"))]
    pub version: String,
    /// Explicit admission rule (`required` or `ignorable`), always serialized
    /// so every package document remains self-contained.
    pub requirement: ExtensionRequirement,
    /// Extension-owned structured payload validated by the extension's consumer.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub config: BTreeMap<String, serde_json::Value>,
}

/// Exact package facts required to interpret request data correctly.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PackageFacts {
    /// Exact tokenizer and vocabulary facts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<TokenizerFacts>,

    /// Explicit fill-in-the-middle control roles and extra-context serialization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infill: Option<InfillSpec>,

    /// Constraint/grammar dialects this package's parser can interpret.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraint_languages: Vec<ConstraintLanguageFacts>,

    /// Exact, versioned tool-call protocol used to render caller-owned tools
    /// and parse model-produced envelopes.  Absence means this package does
    /// not support tool calls; it is intentionally not a boolean capability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_protocol: Option<ToolProtocolDeclaration>,
}

/// Model-authored fill-in-the-middle wire facts; filenames are caller-owned labels.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InfillSpec {
    #[schemars(length(min = 1))]
    pub prefix_token: String,
    #[schemars(length(min = 1))]
    pub middle_token: String,
    #[schemars(length(min = 1))]
    pub suffix_token: String,
    #[serde(default)]
    pub order: InfillOrder,
    /// Additional exact tokenizer spellings terminating FIM generation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub additional_stop_tokens: Vec<String>,
    /// Bounded Jinja template over input_extra (ordered filename/text objects).
    /// Native `/infill` prepends its result before the FIM control envelope, including
    /// for an empty list. Other FIM entrypoints apply only the control roles.
    /// No filesystem lookup.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub extra_context_template: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InfillOrder {
    #[default]
    Psm,
    Spm,
}

/// A portable tool-call protocol identity.  Implementations select only this
/// exact pair and never infer a protocol from a model name or emitted text.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ToolProtocolDeclaration {
    /// Stable protocol identity, independent of model family or runtime.
    #[schemars(length(min = 1))]
    pub identity: String,
    /// Exact protocol version, including its envelope and streaming semantics.
    #[schemars(length(min = 1))]
    pub version: String,
}

/// Tokenizer facts and package-relative artifacts.
///
/// A request carries text, tokens, grammars, and JSON Schemas. Interpreting any
/// of them requires the vocabulary contract the package was built against.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TokenizerFacts {
    /// Tokenizer algorithm identifier, e.g. `bpe`, `unigram`, `wordpiece`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub algorithm: Option<String>,

    /// Number of entries in the vocabulary, including added tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub vocab_size: Option<usize>,

    /// Whether the tokenizer operates on raw bytes rather than Unicode scalars.
    #[serde(default)]
    pub byte_level: bool,

    /// Package-relative tokenizer artifacts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(min = 1))]
    pub artifacts: Vec<TokenizerArtifact>,

    /// Numeric model and control-token facts for this tokenizer vocabulary.
    ///
    /// Token strings, added-token mappings, and chat templates remain in the
    /// tokenizer assets. Request EOS inputs may override these defaults, but
    /// workflow literals and termination components do not own another copy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub special_tokens: Option<TokenFacts>,
}

/// One package-relative tokenizer artifact.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TokenizerArtifact {
    /// Package-relative path of the artifact or containing GGUF file.
    #[schemars(length(min = 1))]
    pub location: String,

    /// Explicit representation; a filename never selects a tokenizer parser.
    #[serde(default)]
    pub format: TokenizerArtifactFormat,
}

/// Representation of a package tokenizer asset.
///
/// Container representations require an explicit format. Raw GGML vocabularies
/// use their declared algorithm/profile metadata without model-name guessing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerArtifactFormat {
    /// A standalone Hugging Face tokenizer JSON document.
    #[default]
    HuggingFaceJson,
    /// The string value of `tokenizer.huggingface.json` in a GGUF container.
    GgufHuggingFaceJson,
    /// GGML vocabulary, merges and declared tokenizer profile in a GGUF container.
    GgufVocabulary,
}

impl TokenizerArtifactFormat {
    /// Whether this representation uses a standalone JSON file and its sidecars.
    pub const fn is_standalone_json(&self) -> bool {
        matches!(self, Self::HuggingFaceJson)
    }
}

/// Numeric model and control-token facts.
///
/// These ids are model/package facts. Token spellings, added-token maps, and
/// chat templates remain in tokenizer assets and are not repeated here.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TokenFacts {
    /// Padding token used by package-authored tensor contracts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pad_token_id: Option<u32>,
    /// Beginning-of-sequence token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bos_token_id: Option<u32>,
    /// Every token id that terminates package-default autoregressive generation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub eos_token_id: Vec<u32>,
    /// Preferred end-of-turn token; must belong to eos_token_id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eot_token_id: Option<u32>,
    /// Separator token used by sequence-pair models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sep_token_id: Option<u32>,
    /// First token fed to an encoder-decoder's autoregressive decoder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoder_start_token_id: Option<u32>,
    /// Prompt placeholder replaced by image features.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_token_id: Option<u32>,
    /// Prompt placeholder replaced by video features.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_token_id: Option<u32>,
    /// Prompt placeholder replaced by audio features.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_token_id: Option<u32>,
    /// Token that opens a vision segment in a multimodal prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_start_token_id: Option<u32>,
}

/// A constraint language the package's parser accepts.
///
/// The parser implementation may be native; only the dialect and version are
/// portable facts. A request carries the grammar or JSON Schema itself.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConstraintLanguageFacts {
    /// Dialect identifier, e.g. `json_schema`, `ebnf`, `regex`.
    #[schemars(length(min = 1))]
    pub dialect: String,
    /// Exact dialect version, e.g. `2020-12` for JSON Schema.
    #[schemars(length(min = 1))]
    pub version: String,
    /// Workflow component that interprets this dialect.
    #[schemars(length(min = 1))]
    pub component: String,
}

/// Authoritative generation defaults and the structural override surface.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GenerationContract {
    /// Authoritative package defaults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub defaults: Option<GenerationDefaults>,

    /// Overridable fields, each bound to a request-sourced workflow input.
    ///
    /// A caller may override exactly these fields and no others. An override of
    /// any unlisted field must fail loudly rather than being silently dropped.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub overrides: BTreeMap<String, GenerationOverride>,
}

/// One caller-overridable generation field.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GenerationOverride {
    /// Request-sourced workflow input that carries the override value.
    #[schemars(length(min = 1))]
    pub input: String,
    /// Declared bounds the runtime enforces before executing the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint: Option<GenerationOverrideConstraint>,
}

/// Declared bounds on one overridable generation field.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GenerationOverrideConstraint {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maximum: Option<f64>,
}

/// One executable task profile that shares the package's common facts.
///
/// Generative and non-generative tasks live in one document. Each profile
/// carries its own version and a requirement class so a strict reader can skip
/// an optional profile it does not understand while still rejecting unknown
/// core fields.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TaskProfile {
    /// Task kind identifier, e.g. `generation`, `embedding`, `reranking`.
    #[schemars(length(min = 1))]
    pub kind: String,

    /// Version of this profile's own contract.
    #[schemars(length(min = 1))]
    pub version: String,

    /// Whether a reader that does not understand this profile may skip it.
    #[serde(default)]
    pub requirement: ProfileRequirement,

    /// Workflow outputs this profile consumes, by semantic role.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub outputs: BTreeMap<String, String>,

    /// Pooling applied to a sequence-valued output, when the task needs it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pooling: Option<PoolingSpec>,

    /// How a non-generative sequence output is decoded into discrete tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoding: Option<SequenceDecodingSpec>,

    /// Ordered encoded-image endpoints for the reranking v2 task ABI.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reranking: Option<RerankingSpec>,

    /// Session-scoped audio/text quantum ABI for realtime transports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub realtime: Option<RealtimeSpec>,

    /// Explicit non-generative decision prompting and answer interpretation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<DecisionSpec>,

    /// Whether this profile changes generated output and therefore participates
    /// in cache correctness dependencies.
    #[serde(default)]
    pub generation_affecting: bool,

    /// Forward-compatible structured configuration payload for custom or future
    /// profile kinds/versions. Built-in profiles at supported versions reject
    /// unexpected keys here so typos still fail closed, while unknown or
    /// future-version `ignorable` profiles can carry arbitrary domain config
    /// without failing deserialization on older readers.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub config: BTreeMap<String, serde_json::Value>,
}

/// Model-authored query/document image positions. Each name references an
/// application-sourced uint8 vector; the workflow owns decoding and vision math.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RerankingSpec {
    #[serde(default)]
    pub query_images: Vec<String>,
    #[serde(default)]
    pub document_images: Vec<String>,
}

/// A bounded native invocation advances one realtime session. Codec, temporal
/// and acoustic state belongs to session-scoped workflow state, not transport.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RealtimeSpec {
    /// Text framing required by a declared channel protocol. No text guessing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_framing: Option<RealtimeTextFraming>,
    pub default_mode: RealtimeMode,
    /// Jinja context: operation, text, call_id and the complete session settings.
    #[serde(default)]
    pub prompt_template: String,
    #[serde(default)]
    pub voices: RealtimeSelections,
    #[serde(default)]
    pub languages: RealtimeSelections,
    pub modes: Vec<RealtimeMode>,
    pub input_sample_rate_hz: u32,
    pub input_frame_samples: usize,
    pub output_sample_rate_hz: Option<u32>,
    pub inputs: RealtimeInputs,
}

/// Source of the assistant-channel prefix for native realtime text output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RealtimeTextFraming {
    /// Every generated response contains its actual assistant opener.
    CompleteDocument,
    /// The exact rendered response_start prompt seeds the generated suffix.
    ResponsePrompt,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RealtimeMode {
    Realtime,
    Transcription,
    Duplex,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RealtimeInputs {
    /// Optional bool vocabulary mask: empty means unconstrained; otherwise one
    /// admission bit per tokenizer ID, consumed before native token selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_mask: Option<String>,
    pub output_token_budget: String,
    pub operation: String,
    pub audio: String,
    pub tokens: String,
}

/// Explicit conditioning admission: absence defaults to no override, not an
/// inferred list or unrestricted model support.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RealtimeSelections {
    #[default]
    Unsupported,
    Any,
    Choices {
        values: Vec<String>,
    },
}
impl RealtimeSelections {
    pub fn admit_selection(&self, value: Option<&str>, field: &str) -> Result<(), String> {
        let Some(value) = value else {
            return Ok(());
        };
        if value.is_empty() {
            return Err(format!(
                "{field} must be nonempty or omitted for the model default"
            ));
        }
        match self {
            Self::Unsupported => Err(format!(
                "{field} is not supported by this realtime profile; omit it or select a package declaring that conditioning input"
            )),
            Self::Any => Ok(()),
            Self::Choices { values } if values.iter().any(|allowed| allowed == value) => Ok(()),
            Self::Choices { values } => Err(format!(
                "{field} contains unknown selection {value:?}; choose one of the package's declared values {values:?}"
            )),
        }
    }
}

/// Model-authored decision semantics; calibration belongs to the workflow.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionSpec {
    /// Explicit package-authored program selector, available to every decision version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workflow: Option<String>,
    /// Independently tokenized typed sets with a real label/attention workflow.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub set: Option<DecisionSetSpec>,
    /// Ordered encoded state-image workflow endpoints (decision v2).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    /// Ordered typed state-media endpoints (decision v3).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media: Vec<DecisionMediaBinding>,
    /// Encoded audio endpoint for a spoken question (decision v3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spoken_instructions: Option<String>,
    /// Jinja context: state, instructions, type, options (key/description), variant.
    #[serde(default)]
    pub prompt_template: String,
    /// Request semantics authored explicitly for decision profiles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_policy: Option<DecisionInputPolicy>,
    pub max_options: std::num::NonZeroUsize,
    pub variants: DecisionVariants,
    pub choice_confidence: DecisionConfidence,
    pub score_confidence: DecisionConfidence,
    pub score: DecisionScore,
}
/// Declared encoded-media kind; no content or model-family guessing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EncodedMediaKind {
    Image,
    Audio,
}
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionMediaBinding {
    pub kind: EncodedMediaKind,
    pub input: String,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionVariants {
    Direct,
    ReverseAverage,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionConfidence {
    UniformMargin,
    ModeDistance,
    NormalizedEntropy,
    MaximumProbability,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionScore {
    ExpectedLevel,
    MedianLevel,
}

/// Decision question categories shared by metadata, preparation and transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionKind {
    Choice,
    Score,
    Noul,
}
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionOption {
    pub key: String,
    pub description: serde_json::Value,
}

/// Complete model-authored request rules. Absent task policies disable that type.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionInputPolicy {
    pub state: DecisionPayload,
    pub instructions: DecisionInstructions,
    pub default_type: Option<DecisionKind>,
    pub max_questions: Option<std::num::NonZeroUsize>,
    pub choice: Option<DecisionChoices>,
    pub score: Option<DecisionLevels>,
    pub noul: Option<DecisionBoolean>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionPayload {
    Any,
    AnyNonNull,
    Payload,
    PayloadOrNull,
    NonemptyPayload,
    Text,
}
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecisionInstructions {
    Required {
        payload: DecisionPayload,
    },
    Optional {
        default: serde_json::Value,
        payload: DecisionPayload,
    },
    Forbidden,
}
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecisionChoices {
    Dynamic {
        minimum: std::num::NonZeroUsize,
        order: DecisionOrder,
        descriptions: DecisionPayload,
        nonempty_keys: bool,
    },
    Fixed {
        options: Vec<DecisionOption>,
    },
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionOrder {
    Lexical,
    Request,
}
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionLevels {
    pub minimum: std::num::NonZeroUsize,
    pub maximum: std::num::NonZeroUsize,
    pub descriptions: DecisionPayload,
    pub legend: DecisionLegend,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionLegend {
    Structured,
    CanonicalJsonText,
}
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionBoolean {
    pub order: DecisionBooleanOrder,
    pub criteria: DecisionBooleanCriteria,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionBooleanOrder {
    FalseFirst,
    TrueFirst,
    CriteriaTrueFirst,
}
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecisionBooleanCriteria {
    Forbidden,
    Strict { descriptions: DecisionPayload },
    Permissive { no_yes_aliases: bool },
}

/// Whether a reader may ignore a profile it does not understand.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProfileRequirement {
    /// A reader that cannot execute this profile must refuse to load the package.
    #[default]
    Required,
    /// A reader that does not understand this profile may skip it.
    Ignorable,
}

/// Pooling reduction applied to a sequence-valued task output.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PoolingSpec {
    pub kind: PoolingKind,
    /// Axis reduced by the pooling operation.
    pub axis: usize,
    /// Whether the pooled vector is L2-normalized.
    #[serde(default)]
    pub normalize: bool,
}

/// Pooling reduction kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PoolingKind {
    Mean,
    Max,
    Cls,
    LastToken,
}

/// Frame-synchronous decoding contract for non-autoregressive sequence models.
///
/// A CTC acoustic model emits one class distribution per encoder frame. The
/// transcript is recovered by taking the per-frame argmax, collapsing runs of
/// repeated ids, and dropping the blank id — no generation loop and no
/// autoregressive state are involved.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SequenceDecodingSpec {
    /// Generic decoding algorithm selector (e.g. `ctc`).
    #[schemars(with = "schema_vocabulary::SequenceDecodingKind")]
    pub kind: String,

    /// Class id reserved for the CTC blank symbol.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blank_id: Option<u32>,

    /// Whether runs of identical consecutive ids collapse to one id.
    #[serde(default)]
    pub collapse_repeats: bool,

    /// Axis of the logits tensor that enumerates frames.
    #[schemars(range(min = 0))]
    pub time_axis: usize,

    /// Axis of the logits tensor that enumerates classes.
    #[schemars(range(min = 0))]
    pub class_axis: usize,

    /// Profile output role naming the per-row count of valid frames.
    ///
    /// Required when the logits output pads `time_axis`. The role must map to
    /// the exact workflow output named by that dimension's
    /// `padding.valid_lengths`; CTC then decodes only that valid prefix. An
    /// unpadded time axis needs no lengths binding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lengths: Option<String>,

    /// Where the class-id -> string mapping comes from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocabulary: Option<DecodingVocabulary>,
}

/// Source of the class-id -> string mapping used to render a transcript.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecodingVocabulary {
    /// Generic source selector (e.g. `tokenizer`, `inline`).
    #[schemars(with = "schema_vocabulary::DecodingVocabularySource")]
    pub source: String,

    /// Number of classes in the decoding vocabulary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<usize>,

    /// Token string that separates words when rendering (e.g. `|`).
    ///
    /// A delimiter *separates* words, so it never contributes whitespace of its
    /// own: a reader splits the decoded token run on this token, discards empty
    /// groups, and joins the remaining groups with a single U+0020. Leading,
    /// trailing, and repeated delimiters therefore produce no empty words and no
    /// leading or trailing space. When absent, tokens are concatenated verbatim.
    ///
    /// Must be present in `tokens` when `source` is `inline`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub word_delimiter: Option<String>,

    /// Token strings dropped before rendering (e.g. `<pad>`, `<s>`).
    ///
    /// Removal happens after CTC collapsing and before word splitting, so an
    /// ignored token never joins or separates words.
    ///
    /// Every entry must be present in `tokens` when `source` is `inline`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ignored_tokens: Vec<String>,

    /// Inline class-id -> string table, ordered by class id.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tokens: Vec<String>,
}

/// Legal sharding and replication facts for distributed execution.
///
/// The caller and runtime choose degree, device mapping, placement, and
/// collective backend. Metadata only declares what is legal.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShardingContract {
    /// Legal tensor-parallel shard axes by logical parameter group.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tensor_parallel: BTreeMap<String, TensorShardFacts>,

    /// Legal pipeline-parallel stage boundaries and their cross-stage state.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pipeline_parallel: Vec<PipelineStageFacts>,

    /// Legal expert-parallel facts for sparse mixture-of-experts layers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_parallel: Option<ExpertShardFacts>,
}

/// Shard axis and replication facts of one logical parameter group.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TensorShardFacts {
    /// Axis of the parameter that may be split across ranks.
    pub shard_axis: usize,
    /// Largest legal shard count; the caller may choose any divisor.
    #[schemars(range(min = 1))]
    pub max_shards: usize,
    /// Values that must be replicated identically on every rank.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub replicated: BTreeSet<String>,
}

/// One legal pipeline stage boundary.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PipelineStageFacts {
    /// Workflow components executed by this stage, in order.
    #[schemars(length(min = 1))]
    pub components: Vec<String>,
    /// Typed values crossing into the next stage.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<String>,
    /// State groups this stage owns.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub state_groups: BTreeSet<String>,
}

/// Expert identity and routing facts for expert parallelism.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExpertShardFacts {
    /// Total number of experts per sparse layer.
    #[schemars(range(min = 1))]
    pub expert_count: usize,
    /// Whether experts may be split across ranks in arbitrary contiguous groups.
    #[serde(default)]
    pub contiguous_groups_only: bool,
    /// Values replicated on every expert-parallel rank, such as the router.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub replicated: BTreeSet<String>,
}

/// Portable compatibility facts for speculative decoding.
///
/// This is the only portable authority for a speculative step.  In particular,
/// a runtime must not supplement it from a HuggingFace sidecar, a filename, a
/// model family, or an inferred graph convention. Proposal width, scheduling,
/// batching, kernels, and enablement remain runtime decisions.
// Not `Eq`: a chained proposer's declared embedding normalizer is a real number.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpeculativeContract {
    /// Exact built-in contract identity. Unknown identities are not a
    /// best-effort proposal format; they are an unsupported execution contract.
    #[schemars(length(min = 1))]
    pub identity: String,
    /// Exact identity version understood by the runtime.
    #[schemars(length(min = 1))]
    pub version: String,
    /// Workflow component that proposes tokens.
    #[schemars(length(min = 1))]
    pub proposer: String,
    /// Workflow component that verifies proposals.
    #[schemars(length(min = 1))]
    pub target: String,
    /// How the proposer materializes one candidate block.
    ///
    /// `block` components emit the complete proposal in one invocation.
    /// `chained` components emit one distribution and recurrence update per
    /// invocation; the runtime repeatedly invokes the same typed component up
    /// to `max_proposal_width`.
    #[serde(default)]
    pub proposal_execution: SpeculativeProposalExecution,
    /// Proposer input ports bound to target-owned values, by semantic role.
    ///
    /// The keys are protocol roles and the values are declared proposer ports;
    /// neither side is recovered from a name or tensor shape at runtime.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub port_bindings: BTreeMap<String, String>,
    /// Target ports bound for verification, by protocol role.
    ///
    /// This is intentionally separate from [`Self::port_bindings`]: a target
    /// port and a proposer port may have the same spelling while carrying
    /// unrelated values.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub target_port_bindings: BTreeMap<String, String>,
    /// State groups the proposer shares with the target.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub shared_state: BTreeSet<String>,
    /// Immutable target initializers the proposer borrows.
    ///
    /// The component and initializer are both required. A bare string used to
    /// force a loader to guess which target artifact owned an initializer.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub shared_weights: BTreeSet<SpeculativeInitializerRef>,
    /// How the proposer's vocabulary relates to the target's.
    pub vocabulary: SpeculativeVocabulary,
    /// Maximum number of proposed positions this package can undo.
    ///
    /// This is a rollback bound, not a choice of proposal width: the runtime
    /// picks any K up to this bound. A validator rejects a package whose state
    /// or speculative effects cannot be undone this far.
    #[schemars(range(min = 1))]
    pub max_proposal_width: usize,
    /// Whether accepting proposals preserves the target's output distribution.
    ///
    /// A runtime may auto-enable speculation only when this is true; otherwise
    /// the caller must opt in explicitly.
    #[serde(default)]
    pub distribution_preserving: bool,
    /// Exact values the verifier produces and the declared accepted-path
    /// publication binding. Sampling is legal only when `probabilities` is
    /// present; this is not inferred from `distribution_preserving`.
    pub verification: SpeculativeVerification,
    /// State groups that must roll back when a proposal is rejected.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub rollback_state: BTreeSet<String>,
}

impl SpeculativeContract {
    /// Admit distribution-preserving sampling only when both distributions were
    /// declared. Greedy verification is intentionally a separate structural
    /// path and needs no probability tensor.
    pub fn admit_sampling(&self) -> Result<(), String> {
        if self.verification.probabilities.is_none() {
            return Err("speculative sampling was requested, but \
                 speculative.verification.probabilities is absent. Declare both \
                 proposal and target probability outputs for \
                 distribution-preserving rejection sampling, or use greedy verification."
                .to_string());
        }
        if !self.distribution_preserving {
            return Err(
                "speculative sampling was requested, but this contract does not claim \
                 distribution_preserving. Use greedy verification or re-export a proposer \
                 with exact proposal/target probability correction."
                    .to_string(),
            );
        }
        Ok(())
    }
}

/// A component-owned immutable initializer used by a speculative proposer.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpeculativeInitializerRef {
    /// Component whose ONNX artifact owns the initializer.
    #[schemars(length(min = 1))]
    pub component: String,
    /// Exact ONNX initializer name.
    #[schemars(length(min = 1))]
    pub initializer: String,
}

/// Explicit verifier outputs for a speculative proposal.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpeculativeVerification {
    /// Target output used by the declared acceptance rule.
    pub target_output: SpeculativeValueRef,
    /// Explicit accepted-path output binding.
    ///
    /// A runtime-owned acceptance implementation names a stable binding such as
    /// `accepted_prefix`; a graph-owned implementation names the component
    /// output that provides it. Either way the binding is declared, rather than
    /// selected from an output name or emission order.
    pub accepted_path: SpeculativeAcceptedPath,
    /// Proposal and target probability outputs used for exact rejection
    /// sampling. Omission means this contract is greedy-only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probabilities: Option<SpeculativeProbabilityOutputs>,
}

/// The authority that produces the accepted candidate path.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SpeculativeAcceptedPath {
    /// The registered speculative executor publishes the accepted path under a
    /// protocol binding. It remains an explicit output of the contract.
    Runtime {
        #[schemars(length(min = 1))]
        binding: String,
    },
    /// A workflow component produces the accepted path.
    Component { value: SpeculativeValueRef },
}

/// Probability outputs needed for distribution-preserving sampling.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpeculativeProbabilityOutputs {
    /// Per-candidate probabilities emitted by the proposer.
    pub proposal: SpeculativeValueRef,
    /// Target probabilities for the corresponding candidate positions.
    pub target: SpeculativeValueRef,
}

/// Execution shape of a speculative proposer.
// Not `Eq`: a chained proposer's declared embedding normalizer is a real number.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SpeculativeProposalExecution {
    /// One proposer invocation returns the complete token block.
    #[default]
    Block,
    /// One DFlash invocation predicts every masked position of a flat block in
    /// parallel from explicitly bound target hidden features.
    ///
    /// Version 1 is the base DFlash architecture. Version 2 adds the DFlash 2
    /// selector and block-local convolution through [`DFlashStructure`];
    /// neither version is inferred from optional ports or tensor names.
    DflashFlatBlock {
        /// Exact structural ABI version implemented by the reader.
        #[schemars(length(min = 1))]
        version: String,
        /// Target hidden features and how they become one proposer input.
        conditioning: Box<DFlashConditioning>,
        /// Anchor/masked-position layout and the proposer inputs carrying it.
        block: Box<DFlashBlockLayout>,
        /// Proposer and verifier outputs consumed by the generic runtime.
        outputs: Box<DFlashOutputs>,
        /// Immutable target initializers reused by the proposer.
        shared_weights: Box<DFlashSharedWeights>,
        /// Mutable state cells owned only by the drafter.
        ///
        /// Every cell is also present in the enclosing contract's
        /// `rollback_state`; the separate set distinguishes private draft
        /// state from target state without creating another rollback authority.
        #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
        draft_private_state: BTreeSet<String>,
        /// How every rollback participant commits exactly one accepted prefix.
        ///
        /// The keys must equal the enclosing contract's `rollback_state`.
        /// Sequence state is truncated on its declared state-group sequence
        /// axis. Fixed recurrent state selects an explicitly emitted
        /// per-prefix snapshot; a runtime never guesses from a port name.
        accepted_prefix_state: Box<BTreeMap<String, DFlashStateCommit>>,
        /// Base DFlash or an exact versioned structural extension.
        structure: Box<DFlashStructure>,
    },
    /// Repeated proposer invocations form an autoregressive proposal chain.
    Chained {
        /// Proposer input port receiving the previous selected token embedding.
        #[schemars(length(min = 1))]
        token_embedding_input: String,
        /// Proposer output port carrying the next-token distribution.
        #[schemars(length(min = 1))]
        logits_output: String,
        /// Loop-carried hidden/cache state updated by every proposer invocation
        /// through its own input port.
        #[serde(default)]
        recurrent: Vec<SpeculativeRecurrenceBinding>,
        /// Proposer OUTPUT port producing the folded carry for the NEXT step
        /// (carry_k, k>=1). The carry has no dedicated input port: it re-enters
        /// as the trailing segment of the proposer's fused
        /// `token_embedding_input` (`concat(embed(last_token), carry)`), so it
        /// owns no workflow state cell. Three ports pin the fold EXPLICITLY, so
        /// a runtime never infers by convention:
        ///
        /// * DESTINATION: `port_bindings.target_hidden_context` names the
        ///   proposer input port the carry lands in. For a folded carry it must
        ///   equal `token_embedding_input`: the carry occupies the fused input's
        ///   trailing half, so the destination is that fused input, never a
        ///   separate port.
        /// * carry_0 SOURCE: `folded_carry_seed` names the target output read
        ///   as the carry on the first step.
        /// * carry_k SOURCE: this field, the proposer output on every later
        ///   step.
        ///
        /// Because a folded carry is recomputed from committed tokens on
        /// rejection rather than restored, it does not appear in
        /// `rollback_state`. A chained proposer declares at least one of
        /// `recurrent` or `folded_carry_output`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        folded_carry_output: Option<String>,
        /// carry_0 seed: the target component OUTPUT read as the folded carry on
        /// the FIRST step, before the proposer has produced a carry. Named
        /// explicitly (`component` + `output`) so a runtime reads it rather than
        /// inferring "the target hidden output" by convention. Its `component`
        /// must be the speculative target, since carry_0 is the target's own
        /// per-token hidden output. Required whenever `folded_carry_output` is
        /// present.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        folded_carry_seed: Option<SpeculativeValueRef>,
        /// Where a runtime obtains `embed(last_token)` for the LEADING half of
        /// the fused `token_embedding_input`. A folded-carry proposer graph
        /// consumes only the fused input, so it reads no embedding initializer of
        /// its own and `speculative.shared_weights` stays empty; this names the
        /// model-agnostic embedding table the runtime gathers the leading half
        /// from (never extracted heuristically from a graph). Its `component`
        /// must be the speculative target — an ONNX model that owns the named
        /// `table` initializer — so the table resolves to a real initializer in
        /// the target model/artifact. Required whenever `folded_carry_output` is
        /// present.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        token_embedding: Option<TokenEmbeddingSource>,
    },
    /// A multi-token-prediction head conditioned on an explicitly named target
    /// hidden-state output. Its head inputs, outputs, shared weights, and
    /// private-state lifetime are all declared here; it is not selected by a
    /// model family or a legacy sidecar.
    Mtp {
        /// Target output that seeds the first MTP step of each proposal unless
        /// a recurrent conditioning owner is explicitly declared. Such an owner
        /// adopts this seed only on its typed cold/reset event, then carries its
        /// actual aligned state output across proposal boundaries.
        target_hidden: SpeculativeValueRef,
        /// MTP-head input receiving `target_hidden`.
        #[schemars(length(min = 1))]
        target_hidden_input: String,
        /// MTP-head input receiving the selected token embedding.
        #[schemars(length(min = 1))]
        token_embedding_input: String,
        /// MTP-head output projected through the declared shared LM head.
        #[schemars(length(min = 1))]
        hidden_output: String,
        /// Shape of the target hidden state and MTP-head hidden-state input.
        /// `bsh` is `[batch, sequence, hidden]`; `bshc` additionally carries
        /// `hc_mult` before the feature axis.
        #[serde(default)]
        hidden_layout: MtpHiddenStateLayout,
        /// Feature width of the declared hidden-state binding.
        #[schemars(range(min = 1))]
        hidden_size: usize,
        /// Number of lanes in a `bshc` hidden state. The value is one for
        /// `bsh`; declaring it prevents a runtime from guessing a lane axis.
        #[serde(default = "one")]
        #[schemars(range(min = 1))]
        hc_mult: usize,
        /// Optional MTP-head replacement-state output.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        state_output: Option<String>,
        /// The target embedding and LM-head initializers MTP shares. Their
        /// component ownership is explicit so no loader searches artifacts.
        weights: MtpSharedWeights,
        /// MTP private-state behavior between proposal blocks.
        #[serde(default)]
        state: MtpProposalState,
        /// Optional independent lifetime for the head's kernel execution state.
        /// Omission follows `state`: proposal-local kernels reset on every
        /// outcome; accepted-prefix kernels require accepted-prefix alignment.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        kernel_state_lifetime: Option<MtpKernelStateLifetime>,
    },
    /// A generic branching candidate tree.
    ///
    /// The tree shape is proposal data: a runtime may pick a width and schedule
    /// it, but it must receive the candidate ids and exactly one declared
    /// topology representation from this proposer.
    CandidateTree {
        /// Proposer output carrying flattened candidate token IDs.
        #[schemars(length(min = 1))]
        candidate_tokens: String,
        /// Parent-pointer or ancestor-mask topology over `candidate_tokens`.
        topology: CandidateTreeTopology,
    },
    /// Forward-compatible reverse-DNS speculative execution contract for future
    /// proposal schemes without modifying the core `v1` enum. Fails closed
    /// unless the runtime explicitly admits `(identity, version)`.
    Extension {
        /// Reverse-DNS extension identifier (e.g. `org.onnx.genai.medusa`).
        #[schemars(
            length(min = 3),
            regex(pattern = r"^[a-z][a-z0-9_-]*(\.[a-z][a-z0-9_-]*)+$")
        )]
        identity: String,
        /// Exact extension version (e.g. `"1"`).
        #[schemars(length(min = 1), regex(pattern = r".*\S.*"))]
        version: String,
        /// Extension-owned structured configuration payload.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        config: BTreeMap<String, serde_json::Value>,
    },
}

fn one() -> usize {
    1
}

/// Layout of the target activation consumed by an MTP head.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MtpHiddenStateLayout {
    /// `[batch, sequence, hidden]`.
    #[default]
    Bsh,
    /// `[batch, sequence, hc_mult, hidden]`.
    Bshc,
}

/// Exact immutable weight sharing used by an MTP head.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MtpSharedWeights {
    pub embedding: SpeculativeInitializerRef,
    pub lm_head: SpeculativeInitializerRef,
}

/// Whether MTP private state is reset or retained after a proposal.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MtpProposalState {
    /// Private tensors reset on every outcome. Without an explicit independent
    /// kernel lifetime, the entire head also resets on every outcome and cannot
    /// become a hidden transaction participant.
    #[default]
    ProposalLocal,
    /// The head state is retained only through the accepted prefix. Every
    /// named cell must be a rollback participant.
    AcceptedPrefix {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        recurrent: Vec<SpeculativeRecurrenceBinding>,
        /// Required exactly when a recurrent cell owns target_hidden_input.
        /// Its explicit cold/reset event replaces the workflow literal seed;
        /// aligned subsequent steps use this one cell's actual carried output.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        conditioning: Option<MtpConditioningState>,
    },
}

/// One declared owner for an MTP conditioning port that is also recurrent.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MtpConditioningState {
    /// The same workflow cell named by exactly one recurrent input binding.
    #[schemars(length(min = 1))]
    pub state: String,
    pub initialization: MtpConditioningInitialization,
}

/// The workflow initializer materializes cold/reset backing. The first actual
/// head input after that event adopts the matching-position target hidden seed;
/// later aligned inputs consume the cell's real output, never a second feed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MtpConditioningInitialization {
    TargetHiddenOnColdOrReset,
}

/// Declared lifetime of opaque MTP kernel state, separate from tensor recurrence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MtpKernelStateLifetime {
    /// Restore the declared initial kernel boundary on every proposal outcome.
    ProposalLocal,
    /// Keep only state aligned to the accepted prefix through an explicit participant.
    AcceptedPrefix,
    /// Preserve the successful attempt stream across this logical session.
    SessionRetained,
}

impl MtpProposalState {
    /// Preserve the original whole-head lifetime when no override is authored.
    pub fn default_kernel_state_lifetime(&self) -> MtpKernelStateLifetime {
        match self {
            Self::ProposalLocal => MtpKernelStateLifetime::ProposalLocal,
            Self::AcceptedPrefix { .. } => MtpKernelStateLifetime::AcceptedPrefix,
        }
    }
}

/// One of the two non-interchangeable candidate-tree topology encodings.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CandidateTreeTopology {
    /// One parent index per flattened candidate (`-1`/a declared root sentinel
    /// is represented by the producer's tensor contract).
    ParentIndices {
        #[schemars(length(min = 1))]
        output: String,
    },
    /// Boolean ancestor matrix over flattened candidates.
    AncestorMask {
        #[schemars(length(min = 1))]
        output: String,
    },
}

/// Explicit target-feature conditioning for a DFlash proposer.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DFlashConditioning {
    /// Target component outputs, in concatenation order.
    ///
    /// A source must be a floating rank-3 `[batch, sequence, hidden]` output
    /// with semantic role `hidden_states`. Layer selection is therefore
    /// producer-authored provenance, not a runtime model-family lookup.
    #[schemars(length(min = 1))]
    pub sources: Vec<SpeculativeValueRef>,
    /// Proposer input receiving the fused target features.
    #[schemars(length(min = 1))]
    pub proposer_input: String,
    /// Structural operation used to combine multiple sources.
    pub combination: DFlashFeatureCombination,
}

/// How target hidden features are fused before DFlash consumes them.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DFlashFeatureCombination {
    /// Concatenate sources in declaration order along `axis`.
    Concatenate { axis: usize },
}

/// Flat anchor-plus-mask block presented to one DFlash invocation.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DFlashBlockLayout {
    /// Proposer input receiving target-embedding rows for the anchor followed
    /// by the masked candidate positions.
    #[schemars(length(min = 1))]
    pub noise_embeddings_input: String,
    /// Proposer input receiving a boolean tensor with `true` exactly at masked
    /// candidate positions and `false` at the anchor.
    #[schemars(length(min = 1))]
    pub masked_positions_input: String,
    /// Proposer input receiving absolute positions for target context followed
    /// by the flat block.
    #[schemars(length(min = 1))]
    pub position_ids_input: String,
    /// Proposer input receiving validity for target context followed by the
    /// flat block.
    #[schemars(length(min = 1))]
    pub attention_mask_input: String,
    /// Position holding the verifier-produced anchor token.
    pub anchor_position: usize,
    /// First position predicted in parallel. Validation requires this to be
    /// exactly one past `anchor_position`.
    pub first_candidate_position: usize,
    /// Token whose shared target embedding initializes masked positions.
    pub mask_token_id: u32,
}

/// Typed outputs of DFlash proposal and verification.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DFlashOutputs {
    /// Proposer output containing selected candidate token ids
    /// `[batch, proposal]`.
    #[schemars(length(min = 1))]
    pub candidate_tokens: String,
    /// Full-vocabulary proposal probabilities `[batch, proposal, vocabulary]`.
    ///
    /// Absence is valid for greedy-only execution. A sampling request must be
    /// rejected before invoking the proposer when this field is absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proposal_probabilities: Option<String>,
    /// Target output containing exact verification logits
    /// `[batch, proposal_plus_bonus, vocabulary]`.
    pub verifier_logits: SpeculativeValueRef,
}

/// Immutable target weights DFlash reuses.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DFlashSharedWeights {
    /// Target token embedding table used for anchor and mask rows.
    pub input_embedding: TokenEmbeddingSource,
    /// Target output projection passed read-only to the proposer.
    pub output_projection: DFlashOutputProjection,
}

/// Target LM-head initializer and the proposer input that borrows it.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DFlashOutputProjection {
    /// Component owning the immutable initializer.
    #[schemars(length(min = 1))]
    pub component: String,
    /// Exact initializer name.
    #[schemars(length(min = 1))]
    pub initializer: String,
    /// Proposer input receiving the initializer as a read-only tensor.
    #[schemars(length(min = 1))]
    pub proposer_input: String,
    /// Matrix layout required by the proposer graph.
    pub layout: DFlashProjectionLayout,
}

/// Layout of the shared output projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DFlashProjectionLayout {
    HiddenVocabulary,
    VocabularyHidden,
}

/// How one speculative state cell is reduced to the accepted prefix.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DFlashStateCommit {
    /// The component's ordinary state output grows on its declared sequence
    /// axis and is truncated to `baseline + accepted`.
    Sequence { source: SpeculativeValueRef },
    /// The component emits one complete fixed-state snapshot for each possible
    /// accepted length, including prefix zero.
    PrefixSnapshots {
        source: SpeculativeValueRef,
        /// Axis enumerating prefix lengths `0..=proposal`.
        axis: usize,
    },
}

/// Exact DFlash structural family.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DFlashStructure {
    /// Base DFlash: parallel masked-block prediction with target KV injection.
    Base,
    /// DFlash 2: base DFlash plus an explicit adjacent-candidate selector and
    /// block-local dynamic convolution.
    SelectorConvolutionV1 {
        selector: DFlashSelectorContract,
        convolution: DFlashConvolutionContract,
    },
}

/// DFlash 2 adjacent-candidate selector ABI.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DFlashSelectorContract {
    /// Proposer output containing the selected path `[batch, proposal]`.
    #[schemars(length(min = 1))]
    pub selected_tokens_output: String,
    /// Proposer output containing top-k candidate ids
    /// `[batch, proposal, candidates]`.
    #[schemars(length(min = 1))]
    pub candidate_ids_output: String,
    /// Proposer output containing the selected conditional distribution over
    /// `candidate_ids_output`, required for sampling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_probabilities_output: Option<String>,
    #[schemars(range(min = 1))]
    pub top_k: usize,
    #[schemars(range(min = 1))]
    pub rank: usize,
}

/// DFlash 2 block-local grouped dynamic convolution ABI.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DFlashConvolutionContract {
    #[schemars(range(min = 2))]
    pub kernel_size: usize,
    #[schemars(range(min = 1))]
    pub group_size: usize,
    /// The first candidate reads the anchor representation as its predecessor.
    pub first_position_reads_anchor: bool,
}

/// An explicit reference to a value a workflow component produces.
///
/// Both halves are named so a speculative runtime resolves the value from the
/// declared graph I/O, never by string convention or shape guessing.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpeculativeValueRef {
    /// The workflow component that produces the value.
    #[schemars(length(min = 1))]
    pub component: String,
    /// The declared output port of that component carrying the value.
    #[schemars(length(min = 1))]
    pub output: String,
}

/// Explicit, model-agnostic source of the token embedding a chained proposer
/// folds into the leading half of its fused input.
///
/// A folded-carry proposer never reads an embedding initializer inside its own
/// graph, so the table cannot be recovered from the proposer graph. This names
/// the component whose embedding the runtime reuses and the initializer that
/// holds it, so gathering `embed(last_token)` is a declared contract rather than
/// a per-model heuristic.
// Not `Eq`: `scale` is a real number, and a package that declares 39.19 is not
// meaningfully "equal" to one that declares 39.190000000000005.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TokenEmbeddingSource {
    /// The workflow component whose token-embedding table is reused. For a
    /// folded carry this must be the speculative target, whose vocabulary the
    /// proposer shares and whose ONNX model owns the `table` initializer.
    #[schemars(length(min = 1))]
    pub component: String,
    /// The named embedding table (graph initializer) on that component, e.g.
    /// `model.embed_tokens.weight`. A `[vocab, hidden]` row-major matrix. It
    /// must name a real initializer in the target model/artifact.
    #[schemars(length(min = 1))]
    pub table: String,
    /// Normalizer the target applies to a looked-up row before its backbone
    /// reads it.
    ///
    /// A gathered row is not always the tensor a graph feeds its first block:
    /// several architectures scale the embedding by a constant folded into the
    /// graph (`sqrt(hidden_size)` is the common one), so the initializer alone
    /// is not what a proposer's fused input needs. The proposer stands in for
    /// the target's own embedding step, so it must see the *scaled* row — and
    /// the factor has to be declared rather than guessed: nothing in a
    /// `[vocab, hidden]` initializer says whether one was applied, and a
    /// proposer fed the unscaled row drafts fluent, plausible, uniformly
    /// rejected tokens. It is the acceptance rate that collapses, not the
    /// output, so the failure is invisible to a token-parity check.
    ///
    /// Absent means 1.0: a package whose graph gathers and feeds directly.
    ///
    /// Single precision because that is the precision it is *used* in: the
    /// factor multiplies a float16 or float32 table, so declaring more would
    /// promise an accuracy the application of it discards.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f32>,
}

/// One loop-carried proposer value in a chained proposal.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpeculativeRecurrenceBinding {
    /// Workflow state cell checkpointed before proposal and restored on rejection.
    #[schemars(length(min = 1))]
    pub state: String,
    /// Proposer input port receiving the current value.
    #[schemars(length(min = 1))]
    pub input: String,
    /// Proposer output port producing the next value.
    #[schemars(length(min = 1))]
    pub output: String,
}

/// Vocabulary relationship between a proposer and its target.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SpeculativeVocabulary {
    /// Proposer and target share one identical vocabulary.
    Identical,
    /// The proposer's vocabulary is a prefix-compatible subset of the target's.
    Subset { proposer_vocab_size: usize },
    /// A declared mapping artifact translates proposer ids into target ids.
    Mapped { artifact: String },
}
