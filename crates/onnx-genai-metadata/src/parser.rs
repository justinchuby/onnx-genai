//! Load inference metadata from YAML or JSON files.

use crate::schema::{InferenceMetadata, PipelineSpec};
use std::path::{Path, PathBuf};

/// The inference-metadata sidecar in `model_dir`, if the package ships one.
///
/// Which filenames count as inference metadata, and which wins when a package
/// ships more than one, is a property of the format rather than of any one
/// loader. Every caller asks here so a package cannot be read as having
/// metadata by one loader and as having none by another.
pub fn find_metadata_path(model_dir: &Path) -> Option<PathBuf> {
    METADATA_FILE_NAMES
        .iter()
        .map(|name| model_dir.join(name))
        .find(|path| path.is_file())
}

/// Load the inference-metadata sidecar from `model_dir`, if there is one.
///
/// `Ok(None)` means the package ships no metadata. A metadata file that exists
/// but cannot be read is an error rather than a `None`: silently treating a
/// malformed sidecar as an absent one is how a model comes to run with every
/// declared setting -- context length, chunked prefill, EOS ids, sampling
/// defaults -- quietly ignored.
pub fn load_metadata_from_dir(
    model_dir: &Path,
) -> Result<Option<InferenceMetadata>, crate::MetadataError> {
    find_metadata_path(model_dir)
        .map(|path| load_metadata(&path))
        .transpose()
}

/// Recognized inference-metadata filenames, in the order they are preferred.
pub const METADATA_FILE_NAMES: [&str; 3] = [
    "inference_metadata.yaml",
    "inference_metadata.yml",
    "inference_metadata.json",
];

/// Load inference metadata from a file (YAML or JSON based on extension).
pub fn load_metadata(path: &Path) -> Result<InferenceMetadata, crate::MetadataError> {
    let content = std::fs::read_to_string(path).map_err(crate::MetadataError::Io)?;
    parse_metadata(&content, path.extension().and_then(|e| e.to_str()))
        .map_err(|error| error.with_document_path(path))
}

/// The one way a document becomes an [`InferenceMetadata`].
///
/// Every loader goes through here rather than calling `serde` itself, because
/// migrations have to happen before a typed reader sees the bytes. Retired
/// shapes and batching hints are recognized so a package gets an actionable
/// conversion instead of an unknown-field error. The schema version is compared
/// first for migrations whose meaning is scoped to the v1 vocabulary, because every
/// structure in this schema denies unknown fields: a document from a newer
/// runtime is not malformed, and reporting the first field this build happens
/// not to know would send a reader hunting for a typo that is not there.
///
/// With no recognized extension, actual syntax determines the typed reader:
/// valid JSON keeps JSON field errors; otherwise valid YAML keeps YAML errors.
/// Neither format is guessed from a leading character.
pub fn parse_metadata(
    content: &str,
    extension: Option<&str>,
) -> Result<InferenceMetadata, crate::MetadataError> {
    preparse(content)?;
    match extension {
        Some("yaml" | "yml") => deserialize_yaml(content),
        Some("json") => deserialize_json(content),
        _ => match serde_json::from_str::<serde::de::IgnoredAny>(content) {
            Ok(_) => deserialize_json(content),
            Err(json_syntax) => match deserialize_yaml(content) {
                Ok(metadata) => Ok(metadata),
                Err(yaml_error) => {
                    // Only the error path needs a syntax-only YAML check. A
                    // legitimate YAML document's typed/feature error must not
                    // be replaced by the unrelated JSON syntax rejection.
                    match serde_yaml::from_str::<serde::de::IgnoredAny>(content) {
                        Ok(_) => Err(yaml_error),
                        Err(yaml_syntax) => Err(crate::MetadataError::Parse(format!(
                            "document is not valid YAML or JSON; YAML: {yaml_syntax}; JSON: {json_syntax}; repair the syntax at the reported location"
                        ))),
                    }
                }
            },
        },
    }
}

fn expand_parsed_metadata(
    mut metadata: InferenceMetadata,
) -> Result<InferenceMetadata, crate::MetadataError> {
    if let Some(pipeline) = &mut metadata.pipeline {
        pipeline
            .workflow
            .expand_state_groups()
            .map_err(crate::MetadataError::Parse)?;
        for program in pipeline.additional_workflows.values_mut() {
            program
                .expand_state_groups_with_registry(Some(&mut pipeline.workflow.components))
                .map_err(crate::MetadataError::Parse)?;
        }
    }
    Ok(metadata)
}

fn deserialize_yaml(content: &str) -> Result<InferenceMetadata, crate::MetadataError> {
    let metadata: InferenceMetadata =
        serde_path_to_error::deserialize(serde_yaml::Deserializer::from_str(content))
            .map_err(|error| crate::MetadataError::Parse(error.to_string()))?;
    expand_parsed_metadata(metadata)
}

fn deserialize_json(content: &str) -> Result<InferenceMetadata, crate::MetadataError> {
    let mut deserializer = serde_json::Deserializer::from_str(content);
    let metadata: InferenceMetadata = serde_path_to_error::deserialize(&mut deserializer)
        .map_err(|error| crate::MetadataError::Parse(error.to_string()))?;
    expand_parsed_metadata(metadata)
}

/// Like [`parse_metadata`], for a document a caller already holds as JSON.
///
/// A lowering that builds a document in memory gets the same checks a file gets.
pub fn parse_metadata_json(
    document: &serde_json::Value,
) -> Result<InferenceMetadata, crate::MetadataError> {
    let value = serde_yaml::to_value(document)
        .map_err(|error| crate::MetadataError::Parse(error.to_string()))?;
    gate_document(&value)?;
    let metadata: InferenceMetadata = serde_path_to_error::deserialize(document.clone())
        .map_err(|error| crate::MetadataError::Parse(error.to_string()))?;
    expand_parsed_metadata(metadata)
}

/// Checks that read a document as a tree, before anything reads it as a type.
fn preparse(content: &str) -> Result<(), crate::MetadataError> {
    let Ok(document) = serde_yaml::from_str::<serde_yaml::Value>(content) else {
        // Not parseable as a tree at all; the typed reader reports why.
        return Ok(());
    };
    gate_document(&document)
}

fn gate_document(document: &serde_yaml::Value) -> Result<(), crate::MetadataError> {
    reject_retired_model_io(document)?;
    reject_retired_top_level_tokens(document)?;
    reject_invalid_tensor_contract_shapes(document, String::new())?;
    let declared = crate::version::declared_in(document).map_err(crate::MetadataError::Parse)?;
    let _version = crate::version::gate(declared).map_err(|error| match error {
        crate::version::SchemaVersionError::Invalid(reason) => crate::MetadataError::Parse(reason),
        crate::version::SchemaVersionError::Unsupported(error) => {
            crate::MetadataError::UnsupportedSchema(error)
        }
    })?;
    reject_retired_streaming_emit(document)?;
    reject_flat_token_packed(document, String::new())
        .and_then(|_| reject_retired_batching_hints(document))
        .and_then(|_| reject_retired_capability_declarations(document))
}

/// Refuse the retired capability lists with their true migration path.
///
/// Core schema conformance is selected by `schema_version`, and optional
/// semantic modules already name their exact identity/version at the typed
/// declaration that owns them. Keeping a second list would allow those two
/// answers to disagree and would incorrectly make runtime optimizations look
/// package-required.
fn reject_retired_capability_declarations(
    document: &serde_yaml::Value,
) -> Result<(), crate::MetadataError> {
    if document.get("required_capabilities").is_some() {
        return Err(crate::MetadataError::Parse(
            "`required_capabilities` is retired. Core SSA, shape, state, output, and validation \
             semantics are selected by `schema_version`, not negotiated flags. Declare an \
             optional semantic module only at its typed identity/version surface (for example \
             `package.tool_protocol`, a component contract/adapter ABI, or `speculative`). \
             Runtime optimizations such as batching are never package requirements."
                .to_string(),
        ));
    }
    if document
        .get("pipeline")
        .and_then(|pipeline| pipeline.get("workflow"))
        .and_then(|workflow| workflow.get("manifest"))
        .and_then(|manifest| manifest.get("capabilities"))
        .is_some()
    {
        return Err(crate::MetadataError::Parse(
            "`pipeline.workflow.manifest.capabilities` is retired. The typed workflow itself \
             defines core conformance; remove this duplicate list. Declare optional semantic \
             extensions at their owning identity/version field, never as a workflow flag."
                .to_string(),
        ));
    }
    Ok(())
}

/// Whether `(parent_path, key)` enters an opaque extension or profile `config`
/// payload that core pre-serde diagnostics must not inspect.
fn is_opaque_config_boundary(
    parent_path: &str,
    key: &str,
    parent_mapping: &serde_yaml::Mapping,
) -> bool {
    if key != "config" {
        return false;
    }
    if parent_mapping
        .get(serde_yaml::Value::from("kind"))
        .and_then(serde_yaml::Value::as_str)
        == Some("extension")
    {
        return true;
    }
    // Top-level `extensions.<id>.config`, `profiles.<name>.config`, or
    // `pipeline.*.components.<c>.extensions.<id>.config`.
    parent_path.starts_with("extensions.")
        || parent_path.starts_with("profiles.")
        || parent_path.contains(".extensions.")
}

/// `streaming_emit` was a redundant capability spelling: the output family
/// alone decides whether a publication is an event or a revision. Refuse it
/// before typed parsing so a producer gets a migration rather than a generic
/// unsupported-capability error.
fn reject_retired_streaming_emit(document: &serde_yaml::Value) -> Result<(), crate::MetadataError> {
    fn walk(value: &serde_yaml::Value, path: String) -> Option<String> {
        match value {
            serde_yaml::Value::Mapping(mapping) => {
                for (key, child) in mapping {
                    let key = key.as_str().unwrap_or("?");
                    if is_opaque_config_boundary(&path, key, mapping) {
                        continue;
                    }
                    let child_path = if path.is_empty() {
                        key.to_string()
                    } else {
                        format!("{path}.{key}")
                    };
                    if key == "capabilities"
                        && child.as_sequence().is_some_and(|items| {
                            items
                                .iter()
                                .any(|item| item.as_str() == Some("streaming_emit"))
                        })
                    {
                        return Some(child_path);
                    }
                    if let Some(found) = walk(child, child_path) {
                        return Some(found);
                    }
                }
                None
            }
            serde_yaml::Value::Sequence(items) => items
                .iter()
                .enumerate()
                .find_map(|(index, child)| walk(child, format!("{path}[{index}]"))),
            _ => None,
        }
    }

    let Some(path) = walk(document, String::new()) else {
        return Ok(());
    };
    Err(crate::MetadataError::Parse(format!(
        "`{path}` declares retired capability `streaming_emit`. Remove it and select the \
         workflow output's canonical `family`: `events` for ordered occurrences or \
         `revisions` with an exact protocol version for replaceable output. `typed_emit` \
         remains the capability for workflow output publication."
    )))
}

/// Refuse tensor contracts that retain the duplicate rank authority or omit
/// their sole shape authority.
///
/// This is a diagnostic recognizer, not a compatibility reader: it never
/// rewrites the document. Typed deserialization would reject both forms, but it
/// cannot reliably name the nested tensor/port path in YAML.
fn reject_invalid_tensor_contract_shapes(
    document: &serde_yaml::Value,
    path: String,
) -> Result<(), crate::MetadataError> {
    match document {
        serde_yaml::Value::Mapping(mapping) => {
            let has_dtype = mapping.contains_key(serde_yaml::Value::from("dtype"));
            let contract_fields = ["dtype", "shape", "optional", "batch_layout", "padding"];
            let is_state_quantization = path.ends_with(".quantization") || path == "quantization";
            let looks_like_contract = !is_state_quantization
                && has_dtype
                && mapping.keys().all(|key| {
                    key.as_str()
                        .is_some_and(|key| contract_fields.contains(&key) || key == "rank")
                });
            if looks_like_contract {
                let at = if path.is_empty() { "<root>" } else { &path };
                if mapping.contains_key(serde_yaml::Value::from("rank")) {
                    return Err(crate::MetadataError::Parse(format!(
                        "tensor contract at `{at}` declares retired field `rank`; remove it and \
                         provide required `shape` explicitly. The tensor rank is `shape.len()`, \
                         `shape: []` is scalar, and use `Any` for each independently unconstrained \
                         dimension"
                    )));
                }
                if !mapping.contains_key(serde_yaml::Value::from("shape")) {
                    return Err(crate::MetadataError::Parse(format!(
                        "tensor contract at `{at}` is missing required `shape`; provide the complete \
                         shape because its length is the tensor rank. Use `shape: []` for a scalar \
                         or `Any` for each independently unconstrained dimension"
                    )));
                }
            }

            for (key, value) in mapping {
                let segment = key.as_str().unwrap_or("?");
                if is_opaque_config_boundary(&path, segment, mapping) {
                    continue;
                }
                let child = if path.is_empty() {
                    segment.to_string()
                } else {
                    format!("{path}.{segment}")
                };
                reject_invalid_tensor_contract_shapes(value, child)?;
            }
            Ok(())
        }
        serde_yaml::Value::Sequence(items) => {
            for (index, item) in items.iter().enumerate() {
                reject_invalid_tensor_contract_shapes(item, format!("{path}[{index}]"))?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Refuse the short-lived top-level spelling before typed parsing obscures the
/// migration with a generic unknown-field error.
fn reject_retired_top_level_tokens(
    document: &serde_yaml::Value,
) -> Result<(), crate::MetadataError> {
    if document.get("tokens").is_none() {
        return Ok(());
    }
    Err(crate::MetadataError::Parse(
        "top-level `tokens` is retired. Put numeric package/model ids in \
         `package.tokenizer.special_tokens` (`eos_token_id` is a list); keep token strings, \
         added-token mappings, and chat templates only in tokenizer.json/tokenizer_config.json. \
         A workflow termination component consumes the resolved numeric values but does not own \
         them."
            .to_string(),
    ))
}

/// Refuse a document that still declares the retired `model.io` block.
///
/// The schema has no field for it, so `serde` would simply drop the key and the
/// package would fail later with a puzzled "declares no workflow". Recognizing
/// the retired shape here — and *only* to explain it — turns that into an
/// actionable error naming the conversion. This is the one place the old spelling
/// appears, and it never produces a value: it produces a refusal.
fn reject_retired_model_io(document: &serde_yaml::Value) -> Result<(), crate::MetadataError> {
    let declares_retired_io = document
        .get("model")
        .and_then(|model| model.get("io"))
        .is_some_and(|io| !io.is_null());
    if !declares_retired_io {
        return Ok(());
    }
    Err(crate::MetadataError::Parse(
        "this package declares the retired `model.io` block, which is no longer a way to state \
         a graph ABI. A single decoder is declared exactly like every other pipeline: a \
         `pipeline.workflow` with one ONNX component whose ports carry roles, a state_service \
         group owning its KV cache, and a generation loop. Convert the package once, offline, \
         with `migrate_model_io <package-dir>`."
            .to_string(),
    ))
}

/// Refuse a document that still spells `token_packed` as one flat pair.
///
/// The layout used to carry `offsets` and `owner` directly on the batch layout,
/// which could say only that a packed axis had exactly one level of ownership.
/// It now carries `levels`, because an item can itself be a group -- frames in
/// clips in rows -- and a single pair cannot say that.
///
/// A one-level chain is exactly what the old spelling meant, so a shim would be
/// expressible. It is refused rather than translated because this schema is
/// pre-release and [rule 3](../../../RULES.md) is to reshape it completely
/// rather than keep a second spelling alive: no in-tree package uses
/// `token_packed`, so nothing is being broken except a document written against
/// an unreleased shape, and the alternative is two ways to say one thing for as
/// long as the crate exists.
///
/// What that costs is a good error, which is why this is here. `serde` reports
/// the old shape as an unknown field, and an unknown field reads like a typo --
/// a reader goes looking for a misspelling rather than for a migration. Like
/// `model.io`, this recognizer never produces a value; it produces a refusal
/// that names the change.
fn reject_flat_token_packed(
    document: &serde_yaml::Value,
    path: String,
) -> Result<(), crate::MetadataError> {
    match document {
        serde_yaml::Value::Mapping(mapping) => {
            let is_packed = mapping
                .get(serde_yaml::Value::from("kind"))
                .and_then(serde_yaml::Value::as_str)
                == Some("token_packed");
            let retired = ["offsets", "owner"]
                .into_iter()
                .filter(|field| mapping.contains_key(serde_yaml::Value::from(*field)))
                .collect::<Vec<_>>();
            if is_packed && !retired.is_empty() {
                let at = if path.is_empty() {
                    String::new()
                } else {
                    format!(" at `{path}`")
                };
                return Err(crate::MetadataError::Parse(format!(
                    "the `token_packed` batch layout{at} declares `{}` directly, which is the \
                     retired flat spelling of ownership. A packed axis now declares `levels`, an \
                     ownership chain innermost first, because an item can itself be a group. The \
                     flat pair is the one-level case: replace `offsets: <o>, owner: <w>` with \
                     `levels: [{{ offsets: <o>, owner: <w> }}]`, and add an outer entry if the \
                     items are themselves grouped. An emitted level also states `extent`. This \
                     spelling is not read, and no document is converted for you.",
                    retired.join("` and `")
                )));
            }

            for (key, value) in mapping {
                let segment = key.as_str().unwrap_or("?");
                let child = if path.is_empty() {
                    segment.to_string()
                } else {
                    format!("{path}.{segment}")
                };
                reject_flat_token_packed(value, child)?;
            }
            Ok(())
        }
        serde_yaml::Value::Sequence(items) => {
            for (index, item) in items.iter().enumerate() {
                reject_flat_token_packed(item, format!("{path}[{index}]"))?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Refuse batching hints that duplicated structural contracts or runtime policy.
///
/// These fields were never consumed by execution. Keeping them would allow a
/// profile, model hint, capability list, and component contract to disagree
/// about the same optimization. The component's `batch_capacity` is now the
/// sole authored claim that grouped execution preserves semantics; graph/state
/// contracts and the resolved backend determine feasibility, and deployment
/// configuration decides whether to group.
fn reject_retired_batching_hints(document: &serde_yaml::Value) -> Result<(), crate::MetadataError> {
    if document
        .get("model")
        .and_then(|model| model.get("runtime_configurable"))
        .and_then(|runtime| runtime.get("continuous_batching"))
        .is_some()
    {
        return Err(crate::MetadataError::Parse(
            "`model.runtime_configurable.continuous_batching` is retired. Remove it: whether a \
             resolved graph/backend can share a forward is derived structurally, while enabling \
             and sizing batches is deployment policy. For an encoder component, declare \
             `batch_capacity` only when grouped execution is semantically equivalent to solo \
             execution."
                .to_string(),
        ));
    }

    if let Some(profiles) = document
        .get("profiles")
        .and_then(serde_yaml::Value::as_mapping)
    {
        for (name, profile) in profiles {
            if profile.get("batch_invariance").is_some() {
                let name = name.as_str().unwrap_or("?");
                return Err(crate::MetadataError::Parse(format!(
                    "`profiles.{name}.batch_invariance` is retired. Grouping correctness belongs \
                     to the component that executes the grouped call: declare `batch_capacity` \
                     when grouped and solo results are equivalent, and omit `batch_capacity` when \
                     padding or co-batching changes the answer. Keep validity provenance in \
                     `TensorContract.padding` or the profile's decoding lengths binding."
                )));
            }
        }
    }

    for path in [
        "required_capabilities",
        "pipeline.workflow.manifest.capabilities",
    ] {
        let value = path
            .split('.')
            .try_fold(document, |value, segment| value.get(segment));
        if value
            .and_then(serde_yaml::Value::as_sequence)
            .is_some_and(|capabilities| {
                capabilities
                    .iter()
                    .any(|capability| capability.as_str() == Some("continuous_batching"))
            })
        {
            return Err(crate::MetadataError::Parse(format!(
                "`{path}` contains retired capability `continuous_batching`. Remove it: \
                 continuous batching is an optimization, not a correctness requirement. Typed \
                 workflow/state contracts and the resolved backend determine feasibility; \
                 deployment policy decides whether and how much to batch."
            )));
        }
    }

    Ok(())
}

/// Load inference metadata together with its canonical semantic identity.
///
/// The identity binds disposable artifacts -- compiled plans, memory plans,
/// state checkpoints -- to the metadata semantics they were produced against.
/// It is not integrity, not provenance, and not a trust decision.
pub fn load_metadata_with_identity(
    path: &Path,
) -> Result<(InferenceMetadata, String), crate::MetadataError> {
    let content = std::fs::read_to_string(path).map_err(crate::MetadataError::Io)?;
    let identity = crate::identity::semantic_identity_of_str(&content)?;
    Ok((load_metadata(path)?, identity))
}

/// Load and semantically validate a metadata document or package directory.
///
/// Package-relative artifact references are checked for existence and may not
/// escape the package root. ONNX signature admission remains the runtime's
/// responsibility because it depends on the selected execution provider.
pub fn load_metadata_package(path: &Path) -> Result<InferenceMetadata, crate::MetadataError> {
    let metadata_path = if path.is_dir() {
        [
            "inference_metadata.yaml",
            "inference_metadata.yml",
            "inference_metadata.json",
        ]
        .into_iter()
        .map(|name| path.join(name))
        .find(|candidate| candidate.is_file())
        .ok_or_else(|| {
            crate::MetadataError::Parse(format!(
                "package '{}' has no inference_metadata.yaml, .yml, or .json",
                path.display()
            ))
        })?
    } else {
        path.to_path_buf()
    };
    let metadata = load_metadata(&metadata_path)?;
    let Some(pipeline) = &metadata.pipeline else {
        return Err(crate::MetadataError::Parse(
            "metadata has no pipeline section".to_string(),
        ));
    };
    crate::validation::validate_pipeline_spec(pipeline)
        .map_err(|error| crate::MetadataError::Parse(error.to_string()))?;
    // Document-level invariants are not pipeline-scoped, so `validate_pipeline_spec`
    // cannot see them. Without this call they hold only for callers who reach for
    // `validate_metadata` directly — which is nobody loading a package from disk,
    // including the `validate_metadata` binary. A guarantee that a producer's own
    // validation run cannot observe is not a guarantee.
    crate::validation::validate_metadata(&metadata)
        .map_err(|errors| crate::MetadataError::Parse(errors.join("; ")))?;
    validate_package_artifacts(
        &pipeline.workflow,
        metadata_path.parent().unwrap_or_else(|| Path::new(".")),
    )?;
    if let Some(adapters) = &metadata.adapters {
        validate_adapter_artifacts(
            adapters,
            metadata_path.parent().unwrap_or_else(|| Path::new(".")),
        )?;
    }
    Ok(metadata)
}

fn validate_adapter_artifacts(
    service: &crate::schema::AdapterServiceContract,
    root: &Path,
) -> Result<(), crate::MetadataError> {
    for (alias, artifact) in &service.artifacts {
        for (index, source) in artifact.weights.iter().enumerate() {
            let mut files = vec![("weights", source.location.as_str())];
            if let Some(location) = &source.config_location {
                files.push(("config", location.as_str()));
            }
            for (kind, location) in files {
                resolve_package_artifact(
                    root,
                    location,
                    &format!("adapter '{alias}' source {index} {kind}"),
                )?;
            }
        }
    }
    Ok(())
}

/// Resolve one package-relative file.
///
/// Canonicalizing both paths rejects symlink and `..` escapes. Callers receive
/// the canonical file path so they load the exact confined file admitted here.
pub fn resolve_package_artifact(
    root: &Path,
    location: &str,
    description: &str,
) -> Result<PathBuf, crate::MetadataError> {
    let root = root.canonicalize().map_err(crate::MetadataError::Io)?;
    let candidate = root.join(location);
    let resolved = candidate.canonicalize().map_err(|error| {
        crate::MetadataError::Parse(format!(
            "{description} artifact '{}' cannot be opened: {error}",
            candidate.display()
        ))
    })?;
    if !resolved.starts_with(&root) {
        return Err(crate::MetadataError::Parse(format!(
            "{description} artifact '{location}' escapes package root '{}'",
            root.display()
        )));
    }
    if !resolved.is_file() {
        return Err(crate::MetadataError::Parse(format!(
            "{description} artifact '{}' is not a file",
            resolved.display()
        )));
    }
    Ok(resolved)
}

fn validate_package_artifacts(
    workflow: &crate::schema::WorkflowSpec,
    root: &Path,
) -> Result<(), crate::MetadataError> {
    let root = root.canonicalize().map_err(crate::MetadataError::Io)?;
    let mut artifacts = Vec::new();
    for (component, declaration) in &workflow.components {
        match &declaration.implementation {
            crate::schema::ComponentImplementation::Onnx { artifact } => {
                artifacts.push((format!("component '{component}'"), artifact.as_str()));
            }
            crate::schema::ComponentImplementation::Adapter {
                artifact: Some(artifact),
                ..
            } => {
                artifacts.push((
                    format!("adapter component '{component}'"),
                    artifact.as_str(),
                ));
            }
            crate::schema::ComponentImplementation::Adapter { artifact: None, .. }
            | crate::schema::ComponentImplementation::Binding
            | crate::schema::ComponentImplementation::Graph => {}
        }
    }
    for (name, input) in &workflow.inputs {
        if let crate::schema::WorkflowInputSource::Artifact { path } = &input.source {
            artifacts.push((format!("workflow input '{name}'"), path.as_str()));
        }
    }
    for (owner, artifact) in artifacts {
        let candidate = root.join(artifact);
        let resolved = candidate.canonicalize().map_err(|error| {
            crate::MetadataError::Parse(format!(
                "{owner} artifact '{}' cannot be opened: {error}",
                candidate.display()
            ))
        })?;
        if !resolved.starts_with(&root) {
            return Err(crate::MetadataError::Parse(format!(
                "{owner} artifact '{artifact}' escapes package root '{}'",
                root.display()
            )));
        }
        if !resolved.is_file() {
            return Err(crate::MetadataError::Parse(format!(
                "{owner} artifact '{}' is not a file",
                resolved.display()
            )));
        }
    }
    Ok(())
}

/// Load and validate a metadata file's `pipeline` section.
pub fn load_pipeline_spec(path: &Path) -> Result<PipelineSpec, crate::MetadataError> {
    let metadata = load_metadata(path)?;
    let spec = metadata
        .pipeline
        .ok_or_else(|| crate::MetadataError::Parse("metadata has no pipeline section".into()))?;
    crate::validation::validate_pipeline_spec(&spec)
        .map_err(|err| crate::MetadataError::Parse(err.to_string()))?;
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A directory of this test's own, so parallel tests cannot see each
    /// other's sidecars.
    fn metadata_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("metadata-discovery-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the test directory must be created");
        dir
    }

    #[test]
    fn a_directory_without_a_sidecar_has_no_metadata() {
        let dir = metadata_dir("absent");
        assert_eq!(find_metadata_path(&dir), None);
        assert!(
            load_metadata_from_dir(&dir)
                .expect("an absent sidecar is not an error")
                .is_none()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn yaml_wins_over_the_other_spellings_of_the_same_sidecar() {
        let dir = metadata_dir("preference");
        for name in METADATA_FILE_NAMES {
            std::fs::write(dir.join(name), "version: v1\n").unwrap();
        }
        assert_eq!(
            find_metadata_path(&dir),
            Some(dir.join("inference_metadata.yaml")),
            "a package that ships more than one spelling must resolve the same way everywhere"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // A malformed sidecar used to read as an absent one, which is how a model
    // came to run with every declared setting -- context length, chunked
    // prefill, EOS ids, sampling defaults -- quietly ignored.
    #[test]
    fn a_sidecar_that_cannot_be_parsed_is_an_error_not_an_absence() {
        let dir = metadata_dir("malformed");
        std::fs::write(
            dir.join("inference_metadata.yaml"),
            "model: [this is not a mapping",
        )
        .unwrap();

        let error = load_metadata_from_dir(&dir).expect_err("a malformed sidecar must be reported");
        assert!(
            matches!(error, crate::MetadataError::Parse(_)),
            "unexpected error: {error}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn tensor_contract_rank_is_rejected_with_its_full_path_and_required_shape() {
        let document: serde_yaml::Value = serde_yaml::from_str(
            "\
pipeline:
  workflow:
    components:
      decoder:
        ports:
          inputs:
            input_ids:
              dtype: int64
              rank: 2
",
        )
        .expect("test document parses");

        let error = gate_document(&document).expect_err("retired tensor rank must fail closed");
        let message = error.to_string();
        assert!(
            message.contains("pipeline.workflow.components.decoder.ports.inputs.input_ids")
                && message.contains("retired field `rank`")
                && message.contains("provide required `shape` explicitly")
                && message.contains("shape.len()"),
            "unexpected diagnostic: {message}"
        );
    }

    #[test]
    fn tensor_contract_without_shape_is_rejected_with_its_full_path() {
        let document: serde_yaml::Value = serde_yaml::from_str(
            "\
pipeline:
  workflow:
    inputs:
      request.input_ids:
        contract:
          dtype: int64
",
        )
        .expect("test document parses");

        let error = gate_document(&document).expect_err("missing tensor shape must fail closed");
        let message = error.to_string();
        assert!(
            message.contains("pipeline.workflow.inputs.request.input_ids.contract")
                && message.contains("missing required `shape`")
                && message.contains("shape: []")
                && message.contains("independently unconstrained"),
            "unexpected diagnostic: {message}"
        );
    }

    #[test]
    fn compact_state_group_templates_expand_into_canonical_decoder_abi() {
        let yaml = r#"
schema_version: v1
pipeline:
  workflow:
    manifest: {}
    inputs:
      request.input_ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
      request.max_iterations:
        contract: { dtype: int64, shape: [1] }
        role: { kind: runtime, version: "1.0", role: max_iterations }
        source: { kind: request }
        required: false
        default: 16
      package.active:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: true
      package.done:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: false
      package.accepted_len:
        contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 0
      package.state_seed:
        contract: { dtype: float16, shape: [batch, heads, sequence, head_dim], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 0.0
    outputs:
      tokens:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tokens
        stage: pre_adapter
    components:
      decoder:
        implementation: { kind: onnx, artifact: decoder.onnx }
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            logits: { dtype: float16, shape: [batch, sequence, vocab], batch_layout: { kind: request_aligned, axis: 0 } }
          roles: { input_ids: token_ids, logits: logits }
      token_policy:
        implementation: { kind: binding }
        contract: { id: onnx-genai.token-policy, version: "1.0" }
        ports:
          inputs:
            logits: { dtype: float16, shape: [batch, sequence, vocab], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            token: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
            active: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
            done: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
            accepted_len: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
    state:
      active:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        scope: invocation
        initializer: package.active
        recurrence: { kind: invariant }
      done:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        scope: invocation
        initializer: package.done
        recurrence: { kind: invariant }
      accepted_len:
        contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        scope: invocation
        initializer: package.accepted_len
        recurrence: { kind: invariant }
    serving:
      active: active
      done: done
      accepted_len: accepted_len
      state_service:
        groups:
          full_kv:
            kind: full_attention
            sequence_axis: 2
            layout: bnsh
            aliasing: permitted
            port_templates:
              decoder:
                - input: "past_key_values.{layer}.key"
                  output: "present.{layer}.key"
                  role: key
                  contract: { dtype: float16, shape: [batch, heads, sequence, head_dim], batch_layout: { kind: request_aligned, axis: 0 } }
                  initializer: package.state_seed
                  recurrence: { kind: invariant }
                  layers: { kind: explicit, indices: [4, 9, 14] }
                - input: "past_key_values.{layer}.value"
                  output: "present.{layer}.value"
                  role: value
                  contract: { dtype: float16, shape: [batch, heads, sequence, head_dim], batch_layout: { kind: request_aligned, axis: 0 } }
                  initializer: package.state_seed
                  recurrence: { kind: invariant }
                  layers: { kind: explicit, indices: [4, 9, 14] }
    steps:
      - kind: loop
        continue_when: active
        max_iterations: request.max_iterations
        carried:
          - { cell: active, next: body.active }
          - { cell: done, next: body.done }
          - { cell: accepted_len, next: body.accepted_len }
        carried_groups: [full_kv]
        steps:
          - kind: invoke
            component: decoder
            inputs: { input_ids: request.input_ids }
            outputs: { logits: step.logits }
            state_groups: [full_kv]
          - kind: invoke
            component: token_policy
            inputs: { logits: step.logits }
            outputs: { token: step.token, active: body.active, done: body.done, accepted_len: body.accepted_len }
          - kind: emit
            value: step.token
            when: active
            output: tokens
            mode: append
"#;
        let metadata = parse_metadata(yaml, Some("yaml")).expect("compact workflow parses");
        crate::validate_metadata(&metadata).expect("expanded workflow validates");
        let abi = metadata
            .decoder_io()
            .expect("recognizes canonical decoder ABI");
        assert_eq!(
            abi.kv_inputs.as_deref(),
            Some(
                &[
                    "past_key_values.4.key".to_string(),
                    "past_key_values.4.value".to_string(),
                    "past_key_values.9.key".to_string(),
                    "past_key_values.9.value".to_string(),
                    "past_key_values.14.key".to_string(),
                    "past_key_values.14.value".to_string(),
                ][..]
            )
        );
        assert_eq!(
            abi.kv_outputs.as_deref(),
            Some(
                &[
                    "present.4.key".to_string(),
                    "present.4.value".to_string(),
                    "present.9.key".to_string(),
                    "present.9.value".to_string(),
                    "present.14.key".to_string(),
                    "present.14.value".to_string(),
                ][..]
            )
        );
    }

    #[test]
    fn compact_state_group_template_rejects_missing_placeholder_for_multiple_layers() {
        let yaml = r#"
schema_version: v1
pipeline:
  workflow:
    manifest: {}
    inputs:
      package.active: { contract: { dtype: bool, shape: [1] }, role: { kind: opaque }, source: { kind: literal }, required: false, default: true }
      package.done: { contract: { dtype: bool, shape: [1] }, role: { kind: opaque }, source: { kind: literal }, required: false, default: false }
      package.seed: { contract: { dtype: float16, shape: [1, 1, 1, 4] }, role: { kind: opaque }, source: { kind: literal }, required: false, default: 0.0 }
    components:
      decoder: { implementation: { kind: onnx, artifact: d.onnx }, ports: {} }
    serving:
      active: package.active
      done: package.done
      state_service:
        groups:
          kv:
            kind: full_attention
            sequence_axis: 2
            layout: bnsh
            port_templates:
              decoder:
                - input: "past_key"
                  output: "present_key"
                  contract: { dtype: float16, shape: [1, 1, 1, 4] }
                  initializer: package.seed
                  recurrence: { kind: invariant }
                  layers: { kind: range, start: 0, count: 2 }
    steps: []
"#;
        let error = parse_metadata(yaml, Some("yaml"))
            .expect_err("multi-layer template without {layer} must fail closed");
        assert!(error.to_string().contains("{layer}"), "{error}");
    }

    #[test]
    fn compact_state_group_template_rejects_conflicting_input_ports() {
        let yaml = r#"
schema_version: v1
pipeline:
  workflow:
    manifest: {}
    inputs:
      package.seed:
        contract: { dtype: float16, shape: [1, 1, 1, 4] }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 0.0
    outputs: {}
    components:
      decoder:
        implementation: { kind: onnx, artifact: decoder.onnx }
        ports:
          inputs: {}
          outputs: {}
    state: {}
    serving:
      active: package.seed
      done: package.seed
      accepted_len: package.seed
      state_service:
        groups:
          kv:
            kind: full_attention
            sequence_axis: 2
            layout: bnsh
            port_templates:
              decoder:
                - input: "shared_port_{layer}"
                  output: "out_key_{layer}"
                  role: key
                  contract: { dtype: float16, shape: [1, 1, 1, 4] }
                  initializer: package.seed
                  recurrence: { kind: invariant }
                  layers: { kind: range, start: 0, count: 2 }
                - input: "shared_port_{layer}"
                  output: "out_val_{layer}"
                  role: value
                  contract: { dtype: float16, shape: [1, 1, 1, 4] }
                  initializer: package.seed
                  recurrence: { kind: invariant }
                  layers: { kind: range, start: 0, count: 2 }
    steps: []
"#;
        let error = parse_metadata(yaml, Some("yaml"))
            .expect_err("conflicting template input ports must fail closed");
        let msg = error.to_string();
        assert!(
            msg.contains("shared_port_0")
                && msg.contains("kv.value.0000")
                && msg.contains("kv.key.0000"),
            "{msg}"
        );
    }

    #[test]
    fn additional_workflow_expands_port_templates_against_root_components() {
        let yaml = r#"
schema_version: v1
pipeline:
  workflow:
    manifest: {}
    inputs:
      request.input_ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
    outputs:
      logits:
        contract: { dtype: float16, shape: [batch, sequence, vocab], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tensor
        stage: pre_adapter
    components:
      decoder:
        implementation: { kind: onnx, artifact: decoder.onnx }
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            logits: { dtype: float16, shape: [batch, sequence, vocab], batch_layout: { kind: request_aligned, axis: 0 } }
    state: {}
    steps:
      - kind: invoke
        component: decoder
        inputs: { input_ids: request.input_ids }
        outputs: { logits: step.logits }
      - kind: emit
        value: step.logits
        output: logits
        mode: replace
  additional_workflows:
    decode_with_kv:
      manifest: {}
      inputs:
        request.input_ids:
          contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          role: { kind: runtime, version: "1.0", role: prompt_tokens }
          source: { kind: request }
        package.active:
          contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
          role: { kind: opaque }
          source: { kind: literal }
          required: false
          default: true
        package.done:
          contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
          role: { kind: opaque }
          source: { kind: literal }
          required: false
          default: false
        package.accepted_len:
          contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
          role: { kind: opaque }
          source: { kind: literal }
          required: false
          default: 0
        package.seed:
          contract: { dtype: float16, shape: [batch, heads, sequence, head_dim], batch_layout: { kind: request_aligned, axis: 0 } }
          role: { kind: opaque }
          source: { kind: literal }
          required: false
          default: 0.0
      outputs:
        logits:
          contract: { dtype: float16, shape: [batch, sequence, vocab], batch_layout: { kind: request_aligned, axis: 0 } }
          role: tensor
          stage: pre_adapter
      state:
        active:
          contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
          scope: invocation
          initializer: package.active
          recurrence: { kind: invariant }
        done:
          contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
          scope: invocation
          initializer: package.done
          recurrence: { kind: invariant }
        accepted_len:
          contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
          scope: invocation
          initializer: package.accepted_len
          recurrence: { kind: invariant }
      serving:
        active: active
        done: done
        accepted_len: accepted_len
        state_service:
          groups:
            kv:
              kind: full_attention
              sequence_axis: 2
              layout: bnsh
              aliasing: permitted
              port_templates:
                decoder:
                  - input: "past_key_{layer}"
                    output: "present_key_{layer}"
                    role: key
                    contract: { dtype: float16, shape: [batch, heads, sequence, head_dim], batch_layout: { kind: request_aligned, axis: 0 } }
                    initializer: package.seed
                    recurrence: { kind: invariant }
                    layers: { kind: range, start: 0, count: 2 }
      steps:
        - kind: invoke
          component: decoder
          inputs: { input_ids: request.input_ids }
          outputs: { logits: step.logits }
          state_groups: [kv]
        - kind: emit
          value: step.logits
          output: logits
          mode: replace
"#;
        let metadata = parse_metadata(yaml, Some("yaml"))
            .expect("additional workflow expands port_templates against root components");
        let pipeline = metadata.pipeline.as_ref().expect("pipeline");
        let decoder = &pipeline.workflow.components["decoder"];
        assert!(decoder.ports.inputs.contains_key("past_key_0"));
        assert!(decoder.ports.outputs.contains_key("present_key_1"));
        let extra = &pipeline.additional_workflows["decode_with_kv"];
        assert!(extra.components.is_empty());
        assert_eq!(extra.state.len(), 5);
    }
}
