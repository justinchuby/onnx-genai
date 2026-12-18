//! Model directory resolution for Phase 1 runtime loading.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use nxrt_metadata::{InferenceMetadata, PipelineSpec, PreprocessingSpec, load_metadata};
use onnx_model_package::{ModelPackage, SelectionRequest, is_model_package_directory};

#[cfg(test)]
use crate::GraphIo;
use crate::gguf_source::GgufSourceSelection;
use crate::{DataType, GraphIoMetadata, ModelIoError, Result, TensorInfo, TokenizerAsset};

/// The canonical error for a model-load entry point invoked on a path that is
/// not an existing directory. Hoisted to a single definition so the message is
/// structurally one source of truth rather than three copies that merely happen
/// to match today — callers that match on this text match one string.
fn model_dir_missing_err(root: &Path) -> ModelIoError {
    ModelIoError::InvalidArgument(format!(
        "model directory does not exist: {}",
        root.display()
    ))
}

/// Native metadata location discovered before executable payload admission.
#[derive(Debug, Clone)]
pub struct ModelPackageMetadata {
    pub root: PathBuf,
    pub metadata_path: Option<PathBuf>,
}

/// A validated model directory discovered under a parent models directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredModelDirectory {
    pub id: String,
    pub path: PathBuf,
}

/// Scan `dir` for immediate subdirectories that pass [`ModelDirectory::load`].
///
/// Using the actual loader avoids drift between directory discovery and model
/// loading. When no subdirectories validate, the returned error lists every
/// candidate's loader rejection reason so operators can fix near-misses.
pub fn discover_model_directories(dir: &Path) -> Result<Vec<DiscoveredModelDirectory>> {
    let mut found = Vec::new();
    let mut rejected: Vec<String> = Vec::new();
    let entries = std::fs::read_dir(dir).map_err(|source| ModelIoError::Context {
        operation: format!("failed to read models directory '{}'", dir.display()),
        source: Box::new(ModelIoError::Io(source)),
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| ModelIoError::Context {
            operation: format!("directory entry error in '{}'", dir.display()),
            source: Box::new(ModelIoError::Io(source)),
        })?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        if let Err(why) = ModelDirectory::load(&path) {
            rejected.push(format!("  {}: {}", path.display(), why));
            continue;
        }
        let id = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string();
        if id.is_empty() {
            continue;
        }
        found.push(DiscoveredModelDirectory { id, path });
    }
    found.sort_by(|a, b| a.id.cmp(&b.id));
    if found.is_empty() {
        rejected.sort();
        if rejected.is_empty() {
            return Err(ModelIoError::InvalidArgument(format!(
                "no model directories found in '{}': no subdirectories were present",
                dir.display(),
            )));
        }
        return Err(ModelIoError::InvalidArgument(format!(
            "no model directories found in '{}'. Each candidate was rejected by the model loader:\n{}",
            dir.display(),
            rejected.join("\n")
        )));
    }
    Ok(found)
}

/// Resolved files needed to load a single ONNX text-generation model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDirectory {
    pub root: PathBuf,
    pub model_path: PathBuf,
    pub tokenizer_asset: TokenizerAsset,
    /// Optional Phase 1 metadata path. Missing metadata is tolerated.
    pub metadata_path: Option<PathBuf>,
}

impl ModelDirectory {
    /// Resolve `decoder.onnx` (or a single `.onnx` fallback), `tokenizer.json`,
    /// and optional `inference_metadata.{yaml,yml,json}` under `root`.
    pub fn load(root: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_package_selection(root, &SelectionRequest::default())
    }

    /// Resolve a flat model directory or select a variant from an ORT package.
    pub fn load_with_package_selection(
        root: impl AsRef<Path>,
        selection: &SelectionRequest,
    ) -> Result<Self> {
        let root = root.as_ref();
        match open_package_for_selection(root, selection)? {
            Some(package) => Self::load_package(package, selection),
            None => Self::load_flat(root),
        }
    }

    fn load_flat(root: &Path) -> Result<Self> {
        let metadata_path = find_metadata_path(root);
        let metadata = metadata_path.as_deref().map(load_metadata).transpose()
            .map_err(|error| ModelIoError::InvalidArgument(format!(
                "read executable and tokenizer declarations in '{}': {error}; correct the package metadata",
                root.display()
            )))?;
        let resolve = |location: &str| {
            nxrt_metadata::resolve_package_artifact(root, location, "package artifact")
                .map_err(|error| ModelIoError::InvalidArgument(error.to_string()))
        };
        let declared_model = metadata
            .as_ref()
            .and_then(|metadata| metadata.pipeline.as_ref())
            .and_then(|pipeline| {
                let name = nxrt_metadata::classify_workflow(&pipeline.workflow)
                    .contracted_single_decoder()?;
                Some(&pipeline.workflow.components.get(name)?.implementation)
            });
        let model_path = match declared_model {
            Some(nxrt_metadata::ComponentImplementation::Onnx { artifact }) => resolve(artifact)?,
            Some(nxrt_metadata::ComponentImplementation::Graph) => {
                return Err(ModelIoError::InvalidArgument(format!(
                    "package '{}' declares an in-memory decoder graph; load its admitted prepared graph source instead of selecting an unrelated ONNX file",
                    root.display()
                )));
            }
            _ => resolve_model_path(root)?,
        };
        let tokenizer_asset = metadata
            .as_ref()
            .map(|metadata| resolve_declared_tokenizer(metadata, resolve))
            .transpose()?
            .flatten()
            .unwrap_or_else(|| TokenizerAsset::json_file(root.join("tokenizer.json")));
        if !tokenizer_asset.path.is_file() {
            return Err(ModelIoError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "tokenizer source not found: {}; restore the declared asset",
                    tokenizer_asset.path.display()
                ),
            )));
        }

        Ok(Self {
            root: root.to_path_buf(),
            model_path,
            tokenizer_asset,
            metadata_path,
        })
    }

    /// Discover a selected package's native metadata without touching its graph.
    pub fn package_metadata(
        root: &Path,
        selection: &SelectionRequest,
    ) -> Result<Option<ModelPackageMetadata>> {
        let Some(package) = open_package_for_selection(root, selection)? else {
            return Ok(None);
        };
        let name = package
            .manifest()
            .model_component_name()
            .map_err(|error| ModelIoError::InvalidArgument(error.to_string()))?;
        let index = package
            .select_index(name, selection)
            .map_err(|error| ModelIoError::InvalidArgument(error.to_string()))?;
        let root = index.variant_directory().to_path_buf();
        let metadata_path = selected_native_metadata(&index)?;
        Ok(Some(ModelPackageMetadata {
            root,
            metadata_path,
        }))
    }

    fn load_package(package: ModelPackage, selection: &SelectionRequest) -> Result<Self> {
        // A package index can describe variants that are not installed. The
        // selected variant still resolves every reference with the package's
        // confined path checks; validate-all remains an explicit package audit.
        let component_name = package
            .manifest()
            .model_component_name()
            .map_err(|error| ModelIoError::InvalidArgument(error.to_string()))?;
        let index = package
            .select_index(component_name, selection)
            .map_err(|error| ModelIoError::InvalidArgument(error.to_string()))?;
        Self::from_selected_index(&index)
    }

    fn from_selected_index(index: &onnx_model_package::SelectedVariantIndex<'_>) -> Result<Self> {
        let selected = index
            .resolve()
            .map_err(|error| ModelIoError::InvalidArgument(error.to_string()))?;
        let metadata_path = selected_native_metadata(index)?;
        let tokenizer_asset = match declared_tokenizer_from_file(metadata_path.as_deref(), |location| {
            index.resolve_artifact(location).map_err(|error| ModelIoError::InvalidArgument(format!("package tokenizer: {error}")))
        })? {
            Some(asset) => asset,
            None => TokenizerAsset::json_file(index.tokenizer_artifact("tokenizer.json")
                .map_err(|error| ModelIoError::InvalidArgument(format!("resolve selected package tokenizer.json: {error}; restore its declared tokenizer assets")))?),
        };
        Ok(Self {
            root: selected.variant_directory,
            model_path: selected.model_path,
            tokenizer_asset,
            metadata_path,
        })
    }
}

fn declared_tokenizer_from_file(
    metadata_path: Option<&Path>,
    resolve: impl FnMut(&str) -> Result<PathBuf>,
) -> Result<Option<TokenizerAsset>> {
    let Some(path) = metadata_path else {
        return Ok(None);
    };
    let metadata = load_metadata(path).map_err(|error| {
        ModelIoError::InvalidArgument(format!(
            "read tokenizer source declaration in '{}': {error}",
            path.display()
        ))
    })?;
    resolve_declared_tokenizer(&metadata, resolve)
}

fn resolve_declared_tokenizer(
    metadata: &InferenceMetadata,
    mut resolve: impl FnMut(&str) -> Result<PathBuf>,
) -> Result<Option<TokenizerAsset>> {
    let Some(tokenizer) = metadata.package.as_ref().and_then(|p| p.tokenizer.as_ref()) else {
        return Ok(None);
    };
    if tokenizer.artifacts.is_empty() {
        return Ok(None);
    }
    let mut assets = Vec::with_capacity(tokenizer.artifacts.len());
    for artifact in &tokenizer.artifacts {
        assets.push(TokenizerAsset {
            path: resolve(&artifact.location)?,
            format: artifact.format,
        });
    }
    if assets
        .iter()
        .any(|asset| !asset.format.is_standalone_json())
    {
        if assets.len() != 1 {
            return Err(ModelIoError::InvalidArgument("GGUF tokenizer requires exactly one package.tokenizer.artifacts entry; declare the canonical container without competing standalone tokenizer assets".into()));
        }
        return Ok(assets.pop());
    }
    let canonical = assets.iter().find(|asset| asset.path.file_name().is_some_and(|name| name == "tokenizer.json"))
        .or_else(|| (assets.len() == 1).then(|| &assets[0]))
        .ok_or_else(|| ModelIoError::InvalidArgument("package.tokenizer.artifacts must identify one canonical tokenizer.json artifact when multiple standalone tokenizer files are declared".into()))?;
    Ok(Some(canonical.clone()))
}

fn selected_native_metadata(
    index: &onnx_model_package::SelectedVariantIndex<'_>,
) -> Result<Option<PathBuf>> {
    if let Some(path) = index
        .inference_metadata_path()
        .map_err(|error| ModelIoError::InvalidArgument(error.to_string()))?
    {
        return Ok(Some(path));
    }
    for name in nxrt_metadata::METADATA_FILE_NAMES {
        if let Some(path) = index
            .optional_adjacent_file(name)
            .map_err(|error| ModelIoError::InvalidArgument(error.to_string()))?
        {
            return Ok(Some(path));
        }
    }
    Ok(None)
}

fn open_package_for_selection(
    root: &Path,
    selection: &SelectionRequest,
) -> Result<Option<ModelPackage>> {
    if !root.is_dir() {
        return Err(model_dir_missing_err(root));
    }
    if is_model_package_directory(root)
        || selection.variant.is_some() && root.join("manifest.json").is_file()
    {
        return ModelPackage::open(root)
            .map(Some)
            .map_err(|error| ModelIoError::InvalidArgument(error.to_string()));
    }
    if let Some(variant) = &selection.variant {
        return Err(ModelIoError::InvalidArgument(format!(
            "variant {variant:?} requires a model package manifest.json in {}; publish an explicit package variant or omit the variant selector for a flat model directory",
            root.display()
        )));
    }
    Ok(None)
}

/// Bytes the model's weights actually occupy.
///
/// ONNX keeps large initializers in a sibling *external data* file rather than
/// inside the `.onnx` protobuf, so the graph file alone understates a model's
/// weights by orders of magnitude — a 2 GB model can have a 300 KB `.onnx`.
/// The sibling is found by the ecosystem's file-naming convention
/// (`<model>.onnx.data`, `<model>.onnx_data`, …), which is a property of the
/// ONNX format, not of any model family.
///
/// **File size is only an upper bound.** An external-data file can contain
/// regions no initializer references — most commonly when a re-export appends
/// fresh tensors without truncating the original, orphaning a prefix. One local
/// export was exactly 50% dead space, so reporting file size told the runtime it
/// had 2.00x more weights than it did, and every budget, fits/doesn't-fit and
/// residency decision derived from that number was skewed (#853). So this parses
/// the graph and sums what the initializers actually reference. Admission and
/// decoding errors propagate; they never become a rough file-size estimate.
///
/// Reads the graph protobuf (a few MB even for tens of GB of weights) plus
/// directory metadata; it never opens the weight blobs themselves.
pub fn model_weight_bytes(model_path: &Path, limits: &nxrt_loader::OnnxLoadLimits) -> Result<u64> {
    let file_total = model_weight_file_bytes(model_path);
    let bytes = nxrt_loader::read_model_binary(model_path, limits).map_err(|error| {
        ModelIoError::InvalidArgument(format!(
            "inspect model weight bytes '{}': {error}",
            model_path.display()
        ))
    })?;
    let model = nxrt_loader::proto::decode_model(&bytes, limits).map_err(|error| {
        ModelIoError::InvalidArgument(format!(
            "decode model weight bytes '{}': {error}",
            model_path.display()
        ))
    })?;
    let referenced = nxrt_loader::weights::referenced_weight_bytes(&model);
    let graph_bytes = std::fs::metadata(model_path)
        .map(|meta| meta.len())
        .unwrap_or(0);
    // The graph file is charged whole (it carries inline payloads plus the
    // protobuf itself); only the external blobs are narrowed to what is
    // referenced.
    let total = graph_bytes.saturating_add(referenced.external);
    // A materially oversized external blob is a defective export. Paying for it
    // silently in budget decisions, disk, and page cache is worse than saying so.
    if file_total > total && total > 0 {
        let waste = file_total - total;
        if waste.saturating_mul(10) > file_total {
            tracing::warn!(
                model = %model_path.display(),
                file_bytes = file_total,
                referenced_bytes = total,
                unreferenced_bytes = waste,
                "external data contains unreferenced regions; using referenced bytes as the \
                 weight total. Repacking the export would reclaim this on disk"
            );
        }
    }
    Ok(total)
}

/// Estimate on-disk input bytes for coarse, pre-load admission. This does not
/// parse headers, validate shard completeness, or predict resident memory.
/// An ordinary file contributes its size; a numbered split includes regular
/// canonical siblings. Directories count regular files in the first two
/// levels. Symlink entries and unavailable metadata do not contribute.
pub fn estimate_local_model_bytes(path: &Path) -> u64 {
    let Some(meta) = model_estimate_metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return estimate_gguf_sibling_bytes(path, meta.len());
    }
    if meta.is_dir() {
        return estimate_directory_bytes(path, 2);
    }
    0
}

/// Estimate the explicitly selected primary GGUF source without guessing its
/// role membership from sibling names. Missing members do not contribute;
/// loading still validates the complete group.
pub fn estimate_gguf_source_bytes(source: &GgufSourceSelection) -> u64 {
    match source {
        GgufSourceSelection::Discover(path) => estimate_local_model_bytes(path),
        GgufSourceSelection::Exact(files) => files
            .members()
            .iter()
            .filter_map(|path| {
                let meta = model_estimate_metadata(path)?;
                meta.is_file().then_some(meta.len())
            })
            .fold(0, u64::saturating_add),
    }
}

fn model_estimate_metadata(path: &Path) -> Option<std::fs::Metadata> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => Some(meta),
        Err(error) => {
            tracing::debug!(source = %path.display(), %error, "cannot estimate local model bytes");
            None
        }
    }
}

fn estimate_gguf_sibling_bytes(path: &Path, bytes: u64) -> u64 {
    use nxrt_loader::gguf_split_filename;

    let Some((prefix, index, count)) = path
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(gguf_split_filename)
    else {
        return bytes;
    };
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let Ok(entries) = std::fs::read_dir(parent) else {
        return bytes;
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            let (sibling, member, size) = gguf_split_filename(name.to_str()?)?;
            if sibling != prefix || size != count || member == index {
                return None;
            }
            regular_file_bytes(&entry)
        })
        .fold(bytes, u64::saturating_add)
}

fn regular_file_bytes(entry: &std::fs::DirEntry) -> Option<u64> {
    let meta = entry.metadata().ok()?;
    meta.is_file().then_some(meta.len())
}

fn estimate_directory_bytes(dir: &Path, depth: usize) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let meta = entry.metadata().ok()?;
            if meta.is_file() {
                Some(meta.len())
            } else if meta.is_dir() && depth > 1 {
                Some(estimate_directory_bytes(&entry.path(), depth - 1))
            } else {
                None
            }
        })
        .fold(0, u64::saturating_add)
}

/// On-disk size of the graph file plus its external-data siblings.
///
/// Physical comparison used only to report unreferenced export bytes after a
/// successful admitted parse; it cannot replace a failed model inspection.
fn model_weight_file_bytes(model_path: &Path) -> u64 {
    let Some(file_name) = model_path.file_name().and_then(|name| name.to_str()) else {
        return 0;
    };
    let graph_bytes = std::fs::metadata(model_path)
        .map(|meta| meta.len())
        .unwrap_or(0);
    let Some(directory) = model_path.parent() else {
        return graph_bytes;
    };
    let Ok(entries) = std::fs::read_dir(directory) else {
        return graph_bytes;
    };
    // External data is named after the graph file it belongs to, so a directory
    // holding several models still attributes each blob to the right one.
    let external: u64 = entries
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().to_str()?.to_string();
            let is_external =
                name != file_name && name.starts_with(file_name) && !name.ends_with(".onnx");
            is_external.then(|| entry.metadata().ok()).flatten()
        })
        .filter(|meta| meta.is_file())
        .map(|meta| meta.len())
        .sum();
    graph_bytes.saturating_add(external)
}

/// Resolved tokenizer sources for a pipeline model directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineTokenizerAssets {
    pub shared: Option<TokenizerAsset>,
    pub per_component: BTreeMap<String, TokenizerAsset>,
}

impl PipelineTokenizerAssets {
    /// Return a component-specific tokenizer source, falling back to the shared tokenizer.
    pub fn for_component(&self, component: &str) -> Option<&TokenizerAsset> {
        self.per_component.get(component).or(self.shared.as_ref())
    }
}

/// Resolved files for a generalized multi-model pipeline directory.
#[derive(Debug, Clone)]
pub struct PipelineModelDirectory {
    pub root: PathBuf,
    /// Native inference metadata path, when the package provides one.
    pub metadata_path: Option<PathBuf>,
    pub spec: PipelineSpec,
    /// Package-level adapter catalog and request-selection ABI.
    pub adapters: Option<nxrt_metadata::AdapterServiceContract>,
    /// The package's parsed inference metadata.
    ///
    /// Resolving the directory already reads and validates this file, so every
    /// setting it declares -- context length, chunked prefill, EOS ids,
    /// sampling defaults -- is served from here rather than re-read. A reader
    /// that re-opened the file could disagree with the spec built beside it,
    /// and a reader that swallowed the parse error would silently see a model
    /// that declares nothing.
    pub metadata: Option<InferenceMetadata>,
    /// Typed preprocessing declared by native metadata.
    pub preprocessing: Option<PreprocessingSpec>,
    pub model_paths: BTreeMap<String, PathBuf>,
    pub tokenizer_assets: PipelineTokenizerAssets,
}

impl PipelineModelDirectory {
    /// Resolve a pipeline only when the package structurally declares one.
    ///
    /// Only native inference metadata declares an executable workflow.
    pub fn load_if_declared(
        root: impl AsRef<Path>,
        limits: &nxrt_loader::OnnxLoadLimits,
    ) -> Result<Option<Self>> {
        Self::load_if_declared_with_selection(root, &SelectionRequest::default(), limits)
    }

    /// Discover the workflow belonging to the selected package variant.
    pub fn load_if_declared_with_selection(
        root: impl AsRef<Path>,
        selection: &SelectionRequest,
        limits: &nxrt_loader::OnnxLoadLimits,
    ) -> Result<Option<Self>> {
        let original_root = root.as_ref();
        let package = open_package_for_selection(original_root, selection)?;
        let index = package
            .as_ref()
            .map(|package| {
                let name = package.manifest().model_component_name()?;
                package.select_index(name, selection)
            })
            .transpose()
            .map_err(|error| ModelIoError::InvalidArgument(error.to_string()))?;
        let selected_root = index
            .as_ref()
            .map(|index| index.variant_directory().to_path_buf());
        let root = selected_root.as_deref().unwrap_or(original_root);
        let metadata_path = match &index {
            Some(index) => selected_native_metadata(index)?,
            None => find_metadata_path(root),
        };
        if let Some(metadata_path) = metadata_path {
            let metadata = load_metadata(&metadata_path)
                .map_err(|error| ModelIoError::InvalidArgument(error.to_string()))?;
            return if metadata.pipeline.is_some() {
                Self::load_with_metadata_preflight_and_selection(
                    original_root,
                    selection,
                    |_| Ok(()),
                    limits,
                )
                .map(Some)
            } else {
                Ok(None)
            };
        }
        Ok(None)
    }

    /// Resolve the validated pipeline spec and all referenced model/tokenizer files.
    pub fn load(root: impl AsRef<Path>, limits: &nxrt_loader::OnnxLoadLimits) -> Result<Self> {
        Self::load_with_metadata_preflight(root, |_| Ok(()), limits)
    }

    /// Resolve a pipeline after a caller-owned runtime admission check.
    ///
    /// The callback receives parsed, semantically validated metadata before any
    /// component artifact is resolved or inspected. Runtime layers use this to
    /// reject contracts they cannot dispatch without first touching models,
    /// sessions, or mutable execution state.
    pub fn load_with_metadata_preflight(
        root: impl AsRef<Path>,
        preflight: impl FnOnce(&InferenceMetadata) -> Result<()>,
        limits: &nxrt_loader::OnnxLoadLimits,
    ) -> Result<Self> {
        Self::load_with_metadata_preflight_and_selection(
            root,
            &SelectionRequest::default(),
            preflight,
            limits,
        )
    }

    /// Resolve only the selected workflow with the same admission callback.
    pub fn load_with_metadata_preflight_and_selection(
        root: impl AsRef<Path>,
        selection: &SelectionRequest,
        preflight: impl FnOnce(&InferenceMetadata) -> Result<()>,
        limits: &nxrt_loader::OnnxLoadLimits,
    ) -> Result<Self> {
        let original_root = root.as_ref();
        let package = open_package_for_selection(original_root, selection)?;
        let index = package
            .as_ref()
            .map(|package| {
                let name = package.manifest().model_component_name()?;
                package.select_index(name, selection)
            })
            .transpose()
            .map_err(|error| ModelIoError::InvalidArgument(error.to_string()))?;
        let selected_root = index
            .as_ref()
            .map(|index| index.variant_directory().to_path_buf());
        let root = selected_root.as_deref().unwrap_or(original_root);
        let metadata_path = match &index {
            Some(index) => selected_native_metadata(index)?,
            None => find_metadata_path(root),
        };
        let metadata_path = metadata_path.ok_or_else(|| ModelIoError::InvalidArgument(format!(
            "pipeline package '{}' must contain inference_metadata.yaml or inference_metadata.json with pipeline.workflow",root.display())))?;
        let metadata = load_metadata(&metadata_path)
            .map_err(|err| ModelIoError::InvalidArgument(err.to_string()))?;
        let spec = metadata.pipeline.clone().ok_or_else(|| {
            ModelIoError::InvalidArgument("metadata has no pipeline section".to_string())
        })?;
        nxrt_metadata::validate_metadata(&metadata).map_err(|errors| {
            ModelIoError::InvalidArgument(format!(
                "Invalid inference metadata: {}",
                errors.join("; ")
            ))
        })?;
        preflight(&metadata)?;
        let selected = index
            .as_ref()
            .map(ModelDirectory::from_selected_index)
            .transpose()?;
        let preprocessing = metadata.preprocessing.clone();
        let adapters = metadata.adapters.clone();

        let resolve_artifact = |reference: &str, field: &str| -> Result<PathBuf> {
            match &index {
                Some(index) => index
                    .resolve_artifact(reference)
                    .map_err(|error| ModelIoError::InvalidArgument(format!("{field}: {error}"))),
                None => resolve_relative_file(root, reference, field),
            }
        };
        let mut model_paths = BTreeMap::new();
        for (name, component) in &spec.workflow.components {
            match &component.implementation {
                nxrt_metadata::ComponentImplementation::Graph => {
                    return Err(ModelIoError::InvalidArgument(format!(
                        "workflow component '{name}' requires an admitted in-memory graph source; load its prepared model product rather than a file-only package directory"
                    )));
                }
                nxrt_metadata::ComponentImplementation::Onnx { artifact } => {
                    model_paths.insert(
                        name.clone(),
                        resolve_artifact(artifact, "workflow ONNX component")?,
                    );
                }
                nxrt_metadata::ComponentImplementation::Adapter {
                    artifact: Some(artifact),
                    ..
                } => {
                    let _ = resolve_artifact(artifact, "workflow adapter artifact")?;
                }
                nxrt_metadata::ComponentImplementation::Adapter { artifact: None, .. }
                | nxrt_metadata::ComponentImplementation::Binding => {}
            }
        }

        if let Some(selected) = &selected
            && let Some(decoder) =
                nxrt_metadata::classify_workflow(&spec.workflow).contracted_single_decoder()
            && model_paths
                .get(decoder)
                .is_some_and(|path| path != &selected.model_path)
        {
            return Err(ModelIoError::InvalidArgument(format!(
                "selected model-package graph '{}' conflicts with workflow decoder {decoder:?} artifact '{}'; declare the same canonical executable graph in the manifest and workflow",
                selected.model_path.display(),
                model_paths[decoder].display()
            )));
        }

        let shared_tokenizer = resolve_declared_tokenizer(&metadata, |location| match &index {
            Some(index) => index.resolve_artifact(location).map_err(|error| {
                ModelIoError::InvalidArgument(format!("package tokenizer: {error}"))
            }),
            None => nxrt_metadata::resolve_package_artifact(root, location, "package tokenizer")
                .map_err(|error| ModelIoError::InvalidArgument(error.to_string())),
        })?
        .or_else(|| {
            selected
                .as_ref()
                .map(|selected| selected.tokenizer_asset.clone())
        })
        .or_else(|| {
            let path = root.join("tokenizer.json");
            path.is_file().then(|| TokenizerAsset::json_file(path))
        });
        if let (Some(selected), Some(shared)) = (&selected, &shared_tokenizer)
            && (shared.path.canonicalize()? != selected.tokenizer_asset.path.canonicalize()?
                || shared.format != selected.tokenizer_asset.format)
        {
            return Err(ModelIoError::InvalidArgument(format!(
                "selected model-package tokenizer '{}' conflicts with workflow tokenizer '{}'; declare one canonical source and format in both contracts",
                selected.tokenizer_asset.path.display(),
                shared.path.display()
            )));
        }
        let tokenizer_assets = PipelineTokenizerAssets {
            shared: shared_tokenizer,
            per_component: BTreeMap::new(),
        };

        crate::pipeline_admission::validate_pipeline_admission(
            &spec,
            &model_paths,
            metadata.speculative.as_ref(),
            limits,
        )?;

        Ok(Self {
            root: root.to_path_buf(),
            metadata_path: Some(metadata_path),
            spec,
            adapters,
            metadata: Some(metadata),
            preprocessing,
            model_paths,
            tokenizer_assets,
        })
    }
}

/// Read only a component's declared graph I/O — input/output tensor names,
/// dtypes, and shapes — from an ONNX model file, without building an ORT session
/// or materializing external weights. Dynamic axes are represented as `-1`, the
/// same convention [`TensorInfo`] uses for an ORT session's declared I/O.
pub fn graph_io_from_model_path(
    path: &Path,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<GraphIoMetadata> {
    graph_io_from_model_path_filtered(path, None, None, limits)
}

/// Admit and inspect an ONNX graph buffer without creating a temporary
/// model file, loading an execution provider, or materializing its weights.
/// The caller retains responsibility for the buffer's allocation lifetime.
pub fn graph_io_from_model_bytes(
    bytes: &[u8],
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<GraphIoMetadata> {
    let ports = nxrt_loader::declared_graph_ports(bytes, limits).map_err(|error| {
        ModelIoError::InvalidArgument(format!(
            "inspect ONNX <in-memory graph> for graph I/O: {error}"
        ))
    })?;
    graph_io_from_declared_ports(&ports, None, None)
}

/// Inspect actual in-memory graph I/O without encoding ONNX or creating a session.
///
/// `onnx_std::ir` is the canonical `nxrt_ir` reexport. Ordinary inputs
/// exclude initializer defaults, matching the declaration-only file/byte APIs.
/// Static extents must fit TensorInfo's i64 contract; symbolic axes project to
/// -1. Unknown rank/type is an error, never an invented scalar or boolean dtype.
pub fn graph_io_from_ir(graph: &onnx_std::ir::Graph) -> Result<GraphIoMetadata> {
    let ports = |ids: &[onnx_std::ir::ValueId], regular_inputs: bool| -> Result<Vec<TensorInfo>> {
        let mut output = Vec::new();
        output.try_reserve_exact(ids.len()).map_err(|error| {
            ModelIoError::InvalidArgument(format!(
                "reserve in-memory graph I/O inventory: {error}; reduce the declared port count"
            ))
        })?;
        for &id in ids {
            let value = graph.try_value(id).ok_or_else(|| {
                ModelIoError::InvalidArgument(format!(
                    "in-memory graph I/O references absent value {id:?}; repair the graph interface"
                ))
            })?;
            if regular_inputs && graph.is_initializer(id) {
                continue;
            }
            let name = value.name.as_ref().filter(|name| !name.is_empty()).ok_or_else(|| ModelIoError::InvalidArgument(format!("in-memory graph I/O value {id:?} has no nonempty port name; name its declared interface")))?;
            let dtype = value.tensor_dtype().ok_or_else(|| ModelIoError::InvalidArgument(format!("graph I/O '{name}' has unknown or non-tensor dtype; declare its dense tensor element type")))?;
            let dtype = onnx_elem_type_to_data_type(dtype.to_onnx(), name)?;
            let dimensions = value.tensor_shape().ok_or_else(|| ModelIoError::InvalidArgument(format!("graph I/O '{name}' has unknown rank; declare a tensor shape (an empty shape denotes a scalar)")))?;
            let shape = dimensions.iter().map(|dimension| match dimension {
                onnx_std::ir::Dim::Static(extent) => i64::try_from(*extent).map_err(|_| ModelIoError::InvalidArgument(format!("graph I/O '{name}' static dimension {extent} exceeds i64; reduce the declared extent"))),
                onnx_std::ir::Dim::Symbolic(_) => Ok(-1),
            }).collect::<Result<Vec<_>>>()?;
            output.push(TensorInfo {
                name: name.clone(),
                dtype,
                shape,
            });
        }
        Ok(output)
    };
    Ok(GraphIoMetadata::new(
        ports(graph.inputs(), true)?,
        ports(graph.outputs(), false)?,
    ))
}

/// Read only the named graph ports needed by a caller.
///
/// Unlike [`graph_io_from_model_path`], unrelated non-dense declarations are
/// not converted to runtime tensor types. A selected port reports its own
/// unsupported type.
pub fn graph_io_from_model_path_for_names(
    path: &Path,
    input_names: &[String],
    output_names: &[String],
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<GraphIoMetadata> {
    let inputs = input_names
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    let outputs = output_names
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    graph_io_from_model_path_filtered(path, Some((&inputs, &outputs)), None, limits)
}

/// Read declared KV pairs without inspecting unrelated graph ports.
///
/// Some exported models omit type metadata on graph outputs even though their
/// paired past inputs are fully typed. An untyped present output inherits its
/// paired past input's tensor metadata; an explicitly non-tensor present output
/// remains an unsupported KV error.
pub fn graph_io_from_model_path_for_kv_pairs(
    path: &Path,
    input_names: &[String],
    output_names: &[String],
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<GraphIoMetadata> {
    if input_names.len() != output_names.len() {
        return Err(ModelIoError::InvalidArgument(format!(
            "KV input/output mapping length mismatch: {} inputs, {} outputs",
            input_names.len(),
            output_names.len()
        )));
    }
    let inputs = input_names
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    let outputs = output_names
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    let output_fallbacks = output_names
        .iter()
        .zip(input_names)
        .map(|(output, input)| (output.as_str(), input.as_str()))
        .collect::<HashMap<_, _>>();
    graph_io_from_model_path_filtered(
        path,
        Some((&inputs, &outputs)),
        Some(&output_fallbacks),
        limits,
    )
}

fn graph_io_from_model_path_filtered(
    path: &Path,
    selected_names: Option<(&HashSet<&str>, &HashSet<&str>)>,
    untyped_output_fallbacks: Option<&HashMap<&str, &str>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<GraphIoMetadata> {
    let ports = nxrt_loader::read_declared_graph_ports(path, limits).map_err(|error| {
        ModelIoError::InvalidArgument(format!(
            "inspect ONNX '{}' for graph I/O: {error}",
            path.display()
        ))
    })?;
    graph_io_from_declared_ports(&ports, selected_names, untyped_output_fallbacks)
}

fn graph_io_from_declared_ports(
    graph: &nxrt_loader::DeclaredGraphPorts,
    selected_names: Option<(&HashSet<&str>, &HashSet<&str>)>,
    untyped_output_fallbacks: Option<&HashMap<&str, &str>>,
) -> Result<GraphIoMetadata> {
    // Preserve ORT's regular-input policy. The shared declaration reader itself
    // retains initializer inputs, including their possible override semantics.
    let inputs = graph
        .inputs
        .iter()
        .filter(|port| !port.has_initializer)
        .filter(|value_info| {
            selected_names.is_none_or(|(inputs, _)| inputs.contains(value_info.name.as_str()))
        })
        .map(declared_port_to_tensor_info)
        .collect::<Result<Vec<_>>>()?;
    let outputs = graph
        .outputs
        .iter()
        .filter(|value_info| {
            selected_names.is_none_or(|(_, outputs)| outputs.contains(value_info.name.as_str()))
        })
        .map(|value_info| {
            if value_info
                .declared_type
                .as_ref()
                .and_then(|ty| ty.value.as_ref())
                .is_none()
                && let Some(input_name) = untyped_output_fallbacks
                    .and_then(|fallbacks| fallbacks.get(value_info.name.as_str()))
            {
                let mut info = inputs
                    .iter()
                    .find(|info| info.name == *input_name)
                    .cloned()
                    .ok_or_else(|| {
                        ModelIoError::InvalidArgument(format!(
                            "declared KV output '{}' has no type metadata and its paired input \
                             '{}' is unavailable",
                            value_info.name, input_name
                        ))
                    })?;
                info.name = value_info.name.clone();
                return Ok(info);
            }
            declared_port_to_tensor_info(value_info)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(GraphIoMetadata::new(inputs, outputs))
}

fn declared_port_to_tensor_info(value_info: &nxrt_loader::DeclaredPort) -> Result<TensorInfo> {
    use nxrt_loader::proto::onnx::{tensor_shape_proto, type_proto};

    let tensor_type = match value_info
        .declared_type
        .as_ref()
        .and_then(|ty| ty.value.as_ref())
    {
        Some(type_proto::Value::TensorType(tensor_type)) => tensor_type,
        _ => {
            return Err(ModelIoError::InvalidArgument(format!(
                "graph I/O '{}' is not a dense tensor type",
                value_info.name
            )));
        }
    };
    let dtype = onnx_elem_type_to_data_type(tensor_type.elem_type, &value_info.name)?;
    let declared_shape = tensor_type.shape.as_ref().ok_or_else(|| {
        ModelIoError::InvalidArgument(format!(
            "graph I/O '{}' has unknown rank; declare a tensor shape (an empty shape denotes a scalar)",
            value_info.name
        ))
    })?;
    // TensorInfo is the runtime's explicitly lossy projection: symbolic, unset
    // and negative axes become -1. The shared declaration remains unchanged.
    let shape = declared_shape
        .dim
        .iter()
        .map(|dim| match dim.value.as_ref() {
            Some(tensor_shape_proto::dimension::Value::DimValue(value)) if *value >= 0 => *value,
            _ => -1,
        })
        .collect();
    Ok(TensorInfo {
        name: value_info.name.clone(),
        dtype,
        shape,
    })
}

/// Map an ONNX `TensorProto.DataType` code to a [`DataType`], erroring on codes
/// the runtime does not model as a dense tensor element type.
fn onnx_elem_type_to_data_type(elem_type: i32, name: &str) -> Result<DataType> {
    Ok(match elem_type {
        1 => DataType::Float32,
        2 => DataType::Uint8,
        3 => DataType::Int8,
        4 => DataType::Uint16,
        5 => DataType::Int16,
        6 => DataType::Int32,
        7 => DataType::Int64,
        9 => DataType::Bool,
        10 => DataType::Float16,
        12 => DataType::Uint32,
        13 => DataType::Uint64,
        16 => DataType::BFloat16,
        17 => DataType::Float8E4M3FN,
        19 => DataType::Float8E5M2,
        other => {
            return Err(ModelIoError::InvalidArgument(format!(
                "graph I/O '{name}' uses unsupported ONNX tensor element type {other}"
            )));
        }
    })
}

fn resolve_model_path(root: &Path) -> Result<PathBuf> {
    // Prefer a conventionally named decoder, in either binary or textproto form.
    for candidate in ["decoder.onnx", "decoder.onnx.textproto"] {
        let path = root.join(candidate);
        if path.is_file() {
            return Ok(path);
        }
    }

    let mut onnx_files = std::fs::read_dir(root)?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_file() && is_onnx_model_file(path))
        .collect::<Vec<_>>();
    onnx_files.sort();
    prefer_binary_onnx_twins(&mut onnx_files);

    match onnx_files.as_slice() {
        [only] => Ok(only.clone()),
        [] => Err(ModelIoError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("no .onnx model found in {}", root.display()),
        ))),
        many => Err(ModelIoError::InvalidArgument(format!(
            "multiple .onnx files found in {}; expected decoder.onnx or exactly one .onnx file: {:?}",
            root.display(),
            many
        ))),
    }
}

fn prefer_binary_onnx_twins(paths: &mut Vec<PathBuf>) {
    let binary_paths = paths
        .iter()
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("onnx"))
        })
        .cloned()
        .collect::<BTreeSet<_>>();

    paths.retain(|path| {
        path.extension()
            .is_none_or(|extension| !extension.eq_ignore_ascii_case("textproto"))
            || !binary_paths.contains(&path.with_extension(""))
    });
}

/// Whether `path` names an ONNX model file: a binary `*.onnx` or a git-friendly
/// ONNX protobuf TextFormat `*.onnx.textproto`.
fn is_onnx_model_file(path: &Path) -> bool {
    match path.extension().and_then(|ext| ext.to_str()) {
        Some(ext) if ext.eq_ignore_ascii_case("onnx") => true,
        Some(ext) if ext.eq_ignore_ascii_case("textproto") => path
            .file_stem()
            .and_then(|stem| Path::new(stem).extension())
            .is_some_and(|inner| inner.eq_ignore_ascii_case("onnx")),
        _ => false,
    }
}

#[cfg(test)]
mod model_package_tests {
    use super::*;

    #[test]
    fn package_directory_resolves_selected_model_and_shared_tokenizer() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../onnx-model-package/tests/fixtures/valid-package")
            .canonicalize()
            .unwrap();
        let selection = SelectionRequest {
            execution_provider: Some("CPUExecutionProvider".to_string()),
            precision: Some("float32".to_string()),
            ..Default::default()
        };
        let directory = ModelDirectory::load_with_package_selection(&root, &selection).unwrap();
        assert_eq!(
            directory.model_path,
            root.join("cpu-fp32/model.onnx.textproto")
        );
        assert_eq!(
            directory.tokenizer_asset.path,
            root.join(format!(
                "shared_assets/sha256-{}/tokenizer.json",
                "a".repeat(64)
            ))
        );
    }

    #[test]
    fn selected_package_variant_does_not_require_uninstalled_variants() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("installed")).unwrap();
        std::fs::write(root.path().join("installed/model.onnx"), b"graph").unwrap();
        std::fs::write(root.path().join("installed/tokenizer.json"), b"{}").unwrap();
        let index = serde_json::json!({"schema_version":"1.0","components":{"model":{
            "component_name":"model","variants":{
                "selected":{"variant_directory":"installed","executor_info":{"nxrt":{"model_file":"model.onnx"}}},
                "other":{"variant_directory":"not-installed","executor_info":{"nxrt":{"model_file":"model.onnx"}}}
            }
        }}});
        std::fs::write(
            root.path().join("manifest.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();
        let selected = ModelDirectory::load_with_package_selection(
            root.path(),
            &SelectionRequest::named("selected"),
        )
        .unwrap();
        assert_eq!(
            selected.model_path,
            root.path()
                .canonicalize()
                .unwrap()
                .join("installed/model.onnx")
        );
        let error = ModelDirectory::load_with_package_selection(
            root.path(),
            &SelectionRequest::named("other"),
        )
        .unwrap_err();
        assert!(error.to_string().contains("not-installed"), "{error}");
        // A full package audit still requires every declared variant.
        assert!(ModelPackage::open(root.path()).unwrap().validate().is_err());
    }

    #[test]
    fn selected_package_workflow_admission_precedes_missing_graph_and_tokenizer_checks() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("selected")).unwrap();
        let metadata = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine/inference_metadata.yaml");
        std::fs::copy(
            metadata,
            root.path().join("selected/inference_metadata.yaml"),
        )
        .unwrap();
        let manifest = serde_json::json!({"schema_version":"1.0","components":{"model":{
            "component_name":"model","variants":{"selected":{"variant_directory":"selected","executor_info":{"nxrt":{
                "model_file":"missing-model.onnx","tokenizer":"missing-tokenizer","inference_metadata":"inference_metadata.yaml"
            }}}}
        }}});
        std::fs::write(
            root.path().join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        let selection = SelectionRequest::named("selected");
        let discovered = ModelDirectory::package_metadata(root.path(), &selection)
            .unwrap()
            .unwrap();
        assert!(
            discovered
                .metadata_path
                .unwrap()
                .ends_with("selected/inference_metadata.yaml")
        );
        let mut called = false;
        let error = PipelineModelDirectory::load_with_metadata_preflight_and_selection(
            root.path(),
            &selection,
            |_| {
                called = true;
                Err(ModelIoError::InvalidArgument(
                    "intentional preflight refusal".into(),
                ))
            },
            &nxrt_loader::OnnxLoadLimits::default(),
        )
        .unwrap_err();
        assert!(called);
        assert!(
            error.to_string().contains("intentional preflight refusal"),
            "{error}"
        );
        let error = PipelineModelDirectory::load_with_metadata_preflight_and_selection(
            root.path(),
            &selection,
            |_| Ok(()),
            &nxrt_loader::OnnxLoadLimits::default(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("missing-model.onnx"), "{error}");
        assert!(ModelDirectory::load_with_package_selection(root.path(), &selection).is_err());
    }

    #[test]
    fn manifest_graph_must_agree_with_the_contracted_workflow_decoder() {
        let root = tempfile::tempdir().unwrap();
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
        std::fs::create_dir(root.path().join("selected")).unwrap();
        for file in [
            "inference_metadata.yaml",
            "tokenizer.json",
            "model.onnx.textproto",
        ] {
            std::fs::copy(fixture.join(file), root.path().join("selected").join(file)).unwrap();
        }
        std::fs::write(
            root.path().join("selected/other.onnx"),
            b"not the workflow graph",
        )
        .unwrap();
        let manifest = serde_json::json!({"schema_version":"1.0","components":{"model":{
            "component_name":"model","variants":{"selected":{"variant_directory":"selected","executor_info":{"nxrt":{
                "model_file":"other.onnx","inference_metadata":"inference_metadata.yaml"
            }}}}
        }}});
        std::fs::write(
            root.path().join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        let error = PipelineModelDirectory::load_with_metadata_preflight_and_selection(
            root.path(),
            &SelectionRequest::named("selected"),
            |_| Ok(()),
            &nxrt_loader::OnnxLoadLimits::default(),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("conflicts with workflow decoder"),
            "{error}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn selected_composed_workflow_rejects_symlinked_graphs_outside_the_package() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decision");
        std::fs::create_dir(root.path().join("selected")).unwrap();
        for file in ["tokenizer.json", "model.onnx.textproto"] {
            std::fs::copy(fixture.join(file), root.path().join("selected").join(file)).unwrap();
        }
        std::fs::copy(
            fixture.join("model.onnx.textproto"),
            outside.path().join("outside.onnx.textproto"),
        )
        .unwrap();
        std::os::unix::fs::symlink(
            outside.path().join("outside.onnx.textproto"),
            root.path().join("selected/escaping.onnx.textproto"),
        )
        .unwrap();
        let mut metadata: serde_json::Value = serde_yaml::from_str(
            &std::fs::read_to_string(fixture.join("inference_metadata.yaml")).unwrap(),
        )
        .unwrap();
        metadata["pipeline"]["workflow"]["components"]["classifier"]["implementation"]["artifact"] =
            serde_json::json!("escaping.onnx.textproto");
        std::fs::write(
            root.path().join("selected/inference_metadata.yaml"),
            serde_yaml::to_string(&metadata).unwrap(),
        )
        .unwrap();
        let manifest = serde_json::json!({"schema_version":"1.0","components":{"model":{
            "component_name":"model","variants":{"selected":{"variant_directory":"selected","executor_info":{"nxrt":{
                "model_file":"model.onnx.textproto","inference_metadata":"inference_metadata.yaml"
            }}}}
        }}});
        std::fs::write(
            root.path().join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        let error = PipelineModelDirectory::load_with_metadata_preflight_and_selection(
            root.path(),
            &SelectionRequest::named("selected"),
            |_| Ok(()),
            &nxrt_loader::OnnxLoadLimits::default(),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("outside package root"),
            "{error}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn selected_implicit_metadata_and_tokenizer_files_cannot_escape_or_hide_broken_links() {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
        for (name, dangling) in [
            ("tokenizer.json", false),
            ("inference_metadata.yaml", false),
            ("inference_metadata.yaml", true),
        ] {
            let root = tempfile::tempdir().unwrap();
            let outside = tempfile::tempdir().unwrap();
            std::fs::create_dir(root.path().join("selected")).unwrap();
            for file in [
                "inference_metadata.yaml",
                "tokenizer.json",
                "model.onnx.textproto",
            ] {
                if file != name {
                    std::fs::copy(fixture.join(file), root.path().join("selected").join(file))
                        .unwrap();
                }
            }
            if !dangling {
                std::fs::copy(fixture.join(name), outside.path().join(name)).unwrap();
            }
            std::os::unix::fs::symlink(
                outside.path().join(name),
                root.path().join("selected").join(name),
            )
            .unwrap();
            if dangling {
                let metadata: serde_json::Value = serde_yaml::from_str(
                    &std::fs::read_to_string(fixture.join("inference_metadata.yaml")).unwrap(),
                )
                .unwrap();
                std::fs::write(
                    root.path().join("selected/inference_metadata.json"),
                    serde_json::to_vec(&metadata).unwrap(),
                )
                .unwrap();
            }
            let manifest = serde_json::json!({"schema_version":"1.0","components":{"model":{
                "component_name":"model","variants":{"selected":{"variant_directory":"selected","executor_info":{"nxrt":{"model_file":"model.onnx.textproto"}}}}
            }}});
            std::fs::write(
                root.path().join("manifest.json"),
                serde_json::to_vec(&manifest).unwrap(),
            )
            .unwrap();
            let selection = SelectionRequest::named("selected");
            let error =
                ModelDirectory::load_with_package_selection(root.path(), &selection).unwrap_err();
            assert!(
                error.to_string().contains(if dangling {
                    "does not exist"
                } else {
                    "outside package root"
                }),
                "{name}: {error}"
            );
            let error = PipelineModelDirectory::load_with_metadata_preflight_and_selection(
                root.path(),
                &selection,
                |_| Ok(()),
                &nxrt_loader::OnnxLoadLimits::default(),
            )
            .unwrap_err();
            assert!(
                error.to_string().contains(if dangling {
                    "does not exist"
                } else {
                    "outside package root"
                }),
                "{name}: {error}"
            );
        }
    }

    #[test]
    fn flat_directory_refuses_an_explicit_package_variant() {
        let root =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
        let error = ModelDirectory::load_with_package_selection(
            &root,
            &SelectionRequest::named("selected"),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("requires a model package manifest.json"),
            "{error}"
        );
    }

    #[test]
    fn flat_directory_with_unrelated_manifest_remains_backward_compatible() {
        let root =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm-scatter");
        let root = std::fs::canonicalize(root).expect("real scatter fixture directory");
        let directory = ModelDirectory::load(&root).unwrap();
        assert_eq!(directory.model_path, root.join("model.onnx.textproto"));
        assert_eq!(directory.tokenizer_asset.path, root.join("tokenizer.json"));
    }
}

/// The package's inference-metadata sidecar, resolved by the format's own rule
/// so every loader in the workspace agrees on what counts as one.
fn find_metadata_path(root: &Path) -> Option<PathBuf> {
    nxrt_metadata::find_metadata_path(root)
}

fn resolve_relative_file(root: &Path, relative: &str, description: &str) -> Result<PathBuf> {
    let relative_path = Path::new(relative);
    if relative_path.is_absolute()
        || relative_path
            .components()
            .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err(ModelIoError::InvalidArgument(format!(
            "{description} path must be relative to the model directory without '..': {relative}"
        )));
    }

    let path = root.join(relative_path);
    if path.is_file() {
        Ok(path)
    } else {
        Err(ModelIoError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("{description} file not found: {}", path.display()),
        )))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn estimated_model_bytes_count_only_the_exact_numbered_group() {
        let dir = tempfile::tempdir().unwrap();
        let files = [
            ("model-Q4-00001-of-00002.gguf", 3),
            ("model-Q4-00002-of-00002.gguf", 5),
            ("model-Q4-00003-of-00002.gguf", 7),
            ("model-Q4-extra-00001-of-00002.gguf", 11),
            ("model-Q4-00001-of-00003.gguf", 13),
        ];
        for (name, size) in files {
            std::fs::write(dir.path().join(name), vec![0; size]).unwrap();
        }
        for anchor in files.iter().take(2) {
            assert_eq!(
                super::estimate_local_model_bytes(&dir.path().join(anchor.0)),
                8
            );
        }
        assert_eq!(
            super::estimate_local_model_bytes(&dir.path().join(files[2].0)),
            7
        );

        let renamed = dir.path().join("model-renamed-00002-of-00002.gguf");
        std::fs::write(&renamed, [0; 17]).unwrap();
        let source =
            super::GgufSourceSelection::exact(vec![dir.path().join(files[0].0), renamed]).unwrap();
        assert_eq!(super::estimate_gguf_source_bytes(&source), 20);
    }

    #[test]
    fn estimated_model_bytes_bound_directory_depth_and_ignore_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model");
        std::fs::create_dir_all(model.join("sub/deep")).unwrap();
        std::fs::write(model.join("graph.onnx"), [0; 3]).unwrap();
        std::fs::write(model.join("sub/weights"), [0; 5]).unwrap();
        std::fs::write(model.join("sub/deep/other"), [0; 7]).unwrap();
        #[cfg(unix)]
        {
            let weights = dir.path().join("unrelated");
            std::fs::write(&weights, [0; 13]).unwrap();
            let link = model.join("linked");
            std::os::unix::fs::symlink(weights, &link).unwrap();
            assert_eq!(super::estimate_local_model_bytes(&link), 0);
            let anchor = dir.path().join("weights-00001-of-00003.gguf");
            std::fs::write(&anchor, [0; 2]).unwrap();
            std::fs::create_dir(dir.path().join("weights-00002-of-00003.gguf")).unwrap();
            std::os::unix::fs::symlink(
                dir.path().join("unrelated"),
                dir.path().join("weights-00003-of-00003.gguf"),
            )
            .unwrap();
            assert_eq!(super::estimate_local_model_bytes(&anchor), 2);
        }
        assert_eq!(super::estimate_local_model_bytes(&model), 8);
    }

    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-model-io/tests/support/model_assets.rs"
    ));

    use super::*;
    use std::fs;

    const TOKENIZER_BYTES: &[u8] = b"{}";

    #[test]
    fn foreign_config_is_not_detected_or_read_as_native_metadata() {
        let root = tempfile::tempdir().unwrap();
        fs::write(root.path().join("decoder.onnx"), b"model placeholder").unwrap();
        fs::write(root.path().join("tokenizer.json"), TOKENIZER_BYTES).unwrap();
        // Deliberately invalid: neither discovery nor native workflow loading
        // may parse this unrelated file or infer a component topology from it.
        fs::write(root.path().join("genai_config.json"), b"not JSON").unwrap();
        let directory = ModelDirectory::load(root.path()).unwrap();
        assert_eq!(directory.model_path, root.path().join("decoder.onnx"));
        assert!(directory.metadata_path.is_none());
        let limits = nxrt_loader::OnnxLoadLimits::default();
        assert!(
            PipelineModelDirectory::load_if_declared(root.path(), &limits)
                .unwrap()
                .is_none()
        );
        let error = PipelineModelDirectory::load(root.path(), &limits).unwrap_err();
        assert!(error.to_string().contains("inference_metadata"), "{error}");
        assert!(error.to_string().contains("pipeline.workflow"), "{error}");
    }

    #[test]
    fn native_workflow_metadata_remains_authoritative_with_unrelated_foreign_file() {
        let root = tempfile::tempdir().unwrap();
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/static_cache");
        copy_directory(&source, root.path());
        write_tokenizer(root.path(), "tokenizer.json", TOKENIZER_BYTES);
        fs::write(root.path().join("genai_config.json"), b"not JSON").unwrap();
        let limits = nxrt_loader::OnnxLoadLimits::default();
        let directory = PipelineModelDirectory::load_if_declared(root.path(), &limits)
            .unwrap()
            .expect("native workflow remains declared");
        assert!(directory.metadata.is_some());
        assert_eq!(
            directory.metadata_path.unwrap(),
            root.path().join("inference_metadata.yaml")
        );
        assert!(!directory.spec.workflow.components.is_empty());
    }

    #[test]
    fn graph_inspection_and_weight_estimation_enforce_load_limits() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("model.onnx");
        // Valid protobuf with a nontrivial model-level string, independent of
        // ORT initialization or tensor payload interpretation.
        let bytes = [0x08, 0x09, 0x12, 0x04, b't', b'e', b's', b't'];
        fs::write(&path, bytes).unwrap();
        let limits = nxrt_loader::OnnxLoadLimits {
            binary_bytes: std::num::NonZeroUsize::new(4).unwrap(),
            ..Default::default()
        };
        for error in [
            graph_io_from_model_bytes(&bytes, &limits).unwrap_err(),
            graph_io_from_model_path(&path, &limits).unwrap_err(),
            model_weight_bytes(&path, &limits).unwrap_err(),
        ] {
            assert!(error.to_string().contains("binary_bytes"), "{error}");
        }
        let text = root.path().join("model.onnx.textproto");
        fs::write(&text, "ir_version: 9 producer_name: \"test\"").unwrap();
        let limits = nxrt_loader::OnnxLoadLimits {
            text_bytes: std::num::NonZeroUsize::new(4).unwrap(),
            ..Default::default()
        };
        assert!(
            graph_io_from_model_path(&text, &limits)
                .unwrap_err()
                .to_string()
                .contains("text_bytes")
        );
    }

    #[test]
    fn pipeline_resolves_nested_declared_tokenizer_artifact() {
        let root = staged_pipeline("nested", "assets/tokenizers/tokenizer.json");
        write_tokenizer(&root, "assets/tokenizers/tokenizer.json", TOKENIZER_BYTES);

        let directory =
            PipelineModelDirectory::load(&root, &nxrt_loader::OnnxLoadLimits::default()).unwrap();
        let expected = root
            .join("assets/tokenizers/tokenizer.json")
            .canonicalize()
            .unwrap();
        assert_eq!(
            directory
                .tokenizer_assets
                .shared
                .as_ref()
                .map(|asset| asset.path.as_path()),
            Some(expected.as_path())
        );
    }

    #[test]
    fn pipeline_metadata_preflight_precedes_component_artifact_resolution() {
        let root = staged_legacy_pipeline("metadata-preflight-before-components");
        let resolved =
            PipelineModelDirectory::load(&root, &nxrt_loader::OnnxLoadLimits::default()).unwrap();
        assert!(
            !resolved.model_paths.is_empty(),
            "fixture must declare ONNX components"
        );
        for path in resolved.model_paths.values() {
            fs::remove_file(path).unwrap();
        }

        let error = PipelineModelDirectory::load_with_metadata_preflight(
            &root,
            |_| {
                Err(ModelIoError::InvalidArgument(
                    "runtime admission sentinel".to_string(),
                ))
            },
            &nxrt_loader::OnnxLoadLimits::default(),
        )
        .unwrap_err()
        .to_string();
        assert_eq!(error, "Invalid argument: runtime admission sentinel");
    }

    #[test]
    fn pipeline_allows_declared_tokenizer_bytes_to_be_replaced() {
        let root = staged_pipeline("replaceable", "tokenizer.json");
        write_tokenizer(&root, "tokenizer.json", TOKENIZER_BYTES);
        PipelineModelDirectory::load(&root, &nxrt_loader::OnnxLoadLimits::default()).unwrap();

        fs::write(root.join("tokenizer.json"), b"{\"replacement\":true}").unwrap();
        let directory =
            PipelineModelDirectory::load(&root, &nxrt_loader::OnnxLoadLimits::default()).unwrap();
        assert_eq!(
            directory.tokenizer_assets.shared.map(|asset| asset.path),
            Some(root.join("tokenizer.json").canonicalize().unwrap())
        );
    }

    #[test]
    fn pipeline_rejects_retired_tokenizer_hash_field() {
        let root = staged_pipeline("retired-hash", "tokenizer.json");
        write_tokenizer(&root, "tokenizer.json", TOKENIZER_BYTES);
        let metadata_path = root.join("inference_metadata.yaml");
        let metadata = fs::read_to_string(&metadata_path).unwrap().replace(
            "    - location: tokenizer.json\n",
            "    - location: tokenizer.json\n      sha256: retired\n",
        );
        fs::write(metadata_path, metadata).unwrap();

        let error = PipelineModelDirectory::load(&root, &nxrt_loader::OnnxLoadLimits::default())
            .unwrap_err()
            .to_string();
        assert!(error.contains("unknown field `sha256`"), "{error}");
    }

    #[test]
    fn pipeline_rejects_missing_declared_tokenizer_file() {
        let root = staged_pipeline("missing-file", "nested/tokenizer.json");

        let error = PipelineModelDirectory::load(&root, &nxrt_loader::OnnxLoadLimits::default())
            .unwrap_err()
            .to_string()
            .replace('\\', "/");
        assert!(error.contains("cannot be opened"), "{error}");
        assert!(
            error.contains("nested") && error.contains("tokenizer.json"),
            "{error}"
        );
    }

    #[test]
    fn pipeline_rejects_declared_tokenizer_directory() {
        let root = staged_pipeline("not-a-file", "nested/tokenizer.json");
        fs::create_dir_all(root.join("nested/tokenizer.json")).unwrap();

        let error = PipelineModelDirectory::load(&root, &nxrt_loader::OnnxLoadLimits::default())
            .unwrap_err()
            .to_string();
        assert!(error.contains("is not a file"), "{error}");
    }

    #[test]
    fn pipeline_rejects_tokenizer_path_escape() {
        let root = staged_pipeline("escape", "../escaped-tokenizer.json");
        fs::write(
            root.parent().unwrap().join("escaped-tokenizer.json"),
            TOKENIZER_BYTES,
        )
        .unwrap();

        let error = PipelineModelDirectory::load(&root, &nxrt_loader::OnnxLoadLimits::default())
            .unwrap_err()
            .to_string();
        assert!(error.contains("escapes package root"), "{error}");
    }

    #[test]
    fn declared_tokenizer_is_not_overridden_by_unrelated_root_file() {
        let root = staged_pipeline("explicit-beats-root", "nested/tokenizer.json");
        write_tokenizer(&root, "nested/tokenizer.json", TOKENIZER_BYTES);
        fs::write(root.join("tokenizer.json"), b"unrelated").unwrap();

        let directory =
            PipelineModelDirectory::load(&root, &nxrt_loader::OnnxLoadLimits::default()).unwrap();
        assert_eq!(
            directory.tokenizer_assets.shared.map(|asset| asset.path),
            Some(root.join("nested/tokenizer.json").canonicalize().unwrap())
        );
    }

    #[test]
    fn legacy_pipeline_without_artifacts_uses_root_tokenizer() {
        let root = staged_legacy_pipeline("legacy-root");
        write_tokenizer(&root, "tokenizer.json", TOKENIZER_BYTES);

        let directory =
            PipelineModelDirectory::load(&root, &nxrt_loader::OnnxLoadLimits::default()).unwrap();
        assert_eq!(
            directory.tokenizer_assets.shared.map(|asset| asset.path),
            Some(root.join("tokenizer.json"))
        );
    }

    #[test]
    fn same_stem_binary_and_textproto_are_one_logical_model() {
        let binary = PathBuf::from("/models/model.onnx");
        let textproto = PathBuf::from("/models/model.onnx.textproto");
        let mut paths = vec![binary.clone(), textproto];

        prefer_binary_onnx_twins(&mut paths);

        assert_eq!(paths, vec![binary]);
    }

    /// A fixture that exists only to carry a non-dense graph output.
    ///
    /// These tests used to point at `tiny-glm52-qmoe-indexshare`, a real
    /// end-to-end model fixture. #1832 regenerated it and `logits` became an
    /// ordinary dense tensor, which deleted the premise both tests rest on
    /// without either test mentioning the fixture's shape. A dedicated fixture
    /// cannot be regenerated out from under them by unrelated model work.
    fn non_dense_logits_fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/non-dense-graph-io/model.onnx.textproto")
    }

    /// Guards the premise of the two tests below: if this fails, they are
    /// vacuous rather than wrong, and the fixture is what needs fixing.
    fn assert_fixture_logits_is_non_dense() {
        let error = graph_io_from_model_path_for_names(
            &non_dense_logits_fixture(),
            &[],
            &["logits".to_string()],
            &nxrt_loader::OnnxLoadLimits::default(),
        )
        .expect_err("the fixture's `logits` must not be a dense tensor")
        .to_string();

        assert!(
            error.contains("not a dense tensor type"),
            "fixture no longer declares a non-dense `logits`, so this test is vacuous: {error}"
        );
    }

    #[test]
    fn selected_dense_kv_ignores_unrelated_non_dense_logits() {
        // Without this the test passes just as happily against a fixture with no
        // non-dense output at all, which is exactly how it went vacuous after
        // #1832 while its sibling failed loudly.
        assert_fixture_logits_is_non_dense();

        let inputs = vec![
            "past_key_values.0.key".to_string(),
            "past_key_values.0.value".to_string(),
        ];
        let outputs = vec!["present.0.key".to_string(), "present.0.value".to_string()];

        let graph = graph_io_from_model_path_for_kv_pairs(
            &non_dense_logits_fixture(),
            &inputs,
            &outputs,
            &nxrt_loader::OnnxLoadLimits::default(),
        )
        .expect("unrelated non-dense logits must not block selected KV geometry");

        assert_eq!(graph.inputs().len(), 2);
        assert_eq!(graph.outputs().len(), 2);
    }

    #[test]
    fn selected_non_dense_candidate_fails_explicitly() {
        let error = graph_io_from_model_path_for_names(
            &non_dense_logits_fixture(),
            &[],
            &["logits".to_string()],
            &nxrt_loader::OnnxLoadLimits::default(),
        )
        .expect_err("a selected non-dense candidate must fail")
        .to_string();

        assert!(error.contains("graph I/O 'logits' is not a dense tensor type"));
    }

    #[test]
    fn explicitly_non_dense_kv_candidate_fails_instead_of_using_pair_fallback() {
        use nxrt_loader::proto::onnx::{TypeProto, type_proto};

        let candidate = nxrt_loader::DeclaredPort {
            name: "present.0.key".to_string(),
            declared_type: Some(TypeProto {
                value: Some(type_proto::Value::SequenceType(Box::default())),
                ..TypeProto::default()
            }),
            has_initializer: false,
        };

        let error = declared_port_to_tensor_info(&candidate)
            .expect_err("an explicitly non-dense KV candidate must fail")
            .to_string();
        assert!(error.contains("graph I/O 'present.0.key' is not a dense tensor type"));
    }
}

#[cfg(test)]
mod weight_bytes_tests {
    use super::*;
    use std::fs;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("onnx-genai-weights-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn model_with_external(path: &Path, external_bytes: usize) -> u64 {
        use nxrt_loader::proto::onnx;
        use prost::Message;
        let location = format!("{}.data", path.file_name().unwrap().to_string_lossy());
        let initializer = onnx::TensorProto {
            name: "weights".into(),
            data_type: 2,
            dims: vec![external_bytes as i64],
            data_location: 1,
            external_data: [
                ("location".to_string(), location),
                ("length".into(), external_bytes.to_string()),
            ]
            .into_iter()
            .map(|(key, value)| onnx::StringStringEntryProto { key, value })
            .collect(),
            ..Default::default()
        };
        let model = onnx::ModelProto {
            ir_version: 11,
            graph: Some(onnx::GraphProto {
                initializer: vec![initializer],
                ..Default::default()
            }),
            ..Default::default()
        };
        let bytes = model.encode_to_vec();
        let length = bytes.len() as u64;
        fs::write(path, bytes).unwrap();
        length
    }

    #[test]
    fn external_data_counts_toward_the_weight_total() {
        let dir = scratch("external");
        let graph_bytes = model_with_external(&dir.join("model.onnx"), 4_000);
        // The ONNX external-data convention: initializers live beside the graph.
        fs::write(dir.join("model.onnx.data"), vec![0_u8; 4_000]).unwrap();
        // Unrelated package files must not be counted as weights.
        fs::write(dir.join("tokenizer.json"), vec![0_u8; 900]).unwrap();

        assert_eq!(
            model_weight_bytes(
                &dir.join("model.onnx"),
                &nxrt_loader::OnnxLoadLimits::default()
            )
            .unwrap(),
            graph_bytes + 4_000
        );

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_second_model_in_the_directory_keeps_its_own_weights() {
        let dir = scratch("two-models");
        let decoder_bytes = model_with_external(&dir.join("decoder.onnx"), 1_000);
        fs::write(dir.join("decoder.onnx.data"), vec![0_u8; 1_000]).unwrap();
        let encoder_bytes = model_with_external(&dir.join("encoder.onnx"), 2_000);
        fs::write(dir.join("encoder.onnx.data"), vec![0_u8; 2_000]).unwrap();

        assert_eq!(
            model_weight_bytes(
                &dir.join("decoder.onnx"),
                &nxrt_loader::OnnxLoadLimits::default()
            )
            .unwrap(),
            decoder_bytes + 1_000
        );
        assert_eq!(
            model_weight_bytes(
                &dir.join("encoder.onnx"),
                &nxrt_loader::OnnxLoadLimits::default()
            )
            .unwrap(),
            encoder_bytes + 2_000
        );

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unreferenced_external_regions_are_excluded_from_the_weight_total() {
        let dir = scratch("dead-external-prefix");
        // A minimal ONNX graph with one external initializer of 1,024 bytes at
        // offset 4,096, hand-encoded so the test owns the exact layout: the
        // first 4 KiB of the blob is orphaned, which is the shape of a re-export
        // that appended fresh tensors without truncating the original (#853).
        //
        // Wire format, all length-delimited (tag = field << 3 | 2):
        //   ModelProto.graph = 7, GraphProto.initializer = 5,
        //   TensorProto: dims = 1 (varint), data_type = 2 (varint), name = 8,
        //                external_data = 13, data_location = 14 (varint),
        //   StringStringEntryProto: key = 1, value = 2.
        fn len_delim(field: u32, payload: &[u8]) -> Vec<u8> {
            let mut out = vec![u8::try_from((field << 3) | 2).unwrap()];
            let mut len = payload.len();
            loop {
                let mut byte = u8::try_from(len & 0x7f).unwrap();
                len >>= 7;
                if len > 0 {
                    byte |= 0x80;
                }
                out.push(byte);
                if len == 0 {
                    break;
                }
            }
            out.extend_from_slice(payload);
            out
        }
        fn entry(key: &str, value: &str) -> Vec<u8> {
            let mut out = len_delim(1, key.as_bytes());
            out.extend(len_delim(2, value.as_bytes()));
            out
        }

        let mut tensor = vec![0x08, 0x80, 0x04]; // dims: 512
        tensor.extend([0x10, 0x0a]); // data_type: 10 (FLOAT16) -> 512 * 2 = 1,024
        tensor.extend(len_delim(8, b"w")); // name
        tensor.extend(len_delim(13, &entry("location", "model.onnx.data")));
        tensor.extend(len_delim(13, &entry("offset", "4096")));
        tensor.extend(len_delim(13, &entry("length", "1024")));
        tensor.extend([0x70, 0x01]); // data_location: EXTERNAL
        let graph = len_delim(5, &tensor);
        let graph_bytes = len_delim(7, &graph);
        let graph_len = graph_bytes.len() as u64;

        fs::write(dir.join("model.onnx"), &graph_bytes).unwrap();
        // 5,120 bytes on disk, of which only the last 1,024 are referenced.
        fs::write(dir.join("model.onnx.data"), vec![0_u8; 5_120]).unwrap();

        assert_eq!(
            model_weight_bytes(
                &dir.join("model.onnx"),
                &nxrt_loader::OnnxLoadLimits::default()
            )
            .unwrap(),
            graph_len + 1_024,
            "the 4 KiB orphaned prefix must not be charged as weights"
        );
        assert_eq!(
            model_weight_file_bytes(&dir.join("model.onnx")),
            graph_len + 5_120,
            "the file-size upper bound still sees the whole blob"
        );

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_self_contained_model_reports_its_own_size() {
        let dir = scratch("self-contained");
        use prost::Message;
        let bytes = nxrt_loader::proto::onnx::ModelProto {
            doc_string: "metadata".repeat(64),
            ..Default::default()
        }
        .encode_to_vec();
        let expected = bytes.len() as u64;
        fs::write(dir.join("model.onnx"), bytes).unwrap();

        assert_eq!(
            model_weight_bytes(
                &dir.join("model.onnx"),
                &nxrt_loader::OnnxLoadLimits::default()
            )
            .unwrap(),
            expected
        );
        assert!(
            model_weight_bytes(
                &dir.join("absent.onnx"),
                &nxrt_loader::OnnxLoadLimits::default()
            )
            .is_err(),
            "a missing model is a cold error, not an invented zero-byte reservation"
        );
        fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(test)]
mod memory_graph_io_tests {
    use super::*;

    #[test]
    fn selected_ports_preserve_scalar_and_dynamic_axes_and_ignore_invalid_unselected_ports() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("model.onnx");
        let limits = nxrt_loader::OnnxLoadLimits::default();
        let bytes = nxrt_loader::proto::textproto_to_binary(
            r#"graph {
          input { name: "scalar" type { tensor_type { elem_type: 1 shape {} } } }
          input { name: "dynamic" type { tensor_type { elem_type: 7 shape {
            dim { dim_param: "batch" } dim { dim_value: 0 } dim {} } } } }
          input { name: "weight" type { tensor_type { elem_type: 11 } } }
          input { name: "sparse_weight" type { sparse_tensor_type { elem_type: 1 } } }
          input { name: "invalid" type { tensor_type { elem_type: 11 } } }
          output { name: "unknown" type { tensor_type { elem_type: 1 } } }
          initializer { name: "weight" data_type: 11 data_location: EXTERNAL
            external_data { key: "location" value: "missing.bin" } }
          sparse_initializer { values { name: "sparse_weight" data_type: 1 } }
        }"#,
            &limits,
        )
        .unwrap();
        std::fs::write(&path, &bytes).unwrap();
        let selected = graph_io_from_model_path_for_names(
            &path,
            &[
                "scalar".into(),
                "dynamic".into(),
                "weight".into(),
                "sparse_weight".into(),
            ],
            &[],
            &limits,
        )
        .unwrap();
        assert_eq!(selected.inputs().len(), 2);
        assert_eq!(selected.inputs()[0].shape, Vec::<i64>::new());
        assert_eq!(selected.inputs()[1].shape, vec![-1, 0, -1]);
        assert!(!root.path().join("missing.bin").exists());
        let error = graph_io_from_model_path_for_names(&path, &[], &["unknown".into()], &limits)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("unknown") && error.contains("unknown rank"),
            "{error}"
        );
        let error = graph_io_from_model_path_for_names(&path, &["invalid".into()], &[], &limits)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("invalid") && error.contains("unsupported ONNX tensor element type 11"),
            "{error}"
        );
    }

    #[test]
    fn kv_fallback_applies_only_to_absent_type_not_unknown_rank() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("model.onnx");
        let limits = nxrt_loader::OnnxLoadLimits::default();
        for (output_type, fallback) in [
            ("", true),
            ("type {}", true),
            ("type { tensor_type { elem_type: 1 } }", false),
        ] {
            let text = format!(
                r#"graph {{
                input {{ name: "past" type {{ tensor_type {{ elem_type: 1 shape {{
                  dim {{ dim_param: "batch" }} dim {{ dim_value: 2 }} }} }} }} }}
                output {{ name: "present" {output_type} }}
            }}"#
            );
            let bytes = nxrt_loader::proto::textproto_to_binary(&text, &limits).unwrap();
            std::fs::write(&path, bytes).unwrap();
            let result = graph_io_from_model_path_for_kv_pairs(
                &path,
                &["past".into()],
                &["present".into()],
                &limits,
            );
            if fallback {
                let io = result.unwrap();
                assert_eq!(io.outputs()[0].name, "present");
                assert_eq!(io.outputs()[0].dtype, DataType::Float32);
                assert_eq!(io.outputs()[0].shape, vec![-1, 2]);
            } else {
                let error = result.unwrap_err().to_string();
                assert!(
                    error.contains("present") && error.contains("unknown rank"),
                    "{error}"
                );
            }
        }
    }

    #[test]
    fn graph_io_admits_skipped_inline_payload_before_projection_and_retries() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("model.onnx");
        let limits = nxrt_loader::OnnxLoadLimits::default();
        let bytes = nxrt_loader::proto::textproto_to_binary(
            r#"graph {
            input { name: "x" type { tensor_type { elem_type: 1 shape {} } } }
            initializer { name: "unused" data_type: 1 dims: 16
              float_data: [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0] }
        }"#,
            &limits,
        )
        .unwrap();
        std::fs::write(&path, &bytes).unwrap();
        let small = nxrt_loader::OnnxLoadLimits {
            inline_tensor_bytes: std::num::NonZeroUsize::new(32).unwrap(),
            ..limits
        };
        for error in [
            graph_io_from_model_bytes(&bytes, &small).unwrap_err(),
            graph_io_from_model_path_for_names(&path, &["x".into()], &[], &small).unwrap_err(),
        ] {
            assert!(error.to_string().contains("inline_tensor_bytes"), "{error}");
        }
        let healthy = graph_io_from_model_path(&path, &limits).unwrap();
        assert_eq!(healthy, graph_io_from_model_bytes(&bytes, &limits).unwrap());
        assert_eq!(healthy.inputs()[0].name, "x");
        assert!(healthy.inputs()[0].shape.is_empty());
    }

    #[test]
    fn memory_graph_ports_exclude_external_initializers_without_opening_weights() {
        let bytes = nxrt_loader::proto::textproto_to_binary(
            r#"
            ir_version: 11
            graph {
              name: "memory-only ports"
              input { name: "tokens" type { tensor_type { elem_type: 7 shape {
                dim { dim_value: 1 } dim { dim_param: "tokens" }
              } } } }
              input { name: "weight" type { tensor_type { elem_type: 1 shape {
                dim { dim_value: 3 } dim { dim_value: 5 }
              } } } }
              initializer { name: "weight" data_type: 1 dims: 3 dims: 5
                data_location: EXTERNAL external_data {
                  key: "location" value: "weights-that-do-not-exist.bin"
                }
              }
              output { name: "logits" type { tensor_type { elem_type: 1 shape {
                dim { dim_value: 1 } dim { dim_param: "tokens" } dim { dim_value: 5 }
              } } } }
            }
            opset_import { version: 24 }
            "#,
            &nxrt_loader::OnnxLoadLimits::default(),
        )
        .unwrap();
        let io =
            graph_io_from_model_bytes(&bytes, &nxrt_loader::OnnxLoadLimits::default()).unwrap();
        assert_eq!(
            io.inputs(),
            &[TensorInfo {
                name: "tokens".into(),
                dtype: DataType::Int64,
                shape: vec![1, -1],
            }]
        );
        assert_eq!(
            io.outputs(),
            &[TensorInfo {
                name: "logits".into(),
                dtype: DataType::Float32,
                shape: vec![1, -1, 5],
            }]
        );
    }

    #[test]
    fn memory_and_file_graph_io_follow_the_same_port_contract() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm-scatter/model.onnx.textproto");
        let bytes =
            nxrt_loader::read_model_binary(&path, &nxrt_loader::OnnxLoadLimits::default()).unwrap();
        assert_eq!(
            graph_io_from_model_bytes(&bytes, &nxrt_loader::OnnxLoadLimits::default()).unwrap(),
            graph_io_from_model_path(&path, &nxrt_loader::OnnxLoadLimits::default()).unwrap(),
        );
    }

    #[test]
    fn memory_graph_errors_identify_the_buffer_and_rejected_port() {
        let malformed = graph_io_from_model_bytes(&[0xff], &nxrt_loader::OnnxLoadLimits::default())
            .unwrap_err()
            .to_string();
        assert!(malformed.contains("<in-memory graph>"), "{malformed}");
        let empty = graph_io_from_model_bytes(&[], &nxrt_loader::OnnxLoadLimits::default())
            .unwrap_err()
            .to_string();
        assert!(
            empty.contains("<in-memory graph>") && empty.contains("has no graph"),
            "{empty}"
        );
        let bytes = nxrt_loader::proto::textproto_to_binary(
            r#"ir_version: 11 graph { name: "untyped" input { name: "missing_type" } }"#,
            &nxrt_loader::OnnxLoadLimits::default(),
        )
        .unwrap();
        let untyped = graph_io_from_model_bytes(&bytes, &nxrt_loader::OnnxLoadLimits::default())
            .unwrap_err()
            .to_string();
        assert!(untyped.contains("missing_type"), "{untyped}");
        assert!(untyped.contains("dense tensor type"), "{untyped}");
    }
}

#[cfg(test)]
mod ir_graph_io_tests {
    use super::*;
    use onnx_std::ir::{DataType as IrType, Dim, Graph, TensorData, WeightRef};
    #[test]
    fn graph_io_from_ir_preserves_regular_port_order_symbolic_zero_and_scalar_shapes() {
        let mut graph = Graph::new();
        let batch = graph.intern_symbol("batch");
        let input = graph.create_named_value(
            "tokens",
            IrType::Int64,
            vec![Dim::Symbolic(batch), Dim::Static(7)],
        );
        let flag = graph.create_named_value("flag", IrType::Bool, vec![]);
        let weight = graph.create_named_value("weight_default", IrType::Float32, vec![]);
        graph.set_initializer(
            weight,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                IrType::Float32,
                vec![],
                1_f32.to_le_bytes().to_vec(),
            ))),
        );
        for id in [input, weight, flag] {
            graph.add_input(id);
        }
        let output = graph.create_named_value(
            "cache",
            IrType::Float16,
            vec![Dim::Symbolic(batch), Dim::Static(0), Dim::Static(8)],
        );
        graph.add_output(output);
        graph.add_output(flag);
        graph.add_output(weight);
        let io = graph_io_from_ir(&graph).unwrap();
        assert_eq!(
            io.inputs(),
            &[
                TensorInfo {
                    name: "tokens".into(),
                    dtype: DataType::Int64,
                    shape: vec![-1, 7]
                },
                TensorInfo {
                    name: "flag".into(),
                    dtype: DataType::Bool,
                    shape: vec![]
                }
            ]
        );
        assert_eq!(
            io.outputs(),
            &[
                TensorInfo {
                    name: "cache".into(),
                    dtype: DataType::Float16,
                    shape: vec![-1, 0, 8]
                },
                TensorInfo {
                    name: "flag".into(),
                    dtype: DataType::Bool,
                    shape: vec![]
                },
                TensorInfo {
                    name: "weight_default".into(),
                    dtype: DataType::Float32,
                    shape: vec![]
                }
            ]
        );
    }
    #[test]
    fn graph_io_from_ir_refuses_unknown_rank_and_unknown_or_unsupported_dtype() {
        let mut graph = Graph::new();
        let id = graph.create_named_value("unresolved", IrType::Float32, vec![]);
        graph.add_input(id);
        graph.add_output(id);
        graph.mark_value_shape_unknown(id);
        let error = graph_io_from_ir(&graph).unwrap_err().to_string();
        assert!(
            error.contains("unresolved") && error.contains("unknown rank"),
            "{error}"
        );
        graph
            .value_mut(id)
            .set_tensor_facts(IrType::Undefined, vec![]);
        let error = graph_io_from_ir(&graph).unwrap_err().to_string();
        assert!(
            error.contains("unresolved") && error.contains("dtype"),
            "{error}"
        );
        graph
            .value_mut(id)
            .set_tensor_facts(IrType::Float64, vec![]);
        let error = graph_io_from_ir(&graph).unwrap_err().to_string();
        assert!(
            error.contains("unresolved") && error.contains("element type 11"),
            "{error}"
        );
        graph
            .value_mut(id)
            .set_tensor_facts(IrType::Float32, vec![Dim::Static(3)]);
        assert_eq!(graph_io_from_ir(&graph).unwrap().inputs()[0].shape, vec![3]);
    }
    #[test]
    fn graph_io_from_ir_refuses_unrepresentable_static_extent() {
        // On a narrower host every representable usize already fits i64.
        if let Some(extent) = usize::try_from(i64::MAX)
            .ok()
            .and_then(|n| n.checked_add(1))
        {
            let mut graph = Graph::new();
            let id =
                graph.create_named_value("too_wide", IrType::Float32, vec![Dim::Static(extent)]);
            graph.add_output(id);
            let error = graph_io_from_ir(&graph).unwrap_err().to_string();
            assert!(
                error.contains("too_wide") && error.contains("exceeds i64"),
                "{error}"
            );
        }
    }
}
