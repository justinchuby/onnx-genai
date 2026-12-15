//! Multi-model configuration: file-based config and directory scanning.
//!
//! # Config file (TOML example)
//! ```toml
//! [[models]]
//! id    = "my-llm"
//! path  = "/models/my-llm"
//! eager = true
//! warmup = true
//!
//! [[models]]
//! id    = "my-embedder"
//! path  = "/models/my-embedder"
//! # eager defaults to true; set false to declare the model without loading it at
//! # startup — it is lazily loaded on first request.
//! eager = false
//! ```
//!
//! # Config file (JSON equivalent)
//! ```json
//! { "models": [
//!     { "id": "my-llm", "path": "/models/my-llm" },
//!     { "id": "my-embedder", "path": "/models/my-embedder", "eager": false }
//! ]}
//! ```
//!
//! # `--models-dir` scanning
//! Every immediate subdirectory of the given directory that looks like a model
//! directory (declares native `inference_metadata.yaml/yml/json` or a model-package manifest)
//! is registered as one spec with `id = <directory name>` and `eager = true`.

use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

/// A single model declaration: where to find it and whether to load it eagerly.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelSpec {
    /// Startup-resolved policy; file-based model lists retain their own schema.
    #[serde(skip)]
    pub preset: Option<crate::ModelPresetRuntime>,
    /// User-defined identifier; used as the routing key in API requests (`"model"` field).
    pub id: String,
    /// Filesystem path to the model directory.
    #[serde(with = "shared_path")]
    pub path: std::sync::Arc<Path>,
    /// Explicit named variant in an authored model-package manifest.
    #[serde(default)]
    pub package_variant: Option<String>,
    /// If `true` (the default), the model is loaded immediately at server startup.
    /// If `false`, the model is recorded as available but not loaded; it is lazily
    /// loaded on the first request that routes to it (or via the admin load endpoint).
    #[serde(default = "default_true")]
    pub eager: bool,
    /// If `true`, run a small generation after each load to initialize lazy
    /// runtime allocations before the first user request. Defaults to `false`.
    #[serde(default)]
    pub warmup: bool,
    /// If `true`, exempt this model from LRU count and memory-budget eviction.
    /// Defaults to `false`.
    #[serde(default)]
    pub pinned: bool,
}

/// Live-reload source for multi-model server configurations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelReloadSource {
    ConfigFile(PathBuf),
    ModelsDir(PathBuf),
}

impl ModelReloadSource {
    pub fn load_specs(&self) -> anyhow::Result<Vec<ModelSpec>> {
        match self {
            Self::ConfigFile(path) => Ok(ModelsConfig::from_file(path)?.models),
            Self::ModelsDir(dir) => from_models_dir(dir),
        }
    }
}

/// Estimate the resident memory footprint of a model source on disk so the
/// multi-model memory budget can evict idle models *before* loading an
/// incoming model. For sharded GGUF files (`*-00001-of-0000N.gguf`), sums all
/// matching shards in the same directory; for directories, sums regular files
/// up to depth 2 without following symlinks.
pub(crate) fn estimate_model_path_bytes(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.file_type().is_file() {
        if let Some(total) = sum_gguf_shards(path) {
            return total;
        }
        return meta.len();
    }
    if meta.file_type().is_dir() {
        return sum_dir_files(path, 2);
    }
    0
}

fn sum_gguf_shards(path: &Path) -> Option<u64> {
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf")?;
    let (prefix_and_idx, total_str) = stem.rsplit_once("-of-")?;
    if total_str.len() != 5 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (prefix, idx_str) = prefix_and_idx.rsplit_once('-')?;
    if idx_str.len() != 5 || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let parent = path.parent()?;
    let suffix = format!("-of-{total_str}.gguf");
    let mut sum = 0_u64;
    let Ok(entries) = std::fs::read_dir(parent) else {
        return None;
    };
    for entry in entries.flatten() {
        let Ok(fname) = entry.file_name().into_string() else {
            continue;
        };
        if fname.starts_with(prefix)
            && fname.ends_with(&suffix)
            && let Ok(m) = entry.metadata()
            && m.is_file()
        {
            sum = sum.saturating_add(m.len());
        }
    }
    (sum > 0).then_some(sum)
}

fn sum_dir_files(dir: &Path, depth: usize) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0_u64;
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        if ft.is_file() {
            if let Ok(m) = entry.metadata() {
                total = total.saturating_add(m.len());
            }
        } else if ft.is_dir() && depth > 1 {
            total = total.saturating_add(sum_dir_files(&entry.path(), depth - 1));
        }
    }
    total
}

/// Resolve each immutable input backing once per startup/cache authority.
/// Keeping original Arcs in the map prevents pointer identity reuse.
#[derive(Default)]
pub(crate) struct SharedModelPaths(
    std::collections::HashMap<usize, (std::sync::Arc<Path>, std::sync::Arc<Path>)>,
);
impl SharedModelPaths {
    pub(crate) fn resolve_with(
        &mut self,
        source: &std::sync::Arc<Path>,
        resolve: impl FnOnce(&Path) -> anyhow::Result<PathBuf>,
    ) -> anyhow::Result<std::sync::Arc<Path>> {
        let identity = std::sync::Arc::as_ptr(source) as *const () as usize;
        if let Some((_, resolved)) = self.0.get(&identity) {
            return Ok(std::sync::Arc::clone(resolved));
        }
        let resolved: std::sync::Arc<Path> = resolve(source)?.into();
        self.0.insert(
            identity,
            (
                std::sync::Arc::clone(source),
                std::sync::Arc::clone(&resolved),
            ),
        );
        Ok(resolved)
    }
}

mod shared_path {
    use super::*;
    pub fn serialize<S: serde::Serializer>(
        path: &std::sync::Arc<Path>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        path.as_ref().serialize(serializer)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<std::sync::Arc<Path>, D::Error> {
        PathBuf::deserialize(deserializer).map(Into::into)
    }
}

/// Top-level structure for a TOML or JSON multi-model config file.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelsConfig {
    pub models: Vec<ModelSpec>,
}

impl ModelsConfig {
    /// Load and validate a config file.  The format is detected by file extension:
    /// `.toml` → TOML, `.json` → JSON.  Any other extension is an error.
    pub fn from_file(path: &Path) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path).map_err(|e| {
            anyhow::anyhow!("failed to read config file '{}': {}", path.display(), e)
        })?;
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let config: ModelsConfig = match ext.as_str() {
            "toml" => toml::from_str(&content)
                .map_err(|e| anyhow::anyhow!("invalid TOML in '{}': {}", path.display(), e))?,
            "json" => serde_json::from_str(&content)
                .map_err(|e| anyhow::anyhow!("invalid JSON in '{}': {}", path.display(), e))?,
            other => anyhow::bail!(
                "unsupported config file format '.{other}': expected '.toml' or '.json'"
            ),
        };
        config.validate()
    }

    fn validate(self) -> anyhow::Result<Self> {
        if self.models.is_empty() {
            anyhow::bail!("models config must contain at least one entry");
        }
        for (i, spec) in self.models.iter().enumerate() {
            if spec.id.trim().is_empty() {
                anyhow::bail!("models[{i}]: id must not be empty or whitespace-only");
            }
            if spec.path.as_os_str().is_empty() {
                anyhow::bail!("models[{}] (id='{}'): path must not be empty", i, spec.id);
            }
        }
        let mut seen = HashSet::new();
        for spec in &self.models {
            if !seen.insert(spec.id.as_str()) {
                anyhow::bail!("duplicate model id: '{}'", spec.id);
            }
        }
        Ok(self)
    }
}

/// Build a `Vec<ModelSpec>` from a `--models-dir` path.
///
/// Every immediate subdirectory of `dir` that `ModelDirectory::load` accepts
/// yields one spec.  The spec `id` is the directory name, and `eager = true`.
/// Results are sorted by id for determinism.
///
/// Admission is delegated to the loader ON PURPOSE, and this is the whole point
/// of the function.  A scanner that decides "this is a model directory" by its
/// own criterion will eventually disagree with the component that actually
/// opens the directory, and when it does, the user is told their model is fine
/// and then told it cannot be loaded -- two contradictory messages about one
/// directory, neither naming the real cause.  The only validator that cannot
/// drift from the loader is the loader.
///
/// Returns an error if `dir` is not readable or no model directories are found.
pub fn from_models_dir(dir: &Path) -> anyhow::Result<Vec<ModelSpec>> {
    Ok(onnx_genai_model_io::discover_model_directories(dir)?
        .into_iter()
        .map(|entry| ModelSpec {
            preset: None,
            package_variant: None,
            id: entry.id,
            path: entry.path.into(),
            eager: true,
            warmup: false,
            pinned: false,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_file(dir: &Path, name: &str, content: &str) {
        let path = dir.join(name);
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(content.as_bytes()).unwrap();
    }

    fn make_model_subdir(parent: &Path, name: &str) {
        let d = parent.join(name);
        std::fs::create_dir_all(&d).unwrap();
        // Both files, because the LOADER requires both. The fixture previously
        // wrote only tokenizer.json and passed, which is precisely the drift
        // this module now forbids: a test fixture is itself a claim about what
        // counts as a model directory, and it was the fourth such claim.
        write_file(&d, "tokenizer.json", r#"{"version":"1.0"}"#);
        write_file(&d, "model.onnx", "not a real graph, but a real file");
    }

    #[test]
    fn parse_toml_minimal() {
        let toml = r#"
[[models]]
id   = "llm-a"
path = "/models/a"
"#;
        let config: ModelsConfig = toml::from_str(toml).unwrap();
        let config = config.validate().unwrap();
        assert_eq!(config.models.len(), 1);
        assert_eq!(config.models[0].id, "llm-a");
        assert_eq!(config.models[0].path.as_ref(), Path::new("/models/a"));
        assert!(config.models[0].eager, "eager defaults to true");
        assert!(!config.models[0].warmup, "warmup defaults to false");
    }

    #[test]
    fn parse_toml_with_eager_false() {
        let toml = r#"
[[models]]
id    = "llm-a"
path  = "/models/a"
eager = false
"#;
        let config: ModelsConfig = toml::from_str(toml).unwrap();
        let config = config.validate().unwrap();
        assert!(!config.models[0].eager);
    }

    #[test]
    fn parse_toml_with_warmup() {
        let toml = r#"
[[models]]
id     = "llm-a"
path   = "/models/a"
warmup = true
"#;
        let config: ModelsConfig = toml::from_str(toml).unwrap();
        let config = config.validate().unwrap();
        assert!(config.models[0].warmup);
    }

    #[test]
    fn parse_json_minimal() {
        let json = r#"{"models":[{"id":"my-model","path":"/models/x"}]}"#;
        let config: ModelsConfig = serde_json::from_str(json).unwrap();
        let config = config.validate().unwrap();
        assert_eq!(config.models[0].id, "my-model");
        assert!(config.models[0].eager);
        assert!(!config.models[0].warmup);
    }

    #[test]
    fn parse_json_eager_false() {
        let json = r#"{"models":[{"id":"m","path":"/p","eager":false}]}"#;
        let config: ModelsConfig = serde_json::from_str(json).unwrap();
        let config = config.validate().unwrap();
        assert!(!config.models[0].eager);
    }

    #[test]
    fn parse_json_warmup() {
        let json = r#"{"models":[{"id":"m","path":"/p","warmup":true}]}"#;
        let config: ModelsConfig = serde_json::from_str(json).unwrap();
        let config = config.validate().unwrap();
        assert!(config.models[0].warmup);
    }

    #[test]
    fn duplicate_id_is_rejected() {
        let toml = r#"
[[models]]
id   = "dup"
path = "/a"

[[models]]
id   = "dup"
path = "/b"
"#;
        let config: ModelsConfig = toml::from_str(toml).unwrap();
        let err = config.validate().unwrap_err();
        assert!(
            err.to_string().contains("duplicate model id"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn empty_models_list_is_rejected() {
        let toml = r#"models = []"#;
        let config: ModelsConfig = toml::from_str(toml).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("at least one entry"));
    }

    #[test]
    fn empty_id_is_rejected() {
        let toml = r#"
[[models]]
id   = ""
path = "/a"
"#;
        let config: ModelsConfig = toml::from_str(toml).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("id must not be empty"));
    }

    #[test]
    fn whitespace_id_is_rejected() {
        let toml = r#"
[[models]]
id   = "   "
path = "/a"
"#;
        let config: ModelsConfig = toml::from_str(toml).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("id must not be empty"));
    }

    #[test]
    fn from_file_detects_toml_by_extension() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        write_file(
            dir.path(),
            "config.toml",
            r#"[[models]]
id   = "x"
path = "/x"
"#,
        );
        let config = ModelsConfig::from_file(&path).unwrap();
        assert_eq!(config.models[0].id, "x");
    }

    #[test]
    fn from_file_detects_json_by_extension() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        write_file(
            dir.path(),
            "config.json",
            r#"{"models":[{"id":"y","path":"/y"}]}"#,
        );
        let config = ModelsConfig::from_file(&path).unwrap();
        assert_eq!(config.models[0].id, "y");
    }

    #[test]
    fn from_file_rejects_unknown_extension() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        write_file(dir.path(), "config.yaml", "models: []");
        let err = ModelsConfig::from_file(&path).unwrap_err();
        assert!(err.to_string().contains("unsupported config file format"));
    }

    #[test]
    fn models_dir_scan_returns_sorted_specs() {
        let dir = tempfile::tempdir().unwrap();
        make_model_subdir(dir.path(), "model-b");
        make_model_subdir(dir.path(), "model-a");
        // A non-model dir should be ignored
        std::fs::create_dir(dir.path().join("not-a-model")).unwrap();
        // A file should be ignored
        write_file(dir.path(), "readme.txt", "hello");

        let specs = from_models_dir(dir.path()).unwrap();
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].id, "model-a");
        assert_eq!(specs[1].id, "model-b");
        assert!(specs[0].eager);
        assert_eq!(specs[0].path, dir.path().join("model-a").into());
    }

    #[test]
    fn models_dir_scan_empty_dir_returns_error() {
        let dir = tempfile::tempdir().unwrap();
        let err = from_models_dir(dir.path()).unwrap_err();
        assert!(err.to_string().contains("no model directories found"));
    }

    #[test]
    fn models_dir_scan_requires_model_marker_file() {
        let dir = tempfile::tempdir().unwrap();
        // A dir without any of the marker files is not a model dir
        std::fs::create_dir(dir.path().join("empty-subdir")).unwrap();
        let err = from_models_dir(dir.path()).unwrap_err();
        assert!(err.to_string().contains("no model directories found"));
    }

    /// Weights alone are not a model directory.
    ///
    /// This is not hypothetical: a `mobilenetv2/` directory containing exactly
    /// one `model.onnx` and no tokenizer sits in the shared models directory
    /// this project is developed against. The previous OR-of-markers heuristic
    /// ADMITTED it, so a vision model was registered as a text-generation model
    /// and failed later, at load, with an error naming the wrong cause.
    #[test]
    fn models_dir_scan_rejects_weights_without_a_tokenizer() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path().join("mobilenetv2");
        std::fs::create_dir_all(&d).unwrap();
        write_file(&d, "model.onnx", "weights, but nothing to tokenise with");

        let err = from_models_dir(dir.path()).unwrap_err();
        assert!(err.to_string().contains("no model directories found"));
        // and the rejection must say WHY, naming the directory it rejected --
        // a silent skip is what made this class of mistake unreportable.
        assert!(
            err.to_string().contains("mobilenetv2"),
            "rejection must name the directory it skipped, got: {err}"
        );
        assert!(
            err.to_string().contains("tokenizer.json"),
            "rejection must carry the loader's reason, got: {err}"
        );
    }
}
