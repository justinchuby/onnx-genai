//! Startup source syntax shared by the standalone and unified CLIs.
//!
//! A repository file is an artifact selector, never a declaration of executable
//! topology. The Hub planner separately resolves the authored package contract.
use std::ffi::OsString;

/// Translate llama.cpp's multi-character, single-dash server options before
/// clap parses either binary. Preserve non-Unicode paths and the `--` boundary.
pub fn normalize_server_args(
    command: &clap::Command,
    args: impl IntoIterator<Item = OsString>,
) -> anyhow::Result<Vec<OsString>> {
    let mut built = command.clone();
    built.build();
    let mut current = &built;
    let mut output = Vec::new();
    let mut positional = false;
    let mut values_left = 0usize;
    let mut required_left = 0usize;
    let mut allow_hyphen = false;
    for (index, mut argument) in args.into_iter().enumerate() {
        if index == 0 || positional {
            output.push(argument);
            continue;
        }
        let looks_flag = argument
            .to_str()
            .is_some_and(|value| value.starts_with('-'));
        if values_left != 0 && (required_left != 0 || allow_hyphen || !looks_flag) {
            values_left -= 1;
            required_left = required_left.saturating_sub(1);
            output.push(argument);
            continue;
        }
        values_left = 0;
        required_left = 0;
        if argument == "--" {
            positional = true;
            output.push(argument);
            continue;
        }
        let source_surface = current.get_arguments().any(|arg| arg.get_id() == "hf_repo");
        if source_surface {
            argument = match argument.to_str() {
                Some("-hf" | "-hfr") => "--hf-repo".into(),
                Some("-hff") => "--hf-file".into(),
                Some("-np") => "--parallel".into(),
                Some("-jf") => "--json-schema-file".into(),
                Some(value)
                    if ["-hf=", "-hfr=", "-hff="]
                        .iter()
                        .any(|prefix| value.starts_with(prefix)) =>
                {
                    anyhow::bail!(
                        "unsupported source argument {argument:?}; llama.cpp requires separate option and value: use -hf owner/repository or -hff path/file.gguf"
                    )
                }
                _ => argument,
            };
        }
        if let Some(value) = argument.to_str() {
            if let Some(subcommand) = current.find_subcommand(value) {
                current = subcommand;
            } else {
                let (flag, attached) = value
                    .split_once('=')
                    .map_or((value, false), |(flag, _)| (flag, true));
                if let Some(arg) = current.get_arguments().find(|arg| {
                    flag.strip_prefix("--").is_some_and(|name| {
                        arg.get_long() == Some(name)
                            || arg
                                .get_all_aliases()
                                .is_some_and(|aliases| aliases.contains(&name))
                    }) || (flag.len() == 2
                        && flag.starts_with('-')
                        && arg.get_short() == flag.chars().nth(1))
                }) && arg.get_action().takes_values()
                {
                    let range = arg
                        .get_num_args()
                        .unwrap_or_else(|| clap::builder::ValueRange::new(1));
                    values_left = range.max_values().saturating_sub(usize::from(attached));
                    required_left = range.min_values().saturating_sub(usize::from(attached));
                    allow_hyphen = arg.is_allow_hyphen_values_set();
                }
            }
        }
        output.push(argument);
    }
    Ok(output)
}

/// Validated exact, case-sensitive repository-relative file selector.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "String", into = "String")]
pub(crate) struct RepositoryFile(std::sync::Arc<str>);
impl RepositoryFile {
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}
impl TryFrom<String> for RepositoryFile {
    type Error = anyhow::Error;
    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::from_shared(value.into())
    }
}
impl RepositoryFile {
    pub(crate) fn shared_text(&self) -> std::sync::Arc<str> {
        std::sync::Arc::clone(&self.0)
    }
    fn from_shared(value: std::sync::Arc<str>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !value.is_empty()
                && value.len() <= 4096
                && !value.contains(['\\', '\0'])
                && !value.chars().any(char::is_control)
                && value
                    .split('/')
                    .all(|part| !matches!(part, "" | "." | "..")),
            "hf-file {value:?} must be an exact repository-relative path of at most 4096 bytes without empty, '.' or '..' components; copy the published file path from the repository listing"
        );
        Ok(Self(value))
    }
}
impl From<RepositoryFile> for String {
    fn from(value: RepositoryFile) -> Self {
        value.0.to_string()
    }
}

#[derive(Clone)]
enum FileSelection {
    Automatic,
    Exact(RepositoryFile),
}
#[derive(Clone)]
struct FileOverride {
    selection: FileSelection,
    origin: crate::model_preset::OptionOrigin,
}
#[derive(Clone, Default)]
pub(crate) struct SourceOverrides {
    file: Option<FileOverride>,
    projector: Option<bool>,
}
impl SourceOverrides {
    pub(crate) fn from_options(
        options: &crate::model_preset::PresetOptions,
    ) -> anyhow::Result<Self> {
        let file = options
            .get("hf-file")
            .map(|value| {
                let selection = if value.value.is_empty() {
                    FileSelection::Automatic
                } else {
                    FileSelection::Exact(RepositoryFile::from_shared(value.value.shared_text())?)
                };
                Ok::<_, anyhow::Error>(FileOverride {
                    selection,
                    origin: value.origin.clone(),
                })
            })
            .transpose()?;
        let projector = options
            .get("mmproj-auto")
            .map(|value| crate::model_preset::parse_bool(&value.value, "mmproj-auto"))
            .transpose()?;
        Ok(Self { file, projector })
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.file.is_none() && self.projector.is_none()
    }
    pub(crate) fn apply(
        &self,
        mut request: crate::model_hub::HubModel,
    ) -> anyhow::Result<crate::model_hub::HubModel> {
        if let Some(file) = &self.file
            && (request.file().is_none()
                || !matches!(
                    file.origin,
                    crate::model_preset::OptionOrigin::Global { .. }
                        | crate::model_preset::OptionOrigin::Environment
                ))
        {
            request = request.with_file(match &file.selection {
                FileSelection::Automatic => None,
                FileSelection::Exact(file) => Some(file.clone()),
            });
        }
        if let Some(enabled) = self.projector {
            request = request.with_mmproj_auto(enabled);
        }
        Ok(request)
    }
}

/// Router children render the retained key map; a standalone executable uses
/// its ordered direct invocation. Hub artifact metadata decides preset routing.
#[derive(Default)]
pub(crate) enum StartupOutputMode {
    #[default]
    Router,
    Direct(Option<crate::startup_constraint_arg::CapturedConstraint>),
}
impl StartupOutputMode {
    fn model_runtime(
        &self,
        options: &crate::model_preset::PresetOptions,
    ) -> anyhow::Result<crate::ModelPresetRuntime> {
        match self {
            Self::Router => crate::ModelPresetRuntime::resolve(options),
            Self::Direct(selected) => {
                crate::ModelPresetRuntime::resolve_direct(options, selected.as_ref())
            }
        }
    }
    fn catalog_runtime(
        &self,
        options: &crate::model_preset::PresetOptions,
    ) -> anyhow::Result<crate::ModelPresetRuntime> {
        match self {
            Self::Router => crate::ModelPresetRuntime::catalog_defaults(options),
            Self::Direct(selected) => {
                crate::ModelPresetRuntime::resolve_direct(options, selected.as_ref())
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct StartupSources {
    pub(crate) hf_repo: Option<String>,
    pub(crate) hf_file: Option<String>,
    pub(crate) alias: Option<String>,
    pub(crate) preset_path: Option<std::path::PathBuf>,
    pub(crate) output_mode: StartupOutputMode,
    #[cfg(test)]
    pub(crate) hub: Option<crate::model_hub::HubClient>,
}

fn option<'a>(options: &'a crate::model_preset::PresetOptions, key: &str) -> Option<&'a str> {
    options
        .get(key)
        .map(|value| value.value.as_str())
        .filter(|value| !value.is_empty())
}
fn hub_request(
    repository: String,
    file: Option<String>,
    options: &crate::model_preset::PresetOptions,
) -> anyhow::Result<crate::model_hub::HubModel> {
    SourceOverrides::from_options(options)?.apply(
        crate::model_hub::HubModel::new(repository, "main".into())?.with_file(
            file.filter(|file| !file.is_empty())
                .map(RepositoryFile::try_from)
                .transpose()?,
        ),
    )
}
fn validate_local_file_scope(options: &crate::model_preset::PresetOptions) -> anyhow::Result<()> {
    if let Some(value) = options.get("hf-file") {
        anyhow::ensure!(
            value.value.is_empty()
                || !matches!(
                    value.origin,
                    crate::model_preset::OptionOrigin::Section { .. }
                ),
            "preset hf-file {:?} is scoped to a local model path rather than hf-repo; declare its repository or remove the section's file selector",
            value.value
        );
    }
    Ok(())
}
fn eager(options: &crate::model_preset::PresetOptions) -> anyhow::Result<bool> {
    option(options, "load-on-startup")
        .map(|value| crate::model_preset::parse_bool(value, "load-on-startup"))
        .transpose()
        .map(|value| value.unwrap_or(false))
}
fn deduplicate(options: &crate::model_preset::PresetOptions) -> anyhow::Result<bool> {
    option(options, "dedup-cache-models")
        .map(|value| crate::model_preset::parse_bool(value, "dedup-cache-models"))
        .transpose()
        .map(|value| value.unwrap_or(false))
}

#[derive(Clone)]
enum CatalogBase {
    Local(Box<crate::ModelSpec>),
    Cached(std::sync::Arc<crate::model_cache::PublishedPackage>),
}
fn base_options(base: Option<&CatalogBase>, id: &str) -> crate::model_preset::PresetOptions {
    use crate::model_preset::{OptionOrigin, PresetOptions, PresetValue};
    let mut options = PresetOptions::new();
    let origin = OptionOrigin::Catalog { id: id.into() };
    let mut insert = |key: &str, value: String| {
        options.insert(
            key.into(),
            PresetValue {
                value: value.into(),
                origin: origin.clone(),
            },
        );
    };
    match base {
        Some(CatalogBase::Local(spec)) => {
            if let Some(path) = spec.path.to_str() {
                insert("model", path.to_owned());
            }
        }
        Some(CatalogBase::Cached(package)) => {
            insert("hf-repo", package.request().repository_selector());
            if let Some(file) = package.request().selected_file() {
                options.insert(
                    "hf-file".into(),
                    PresetValue {
                        value: crate::model_preset::PresetText::from_shared(file.shared_text()),
                        origin,
                    },
                );
            }
        }
        None => {}
    }
    options
}

enum PreparedSource {
    Local(Box<crate::ModelSpec>),
    Remote(crate::model_hub::HubModel),
}
struct PreparedModel {
    id: String,
    source: PreparedSource,
    runtime: crate::ModelPresetRuntime,
    eager: bool,
    deduplicate: bool,
}
fn prepare_declaration(
    id: &str,
    base: Option<&CatalogBase>,
    presets: &crate::model_preset::ModelPresets,
    invocation: &crate::model_preset::PresetOptions,
) -> anyhow::Result<PreparedModel> {
    use crate::model_preset::{OptionOrigin, PresetOptions};
    use anyhow::Context;
    let empty = PresetOptions::new();
    let section = presets.models.get(id).unwrap_or(&empty);
    let options = presets.cascade_with_base(&base_options(base, id), section, invocation);
    let mut runtime = crate::ModelPresetRuntime::resolve(&options)
        .with_context(|| format!("resolve runtime options for preset [{id}]"))?;
    if let Some(CatalogBase::Local(spec)) = base {
        runtime.warmup = spec.warmup;
    }
    let source = if option(&options, "hf-repo").is_some() {
        // Upstream keeps these as independent fields: a nonempty hf-repo
        // overrides model, including an inherited/local path. Never load both.
        let request = if matches!(options["hf-repo"].origin, OptionOrigin::Catalog { .. }) {
            let Some(CatalogBase::Cached(package)) = base else {
                anyhow::bail!(
                    "preset [{id}] lost its typed cached repository source; rebuild the catalog before loading"
                )
            };
            SourceOverrides::from_options(&options)?.apply(package.request().clone())?
        } else {
            SourceOverrides::from_options(&options)?
                .apply(options["hf-repo"].value.repository_request()?)?
        };
        PreparedSource::Remote(request)
    } else {
        let original = match base {
            Some(CatalogBase::Local(spec)) => Some(spec.as_ref()),
            _ => None,
        };
        let typed_path =
            original.filter(|spec| spec.path.to_str().is_none() && !section.contains_key("model"));
        let path = typed_path.map(|spec| spec.path.clone()).or_else(|| options.get("model").filter(|value| !value.value.is_empty()).map(|value| value.value.shared_path())).with_context(|| format!("preset [{id}] has no model or hf-repo after global/base/section layering; declare a source (an explicitly empty source does not revive its old binding)"))?;
        validate_local_file_scope(&options)?;
        if typed_path.is_some() {
            runtime
                .origins
                .insert("model".into(), OptionOrigin::Catalog { id: id.into() });
        }
        let mut spec = original.cloned().unwrap_or_else(|| crate::ModelSpec {
            id: id.into(),
            path: path.clone(),
            package_variant: None,
            eager: false,
            warmup: false,
            preset: None,
            pinned: false,
        });
        spec.id = id.into();
        spec.path = path;
        spec.eager = eager(&options)?;
        spec.preset = Some(runtime.clone());
        PreparedSource::Local(Box::new(spec))
    };
    Ok(PreparedModel {
        id: id.into(),
        source,
        runtime,
        eager: eager(&options)?,
        deduplicate: deduplicate(&options)?,
    })
}

fn inherit_catalog_sections(
    bases: &mut std::collections::BTreeMap<String, CatalogBase>,
    presets: &crate::model_preset::ModelPresets,
) -> anyhow::Result<()> {
    let mut canonical = std::collections::BTreeMap::<String, Vec<CatalogBase>>::new();
    for (id, source) in bases.iter() {
        canonical
            .entry(crate::model_preset::ModelPresets::canonical_name(id))
            .or_default()
            .push(source.clone());
    }
    for name in presets.models.keys() {
        if let std::collections::btree_map::Entry::Vacant(entry) = bases.entry(name.clone())
            && let Some(matches) = canonical.get(name)
        {
            anyhow::ensure!(
                matches.len() == 1,
                "preset [{name}] matches multiple case-sensitive catalog variants after INI tag canonicalization; choose a distinct alias with explicit hf-repo or model source"
            );
            entry.insert(matches[0].clone());
        }
    }
    Ok(())
}

fn configure_catalog_defaults(
    state: &crate::AppState,
    presets: &crate::model_preset::ModelPresets,
    invocation: &crate::model_preset::PresetOptions,
    output_mode: &StartupOutputMode,
) -> anyhow::Result<()> {
    let defaults = presets.cascade(&Default::default(), invocation);
    state
        .registry
        .set_startup_defaults(output_mode.catalog_runtime(&defaults)?)?;
    state
        .registry
        .set_startup_source_defaults(SourceOverrides::from_options(&defaults)?)?;
    Ok(())
}
fn install_preset_catalog(
    state: &crate::AppState,
    locals: Vec<crate::ModelSpec>,
    presets: &crate::model_preset::ModelPresets,
    invocation: &crate::model_preset::PresetOptions,
) -> anyhow::Result<Vec<String>> {
    use std::collections::{BTreeMap, BTreeSet};
    configure_catalog_defaults(state, presets, invocation, &StartupOutputMode::Router)?;
    let mut bases = BTreeMap::new();
    let mut names = BTreeSet::new();
    for package in state.registry.cached_packages()? {
        // Non-model files remain visible to file management, but global
        // autoload must not treat a cached configuration/opaque file as a model.
        if !package.plan().is_preset() && !package.plan().is_file_artifact() {
            names.insert(package.id().to_owned());
        }
        bases.insert(package.id().to_owned(), CatalogBase::Cached(package));
    }
    for spec in locals {
        names.insert(spec.id.clone());
        bases.insert(spec.id.clone(), CatalogBase::Local(Box::new(spec)));
    }
    inherit_catalog_sections(&mut bases, presets)?;
    names.extend(presets.models.keys().cloned());
    let mut eager_ids = Vec::new();
    let mut resolved_paths = crate::models_config::SharedModelPaths::default();
    for id in names {
        if matches!(bases.get(&id), Some(CatalogBase::Cached(_)))
            && !presets.models.contains_key(&id)
        {
            // Cached source fields are model-level values, above [*]. Runtime
            // defaults and future source controls do not discard cache ownership.
            let options = presets.cascade_with_base(
                &base_options(bases.get(&id), &id),
                &Default::default(),
                invocation,
            );
            state
                .registry
                .set_cached_startup_defaults(&id, crate::ModelPresetRuntime::resolve(&options)?)?;
            if eager(&options)? {
                eager_ids.push(id);
            }
            continue;
        }
        let PreparedModel {
            id,
            source,
            runtime,
            eager,
            deduplicate,
        } = prepare_declaration(&id, bases.get(&id), presets, invocation)?;
        match source {
            PreparedSource::Local(mut spec) => {
                if let Some(manager) = &state.model_manager {
                    spec.path = resolved_paths.resolve_with(&spec.path, |path| {
                        manager.resolve_startup_local_path(path)
                    })?;
                }
                state
                    .registry
                    .register_startup_preset(*spec, None, deduplicate)?;
            }
            PreparedSource::Remote(request) => {
                anyhow::ensure!(
                    state.model_manager.is_some(),
                    "preset [{id}] requires --model-cache-dir for owned, resumable remote downloads; configure that directory before loading"
                );
                state
                    .registry
                    .register_remote_preset(id.clone(), request, runtime, deduplicate)?;
            }
        }
        if eager {
            eager_ids.push(id);
        }
    }
    Ok(eager_ids)
}

/// A router declaration is metadata, not a path, transfer or model allocation.
/// Only a single -hf model, its preset file, and explicitly eager declarations
/// resolve network/storage before bind; other sources resolve at first load.
pub(crate) async fn prepare_catalog(
    mut specs: Vec<crate::ModelSpec>,
    config: crate::ServerConfig,
    sources: StartupSources,
    invocation: &crate::model_preset::PresetOptions,
) -> anyhow::Result<crate::AppState> {
    use crate::model_preset::ModelPresets;
    use anyhow::Context;
    let StartupSources {
        hf_repo,
        hf_file,
        alias,
        preset_path,
        output_mode,
        #[cfg(test)]
        hub,
    } = sources;
    let local_presets = preset_path
        .as_deref()
        .map(ModelPresets::from_file)
        .transpose()?;
    let empty = ModelPresets {
        global: Default::default(),
        models: Default::default(),
    };
    let mut local_base = Vec::new();
    if let Some(presets) = &local_presets {
        if config.model_cache_dir.is_some() {
            local_base = std::mem::take(&mut specs);
        } else {
            let mut bases: std::collections::BTreeMap<_, _> = specs
                .drain(..)
                .map(|spec| (spec.id.clone(), CatalogBase::Local(Box::new(spec))))
                .collect();
            inherit_catalog_sections(&mut bases, presets)?;
            let names: std::collections::BTreeSet<_> =
                bases.keys().chain(presets.models.keys()).cloned().collect();
            for id in names {
                let prepared = prepare_declaration(&id, bases.get(&id), presets, invocation)?;
                let PreparedSource::Local(spec) = prepared.source else {
                    anyhow::bail!(
                        "preset [{id}] uses a remote source but --model-cache-dir is absent; configure an owned cache before starting the router"
                    )
                };
                specs.push(*spec);
            }
        }
    } else {
        for spec in &mut specs {
            spec.preset = Some(output_mode.model_runtime(invocation)?);
        }
    }
    anyhow::ensure!(
        !specs.is_empty() || config.model_cache_dir.is_some(),
        "startup has no local executable model; remote or empty preset routers require --model-cache-dir so downloads have an explicit owner and resumable storage"
    );
    let state = crate::AppState::load_from_specs(specs, config)?;
    #[cfg(test)]
    let state = {
        let mut state = state;
        if let Some(hub) = hub {
            state.model_manager = state
                .model_manager
                .take()
                .map(|manager| manager.into_test_hub(hub));
        }
        state
    };
    let mut eager_ids = Vec::new();
    if let Some(presets) = &local_presets {
        if state.model_manager.is_some() {
            eager_ids = install_preset_catalog(&state, local_base, presets, invocation)?;
        } else {
            configure_catalog_defaults(&state, presets, invocation, &StartupOutputMode::Router)?;
        }
    } else if hf_repo.is_none() {
        // Cache-only startup retains cache provenance; source overrides are
        // materialized lazily for existing and subsequently published models.
        configure_catalog_defaults(&state, &empty, invocation, &output_mode)?;
    } else {
        state
            .registry
            .set_startup_defaults(crate::ModelPresetRuntime::catalog_defaults(invocation)?)?;
    }
    if let Some(repository) = hf_repo {
        let manager = state.model_manager.as_ref().context("--hf-repo requires --model-cache-dir; choose an operator-owned cache directory for pinned resumable downloads")?;
        let package = manager
            .download_for_startup(hub_request(repository, hf_file, invocation)?)
            .await?;
        if package.plan().is_preset() {
            anyhow::ensure!(
                alias.is_none(),
                "--model-id cannot rename a router preset catalog; name models in its INI sections instead"
            );
            let origin = std::path::PathBuf::from(format!(
                "hf://{}/{}/preset.ini",
                package.request().repository(),
                package.plan().commit()
            ));
            let parsed = ModelPresets::parse(&origin, &package.preset_bytes()?)?;
            eager_ids = install_preset_catalog(&state, Vec::new(), &parsed, invocation)?;
        } else {
            let mut spec = package.executable_spec().context("startup Hub download succeeded but this artifact selection cannot execute; select one complete supported primary GGUF, an authored nxrt package, or a preset repository")?;
            spec.id = alias.unwrap_or_else(|| package.id().to_owned());
            let runtime = output_mode.model_runtime(invocation)?;
            state.registry.set_startup_defaults(runtime.clone())?;
            spec.preset = Some(runtime);
            let id = spec.id.clone();
            state
                .registry
                .register_startup_preset(spec, Some(package), false)?;
            state.registry.select_startup_default(&id)?;
            eager_ids.push(id);
        }
    }
    let mut loaded = std::collections::BTreeSet::new();
    for id in eager_ids {
        if loaded.insert(id.clone()) {
            state.registry.load(&id).await?;
        }
    }
    Ok(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{Body, to_bytes},
        http::{Request, StatusCode},
    };
    use serde_json::{Value, json};
    use std::{
        collections::BTreeMap,
        sync::{
            Arc, Mutex,
            atomic::{AtomicBool, Ordering},
        },
    };
    use tower::ServiceExt;

    type Repository = BTreeMap<String, Vec<u8>>;
    struct SourceHub {
        client: crate::model_hub::HubClient,
        trace: Arc<Mutex<Vec<String>>>,
        fail: Arc<AtomicBool>,
        task: tokio::task::JoinHandle<()>,
    }
    impl Drop for SourceHub {
        fn drop(&mut self) {
            self.task.abort();
        }
    }
    async fn source_hub(repositories: BTreeMap<String, Repository>) -> SourceHub {
        use axum::{Router, extract::Request, response::IntoResponse, routing::get};
        use sha2::{Digest, Sha256};
        let trace = Arc::new(Mutex::new(Vec::new()));
        let fail = Arc::new(AtomicBool::new(false));
        let seen = trace.clone();
        let failed = fail.clone();
        let router = Router::new().fallback_service(get(move |request: Request| {
            let repositories = repositories.clone(); let seen = seen.clone(); let failed = failed.clone();
            async move {
                let path = request.uri().path();
                seen.lock().unwrap().push(path.into());
                for (repository, files) in &repositories {
                    if path == format!("/api/models/{repository}/revision/main") || path == format!("/api/models/{repository}/revision/{}", "a".repeat(40)) {
                        let siblings = files.iter().map(|(name, bytes)| json!({"rfilename":name,"size":bytes.len(),"lfs":{"size":bytes.len(),"sha256":format!("{:x}",Sha256::digest(bytes))}})).collect::<Vec<_>>();
                        return axum::Json(json!({"sha":"a".repeat(40),"siblings":siblings})).into_response();
                    }
                    let prefix = format!("/{repository}/resolve/{}/", "a".repeat(40));
                    if let Some(bytes) = path.strip_prefix(&prefix).and_then(|name| files.get(name)) {
                        if failed.load(Ordering::SeqCst) { return StatusCode::SERVICE_UNAVAILABLE.into_response(); }
                        if let Some(range) = request.headers().get("range").and_then(|value| value.to_str().ok()) {
                            seen.lock().unwrap().push(format!("range:{range}"));
                            let start = range.strip_prefix("bytes=").and_then(|value|value.strip_suffix('-')).unwrap().parse::<usize>().unwrap();
                            return (StatusCode::PARTIAL_CONTENT, [("content-range", format!("bytes {start}-{}/{}", bytes.len()-1, bytes.len()))], bytes[start..].to_vec()).into_response();
                        }
                        return bytes.clone().into_response();
                    }
                }
                StatusCode::NOT_FOUND.into_response()
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/", listener.local_addr().unwrap())
            .parse()
            .unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        SourceHub {
            client: crate::model_hub::HubClient::for_test_endpoint(endpoint),
            trace,
            fail,
            task,
        }
    }
    fn config(root: &std::path::Path) -> crate::ServerConfig {
        crate::ServerConfig {
            model_cache_dir: Some(root.into()),
            enable_model_management_endpoints: true,
            ..Default::default()
        }
    }
    fn delete_path(id: &str) -> String {
        let mut url = reqwest::Url::parse("http://local/models").unwrap();
        url.query_pairs_mut().append_pair("model", id);
        format!("{}?{}", url.path(), url.query().unwrap())
    }
    async fn call(
        router: axum::Router,
        method: &str,
        path: &str,
        value: Value,
    ) -> (StatusCode, Value) {
        let response = router
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&value).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    #[test]
    fn catalog_source_layers_preserve_local_binding_and_explicit_remote_precedence() {
        use crate::model_preset::{ModelPresets, OptionOrigin, PresetOptions, PresetValue};
        let local = CatalogBase::Local(Box::new(crate::ModelSpec {
            id: "local".into(),
            path: std::path::Path::new("actual/package").into(),
            package_variant: Some("authored".into()),
            eager: false,
            warmup: true,
            preset: None,
            pinned: false,
        }));
        let file = ModelPresets::parse(
            std::path::Path::new("sources.ini"),
            b"[*]\nmodel=global/package\n[local]\ntemp=0\n",
        )
        .unwrap();
        let prepared =
            prepare_declaration("local", Some(&local), &file, &PresetOptions::new()).unwrap();
        let PreparedSource::Local(spec) = prepared.source else {
            panic!("lost local source")
        };
        assert_eq!(spec.path.as_ref(), std::path::Path::new("actual/package"));
        assert_eq!(spec.package_variant.as_deref(), Some("authored"));
        assert!(spec.warmup);
        let file = ModelPresets::parse(
            std::path::Path::new("sources.ini"),
            b"[*]\nhf-repo=owner/global\n[local]\nmodel=section/package\nhf-file=section.gguf\n",
        )
        .unwrap();
        let invocation = PresetOptions::from([(
            "hf-file".into(),
            PresetValue {
                value: "cli.gguf".into(),
                origin: OptionOrigin::CommandLine,
            },
        )]);
        let prepared = prepare_declaration("local", Some(&local), &file, &invocation).unwrap();
        let PreparedSource::Remote(request) = prepared.source else {
            panic!("nonempty hf-repo must override model")
        };
        assert_eq!(request.repository(), "owner/global");
        assert_eq!(request.file(), Some("cli.gguf"));
        assert!(prepared.runtime.warmup);
        let file = ModelPresets::parse(
            std::path::Path::new("sources.ini"),
            b"[*]\nhf-repo=owner/global\n[local]\nhf-repo=\nmodel=section/package\n",
        )
        .unwrap();
        let prepared =
            prepare_declaration("local", Some(&local), &file, &PresetOptions::new()).unwrap();
        let PreparedSource::Local(spec) = prepared.source else {
            panic!("explicit empty hf-repo must clear global")
        };
        assert_eq!(spec.path.as_ref(), std::path::Path::new("section/package"));
        let names = (0..1024)
            .map(|i| format!("[model{i}]\n"))
            .collect::<String>();
        let local = ModelPresets::parse(
            std::path::Path::new("shared-local.ini"),
            format!(
                "[*]\nmodel={}\n{names}",
                "p".repeat(crate::model_preset::PRESET_BYTES / 2)
            )
            .as_bytes(),
        )
        .unwrap();
        let remote = ModelPresets::parse(
            std::path::Path::new("shared-remote.ini"),
            format!(
                "[*]\nhf-repo=owner/repo:Q8_0\nhf-file={}file.gguf\n{names}",
                "路".repeat(1000)
            )
            .as_bytes(),
        )
        .unwrap();
        let mut paths = Vec::new();
        let mut requests = Vec::new();
        for id in local.models.keys() {
            let PreparedSource::Local(spec) =
                prepare_declaration(id, None, &local, &PresetOptions::new())
                    .unwrap()
                    .source
            else {
                panic!("expected shared local source")
            };
            if let Some(first) = paths.first() {
                assert!(Arc::ptr_eq(first, &spec.path));
            }
            paths.push(spec.path);
            let PreparedSource::Remote(request) =
                prepare_declaration(id, None, &remote, &PresetOptions::new())
                    .unwrap()
                    .source
            else {
                panic!("expected shared remote source")
            };
            if let Some(first) = requests.first() {
                assert!(request.shares_source_backing_with(first));
            }
            requests.push(request);
        }
        let mut resolver = crate::models_config::SharedModelPaths::default();
        let mut calls = 0;
        let mut resolved = Vec::new();
        for path in &paths {
            let actual = resolver
                .resolve_with(path, |_| {
                    calls += 1;
                    Ok("resolved/package".into())
                })
                .unwrap();
            if let Some(first) = resolved.first() {
                assert!(Arc::ptr_eq(first, &actual));
            }
            resolved.push(actual);
        }
        assert_eq!(
            calls, 1,
            "same immutable source must be canonicalized once per authority"
        );
        let another = crate::models_config::SharedModelPaths::default()
            .resolve_with(&paths[0], |_| Ok("another/package".into()))
            .unwrap();
        assert_ne!(
            another.as_ref(),
            resolved[0].as_ref(),
            "canonical proof cannot leak across cache authorities"
        );
    }

    fn source_command() -> clap::Command {
        clap::Command::new("nxrt")
            .subcommand(
                clap::Command::new("serve")
                    .arg(clap::Arg::new("hf_repo").long("hf-repo"))
                    .arg(clap::Arg::new("hf_file").long("hf-file"))
                    .arg(clap::Arg::new("parallel").long("parallel"))
                    .arg(
                        clap::Arg::new("chat_template")
                            .long("chat-template")
                            .allow_hyphen_values(true),
                    ),
            )
            .subcommand(
                clap::Command::new("generate").arg(
                    clap::Arg::new("prompt")
                        .long("prompt")
                        .allow_hyphen_values(true),
                ),
            )
    }

    #[test]
    fn source_aliases_never_rewrite_values_other_commands_or_equal_syntax() {
        // Hand-derived from upstream 918fe468 common/arg.cpp: arg_to_options
        // performs exact lookup, then consumes the following argv as a value.
        let command = source_command();
        let normalized = normalize_server_args(
            &command,
            [
                "nxrt",
                "serve",
                "--chat-template",
                "-hf",
                "-hff",
                "dir/model.gguf",
                "-hf",
                "owner/repo",
            ]
            .map(OsString::from),
        )
        .unwrap();
        let matches = command.clone().try_get_matches_from(normalized).unwrap();
        let serve = matches.subcommand_matches("serve").unwrap();
        assert_eq!(serve.get_one::<String>("chat_template").unwrap(), "-hf");
        assert_eq!(
            serve.get_one::<String>("hf_file").unwrap(),
            "dir/model.gguf"
        );
        let args = ["nxrt", "generate", "--prompt", "-hff"].map(OsString::from);
        assert_eq!(normalize_server_args(&command, args.clone()).unwrap(), args);
        for flag in ["-hf=owner/repo", "-hfr=owner/repo", "-hff=model.gguf"] {
            assert!(
                normalize_server_args(&command, ["nxrt", "serve", flag].map(OsString::from))
                    .unwrap_err()
                    .to_string()
                    .contains("separate option and value")
            );
        }
    }

    #[test]
    fn parallel_alias_respects_server_surface_and_argument_boundaries() {
        let command = source_command();
        let actual = normalize_server_args(
            &command,
            [
                "nxrt",
                "serve",
                "-np",
                "4",
                "--chat-template",
                "-np",
                "--",
                "-np",
            ]
            .map(OsString::from),
        )
        .unwrap();
        assert_eq!(
            actual,
            [
                "nxrt",
                "serve",
                "--parallel",
                "4",
                "--chat-template",
                "-np",
                "--",
                "-np"
            ]
            .map(OsString::from)
        );
        let other = ["nxrt", "generate", "--prompt", "-np"].map(OsString::from);
        assert_eq!(
            normalize_server_args(&command, other.clone()).unwrap(),
            other
        );
    }

    #[tokio::test]
    async fn cached_catalog_source_outranks_global_and_keeps_immutable_provenance() {
        use crate::model_preset::{ModelPresets, PresetOptions};
        let hub = source_hub(BTreeMap::from([(
            "owner/cached".into(),
            BTreeMap::from([
                ("kept.gguf".into(), b"GGUF-kept".to_vec()),
                ("new.gguf".into(), b"GGUF-new".to_vec()),
            ]),
        )]))
        .await;
        let root = tempfile::tempdir().unwrap();
        let state = prepare_catalog(
            Vec::new(),
            config(root.path()),
            StartupSources {
                hub: Some(hub.client.clone()),
                ..Default::default()
            },
            &Default::default(),
        )
        .await
        .unwrap();
        let request = crate::model_hub::HubModel::new("owner/cached:Q8_0".into(), "a".repeat(40))
            .unwrap()
            .with_file(Some(
                RepositoryFile::try_from("kept.gguf".to_owned()).unwrap(),
            ));
        let package = state
            .model_manager
            .as_ref()
            .unwrap()
            .download_for_startup(request.clone())
            .await
            .unwrap();
        let base = CatalogBase::Cached(package.clone());
        let mut identities = std::collections::BTreeSet::new();
        for repository in [
            "owner/repo",
            "org-name/repo.name:Q8_0",
            "org.name/repo-name:Small",
        ] {
            for file in ["模型/one.gguf", "模型/two.gguf"] {
                let selected = crate::model_hub::HubModel::new(repository.into(), "main".into())
                    .unwrap()
                    .with_file(Some(RepositoryFile::try_from(file.to_owned()).unwrap()));
                let ini = format!("[{}]\nhf-file=override.gguf\n", selected.id());
                let parsed =
                    ModelPresets::parse(std::path::Path::new("identity.ini"), ini.as_bytes())
                        .unwrap();
                assert!(
                    parsed.models.contains_key(selected.id()),
                    "generated ID must survive the actual pinned INI parser: {}",
                    selected.id()
                );
                assert_eq!(selected.repository_selector(), repository);
                assert_eq!(selected.file(), Some(file));
                assert!(
                    identities.insert(selected.id().to_owned()),
                    "different typed sources need distinct identities"
                );
            }
        }

        let ini = format!(
            "[*]\nhf-repo=owner/wrong\nhf-file=wrong.gguf\n[{}]\n",
            package.id()
        );
        let presets =
            ModelPresets::parse(std::path::Path::new("cached.ini"), ini.as_bytes()).unwrap();
        let before = hub.trace.lock().unwrap().len();
        let prepared =
            prepare_declaration(package.id(), Some(&base), &presets, &PresetOptions::new())
                .unwrap();
        let PreparedSource::Remote(actual) = prepared.source else {
            panic!("cached source must stay remote typed provenance")
        };
        assert_eq!(actual, request);
        let ini = format!(
            "[*]\nhf-repo=owner/wrong\n[{}]\nhf-file=new.gguf\n",
            package.id()
        );
        let presets =
            ModelPresets::parse(std::path::Path::new("cached.ini"), ini.as_bytes()).unwrap();
        let prepared =
            prepare_declaration(package.id(), Some(&base), &presets, &PresetOptions::new())
                .unwrap();
        let PreparedSource::Remote(actual) = prepared.source else {
            panic!("lost cached source")
        };
        assert_eq!(actual.repository(), "owner/cached");
        assert_eq!(actual.revision_identity().2, "a".repeat(40));
        assert_eq!(actual.file(), Some("new.gguf"));
        assert_eq!(
            hub.trace.lock().unwrap().len(),
            before,
            "catalog layering must not contact the Hub"
        );
    }

    #[tokio::test]
    async fn actual_cli_hf_file_propagates_through_preset_into_owned_download() {
        use clap::{Args, FromArgMatches};
        let command = crate::cli_support::ServeArgs::augment_args(clap::Command::new("server"));
        let argv = normalize_server_args(
            &command,
            [
                "server",
                "--models-preset",
                "not-opened.ini",
                "--model-cache-dir",
                "not-opened-cache",
                "-hff",
                "cli.gguf",
            ]
            .map(OsString::from),
        )
        .unwrap();
        let matches = command.try_get_matches_from(argv).unwrap();
        let invocation = crate::cli_support::ServeInvocation::from_matches(
            crate::cli_support::ServeArgs::from_arg_matches(&matches).unwrap(),
            &matches,
        )
        .unwrap();
        let presets = crate::model_preset::ModelPresets::parse(
            std::path::Path::new("router.ini"),
            b"[named]\nhf-repo=owner/cli\nhf-file=section.gguf\n",
        )
        .unwrap();
        let prepared = prepare_declaration("named", None, &presets, &invocation.options).unwrap();
        let PreparedSource::Remote(request) = prepared.source else {
            panic!("expected typed remote declaration")
        };
        let hub = source_hub(BTreeMap::from([(
            "owner/cli".into(),
            BTreeMap::from([
                ("cli.gguf".into(), b"GGUF-cli".to_vec()),
                ("section.gguf".into(), b"GGUF-section".to_vec()),
            ]),
        )]))
        .await;
        let root = tempfile::tempdir().unwrap();
        let state = prepare_catalog(
            Vec::new(),
            config(root.path()),
            StartupSources {
                hub: Some(hub.client.clone()),
                ..Default::default()
            },
            &Default::default(),
        )
        .await
        .unwrap();
        let package = state
            .model_manager
            .as_ref()
            .unwrap()
            .download_for_startup(request)
            .await
            .unwrap();
        assert_eq!(package.plan().artifacts().unwrap().primary, ["cli.gguf"]);
        let downloaded: Vec<_> = std::fs::read_dir(root.path())
            .unwrap()
            .map(|entry| entry.unwrap().path().join("cli.gguf"))
            .filter(|path| path.is_file())
            .collect();
        assert_eq!(downloaded.len(), 1);
        assert_eq!(std::fs::read(&downloaded[0]).unwrap(), b"GGUF-cli");
        assert!(!downloaded[0].with_file_name("section.gguf").exists());
        assert!(!package.is_executable());
    }

    #[tokio::test]
    async fn explicit_hf_file_overrides_quant_selects_complete_shards_and_persists_anchor() {
        let hub = source_hub(BTreeMap::from([(
            "owner/files".into(),
            BTreeMap::from([
                (
                    "nested/model-Q8_0-00001-of-00002.gguf".into(),
                    b"GGUF-one".to_vec(),
                ),
                (
                    "nested/model-Q8_0-00002-of-00002.gguf".into(),
                    b"GGUF-two".to_vec(),
                ),
                ("model-Q4_K_M.gguf".into(), b"GGUF-other".to_vec()),
                ("nested/mmproj-F16.gguf".into(), b"GGUF-projector".to_vec()),
            ]),
        )]))
        .await;
        let request = crate::model_hub::HubModel::new("owner/files:Q4_K_M".into(), "main".into())
            .unwrap()
            .with_file(Some(
                RepositoryFile::try_from("nested/model-Q8_0-00002-of-00002.gguf".to_owned())
                    .unwrap(),
            ));
        let limits = crate::model_hub::HubLimits {
            bytes: 1024 * 1024,
            files: 32,
        };
        let plan = hub.client.plan(request.clone(), limits).await.unwrap();
        let artifacts = plan.artifacts().unwrap();
        assert_eq!(
            artifacts.primary,
            [
                "nested/model-Q8_0-00001-of-00002.gguf",
                "nested/model-Q8_0-00002-of-00002.gguf"
            ]
        );
        assert_eq!(artifacts.sidecars[0].files, ["nested/mmproj-F16.gguf"]);
        let encoded = plan.encode().unwrap();
        assert_eq!(
            crate::model_hub::DownloadPlan::decode(&encoded, limits)
                .unwrap()
                .model(),
            &request
        );
        let missing = request.with_file(Some(
            RepositoryFile::try_from("NESTED/model-Q8_0-00002-of-00002.gguf".to_owned()).unwrap(),
        ));
        let error = hub.client.plan(missing, limits).await.unwrap_err();
        assert!(
            format!("{error:#}").contains("quant fallback is disabled"),
            "{error:#}"
        );
        assert!(
            !hub.trace
                .lock()
                .unwrap()
                .iter()
                .any(|path| path.contains("/resolve/"))
        );
    }

    #[tokio::test]
    async fn preset_http_download_is_cache_only_restartable_deletable_and_wins_over_file() {
        let hub = source_hub(BTreeMap::from([(
            "owner/preset".into(),
            BTreeMap::from([
                (
                    "preset.ini".into(),
                    b"[named]\nhf-repo=owner/model\n".to_vec(),
                ),
                ("model-Q4_K_M.gguf".into(), b"GGUF-unused".to_vec()),
            ]),
        )]))
        .await;
        let root = tempfile::tempdir().unwrap();
        let mut state = crate::AppState::load_from_specs(Vec::new(), config(root.path())).unwrap();
        state.model_manager = state
            .model_manager
            .take()
            .map(|manager| manager.into_test_hub(hub.client.clone()));
        let request = crate::model_hub::HubModel::new("owner/preset:absent".into(), "main".into())
            .unwrap()
            .with_file(Some(
                RepositoryFile::try_from("missing.gguf".to_owned()).unwrap(),
            ));
        let package = state
            .model_manager
            .as_ref()
            .unwrap()
            .download_for_startup(request)
            .await
            .unwrap();
        assert!(package.plan().is_preset());
        assert!(
            package
                .executable_spec()
                .unwrap_err()
                .is::<crate::model_cache::CacheOnlyArtifacts>()
        );
        assert_eq!(
            package
                .plan()
                .files()
                .map(|(name, _)| name)
                .collect::<Vec<_>>(),
            ["preset.ini"]
        );
        let cached_id = package.id().to_owned();
        drop(package);
        let router = crate::app(state.clone());
        let (status, listed) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(listed["data"][0]["executable"], false);
        let (status, error) =
            call(router, "POST", "/models/load", json!({"model":cached_id})).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{error}");
        drop(state);
        let state = crate::AppState::load_from_specs(Vec::new(), config(root.path())).unwrap();
        assert!(
            state.registry.cached_packages().unwrap()[0]
                .plan()
                .is_preset()
        );
        let (status, result) = call(
            crate::app(state),
            "DELETE",
            &delete_path(&cached_id),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert!(
            hub.trace
                .lock()
                .unwrap()
                .iter()
                .filter(|path| path.contains("/resolve/"))
                .all(|path| path.ends_with("/preset.ini"))
        );
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn preset_hub_artifact_kind_selects_direct_argv_or_router_callbacks() {
        use clap::{CommandFactory, FromArgMatches};
        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            serve: crate::cli_support::ServeArgs,
        }
        let authored = crate::preset_native_decoder::build();
        let fixture = authored.path();
        let native = [
            "inference_metadata.yaml",
            "model.onnx.textproto",
            "tokenizer.json",
        ]
        .into_iter()
        .map(|name| (name.into(), std::fs::read(fixture.join(name)).unwrap()))
        .collect();
        let hub=source_hub(BTreeMap::from([("owner/native".into(),native),("owner/preset".into(),BTreeMap::from([("preset.ini".into(),b"[*]\nbackend=native\ndevice=cpu\n[served]\nhf-repo=owner/native\nload-on-startup=true\n".to_vec())]))])).await;
        for (repository, last_grammar, id, is_router) in [
            ("owner/native", r#"root ::= "world""#, "owner/native", false),
            ("owner/preset", "root ::= ?", "served", true),
        ] {
            let matches = Cli::command()
                .try_get_matches_from([
                    "test",
                    "--hf-repo",
                    repository,
                    "--json-schema",
                    "{}",
                    "--grammar",
                    last_grammar,
                ])
                .unwrap();
            let args = Cli::from_arg_matches(&matches).unwrap().serve;
            let selected = args.output.selected_callback();
            let invocation =
                crate::cli_support::ServeInvocation::from_matches(args, &matches).unwrap();
            let root = tempfile::tempdir().unwrap();
            let cfg = crate::ServerConfig {
                parallel: crate::ParallelWorkerCount::ONE,
                engine_config: onnx_genai_engine::EngineConfig {
                    decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..config(root.path())
            };
            let state = prepare_catalog(
                Vec::new(),
                cfg,
                StartupSources {
                    hf_repo: Some(repository.into()),
                    output_mode: StartupOutputMode::Direct(selected),
                    hub: Some(hub.client.clone()),
                    ..Default::default()
                },
                &invocation.options,
            )
            .await
            .unwrap();
            let handle = state.registry.lookup_loaded(id).unwrap().unwrap();
            if is_router {
                assert_eq!(
                    handle
                        .output_constraint
                        .as_ref()
                        .unwrap()
                        .advertised_parameter(),
                    ("json_schema", json!({}))
                );
            } else {
                assert_eq!(
                    handle
                        .output_constraint
                        .as_ref()
                        .unwrap()
                        .advertised_parameter(),
                    ("grammar", json!(last_grammar))
                );
                let (status, output) = call(
                    crate::app(state.clone()),
                    "POST",
                    "/completion",
                    json!({"model":id,"prompt":[0],"n_predict":1,"return_tokens":true,"logit_bias":{"0":-1000,"1":-1000,"2":-1000,"3":-1000,"4":1000}}),
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{output}");
                assert_eq!(output["tokens"], json!([5]));
                assert_eq!(output["content"], "world");
            }
        }
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn remote_startup_preset_applies_real_native_context_sampling_and_retains_owner() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        let native = [
            "inference_metadata.yaml",
            "model.onnx.textproto",
            "tokenizer.json",
        ]
        .into_iter()
        .map(|name| (name.into(), std::fs::read(fixture.join(name)).unwrap()))
        .collect();
        let hub = source_hub(BTreeMap::from([
            ("owner/native".into(), native),
            ("owner/preset".into(), BTreeMap::from([("preset.ini".into(), b"[*]\nbackend=native\ndevice=cpu\nctx-size=8\ntemp=0.8\ntop-k=1\n[served]\nhf-repo=owner/native\nload-on-startup=true\ndedup-cache-models=true\ntemp=0\n".to_vec())])),
        ])).await;
        let root = tempfile::tempdir().unwrap();
        let state = prepare_catalog(
            Vec::new(),
            config(root.path()),
            StartupSources {
                hf_repo: Some("owner/preset".into()),
                hub: Some(hub.client.clone()),
                ..Default::default()
            },
            &Default::default(),
        )
        .await
        .unwrap();
        let handle = state.registry.lookup_loaded("served").unwrap().unwrap();
        let request_config = crate::ServerConfig {
            max_output_tokens: 16,
            ..state.config.clone()
        };
        assert_eq!(handle.model_max_context, Some(8));
        assert_eq!(
            handle.generation_defaults.as_ref().unwrap().temperature,
            Some(0.)
        );
        for (temperature, expected, greedy) in [(None, 0.0, true), (Some(0.5), 0.5, false)] {
            let mut body = json!({"model":"served","prompt":[0],"max_tokens":2});
            if let Some(temperature) = temperature {
                body["temperature"] = json!(temperature);
            }
            let request: crate::api::CompletionRequest = serde_json::from_value(body).unwrap();
            let prepared = crate::routes::prepare_completion(&request, &handle, &request_config)
                .unwrap_or_else(|error| panic!("{}", error.message));
            let crate::routes::CompletionGeneration::Plain(generation) = prepared.generation else {
                panic!("plain fixture must not become FIM")
            };
            assert_eq!(generation.options.max_context, Some(8));
            assert_eq!(generation.options.temperature, expected);
            assert_eq!(generation.options.greedy, greedy);
        }
        let request: crate::api::CompletionRequest =
            serde_json::from_value(json!({"model":"served","prompt":[0],"top_k":0})).unwrap();
        let prepared = crate::routes::prepare_completion(&request, &handle, &request_config)
            .unwrap_or_else(|error| panic!("{}", error.message));
        let crate::routes::CompletionGeneration::Plain(generation) = prepared.generation else {
            panic!("plain fixture")
        };
        assert_eq!(
            generation.options.top_k, 0,
            "explicit HTTP zero must clear the preset's positive top-k"
        );
        let router = crate::app(state.clone());
        let (status, generated) = call(router.clone(), "POST", "/completion", json!({"model":"served","prompt":[0],"n_predict":2,"temperature":0,"return_tokens":true})).await;
        assert_eq!(status, StatusCode::OK, "{generated}");
        assert_eq!(generated["tokens"], json!([1, 1]));
        let (status, listed) = call(router.clone(), "GET", "/models", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            listed["data"]
                .as_array()
                .unwrap()
                .iter()
                .any(|item| item["id"] == "served")
        );
        assert!(
            !listed["data"]
                .as_array()
                .unwrap()
                .iter()
                .any(|item| item["id"] == "owner/native")
        );
        let (status, error) = call(
            router,
            "DELETE",
            "/models?model=owner%2Fnative",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{error}");
        assert!(error.to_string().contains("owner"));
        drop(handle);
        drop(state);
        assert!(
            hub.trace
                .lock()
                .unwrap()
                .iter()
                .filter(|path| path.contains("/resolve/"))
                .all(|path| path.contains(&"a".repeat(40)))
        );
    }

    #[tokio::test]
    async fn startup_download_failure_is_terminal_and_resumes_from_persisted_plan() {
        let hub = source_hub(BTreeMap::from([(
            "owner/preset".into(),
            BTreeMap::from([(
                "preset.ini".into(),
                b"[configured]\nmodel=does-not-exist\n".to_vec(),
            )]),
        )]))
        .await;
        let root = tempfile::tempdir().unwrap();
        hub.fail.store(true, Ordering::SeqCst);
        let result = prepare_catalog(
            Vec::new(),
            config(root.path()),
            StartupSources {
                hf_repo: Some("owner/preset".into()),
                hub: Some(hub.client.clone()),
                ..Default::default()
            },
            &Default::default(),
        )
        .await;
        let error = result.err().expect("failed transfer must stop startup");
        assert!(format!("{error:#}").contains("resume"), "{error:#}");
        hub.fail.store(false, Ordering::SeqCst);
        let mut state = crate::AppState::load_from_specs(Vec::new(), config(root.path())).unwrap();
        assert!(
            state
                .registry
                .transfers()
                .unwrap()
                .iter()
                .all(|job| !job.snapshot().running)
        );
        state.model_manager = state
            .model_manager
            .take()
            .map(|manager| manager.into_test_hub(hub.client.clone()));
        let package = state
            .model_manager
            .as_ref()
            .unwrap()
            .download_for_startup(
                crate::model_hub::HubModel::new("owner/preset".into(), "main".into()).unwrap(),
            )
            .await
            .unwrap();
        assert!(package.plan().is_preset());
        assert!(state.registry.transfers().unwrap().is_empty());
        assert_eq!(
            hub.trace
                .lock()
                .unwrap()
                .iter()
                .filter(|path| path.starts_with("/api/"))
                .count(),
            1,
            "resume must reuse the immutable persisted plan"
        );
    }

    #[tokio::test]
    async fn explicit_opaque_file_keeps_sidecars_and_cache_identity_without_execution() {
        let hub = source_hub(BTreeMap::from([(
            "owner/opaque".into(),
            BTreeMap::from([
                ("weights/data.bin".into(), b"opaque authored bytes".to_vec()),
                ("weights/mmproj-F16.gguf".into(), b"GGUF-projector".to_vec()),
                ("model-Q4_K_M.gguf".into(), b"GGUF-unselected".to_vec()),
            ]),
        )]))
        .await;
        let root = tempfile::tempdir().unwrap();
        let mut cfg = config(root.path());
        cfg.model_cache_max_models = std::num::NonZeroUsize::new(1).unwrap();
        let error = prepare_catalog(
            Vec::new(),
            cfg.clone(),
            StartupSources {
                hf_repo: Some("owner/opaque".into()),
                hf_file: Some("weights/data.bin".into()),
                hub: Some(hub.client.clone()),
                ..Default::default()
            },
            &Default::default(),
        )
        .await
        .err()
        .expect("a file cannot become a graph");
        assert!(
            error.is::<crate::model_cache::CacheOnlyArtifacts>(),
            "{error:#}"
        );
        assert!(format!("{error:#}").contains("explicit file artifact"));
        let mut state = crate::AppState::load_from_specs(Vec::new(), cfg).unwrap();
        state.model_manager = state
            .model_manager
            .take()
            .map(|manager| manager.into_test_hub(hub.client.clone()));
        let package = state.registry.cached_packages().unwrap().pop().unwrap();
        assert!(package.plan().is_file_artifact());
        assert_eq!(package.artifacts().unwrap().primary, ["weights/data.bin"]);
        assert_eq!(
            package.artifacts().unwrap().sidecars[0].files,
            ["weights/mmproj-F16.gguf"]
        );
        let mut manifest: Value =
            serde_json::from_slice(&package.plan().encode().unwrap()).unwrap();
        manifest["file"] = json!("model-Q4_K_M.gguf");
        let error = crate::model_hub::DownloadPlan::decode(
            &serde_json::to_vec(&manifest).unwrap(),
            crate::model_hub::HubLimits {
                bytes: u64::MAX,
                files: usize::MAX,
            },
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("does not match hf-file"),
            "{error:#}"
        );
        let request = package.request().clone();
        drop(package);
        let before = hub.trace.lock().unwrap().len();
        let repeated = state
            .model_manager
            .as_ref()
            .unwrap()
            .download_for_startup(request)
            .await
            .unwrap();
        drop(repeated);
        assert_eq!(
            hub.trace.lock().unwrap().len(),
            before,
            "a covered exact file must not reserve a second model slot or refetch payload"
        );
        let (status, error) = call(
            crate::app(state),
            "POST",
            "/models",
            json!({"model":"owner/opaque","hf_file":"weights/data.bin"}),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::TOO_MANY_REQUESTS,
            "the ignored hf_file JSON field must not turn this distinct repository request into an exact-file cache hit: {error}"
        );
        assert!(
            hub.trace
                .lock()
                .unwrap()
                .iter()
                .filter(|path| path.contains("/resolve/"))
                .all(|path| !path.ends_with("/model-Q4_K_M.gguf"))
        );
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn explicit_file_does_not_rewrite_an_authored_native_variant() {
        let (client, trace, task) = crate::model_hub::tests::variant_hub(
            "tiny-native-engine",
            false,
            false,
            Some("distinct_named_roots"),
        )
        .await;
        let request = crate::model_hub::HubModel::new("owner/package:small".into(), "main".into())
            .unwrap()
            .with_file(Some(
                RepositoryFile::try_from("large/model.onnx.textproto".to_owned()).unwrap(),
            ));
        let error = client
            .plan(
                request,
                crate::model_hub::HubLimits {
                    bytes: 16 * 1024 * 1024,
                    files: 64,
                },
            )
            .await
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("authored manifest variant"),
            "{error:#}"
        );
        assert!(
            !trace
                .lock()
                .unwrap()
                .iter()
                .any(|path| path.ends_with("model.onnx.textproto")),
            "classification may read one bounded manifest, never the wrong graph payload"
        );
        let root = tempfile::tempdir().unwrap();
        let state = prepare_catalog(
            Vec::new(),
            config(root.path()),
            StartupSources {
                hub: Some(client.clone()),
                ..Default::default()
            },
            &Default::default(),
        )
        .await
        .unwrap();
        let package = state
            .model_manager
            .as_ref()
            .unwrap()
            .download_for_startup(
                crate::model_hub::HubModel::new("owner/package:small".into(), "main".into())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            package
                .executable_spec()
                .unwrap()
                .package_variant
                .as_deref(),
            Some("small")
        );
        let presets = crate::model_preset::ModelPresets::parse(
            std::path::Path::new("authored.ini"),
            b"[owner/package:small]\nbackend=native\ndevice=cpu\ntemp=0\nload-on-startup=true\n",
        )
        .unwrap();
        let before = trace.lock().unwrap().len();
        let eager =
            install_preset_catalog(&state, Vec::new(), &presets, &Default::default()).unwrap();
        assert_eq!(eager, ["owner/package:SMALL"]);
        for id in eager {
            state.registry.load(&id).await.unwrap();
        }
        let (status, output) = call(crate::app(state), "POST", "/completion", json!({"model":"owner/package:SMALL", "prompt":[0], "n_predict":1, "return_tokens":true})).await;
        assert_eq!(status, StatusCode::OK, "{output}");
        assert_eq!(output["tokens"], json!([1]));
        assert_eq!(
            trace.lock().unwrap().len(),
            before,
            "normalized routing name must retain cached authored variant without network resolution"
        );
        task.abort();
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn lazy_same_id_remote_preset_has_zero_startup_requests_and_coalesces_real_inference() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        let files = [
            "inference_metadata.yaml",
            "model.onnx.textproto",
            "tokenizer.json",
        ]
        .into_iter()
        .map(|name| (name.into(), std::fs::read(fixture.join(name)).unwrap()))
        .collect();
        let hub = source_hub(BTreeMap::from([("owner/native".into(), files)])).await;
        let root = tempfile::tempdir().unwrap();
        let catalog = tempfile::tempdir().unwrap();
        let ini = catalog.path().join("models.ini");
        std::fs::write(&ini, "[*]\nbackend=native\ndevice=cpu\ntemp=0\n[owner/native]\nhf-repo=owner/native\n[not-downloaded]\nhf-repo=owner/absent\n").unwrap();
        let mut cfg = config(root.path());
        cfg.model_cache_max_models = std::num::NonZeroUsize::new(1).unwrap();
        let state = prepare_catalog(
            Vec::new(),
            cfg,
            StartupSources {
                preset_path: Some(ini),
                hub: Some(hub.client.clone()),
                ..Default::default()
            },
            &Default::default(),
        )
        .await
        .unwrap();
        assert!(
            hub.trace.lock().unwrap().is_empty(),
            "lazy catalog startup must not resolve repository metadata or payloads"
        );
        assert!(state.registry.cached_packages().unwrap().is_empty());
        assert!(state.registry.transfers().unwrap().is_empty());
        assert_eq!(state.registry.statuses().unwrap().len(), 2);
        let router = crate::app(state.clone());
        let request =
            json!({"model":"owner/native","prompt":[0],"n_predict":2,"return_tokens":true});
        let (first, second) = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            tokio::join!(
                call(router.clone(), "POST", "/completion", request.clone()),
                call(router.clone(), "POST", "/completion", request)
            )
        })
        .await
        .expect("same-id publication must not deadlock on the Engine load guard");
        for (status, result) in [first, second] {
            assert_eq!(status, StatusCode::OK, "{result}");
            assert_eq!(result["tokens"], json!([1, 1]));
        }
        assert!(
            state
                .registry
                .lookup_loaded("owner/native")
                .unwrap()
                .is_some()
        );
        let trace = hub.trace.lock().unwrap();
        assert_eq!(
            trace
                .iter()
                .filter(|path| path.starts_with("/api/"))
                .count(),
            1
        );
        assert_eq!(
            trace
                .iter()
                .filter(|path| path.contains("/resolve/"))
                .count(),
            3
        );
        assert!(
            trace.iter().all(|path| path.contains("owner/native")),
            "an unused remote declaration must never be prefetched"
        );
    }

    fn assert_invalid_gguf_header(error: &Value) {
        assert!(
            error["error"]["message"].as_str().is_some_and(|message| {
                message.contains("invalid cached GGUF header")
                    && message.contains("unsupported GGUF version")
            }),
            "{error}"
        );
    }

    #[tokio::test]
    async fn lazy_artifact_catalog_preserves_429_and_retries_after_real_cache_cleanup() {
        let hub = source_hub(
            ["one", "two"]
                .into_iter()
                .map(|name| {
                    (
                        format!("owner/{name}"),
                        BTreeMap::from([(
                            "model-Q8_0.gguf".into(),
                            format!("GGUF-{name}").into_bytes(),
                        )]),
                    )
                })
                .collect(),
        )
        .await;
        let root = tempfile::tempdir().unwrap();
        let catalog = tempfile::tempdir().unwrap();
        let ini = catalog.path().join("models.ini");
        let section = |name: &str| {
            format!("[{name}]\nhf-repo=owner/{name}\nhf-file=model-Q8_0.gguf\nno-mmproj=true\n")
        };
        std::fs::write(&ini, section("one") + &section("two")).unwrap();
        let mut cfg = config(root.path());
        cfg.model_cache_max_models = std::num::NonZeroUsize::new(1).unwrap();
        let state = prepare_catalog(
            Vec::new(),
            cfg.clone(),
            StartupSources {
                preset_path: Some(ini.clone()),
                hub: Some(hub.client.clone()),
                ..Default::default()
            },
            &Default::default(),
        )
        .await
        .unwrap();
        assert!(hub.trace.lock().unwrap().is_empty());
        let router = crate::app(state.clone());
        let (status, error) = call(
            router.clone(),
            "POST",
            "/models/load",
            json!({"model":"one"}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert_invalid_gguf_header(&error);
        let managed_id = state.registry.cached_packages().unwrap()[0].id().to_owned();
        let (status, error) = call(
            router.clone(),
            "POST",
            "/models/load",
            json!({"model":"two"}),
        )
        .await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{error}");
        assert!(state.registry.transfers().unwrap().is_empty());
        assert!(
            !hub.trace
                .lock()
                .unwrap()
                .iter()
                .any(|path| path.contains("owner/two/resolve/")),
            "capacity denial must precede payload staging; its bounded plan may require metadata"
        );
        let (status, error) = call(router, "DELETE", &delete_path(&managed_id), Value::Null).await;
        assert_eq!(
            status,
            StatusCode::CONFLICT,
            "the configured preset must retain its real package owner: {error}"
        );
        drop(state);
        std::fs::write(&ini, section("two")).unwrap();
        let state = prepare_catalog(
            Vec::new(),
            cfg,
            StartupSources {
                preset_path: Some(ini),
                hub: Some(hub.client.clone()),
                ..Default::default()
            },
            &Default::default(),
        )
        .await
        .unwrap();
        let router = crate::app(state.clone());
        let (status, result) = call(
            router.clone(),
            "DELETE",
            &delete_path(&managed_id),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        let (status, error) = call(router, "POST", "/models/load", json!({"model":"two"})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert_invalid_gguf_header(&error);
        assert!(state.registry.transfers().unwrap().is_empty());
        assert_eq!(
            hub.trace
                .lock()
                .unwrap()
                .iter()
                .filter(|path| path.starts_with("/api/models/owner/two/"))
                .count(),
            2,
            "an earlier capacity-denied plan owned no stage; retry resolves the revision anew"
        );
    }

    #[tokio::test]
    async fn lazy_remote_failed_transfer_restarts_and_load_resumes_the_same_commit() {
        let hub = source_hub(BTreeMap::from([(
            "owner/retry".into(),
            BTreeMap::from([(
                "model-Q8_0.gguf".into(),
                b"GGUF-pinned-owned-payload".to_vec(),
            )]),
        )]))
        .await;
        let root = tempfile::tempdir().unwrap();
        let catalog = tempfile::tempdir().unwrap();
        let ini = catalog.path().join("models.ini");
        std::fs::write(
            &ini,
            "[owner/retry]\nhf-repo=owner/retry\nhf-file=model-Q8_0.gguf\nno-mmproj=true\n",
        )
        .unwrap();
        let mut cfg = config(root.path());
        cfg.model_cache_max_models = std::num::NonZeroUsize::new(1).unwrap();
        let state = prepare_catalog(
            Vec::new(),
            cfg.clone(),
            StartupSources {
                preset_path: Some(ini.clone()),
                hub: Some(hub.client.clone()),
                ..Default::default()
            },
            &Default::default(),
        )
        .await
        .unwrap();
        assert!(hub.trace.lock().unwrap().is_empty());
        hub.fail.store(true, Ordering::SeqCst);
        let (status, error) = call(
            crate::app(state.clone()),
            "POST",
            "/models/load",
            json!({"model":"owner/retry"}),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{error}");
        assert_eq!(state.registry.transfers().unwrap().len(), 1);
        assert!(!state.registry.transfers().unwrap()[0].snapshot().running);
        drop(state);
        hub.fail.store(false, Ordering::SeqCst);
        let state = prepare_catalog(
            Vec::new(),
            cfg,
            StartupSources {
                preset_path: Some(ini),
                hub: Some(hub.client.clone()),
                ..Default::default()
            },
            &Default::default(),
        )
        .await
        .unwrap();
        assert_eq!(state.registry.transfers().unwrap().len(), 1);
        let (status, error) = call(
            crate::app(state.clone()),
            "POST",
            "/models/load",
            json!({"model":"owner/retry"}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert_invalid_gguf_header(&error);
        assert!(state.registry.transfers().unwrap().is_empty());
        assert_eq!(state.registry.cached_packages().unwrap().len(), 1);
        let trace = hub.trace.lock().unwrap();
        assert_eq!(
            trace
                .iter()
                .filter(|path| path.starts_with("/api/"))
                .count(),
            1,
            "restart/load resume must reuse the persisted immutable plan"
        );
        assert!(
            trace
                .iter()
                .filter(|path| path.contains("/resolve/"))
                .all(|path| path.contains(&"a".repeat(40)))
        );
    }

    #[tokio::test]
    async fn cancelling_lazy_transfer_refunds_stage_and_keeps_typed_router_declaration() {
        let hub = source_hub(BTreeMap::from([(
            "owner/cancel".into(),
            BTreeMap::from([("model-Q8_0.gguf".into(), b"GGUF-cancel-and-retry".to_vec())]),
        )]))
        .await;
        let root = tempfile::tempdir().unwrap();
        let catalog = tempfile::tempdir().unwrap();
        let ini = catalog.path().join("models.ini");
        std::fs::write(
            &ini,
            "[owner/cancel]\nhf-repo=owner/cancel\nhf-file=model-Q8_0.gguf\nno-mmproj=true\n",
        )
        .unwrap();
        let mut cfg = config(root.path());
        cfg.model_cache_max_models = std::num::NonZeroUsize::new(1).unwrap();
        let state = prepare_catalog(
            Vec::new(),
            cfg,
            StartupSources {
                preset_path: Some(ini),
                hub: Some(hub.client.clone()),
                ..Default::default()
            },
            &Default::default(),
        )
        .await
        .unwrap();
        hub.fail.store(true, Ordering::SeqCst);
        let router = crate::app(state.clone());
        let (status, _) = call(
            router.clone(),
            "POST",
            "/models/load",
            json!({"model":"owner/cancel"}),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(state.registry.transfers().unwrap().len(), 1);
        let (status, result) = call(
            router.clone(),
            "DELETE",
            "/models?model=owner%2Fcancel",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert!(state.registry.is_remote_preset("owner/cancel").unwrap());
        assert!(state.registry.contains_available("owner/cancel").unwrap());
        assert!(state.registry.transfers().unwrap().is_empty());
        assert!(state.registry.cached_packages().unwrap().is_empty());
        assert!(!std::fs::read_dir(root.path()).unwrap().any(|entry| {
            entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".nxrt-stage-")
        }));
        hub.fail.store(false, Ordering::SeqCst);
        let (status, error) = call(
            router,
            "POST",
            "/models/load",
            json!({"model":"owner/cancel"}),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "retry must reserve the refunded single slot: {error}"
        );
        assert_invalid_gguf_header(&error);
        assert_eq!(state.registry.cached_packages().unwrap().len(), 1);
        assert_eq!(
            hub.trace
                .lock()
                .unwrap()
                .iter()
                .filter(|path| path.starts_with("/api/"))
                .count(),
            2,
            "explicit cancellation removes the old stage; a fresh load may resolve the revision again"
        );
    }

    #[tokio::test]
    async fn preset_negative_projector_policy_changes_actual_artifact_selection() {
        let hub = source_hub(BTreeMap::from([(
            "owner/policy".into(),
            BTreeMap::from([
                ("model-Q8_0.gguf".into(), b"GGUF-primary".to_vec()),
                ("mmproj-F16.gguf".into(), b"GGUF-projector".to_vec()),
            ]),
        )]))
        .await;
        let parsed = crate::model_preset::ModelPresets::parse(
            std::path::Path::new("policy.ini"),
            b"[model]\nhf-repo=owner/policy\nhf-file=model-Q8_0.gguf\nno-mmproj=true\n",
        )
        .unwrap();
        let options = parsed.layered("model", &Default::default()).unwrap();
        let disabled = hub_request(
            "owner/policy".into(),
            Some("model-Q8_0.gguf".into()),
            &options,
        )
        .unwrap();
        let default = hub_request(
            "owner/policy".into(),
            Some("model-Q8_0.gguf".into()),
            &Default::default(),
        )
        .unwrap();
        let limits = crate::model_hub::HubLimits {
            bytes: 1024 * 1024,
            files: 16,
        };
        let disabled = hub.client.plan(disabled, limits).await.unwrap();
        let default = hub.client.plan(default, limits).await.unwrap();
        assert_eq!(
            disabled.artifacts().unwrap().primary,
            default.artifacts().unwrap().primary
        );
        assert!(disabled.artifacts().unwrap().sidecars.is_empty());
        assert_eq!(
            default.artifacts().unwrap().sidecars[0].files,
            ["mmproj-F16.gguf"]
        );
    }

    #[tokio::test]
    async fn two_preset_files_in_one_repository_have_independent_owned_keys_and_wire_resume() {
        let hub = source_hub(BTreeMap::from([(
            "owner/multi".into(),
            BTreeMap::from([
                ("a/model-Q8_0.gguf".into(), b"GGUF-selected-a".to_vec()),
                ("b/model-Q8_0.gguf".into(), b"GGUF-selected-b".to_vec()),
            ]),
        )]))
        .await;
        let root = tempfile::tempdir().unwrap();
        let catalog = tempfile::tempdir().unwrap();
        let ini = catalog.path().join("models.ini");
        let section = |id: &str, directory: &str| {
            format!(
                "[{id}]\nhf-repo=owner/multi:Q4_K_M\nhf-file={directory}/model-Q8_0.gguf\nno-mmproj=true\n"
            )
        };
        std::fs::write(&ini, section("first", "a") + &section("second", "b")).unwrap();
        let mut cfg = config(root.path());
        cfg.model_cache_max_models = std::num::NonZeroUsize::new(2).unwrap();
        let state = prepare_catalog(
            Vec::new(),
            cfg.clone(),
            StartupSources {
                preset_path: Some(ini.clone()),
                hub: Some(hub.client.clone()),
                ..Default::default()
            },
            &Default::default(),
        )
        .await
        .unwrap();
        assert!(hub.trace.lock().unwrap().is_empty());
        let router = crate::app(state.clone());
        for name in ["first", "second"] {
            let (status, error) = call(
                router.clone(),
                "POST",
                "/models/load",
                json!({"model":name}),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "independent artifact selection must retain its download while refusing corrupt GGUF execution: {error}"
            );
            assert_invalid_gguf_header(&error);
        }
        let packages = state.registry.cached_packages().unwrap();
        assert_eq!(packages.len(), 2);
        assert_ne!(packages[0].id(), packages[1].id());
        let files: std::collections::BTreeSet<_> = packages
            .iter()
            .map(|package| package.request().file().unwrap().to_owned())
            .collect();
        assert_eq!(
            files,
            [
                "a/model-Q8_0.gguf".to_owned(),
                "b/model-Q8_0.gguf".to_owned()
            ]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
        );
        let first_id = packages
            .iter()
            .find(|package| package.request().file() == Some("a/model-Q8_0.gguf"))
            .unwrap()
            .id()
            .to_owned();
        let second_id = packages
            .iter()
            .find(|package| package.request().file() == Some("b/model-Q8_0.gguf"))
            .unwrap()
            .id()
            .to_owned();
        drop(packages);
        let before = hub.trace.lock().unwrap().len();
        let (status, value) =
            call(router.clone(), "POST", "/models", json!({"model":first_id})).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "known opaque ids must resume through stored typed provenance: {value}"
        );
        assert_eq!(hub.trace.lock().unwrap().len(), before);
        let (status, _) = call(
            router,
            "POST",
            "/models",
            json!({"model":format!("{first_id}-unknown")}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            hub.trace.lock().unwrap().len(),
            before,
            "unknown opaque keys must not be reverse-engineered into network sources"
        );
        drop(state);
        std::fs::write(&ini, section("second", "b")).unwrap();
        let state = prepare_catalog(
            Vec::new(),
            cfg,
            StartupSources {
                preset_path: Some(ini),
                hub: Some(hub.client.clone()),
                ..Default::default()
            },
            &Default::default(),
        )
        .await
        .unwrap();
        let (status, result) = call(
            crate::app(state.clone()),
            "DELETE",
            &delete_path(&first_id),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(state.registry.cached_packages().unwrap()[0].id(), second_id);
        let (status, error) = call(
            crate::app(state),
            "POST",
            "/models/load",
            json!({"model":"second"}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert_invalid_gguf_header(&error);
        assert_eq!(
            hub.trace.lock().unwrap().len(),
            before,
            "retained cached file selection should resolve offline after restart"
        );
    }

    #[test]
    fn source_alias_normalization_preserves_values_and_positional_boundary() {
        let args = [
            "nxrt",
            "serve",
            "-hfr",
            "owner/repo:Q8_0",
            "-hff",
            "dir/part.gguf",
            "--",
            "-hf",
        ];
        let command = clap::Command::new("nxrt").subcommand(
            clap::Command::new("serve")
                .arg(clap::Arg::new("hf_repo").long("hf-repo"))
                .arg(clap::Arg::new("hf_file").long("hf-file")),
        );
        assert_eq!(
            normalize_server_args(&command, args.map(OsString::from)).unwrap(),
            [
                "nxrt",
                "serve",
                "--hf-repo",
                "owner/repo:Q8_0",
                "--hf-file",
                "dir/part.gguf",
                "--",
                "-hf"
            ]
            .map(OsString::from)
        );
    }

    #[test]
    fn explicit_file_is_case_sensitive_opaque_and_cannot_escape_repository() {
        for name in [
            "weights/Model-00002-of-00003.gguf",
            "模型/weights.bin",
            "README.md",
        ] {
            let file = RepositoryFile::try_from(name.to_owned()).unwrap();
            assert_eq!(file.as_str(), name);
            assert_eq!(
                serde_json::from_str::<RepositoryFile>(&serde_json::to_string(&file).unwrap())
                    .unwrap(),
                file
            );
        }
        for name in [
            "",
            "/model.gguf",
            "../model",
            "a/../b",
            "a//b",
            "a/./b",
            "C:\\model",
            "a\nb",
            "a/",
        ] {
            let error = RepositoryFile::try_from(name.to_owned())
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("hf-file") && error.contains("repository-relative"),
                "{error}"
            );
        }
        assert!(serde_json::from_str::<RepositoryFile>(r#""../model""#).is_err());
    }
}

#[cfg(test)]
mod mmproj_source_override_sidecar_tests {
    use super::*;
    use crate::model_preset::{OptionOrigin, PresetOptions, PresetValue};
    fn selection(values: Option<&[&str]>) -> Option<Vec<String>> {
        values.map(|values| values.iter().map(|value| (*value).to_owned()).collect())
    }
    #[test]
    fn parsed_projector_override_applies_narrowly_to_real_hub_request() {
        let base =
            crate::model_hub::HubModel::new("owner/repo:Q4_K_M".into(), "actual-revision".into())
                .unwrap();
        for (initial, off, on) in [
            (None, Some(&[][..]), None),
            (Some(&[][..]), Some(&[][..]), Some(&["mmproj"][..])),
            (
                Some(&["mtp"][..]),
                Some(&["mtp"][..]),
                Some(&["mmproj", "mtp"][..]),
            ),
            (
                Some(&["mmproj", "eagle3"][..]),
                Some(&["eagle3"][..]),
                Some(&["mmproj", "eagle3"][..]),
            ),
        ] {
            let initial = base.clone().with_sidecars(selection(initial)).unwrap();
            assert_eq!(
                SourceOverrides::from_options(&PresetOptions::new())
                    .unwrap()
                    .apply(initial.clone())
                    .unwrap(),
                initial
            );
            for (enabled, expected) in [("false", off), ("true", on)] {
                let options = PresetOptions::from([(
                    "mmproj-auto".into(),
                    PresetValue {
                        value: enabled.into(),
                        origin: OptionOrigin::CommandLine,
                    },
                )]);
                let actual = SourceOverrides::from_options(&options)
                    .unwrap()
                    .apply(initial.clone())
                    .unwrap();
                let expected = base.clone().with_sidecars(selection(expected)).unwrap();
                assert_eq!(
                    actual, expected,
                    "auto={enabled} must preserve other requested roles and repository/quant/revision/file"
                );
            }
        }
        let invalid = PresetOptions::from([(
            "mmproj-auto".into(),
            PresetValue {
                value: "occasionally".into(),
                origin: OptionOrigin::CommandLine,
            },
        )]);
        assert!(SourceOverrides::from_options(&invalid).is_err());
    }
}
