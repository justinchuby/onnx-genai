//! Startup catalog resolution shared by all transports.
/// Validated exact, case-sensitive repository-relative file selector.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct RepositoryFile(std::sync::Arc<str>);
impl RepositoryFile {
    pub fn as_str(&self) -> &str {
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
    pub fn shared_text(&self) -> std::sync::Arc<str> {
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
pub struct SourceOverrides {
    file: Option<FileOverride>,
    projector: Option<bool>,
}
impl SourceOverrides {
    pub fn from_options(options: &crate::model_preset::PresetOptions) -> anyhow::Result<Self> {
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
    pub fn is_empty(&self) -> bool {
        self.file.is_none() && self.projector.is_none()
    }
    pub fn apply(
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
pub enum StartupOutputMode {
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
pub struct StartupSources {
    pub hf_repo: Option<String>,
    pub hf_file: Option<String>,
    pub alias: Option<String>,
    pub preset_path: Option<std::path::PathBuf>,
    pub output_mode: StartupOutputMode,
    #[cfg(any(test, feature = "test-support"))]
    pub hub: Option<crate::model_hub::HubClient>,
}

fn option<'a>(options: &'a crate::model_preset::PresetOptions, key: &str) -> Option<&'a str> {
    options
        .get(key)
        .map(|value| value.value.as_str())
        .filter(|value| !value.is_empty())
}
pub fn hub_request(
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
pub enum CatalogBase {
    Local(Box<crate::ModelSpec>),
    Cached(std::sync::Arc<crate::model_cache::PublishedPackage>),
}
pub fn base_options(base: Option<&CatalogBase>, id: &str) -> crate::model_preset::PresetOptions {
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

pub enum PreparedSource {
    Local(Box<crate::ModelSpec>),
    Remote(crate::model_hub::HubModel),
}
pub struct PreparedModel {
    id: String,
    pub source: PreparedSource,
    pub runtime: crate::ModelPresetRuntime,
    eager: bool,
    deduplicate: bool,
}
pub fn prepare_declaration(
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

pub fn inherit_catalog_sections(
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
    state: &crate::state::Runtime,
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
pub fn install_preset_catalog(
    state: &crate::state::Runtime,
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
pub async fn prepare_catalog(
    mut specs: Vec<crate::ModelSpec>,
    config: crate::state::RuntimeConfig,
    sources: StartupSources,
    invocation: &crate::model_preset::PresetOptions,
) -> anyhow::Result<crate::state::Runtime> {
    use crate::model_preset::ModelPresets;
    use anyhow::Context;
    let StartupSources {
        hf_repo,
        hf_file,
        alias,
        preset_path,
        output_mode,
        #[cfg(any(test, feature = "test-support"))]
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
    let state = crate::state::Runtime::load_from_specs(specs, config)?;
    #[cfg(any(test, feature = "test-support"))]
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
