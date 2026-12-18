//! Immutable Hub download plans. Remote names never become unvalidated local paths.
pub(crate) mod gguf;
mod package;
use anyhow::{Context, ensure};
pub(crate) use nxrt_model_io::gguf_catalog::{GgufArtifacts, SidecarKind};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, sync::Arc, time::Duration};
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};

const INFO_BYTES: usize = 8 * 1024 * 1024;
pub(crate) const STORED_PLAN_BYTES: u64 = INFO_BYTES as u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DownloadStatus {
    Complete,
    Paused,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct HubProgress<'a> {
    pub(crate) url: &'a str,
    pub(crate) done: u64,
    pub(crate) total: u64,
    pub(crate) package_bytes: u64,
    pub(crate) package_total: u64,
}
async fn until_paused<F: std::future::Future>(
    pause: &mut tokio::sync::watch::Receiver<bool>,
    operation: F,
) -> Option<F::Output> {
    if *pause.borrow() {
        return None;
    }
    tokio::select! {biased; _=pause.wait_for(|value|*value)=>None, result=operation=>Some(result)}
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HubModel {
    id: Arc<str>,
    repository: Arc<str>,
    variant: Option<Arc<str>>,
    revision: Arc<str>,
    sidecars: Option<Vec<SidecarKind>>,
    file: Option<crate::startup_source::RepositoryFile>,
}
impl HubModel {
    pub(crate) fn new(id: String, revision: String) -> anyhow::Result<Self> {
        let (repository, variant) = match id.split_once(':') {
            Some((repository, variant)) => (repository.to_owned(), Some(variant.to_owned())),
            None => (id, None),
        };
        Self::from_parts(repository, variant, revision)
    }
    fn from_parts(
        repository: String,
        variant: Option<String>,
        revision: String,
    ) -> anyhow::Result<Self> {
        if let Some(variant) = &variant {
            ensure!(
                valid_component(variant),
                "model variant {variant:?} must be a nonempty package variant or GGUF quant identifier using letters, digits, '.', '_' or '-'; use an explicitly published manifest variant or GGUF filename quant"
            );
        }
        let parts = repository.split('/').collect::<Vec<_>>();
        ensure!(
            (1..=2).contains(&parts.len()) && parts.iter().all(|part| valid_component(part)),
            "model {repository:?} must be a Hugging Face repository or owner/repository identifier; URLs and local paths are not package identifiers; use owner/repository[:variant] with an explicitly published model-package variant or GGUF filename quant"
        );
        ensure!(
            !revision.is_empty()
                && revision.len() <= 255
                && !revision.chars().any(char::is_control),
            "model revision must be a nonempty Git branch, tag or commit of at most 255 bytes"
        );
        let id = variant.as_ref().map_or_else(
            || repository.clone(),
            |variant| format!("{repository}:{variant}"),
        );
        Ok(Self {
            id: id.into(),
            repository: repository.into(),
            variant: variant.map(Into::into),
            revision: revision.into(),
            sidecars: None,
            file: None,
        })
    }
    pub(crate) fn revision_identity(&self) -> (&str, Option<&str>, &str, Option<&str>) {
        (
            &self.repository,
            self.variant(),
            &self.revision,
            self.file.as_ref().map(|file| file.as_str()),
        )
    }
    pub(crate) fn same_repository_revision(&self, other: &Self) -> bool {
        self.repository == other.repository
            && self.variant == other.variant
            && self.revision == other.revision
    }
    pub(crate) fn with_file(mut self, file: Option<crate::startup_source::RepositoryFile>) -> Self {
        self.file = file;
        let base = self.variant.as_ref().map_or_else(
            || self.repository.to_string(),
            |variant| format!("{}:{variant}", self.repository),
        );
        self.id = self
            .file
            .as_ref()
            .map_or(base, |file| {
                let mut identity = Sha256::new();
                identity.update(b"nxrt-hf-file\0");
                for component in [
                    self.repository.as_ref(),
                    self.variant.as_deref().unwrap_or(""),
                    file.as_str(),
                ] {
                    identity.update((component.len() as u64).to_le_bytes());
                    identity.update(component.as_bytes());
                }
                // No colon: pinned INI tag canonicalization must be the identity
                // function over managed keys, independently of repository/quant.
                format!("#hf-file-{:x}", identity.finalize())
            })
            .into();
        self
    }
    pub(crate) fn file(&self) -> Option<&str> {
        self.file.as_ref().map(|file| file.as_str())
    }
    pub(crate) fn selected_file(&self) -> Option<&crate::startup_source::RepositoryFile> {
        self.file.as_ref()
    }
    pub(crate) fn with_revision(mut self, revision: String) -> anyhow::Result<Self> {
        ensure!(
            !revision.is_empty()
                && revision.len() <= 255
                && !revision.chars().any(char::is_control),
            "model revision must be a nonempty Git branch, tag or commit of at most 255 bytes"
        );
        self.revision = revision.into();
        Ok(self)
    }
    pub(crate) fn with_sidecars(mut self, sidecars: Option<Vec<String>>) -> anyhow::Result<Self> {
        self.sidecars = sidecars
            .map(|values| {
                let mut kinds = BTreeSet::new();
                for value in values {
                    kinds.insert(SidecarKind::parse(&value)?);
                }
                Ok::<_, anyhow::Error>(kinds.into_iter().collect())
            })
            .transpose()?;
        Ok(self)
    }
    /// Override only automatic projector selection; preserve every other
    /// explicit sidecar and the automatic-versus-explicit distinction.
    pub(crate) fn with_mmproj_auto(mut self, enabled: bool) -> Self {
        match &mut self.sidecars {
            None if !enabled => self.sidecars = Some(Vec::new()),
            None => {}
            Some(kinds) if enabled => {
                if !kinds.contains(&SidecarKind::Mmproj) {
                    kinds.push(SidecarKind::Mmproj);
                    kinds.sort_unstable();
                }
            }
            Some(kinds) => kinds.retain(|kind| *kind != SidecarKind::Mmproj),
        }
        self
    }
    pub(crate) fn id(&self) -> &str {
        &self.id
    }
    #[cfg(test)]
    pub(crate) fn shares_source_backing_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.repository, &other.repository)
            && Arc::ptr_eq(&self.revision, &other.revision)
            && match (&self.variant, &other.variant) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
            && match (&self.file, &other.file) {
                (Some(a), Some(b)) => Arc::ptr_eq(&a.shared_text(), &b.shared_text()),
                (None, None) => true,
                _ => false,
            }
    }
    pub(crate) fn repository_selector(&self) -> String {
        self.variant.as_ref().map_or_else(
            || self.repository.to_string(),
            |variant| format!("{}:{variant}", self.repository),
        )
    }
    pub(crate) fn repository(&self) -> &str {
        &self.repository
    }
    pub(crate) fn variant(&self) -> Option<&str> {
        self.variant.as_deref()
    }
    fn requested_sidecars(&self) -> &[SidecarKind] {
        self.sidecars.as_deref().unwrap_or(&[SidecarKind::Mmproj])
    }
    pub(crate) fn package_selection(&self) -> nxrt_ort::ModelPackageSelection {
        nxrt_ort::ModelPackageSelection {
            variant: self.variant().map(str::to_owned),
            ..Default::default()
        }
    }
}
fn valid_component(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 96
        && value != "."
        && value != ".."
        && !value.starts_with('.')
        && !value.ends_with('.')
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HubLimits {
    pub(crate) bytes: u64,
    pub(crate) files: usize,
}
#[derive(Debug, Clone, PartialEq, Eq)]
struct DownloadFile {
    name: String,
    bytes: u64,
    sha256: Option<String>,
}
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(tag = "kind", content = "artifacts", rename_all = "snake_case")]
pub(crate) enum DownloadPurpose {
    ExecutablePackage,
    GgufArtifacts(GgufArtifacts),
    /// Downloaded configuration, interpreted only by explicit startup resolution.
    Preset,
    /// An explicitly selected non-GGUF file has no executable graph contract.
    FileArtifact(GgufArtifacts),
}

#[derive(Debug, Clone)]
pub(crate) struct DownloadPlan {
    model: HubModel,
    commit: String,
    files: Vec<DownloadFile>,
    bytes: u64,
    purpose: DownloadPurpose,
}
impl DownloadPlan {
    pub(crate) fn covers_request(&self, request: &HubModel) -> bool {
        (self.model.revision_identity() == request.revision_identity()
            || (self.is_preset() && self.model.same_repository_revision(request)))
            && (matches!(self.purpose, DownloadPurpose::Preset)
                || self.artifacts().is_some_and(|artifacts| {
                    request
                        .requested_sidecars()
                        .iter()
                        .all(|kind| artifacts.resolved_sidecars.contains(kind))
                }))
    }

    pub(crate) fn same_source(&self, other: &Self) -> bool {
        self.model.repository == other.model.repository && self.commit == other.commit
    }
    pub(crate) fn shares_file(&self, other: &Self, name: &str) -> bool {
        self.same_source(other)
            && self.files.iter().any(|f| f.name == name)
            && other.files.iter().any(|f| f.name == name)
    }
    /// Retain previously requested roles when adding sidecars at the same commit.
    pub(crate) fn augment(mut self, old: &Self, limits: HubLimits) -> anyhow::Result<Self> {
        ensure!(
            self.id() == old.id() && self.same_source(old),
            "GGUF augmentation for '{}' resolved another immutable commit; delete the old artifact set before changing revisions",
            self.id()
        );
        let (DownloadPurpose::GgufArtifacts(new_artifacts)
        | DownloadPurpose::FileArtifact(new_artifacts)) = &mut self.purpose
        else {
            anyhow::bail!("augmentation requires a GGUF artifact set")
        };
        let Some(old_artifacts) = old.artifacts() else {
            anyhow::bail!("cannot augment an executable package with GGUF artifacts")
        };
        ensure!(
            new_artifacts.primary == old_artifacts.primary,
            "GGUF augmentation changed the primary files for '{}'; delete the old artifact set before selecting another primary",
            self.model.id()
        );
        for sidecar in &old_artifacts.sidecars {
            if !new_artifacts
                .sidecars
                .iter()
                .any(|s| s.kind == sidecar.kind)
            {
                new_artifacts.sidecars.push(sidecar.clone());
            }
        }
        new_artifacts
            .resolved_sidecars
            .extend(old_artifacts.resolved_sidecars.iter().copied());
        for file in &old.files {
            if !self.files.iter().any(|f| f.name == file.name) {
                self.files.push(file.clone());
            }
        }
        self.recount(limits)?;
        Ok(self)
    }
    pub(crate) fn validate_artifact_shrink(&self, old: &Self) -> anyhow::Result<()> {
        ensure!(
            self.model == old.model && self.same_source(old),
            "GGUF sidecar cleanup changed model/source identity; restore the original immutable cache plan"
        );
        let new = self
            .artifacts()
            .context("sidecar cleanup requires artifact roles, not executable package assets")?;
        let old_roles = old
            .artifacts()
            .context("sidecar cleanup source has no GGUF artifact roles")?;
        ensure!(
            new.primary == old_roles.primary
                && new
                    .sidecars
                    .iter()
                    .all(|role| old_roles.sidecars.contains(role))
                && new
                    .resolved_sidecars
                    .is_subset(&old_roles.resolved_sidecars),
            "GGUF cleanup may only remove complete sidecar roles and coverage; preserve every primary and its exact immutable metadata"
        );
        ensure!(
            self.files.iter().all(|file| old.files.contains(file)),
            "GGUF cleanup changed retained file size/hash metadata; preserve immutable source facts"
        );
        for removed in old_roles
            .sidecars
            .iter()
            .filter(|role| !new.sidecars.contains(role))
        {
            ensure!(
                !new.resolved_sidecars.contains(&removed.kind),
                "GGUF cleanup left stale coverage for removed sidecar {:?}; invalidate it before publication",
                removed.kind
            );
        }
        Ok(())
    }
    pub(crate) fn remove_sidecar_files(
        mut self,
        removed: &BTreeSet<String>,
        limits: HubLimits,
    ) -> anyhow::Result<Option<Self>> {
        let (DownloadPurpose::GgufArtifacts(artifacts) | DownloadPurpose::FileArtifact(artifacts)) =
            &mut self.purpose
        else {
            anyhow::bail!("sidecar deletion requires cache-only file artifact roles")
        };
        ensure!(
            !artifacts.primary.iter().any(|name| removed.contains(name)),
            "sidecar deletion would remove primary GGUF files for '{}'; delete the model instead",
            self.model.id()
        );
        for sidecar in &artifacts.sidecars {
            if sidecar.files.iter().any(|name| removed.contains(name)) {
                artifacts.resolved_sidecars.remove(&sidecar.kind);
            }
        }
        artifacts
            .sidecars
            .retain(|s| !s.files.iter().any(|name| removed.contains(name)));
        let retained = artifacts.names();
        self.files.retain(|f| retained.contains(f.name.as_str()));
        if self.files.is_empty() {
            return Ok(None);
        }
        self.recount(limits)?;
        Ok(Some(self))
    }
    fn recount(&mut self, limits: HubLimits) -> anyhow::Result<()> {
        if let Some(artifacts) = self.artifacts() {
            artifacts.validate(&self.files.iter().map(|f| f.name.clone()).collect())?;
        }
        self.bytes = self.files.iter().try_fold(0u64, |sum, f| {
            sum.checked_add(f.bytes)
                .context("artifact byte accounting overflow")
        })?;
        ensure!(
            self.bytes <= limits.bytes && self.files.len() <= limits.files,
            "artifact set '{}' exceeds configured cache byte/file limits; remove artifacts or raise cache limits",
            self.id()
        );
        Ok(())
    }

    pub(crate) fn artifacts(&self) -> Option<&GgufArtifacts> {
        match &self.purpose {
            DownloadPurpose::GgufArtifacts(a) | DownloadPurpose::FileArtifact(a) => Some(a),
            DownloadPurpose::ExecutablePackage | DownloadPurpose::Preset => None,
        }
    }
    pub(crate) fn is_executable(&self) -> bool {
        matches!(self.purpose, DownloadPurpose::ExecutablePackage)
    }
    pub(crate) fn is_file_artifact(&self) -> bool {
        matches!(self.purpose, DownloadPurpose::FileArtifact(_))
    }
    pub(crate) fn is_preset(&self) -> bool {
        matches!(self.purpose, DownloadPurpose::Preset)
    }
    pub(crate) fn model(&self) -> &HubModel {
        &self.model
    }
    pub(crate) fn id(&self) -> &str {
        self.model.id()
    }
    pub(crate) fn commit(&self) -> &str {
        &self.commit
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
    pub(crate) fn file_count(&self) -> usize {
        self.files.len()
    }
    pub(crate) fn encode(&self) -> anyhow::Result<Vec<u8>> {
        let siblings = self.files.iter().map(|file| serde_json::json!({
            "rfilename":file.name, "size":file.bytes,
            "lfs":file.sha256.as_ref().map(|hash|serde_json::json!({"size":file.bytes,"sha256":hash}))
        })).collect::<Vec<_>>();
        let bytes = serde_json::to_vec(&serde_json::json!({
            "version":4, "repository":self.model.repository(), "variant":self.model.variant(), "revision":self.model.revision.as_ref(),
            "sidecars":self.model.sidecars, "file":self.model.file, "purpose":self.purpose,
            "sha":self.commit, "siblings":siblings
        }))
        .context("encode immutable cached model manifest")?;
        ensure!(
            bytes.len() <= INFO_BYTES,
            "cached model manifest exceeds {INFO_BYTES} bytes; select a package with fewer or shorter file paths"
        );
        Ok(bytes)
    }
    pub(crate) fn decode(bytes: &[u8], limits: HubLimits) -> anyhow::Result<Self> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Stored {
            version: u32,
            repository: String,
            variant: Option<String>,
            revision: String,
            sidecars: Option<Vec<SidecarKind>>,
            purpose: DownloadPurpose,
            file: Option<crate::startup_source::RepositoryFile>,
            sha: String,
            siblings: Vec<RepositoryFile>,
        }
        ensure!(
            bytes.len() <= INFO_BYTES,
            "cached model manifest exceeds {INFO_BYTES} bytes; restore a valid bounded cache manifest"
        );
        let stored: Stored = serde_json::from_slice(bytes)
            .context("parse cached model manifest; restore valid version-4 cache metadata")?;
        ensure!(
            stored.version == 4,
            "unsupported cached model manifest version {}; use a compatible nxrt build or a separate cache",
            stored.version
        );
        let mut model = HubModel::from_parts(stored.repository, stored.variant, stored.revision)?
            .with_file(stored.file);
        model.sidecars = stored.sidecars;
        Self::from_selected_info(
            model,
            RepositoryInfo {
                sha: stored.sha,
                siblings: stored.siblings,
            },
            limits,
            stored.purpose,
        )
    }
    pub(crate) fn files(&self) -> impl Iterator<Item = (&str, u64)> {
        self.files
            .iter()
            .map(|file| (file.name.as_str(), file.bytes))
    }
    fn from_info(model: HubModel, info: RepositoryInfo, limits: HubLimits) -> anyhow::Result<Self> {
        Self::from_selected_info(model, info, limits, DownloadPurpose::ExecutablePackage)
    }
    fn from_selected_info(
        model: HubModel,
        info: RepositoryInfo,
        limits: HubLimits,
        purpose: DownloadPurpose,
    ) -> anyhow::Result<Self> {
        validate_commit(&info.sha, model.id())?;
        ensure!(
            !info.siblings.is_empty() && info.siblings.len() <= limits.files,
            "Hub model '{}' contains {} files; require 1..={} files under the configured download limit",
            model.id(),
            info.siblings.len(),
            limits.files
        );
        let mut names = BTreeSet::new();
        let mut files = Vec::new();
        let mut bytes = 0_u64;
        for file in info.siblings {
            let name = file.rfilename;
            ensure!(
                valid_file(&name) && names.insert(name.clone()),
                "Hub file {name:?} has an unsafe, reserved or duplicate relative path; publish regular files beneath the package root"
            );
            let size = file.size.context(format!("Hub file {name:?} omits its size; request file metadata with blobs=true before downloading"))?;
            bytes = bytes
                .checked_add(size)
                .context("Hub download byte count overflow; select a smaller package")?;
            ensure!(
                bytes <= limits.bytes,
                "Hub package exceeds configured download limit {} bytes; choose a smaller package or raise --model-cache-max-bytes",
                limits.bytes
            );
            let sha256 = admit_lfs(&name, size, file.lfs.as_ref())?;
            files.push(DownloadFile {
                name,
                bytes: size,
                sha256,
            });
        }
        if let DownloadPurpose::GgufArtifacts(artifacts)
        | DownloadPurpose::FileArtifact(artifacts) = &purpose
        {
            artifacts.validate(&names)?;
        } else if matches!(purpose, DownloadPurpose::ExecutablePackage) {
            ensure!(
                model.file.is_none(),
                "cached executable package has an hf-file artifact selector; restore its authored variant-only package selection manifest"
            );
            ensure!(
                nxrt_metadata::METADATA_FILE_NAMES
                    .iter()
                    .any(|name| names.contains(*name))
                    || names.contains("manifest.json"),
                "Hub model '{}' is not an nxrt model package: no supported inference_metadata.yaml/yml/json or model-package manifest.json; export an ONNX package with explicit metadata before downloading it for serving",
                model.id()
            );
            ensure!(
                model.variant().is_none() || names.contains("manifest.json"),
                "Hub model '{}' requests a named variant but has no model-package manifest.json; publish the selected variant explicitly instead of inferring a graph or quantization from filenames",
                model.id()
            );
        }
        if matches!(purpose, DownloadPurpose::Preset) {
            ensure!(
                names.len() == 1
                    && names.contains("preset.ini")
                    && bytes <= crate::model_preset::PRESET_BYTES as u64,
                "cached preset must contain only root preset.ini and be at most {} bytes; restore a bounded immutable preset manifest",
                crate::model_preset::PRESET_BYTES
            );
        }
        if let DownloadPurpose::GgufArtifacts(artifacts) | DownloadPurpose::FileArtifact(artifacts) =
            &purpose
            && let Some(file) = &model.file
        {
            ensure!(
                artifacts.primary.iter().any(|name| name == file.as_str()),
                "cached explicit-file artifact does not match hf-file; restore its immutable selection manifest"
            );
        }
        if matches!(purpose, DownloadPurpose::FileArtifact(_)) {
            ensure!(
                model
                    .file
                    .as_ref()
                    .is_some_and(|file| !file.as_str().ends_with(".gguf")),
                "cached file artifact lacks its explicit non-GGUF selector; restore its immutable selection manifest"
            );
        }
        Ok(Self {
            purpose,
            model,
            commit: info.sha,
            files,
            bytes,
        })
    }
}
fn admit_lfs(name: &str, size: u64, lfs: Option<&LfsFile>) -> anyhow::Result<Option<String>> {
    lfs.map(|lfs| {
        ensure!(lfs.size == size && lfs.sha256.len() == 64 && lfs.sha256.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "Hub file {name:?} has inconsistent LFS size/hash metadata; repair the repository before downloading");
        Ok(lfs.sha256.to_ascii_lowercase())
    }).transpose()
}

fn validate_commit(commit: &str, model: &str) -> anyhow::Result<()> {
    ensure!(
        commit.len() == 40 && commit.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "Hub model {model:?} returned an invalid immutable Git commit; retry or repair the Hub endpoint"
    );
    Ok(())
}

fn valid_file(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 4096
        && !name.contains(['\\', ':'])
        && !name.chars().any(char::is_control)
        && name.split('/').all(|part| {
            !part.is_empty() && part != "." && part != ".." && !part.starts_with(".nxrt-")
        })
}

#[derive(Deserialize)]
struct RepositoryInfo {
    sha: String,
    siblings: Vec<RepositoryFile>,
}
#[derive(Deserialize)]
struct RepositoryFile {
    rfilename: String,
    size: Option<u64>,
    lfs: Option<LfsFile>,
}
#[derive(Deserialize)]
struct LfsFile {
    size: u64,
    sha256: String,
}

#[derive(Clone)]
pub(crate) struct HubClient {
    client: reqwest::Client,
    endpoint: reqwest::Url,
}
impl HubClient {
    #[cfg(test)]
    pub(crate) fn for_test_endpoint(endpoint: reqwest::Url) -> Self {
        Self {
            client: reqwest::Client::new(),
            endpoint,
        }
    }
    pub(crate) fn new() -> anyhow::Result<Self> {
        let mut headers = reqwest::header::HeaderMap::new();
        if let Ok(token) = std::env::var("HF_TOKEN") {
            let mut value = reqwest::header::HeaderValue::from_str(&format!("Bearer {token}"))
                .context("HF_TOKEN cannot be represented as an HTTP header; supply a valid Hub access token")?;
            value.set_sensitive(true);
            headers.insert(reqwest::header::AUTHORIZATION, value);
        }
        Ok(Self {
            client: reqwest::Client::builder()
                .default_headers(headers)
                .connect_timeout(Duration::from_secs(30))
                .read_timeout(Duration::from_secs(60))
                .build()
                .context("initialize Hugging Face download client")?,
            endpoint: reqwest::Url::parse("https://huggingface.co/").expect("static Hub URL"),
        })
    }
    fn url(&self, segments: &[&str]) -> reqwest::Url {
        let mut url = self.endpoint.clone();
        url.path_segments_mut()
            .expect("Hub base URL supports path segments")
            .pop_if_empty()
            .extend(segments);
        url
    }
    pub(crate) async fn plan(
        &self,
        model: HubModel,
        limits: HubLimits,
    ) -> anyhow::Result<DownloadPlan> {
        self.plan_at_commit(model, limits, None).await
    }
    pub(crate) async fn plan_at_commit(
        &self,
        model: HubModel,
        limits: HubLimits,
        commit: Option<&str>,
    ) -> anyhow::Result<DownloadPlan> {
        let mut segments = vec!["api", "models"];
        segments.extend(model.repository.split('/'));
        segments.extend(["revision", commit.unwrap_or(&model.revision)]);
        let mut url = self.url(&segments);
        url.query_pairs_mut().append_pair("blobs", "true");
        let mut response = self
            .client
            .get(url)
            .send()
            .await
            .with_context(|| {
                format!(
                    "fetch download metadata for model '{}'; check network and HF_TOKEN",
                    model.id()
                )
            })?
            .error_for_status()
            .with_context(|| {
                format!(
                    "Hub refused model '{}' revision {:?}; check repository access and revision",
                    model.id(),
                    model.revision
                )
            })?;
        let mut data = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .context("read Hub repository metadata")?
        {
            ensure!(
                chunk.len() <= INFO_BYTES.saturating_sub(data.len()),
                "Hub repository metadata exceeds {INFO_BYTES} bytes; select a smaller package"
            );
            data.extend_from_slice(&chunk);
        }
        let mut info: RepositoryInfo = serde_json::from_slice(&data)
            .context("parse Hub repository metadata; expected sha and sized file siblings")?;
        if info
            .siblings
            .iter()
            .any(|file| file.rfilename == "preset.ini")
        {
            info.siblings.retain(|file| file.rfilename == "preset.ini");
            return DownloadPlan::from_selected_info(model, info, limits, DownloadPurpose::Preset);
        }
        let executable = info
            .siblings
            .iter()
            .any(|file| nxrt_metadata::METADATA_FILE_NAMES.contains(&file.rfilename.as_str()));
        let has_gguf = info
            .siblings
            .iter()
            .any(|file| file.rfilename.ends_with(".gguf"));
        let prepared = if !executable && (has_gguf || model.file.is_some()) {
            self.probe_package_manifest(&model, &info, limits).await?
        } else {
            None
        };
        let executable = executable
            || (model.file.is_none() && !has_gguf)
            || prepared.as_ref().is_some_and(|p| p.declared);
        if executable {
            ensure!(
                model.file.is_none(),
                "hf-file {:?} selects one repository artifact, but model '{}' declares an executable nxrt package; omit --hf-file and select its authored manifest variant instead",
                model.file(),
                model.id()
            );
            ensure!(
                model.sidecars.as_ref().is_none_or(Vec::is_empty),
                "sidecars select GGUF artifacts, but model '{}' declares an executable nxrt package; omit sidecars to preserve its authored manifest assets",
                model.id()
            );
            self.select_package_files(&model, &mut info, limits, prepared)
                .await?;
            DownloadPlan::from_info(model, info, limits)
        } else {
            let requested = model.requested_sidecars();
            let artifacts = gguf::select(
                &mut info,
                model.variant(),
                model.file.as_ref().map(|file| file.as_str()),
                requested,
                limits.files,
            )?;
            let purpose = if model
                .file
                .as_ref()
                .is_some_and(|file| !file.as_str().ends_with(".gguf"))
            {
                DownloadPurpose::FileArtifact(artifacts)
            } else {
                DownloadPurpose::GgufArtifacts(artifacts)
            };
            DownloadPlan::from_selected_info(model, info, limits, purpose)
        }
    }
    pub(crate) fn file_url(&self, plan: &DownloadPlan, name: &str) -> reqwest::Url {
        self.immutable_file_url(&plan.model, &plan.commit, name)
    }
    fn immutable_file_url(&self, model: &HubModel, commit: &str, name: &str) -> reqwest::Url {
        let mut segments = model.repository.split('/').collect::<Vec<_>>();
        segments.extend(["resolve", commit]);
        segments.extend(name.split('/'));
        self.url(&segments)
    }

    /// Resume only an admitted, exclusively borrowed cache transfer.
    pub(crate) async fn download(
        &self,
        transfer: &mut crate::model_cache::PendingTransfer,
        pause: &mut tokio::sync::watch::Receiver<bool>,
        progress: impl Fn(HubProgress<'_>),
    ) -> anyhow::Result<DownloadStatus> {
        let plan = std::sync::Arc::clone(transfer.plan());
        let mut completed = 0_u64;
        for file in &plan.files {
            if *pause.borrow() {
                return Ok(DownloadStatus::Paused);
            }
            let url = self.file_url(&plan, &file.name);
            let mut output = transfer.open_file(&file.name).await?;
            let mut downloaded = output.metadata().await?.len();
            ensure!(
                downloaded <= file.bytes,
                "owned staged file {:?} exceeds its declared {} bytes; cancel this download and recreate it",
                file.name,
                file.bytes
            );
            let base = completed;
            let report = |done| {
                progress(HubProgress {
                    url: url.as_str(),
                    done,
                    total: file.bytes,
                    package_bytes: base + done,
                    package_total: plan.bytes,
                })
            };
            report(downloaded);
            let mut hash = Sha256::new();
            let mut remaining = downloaded;
            let mut buffer = [0_u8; 64 * 1024];
            output.seek(std::io::SeekFrom::Start(0)).await?;
            while remaining > 0 {
                if *pause.borrow() {
                    return Ok(DownloadStatus::Paused);
                }
                let count = usize::try_from(remaining.min(buffer.len() as u64))
                    .expect("bounded prefix buffer");
                let read = output
                    .read(&mut buffer[..count])
                    .await
                    .with_context(|| format!("read staged prefix for {:?}", file.name))?;
                ensure!(
                    read > 0,
                    "staged prefix for {:?} changed length while resuming; cancel and recreate the download",
                    file.name
                );
                hash.update(&buffer[..read]);
                remaining -= read as u64;
            }
            if downloaded == file.bytes {
                if file
                    .sha256
                    .as_ref()
                    .is_none_or(|expected| format!("{:x}", hash.clone().finalize()) == *expected)
                {
                    completed += downloaded;
                    continue;
                }
                // This is our own immutable-plan transfer, so a corrupt complete file can be retried safely.
                output.set_len(0).await?;
                output.seek(std::io::SeekFrom::Start(0)).await?;
                downloaded = 0;
                hash = Sha256::new();
                report(0);
            }
            let mut request = self.client.get(url.clone());
            if downloaded > 0 {
                request = request.header(reqwest::header::RANGE, format!("bytes={downloaded}-"));
            }
            let Some(response) = until_paused(pause, request.send()).await else {
                output.sync_all().await?;
                return Ok(DownloadStatus::Paused);
            };
            let mut response = response
                .with_context(|| {
                    format!(
                        "download pinned Hub file {:?} for model '{}'; check network and HF_TOKEN",
                        file.name,
                        plan.id()
                    )
                })?
                .error_for_status()
                .with_context(|| {
                    format!(
                        "Hub refused pinned file {:?} at {}; retry the download",
                        file.name, plan.commit
                    )
                })?;
            match response.status() {
                reqwest::StatusCode::OK => {
                    if downloaded > 0 {
                        output.set_len(0).await?;
                        output.seek(std::io::SeekFrom::Start(0)).await?;
                        downloaded = 0;
                        hash = Sha256::new();
                        report(0);
                    }
                }
                reqwest::StatusCode::PARTIAL_CONTENT => {
                    let actual = response
                        .headers()
                        .get(reqwest::header::CONTENT_RANGE)
                        .and_then(|value| value.to_str().ok());
                    ensure!(
                        file.bytes > 0,
                        "Hub returned a partial response for empty file {:?}; require a complete empty response",
                        file.name
                    );
                    let expected =
                        format!("bytes {}-{}/{}", downloaded, file.bytes - 1, file.bytes);
                    ensure!(
                        actual == Some(expected.as_str()),
                        "Hub file {:?} returned Content-Range {:?}, expected {:?}; retry without changing the immutable plan",
                        file.name,
                        actual,
                        expected
                    );
                }
                status => anyhow::bail!(
                    "Hub file {:?} returned unexpected status {status}; require a complete 200 response or validated 206 range",
                    file.name
                ),
            }
            if let Some(length) = response.content_length() {
                ensure!(
                    length <= file.bytes - downloaded,
                    "Hub file {:?} exceeds its declared {} bytes; reject the response before writing",
                    file.name,
                    file.bytes
                );
            }
            loop {
                let Some(chunk) = until_paused(pause, response.chunk()).await else {
                    output.sync_all().await?;
                    return Ok(DownloadStatus::Paused);
                };
                let Some(chunk) = chunk.with_context(|| {
                    format!(
                        "read Hub file {:?}; resume this incomplete download",
                        file.name
                    )
                })?
                else {
                    break;
                };
                ensure!(
                    chunk.len() as u64 <= file.bytes.saturating_sub(downloaded),
                    "Hub file {:?} exceeds its declared {} bytes; discard the response and retry the immutable plan",
                    file.name,
                    file.bytes
                );
                // Cancellation is cooperative: never interrupt an in-flight filesystem write.
                output.write_all(&chunk).await.with_context(|| {
                    format!(
                        "write staged Hub file {:?}; check cache disk capacity",
                        file.name
                    )
                })?;
                hash.update(&chunk);
                downloaded += chunk.len() as u64;
                report(downloaded);
            }
            output
                .sync_all()
                .await
                .with_context(|| format!("persist staged Hub file {:?}", file.name))?;
            ensure!(
                downloaded == file.bytes,
                "Hub file {:?} ended at {downloaded} bytes, expected {}; resume the incomplete download",
                file.name,
                file.bytes
            );
            if let Some(expected) = &file.sha256
                && format!("{:x}", hash.finalize()) != *expected
            {
                output.set_len(0).await?;
                output.sync_all().await?;
                report(0);
                anyhow::bail!(
                    "Hub file {:?} does not match its LFS SHA-256; its corrupt owned prefix was reset, retry this download",
                    file.name
                );
            }
            completed += downloaded;
        }
        Ok(DownloadStatus::Complete)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    #[cfg(feature = "native-backend")]
    pub(crate) use super::package::tests::variant_hub;
    use super::*;
    use serde_json::json;
    use std::path::Path;

    fn model() -> HubModel {
        HubModel::new("owner/package".into(), "main".into()).unwrap()
    }
    fn limits() -> HubLimits {
        HubLimits {
            bytes: 1024 * 1024,
            files: 16,
        }
    }
    fn info() -> serde_json::Value {
        json!({"sha":"a".repeat(40),"siblings":[{"rfilename":"inference_metadata.yaml","size":8}]})
    }
    fn parse(value: serde_json::Value, limits: HubLimits) -> anyhow::Result<DownloadPlan> {
        DownloadPlan::from_info(model(), serde_json::from_value(value).unwrap(), limits)
    }
    #[test]
    fn persisted_package_selectors_have_one_identity_and_an_explicit_cache_version() {
        let plan = parse(info(), limits()).unwrap();
        let encoded = plan.encode().unwrap();
        let mut value: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(value["version"], 4);
        for version in [1, 2, 3, 5] {
            value["version"] = json!(version);
            let error =
                DownloadPlan::decode(&serde_json::to_vec(&value).unwrap(), limits()).unwrap_err();
            assert!(
                format!("{error:#}").contains("unsupported cached model manifest version"),
                "{error:#}"
            );
        }
        value["version"] = json!(4);
        value["repository"] = json!("owner/package:hidden");
        let error =
            DownloadPlan::decode(&serde_json::to_vec(&value).unwrap(), limits()).unwrap_err();
        assert!(format!("{error:#}").contains("repository"), "{error:#}");
        value["repository"] = json!("owner/package");
        value["variant"] = json!("");
        let error =
            DownloadPlan::decode(&serde_json::to_vec(&value).unwrap(), limits()).unwrap_err();
        assert!(format!("{error:#}").contains("model variant"), "{error:#}");
    }

    #[test]
    fn hub_identifiers_and_remote_paths_cannot_escape_the_package() {
        for name in [
            "../package",
            "owner/../package",
            "https://host/repo",
            "owner/repo:../Q4",
            "owner/repo:",
            "owner/repo:Q4:extra",
            "owner/repo\\file",
            "owner/",
            "owner/..",
        ] {
            assert!(HubModel::new(name.into(), "main".into()).is_err(), "{name}");
        }
        for name in [
            "../weights",
            "/weights",
            "a/../../weights",
            "a\\weights",
            "a//weights",
            "a/./weights",
            ".nxrt-manifest.json",
            "a/.nxrt-secret",
            "a\nfile",
            "C:/weights",
        ] {
            assert!(!valid_file(name), "{name}");
        }
        assert!(HubModel::new("package".into(), "main".into()).is_ok());
        assert!(valid_file("graphs/decoder.onnx.data"));
        assert!(valid_file(".gitattributes"));
        let client = HubClient {
            client: reqwest::Client::new(),
            endpoint: reqwest::Url::parse("https://huggingface.co/").unwrap(),
        };
        assert_eq!(
            client
                .url(&["api", "models", "owner", "package", "revision", "refs/pr/1"])
                .as_str(),
            "https://huggingface.co/api/models/owner/package/revision/refs%2Fpr%2F1"
        );
    }
    #[test]
    fn hub_plan_rejects_legacy_config_without_native_package_metadata() {
        let legacy = json!({"sha":"a".repeat(40),"siblings":[
            {"rfilename":"genai_config.json","size":8},
            {"rfilename":"model.onnx","size":8}
        ]});
        let error = parse(legacy, limits()).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("not an nxrt model package"), "{message}");
        assert!(
            message.contains("inference_metadata.yaml/yml/json"),
            "{message}"
        );
    }

    #[test]
    fn hub_plans_require_sized_bounded_immutable_packages() {
        let plan = parse(info(), limits()).unwrap();
        assert_eq!(plan.bytes(), 8);
        assert_eq!(plan.id(), "owner/package");
        let mut yaml_short = info();
        yaml_short["siblings"][0]["rfilename"] = json!("inference_metadata.yml");
        assert!(parse(yaml_short, limits()).is_ok());
        for (value, bounds, needle) in [
            (
                json!({"sha":"main","siblings":[]}),
                limits(),
                "immutable Git commit",
            ),
            (
                json!({"sha":"a".repeat(40),"siblings":[]}),
                limits(),
                "files",
            ),
            (
                json!({"sha":"a".repeat(40),"siblings":[{"rfilename":"model.gguf","size":8}]}),
                limits(),
                "not an nxrt model package",
            ),
            (
                json!({"sha":"a".repeat(40),"siblings":[{"rfilename":"inference_metadata.yaml"}]}),
                limits(),
                "omits its size",
            ),
            (
                info(),
                HubLimits {
                    bytes: 7,
                    files: 16,
                },
                "download limit",
            ),
            (
                json!({"sha":"a".repeat(40),"siblings":[{"rfilename":"inference_metadata.yaml","size":8},{"rfilename":"inference_metadata.yaml","size":8}]}),
                limits(),
                "duplicate",
            ),
            (
                json!({"sha":"a".repeat(40),"siblings":[{"rfilename":"inference_metadata.yaml","size":8,"lfs":{"size":9,"sha256":"b".repeat(64)}}]}),
                limits(),
                "inconsistent LFS",
            ),
        ] {
            let error = parse(value, bounds).unwrap_err().to_string();
            assert!(error.contains(needle), "{error}");
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) enum Transfer {
        Valid,
        Corrupt,
        Short,
        Long,
        Range,
        WrongRange,
        FailOnce,
        Slow,
    }
    pub(crate) async fn hub(transfer: Transfer) -> (HubClient, tokio::task::JoinHandle<()>) {
        use axum::{Router, extract::Request, response::IntoResponse, routing::get};
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decision");
        let mut files = std::collections::BTreeMap::new();
        let mut siblings = Vec::new();
        for name in [
            "inference_metadata.yaml",
            "tokenizer.json",
            "model.onnx.textproto",
        ] {
            let mut bytes = std::fs::read(fixture.join(name)).unwrap();
            siblings.push(json!({"rfilename":name,"size":bytes.len(),"lfs":{"size":bytes.len(),"sha256":format!("{:x}",Sha256::digest(&bytes))}}));
            if name == "tokenizer.json" {
                match transfer {
                    Transfer::Valid
                    | Transfer::Range
                    | Transfer::WrongRange
                    | Transfer::FailOnce
                    | Transfer::Slow => {}
                    Transfer::Corrupt => bytes[0] ^= 1,
                    Transfer::Short => {
                        bytes.pop();
                    }
                    Transfer::Long => bytes.push(0),
                }
            }
            files.insert(name.to_owned(), bytes);
        }
        let info = json!({"sha":"a".repeat(40),"siblings":siblings});
        let metadata_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let failed_once = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let router = Router::new()
            .route(
                "/api/models/owner/package/revision/main",
                get(move || {
                    let mut info = info.clone();
                    if matches!(transfer, Transfer::FailOnce)
                        && metadata_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) > 0
                    {
                        info["sha"] = serde_json::json!("b".repeat(40));
                    }
                    async move { axum::Json(info) }
                }),
            )
            .fallback_service(get(move |request: Request| {
                let files = files.clone();
                let failed_once = std::sync::Arc::clone(&failed_once);
                async move {
                    let prefix = format!("/owner/package/resolve/{}/", "a".repeat(40));
                    match request
                        .uri()
                        .path()
                        .strip_prefix(&prefix)
                        .and_then(|name| files.get(name))
                    {
                        Some(bytes) => {
                            let tokenizer = request.uri().path().ends_with("/tokenizer.json");
                            if tokenizer
                                && matches!(transfer, Transfer::FailOnce)
                                && !failed_once.swap(true, std::sync::atomic::Ordering::SeqCst)
                            {
                                return bytes[..bytes.len() - 1].to_vec().into_response();
                            }
                            let range_present =
                                request.headers().contains_key(axum::http::header::RANGE);
                            if tokenizer && matches!(transfer, Transfer::Slow) && !range_present {
                                let (tx, rx) = tokio::sync::mpsc::channel::<
                                    Result<axum::body::Bytes, std::convert::Infallible>,
                                >(2);
                                let first = bytes[..37].to_vec();
                                tokio::spawn(async move {
                                    let _ = tx.send(Ok(first.into())).await;
                                    tx.closed().await;
                                });
                                return axum::body::Body::from_stream(
                                    tokio_stream::wrappers::ReceiverStream::new(rx),
                                )
                                .into_response();
                            }
                            let is_range = matches!(
                                transfer,
                                Transfer::Range
                                    | Transfer::WrongRange
                                    | Transfer::FailOnce
                                    | Transfer::Slow
                            );
                            let range = request
                                .headers()
                                .get(axum::http::header::RANGE)
                                .and_then(|value| value.to_str().ok());
                            if matches!(transfer, Transfer::Range | Transfer::WrongRange)
                                && request.uri().path().ends_with("/tokenizer.json")
                                && range.is_none()
                            {
                                return axum::http::StatusCode::PRECONDITION_FAILED.into_response();
                            }
                            if is_range
                                && let Some(start) = range
                                    .and_then(|range| range.strip_prefix("bytes="))
                                    .and_then(|range| range.strip_suffix('-'))
                                    .and_then(|start| start.parse::<usize>().ok())
                            {
                                if start >= bytes.len() {
                                    return axum::http::StatusCode::RANGE_NOT_SATISFIABLE
                                        .into_response();
                                }
                                let header_start = if matches!(transfer, Transfer::WrongRange) {
                                    0
                                } else {
                                    start
                                };
                                return (
                                    axum::http::StatusCode::PARTIAL_CONTENT,
                                    [(
                                        axum::http::header::CONTENT_RANGE,
                                        format!(
                                            "bytes {}-{}/{}",
                                            header_start,
                                            bytes.len() - 1,
                                            bytes.len()
                                        ),
                                    )],
                                    bytes[start..].to_vec(),
                                )
                                    .into_response();
                            }
                            bytes.clone().into_response()
                        }
                        None => axum::http::StatusCode::NOT_FOUND.into_response(),
                    }
                }
            }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint =
            reqwest::Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        (
            HubClient {
                client: reqwest::Client::new(),
                endpoint,
            },
            task,
        )
    }
    fn owned(
        plan: DownloadPlan,
    ) -> (
        tempfile::TempDir,
        crate::model_cache::ModelCache,
        crate::model_cache::PendingTransfer,
    ) {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = crate::model_cache::ModelCache::open(
            root.path(),
            crate::model_cache::CacheLimits {
                bytes: 4 * 1024 * 1024,
                files: 32,
                models: 2,
            },
        )
        .unwrap();
        let transfer = cache.begin_seeded(plan, &[]).unwrap();
        (root, cache, transfer)
    }
    #[tokio::test]
    async fn immutable_download_preserves_a_loadable_native_package_and_reports_bytes() {
        let (client, task) = hub(Transfer::Valid).await;
        let plan = client.plan(model(), limits()).await.unwrap();
        let total = plan.bytes();
        let (_root, _cache, mut transfer) = owned(plan);
        let (_control, mut pause) = tokio::sync::watch::channel(false);
        let progress = std::sync::atomic::AtomicU64::new(0);
        assert_eq!(
            client
                .download(&mut transfer, &mut pause, |state| {
                    progress.store(state.package_bytes, std::sync::atomic::Ordering::Relaxed);
                    assert!(state.done <= state.total);
                    assert_eq!(state.package_total, total);
                    assert!(state.url.contains(&"a".repeat(40)));
                })
                .await
                .unwrap(),
            DownloadStatus::Complete
        );
        assert_eq!(progress.load(std::sync::atomic::Ordering::Relaxed), total);
        crate::AppState::load(transfer.path(), Some("downloaded-fixture".into())).unwrap();
        transfer.cancel().unwrap();
        task.abort();
    }
    #[tokio::test]
    async fn corrupt_downloads_fail_hash_verification_before_publication() {
        let (client, task) = hub(Transfer::Corrupt).await;
        let plan = client.plan(model(), limits()).await.unwrap();
        let (_root, _cache, mut transfer) = owned(plan);
        let (_control, mut pause) = tokio::sync::watch::channel(false);
        let error = client
            .download(&mut transfer, &mut pause, |_| {})
            .await
            .unwrap_err();
        assert!(error.to_string().contains("LFS SHA-256"), "{error:#}");
        transfer.cancel().unwrap();
        task.abort();
    }
    #[tokio::test]
    async fn transfer_lengths_and_owned_prefixes_are_checked_before_publication() {
        for (mode, needle) in [
            (Transfer::Short, "ended at"),
            (Transfer::Long, "exceeds its declared"),
        ] {
            let (client, task) = hub(mode).await;
            let plan = client.plan(model(), limits()).await.unwrap();
            let (_root, _cache, mut transfer) = owned(plan);
            let (_control, mut pause) = tokio::sync::watch::channel(false);
            let error = client
                .download(&mut transfer, &mut pause, |_| {})
                .await
                .unwrap_err();
            assert!(error.to_string().contains(needle), "{error:#}");
            transfer.cancel().unwrap();
            task.abort();
        }
        let (client, task) = hub(Transfer::Valid).await;
        let plan = client.plan(model(), limits()).await.unwrap();
        let (_root, _cache, mut transfer) = owned(plan);
        std::fs::write(transfer.path().join("inference_metadata.yaml"), "existing").unwrap();
        let (_control, mut pause) = tokio::sync::watch::channel(false);
        assert_eq!(
            client
                .download(&mut transfer, &mut pause, |_| {})
                .await
                .unwrap(),
            DownloadStatus::Complete
        );
        assert_ne!(
            std::fs::read_to_string(transfer.path().join("inference_metadata.yaml")).unwrap(),
            "existing"
        );
        transfer.cancel().unwrap();
        task.abort();
    }
    #[tokio::test]
    async fn resumes_require_correct_ranges_and_preserve_prefixes_on_invalid_responses() {
        for mode in [Transfer::Range, Transfer::WrongRange] {
            let (client, task) = hub(mode).await;
            let plan = client.plan(model(), limits()).await.unwrap();
            let (_root, _cache, mut transfer) = owned(plan);
            let tokenizer = std::fs::read(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../tests/fixtures/onnx_genai_workflows/decision/tokenizer.json"),
            )
            .unwrap();
            let path = transfer.path().join("tokenizer.json");
            std::fs::write(&path, &tokenizer[..37]).unwrap();
            let (_control, mut pause) = tokio::sync::watch::channel(false);
            let result = client.download(&mut transfer, &mut pause, |_| {}).await;
            match mode {
                Transfer::Range => {
                    assert_eq!(result.unwrap(), DownloadStatus::Complete);
                    assert_eq!(std::fs::read(&path).unwrap(), tokenizer);
                }
                Transfer::WrongRange => {
                    assert!(result.unwrap_err().to_string().contains("Content-Range"));
                    assert_eq!(std::fs::read(&path).unwrap(), tokenizer[..37]);
                }
                _ => unreachable!(),
            }
            transfer.cancel().unwrap();
            task.abort();
        }
    }
}

#[cfg(test)]
mod mmproj_auto_sidecar_policy_tests {
    use super::*;
    #[test]
    fn projector_policy_preserves_unrelated_explicit_sidecars_and_automatic_default() {
        let base = HubModel::new("owner/repo:Q4_K_M".into(), "commit123".into()).unwrap();
        assert_eq!(base.clone().with_mmproj_auto(true), base);
        assert_eq!(base.clone().with_mmproj_auto(false).sidecars, Some(vec![]));
        for original in [
            vec![],
            vec![SidecarKind::Mtp],
            vec![SidecarKind::Mmproj, SidecarKind::Eagle3],
            vec![SidecarKind::Mtp, SidecarKind::Dflash, SidecarKind::Dspark],
        ] {
            let mut input = base.clone();
            input.sidecars = Some(original.clone());
            for enabled in [false, true] {
                let actual = input.clone().with_mmproj_auto(enabled);
                let mut expected = original.clone();
                expected.retain(|kind| *kind != SidecarKind::Mmproj);
                if enabled {
                    expected.push(SidecarKind::Mmproj);
                }
                expected.sort_unstable();
                assert_eq!(actual.sidecars, Some(expected));
                assert_eq!(actual.id, base.id);
                assert_eq!(actual.repository, base.repository);
                assert_eq!(actual.variant, base.variant);
                assert_eq!(actual.revision, base.revision);
                assert_eq!(actual.file, base.file);
                assert_eq!(
                    actual.clone().with_mmproj_auto(enabled),
                    actual,
                    "idempotent narrow policy"
                );
            }
        }
    }
}
