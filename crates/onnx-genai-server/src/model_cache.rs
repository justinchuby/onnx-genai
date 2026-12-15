//! Server-owned, durable package transfers and atomic cache publications.
mod artifact_shrink;
mod artifact_transaction;
mod cache_fs;
use crate::{
    model_hub::{
        DownloadPlan, DownloadStatus, HubClient, HubLimits, HubProgress, STORED_PLAN_BYTES,
    },
    models_config::ModelSpec,
};
use anyhow::{Context, ensure};
pub(crate) use artifact_transaction::ArtifactCommitPending;
use cap_std::fs::{Dir, OpenOptions};
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
const LOCK: &str = ".nxrt-models.lock";
const MANIFEST: &str = ".nxrt-model.json";
#[derive(Debug, Clone, Copy)]
pub(crate) struct CacheLimits {
    pub(crate) bytes: u64,
    pub(crate) files: usize,
    pub(crate) models: usize,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Usage {
    bytes: u64,
    files: usize,
    models: usize,
}
#[derive(Debug, thiserror::Error)]
#[error(
    "model cache quota exhausted: {detail}; remove cached models or raise the model-cache limits"
)]
pub(crate) struct CacheQuota {
    detail: String,
}
impl Usage {
    fn add(self, other: Self) -> anyhow::Result<Self> {
        Ok(Self {
            bytes: self
                .bytes
                .checked_add(other.bytes)
                .context("model cache byte accounting overflow")?,
            files: self
                .files
                .checked_add(other.files)
                .context("model cache file accounting overflow")?,
            models: self
                .models
                .checked_add(other.models)
                .context("model cache model accounting overflow")?,
        })
    }
    fn subtract(&mut self, other: Self) {
        self.bytes = self
            .bytes
            .checked_sub(other.bytes)
            .expect("owned cache byte credit");
        self.files = self
            .files
            .checked_sub(other.files)
            .expect("owned cache file credit");
        self.models = self
            .models
            .checked_sub(other.models)
            .expect("owned cache model credit");
    }
    fn admit(self, limits: CacheLimits) -> anyhow::Result<()> {
        if self.bytes > limits.bytes || self.files > limits.files || self.models > limits.models {
            return Err(CacheQuota{detail:format!("need {} bytes, {} files and {} models; limits are {} bytes, {} files and {} models",self.bytes,self.files,self.models,limits.bytes,limits.files,limits.models)}.into());
        }
        Ok(())
    }
}
struct CacheRoot {
    directory: Dir,
    path: PathBuf,
    _process_lock: std::fs::File,
    limits: CacheLimits,
    usage: Mutex<Usage>,
    mutation: Mutex<()>,
    cleanup_recovery_required: std::sync::atomic::AtomicBool,
}
#[derive(Clone)]
pub(crate) struct ModelCache(Arc<CacheRoot>);
/// Cold qualification is retained with the immutable publication. It frames
/// headers only: architecture/tensor/tokenizer execution admission remains in
/// PreparedModel, under the actual model owner and configured backend.
#[derive(Debug)]
enum ExecutableSource {
    Package,
    Gguf {
        primary: Vec<String>,
        mmproj: Option<crate::model_preset::SourceMmproj>,
    },
    CacheOnly,
    RejectedHeader(String),
}
impl ExecutableSource {
    fn qualify(directory: &Dir, plan: &DownloadPlan) -> Self {
        if plan.is_executable() {
            return Self::Package;
        }
        let Some(roles) = plan.artifacts() else {
            return Self::CacheOnly;
        };
        if roles.primary.is_empty() {
            return Self::CacheOnly;
        }
        let primary = &roles.primary[0];
        if plan.is_file_artifact() {
            // Explicit arbitrary downloads remain cache-only unless their
            // actual bytes identify a GGUF container. All format validation
            // still belongs to the canonical loader, including FUGG rejection.
            let prefix = (|| -> anyhow::Result<bool> {
                let mut file = directory.open(primary).with_context(|| {
                    format!("open explicit cached artifact {primary:?} for format classification")
                })?;
                let mut prefix = [0; 4];
                match file.read_exact(&mut prefix) {
                    Ok(()) => Ok(matches!(&prefix, b"GGUF" | b"FUGG")),
                    Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
                    Err(error) => Err(error).with_context(|| {
                        format!("read explicit cached artifact {primary:?} format prefix")
                    }),
                }
            })();
            match prefix {
                Ok(false) => return Self::CacheOnly,
                Ok(true) => {}
                Err(error) => return Self::RejectedHeader(format!("{error:#}")),
            }
        }
        let primary = match frame_gguf_group(directory, &roles.primary) {
            Ok(primary) => primary,
            Err(error) => return Self::RejectedHeader(format!("{error:#}")),
        };
        let mmproj=roles.sidecars.iter().find(|role|role.kind==crate::model_hub::SidecarKind::Mmproj).map(|role|match frame_gguf_group(directory,&role.files){
            Ok(files)=>crate::model_preset::SourceMmproj::Files(onnx_genai_engine::GgufSourceFiles::new(files.into_iter().map(PathBuf::from).collect()).expect("validated nonempty unique role")),
            Err(error)=>crate::model_preset::SourceMmproj::Unsupported(format!("selected mmproj role contains {} files {:?}, but its complete GGUF source group is invalid: {error:#}; restore that companion role, supply --mmproj explicitly, or disable automatic mmproj selection",role.files.len(),role.files)),
        });
        Self::Gguf { primary, mmproj }
    }
}
/// One bounded reader implements storage only; the loader owns all wire grammar.
struct CachedGgufHeader<R> {
    reader: R,
    bytes: Vec<u8>,
    limit: usize,
}
impl<R: Read> onnx_runtime_loader::GgufHeaderSource for CachedGgufHeader<R> {
    fn read_exact_bytes(&mut self, length: usize) -> std::io::Result<&[u8]> {
        let start = self.bytes.len();
        let end = start.checked_add(length).filter(|&n| n <= self.limit)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData,
                format!("GGUF header exceeds bounded {}-byte cache qualification; select a smaller supported header", self.limit)))?;
        self.bytes
            .try_reserve(length)
            .map_err(std::io::Error::other)?;
        self.bytes.resize(end, 0);
        self.reader.read_exact(&mut self.bytes[start..end])?;
        Ok(&self.bytes[start..end])
    }
    fn position(&self) -> usize {
        self.bytes.len()
    }
}
fn frame_gguf_group(directory: &Dir, names: &[String]) -> anyhow::Result<Vec<String>> {
    let policy = onnx_genai_engine::GgufImportPolicy::default();
    ensure!(
        !names.is_empty() && names.len() <= policy.max_shards.get(),
        "GGUF role contains {} members outside 1..={}; supply one complete bounded primary role",
        names.len(),
        policy.max_shards
    );
    let mut headers = Vec::with_capacity(names.len());
    let mut lengths = Vec::with_capacity(names.len());
    for name in names {
        let file = directory
            .open(name)
            .with_context(|| format!("open cached GGUF {name:?} for group qualification"))?;
        lengths.push(file.metadata()?.len());
        let mut header = CachedGgufHeader {
            reader: file,
            bytes: Vec::new(),
            limit: policy.header_bytes.get(),
        };
        onnx_runtime_loader::scan_gguf_header(&mut header).with_context(||format!("invalid cached GGUF header {name:?}; restore the complete original little-endian source group"))?;
        headers.push(header.bytes);
    }
    let members = headers
        .iter()
        .zip(lengths)
        .map(|(header, file_len)| onnx_runtime_loader::GgufMemberHeader {
            prefix: header,
            file_len,
        })
        .collect();
    let group=onnx_runtime_loader::gguf_group_index(members).with_context(||format!("cached GGUF role {names:?} is inconsistent with its actual headers; restore the declared complete original role"))?;
    let split = onnx_runtime_loader::gguf_split_info(&group.index)?;
    for (ordinal, name) in names.iter().enumerate() {
        let normalized = format!("{name}.gguf");
        if let Some((_, number, count)) = onnx_runtime_loader::gguf_split_filename(name)
            .or_else(|| onnx_runtime_loader::gguf_split_filename(&normalized))
        {
            ensure!(
                split.is_some_and(|info| info.count == count)
                    && group.source_order.get(number) == Some(&ordinal),
                "cached GGUF {name:?} has split filename index/count {number}/{count} inconsistent with its actual header; restore the declared complete original role"
            );
        }
    }
    Ok(group
        .source_order
        .iter()
        .map(|&ordinal| names[ordinal].clone())
        .collect())
}

pub(crate) struct PublishedPackage {
    root: Arc<CacheRoot>,
    directory: String,
    plan: Arc<DownloadPlan>,
    usage: Usage,
    executable: ExecutableSource,
}
impl PublishedPackage {
    pub(crate) fn request(&self) -> &crate::model_hub::HubModel {
        self.plan.model()
    }
    pub(crate) fn id(&self) -> &str {
        self.plan.id()
    }
    #[cfg(test)]
    pub(crate) fn commit(&self) -> &str {
        self.plan.commit()
    }
    pub(crate) fn plan(&self) -> &Arc<DownloadPlan> {
        &self.plan
    }
    pub(crate) fn artifacts(&self) -> Option<&crate::model_hub::GgufArtifacts> {
        self.plan.artifacts()
    }
    pub(crate) fn preset_bytes(&self) -> anyhow::Result<Vec<u8>> {
        use std::io::Read;
        ensure!(
            self.plan.is_preset(),
            "cached source '{}' is not a preset; select a repository containing root preset.ini",
            self.id()
        );
        let mut bytes = Vec::new();
        self.root
            .directory
            .open_dir(&self.directory)?
            .open("preset.ini")?
            .take(crate::model_preset::PRESET_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .context("read owned cached preset.ini")?;
        ensure!(
            bytes.len() <= crate::model_preset::PRESET_BYTES,
            "cached preset '{}' exceeds {} bytes; publish a smaller preset catalog",
            self.id(),
            crate::model_preset::PRESET_BYTES
        );
        Ok(bytes)
    }
    pub(crate) fn is_executable(&self) -> bool {
        matches!(
            &self.executable,
            ExecutableSource::Package | ExecutableSource::Gguf { .. }
        )
    }
    /// Inject only the immutable artifact default after runtime policy has been
    /// selected. Explicit options and auto=false retain their own precedence.
    pub(crate) fn apply_source_defaults(&self, spec: &mut ModelSpec) {
        if let ExecutableSource::Gguf { primary, mmproj } = &self.executable {
            let runtime = spec.preset.get_or_insert_with(Default::default);
            runtime.source_primary = Some(
                onnx_genai_engine::GgufSourceSelection::exact(
                    primary
                        .iter()
                        .map(|path| self.root.path.join(&self.directory).join(path))
                        .collect(),
                )
                .expect("qualified complete role"),
            );
            runtime.source_mmproj = mmproj.as_ref().map(|source| match source {
                crate::model_preset::SourceMmproj::Files(files) => {
                    crate::model_preset::SourceMmproj::Files(
                        onnx_genai_engine::GgufSourceFiles::new(
                            files
                                .members()
                                .iter()
                                .map(|path| self.root.path.join(&self.directory).join(path))
                                .collect(),
                        )
                        .expect("qualified complete companion"),
                    )
                }
                crate::model_preset::SourceMmproj::Unsupported(reason) => {
                    crate::model_preset::SourceMmproj::Unsupported(reason.clone())
                }
            });
        }
    }
    pub(crate) fn executable_spec(&self) -> anyhow::Result<ModelSpec> {
        if let ExecutableSource::RejectedHeader(reason) = &self.executable {
            return Err(anyhow::Error::new(
                crate::routes::ApiError::invalid_request(format!(
                    "model {:?} cannot execute cached GGUF {}: {reason}",
                    self.id(),
                    self.root.path.join(&self.directory).display()
                )),
            ));
        }
        if !self.is_executable() {
            let (kind, remedy) = if self.plan.is_preset() {
                (
                    "preset configuration",
                    "interpret this repository through --hf-repo or select its INI using --models-preset; a configuration is not an inference graph",
                )
            } else if self.plan.is_file_artifact() {
                (
                    "explicit file artifact set",
                    "select one complete supported GGUF primary or an authored nxrt package; arbitrary files are downloadable but have no executable model contract",
                )
            } else {
                (
                    "GGUF artifact set",
                    "select one complete GGUF primary role including every declared split; draft-only and companion roles are not standalone decoders",
                )
            };
            return Err(CacheOnlyArtifacts {
                model: self.id().into(),
                selection: self
                    .plan
                    .model()
                    .file()
                    .map_or_else(String::new, |file| format!(" selected by hf-file {file:?}")),
                kind,
                remedy,
            }
            .into());
        }
        Ok(self.make_spec())
    }
    fn make_spec(&self) -> ModelSpec {
        ModelSpec {
            preset: None,
            package_variant: match &self.executable {
                ExecutableSource::Package => self.plan.model().variant().map(str::to_owned),
                _ => None, // Hub quant selection is not an authored Nxrt variant.
            },
            id: self.id().into(),
            path: match &self.executable {
                ExecutableSource::Gguf { primary, .. } => self
                    .root
                    .path
                    .join(&self.directory)
                    .join(&primary[0])
                    .into(),
                _ => self.root.path.join(&self.directory).into(),
            },
            eager: false,
            warmup: false,
            pinned: false,
        }
    }
}
#[derive(Debug, thiserror::Error)]
#[error("model '{model}' is a cache-only {kind}{selection}: {remedy}")]
pub(crate) struct CacheOnlyArtifacts {
    model: String,
    selection: String,
    kind: &'static str,
    remedy: &'static str,
}
pub(crate) struct CacheOperationError {
    pub(crate) package: Arc<PublishedPackage>,
    pub(crate) cause: anyhow::Error,
}
impl std::fmt::Debug for CacheOperationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CacheOperationError")
            .field("model", &self.package.id())
            .field("cause", &self.cause)
            .finish()
    }
}
impl std::fmt::Display for CacheOperationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.cause, f)
    }
}
impl std::error::Error for CacheOperationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.cause.as_ref())
    }
}
/// A unique, persisted transfer. Dropping its owner preserves the files and quota.
pub(crate) struct PendingTransfer {
    stage: Stage,
}
struct Stage {
    root: Arc<CacheRoot>,
    directory: String,
    path: PathBuf,
    plan: Arc<DownloadPlan>,
    credit: Usage,
}
pub(crate) struct CompletedTransfer {
    stage: Stage,
}
pub(crate) struct TransferFailure {
    pub(crate) transfer: PendingTransfer,
    pub(crate) cause: anyhow::Error,
}
impl std::fmt::Debug for TransferFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TransferFailure")
            .field("model", &self.transfer.id())
            .field("cause", &self.cause)
            .finish()
    }
}
pub(crate) enum TransferOutcome {
    Complete(CompletedTransfer),
    Paused(PendingTransfer),
    Failed(TransferFailure),
}
impl PendingTransfer {
    pub(crate) fn id(&self) -> &str {
        self.stage.plan.id()
    }
    pub(crate) fn plan(&self) -> &Arc<DownloadPlan> {
        &self.stage.plan
    }
    #[cfg(test)]
    pub(crate) fn path(&self) -> &Path {
        &self.stage.path
    }
    pub(crate) async fn run(
        mut self,
        client: &HubClient,
        pause: &mut tokio::sync::watch::Receiver<bool>,
        progress: impl Fn(HubProgress<'_>),
    ) -> TransferOutcome {
        if let Err(cause) = ModelCache(Arc::clone(&self.stage.root)).ensure_can_grow() {
            return TransferOutcome::Failed(TransferFailure{transfer:self,cause:cause.context("resume would grow a cache above its current admission quotas; delete cached data or raise cache limits before resuming")});
        }
        match client.download(&mut self, pause, progress).await {
            Ok(DownloadStatus::Complete) => {
                TransferOutcome::Complete(CompletedTransfer { stage: self.stage })
            }
            Ok(DownloadStatus::Paused) => TransferOutcome::Paused(self),
            Err(cause) => TransferOutcome::Failed(TransferFailure {
                transfer: self,
                cause,
            }),
        }
    }
    pub(crate) async fn open_file(&mut self, name: &str) -> anyhow::Result<tokio::fs::File> {
        let root = Arc::clone(&self.stage.root);
        let directory = self.stage.directory.clone();
        let name = name.to_owned();
        tokio::task::spawn_blocking(move || {
            let dir = root
                .directory
                .open_dir(&directory)
                .context("open owned transfer directory")?;
            if let Some(parent) = Path::new(&name).parent() {
                dir.create_dir_all(parent)
                    .with_context(|| format!("create parent for staged file {name:?}"))?;
            }
            let mut options = OpenOptions::new();
            options.read(true).write(true).create(true);
            #[cfg(unix)]
            {
                use cap_std::fs::OpenOptionsExt;
                options
                    .mode(0o600)
                    .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
            }
            let file = dir.open_with(&name, &options).with_context(|| {
                format!("open owned staged file {name:?}; repair cache permissions")
            })?;
            ensure!(
                file.metadata()?.is_file(),
                "staged file {name:?} is not regular; cancel this download and recreate it"
            );
            let file = file.into_std();
            file.try_lock().with_context(|| format!(
                "staged file {name:?} is still owned by another disk operation; wait for it to finish before resuming"
            ))?;
            Ok::<_, anyhow::Error>(file)
        })
        .await
        .context("staged file open task panicked")?
        .map(tokio::fs::File::from_std)
    }
    pub(crate) fn cancel(self) -> Result<(), TransferFailure> {
        match self.stage.root.remove_directory(
            &self.stage.directory,
            &self.stage.plan,
            self.stage.credit,
        ) {
            Ok(()) => Ok(()),
            Err(cause) => Err(TransferFailure {
                transfer: self,
                cause,
            }),
        }
    }
}
impl CompletedTransfer {
    /// Preserve a completed but unpublished stage when its server stops.
    pub(crate) fn into_pending(self) -> PendingTransfer {
        PendingTransfer { stage: self.stage }
    }
    /// Blocking publication; callers run this on their owned blocking task.
    pub(crate) fn publish(self) -> Result<Arc<PublishedPackage>, TransferFailure> {
        self.stage.publish()
    }
}
fn record_name(prefix: &str, id: &str) -> String {
    format!("{prefix}{:x}", Sha256::digest(id.as_bytes()))
}
fn package_name(id: &str) -> String {
    record_name("package-", id)
}
fn stage_name(id: &str) -> String {
    record_name(".nxrt-stage-", id)
}
fn usage_for(plan: &DownloadPlan, manifest_bytes: usize) -> anyhow::Result<Usage> {
    Usage {
        bytes: plan.bytes(),
        files: plan.file_count(),
        models: 1,
    }
    .add(Usage {
        bytes: manifest_bytes as u64,
        files: 1,
        models: 0,
    })
}
impl ModelCache {
    pub(crate) fn open(
        path: &Path,
        limits: CacheLimits,
    ) -> anyhow::Result<(Self, Vec<Arc<PublishedPackage>>, Vec<PendingTransfer>)> {
        ensure!(
            limits.bytes > 0 && limits.files > 0 && limits.models > 0,
            "model cache limits must be positive; configure positive byte, file and model limits"
        );
        std::fs::create_dir_all(path).with_context(|| {
            format!(
                "create model cache '{}'; choose a writable operator-owned directory",
                path.display()
            )
        })?;
        let path = path
            .canonicalize()
            .context("resolve model cache directory")?;
        let directory = Dir::open_ambient_dir(&path, cap_std::ambient_authority())
            .context("open model cache capability directory")?;
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true);
        #[cfg(unix)]
        {
            use cap_std::fs::OpenOptionsExt;
            options
                .mode(0o600)
                .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
        }
        let lock = directory
            .open_with(LOCK, &options)
            .context("open model cache process lock")?
            .into_std();
        ensure!(
            lock.metadata()?.is_file() && lock.metadata()?.len() == 0,
            "invalid model cache lock; use an empty regular .nxrt-models.lock file"
        );
        lock.try_lock().context("lock model cache; another server owns this directory, choose a separate cache or stop that server")?;
        let cache = Self(Arc::new(CacheRoot {
            directory,
            path,
            _process_lock: lock,
            limits,
            usage: Mutex::new(Usage::default()),
            mutation: Mutex::new(()),
            cleanup_recovery_required: std::sync::atomic::AtomicBool::new(false),
        }));
        cache.0.recover_artifact_commit()?;
        let names = cache
            .0
            .directory
            .entries()?
            .map(|entry| {
                entry?.file_name().into_string().map_err(|_| {
                    anyhow::anyhow!(
                        "non-UTF-8 model cache entry; use a dedicated managed directory"
                    )
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let mut packages = Vec::new();
        let mut pending = Vec::new();
        let mut usage = Usage::default();
        let mut ids = std::collections::BTreeSet::new();
        for mut name in names {
            if name == LOCK {
                continue;
            }
            ensure!(
                cache.0.directory.symlink_metadata(&name)?.is_dir(),
                "unrecognized model cache entry {name:?}; preserve operator files and use a dedicated cache"
            );
            let dir = cache.0.directory.open_dir(&name)?;
            if name.starts_with(".nxrt-trash-") && dir.entries()?.next().is_none() {
                drop(dir);
                cache.0.directory.remove_dir(&name)?;
                continue;
            }
            if name.starts_with(".nxrt-prepare-") {
                let children = dir
                    .entries()?
                    .map(|e| Ok(e?.file_name()))
                    .collect::<anyhow::Result<Vec<_>>>()?;
                if children.iter().all(|name| name == MANIFEST) {
                    drop(dir);
                    cache.0.directory.remove_dir_all(&name)?;
                } else if !children.is_empty() {
                    let plan = cache.0.read_plan(&dir)?;
                    verify_files(&dir, &plan, true)?;
                    drop(dir);
                    cache
                        .0
                        .purge(&name, &plan)
                        .context("recover interrupted admitted cache initialization")?;
                } else {
                    drop(dir);
                    cache.0.directory.remove_dir(&name)?;
                }
                continue;
            }
            ensure!(
                name.starts_with("package-")
                    || name.starts_with(".nxrt-stage-")
                    || name.starts_with(".nxrt-trash-"),
                "unrecognized model cache entry {name:?}; preserve operator files and use a dedicated cache"
            );
            let meta = dir
                .symlink_metadata(MANIFEST)
                .with_context(|| format!("inspect cache manifest in {name:?}"))?;
            ensure!(
                meta.is_file() && meta.len() <= STORED_PLAN_BYTES,
                "invalid cache manifest in {name:?}; restore a regular bounded manifest"
            );
            let mut bytes = Vec::new();
            dir.open(MANIFEST)?
                .take(STORED_PLAN_BYTES + 1)
                .read_to_end(&mut bytes)?;
            // A smaller new admission quota must not prevent cleanup of an
            // already committed deletion. Manifest size/path checks still apply.
            let manifest_limits = HubLimits {
                bytes: u64::MAX,
                files: usize::MAX,
            };
            let plan = Arc::new(DownloadPlan::decode(&bytes, manifest_limits)?);
            if name.starts_with(".nxrt-trash-") {
                drop(dir);
                cache.0.purge(&name, &plan).context(
                    "recover interrupted model deletion; repair cache permissions before retrying",
                )?;
                continue;
            }
            let partial = name.starts_with(".nxrt-stage-");
            ensure!(
                name == if partial {
                    stage_name(plan.id())
                } else {
                    package_name(plan.id())
                },
                "cache directory {name:?} does not match its immutable model id; restore the original entry"
            );
            ensure!(
                ids.insert((plan.id().to_owned(), partial)),
                "cache has multiple entries for model '{}'; recover the duplicated stage before startup",
                plan.id()
            );
            verify_files(&dir, &plan, partial)?;
            let credit = usage_for(&plan, bytes.len())?;
            usage = usage.add(credit)?;
            if partial {
                pending.push(PendingTransfer {
                    stage: Stage {
                        root: Arc::clone(&cache.0),
                        path: cache.0.path.join(&name),
                        directory: std::mem::take(&mut name),
                        plan,
                        credit,
                    },
                });
            } else {
                let executable = ExecutableSource::qualify(&dir, &plan);
                packages.push(Arc::new(PublishedPackage {
                    executable,
                    root: Arc::clone(&cache.0),
                    directory: name,
                    plan,
                    usage: credit,
                }));
            }
        }
        // An augmentation retains the old publication until the new set commits.
        for package in &packages {
            if let Some(stage) = pending.iter().find(|stage| stage.id() == package.id()) {
                ensure!(
                    package.artifacts().is_some()
                        && stage.plan().artifacts().is_some()
                        && stage.plan().same_source(package.plan()),
                    "cached model '{}' has incompatible staged and published sources; preserve files and restore the original transaction",
                    package.id()
                );
            }
        }
        packages.retain(|package| !pending.iter().any(|stage| stage.id() == package.id()));
        *cache
            .0
            .usage
            .lock()
            .map_err(|_| anyhow::anyhow!("model cache accounting lock poisoned"))? = usage;
        Ok((cache, packages, pending))
    }
    pub(crate) fn resolve_configured_path(&self, path: &Path) -> anyhow::Result<PathBuf> {
        let mut candidate = std::path::absolute(path)
            .with_context(|| format!("resolve configured model path '{}'", path.display()))?;
        let mut remainder = Vec::new();
        let resolved = loop {
            match candidate.canonicalize() {
                Ok(mut resolved) => {
                    for part in remainder.iter().rev() {
                        if part == std::ffi::OsStr::new("..") {
                            resolved.pop();
                        } else {
                            resolved.push(part);
                        }
                    }
                    break resolved;
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    let part = candidate
                        .components()
                        .next_back()
                        .context("configured model path has no resolvable parent")?;
                    match part {
                        std::path::Component::Normal(name) => remainder.push(name.to_os_string()),
                        std::path::Component::ParentDir => remainder.push("..".into()),
                        std::path::Component::CurDir => {}
                        _ => return Err(error).context("resolve model path filesystem root"),
                    }
                    candidate.pop();
                }
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!(
                            "resolve configured model path '{}'; check directory permissions",
                            path.display()
                        )
                    });
                }
            }
        };
        ensure!(
            !resolved.starts_with(&self.0.path),
            "configured model path '{}' lies inside the managed cache; use its discovered cache model id instead of configuring a second owner for those files",
            path.display()
        );
        Ok(resolved)
    }
    pub(crate) fn ensure_ready(&self) -> anyhow::Result<()> {
        if self
            .0
            .cleanup_recovery_required
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return Err(ArtifactCommitPending("sidecar cleanup committed but completion failed; restart to recover its files, catalog and accounting".into()).into());
        }
        Ok(())
    }
    pub(crate) fn ensure_can_grow(&self) -> anyhow::Result<()> {
        self.ensure_ready()?;
        self.0
            .usage
            .lock()
            .map_err(|_| {
                anyhow::anyhow!("cache accounting lock poisoned; restart to recover usage")
            })?
            .admit(self.0.limits)
    }
    pub(crate) fn hub_limits(&self) -> HubLimits {
        HubLimits {
            bytes: self.0.limits.bytes,
            files: self.0.limits.files,
        }
    }
    pub(crate) fn published(&self, id: &str) -> anyhow::Result<Option<Arc<PublishedPackage>>> {
        let directory = package_name(id);
        let dir = match self.0.directory.open_dir(&directory) {
            Ok(dir) => dir,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error).context("open existing cache publication"),
        };
        let plan = self.0.read_plan(&dir)?;
        ensure!(
            plan.id() == id,
            "cached publication identity mismatch; restore its original manifest"
        );
        verify_files(&dir, &plan, false)?;
        let manifest_bytes = usize::try_from(dir.symlink_metadata(MANIFEST)?.len())
            .context("existing manifest byte count does not fit cache accounting")?;
        let usage = usage_for(&plan, manifest_bytes)?;
        let executable = ExecutableSource::qualify(&dir, &plan);
        Ok(Some(Arc::new(PublishedPackage {
            executable,
            root: Arc::clone(&self.0),
            directory,
            plan,
            usage,
        })))
    }
    pub(crate) fn begin_seeded(
        &self,
        plan: DownloadPlan,
        sources: &[Arc<PublishedPackage>],
    ) -> anyhow::Result<PendingTransfer> {
        let _mutation = self.0.mutation.lock().map_err(|_| {
            anyhow::anyhow!("cache mutation lock poisoned; restart to recover durable records")
        })?;
        self.ensure_ready()?;
        ensure!(
            !self.0.directory.exists(".nxrt-artifact-commit.json"),
            "an artifact commit needs recovery; restart the server before starting another download"
        );
        let manifest = plan.encode()?;
        let credit = usage_for(&plan, manifest.len())?;
        let mut usage = self
            .0
            .usage
            .lock()
            .map_err(|_| anyhow::anyhow!("model cache accounting lock poisoned"))?;
        let total = usage.add(credit)?;
        total.admit(self.0.limits)?;
        let name = stage_name(plan.id());
        ensure!(
            matches!(self.0.directory.symlink_metadata(&name),Err(error) if error.kind()==std::io::ErrorKind::NotFound),
            "model '{}' already has a staged cache transfer; resume or delete it through /models, or restart to recover its persisted transfer",
            plan.id()
        );
        if let Ok(dir) = self.0.directory.open_dir(package_name(plan.id())) {
            let old = self.0.read_plan(&dir)?;
            ensure!(
                plan.artifacts().is_some() && old.artifacts().is_some() && plan.same_source(&old),
                "model '{}' already has a published executable or different-commit cache entry; delete it before changing its source",
                plan.id()
            );
        }
        let temporary = tempfile::Builder::new()
            .prefix(".nxrt-prepare-")
            .tempdir_in(&self.0.path)
            .context("create private transfer initialization directory")?;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(temporary.path().join(MANIFEST))?;
        file.write_all(&manifest)
            .context("write immutable transfer plan")?;
        file.sync_all().context("persist immutable transfer plan")?;
        drop(file);
        let destination = Dir::open_ambient_dir(temporary.path(), cap_std::ambient_authority())?;
        for (name, expected_bytes) in plan.files() {
            if let Some(source) = sources
                .iter()
                .find(|source| source.plan.shares_file(&plan, name))
            {
                ensure!(
                    Arc::ptr_eq(&source.root, &self.0),
                    "seed source belongs to another cache"
                );
                let source_dir = self.0.directory.open_dir(&source.directory)?;
                if let Some(parent) = Path::new(name).parent() {
                    destination.create_dir_all(parent)?;
                }
                let metadata = source_dir.symlink_metadata(name)?;
                ensure!(
                    metadata.is_file() && metadata.len() == expected_bytes,
                    "cached GGUF seed {name:?} changed type or size; delete and redownload its owning artifact set"
                );
                let mut source_options = OpenOptions::new();
                source_options.read(true);
                #[cfg(unix)]
                {
                    use cap_std::fs::OpenOptionsExt;
                    source_options.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
                }
                let mut input = source_dir.open_with(name, &source_options)?;
                ensure!(
                    input.metadata()?.is_file(),
                    "cached GGUF seed {name:?} is not regular; delete and redownload its owning artifact set"
                );
                let mut options = OpenOptions::new();
                options.write(true).create_new(true);
                #[cfg(unix)]
                {
                    use cap_std::fs::OpenOptionsExt;
                    options.mode(0o600);
                }
                let mut output = destination.open_with(name, &options)?;
                let copied=std::io::copy(&mut (&mut input).take(expected_bytes),&mut output).with_context(||format!("copy bounded immutable GGUF artifact {name:?} into admitted augmentation stage"))?;
                let mut extra = [0u8; 1];
                ensure!(
                    copied == expected_bytes && input.read(&mut extra)? == 0,
                    "cached GGUF seed {name:?} changed length while copying; delete and redownload its owning artifact set"
                );
                output.sync_all()?;
            }
        }
        drop(destination);
        self.0.sync_directory(temporary.path())?;
        self.0
            .directory
            .rename(
                temporary
                    .path()
                    .file_name()
                    .expect("private temporary name"),
                &self.0.directory,
                &name,
            )
            .context("publish durable pending transfer")?;
        let _ = temporary.keep();
        *usage = total;
        self.0.sync_directory(&self.0.path).context("pending cache plan is committed but directory sync failed; restart to recover it before retrying")?;
        Ok(PendingTransfer {
            stage: Stage {
                root: Arc::clone(&self.0),
                path: self.0.path.join(&name),
                directory: name,
                plan: Arc::new(plan),
                credit,
            },
        })
    }
    pub(crate) fn remove(&self, package: Arc<PublishedPackage>) -> Result<(), CacheOperationError> {
        if self.0.directory.exists(".nxrt-artifact-commit.json") || self.ensure_ready().is_err() {
            return Err(CacheOperationError {
                package,
                cause: anyhow::anyhow!(
                    "an artifact transaction needs recovery; restart before deleting cached models"
                ),
            });
        }
        if !Arc::ptr_eq(&self.0, &package.root) {
            return Err(CacheOperationError {
                cause: anyhow::anyhow!(
                    "model '{}' belongs to a different cache; remove it through its owning server",
                    package.id()
                ),
                package,
            });
        }
        let package=Arc::try_unwrap(package).map_err(|package|CacheOperationError{cause:anyhow::anyhow!("model '{}' still has active cache owners; finish or cancel active requests before deleting it",package.id()),package})?;
        self.0
            .remove_directory(&package.directory, &package.plan, package.usage)
            .map_err(|cause| CacheOperationError {
                package: Arc::new(package),
                cause,
            })
    }
}
impl CacheRoot {
    fn remove_directory(
        &self,
        name: &str,
        plan: &DownloadPlan,
        credit: Usage,
    ) -> anyhow::Result<()> {
        ensure!(
            !self.directory.exists(".nxrt-artifact-commit.json")
                && !self
                    .cleanup_recovery_required
                    .load(std::sync::atomic::Ordering::Acquire),
            "an artifact transaction needs recovery; restart before cancelling or deleting cache entries"
        );
        let mut usage = self
            .usage
            .lock()
            .map_err(|_| anyhow::anyhow!("model cache accounting lock poisoned"))?;
        let mut nonce = [0_u8; 16];
        getrandom::fill(&mut nonce).context("allocate cache deletion transaction id")?;
        let trash = format!(".nxrt-trash-{:x}", Sha256::digest(nonce));
        self.directory
            .rename(name, &self.directory, &trash)
            .with_context(|| {
                format!(
                    "unpublish cached model '{}'; check permissions and active file handles",
                    plan.id()
                )
            })?;
        match self.purge(&trash, plan) {
            Ok(()) => usage.subtract(credit),
            Err(error) => {
                tracing::error!(model=plan.id(),%trash,%error,"model is unpublished; cleanup is pending and quota remains charged, repair cache permissions and restart to retry cleanup")
            }
        }
        Ok(())
    }
    fn purge(&self, name: &str, plan: &DownloadPlan) -> anyhow::Result<()> {
        let dir = self.directory.open_dir(name)?;
        verify_files(&dir, plan, true)?;
        let mut directories = Vec::new();
        let mut stack = vec![(dir.try_clone()?, String::new())];
        while let Some((parent, prefix)) = stack.pop() {
            for entry in parent.entries()? {
                let entry = entry?;
                let child = entry.file_name();
                let path = format!(
                    "{prefix}{}",
                    child.to_str().context("non-UTF-8 cache cleanup entry")?
                );
                if entry.file_type()?.is_dir() {
                    directories.push(path.clone());
                    stack.push((parent.open_dir(&child)?, format!("{path}/")));
                } else if path != MANIFEST {
                    let mut options = OpenOptions::new();
                    options.read(true).write(true);
                    #[cfg(unix)]
                    {
                        use cap_std::fs::OpenOptionsExt;
                        options.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
                    }
                    let file = dir.open_with(&path, &options)?.into_std();
                    file.lock().with_context(|| format!(
                        "wait for staged file {path:?} to finish its disk operation before deletion"
                    ))?;
                    drop(file);
                    dir.remove_file(&path)?;
                }
            }
        }
        directories.sort_by_key(|path| std::cmp::Reverse(path.len()));
        for path in directories {
            dir.remove_dir(path)?;
        }
        // Keep the plan until artifact cleanup succeeds, so an interrupted purge is recoverable.
        dir.remove_file(MANIFEST)?;
        drop(dir);
        self.directory.remove_dir(name)?;
        Ok(())
    }
}
fn verify_files(directory: &Dir, plan: &DownloadPlan, partial: bool) -> anyhow::Result<()> {
    let expected = plan
        .files()
        .map(|(path, bytes)| (path.to_owned(), bytes))
        .collect::<std::collections::BTreeMap<_, _>>();
    let mut found = std::collections::BTreeSet::new();
    let mut stack = vec![(directory.try_clone()?, String::new())];
    while let Some((dir, prefix)) = stack.pop() {
        for entry in dir.entries()? {
            let entry = entry?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| anyhow::anyhow!("non-UTF-8 cached package path"))?;
            let path = format!("{prefix}{name}");
            let kind = entry.file_type()?;
            if kind.is_dir() {
                let nested = format!("{path}/");
                ensure!(
                    expected.keys().any(|file| file.starts_with(&nested)),
                    "unexpected cache directory {path:?}; restore the immutable package"
                );
                stack.push((dir.open_dir(&name)?, nested));
            } else if path == MANIFEST {
                ensure!(kind.is_file(), "cache manifest is not a regular file");
            } else {
                let bytes = expected.get(&path).with_context(|| {
                    format!("unexpected cache file {path:?}; restore the immutable package")
                })?;
                ensure!(
                    kind.is_file(),
                    "cache file {path:?} is not regular; restore the immutable package"
                );
                let actual = entry.metadata()?.len();
                ensure!(
                    if partial {
                        actual <= *bytes
                    } else {
                        actual == *bytes
                    },
                    "cached model '{}' file {path:?} has invalid length {actual}, expected {}; cancel or redownload this entry",
                    plan.id(),
                    bytes
                );
                found.insert(path);
            }
        }
    }
    ensure!(
        partial || found.len() == expected.len(),
        "cached model '{}' is missing files; download the package again",
        plan.id()
    );
    Ok(())
}
impl Stage {
    fn publish(self) -> Result<Arc<PublishedPackage>, TransferFailure> {
        let result = (|| -> anyhow::Result<ExecutableSource> {
            let _mutation = self.root.mutation.lock().map_err(|_| {
                anyhow::anyhow!("cache mutation lock poisoned; restart to recover durable records")
            })?;
            if self.plan.is_executable() {
                let selection = self.plan.model().package_selection();
                if onnx_genai_model_io::PipelineModelDirectory::load_if_declared_with_selection(
                    &self.path,
                    &selection,
                    &onnx_genai_engine::OnnxLoadLimits::default(),
                )?
                .is_none()
                {
                    onnx_genai_model_io::ModelDirectory::load_with_package_selection(
                        &self.path, &selection,
                    )
                    .context("validate downloaded model package before publication")?;
                }
            }
            let dir = self.root.directory.open_dir(&self.directory)?;
            verify_files(&dir, &self.plan, false)?;
            let executable = ExecutableSource::qualify(&dir, &self.plan);
            // Windows refuses to rename a directory while this verification
            // handle is still open. Publication no longer needs it.
            drop(dir);
            if self.plan.artifacts().is_some() {
                return self
                    .root
                    .commit_artifact_stages(&[self.plan.id().to_owned()], &[])
                    .map(|()| executable);
            }
            let _usage = self
                .root
                .usage
                .lock()
                .map_err(|_| anyhow::anyhow!("model cache accounting lock poisoned"))?;
            let name = package_name(self.plan.id());
            ensure!(
                matches!(self.root.directory.symlink_metadata(&name),Err(error) if error.kind()==std::io::ErrorKind::NotFound),
                "model '{}' already has a published cache entry",
                self.plan.id()
            );
            self.root
                .directory
                .rename(&self.directory, &self.root.directory, name)
                .context("atomically publish verified model package")?;
            Ok(executable)
        })();
        match result {
            Ok(executable) => Ok(Arc::new(PublishedPackage {
                executable,
                directory: package_name(self.plan.id()),
                root: self.root,
                plan: self.plan,
                usage: self.credit,
            })),
            Err(cause) => Err(TransferFailure {
                transfer: PendingTransfer { stage: self },
                cause,
            }),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::model_hub::{
        HubModel,
        tests::{Transfer, hub},
    };
    pub(crate) async fn complete(
        cache: &ModelCache,
        client: &HubClient,
        plan: DownloadPlan,
    ) -> Arc<PublishedPackage> {
        let transfer = cache.begin_seeded(plan, &[]).unwrap();
        let (_control, mut pause) = tokio::sync::watch::channel(false);
        match transfer.run(client, &mut pause, |_| {}).await {
            TransferOutcome::Complete(complete) => {
                tokio::task::spawn_blocking(move || complete.publish())
                    .await
                    .unwrap()
                    .unwrap()
            }
            TransferOutcome::Failed(failure) => {
                panic!("fixture transfer failed: {:#}", failure.cause)
            }
            TransferOutcome::Paused(_) => panic!("fixture transfer unexpectedly paused"),
        }
    }
    fn limits() -> CacheLimits {
        CacheLimits {
            bytes: 4 * 1024 * 1024,
            files: 32,
            models: 2,
        }
    }
    async fn plan(client: &HubClient) -> DownloadPlan {
        client
            .plan(
                HubModel::new("owner/package".into(), "main".into()).unwrap(),
                HubLimits {
                    bytes: 1024 * 1024,
                    files: 16,
                },
            )
            .await
            .unwrap()
    }
    #[tokio::test]
    async fn cache_publication_survives_restart_and_native_package_loading() {
        let root = tempfile::tempdir().unwrap();
        let (cache, packages, pending) = ModelCache::open(root.path(), limits()).unwrap();
        assert!(packages.is_empty());
        assert!(pending.is_empty());
        let (client, task) = hub(Transfer::Valid).await;
        let package = complete(&cache, &client, plan(&client).await).await;
        assert_eq!(package.id(), "owner/package");
        assert_eq!(package.commit(), "a".repeat(40));
        crate::AppState::load(
            &package
                .executable_spec()
                .expect("executable package fixture")
                .path,
            Some(package.id().into()),
        )
        .unwrap();
        drop(package);
        drop(cache);
        let (cache, mut packages, pending) = ModelCache::open(root.path(), limits()).unwrap();
        assert_eq!(packages.len(), 1);
        assert!(pending.is_empty());
        let package = packages.pop().unwrap();
        assert_eq!(package.id(), "owner/package");
        let path = package
            .executable_spec()
            .expect("executable package fixture")
            .path;
        cache.remove(package).unwrap();
        assert!(!path.exists());
        drop(cache);
        assert!(
            ModelCache::open(root.path(), limits())
                .unwrap()
                .1
                .is_empty()
        );
        task.abort();
    }
    #[tokio::test]
    async fn cache_reservations_bound_unpublished_downloads_and_release_on_drop() {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(
            root.path(),
            CacheLimits {
                models: 1,
                ..limits()
            },
        )
        .unwrap();
        let (client, task) = hub(Transfer::Valid).await;
        let plan = plan(&client).await;
        let stage = cache
            .begin_seeded(
                DownloadPlan::decode(&plan.encode().unwrap(), cache.hub_limits()).unwrap(),
                &[],
            )
            .unwrap();
        assert!(!root.path().join(package_name(plan.id())).exists());
        let error = cache
            .begin_seeded(
                DownloadPlan::decode(&plan.encode().unwrap(), cache.hub_limits()).unwrap(),
                &[],
            )
            .err()
            .expect("pending reservations count against quota");
        assert!(error.to_string().contains("quota exhausted"), "{error:#}");
        stage.cancel().unwrap();
        let stage = cache
            .begin_seeded(
                DownloadPlan::decode(&plan.encode().unwrap(), cache.hub_limits()).unwrap(),
                &[],
            )
            .unwrap();
        stage.cancel().unwrap();
        assert_eq!(
            std::fs::read_dir(root.path()).unwrap().count(),
            1,
            "only process lock remains"
        );
        task.abort();
    }
    #[tokio::test]
    async fn cache_deletion_requires_matching_root_and_unique_package_ownership() {
        let root = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let (other, _, _) = ModelCache::open(other.path(), limits()).unwrap();
        let (client, task) = hub(Transfer::Valid).await;
        let package = complete(&cache, &client, plan(&client).await).await;
        assert!(
            other
                .remove(Arc::clone(&package))
                .unwrap_err()
                .to_string()
                .contains("different cache")
        );
        let live = Arc::clone(&package);
        let failure = cache.remove(package).unwrap_err();
        assert!(failure.to_string().contains("active cache owners"));
        let package = failure.package;
        assert!(
            package
                .executable_spec()
                .expect("executable package fixture")
                .path
                .is_dir()
        );
        drop(live);
        cache.remove(package).unwrap();
        task.abort();
    }
    #[tokio::test]
    async fn failed_transfers_preserve_the_plan_until_explicit_cancellation() {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let (client, task) = hub(Transfer::Corrupt).await;
        let transfer = cache.begin_seeded(plan(&client).await, &[]).unwrap();
        let (_control, mut pause) = tokio::sync::watch::channel(false);
        let TransferOutcome::Failed(failure) = transfer.run(&client, &mut pause, |_| {}).await
        else {
            panic!("corrupt transfer must fail")
        };
        assert!(failure.cause.to_string().contains("SHA-256"));
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 2);
        failure.transfer.cancel().unwrap();
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
        task.abort();
    }
    #[test]
    fn cache_lock_and_unknown_entries_do_not_delete_operator_files() {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let error = ModelCache::open(root.path(), limits())
            .err()
            .expect("cache has one process owner");
        assert!(error.to_string().contains("another server"), "{error:#}");
        drop(cache);
        std::fs::write(root.path().join("operator-data"), "keep").unwrap();
        assert!(ModelCache::open(root.path(), limits()).is_err());
        assert_eq!(
            std::fs::read_to_string(root.path().join("operator-data")).unwrap(),
            "keep"
        );
    }
    #[tokio::test]
    async fn detached_owner_threads_keep_package_files_until_their_state_is_destroyed() {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let (client, task) = hub(Transfer::Valid).await;
        let package = complete(&cache, &client, plan(&client).await).await;
        let (commands, _receiver) = tokio::sync::mpsc::channel(1);
        let (finish, finished) = std::sync::mpsc::channel::<()>();
        let (worker, ()) = crate::worker::WorkerHandle::spawn(
            crate::worker::WorkerId::PRIMARY,
            "cache-owner-test".into(),
            commands,
            move || Ok::<_, anyhow::Error>((finished, ())),
            |finished| {
                finished.recv().unwrap();
            },
        )
        .unwrap();
        let pool = crate::worker::WorkerPool::new(
            crate::worker_backing::WorkerBacking::for_test(vec![worker]),
            crate::worker::ModelInstanceId::for_test(),
        );
        pool.bind_cached_package(&package).unwrap();
        drop(pool); // the thread remains live even after its last handle is detached
        let failure = cache.remove(package).unwrap_err();
        assert!(failure.to_string().contains("active cache owners"));
        let package = failure.package;
        assert!(
            package
                .executable_spec()
                .expect("executable package fixture")
                .path
                .is_dir()
        );
        finish.send(()).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while Arc::strong_count(&package) > 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        cache.remove(package).unwrap();
        task.abort();
    }
    #[tokio::test]
    async fn admitted_model_removal_finishes_after_its_waiter_is_cancelled() {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let (client, task) = hub(Transfer::Valid).await;
        let package = complete(&cache, &client, plan(&client).await).await;
        let path = package
            .executable_spec()
            .expect("executable package fixture")
            .path;
        let registry = crate::registry::ModelRegistry::new_for_test();
        registry.register_cached(package, None).await.unwrap();
        let (entered, ready) = tokio::sync::oneshot::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let blocked_cache = cache.clone();
        let blocker = tokio::task::spawn_blocking(move || {
            let _held = blocked_cache.0.usage.lock().unwrap();
            entered.send(()).unwrap();
            released.recv().unwrap();
        });
        ready.await.unwrap();
        let removing_registry = registry.clone();
        let removal = tokio::spawn(async move {
            removing_registry
                .remove_cached(cache, "owner/package".into())
                .await
        });
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while registry.contains_available("owner/package").unwrap() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        removal.abort();
        release.send(()).unwrap();
        blocker.await.unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while path.exists() || registry.default_id().unwrap().is_some() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(!registry.contains_available("owner/package").unwrap());
        task.abort();
    }
    #[tokio::test]
    async fn paused_transfers_survive_restart_and_keep_their_quota_reservation() {
        let root = tempfile::tempdir().unwrap();
        let bounds = CacheLimits {
            models: 1,
            ..limits()
        };
        let (cache, _, _) = ModelCache::open(root.path(), bounds).unwrap();
        let (client, task) = hub(Transfer::Valid).await;
        let transfer = cache.begin_seeded(plan(&client).await, &[]).unwrap();
        let (control, mut pause) = tokio::sync::watch::channel(false);
        let outcome = transfer
            .run(&client, &mut pause, |state| {
                if state.package_bytes > 0 {
                    let _ = control.send(true);
                }
            })
            .await;
        let TransferOutcome::Paused(transfer) = outcome else {
            panic!("cooperative pause must preserve the transfer")
        };
        assert!(transfer.path().join("inference_metadata.yaml").is_file());
        drop(transfer);
        drop(cache);
        let (cache, published, mut pending) = ModelCache::open(root.path(), bounds).unwrap();
        assert!(published.is_empty());
        assert_eq!(pending.len(), 1);
        let transfer = pending.pop().unwrap();
        assert_eq!(transfer.plan().commit(), "a".repeat(40));
        let same =
            DownloadPlan::decode(&transfer.plan().encode().unwrap(), cache.hub_limits()).unwrap();
        assert!(
            cache
                .begin_seeded(same, &[])
                .err()
                .unwrap()
                .to_string()
                .contains("quota exhausted")
        );
        let (_control, mut resume) = tokio::sync::watch::channel(false);
        let TransferOutcome::Complete(complete) = transfer.run(&client, &mut resume, |_| {}).await
        else {
            panic!("recovered transfer must complete")
        };
        let package = tokio::task::spawn_blocking(move || complete.publish())
            .await
            .unwrap()
            .unwrap();
        crate::AppState::load(
            &package
                .executable_spec()
                .expect("executable package fixture")
                .path,
            Some(package.id().into()),
        )
        .unwrap();
        cache.remove(package).unwrap();
        task.abort();
    }
    #[tokio::test]
    async fn startup_finishes_interrupted_deletions_without_losing_the_manifest_early() {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let (client, task) = hub(Transfer::Valid).await;
        let package = complete(&cache, &client, plan(&client).await).await;
        cache
            .0
            .directory
            .rename(&package.directory, &cache.0.directory, ".nxrt-trash-test")
            .unwrap();
        cache
            .0
            .directory
            .open_dir(".nxrt-trash-test")
            .unwrap()
            .remove_file("tokenizer.json")
            .unwrap();
        drop(package);
        drop(cache);
        std::fs::create_dir(root.path().join(".nxrt-trash-empty")).unwrap();
        let (cache, published, pending) = ModelCache::open(
            root.path(),
            CacheLimits {
                bytes: 1,
                files: 1,
                models: 1,
            },
        )
        .unwrap();
        assert!(published.is_empty() && pending.is_empty());
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
        drop(cache);
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let package = complete(&cache, &client, plan(&client).await).await;
        cache.remove(package).unwrap();
        task.abort();
    }
    #[test]
    fn startup_recovers_only_private_metadata_initialization_directories() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join(".nxrt-prepare-test")).unwrap();
        std::fs::write(root.path().join(".nxrt-prepare-test").join(MANIFEST), b"{").unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        assert!(!root.path().join(".nxrt-prepare-test").exists());
        drop(cache);
        std::fs::create_dir(root.path().join(".nxrt-prepare-foreign")).unwrap();
        std::fs::write(
            root.path().join(".nxrt-prepare-foreign/operator-data"),
            "keep",
        )
        .unwrap();
        assert!(ModelCache::open(root.path(), limits()).is_err());
        assert_eq!(
            std::fs::read_to_string(root.path().join(".nxrt-prepare-foreign/operator-data"))
                .unwrap(),
            "keep"
        );
    }
    #[tokio::test]
    async fn owned_staged_files_reject_overlapping_disk_owners() {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let (client, task) = hub(Transfer::Valid).await;
        let mut transfer = cache.begin_seeded(plan(&client).await, &[]).unwrap();
        let first = transfer.open_file("tokenizer.json").await.unwrap();
        let error = transfer.open_file("tokenizer.json").await.unwrap_err();
        assert!(error.to_string().contains("still owned"), "{error:#}");
        drop(first.into_std().await);
        drop(
            transfer
                .open_file("tokenizer.json")
                .await
                .unwrap()
                .into_std()
                .await,
        );
        transfer.cancel().unwrap();
        task.abort();
    }
}

#[cfg(test)]
pub(crate) mod gguf_execution_tests {
    use super::*;
    use crate::model_preset::{ModelPresetRuntime, SourceMmproj};
    pub(crate) const MODEL: &[u8] =
        include_bytes!("../tests/fixtures/cache_execution/python_llama_f32.gguf");
    const PROJECTOR: &[u8] =
        include_bytes!("../tests/fixtures/cache_execution/clip_mlp_legacy_f32.gguf");
    pub(crate) fn limits() -> CacheLimits {
        CacheLimits {
            bytes: 4 * 1024 * 1024,
            files: 32,
            models: 8,
        }
    }
    pub(crate) fn plan(
        primary: &[&str],
        mmproj: &[&str],
        draft: &[&str],
        files: &[(&str, &[u8])],
    ) -> DownloadPlan {
        let mut sidecars = Vec::new();
        if !mmproj.is_empty() {
            sidecars.push(serde_json::json!({"kind":"mmproj","files":mmproj}));
        }
        if !draft.is_empty() {
            sidecars.push(serde_json::json!({"kind":"mtp","files":draft}));
        }
        let manifest = serde_json::json!({
            "version":4,"repository":"owner/model","revision":"main","variant":"Q8_0",
            "sha":"a".repeat(40),"file":null,"sidecars":null,
            "purpose":{"kind":"gguf_artifacts","artifacts":{
                "primary":primary,"sidecars":sidecars,"resolved_sidecars":if draft.is_empty() { vec!["mmproj"] } else { vec!["mmproj", "mtp"] }}},
            "siblings":files.iter().map(|(name,bytes)| serde_json::json!({
                "rfilename":name,"size":bytes.len(),"lfs":{"size":bytes.len(),"sha256":format!("{:x}",Sha256::digest(bytes))}
            })).collect::<Vec<_>>()
        });
        DownloadPlan::decode(
            &serde_json::to_vec(&manifest).unwrap(),
            HubLimits {
                bytes: 4 * 1024 * 1024,
                files: 32,
            },
        )
        .unwrap()
    }
    pub(crate) fn publish(
        cache: &ModelCache,
        plan: DownloadPlan,
        files: &[(&str, &[u8])],
    ) -> Arc<PublishedPackage> {
        let transfer = cache.begin_seeded(plan, &[]).unwrap();
        for (name, bytes) in files {
            let path = transfer.stage.path.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, bytes).unwrap();
        }
        transfer.stage.publish().unwrap()
    }
    fn explicit_file_plan(name: &str, bytes: &[u8]) -> DownloadPlan {
        let original = plan(&[name], &[], &[], &[(name, bytes)]);
        let mut wire: serde_json::Value =
            serde_json::from_slice(&original.encode().unwrap()).unwrap();
        wire["file"] = name.into();
        wire["purpose"]["kind"] = "file_artifact".into();
        DownloadPlan::decode(
            &serde_json::to_vec(&wire).unwrap(),
            HubLimits {
                bytes: 4 * 1024 * 1024,
                files: 32,
            },
        )
        .unwrap()
    }
    #[test]
    fn explicit_extensionless_real_gguf_executes_but_plain_files_and_known_shards_do_not() {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let name = "nested/decoder";
        let package = publish(&cache, explicit_file_plan(name, MODEL), &[(name, MODEL)]);
        assert!(package.is_executable());
        let spec = package.executable_spec().unwrap();
        assert!(spec.path.ends_with(name));
        assert_eq!(spec.package_variant, None);
        drop(spec);
        cache.remove(package).unwrap();
        let bytes = &b"ordinary data file, not a GGUF container"[..];
        let package = publish(
            &cache,
            explicit_file_plan("data.bin", bytes),
            &[("data.bin", bytes)],
        );
        assert!(!package.is_executable());
        assert!(
            package
                .executable_spec()
                .unwrap_err()
                .is::<CacheOnlyArtifacts>()
        );
        cache.remove(package).unwrap();
        let name = "model-00001-of-00002";
        let package = publish(&cache, explicit_file_plan(name, MODEL), &[(name, MODEL)]);
        assert!(
            !package.is_executable(),
            "extensionless known first shard is not a complete primary"
        );
        cache.remove(package).unwrap();
        let mut broken = MODEL.to_vec();
        broken[4..8].copy_from_slice(&99u32.to_le_bytes());
        let package = publish(
            &cache,
            explicit_file_plan("decoder", &broken),
            &[("decoder", &broken)],
        );
        assert!(!package.is_executable());
        let error = format!("{:#}", package.executable_spec().unwrap_err());
        assert!(
            error.contains("decoder") && error.contains("unsupported GGUF version 99"),
            "{error}"
        );
    }
    #[test]
    fn cached_real_single_gguf_has_original_path_not_quant_variant_and_cold_restart() {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let files = [
            ("nested/model-Q8_0.gguf", MODEL),
            ("nested/mmproj-F16.gguf", PROJECTOR),
        ];
        let package = publish(
            &cache,
            plan(&[files[0].0], &[files[1].0], &[], &files),
            &files,
        );
        assert!(package.is_executable());
        let mut spec = package.executable_spec().unwrap();
        assert!(spec.path.ends_with(files[0].0));
        assert!(spec.path.is_file());
        assert_eq!(
            spec.package_variant, None,
            "Hub quant is not an Nxrt package variant"
        );
        // Startup/remote runtime policy is already selected; package supplies
        // only its actual declared companion source, not a directory guess.
        spec.preset = Some(ModelPresetRuntime {
            mmproj_auto: Some(false),
            ..Default::default()
        });
        package.apply_source_defaults(&mut spec);
        assert_eq!(
            spec.preset.as_ref().unwrap().resolved_mmproj(None).unwrap(),
            None
        );
        spec.preset.as_mut().unwrap().mmproj_auto = Some(true);
        let chosen = spec
            .preset
            .as_ref()
            .unwrap()
            .resolved_mmproj(None)
            .unwrap()
            .unwrap();
        assert!(chosen.anchor().ends_with(files[1].0));
        assert_eq!(std::fs::read(chosen.anchor()).unwrap(), PROJECTOR);
        // Repeated catalog/spec requests use the retained qualification rather
        // than scanning/reopening the header. Engine admission still reopens
        // and verifies its actual source when loading.
        let saved = spec.path.with_extension("saved");
        std::fs::rename(spec.path.as_ref(), &saved).unwrap();
        for _ in 0..3 {
            assert!(package.is_executable());
            assert!(package.executable_spec().is_ok());
        }
        std::fs::rename(&saved, spec.path.as_ref()).unwrap();
        let id = package.id().to_owned();
        drop(spec);
        drop(package);
        drop(cache);
        let (cache, packages, pending) = ModelCache::open(root.path(), limits()).unwrap();
        assert!(pending.is_empty());
        assert_eq!(packages.len(), 1);
        assert!(packages[0].is_executable());
        assert!(
            cache
                .published(&id)
                .unwrap()
                .unwrap()
                .executable_spec()
                .unwrap()
                .path
                .ends_with(files[0].0)
        );
    }
    #[test]
    fn split_and_draft_roles_never_pick_first_gguf_and_bad_header_preserves_cause() {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let files = [
            ("model-Q8_0-00001-of-00002.gguf", MODEL),
            ("model-Q8_0-00002-of-00002.gguf", MODEL),
        ];
        let package = publish(
            &cache,
            plan(&[files[0].0, files[1].0], &[], &[], &files),
            &files,
        );
        assert!(!package.is_executable());
        assert!(
            package
                .executable_spec()
                .unwrap_err()
                .to_string()
                .contains("inconsistent with its actual header")
        );
        cache.remove(package).unwrap();
        // A malformed/handwritten manifest listing only one shard must not
        // turn that shard into a complete model either.
        let files = [("model-Q8_0-00001-of-00002.gguf", MODEL)];
        let package = publish(&cache, plan(&[files[0].0], &[], &[], &files), &files);
        assert!(!package.is_executable());
        cache.remove(package).unwrap();
        let files = [("mtp-Q8_0.gguf", MODEL)];
        let package = publish(&cache, plan(&[], &[], &[files[0].0], &files), &files);
        assert!(!package.is_executable());
        cache.remove(package).unwrap();
        // Start from a real authored fixture, then corrupt a concrete wire
        // field; magic-only stubs are never the success control.
        let mut broken = MODEL.to_vec();
        broken[4..8].copy_from_slice(&99u32.to_le_bytes());
        let files = [("model-Q8_0.gguf", broken.as_slice())];
        let package = publish(&cache, plan(&[files[0].0], &[], &[], &files), &files);
        assert!(!package.is_executable());
        let error = format!("{:#}", package.executable_spec().unwrap_err());
        assert!(
            error.contains("model-Q8_0.gguf") && error.contains("unsupported GGUF version 99"),
            "{error}"
        );
        assert!(!error.contains("explicitly imported ONNX"));
    }
    #[test]
    fn canonical_header_reader_is_bounded_and_never_needs_tensor_payload() {
        use onnx_runtime_loader::GgufHeaderSource;
        let mut reader = CachedGgufHeader {
            reader: std::io::Cursor::new(MODEL),
            bytes: vec![],
            limit: MODEL.len(),
        };
        let length = onnx_runtime_loader::scan_gguf_header(&mut reader).unwrap();
        assert!(length < MODEL.len());
        assert_eq!(reader.position(), length);
        let mut header_only = CachedGgufHeader {
            reader: std::io::Cursor::new(&MODEL[..length]),
            bytes: vec![],
            limit: length,
        };
        assert_eq!(
            onnx_runtime_loader::scan_gguf_header(&mut header_only).unwrap(),
            length
        );
        let mut short = CachedGgufHeader {
            reader: std::io::Cursor::new(MODEL),
            bytes: vec![],
            limit: length - 1,
        };
        let error = onnx_runtime_loader::scan_gguf_header(&mut short).unwrap_err();
        assert!(error.to_string().contains("bounded"));
    }
    #[test]
    fn selected_split_projector_default_never_blocks_override_or_no_auto() {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let files = [
            ("model-Q8_0.gguf", MODEL),
            ("mmproj-00001-of-00002.gguf", PROJECTOR),
            ("mmproj-00002-of-00002.gguf", PROJECTOR),
        ];
        let package = publish(
            &cache,
            plan(&[files[0].0], &[files[1].0, files[2].0], &[], &files),
            &files,
        );
        assert!(
            package.is_executable(),
            "an unsupported automatic companion does not invalidate the primary"
        );
        let mut spec = package.executable_spec().unwrap();
        package.apply_source_defaults(&mut spec);
        let mut runtime = spec.preset.unwrap();
        assert!(matches!(
            &runtime.source_mmproj,
            Some(SourceMmproj::Unsupported(_))
        ));
        assert!(
            runtime
                .resolved_mmproj(None)
                .unwrap_err()
                .to_string()
                .contains("contains 2 files")
        );
        runtime.mmproj_auto = Some(false);
        assert_eq!(runtime.resolved_mmproj(None).unwrap(), None);
        assert_eq!(
            runtime
                .resolved_mmproj(Some(&onnx_genai_engine::GgufSourceSelection::Discover(
                    "global.gguf".into()
                )))
                .unwrap(),
            Some(onnx_genai_engine::GgufSourceSelection::Discover(
                "global.gguf".into()
            ))
        );
        runtime.mmproj = Some("explicit.gguf".into());
        assert_eq!(
            runtime
                .resolved_mmproj(Some(&onnx_genai_engine::GgufSourceSelection::Discover(
                    "global.gguf".into()
                )))
                .unwrap(),
            Some(onnx_genai_engine::GgufSourceSelection::Discover(
                "explicit.gguf".into()
            ))
        );
    }
}

#[cfg(test)]
mod split_gguf_role_tests {
    use super::*;
    mod wire {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../onnx-genai-mobius/tests/support/build_gguf_lora.rs"
        ));
    }
    fn members() -> [Vec<u8>; 3] {
        let facts = |n: u16| {
            vec![
                ("split.no".into(), 2, n.to_le_bytes().to_vec()),
                ("split.count".into(), 2, 3u16.to_le_bytes().to_vec()),
                ("split.tensors.count".into(), 5, 2i32.to_le_bytes().to_vec()),
            ]
        };
        [
            wire::container(&facts(0), &[]),
            wire::container(
                &facts(1),
                &[("a".into(), 0, vec![1], 1f32.to_le_bytes().to_vec())],
            ),
            wire::container(
                &facts(2),
                &[("b".into(), 0, vec![1], 2f32.to_le_bytes().to_vec())],
            ),
        ]
    }
    #[test]
    fn cached_complete_split_role_keeps_metadata_zero_and_exact_members_without_catalog_rescan() {
        use gguf_execution_tests::{limits, plan, publish};
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let bytes = members();
        let files = [
            ("model-Q8_0-00001-of-00003.gguf", bytes[0].as_slice()),
            ("model-Q8_0-00002-of-00003.gguf", bytes[1].as_slice()),
            ("model-Q8_0-00003-of-00003.gguf", bytes[2].as_slice()),
        ];
        let package = publish(
            &cache,
            plan(&[files[2].0, files[0].0, files[1].0], &[], &[], &files),
            &files,
        );
        assert!(package.is_executable());
        let mut spec = package.executable_spec().unwrap();
        package.apply_source_defaults(&mut spec);
        assert!(spec.path.ends_with(files[0].0));
        let source = spec
            .preset
            .as_ref()
            .unwrap()
            .source_primary
            .as_ref()
            .unwrap();
        let onnx_genai_engine::GgufSourceSelection::Exact(members) = source else {
            panic!("exact selected role required")
        };
        assert_eq!(members.members().len(), 3);
        assert!(members.members()[0].ends_with(files[0].0));
        let saved = spec.path.with_extension("saved");
        std::fs::rename(spec.path.as_ref(), &saved).unwrap();
        assert!(
            package.executable_spec().is_ok(),
            "catalog/spec consumes retained cold qualification"
        );
        std::fs::rename(&saved, spec.path.as_ref()).unwrap();
    }
    #[test]
    fn cached_quantized_split_role_inherits_only_zero_version_and_alignment_and_keeps_filename_guards()
     {
        use gguf_execution_tests::{limits, plan, publish};
        #[allow(dead_code)]
        mod encoding_wire {
            include!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../onnx-runtime-loader/tests/support/gguf_split_encoding.rs"
            ));
        }
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let bytes = encoding_wire::group(64);
        let files = [
            ("model-Q8_0-00001-of-00003.gguf", bytes[0].as_slice()),
            ("model-Q8_0-00002-of-00003.gguf", bytes[1].as_slice()),
            ("model-Q8_0-00003-of-00003.gguf", bytes[2].as_slice()),
        ];
        let package = publish(
            &cache,
            plan(&[files[2].0, files[0].0, files[1].0], &[], &[], &files),
            &files,
        );
        assert!(package.is_executable());
        assert!(
            package
                .executable_spec()
                .unwrap()
                .path
                .ends_with(files[0].0)
        );
        cache.remove(package).unwrap();
        let conflicting = encoding_wire::member(1, 3, 2, Some("a"), Some(1), None, 64);
        let files = [
            (files[0].0, bytes[0].as_slice()),
            (files[1].0, conflicting.as_slice()),
            (files[2].0, bytes[2].as_slice()),
        ];
        let package = publish(
            &cache,
            plan(&[files[0].0, files[1].0, files[2].0], &[], &[], &files),
            &files,
        );
        assert!(!package.is_executable());
        assert!(
            format!("{:#}", package.executable_spec().unwrap_err())
                .contains("quantization_version")
        );
        cache.remove(package).unwrap();
        let files = [
            ("model-Q8_0-00001-of-00003.gguf", bytes[0].as_slice()),
            ("model-Q8_0-00003-of-00003.gguf", bytes[1].as_slice()),
            ("model-Q8_0-00002-of-00003.gguf", bytes[2].as_slice()),
        ];
        let package = publish(
            &cache,
            plan(&[files[0].0, files[1].0, files[2].0], &[], &[], &files),
            &files,
        );
        assert!(!package.is_executable());
        assert!(
            package
                .executable_spec()
                .unwrap_err()
                .to_string()
                .contains("inconsistent with its actual header")
        );
    }
    #[test]
    fn cached_split_companion_exact_role_preserves_explicit_override_and_auto_false() {
        use gguf_execution_tests::{MODEL, limits, plan, publish};
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let bytes = members();
        let files = [
            ("model-Q8_0.gguf", MODEL),
            ("mmproj-Q8_0-00001-of-00003.gguf", bytes[0].as_slice()),
            ("mmproj-Q8_0-00002-of-00003.gguf", bytes[1].as_slice()),
            ("mmproj-Q8_0-00003-of-00003.gguf", bytes[2].as_slice()),
        ];
        let package = publish(
            &cache,
            plan(
                &[files[0].0],
                &[files[1].0, files[2].0, files[3].0],
                &[],
                &files,
            ),
            &files,
        );
        let mut spec = package.executable_spec().unwrap();
        package.apply_source_defaults(&mut spec);
        let runtime = spec.preset.as_mut().unwrap();
        let source = runtime.resolved_mmproj(None).unwrap().unwrap();
        let onnx_genai_engine::GgufSourceSelection::Exact(members) = source else {
            panic!("complete companion role required")
        };
        assert_eq!(members.members().len(), 3);
        runtime.mmproj_auto = Some(false);
        assert_eq!(runtime.resolved_mmproj(None).unwrap(), None);
        let explicit = onnx_genai_engine::GgufSourceSelection::Discover("operator.gguf".into());
        assert_eq!(
            runtime.resolved_mmproj(Some(&explicit)).unwrap(),
            Some(explicit)
        );
    }
}
