//! Process-local, content-keyed ephemeral cache. Every retained byte has a Disk owner.
use super::governor::ImportDiskGrant;
use anyhow::{Context, ensure};
use std::{
    collections::BTreeMap,
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, Weak},
};

pub(super) struct ImportCacheEntry {
    pub(super) root: PathBuf,
    graph_digest: [u8; 32],
    graph_bytes: u64,
    metadata_bytes: u64,
    metadata_digest: [u8; 32],
    directory: Option<std::fs::File>,
    disk: Option<ImportDiskGrant>,
}
#[derive(Debug, thiserror::Error)]
#[error(
    "remove generated GGUF cache '{path}'; actual Disk backing/grant remain quarantined; repair directory permissions and retry to reclaim it: {source}"
)]
struct ImportCacheCleanupError {
    path: PathBuf,
    #[source]
    source: std::io::Error,
}
struct QuarantinedCache {
    root: PathBuf,
    directory: Option<std::fs::File>,
    _disk: ImportDiskGrant,
}
static ENTRIES: OnceLock<Mutex<BTreeMap<PathBuf, Weak<ImportCacheEntry>>>> = OnceLock::new();
static QUARANTINE: OnceLock<Mutex<Vec<QuarantinedCache>>> = OnceLock::new();
fn digest(bytes: &[u8]) -> [u8; 32] {
    use sha2::Digest;
    sha2::Sha256::digest(bytes).into()
}
fn quarantine(root: PathBuf, directory: Option<std::fs::File>, disk: ImportDiskGrant) {
    // This is an explicit retained Disk backing owner, not a refunded failed
    // cleanup. Standard diagnostic metadata has the documented opaque boundary.
    QUARANTINE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(QuarantinedCache {
            root,
            directory,
            _disk: disk,
        });
}
fn open_directory(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(0x0200_0000);
    }
    options.open(path)
}
fn verify_directory(path: &Path, opened: &std::fs::File) -> std::io::Result<()> {
    let pinned = opened.metadata()?;
    let actual = match std::fs::symlink_metadata(path) {
        Ok(actual) => actual,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if pinned.nlink() == 0 {
                    return Err(error);
                }
            }
            return Err(std::io::Error::other(
                "generated cache directory moved out of its owned namespace; retain its Disk owner and restore the original directory path before retrying cleanup",
            ));
        }
        Err(error) => return Err(error),
    };
    if !actual.is_dir() || actual.file_type().is_symlink() {
        return Err(std::io::Error::other(
            "generated cache directory was replaced; restore the owned directory before cleanup",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if (actual.dev(), actual.ino()) != (pinned.dev(), pinned.ino()) {
            return Err(std::io::Error::other(
                "generated cache directory identity changed; refuse deletion outside the original owner",
            ));
        }
    }
    #[cfg(not(unix))]
    {
        if actual.created()? != pinned.created()? {
            return Err(std::io::Error::other(
                "generated cache directory identity changed; restore the original directory",
            ));
        }
    }
    Ok(())
}
fn remove_owned_cache(path: &Path, opened: Option<&std::fs::File>) -> std::io::Result<()> {
    let Some(opened) = opened else {
        // Before opening the newly created directory, no members were written.
        return std::fs::remove_dir(path);
    };
    verify_directory(path, opened)?;
    for name in ["decoder.onnx", "inference_metadata.json"] {
        verify_directory(path, opened)?;
        match std::fs::remove_file(path.join(name)) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    // Never remove caller-added/unrecognized files recursively.
    verify_directory(path, opened)?;
    std::fs::remove_dir(path)
}

impl ImportCacheEntry {
    pub(super) fn verify(&self) -> anyhow::Result<()> {
        verify_directory(
            &self.root,
            self.directory
                .as_ref()
                .context("generated cache has no opened directory owner")?,
        )?;
        use sha2::Digest;
        use std::io::Read;
        for (name, expected, length) in [
            ("decoder.onnx", self.graph_digest, self.graph_bytes),
            (
                "inference_metadata.json",
                self.metadata_digest,
                self.metadata_bytes,
            ),
        ] {
            let mut file = std::fs::File::open(self.root.join(name)).with_context(|| format!("verify completed GGUF cache member {name:?}; remove the poisoned cache only after its loaded users stop"))?;
            ensure!(
                file.metadata()?.len() == length,
                "GGUF cache member {name:?} changed length; restore the immutable cache after stopping its users"
            );
            let mut hash = sha2::Sha256::new();
            let mut remaining = length;
            let mut scratch = [0_u8; 64 * 1024];
            while remaining > 0 {
                let count = usize::try_from(remaining.min(scratch.len() as u64))?;
                file.read_exact(&mut scratch[..count])?;
                hash.update(&scratch[..count]);
                remaining -= count as u64;
            }
            let actual: [u8; 32] = hash.finalize().into();
            ensure!(
                actual == expected,
                "completed GGUF cache member {name:?} changed; stop its loaded users and repair the immutable cache before retrying"
            );
        }
        Ok(())
    }
    pub(super) fn publish(
        cache_root: &Path,
        key: &str,
        graph: &[u8],
        metadata: &[u8],
        reserve_disk: impl FnOnce() -> anyhow::Result<ImportDiskGrant>,
        control: &crate::ModelLoadControl,
    ) -> anyhow::Result<Arc<Self>> {
        let root = cache_root
            .join(format!("process-{}", std::process::id()))
            .join(key);
        let mut entries = ENTRIES.get_or_init(Default::default).lock().map_err(|_| {
            anyhow::anyhow!(
                "GGUF cache publication lock poisoned; restart the process before retrying"
            )
        })?;
        entries.retain(|_, entry| entry.strong_count() > 0);
        if let Some(existing) = entries.get(&root).and_then(Weak::upgrade) {
            existing.verify()?;
            ensure!(
                existing.graph_digest == digest(graph)
                    && existing.metadata_digest == digest(metadata),
                "GGUF cache identity collision or changed recipe output; use a new cache policy/recipe identity"
            );
            return Ok(existing);
        }
        // Recover only our previously quarantined directories, retaining each
        // original grant unless its backing has actually been removed.
        QUARANTINE
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(
                |entry| match remove_owned_cache(&entry.root, entry.directory.as_ref()) {
                    Ok(()) => false,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
                    Err(_) => true,
                },
            );
        std::fs::create_dir_all(root.parent().unwrap())
            .context("create explicitly configured writable GGUF cache namespace")?;
        ensure!(
            !root.exists(),
            "GGUF cache entry '{}' exists without a live admitted owner; refuse poisoned/incomplete cache reuse, stop any other process using this process namespace and remove the stale entry before retrying",
            root.display()
        );
        let disk = reserve_disk()?;
        let staging = root.with_file_name(format!(".{key}.staging"));
        std::fs::create_dir(&staging).with_context(||format!("create private GGUF staging directory '{}'; remove a stale transaction only after its owner stops", staging.display()))?;
        let mut owner = Self {
            root: staging,
            graph_digest: digest(graph),
            graph_bytes: graph.len() as u64,
            metadata_bytes: metadata.len() as u64,
            metadata_digest: digest(metadata),
            directory: None,
            disk: Some(disk),
        };
        let result = (|| {
            owner.directory = Some(open_directory(&owner.root)?);
            for (name, bytes) in [
                ("decoder.onnx", graph),
                ("inference_metadata.json", metadata),
            ] {
                control.check(crate::ModelLoadPhase::PublishCache)?;
                let path = owner.root.join(name);
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)
                    .with_context(|| {
                        format!("create generated cache member '{}'", path.display())
                    })?;
                for chunk in bytes.chunks(64 * 1024) {
                    control.check(crate::ModelLoadPhase::PublishCache)?;
                    file.write_all(chunk)?;
                }
                file.sync_all()?;
            }
            owner.verify()?;
            control.check(crate::ModelLoadPhase::BeforeCacheRename)?;
            std::fs::rename(&owner.root, &root)
                .context("atomically publish complete GGUF cache graph and metadata")?;
            owner.root = root;
            control.check(crate::ModelLoadPhase::AfterCacheRename)?;
            Ok::<_, anyhow::Error>(())
        })();
        if let Err(error) = result {
            if let Err(cleanup) = owner.cleanup() {
                return Err(cleanup.context(format!("original GGUF preparation failed: {error:#}")));
            }
            return Err(error);
        }
        let owner = Arc::new(owner);
        entries.insert(owner.root.clone(), Arc::downgrade(&owner));
        Ok(owner)
    }
    pub(super) fn cleanup(&mut self) -> anyhow::Result<()> {
        if self.disk.is_none() {
            return Ok(());
        }
        match remove_owned_cache(&self.root, self.directory.as_ref()) {
            Ok(()) => {
                self.disk.take();
                Ok(())
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                self.disk.take();
                Ok(())
            }
            Err(error) => {
                quarantine(
                    self.root.clone(),
                    self.directory.take(),
                    self.disk.take().unwrap(),
                );
                Err(anyhow::Error::new(ImportCacheCleanupError {
                    path: self.root.clone(),
                    source: error,
                }))
            }
        }
    }
}
impl Drop for ImportCacheEntry {
    fn drop(&mut self) {
        if let Err(error) = self.cleanup() {
            tracing::error!(error=%format!("{error:#}"),"GGUF cache Disk owner retained in quarantine");
        }
    }
}
