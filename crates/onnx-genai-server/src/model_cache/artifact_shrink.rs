//! Payload-free sidecar cleanup. The caller owns the registry write lock and has
//! excluded retained owners and same-source transfer references before cloning
//! the affected source capabilities. Metadata scratch has a separate hard bound;
//! it never borrows a second payload/model admission slot.
use super::{
    artifact_transaction::{ArtifactPublications, Commit, JOURNAL},
    *,
};
use std::collections::BTreeSet;
const REPLACEMENT_MANIFEST: &str = ".nxrt-shrink-manifest";
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ManifestShrink {
    pub(super) id: String,
    old_manifest: String,
    new_manifest: String,
}
struct BoundedMetadata(Vec<u8>);
impl Write for BoundedMetadata {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > (STORED_PLAN_BYTES as usize).saturating_sub(self.0.len()) {
            return Err(std::io::Error::other(
                "sidecar cleanup journal exceeds its independent 8 MiB metadata bound; remove cached model entries to reduce shared participants, or delete the model itself",
            ));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
fn read_manifest(dir: &Dir) -> anyhow::Result<String> {
    let meta = dir.symlink_metadata(MANIFEST)?;
    ensure!(
        meta.is_file() && meta.len() <= STORED_PLAN_BYTES,
        "sidecar cleanup manifest must be a regular file within the metadata bound; restore the owned cache manifest"
    );
    let mut bytes = Vec::new();
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use cap_std::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
    }
    let file = dir.open_with(MANIFEST, &options)?;
    ensure!(
        file.metadata()?.is_file(),
        "sidecar cleanup manifest changed to a nonregular file; restore its owned metadata"
    );
    file.take(STORED_PLAN_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= STORED_PLAN_BYTES,
        "sidecar cleanup manifest changed beyond its metadata bound; restore the original cache record"
    );
    String::from_utf8(bytes)
        .context("sidecar cleanup manifest is not UTF-8 JSON; restore the original cache record")
}
fn decode_manifest(text: &str) -> anyhow::Result<DownloadPlan> {
    DownloadPlan::decode(
        text.as_bytes(),
        HubLimits {
            bytes: u64::MAX,
            files: usize::MAX,
        },
    )
}
impl ManifestShrink {
    fn plans(&self) -> anyhow::Result<(DownloadPlan, DownloadPlan)> {
        let old = decode_manifest(&self.old_manifest)?;
        let new = decode_manifest(&self.new_manifest)?;
        ensure!(
            old.id() == self.id,
            "sidecar cleanup journal has a mismatched model id; restore its original metadata"
        );
        new.validate_artifact_shrink(&old)?;
        Ok((old, new))
    }
}
impl ModelCache {
    pub(crate) fn shrink_artifacts(
        &self,
        sources: &[Arc<PublishedPackage>],
        removed: &BTreeSet<String>,
    ) -> anyhow::Result<ArtifactPublications> {
        let _mutation = self.0.mutation.lock().map_err(|_| {
            anyhow::anyhow!("cache mutation lock poisoned; restart to recover sidecar cleanup")
        })?;
        self.ensure_ready()?;
        ensure!(
            !self.0.directory.exists(JOURNAL),
            "an artifact transaction needs recovery; restart before deleting more sidecars"
        );
        ensure!(
            !sources.is_empty(),
            "sidecar cleanup has no owned participants; refresh the model catalog"
        );
        let mut shrinks = Vec::new();
        let mut removals = Vec::new();
        let mut published = Vec::new();
        let mut raw_bytes = 0usize;
        let mut old_credit = Usage::default();
        let mut new_credit = Usage::default();
        let mut seen = BTreeSet::new();
        for source in sources {
            ensure!(
                Arc::ptr_eq(&source.root, &self.0)
                    && source.artifacts().is_some()
                    && seen.insert(source.id()),
                "sidecar cleanup requires unique artifact sources owned by this cache; refresh its catalog"
            );
            let dir = self.0.directory.open_dir(&source.directory).with_context(||format!("open owned GGUF model '{}' for sidecar cleanup; restore its cache directory or permissions",source.id()))?;
            let old_manifest = read_manifest(&dir).with_context(|| {
                format!(
                    "read owned GGUF model '{}' before sidecar cleanup",
                    source.id()
                )
            })?;
            let old = decode_manifest(&old_manifest)?;
            ensure!(
                old.encode()? == source.plan.encode()?
                    && usage_for(&old, old_manifest.len())? == source.usage,
                "cached model '{}' metadata changed after registration; restore it or restart before cleanup",
                source.id()
            );
            verify_files(&dir, &old, false)?;
            old_credit = old_credit.add(source.usage)?;
            match old.clone().remove_sidecar_files(
                removed,
                HubLimits {
                    bytes: u64::MAX,
                    files: usize::MAX,
                },
            )? {
                Some(new) => {
                    new.validate_artifact_shrink(&old)?;
                    let encoded = new.encode()?;
                    raw_bytes = raw_bytes
                        .checked_add(old_manifest.len())
                        .and_then(|n| n.checked_add(encoded.len()))
                        .and_then(|n| n.checked_add(source.id().len() + 64))
                        .context(
                            "sidecar cleanup metadata size overflow; remove cached model entries to reduce shared participants",
                        )?;
                    ensure!(
                        raw_bytes as u64 <= STORED_PLAN_BYTES,
                        "sidecar cleanup plan exceeds its independent 8 MiB metadata bound; remove cached model entries to reduce shared participants, or delete the model itself"
                    );
                    let usage = usage_for(&new, encoded.len())?;
                    new_credit = new_credit.add(usage)?;
                    let new_manifest = String::from_utf8(encoded)
                        .context("encode sidecar cleanup manifest as UTF-8")?;
                    shrinks.push(ManifestShrink {
                        id: source.id().into(),
                        old_manifest,
                        new_manifest,
                    });
                    let executable = ExecutableSource::qualify(
                        &self.0.directory.open_dir(&source.directory)?,
                        &new,
                    );
                    published.push(Arc::new(PublishedPackage {
                        executable,
                        root: Arc::clone(&self.0),
                        directory: source.directory.clone(),
                        plan: Arc::new(new),
                        usage,
                    }));
                }
                None => {
                    ensure!(
                        old.artifacts()
                            .is_some_and(|roles| roles.primary.is_empty()),
                        "sidecar cleanup may not remove a primary model; preserve its complete primary selection"
                    );
                    raw_bytes = raw_bytes
                        .checked_add(source.id().len() + 64)
                        .context("sidecar cleanup metadata size overflow")?;
                    ensure!(
                        raw_bytes as u64 <= STORED_PLAN_BYTES,
                        "sidecar cleanup journal exceeds its independent metadata bound; remove cached model entries to reduce shared participants"
                    );
                    removals.push(source.id().into());
                }
            }
        }
        // Prove accounting can represent the result before the durable commit.
        // Other operations can only release credit while this mutation lock is held.
        {
            let usage = self
                .0
                .usage
                .lock()
                .map_err(|_| anyhow::anyhow!("cache accounting lock poisoned"))?;
            let mut next = *usage;
            next.subtract(old_credit);
            let _ = next.add(new_credit)?;
        }
        let commit = Commit {
            version: 3,
            ids: Vec::new(),
            removals,
            shrinks,
        };
        let mut encoded = Vec::new();
        encoded
            .try_reserve_exact(STORED_PLAN_BYTES as usize)
            .context("reserve bounded sidecar cleanup journal metadata")?;
        let mut encoded = BoundedMetadata(encoded);
        serde_json::to_writer(&mut encoded, &commit)
            .context("encode bounded sidecar cleanup journal")?;
        if let Err(error) = self.0.publish_commit_journal(&encoded.0) {
            if error.is::<ArtifactCommitPending>() {
                self.0
                    .cleanup_recovery_required
                    .store(true, std::sync::atomic::Ordering::Release);
            }
            return Err(error);
        }
        drop(encoded);
        self.0
            .finish_artifact_commit(&commit)
            .map_err(|error| self.0.cleanup_pending(format!("{error:#}")))?;
        let mut usage = self.0.usage.lock().map_err(|_| {
            self.0.cleanup_pending(
                "cache accounting lock poisoned after cleanup; restart to recount committed files"
                    .into(),
            )
        })?;
        usage.subtract(old_credit);
        *usage = usage.add(new_credit).map_err(|error| {
            self.0
                .cleanup_pending(format!("committed cleanup accounting failed: {error:#}"))
        })?;
        Ok(ArtifactPublications {
            published,
            removed: commit.removals,
        })
    }
}
impl CacheRoot {
    fn cleanup_pending(&self, message: String) -> ArtifactCommitPending {
        self.cleanup_recovery_required
            .store(true, std::sync::atomic::Ordering::Release);
        ArtifactCommitPending(message)
    }
    pub(super) fn finish_artifact_shrink(&self, edit: &ManifestShrink) -> anyhow::Result<()> {
        let (old, new) = edit.plans().with_context(|| {
            format!(
                "validate committed sidecar cleanup for model '{}'; restore its original journal",
                edit.id
            )
        })?;
        let published = package_name(&edit.id);
        let dir = self.directory.open_dir(&published).with_context(|| {
            format!(
                "open model '{}' for committed sidecar cleanup; restore its owned cache directory",
                edit.id
            )
        })?;
        let current = read_manifest(&dir)?;
        ensure!(
            current == edit.old_manifest || current == edit.new_manifest,
            "sidecar cleanup manifest for '{}' differs from both committed versions; restore the journal's original metadata before recovery",
            edit.id
        );
        match dir.symlink_metadata(REPLACEMENT_MANIFEST) {
            Ok(meta) => {
                ensure!(
                    meta.is_file() && meta.len() <= STORED_PLAN_BYTES,
                    "sidecar cleanup temporary manifest for '{}' is not a bounded regular file; restore cache permissions and metadata",
                    edit.id
                );
                dir.remove_file(REPLACEMENT_MANIFEST)?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(error).with_context(|| {
                    format!(
                        "inspect sidecar cleanup temporary manifest for '{}' before recovery",
                        edit.id
                    )
                });
            }
        }
        verify_files(&dir, &old, true)?;
        for (name, bytes) in new.files() {
            let meta=dir.symlink_metadata(name).with_context(||format!("retained primary/sidecar file {name:?} is missing during cleanup; restore it before recovery"))?;
            ensure!(
                meta.is_file() && meta.len() == bytes,
                "retained file {name:?} changed during cleanup; restore its original immutable bytes"
            );
        }
        let kept = new.files().map(|(name, _)| name).collect::<BTreeSet<_>>();
        let mut obsolete_dirs = BTreeSet::new();
        let mut kept_dirs = BTreeSet::new();
        for (name, _) in new.files() {
            for parent in Path::new(name)
                .ancestors()
                .skip(1)
                .filter(|p| !p.as_os_str().is_empty())
            {
                kept_dirs.insert(parent.to_path_buf());
            }
        }
        for (name, _) in old.files().filter(|(name, _)| !kept.contains(name)) {
            match dir.symlink_metadata(name) {
                Ok(meta) => {
                    ensure!(
                        meta.is_file(),
                        "removed sidecar {name:?} is not regular; repair the owned cache path before recovery"
                    );
                    dir.remove_file(name)?;
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!("inspect removed sidecar {name:?} during cleanup")
                    });
                }
            }
            for parent in Path::new(name)
                .ancestors()
                .skip(1)
                .filter(|p| !p.as_os_str().is_empty())
            {
                if !kept_dirs.contains(parent) {
                    obsolete_dirs.insert(parent.to_path_buf());
                }
            }
        }
        let mut obsolete_dirs = obsolete_dirs.into_iter().collect::<Vec<_>>();
        obsolete_dirs.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
        for path in obsolete_dirs {
            match dir.remove_dir(&path) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!("remove empty sidecar directory '{}'", path.display())
                    });
                }
            }
        }
        self.sync_artifact_tree(&published, &new)?;
        if current != edit.new_manifest {
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use cap_std::fs::OpenOptionsExt;
                options
                    .mode(0o600)
                    .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
            }
            let mut file = dir.open_with(REPLACEMENT_MANIFEST, &options)?;
            file.write_all(edit.new_manifest.as_bytes())?;
            file.sync_all()?;
            drop(file);
            dir.rename(REPLACEMENT_MANIFEST, &dir, MANIFEST)?;
            self.sync_directory(&self.path.join(&published))?;
        }
        verify_files(&dir, &new, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_hub::{HubModel, gguf::fixture};
    fn limits() -> CacheLimits {
        CacheLimits {
            bytes: 16 * 1024 * 1024,
            files: 100,
            models: 8,
        }
    }
    async fn cached(cache: &ModelCache, hub: &HubClient) -> Arc<PublishedPackage> {
        let plan = hub
            .plan(
                HubModel::new("owner/gguf:Q4_K_M".into(), "main".into()).unwrap(),
                cache.hub_limits(),
            )
            .await
            .unwrap();
        super::super::tests::complete(cache, hub, plan).await
    }
    #[tokio::test]
    async fn cleanup_recovers_journal_unlink_partial_manifest_and_atomic_swap_without_copying_primary()
     {
        for phase in [
            "journal",
            "partial_manifest",
            "after_unlink",
            "after_manifest_swap",
        ] {
            let root = tempfile::tempdir().unwrap();
            let (hub, _, server) = fixture().await;
            let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
            let source = cached(&cache, &hub).await;
            let dir = cache.0.directory.open_dir(&source.directory).unwrap();
            let old_manifest = read_manifest(&dir).unwrap();
            let old = decode_manifest(&old_manifest).unwrap();
            let sidecar = source.artifacts().unwrap().sidecars[0].files[0].clone();
            let removed = [sidecar.clone()].into_iter().collect();
            let new = old
                .clone()
                .remove_sidecar_files(
                    &removed,
                    HubLimits {
                        bytes: u64::MAX,
                        files: usize::MAX,
                    },
                )
                .unwrap()
                .unwrap();
            let new_manifest = String::from_utf8(new.encode().unwrap()).unwrap();
            let new_usage = usage_for(&new, new_manifest.len()).unwrap();
            let primary = cache
                .0
                .path
                .join(&source.directory)
                .join(&source.artifacts().unwrap().primary[0]);
            let original = std::fs::read(&primary).unwrap();
            #[cfg(unix)]
            let original_inode = {
                use std::os::unix::fs::MetadataExt;
                std::fs::metadata(&primary).unwrap().ino()
            };
            let commit = Commit {
                version: 3,
                ids: Vec::new(),
                removals: Vec::new(),
                shrinks: vec![ManifestShrink {
                    id: source.id().into(),
                    old_manifest,
                    new_manifest: new_manifest.clone(),
                }],
            };
            cache
                .0
                .publish_commit_journal(&serde_json::to_vec(&commit).unwrap())
                .unwrap();
            if phase == "partial_manifest" {
                let mut file = dir.create(REPLACEMENT_MANIFEST).unwrap();
                file.write_all(&new_manifest.as_bytes()[..new_manifest.len() / 2])
                    .unwrap();
                file.sync_all().unwrap();
            }
            if phase == "after_unlink" || phase == "after_manifest_swap" {
                dir.remove_file(&sidecar).unwrap();
            }
            if phase == "after_manifest_swap" {
                let mut file = dir.create(REPLACEMENT_MANIFEST).unwrap();
                file.write_all(new_manifest.as_bytes()).unwrap();
                file.sync_all().unwrap();
                drop(file);
                dir.rename(REPLACEMENT_MANIFEST, &dir, MANIFEST).unwrap();
                cache
                    .0
                    .sync_directory(&cache.0.path.join(&source.directory))
                    .unwrap();
            }
            drop(dir);
            drop(source);
            drop(cache);
            let (cache, packages, pending) = ModelCache::open(
                root.path(),
                CacheLimits {
                    bytes: new_usage.bytes,
                    files: new_usage.files,
                    models: 1,
                },
            )
            .unwrap();
            assert!(pending.is_empty());
            assert_eq!(packages.len(), 1);
            assert!(packages[0].artifacts().unwrap().sidecars.is_empty());
            assert_eq!(std::fs::read(&primary).unwrap(), original, "{phase}");
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                assert_eq!(
                    std::fs::metadata(&primary).unwrap().ino(),
                    original_inode,
                    "{phase}: retained backing must survive recovery"
                );
            }
            assert!(!cache.0.directory.exists(JOURNAL));
            assert!(
                !cache
                    .0
                    .directory
                    .open_dir(&packages[0].directory)
                    .unwrap()
                    .exists(REPLACEMENT_MANIFEST)
            );
            assert_eq!(
                *cache.0.usage.lock().unwrap(),
                new_usage,
                "{phase}: startup recounts exact committed credit"
            );
            drop(packages);
            drop(cache);
            server.abort();
        }
    }
    #[tokio::test]
    async fn cleanup_metadata_hard_bound_fails_before_mutating_even_when_payload_quota_is_tighter()
    {
        let root = tempfile::tempdir().unwrap();
        let (hub, _, server) = fixture().await;
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let source = cached(&cache, &hub).await;
        let directory = source.directory.clone();
        let raw = read_manifest(&cache.0.directory.open_dir(&directory).unwrap()).unwrap();
        drop(source);
        drop(cache);
        let mut expanded = vec![b' '; STORED_PLAN_BYTES as usize - 64 - raw.len()];
        expanded.extend_from_slice(raw.as_bytes());
        std::fs::write(root.path().join(&directory).join(MANIFEST), expanded).unwrap();
        let (cache, mut packages, _) = ModelCache::open(
            root.path(),
            CacheLimits {
                bytes: 1,
                files: 1,
                models: 1,
            },
        )
        .unwrap();
        let source = packages.pop().unwrap();
        let before = *cache.0.usage.lock().unwrap();
        let removed = source.artifacts().unwrap().sidecars[0]
            .files
            .iter()
            .cloned()
            .collect();
        let error = cache
            .shrink_artifacts(&[Arc::clone(&source)], &removed)
            .err()
            .unwrap();
        assert!(
            format!("{error:#}").contains("independent 8 MiB metadata bound"),
            "{error:#}"
        );
        assert_eq!(*cache.0.usage.lock().unwrap(), before);
        assert!(!cache.0.directory.exists(JOURNAL));
        let dir = cache.0.directory.open_dir(&source.directory).unwrap();
        assert!(dir.exists(&source.artifacts().unwrap().sidecars[0].files[0]));
        assert!(!dir.exists(REPLACEMENT_MANIFEST));
        drop(dir);
        drop(source);
        drop(packages);
        drop(cache);
        server.abort();
    }
    #[tokio::test]
    async fn tightened_cache_quota_blocks_actual_pending_payload_resume_but_allows_cancellation() {
        let root = tempfile::tempdir().unwrap();
        let (hub, trace, server) = fixture().await;
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let plan = hub
            .plan(
                HubModel::new("owner/gguf:Q4_K_M".into(), "main".into()).unwrap(),
                cache.hub_limits(),
            )
            .await
            .unwrap();
        let stage = cache.begin_seeded(plan, &[]).unwrap();
        drop(stage);
        drop(cache);
        let (cache, packages, mut pending) = ModelCache::open(
            root.path(),
            CacheLimits {
                bytes: 1,
                files: 1,
                models: 1,
            },
        )
        .unwrap();
        assert!(packages.is_empty());
        let before = trace.lock().unwrap().clone();
        let (_control, mut pause) = tokio::sync::watch::channel(false);
        let failure = match pending.pop().unwrap().run(&hub, &mut pause, |_| {}).await {
            TransferOutcome::Failed(failure) => failure,
            _ => panic!("pending new payload must be refused under the tightened admission quota"),
        };
        assert!(failure.cause.is::<CacheQuota>(), "{:#}", failure.cause);
        assert_eq!(
            *trace.lock().unwrap(),
            before,
            "refuse before a payload HTTP request"
        );
        failure.transfer.cancel().unwrap();
        assert_eq!(*cache.0.usage.lock().unwrap(), Usage::default());
        drop(cache);
        server.abort();
    }
}
