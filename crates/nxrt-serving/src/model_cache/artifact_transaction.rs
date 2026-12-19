//! Durable replay for admitted stage swaps, final draft removals and manifest shrinks.
//! Payload stages retain their full quota; in-place cleanup has a separate bounded
//! metadata implementation and never implies physical payload deduplication.
use super::*;
pub(super) const JOURNAL: &str = ".nxrt-artifact-commit.json";
pub(super) const PREPARE: &str = ".nxrt-artifact-commit.prepare";
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Commit {
    pub(super) version: u32,
    pub(super) ids: Vec<String>,
    pub(super) removals: Vec<String>,
    pub(super) shrinks: Vec<super::artifact_shrink::ManifestShrink>,
}
pub(crate) struct ArtifactPublications {
    pub(crate) published: Vec<Arc<PublishedPackage>>,
    pub(crate) removed: Vec<String>,
}
#[derive(Debug, thiserror::Error)]
#[error(
    "GGUF cache transaction committed but cleanup/publication is pending: {0}; restart the server to finish its durable transaction before further mutation"
)]
pub(crate) struct ArtifactCommitPending(pub(super) String);

use nxrt_model_io::cached_assets::open_directory_for_durability;

impl CacheRoot {
    fn validate_artifact_transaction_durability(&self) -> anyhow::Result<()> {
        #[cfg(windows)]
        drop(open_directory_for_durability(&self.path)?);
        Ok(())
    }

    pub(super) fn sync_directory(&self, path: &Path) -> anyhow::Result<()> {
        open_directory_for_durability(path)?
            .sync_all()
            .with_context(|| {
                format!(
                    "persist cache directory transaction at '{}'; check storage permissions and directory-flush support before retrying",
                    path.display()
                )
            })
    }
    pub(super) fn sync_artifact_tree(
        &self,
        directory: &str,
        plan: &DownloadPlan,
    ) -> anyhow::Result<()> {
        let mut parents = std::collections::BTreeSet::new();
        for (name, _) in plan.files() {
            let mut parent = Path::new(name).parent();
            while let Some(path) = parent {
                if path.as_os_str().is_empty() {
                    break;
                }
                parents.insert(path.to_path_buf());
                parent = path.parent();
            }
        }
        let mut parents = parents.into_iter().collect::<Vec<_>>();
        parents.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
        for parent in parents {
            self.sync_directory(&self.path.join(directory).join(parent))?;
        }
        self.sync_directory(&self.path.join(directory))
    }
    pub(super) fn read_plan(&self, dir: &Dir) -> anyhow::Result<Arc<DownloadPlan>> {
        let metadata = dir.symlink_metadata(MANIFEST)?;
        ensure!(
            metadata.is_file() && metadata.len() <= STORED_PLAN_BYTES,
            "cached artifact manifest must be a bounded regular file; restore the original cache record"
        );
        let mut bytes = Vec::new();
        dir.open(MANIFEST)?
            .take(STORED_PLAN_BYTES + 1)
            .read_to_end(&mut bytes)?;
        Ok(Arc::new(DownloadPlan::decode(
            &bytes,
            HubLimits {
                bytes: u64::MAX,
                files: usize::MAX,
            },
        )?))
    }
    pub(super) fn commit_artifact_stages(
        &self,
        ids: &[String],
        removals: &[String],
    ) -> anyhow::Result<()> {
        ensure!(
            !self.directory.exists(JOURNAL),
            "another artifact transaction needs recovery; restart the server before mutating its cache"
        );
        ensure!(
            !ids.is_empty() || !removals.is_empty(),
            "artifact transaction model count exceeds configured limit; reduce the batch"
        );
        ensure!(
            ids.len()
                .checked_add(removals.len())
                .is_some_and(|len| len <= self.limits.models),
            "artifact transaction model count exceeds configured limit; reduce the batch"
        );
        let journal_bound = ids.iter().chain(removals).try_fold(64usize, |sum, id| {
            sum.checked_add(id.len())
                .and_then(|n| n.checked_add(4))
                .context("artifact journal size overflow; reduce the batch")
        })?;
        ensure!(
            journal_bound as u64 <= STORED_PLAN_BYTES,
            "artifact commit journal exceeds metadata limit before serialization; reduce the batch"
        );
        let mut seen = std::collections::BTreeSet::new();
        ensure!(
            ids.iter().chain(removals).all(|id| seen.insert(id)),
            "artifact transaction repeats or both publishes and removes a model id; repair the selected batch"
        );
        let mut old_credit = Usage::default();
        for id in removals {
            let old_dir = self.directory.open_dir(package_name(id))?;
            let old = self.read_plan(&old_dir)?;
            ensure!(
                old.id() == id && old.artifacts().is_some_and(|a| a.primary.is_empty()),
                "only a draft-only artifact set whose last role was removed can disappear through sidecar deletion; restore its original primary/sidecar roles"
            );
            let bytes = usize::try_from(old_dir.symlink_metadata(MANIFEST)?.len())
                .context("old artifact manifest byte count does not fit cache accounting")?;
            old_credit = old_credit.add(usage_for(&old, bytes)?)?;
        }
        for id in ids {
            let staged = self.directory.open_dir(stage_name(id))?;
            let plan = self.read_plan(&staged)?;
            ensure!(
                plan.id() == id && plan.artifacts().is_some(),
                "artifact transaction contains an invalid model id or executable package; restore the original cache records"
            );
            verify_files(&staged, &plan, false)?;
            self.sync_artifact_tree(&stage_name(id), &plan)?;
            if let Ok(old) = self.directory.open_dir(package_name(id)) {
                let old_plan = self.read_plan(&old)?;
                ensure!(
                    old_plan.artifacts().is_some() && old_plan.same_source(&plan),
                    "artifact replacement changes source identity for '{id}'; delete the existing source first"
                );
                let bytes = usize::try_from(old.symlink_metadata(MANIFEST)?.len())
                    .context("old artifact manifest byte count does not fit cache accounting")?;
                old_credit = old_credit.add(usage_for(&old_plan, bytes)?)?;
            }
        }
        let bytes = serde_json::to_vec(&Commit {
            version: 3,
            ids: ids.to_vec(),
            removals: removals.to_vec(),
            shrinks: Vec::new(),
        })?;
        ensure!(
            bytes.len() as u64 <= STORED_PLAN_BYTES,
            "artifact commit journal exceeds metadata limit; reduce the transaction size"
        );
        self.publish_commit_journal(&bytes)?;
        self.finish_artifact_commit(&Commit {
            version: 3,
            ids: ids.to_vec(),
            removals: removals.to_vec(),
            shrinks: Vec::new(),
        })
        .map_err(|e| ArtifactCommitPending(format!("{e:#}")))?;
        self.usage
            .lock()
            .map_err(|_| anyhow::anyhow!("cache accounting lock poisoned"))?
            .subtract(old_credit);
        Ok(())
    }
    pub(super) fn publish_commit_journal(&self, bytes: &[u8]) -> anyhow::Result<()> {
        self.publish_commit_journal_with_durability_check(bytes, || {
            self.validate_artifact_transaction_durability()
        })
    }
    fn publish_commit_journal_with_durability_check(
        &self,
        bytes: &[u8],
        durability_check: impl FnOnce() -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        ensure!(
            bytes.len() as u64 <= STORED_PLAN_BYTES,
            "artifact journal exceeds its independent metadata hard bound; reduce the transaction"
        );
        durability_check()?;
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        let mut file = self.directory.open_with(PREPARE, &options).context("create owned artifact journal preparation; repair cache permissions or restart to clean an interrupted preparation")?;
        file.write_all(bytes).context("write bounded artifact journal preparation; free metadata scratch space or repair cache permissions")?;
        file.sync_all()
            .context("persist artifact journal preparation before committing file cleanup")?;
        drop(file);
        self.directory
            .rename(PREPARE, &self.directory, JOURNAL)
            .context(
                "commit artifact metadata journal; repair cache permissions before retrying",
            )?;
        self.sync_directory(&self.path)
            .map_err(|error| ArtifactCommitPending(format!("{error:#}")))?;
        Ok(())
    }
    pub(super) fn recover_artifact_commit(&self) -> anyhow::Result<()> {
        self.recover_artifact_commit_with_durability_check(|| {
            self.validate_artifact_transaction_durability()
        })
    }
    fn recover_artifact_commit_with_durability_check(
        &self,
        durability_check: impl FnOnce() -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let has_prepare = self.directory.exists(PREPARE);
        let has_journal = self.directory.exists(JOURNAL);
        if !has_prepare && !has_journal {
            return Ok(());
        }
        durability_check()?;
        if has_prepare {
            let metadata = self.directory.symlink_metadata(PREPARE)?;
            ensure!(
                metadata.is_file() && metadata.len() <= STORED_PLAN_BYTES,
                "invalid artifact transaction preparation; restore a bounded regular cache journal"
            );
            self.directory.remove_file(PREPARE)?;
        }
        if !has_journal {
            return Ok(());
        }
        let metadata = self.directory.symlink_metadata(JOURNAL)?;
        ensure!(
            metadata.is_file() && metadata.len() <= STORED_PLAN_BYTES,
            "invalid artifact transaction journal; restore a bounded regular cache journal"
        );
        let mut bytes = Vec::new();
        self.directory
            .open(JOURNAL)?
            .take(STORED_PLAN_BYTES + 1)
            .read_to_end(&mut bytes)?;
        let commit: Commit = serde_json::from_slice(&bytes)
            .context("parse artifact transaction journal; restore its original contents")?;
        ensure!(
            commit.version == 3
                && (!commit.ids.is_empty()
                    || !commit.removals.is_empty()
                    || !commit.shrinks.is_empty())
                && commit
                    .ids
                    .len()
                    .checked_add(commit.removals.len())
                    .and_then(|n| n.checked_add(commit.shrinks.len()))
                    .is_some_and(|len| len <= STORED_PLAN_BYTES as usize),
            "unsupported or oversized artifact transaction journal; restore its original version-3 contents"
        );
        let mut seen = std::collections::BTreeSet::new();
        ensure!(
            commit
                .ids
                .iter()
                .chain(&commit.removals)
                .chain(commit.shrinks.iter().map(|edit| &edit.id))
                .all(|id| seen.insert(id)),
            "artifact transaction repeats a model id; restore its original journal"
        );
        self.finish_artifact_commit(&commit)
    }
    pub(super) fn finish_artifact_commit(&self, commit: &Commit) -> anyhow::Result<()> {
        for id in &commit.ids {
            let stage = stage_name(id);
            let published = package_name(id);
            let backup = format!(".nxrt-trash-swap-{:x}", Sha256::digest(id.as_bytes()));
            if self.directory.exists(&stage) {
                let dir = self.directory.open_dir(&stage)?;
                let plan = self.read_plan(&dir)?;
                ensure!(
                    plan.id() == id && plan.artifacts().is_some(),
                    "invalid GGUF staged transaction model {id:?}; restore its original artifact manifest"
                );
                verify_files(&dir, &plan, false)?;
                drop(dir);
                if self.directory.exists(&published) {
                    ensure!(
                        !self.directory.exists(&backup),
                        "both old and backup artifact directories exist for {id:?}; restore the original transaction state"
                    );
                    self.directory
                        .rename(&published, &self.directory, &backup)?;
                    self.sync_directory(&self.path)?;
                }
                self.directory.rename(&stage, &self.directory, &published)?;
                self.sync_directory(&self.path)?;
            }
            let dir = self.directory.open_dir(&published)?;
            let plan = self.read_plan(&dir)?;
            ensure!(
                plan.id() == id && plan.artifacts().is_some(),
                "artifact transaction publication identity mismatch for {id:?}; restore its original manifest"
            );
            verify_files(&dir, &plan, false)?;
            drop(dir);
            if self.directory.exists(&backup) {
                let backup_dir = self.directory.open_dir(&backup)?;
                if backup_dir.entries()?.next().is_none() {
                    drop(backup_dir);
                    self.directory.remove_dir(&backup)?;
                    continue;
                }
                let old = self.read_plan(&backup_dir)?;
                drop(backup_dir);
                ensure!(
                    old.id() == id && old.artifacts().is_some(),
                    "artifact backup identity mismatch for {id:?}; preserve files and repair transaction metadata"
                );
                self.purge(&backup, &old)?;
            }
        }
        for id in &commit.removals {
            let published = package_name(id);
            let backup = format!(".nxrt-trash-swap-{:x}", Sha256::digest(id.as_bytes()));
            if self.directory.exists(&published) {
                let old = self.read_plan(&self.directory.open_dir(&published)?)?;
                ensure!(
                    old.id() == id && old.artifacts().is_some_and(|a| a.primary.is_empty()),
                    "draft-only deletion transaction has an invalid source identity or primary; restore the original cache journal"
                );
                ensure!(
                    !self.directory.exists(&backup),
                    "both draft-only publication and deletion backup exist; restore the original transaction state"
                );
                self.directory
                    .rename(&published, &self.directory, &backup)?;
                self.sync_directory(&self.path)?;
            }
            if self.directory.exists(&backup) {
                let dir = self.directory.open_dir(&backup)?;
                if dir.entries()?.next().is_none() {
                    drop(dir);
                    self.directory.remove_dir(&backup)?;
                    continue;
                }
                let old = self.read_plan(&dir)?;
                drop(dir);
                ensure!(
                    old.id() == id && old.artifacts().is_some_and(|a| a.primary.is_empty()),
                    "draft-only deletion backup has an invalid identity or primary; preserve files and restore original transaction metadata"
                );
                self.purge(&backup, &old)?;
            }
        }
        for edit in &commit.shrinks {
            self.finish_artifact_shrink(edit)?;
        }
        self.directory.remove_file(JOURNAL)?;
        self.sync_directory(&self.path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_hub::{HubModel, gguf::fixture};

    #[test]
    fn durability_rejection_precedes_journal_publication_and_replay_mutation() {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let reject = || anyhow::bail!("unsupported cache filesystem");

        let mut checked = false;
        cache
            .0
            .recover_artifact_commit_with_durability_check(|| {
                checked = true;
                Ok(())
            })
            .unwrap();
        assert!(!checked, "clean caches do not need transaction durability");

        let error = cache
            .0
            .publish_commit_journal_with_durability_check(b"{}", reject)
            .unwrap_err()
            .to_string();
        assert!(error.contains("unsupported cache filesystem"), "{error}");
        assert!(!root.path().join(PREPARE).exists());
        assert!(!root.path().join(JOURNAL).exists());

        std::fs::write(root.path().join(PREPARE), b"prepared").unwrap();
        let error = cache
            .0
            .recover_artifact_commit_with_durability_check(reject)
            .unwrap_err()
            .to_string();
        assert!(error.contains("unsupported cache filesystem"), "{error}");
        assert_eq!(
            std::fs::read(root.path().join(PREPARE)).unwrap(),
            b"prepared"
        );
    }

    fn limits() -> CacheLimits {
        CacheLimits {
            bytes: 1024 * 1024,
            files: 100,
            models: 8,
        }
    }
    #[test]
    fn directory_durability_flushes_and_closes_handles_without_hiding_errors() {
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let original = root.path().join("directory-flush");
        std::fs::create_dir(&original).unwrap();
        std::fs::write(original.join("payload"), b"retained").unwrap();
        cache.0.sync_directory(&original).unwrap();
        // A directory flush must release its handle, including on Windows.
        let renamed = root.path().join("directory-flushed");
        std::fs::rename(&original, &renamed).unwrap();
        cache.0.sync_directory(root.path()).unwrap();
        assert_eq!(std::fs::read(renamed.join("payload")).unwrap(), b"retained");
        let error = cache.0.sync_directory(&original).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("open cache directory"), "{message}");
        assert!(message.contains("directory-flush"), "{message}");
        assert!(message.contains("metadata updates"), "{message}");
    }

    async fn plan(
        hub: &HubClient,
        cache: &ModelCache,
        id: &str,
        sidecars: Option<Vec<String>>,
    ) -> DownloadPlan {
        hub.plan(
            HubModel::new(id.into(), "main".into())
                .unwrap()
                .with_sidecars(sidecars)
                .unwrap(),
            cache.hub_limits(),
        )
        .await
        .unwrap()
    }
    #[tokio::test]
    async fn gguf_invalid_header_restart_preserves_roles_and_typed_execution_refusal() {
        let root = tempfile::tempdir().unwrap();
        let (hub, _, server) = fixture().await;
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let package = super::super::tests::complete(
            &cache,
            &hub,
            plan(&hub, &cache, "owner/gguf", None).await,
        )
        .await;
        assert_eq!(package.artifacts().unwrap().primary.len(), 2);
        // This download fixture deliberately contains magic-prefixed text,
        // not a framed GGUF header. Bare-GGUF qualification rejects its actual
        // version; a selected primary is no longer merely cache-only.
        let error = package.executable_spec().unwrap_err();
        let error = error
            .downcast_ref::<crate::model_management::ModelError>()
            .expect("malformed original GGUF is an actionable HTTP admission error");
        assert_eq!(
            error.kind,
            crate::model_management::ModelErrorKind::InvalidRequest
        );
        let rejected_header = error.message.clone();
        for detail in [
            "cannot execute cached GGUF",
            "model-Q4_K_M-00001-of-00002.gguf",
            "unsupported GGUF version 1769107501",
            "use little-endian v2 or v3",
        ] {
            assert!(rejected_header.contains(detail), "{rejected_header}");
        }
        assert_eq!(package.plan().files().count(), 3);
        drop(package);
        drop(cache);
        let (cache, packages, pending) = ModelCache::open(root.path(), limits()).unwrap();
        assert!(pending.is_empty());
        assert_eq!(packages.len(), 1);
        let restarted_error = packages[0].executable_spec().unwrap_err();
        let restarted_error = restarted_error
            .downcast_ref::<crate::model_management::ModelError>()
            .expect("restart preserves the actual malformed-header admission error");
        assert_eq!(
            restarted_error.kind,
            crate::model_management::ModelErrorKind::InvalidRequest
        );
        assert_eq!(restarted_error.message, rejected_header);
        assert_eq!(
            packages[0].artifacts().unwrap().sidecars[0].kind,
            crate::model_hub::SidecarKind::Mmproj
        );
        let encoded = packages[0].plan().encode().unwrap();
        let decoded = DownloadPlan::decode(&encoded, cache.hub_limits()).unwrap();
        assert_eq!(decoded.artifacts(), packages[0].artifacts());
        drop(packages);
        drop(cache);
        server.abort();
    }
    #[tokio::test]
    async fn gguf_pending_augmentation_restart_preserves_old_until_commit_and_does_not_redownload()
    {
        let root = tempfile::tempdir().unwrap();
        let (hub, trace, server) = fixture().await;
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let old = super::super::tests::complete(
            &cache,
            &hub,
            plan(&hub, &cache, "owner/gguf", Some(vec![])).await,
        )
        .await;
        let new = plan(&hub, &cache, "owner/gguf", None)
            .await
            .augment(old.plan(), cache.hub_limits())
            .unwrap();
        let stage = cache.begin_seeded(new, &[Arc::clone(&old)]).unwrap();
        assert!(cache.0.directory.exists(package_name(old.id())));
        drop(stage);
        drop(old);
        drop(cache);
        let (cache, packages, mut pending) = ModelCache::open(root.path(), limits()).unwrap();
        assert!(packages.is_empty());
        assert_eq!(pending.len(), 1);
        let before = trace.lock().unwrap().len();
        let (_control, mut pause) = tokio::sync::watch::channel(false);
        let complete = match pending.pop().unwrap().run(&hub, &mut pause, |_| {}).await {
            TransferOutcome::Complete(complete) => complete,
            TransferOutcome::Failed(failure) => panic!("resume failed: {:#}", failure.cause),
            TransferOutcome::Paused(_) => panic!(
                "resume paused unexpectedly; keep its live false watch sender until completion"
            ),
        };
        let new = complete.publish().unwrap();
        assert_eq!(new.artifacts().unwrap().sidecars.len(), 1);
        assert!(
            !trace.lock().unwrap()[before..]
                .iter()
                .any(|p| p.contains("model-Q4"))
        );
        drop(new);
        drop(cache);
        server.abort();
    }
    #[tokio::test]
    async fn gguf_durable_multi_replace_recovers_between_old_and_new_directory_renames() {
        let root = tempfile::tempdir().unwrap();
        let (hub, _, server) = fixture().await;
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let mut old = Vec::new();
        for id in ["owner/gguf:Q4_K_M", "owner/gguf:Q8_0"] {
            old.push(
                super::super::tests::complete(&cache, &hub, plan(&hub, &cache, id, None).await)
                    .await,
            );
        }
        let removed = old[0].artifacts().unwrap().sidecars[0]
            .files
            .iter()
            .cloned()
            .collect();
        let mut stages = Vec::new();
        for source in &old {
            stages.push(
                cache
                    .begin_seeded(
                        source
                            .plan()
                            .as_ref()
                            .clone()
                            .remove_sidecar_files(&removed, cache.hub_limits())
                            .unwrap()
                            .unwrap(),
                        &old,
                    )
                    .unwrap(),
            );
        }
        let ids = old.iter().map(|p| p.id().to_owned()).collect::<Vec<_>>();
        let bytes = serde_json::to_vec(&Commit {
            version: 3,
            ids: ids.clone(),
            removals: Vec::new(),
            shrinks: Vec::new(),
        })
        .unwrap();
        let mut file = cache.0.directory.create(JOURNAL).unwrap();
        file.write_all(&bytes).unwrap();
        file.sync_all().unwrap();
        drop(file);
        let backup = format!(".nxrt-trash-swap-{:x}", Sha256::digest(ids[0].as_bytes()));
        cache
            .0
            .directory
            .rename(package_name(&ids[0]), &cache.0.directory, &backup)
            .unwrap();
        drop(stages);
        drop(old);
        drop(cache);
        let (cache, packages, pending) = ModelCache::open(root.path(), limits()).unwrap();
        assert!(pending.is_empty());
        assert_eq!(packages.len(), 2);
        assert!(
            packages
                .iter()
                .all(|p| p.artifacts().unwrap().sidecars.is_empty())
        );
        assert!(!cache.0.directory.exists(JOURNAL));
        assert!(!cache.0.directory.exists(backup));
        drop(packages);
        drop(cache);
        server.abort();
    }
    #[tokio::test]
    async fn gguf_augmentation_capacity_denial_preserves_committed_artifacts() {
        let root = tempfile::tempdir().unwrap();
        let (hub, _, server) = fixture().await;
        let (cache, _, _) = ModelCache::open(
            root.path(),
            CacheLimits {
                models: 1,
                ..limits()
            },
        )
        .unwrap();
        let old = super::super::tests::complete(
            &cache,
            &hub,
            plan(&hub, &cache, "owner/gguf", Some(vec![])).await,
        )
        .await;
        let new = plan(&hub, &cache, "owner/gguf", None)
            .await
            .augment(old.plan(), cache.hub_limits())
            .unwrap();
        assert!(
            cache
                .begin_seeded(new, &[Arc::clone(&old)])
                .err()
                .unwrap()
                .is::<CacheQuota>()
        );
        assert!(cache.published(old.id()).unwrap().is_some());
        assert!(!cache.0.directory.exists(stage_name(old.id())));
        drop(old);
        drop(cache);
        server.abort();
    }
    #[tokio::test]
    async fn gguf_invalid_roles_and_missing_shards_reject_without_publication() {
        let root = tempfile::tempdir().unwrap();
        let (hub, _, server) = fixture().await;
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let plan = plan(&hub, &cache, "owner/gguf", None).await;
        let bytes = plan.encode().unwrap();
        let mut value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        value["purpose"]["artifacts"]["primary"] = serde_json::json!(["missing.gguf"]);
        assert!(
            DownloadPlan::decode(&serde_json::to_vec(&value).unwrap(), cache.hub_limits())
                .err()
                .unwrap()
                .to_string()
                .contains("roles")
        );
        for tamper in 0..3 {
            let mut value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            let primary = value["purpose"]["artifacts"]["primary"][0].clone();
            let sidecar = value["purpose"]["artifacts"]["sidecars"][0]["files"][0].clone();
            match tamper {
                0 => value["purpose"]["artifacts"]["primary"]
                    .as_array_mut()
                    .unwrap()
                    .push(primary.clone()),
                1 => value["purpose"]["artifacts"]["sidecars"][0]["files"]
                    .as_array_mut()
                    .unwrap()
                    .push(primary.clone()),
                _ => value["purpose"]["artifacts"]["sidecars"]
                    .as_array_mut()
                    .unwrap()
                    .push(serde_json::json!({"kind":"mtp","files":[sidecar]})),
            }
            let error =
                DownloadPlan::decode(&serde_json::to_vec(&value).unwrap(), cache.hub_limits())
                    .err()
                    .unwrap();
            assert!(
                format!("{error:#}").contains("roles repeat or overlap"),
                "tamper {tamper}: {error:#}"
            );
        }
        let stage = cache.begin_seeded(plan, &[]).unwrap();
        let result = CompletedTransfer { stage: stage.stage }.publish();
        assert!(result.is_err());
        assert!(!cache.0.directory.exists(package_name("owner/gguf")));
        drop(result);
        drop(cache);
        server.abort();
    }
    #[tokio::test]
    async fn gguf_shared_sidecar_active_owner_rejects_then_retries_without_touching_primary() {
        let root = tempfile::tempdir().unwrap();
        let (hub, _, server) = fixture().await;
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let old = super::super::tests::complete(
            &cache,
            &hub,
            plan(&hub, &cache, "owner/gguf", None).await,
        )
        .await;
        let registry = crate::registry::ModelRegistry::from_sources(
            &[],
            vec![Arc::clone(&old)],
            crate::ServerConfig::default(),
        )
        .unwrap();
        let error = registry
            .remove_sidecar(
                cache.clone(),
                old.id().into(),
                crate::model_hub::SidecarKind::Mmproj,
            )
            .await
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("active cache owners"),
            "{error:#}"
        );
        assert_eq!(
            cache
                .published(old.id())
                .unwrap()
                .unwrap()
                .artifacts()
                .unwrap()
                .sidecars
                .len(),
            1
        );
        drop(old);
        registry
            .remove_sidecar(
                cache.clone(),
                "owner/gguf".into(),
                crate::model_hub::SidecarKind::Mmproj,
            )
            .await
            .unwrap();
        let package = cache.published("owner/gguf").unwrap().unwrap();
        assert!(package.artifacts().unwrap().sidecars.is_empty());
        assert_eq!(package.artifacts().unwrap().primary.len(), 2);
        assert!(
            !package
                .plan()
                .covers_request(&HubModel::new("owner/gguf".into(), "main".into()).unwrap()),
            "deleting a present sidecar invalidates its resolved coverage so a later POST can fetch it again"
        );
        assert!(
            package.plan().covers_request(
                &HubModel::new("owner/gguf".into(), "main".into())
                    .unwrap()
                    .with_sidecars(Some(vec![]))
                    .unwrap()
            )
        );
        drop(package);
        drop(registry);
        drop(cache);
        server.abort();
    }
    #[tokio::test]
    async fn gguf_last_draft_deletion_journal_recovers_after_unpublish_and_leaves_no_catalog_entry()
    {
        let root = tempfile::tempdir().unwrap();
        let (hub, _, server) = fixture().await;
        let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
        let old = super::super::tests::complete(
            &cache,
            &hub,
            plan(&hub, &cache, "owner/draft:Q8_0", Some(vec!["mtp".into()])).await,
        )
        .await;
        assert!(old.artifacts().unwrap().primary.is_empty());
        let primary = super::super::tests::complete(
            &cache,
            &hub,
            plan(&hub, &cache, "owner/gguf:Q4_K_M", None).await,
        )
        .await;
        let removed = primary.artifacts().unwrap().sidecars[0]
            .files
            .iter()
            .cloned()
            .collect();
        let replacement = primary
            .plan()
            .as_ref()
            .clone()
            .remove_sidecar_files(&removed, cache.hub_limits())
            .unwrap()
            .unwrap();
        let stage = cache
            .begin_seeded(replacement, &[Arc::clone(&primary)])
            .unwrap();
        let primary_id = primary.id().to_owned();
        let changed = old
            .plan()
            .as_ref()
            .clone()
            .remove_sidecar_files(
                &old.artifacts().unwrap().sidecars[0]
                    .files
                    .iter()
                    .cloned()
                    .collect(),
                cache.hub_limits(),
            )
            .unwrap();
        assert!(
            changed.is_none(),
            "deleting the final draft is a typed removal, not an empty ready artifact plan"
        );
        let id = old.id().to_owned();
        let journal = serde_json::to_vec(&Commit {
            version: 3,
            ids: vec![primary_id.clone()],
            removals: vec![id.clone()],
            shrinks: Vec::new(),
        })
        .unwrap();
        let mut file = cache.0.directory.create(JOURNAL).unwrap();
        file.write_all(&journal).unwrap();
        file.sync_all().unwrap();
        drop(file);
        let backup = format!(".nxrt-trash-swap-{:x}", Sha256::digest(id.as_bytes()));
        cache
            .0
            .directory
            .rename(package_name(&id), &cache.0.directory, &backup)
            .unwrap();
        drop(old);
        drop(primary);
        drop(stage);
        drop(cache);
        let (cache, packages, pending) = ModelCache::open(
            root.path(),
            CacheLimits {
                files: 3,
                models: 1,
                ..limits()
            },
        )
        .unwrap();
        assert!(pending.is_empty());
        assert_eq!(packages.len(), 1);
        assert_eq!(packages[0].id(), primary_id);
        assert!(packages[0].artifacts().unwrap().sidecars.is_empty());
        assert_eq!(packages[0].artifacts().unwrap().primary.len(), 2);
        assert!(cache.published(&id).unwrap().is_none());
        assert!(!cache.0.directory.exists(JOURNAL));
        assert!(!cache.0.directory.exists(&backup));
        drop(packages);
        drop(cache);
        server.abort();
    }
}
