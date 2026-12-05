//! Selective installation follows the authored package index, not weight names.
use super::*;
use onnx_model_package::{Component, ComponentReference, Manifest};
use serde::de::DeserializeOwned;
use std::path::Component as PathComponent;

fn index_path(manifest: &Manifest, reference: &str) -> anyhow::Result<String> {
    let path = manifest.portable_reference(reference)?;
    let value = path
        .components()
        .map(|part| match part {
            PathComponent::Normal(value) => {
                value.to_str().context("package index path must be UTF-8")
            }
            _ => {
                anyhow::bail!("package index path {reference:?} is not a normalized relative path")
            }
        })
        .collect::<anyhow::Result<Vec<_>>>()?
        .join("/");
    ensure!(
        value.is_empty() || valid_file(&value),
        "package index reference {reference:?} is not a portable cache path; publish regular package-relative artifacts"
    );
    Ok(value)
}

fn admit_planning_index(
    file: &RepositoryFile,
    count: usize,
    bytes: &mut u64,
    limits: HubLimits,
) -> anyhow::Result<()> {
    let size = file
        .size
        .with_context(|| format!("package index {:?} omits its file size", file.rfilename))?;
    let total = bytes
        .checked_add(size)
        .context("package index planning byte total overflows; reduce the package indexes")?;
    ensure!(
        count <= limits.files && total <= limits.bytes,
        "required package indexes exceed configured transfer limits before fetching {:?}: {count} files/{total} bytes, limits {}/{}; reduce the indexes or raise the model-cache download limits",
        file.rfilename,
        limits.files,
        limits.bytes
    );
    *bytes = total;
    Ok(())
}

// An unclassified oversized manifest is different from a failed integrity or
// network operation. Default legacy planning may retain it without pruning.
enum IndexProbe {
    Bytes(Vec<u8>),
    Oversized,
}
impl IndexProbe {
    fn bounded(self, file: &RepositoryFile) -> anyhow::Result<Vec<u8>> {
        match self {
            Self::Bytes(bytes) => Ok(bytes),
            Self::Oversized => anyhow::bail!(
                "package index {:?} exceeds the {}-byte JSON limit; reduce the index",
                file.rfilename,
                onnx_model_package::MAX_JSON_BYTES
            ),
        }
    }
}

pub(super) struct PreparedPackageManifest {
    bytes: Vec<u8>,
    admitted_bytes: u64,
    pub(super) declared: bool,
}

impl HubClient {
    async fn read_package_index<T: DeserializeOwned>(
        &self,
        model: &HubModel,
        commit: &str,
        file: &RepositoryFile,
    ) -> anyhow::Result<T> {
        let bytes = self
            .read_package_index_bytes(model, commit, file)
            .await?
            .bounded(file)?;
        serde_json::from_slice(&bytes).with_context(|| {
            format!(
                "parse package index {:?} for model {}; repair the JSON document",
                file.rfilename,
                model.id()
            )
        })
    }

    async fn read_package_index_bytes(
        &self,
        model: &HubModel,
        commit: &str,
        file: &RepositoryFile,
    ) -> anyhow::Result<IndexProbe> {
        let size = file
            .size
            .with_context(|| format!("package index {:?} omits its file size", file.rfilename))?;
        let sha256 = admit_lfs(&file.rfilename, size, file.lfs.as_ref())?;
        if size > onnx_model_package::MAX_JSON_BYTES {
            return Ok(IndexProbe::Oversized);
        }
        let mut response = self
            .client
            .get(self.immutable_file_url(model, commit, &file.rfilename))
            .send()
            .await
            .with_context(|| {
                format!(
                    "fetch package index {:?} for {} at immutable commit {commit}",
                    file.rfilename,
                    model.id()
                )
            })?
            .error_for_status()
            .with_context(|| {
                format!(
                    "Hub refused package index {:?}; restore its declared file",
                    file.rfilename
                )
            })?;
        let mut bytes = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .context("read immutable package index")?
        {
            if chunk.len() as u64
                > onnx_model_package::MAX_JSON_BYTES.saturating_sub(bytes.len() as u64)
            {
                return Ok(IndexProbe::Oversized);
            }
            ensure!(
                chunk.len() as u64 <= size.saturating_sub(bytes.len() as u64),
                "package index {:?} exceeds its declared {size}-byte size; repair Hub metadata",
                file.rfilename
            );
            bytes.extend_from_slice(&chunk);
        }
        ensure!(
            bytes.len() as u64 == size,
            "package index {:?} ended before its declared {size}-byte size; retry or repair the repository",
            file.rfilename
        );
        if let Some(expected) = sha256 {
            ensure!(
                format!("{:x}", Sha256::digest(&bytes)) == expected,
                "package index {:?} failed its LFS SHA-256 check; restore the immutable repository file",
                file.rfilename
            );
        }
        Ok(IndexProbe::Bytes(bytes))
    }

    /// Bounded, integrity-checked classification bytes are consumed by package
    /// selection too, so a recognized manifest is fetched/admitted only once.
    pub(super) async fn probe_package_manifest(
        &self,
        model: &HubModel,
        info: &RepositoryInfo,
        limits: HubLimits,
    ) -> anyhow::Result<Option<PreparedPackageManifest>> {
        let Some(file) = info
            .siblings
            .iter()
            .find(|file| file.rfilename == "manifest.json")
        else {
            return Ok(None);
        };
        validate_commit(&info.sha, model.id())?;
        let mut names = BTreeSet::new();
        for file in &info.siblings {
            ensure!(
                valid_file(&file.rfilename) && names.insert(&file.rfilename),
                "Hub file {:?} has an unsafe or duplicate path; repair repository metadata",
                file.rfilename
            );
        }
        let mut admitted_bytes = 0;
        admit_planning_index(file, 1, &mut admitted_bytes, limits)?;
        let bytes=self.read_package_index_bytes(model,&info.sha,file).await?.bounded(file).context("classify repository manifest before deciding executable package versus cache-only GGUF; publish a bounded explicit nxrt manifest or remove unrelated oversized manifest metadata")?;
        // Canonical recognition returns false for both malformed JSON and a
        // valid unrelated application document. Purpose classification must
        // retain the syntax error instead of treating it as artifact authority.
        serde_json::from_slice::<serde_json::Value>(&bytes).with_context(||format!("parse package index {:?} for model {}; invalid JSON cannot classify executable package versus cache-only GGUF purpose; repair the JSON document before retrying",file.rfilename,model.id()))?;
        let declared = onnx_model_package::is_model_package_manifest(&bytes);
        Ok(Some(PreparedPackageManifest {
            bytes,
            admitted_bytes,
            declared,
        }))
    }

    pub(super) async fn select_package_files(
        &self,
        model: &HubModel,
        info: &mut RepositoryInfo,
        limits: HubLimits,
        prepared: Option<PreparedPackageManifest>,
    ) -> anyhow::Result<()> {
        // Default downloads preserve all declared runtime candidates; only an
        // explicit variant resolves a name. Unindexed repositories retain the
        // complete legacy plan.
        if model.variant().is_none()
            && !info
                .siblings
                .iter()
                .any(|file| file.rfilename == "manifest.json")
        {
            return Ok(());
        }
        validate_commit(&info.sha, model.id())?;
        let mut names = BTreeSet::new();
        for file in &info.siblings {
            ensure!(
                valid_file(&file.rfilename) && names.insert(file.rfilename.as_str()),
                "Hub file {:?} has an unsafe, reserved or duplicate relative path; publish regular files beneath the package root",
                file.rfilename
            );
        }
        let file = info.siblings.iter().find(|file| file.rfilename == "manifest.json")
            .with_context(|| format!("model {} requires a model-package manifest.json for its explicit variant; publish the executable graph and variant index", model.id()))?;
        let (probe, mut planning_bytes, recognized) = match prepared {
            Some(prepared) => (
                IndexProbe::Bytes(prepared.bytes),
                prepared.admitted_bytes,
                Some(prepared.declared),
            ),
            None => {
                let mut bytes = 0;
                admit_planning_index(file, 1, &mut bytes, limits)?;
                (
                    self.read_package_index_bytes(model, &info.sha, file)
                        .await?,
                    bytes,
                    None,
                )
            }
        };
        if model.variant().is_none() && matches!(&probe, IndexProbe::Oversized) {
            // Do not classify/prune an index beyond the bounded probe. Its full
            // transfer still obeys the ordinary file quota, length and hash checks.
            return Ok(());
        }
        let bytes = probe.bounded(file)?;
        if model.variant().is_none()
            && !recognized.unwrap_or_else(|| onnx_model_package::is_model_package_manifest(&bytes))
        {
            // Share local loading's canonical content recognition. A flat ONNX
            // repository may carry an unrelated application manifest.
            return Ok(());
        }
        let manifest: Manifest = serde_json::from_slice(&bytes).with_context(|| {
            format!(
                "parse package index {:?} for model {}; repair the JSON document",
                file.rfilename,
                model.id()
            )
        })?;
        let mut indexes = BTreeSet::from([String::from("manifest.json")]);
        let mut roots = BTreeSet::from([String::from("shared_assets")]);
        // A download has no runtime provider/precision/workflow selection context.
        // Preserve every declared default candidate instead of resolving a name
        // that could disagree with the later engine's actual selection.
        let components = if model.variant().is_some() {
            vec![manifest.model_component_name()?.to_owned()]
        } else {
            manifest.validate_index()?;
            manifest.components.keys().cloned().collect()
        };
        for component_name in components {
            let component = match &manifest.components[&component_name] {
                ComponentReference::Inline(component) => component.as_ref().clone(),
                ComponentReference::External(reference) => {
                    let path = index_path(&manifest, reference)?;
                    let path = if names.contains(path.as_str()) {
                        path
                    } else if path.is_empty() {
                        "component.json".into()
                    } else {
                        format!("{path}/component.json")
                    };
                    let file = info.siblings.iter().find(|file| file.rfilename == path)
                        .with_context(|| format!("component {component_name:?} references missing package index {path:?}; publish its component.json"))?;
                    if !indexes.contains(&path) {
                        admit_planning_index(file, indexes.len() + 1, &mut planning_bytes, limits)?;
                    }
                    indexes.insert(path);
                    self.read_package_index::<Component>(model, &info.sha, file)
                        .await?
                }
            };
            component.validate_index(&component_name)?;
            let variants = if model.variant().is_some() {
                vec![component.select_variant(&model.package_selection())?.1]
            } else {
                component.variants.values().collect()
            };
            for variant in variants {
                let directory = index_path(&manifest, &variant.variant_directory)?;
                if model.variant().is_some() {
                    ensure!(
                        directory.is_empty()
                            || info
                                .siblings
                                .iter()
                                .any(|file| file.rfilename.starts_with(&format!("{directory}/"))),
                        "selected variant {:?} directory {:?} contains no repository artifacts; publish its executable package files",
                        model.variant(),
                        variant.variant_directory
                    );
                }
                roots.insert(directory);
            }
        }
        // All authored shared roots are retained under either selection policy.
        for key in manifest.shared_assets.keys() {
            let reference = if key.starts_with("sha256:") {
                key.clone()
            } else {
                format!("sha256:{key}")
            };
            roots.insert(index_path(&manifest, &reference)?);
        }
        info.siblings.retain(|file| {
            indexes.contains(&file.rfilename)
                || roots.contains("")
                || roots.contains(&file.rfilename)
                || file
                    .rfilename
                    .match_indices('/')
                    .any(|(offset, _)| roots.contains(&file.rfilename[..offset]))
        });
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    pub(crate) async fn variant_hub(
        fixture_name: &str,
        external: bool,
        shared: bool,
        fault: Option<&str>,
    ) -> (
        HubClient,
        Arc<Mutex<Vec<String>>>,
        tokio::task::JoinHandle<()>,
    ) {
        package_hub(fixture_name, external, shared, fault, false).await
    }

    async fn package_hub(
        fixture_name: &str,
        external: bool,
        shared: bool,
        fault: Option<&str>,
        default_selection: bool,
    ) -> (
        HubClient,
        Arc<Mutex<Vec<String>>>,
        tokio::task::JoinHandle<()>,
    ) {
        use axum::{Router, extract::Request, response::IntoResponse, routing::get};
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .join(fixture_name);
        let mut files = BTreeMap::new();
        for variant in ["large", "small"] {
            for name in [
                "model.onnx.textproto",
                "inference_metadata.yaml",
                "tokenizer.json",
            ] {
                files.insert(
                    format!("{variant}/{name}"),
                    std::fs::read(fixture.join(name)).unwrap(),
                );
            }
        }
        if (default_selection || fault == Some("distinct_named_roots"))
            && fixture_name == "tiny-native-engine"
        {
            // The declared GPU candidate has a different ONNX result (token 0).
            // CPU execution must still select the CPU graph producing token 1,
            // regardless of author order; no GPU execution is claimed here.
            let path = "large/model.onnx.textproto";
            let graph = std::str::from_utf8(&files[path]).unwrap();
            let original = r#"raw_data: "\000\000\000\000\000\000\200?""#;
            let changed = r#"raw_data: "\000\000\200?\000\000\000\000""#;
            assert_eq!(graph.matches(original).count(), 1);
            files.insert(path.into(), graph.replace(original, changed).into_bytes());
        }
        let tokenizer_reference = if shared {
            format!("sha256:{}", "b".repeat(64))
        } else {
            ".".into()
        };
        if shared {
            let tokenizer = files.remove("small/tokenizer.json").unwrap();
            files.remove("large/tokenizer.json");
            let root = format!("shared_assets/sha256-{}", "b".repeat(64));
            files.insert(format!("{root}/tokenizer.json"), tokenizer);
            for variant in ["large", "small"] {
                let file = format!("{variant}/inference_metadata.yaml");
                let mut metadata: serde_json::Value =
                    serde_yaml::from_slice(&files[&file]).unwrap();
                if let Some(artifacts) = metadata
                    .get_mut("package")
                    .and_then(|package| package.get_mut("tokenizer"))
                    .and_then(|tokenizer| tokenizer.get_mut("artifacts"))
                    .and_then(serde_json::Value::as_array_mut)
                {
                    assert_eq!(artifacts.len(), 1);
                    artifacts[0]["location"] =
                        serde_json::json!(format!("{tokenizer_reference}/tokenizer.json"));
                    files.insert(file, serde_yaml::to_string(&metadata).unwrap().into_bytes());
                }
            }
            files.insert(
                format!("{root}/tokenizer_config.json"),
                br#"{"chat_template":"{{ messages[0].content }}"}"#.to_vec(),
            );
        }
        let entry = |directory: &str| {
            serde_json::json!({"variant_directory":directory,"executor_info":{"nxrt":{
                "model_file":"model.onnx.textproto","inference_metadata":"inference_metadata.yaml","tokenizer":tokenizer_reference
            }}})
        };
        let mut component = serde_json::json!({"component_name":"model","variants":{"large":entry("large"),"other":entry("small"),"small":entry("small")}});
        if default_selection {
            let cpu_first = fault == Some("cpu_first");
            for (key, cpu) in [("large", cpu_first), ("other", !cpu_first)] {
                component["variants"][key] = entry(if cpu { "small" } else { "large" });
                component["variants"][key]["ep"] = serde_json::json!(if cpu {
                    "CPUExecutionProvider"
                } else {
                    "CUDAExecutionProvider"
                });
                component["variants"][key]["additional_metadata"]["precision"] =
                    serde_json::json!(if cpu { "fp32" } else { "fp16" });
            }
            component["variants"]["small"]["ep"] = serde_json::json!("CPUExecutionProvider");
        }
        // Deliberately make the first authored name lexically last. Selection
        // must follow the serialized index order, never a name/size heuristic.
        let encode_index = |value: &serde_json::Value| {
            let text = serde_json::to_string(value).unwrap();
            if default_selection {
                text.replace("\"large\":{", "\"z_authored_first\":{")
                    .replace("\"other\":{", "\"a_authored_second\":{")
                    .into_bytes()
            } else {
                text.into_bytes()
            }
        };
        let reference = if external {
            files.insert("components/component.json".into(), encode_index(&component));
            serde_json::json!("components")
        } else {
            component
        };
        let mut manifest =
            serde_json::json!({"schema_version":"1.0","components":{"model":reference}});
        if default_selection && matches!(fault, None | Some("cpu_first")) {
            // AUX is a Windows device name, including as a directory component.
            // Keep the actual download/restart fixture portable across hosts.
            let auxiliary = serde_json::json!({"component_name":"auxiliary","variants":{
                "gpu":{"variant_directory":"auxiliary/gpu","ep":"CUDAExecutionProvider"},
                "cpu":{"variant_directory":"auxiliary/cpu","ep":"CPUExecutionProvider"}
            }});
            files.insert(
                "auxiliary/component.json".into(),
                serde_json::to_vec(&auxiliary).unwrap(),
            );
            files.insert(
                "auxiliary/gpu/declared.bin".into(),
                b"declared GPU component payload".to_vec(),
            );
            files.insert(
                "auxiliary/cpu/declared.bin".into(),
                b"declared CPU component payload".to_vec(),
            );
            files.insert(
                "unrelated/provenance.txt".into(),
                b"not an executable component root".to_vec(),
            );
            manifest["components"]["auxiliary"] = serde_json::json!("auxiliary/component.json");
        }
        match fault {
            Some("version") => manifest["schema_version"] = serde_json::json!("2.0"),
            Some("directory") => {
                manifest["components"]["model"]["variants"]["small"]["variant_directory"] =
                    serde_json::json!("../outside");
                if default_selection {
                    manifest["components"]["model"]["variants"]["large"]["variant_directory"] =
                        serde_json::json!("../outside");
                }
            }
            Some("empty_variants") => {
                manifest["components"]["model"]["variants"] = serde_json::json!({});
            }
            Some("component") => {
                manifest["components"]["model"]["component_name"] = serde_json::json!("other")
            }
            Some("component_path") => {
                manifest["components"]["model"] = serde_json::json!("../component")
            }
            Some("shared_path") => {
                manifest["shared_assets"] = serde_json::json!({"b".repeat(64):"../outside"})
            }
            _ => {}
        }
        files.insert("manifest.json".into(), encode_index(&manifest));
        if fault == Some("json") {
            files.insert("manifest.json".into(), b"{".to_vec());
        }
        let flat = matches!(
            fault,
            Some(
                "unrelated_manifest"
                    | "unrelated_invalid_json"
                    | "oversized_manifest"
                    | "oversized_untrusted"
            )
        );
        if flat {
            files = files
                .into_iter()
                .filter_map(|(name, bytes)| {
                    name.strip_prefix("small/")
                        .map(|name| (name.to_owned(), bytes))
                })
                .collect();
            files.insert(
                "manifest.json".into(),
                if fault == Some("unrelated_invalid_json") {
                    b"{".to_vec()
                } else {
                    br#"{"application":"unrelated"}"#.to_vec()
                },
            );
            if matches!(fault, Some("oversized_manifest" | "oversized_untrusted")) {
                let value = serde_json::json!({"application":"x".repeat(onnx_model_package::MAX_JSON_BYTES as usize)});
                files.insert("manifest.json".into(), serde_json::to_vec(&value).unwrap());
            }
            files.insert(
                "README.md".into(),
                b"ordinary repository documentation".to_vec(),
            );
        }
        if matches!(
            fault,
            Some("classification_unrelated" | "classification_invalid")
        ) {
            files = BTreeMap::from([
                (
                    "manifest.json".into(),
                    if fault == Some("classification_invalid") {
                        b"{".to_vec()
                    } else {
                        br#"{"application":"unrelated"}"#.to_vec()
                    },
                ),
                (
                    "model-Q4_K_M.gguf".into(),
                    b"opaque cache-only GGUF artifact".to_vec(),
                ),
            ]);
        }
        let mut siblings = files
            .iter()
            .map(|(name, bytes)| {
                serde_json::json!({"rfilename":name,"size":bytes.len(),"lfs":{
                    "size":bytes.len(),"sha256":format!("{:x}",Sha256::digest(bytes))
                }})
            })
            .collect::<Vec<_>>();
        // Repository size exceeds the selected transfer quota. No body is
        // available for this unselected weight, so any accidental fetch fails.
        if !flat {
            siblings.push(
                serde_json::json!({"rfilename":if (default_selection && fault != Some("declared_huge")) || fault==Some("distinct_named_roots") { "unrelated/unselected.gguf" } else { "large/unselected.gguf" },"size":1_000_000_000_u64}),
            );
        }
        let index = siblings
            .iter_mut()
            .find(|file| file["rfilename"] == "manifest.json")
            .unwrap();
        if fault == Some("oversized_untrusted") {
            index["size"] = serde_json::json!(onnx_model_package::MAX_JSON_BYTES);
            index["lfs"]["size"] = serde_json::json!(onnx_model_package::MAX_JSON_BYTES);
        }
        match fault {
            Some("short") | Some("long") | Some("oversize") => {
                let original = index["size"].as_u64().unwrap();
                let size = match fault {
                    Some("short") => original + 1,
                    Some("long") => original - 1,
                    _ => onnx_model_package::MAX_JSON_BYTES + 1,
                };
                index["size"] = serde_json::json!(size);
                index["lfs"]["size"] = serde_json::json!(size);
            }
            Some("hash") => index["lfs"]["sha256"] = serde_json::json!("0".repeat(64)),
            Some("lfs") => index["lfs"]["sha256"] = serde_json::json!("bad"),
            _ => {}
        }
        if fault == Some("payload_hash") {
            let payload = siblings
                .iter_mut()
                .find(|file| file["rfilename"] == "small/model.onnx.textproto")
                .unwrap();
            payload["lfs"]["sha256"] = serde_json::json!("0".repeat(64));
        }
        if fault == Some("unsafe_sibling") {
            siblings.push(serde_json::json!({"rfilename":"../unsafe","size":1}));
        }
        let info =
            serde_json::to_vec(&serde_json::json!({"sha":"a".repeat(40),"siblings":siblings}))
                .unwrap();
        let trace = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&trace);
        let router = Router::new().fallback(get(move |request: Request| {
            let trace = Arc::clone(&captured);
            let files = files.clone();
            let info = info.clone();
            async move {
                let path = request.uri().path().to_owned();
                trace.lock().unwrap().push(path.clone());
                if path == "/api/models/owner/package/revision/main" {
                    return info.into_response();
                }
                let prefix = format!("/owner/package/resolve/{}/", "a".repeat(40));
                match path.strip_prefix(&prefix).and_then(|name| files.get(name)) {
                    Some(bytes) => bytes.clone().into_response(),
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
            trace,
            task,
        )
    }

    async fn unpruned_control(
        client: &HubClient,
    ) -> (
        tempfile::TempDir,
        crate::model_cache::ModelCache,
        crate::model_cache::PendingTransfer,
    ) {
        let bytes = client
            .client
            .get(
                client
                    .endpoint
                    .join("api/models/owner/package/revision/main")
                    .unwrap(),
            )
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let mut info: RepositoryInfo = serde_json::from_slice(&bytes).unwrap();
        // The unservable sentinel has no payload; retain every actual repository
        // file, including an unrelated file removed by the candidate's pruning.
        info.siblings
            .retain(|file| file.rfilename != "unrelated/unselected.gguf");
        let plan = DownloadPlan::from_info(
            HubModel::new("owner/package".into(), "main".into()).unwrap(),
            info,
            HubLimits {
                bytes: 1024 * 1024,
                files: 32,
            },
        )
        .unwrap();
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = crate::model_cache::ModelCache::open(
            root.path(),
            crate::model_cache::CacheLimits {
                bytes: 2 * 1024 * 1024,
                files: 64,
                models: 2,
            },
        )
        .unwrap();
        let mut transfer = cache.begin_seeded(plan, &[]).unwrap();
        let (_control, mut pause) = tokio::sync::watch::channel(false);
        assert_eq!(
            client
                .download(&mut transfer, &mut pause, |_| {})
                .await
                .unwrap(),
            DownloadStatus::Complete
        );
        assert!(transfer.path().join("unrelated/provenance.txt").is_file());
        (root, cache, transfer)
    }

    #[tokio::test]
    async fn selected_package_plan_downloads_only_the_authored_variant_and_keeps_its_identity() {
        package_lifecycle(false).await;
    }
    #[tokio::test]
    async fn default_package_plan_preserves_runtime_candidates_and_resume_identity() {
        package_lifecycle(true).await;
    }
    async fn package_lifecycle(default_selection: bool) {
        let id = if default_selection {
            "owner/package"
        } else {
            "owner/package:small"
        };
        let variant = if default_selection {
            None
        } else {
            Some("small")
        };
        for cpu_first in [false, true]
            .into_iter()
            .take(usize::from(default_selection) + 1)
        {
            for (external, shared) in [(false, false), (false, true), (true, false), (true, true)] {
                let (client, trace, task) = package_hub(
                    "tiny-native-engine",
                    external,
                    shared,
                    if cpu_first { Some("cpu_first") } else { None },
                    default_selection,
                )
                .await;
                let model = HubModel::new(id.into(), "main".into()).unwrap();
                assert_eq!(model.repository(), "owner/package");
                let limits = HubLimits {
                    bytes: 64 * 1024,
                    files: 16,
                };
                let plan = client.plan(model, limits).await.unwrap();
                assert_eq!(plan.id(), id);
                assert_eq!(plan.commit(), "a".repeat(40));
                assert_eq!(
                    plan.file_count(),
                    if default_selection {
                        10 + usize::from(external)
                    } else {
                        4 + usize::from(external) + usize::from(shared)
                    }
                );
                assert!(plan.files().all(|(name, _)| name == "manifest.json"
                    || name.starts_with("small/")
                    || (default_selection
                        && (name.starts_with("large/") || name.starts_with("auxiliary/")))
                    || name.starts_with("components/")
                    || name.starts_with("shared_assets/")));
                let plan = DownloadPlan::decode(&plan.encode().unwrap(), limits).unwrap();
                assert_eq!(plan.model().variant(), variant);
                let root = tempfile::tempdir().unwrap();
                let (mut cache, _, _) = crate::model_cache::ModelCache::open(
                    root.path(),
                    crate::model_cache::CacheLimits {
                        bytes: 1024 * 1024,
                        files: 32,
                        models: 2,
                    },
                )
                .unwrap();
                let planned_bytes = plan.bytes();
                assert!(plan.files.iter().all(|file| file.sha256.is_some()));
                let mut transfer = cache.begin_seeded(plan, &[]).unwrap();
                let (control, mut pause) = tokio::sync::watch::channel(false);
                if default_selection {
                    let paused = client
                        .download(&mut transfer, &mut pause, |progress| {
                            if progress.done == progress.total && progress.done != 0 {
                                control.send_replace(true);
                            }
                        })
                        .await
                        .unwrap();
                    assert_eq!(paused, DownloadStatus::Paused);
                    drop(transfer);
                    drop(cache);
                    let (reopened, packages, mut pending) = crate::model_cache::ModelCache::open(
                        root.path(),
                        crate::model_cache::CacheLimits {
                            bytes: 1024 * 1024,
                            files: 32,
                            models: 2,
                        },
                    )
                    .unwrap();
                    assert!(packages.is_empty());
                    assert_eq!(pending.len(), 1);
                    transfer = pending.pop().unwrap();
                    assert_eq!(transfer.plan().id(), id);
                    assert_eq!(transfer.plan().model().variant(), None);
                    cache = reopened;
                    control.send_replace(false);
                }
                let observed = Mutex::new(Vec::new());
                assert_eq!(
                    client
                        .download(&mut transfer, &mut pause, |progress| {
                            observed.lock().unwrap().push((
                                progress.url.to_owned(),
                                progress.package_total,
                                progress.package_bytes,
                            ));
                        })
                        .await
                        .unwrap(),
                    DownloadStatus::Complete
                );
                {
                    let observed = observed.lock().unwrap();
                    assert!(!observed.is_empty());
                    assert!(
                        observed
                            .iter()
                            .all(|(url, total, done)| *total == planned_bytes
                                && *done <= *total
                                && url.contains(&format!("/resolve/{}/", "a".repeat(40)))
                                && !url.contains("/unrelated/")
                                && (default_selection || !url.contains("/large/")))
                    );
                    assert_eq!(observed.last().unwrap().2, planned_bytes);
                }
                let selected = onnx_genai_model_io::ModelDirectory::load_with_package_selection(
                    transfer.path(),
                    &transfer.plan().model().package_selection(),
                )
                .unwrap();
                assert!(
                    selected
                        .model_path
                        .ends_with(if default_selection && !cpu_first {
                            "large/model.onnx.textproto"
                        } else {
                            "small/model.onnx.textproto"
                        })
                );
                assert_eq!(transfer.path().join("large").exists(), default_selection);
                assert!(!transfer.path().join("unrelated").exists());
                if default_selection {
                    for path in [
                        "auxiliary/component.json",
                        "auxiliary/gpu/declared.bin",
                        "auxiliary/cpu/declared.bin",
                    ] {
                        assert!(transfer.path().join(path).is_file());
                    }
                }
                {
                    let seen = trace.lock().unwrap();
                    assert!(
                        seen.iter().all(|path| !path.contains(":small")
                            && !path.contains("/unrelated/")
                            && (default_selection || !path.contains("/large/"))),
                        "{seen:?}"
                    );
                    assert!(
                        seen.iter()
                            .filter(|path| path.ends_with("/manifest.json"))
                            .count()
                            >= 2
                    );
                }
                let outcome = transfer.run(&client, &mut pause, |_| {}).await;
                let crate::model_cache::TransferOutcome::Complete(completed) = outcome else {
                    panic!("completed selected transfer must resume and publish");
                };
                let published = completed.publish().unwrap();
                let spec = published
                    .executable_spec()
                    .expect("executable package fixture");
                assert_eq!(spec.package_variant.as_deref(), variant);
                assert_eq!(spec.id, id);
                let control = if default_selection {
                    Some(unpruned_control(&client).await)
                } else {
                    None
                };
                if let Some((_, _, control)) = &control {
                    for (provider, precision, expected) in [
                        ("CPUExecutionProvider", "fp32", "small/model.onnx.textproto"),
                        (
                            "CUDAExecutionProvider",
                            "fp16",
                            "large/model.onnx.textproto",
                        ),
                    ] {
                        let selection = onnx_genai_ort::ModelPackageSelection {
                            execution_provider: Some(provider.into()),
                            precision: Some(precision.into()),
                            ..Default::default()
                        };
                        for path in [spec.path.as_ref(), control.path()] {
                            let directory =
                                onnx_genai_model_io::ModelDirectory::load_with_package_selection(
                                    path, &selection,
                                )
                                .unwrap();
                            assert!(directory.model_path.ends_with(expected));
                        }
                    }
                }
                #[cfg(feature = "native-backend")]
                {
                    for backend in [
                        onnx_genai_engine::EngineDecodeBackend::Native,
                        onnx_genai_engine::EngineDecodeBackend::Ort,
                    ] {
                        let paths = std::iter::once(spec.path.as_ref())
                            .chain(control.as_ref().map(|(_, _, transfer)| transfer.path()));
                        for path in paths {
                            let mut engine = onnx_genai_engine::Engine::from_dir(
                                path,
                                onnx_genai_engine::EngineConfig {
                                    decode_backend: backend,
                                    package_variant: spec.package_variant.clone(),
                                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                                    ..Default::default()
                                },
                            )
                            .unwrap();
                            let mut request = onnx_genai_engine::GenerateRequest::new(
                                onnx_genai_engine::GeneratePrompt::TokenIds(vec![0]),
                            );
                            request.options.greedy = true;
                            request.options.max_new_tokens = 2;
                            request.options.stop_on_eos = false;
                            assert_eq!(
                                engine.generate(request).unwrap().token_ids,
                                vec![1, 1],
                                "{backend:?}"
                            );
                        }
                    }
                    let mut spec = spec;
                    spec.eager = true;
                    let state = crate::AppState::load_from_specs(
                        vec![spec],
                        crate::ServerConfig::default(),
                    )
                    .unwrap();
                    if shared {
                        assert!(
                            state
                                .registry
                                .lookup_loaded(id)
                                .unwrap()
                                .unwrap()
                                .chat_template
                                .is_some()
                        );
                    }
                    drop(state);
                }
                drop(published);
                drop(cache);
                let (_reopened, packages, pending) = crate::model_cache::ModelCache::open(
                    root.path(),
                    crate::model_cache::CacheLimits {
                        bytes: 1024 * 1024,
                        files: 32,
                        models: 2,
                    },
                )
                .unwrap();
                assert!(pending.is_empty());
                assert_eq!(packages.len(), 1);
                assert_eq!(
                    packages[0]
                        .executable_spec()
                        .expect("executable package fixture")
                        .package_variant
                        .as_deref(),
                    variant
                );
                assert_eq!(packages[0].id(), id);
                task.abort();
            }
        }
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn selected_package_workflow_runs_through_the_real_systemone_route() {
        package_workflow(false).await;
    }
    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn default_package_shared_workflow_runs_through_the_real_systemone_route() {
        package_workflow(true).await;
    }
    #[cfg(feature = "native-backend")]
    async fn package_workflow(default_selection: bool) {
        let id = if default_selection {
            "owner/package"
        } else {
            "owner/package:small"
        };
        use tower::ServiceExt;
        for shared in [false, true] {
            let (client, _, task) = package_hub(
                "onnx_genai_workflows/decision",
                true,
                shared,
                None,
                default_selection,
            )
            .await;
            let plan = client
                .plan(
                    HubModel::new(id.into(), "main".into()).unwrap(),
                    HubLimits {
                        bytes: 1024 * 1024,
                        files: 16,
                    },
                )
                .await
                .unwrap();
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
            let (_control, mut pause) = tokio::sync::watch::channel(false);
            let completed = match transfer.run(&client, &mut pause, |_| {}).await {
                crate::model_cache::TransferOutcome::Complete(completed) => completed,
                crate::model_cache::TransferOutcome::Failed(failure) => panic!(
                    "selected composed package transfer failed: {:#}; inspect the fixture's portable file paths and retry",
                    failure.cause
                ),
                crate::model_cache::TransferOutcome::Paused(_) => panic!(
                    "selected composed package transfer paused unexpectedly; retain its live false pause sender until completion"
                ),
            };
            let published = completed.publish().unwrap();
            assert_eq!(
                published
                    .executable_spec()
                    .expect("executable package fixture")
                    .path
                    .join("large")
                    .exists(),
                default_selection
            );
            let control = if default_selection {
                Some(unpruned_control(&client).await)
            } else {
                None
            };
            for backend in [
                onnx_genai_engine::EngineDecodeBackend::Native,
                onnx_genai_engine::EngineDecodeBackend::Ort,
            ] {
                let paths = std::iter::once(
                    published
                        .executable_spec()
                        .expect("executable package fixture")
                        .path,
                )
                .chain(
                    control
                        .as_ref()
                        .map(|(_, _, transfer)| transfer.path().into()),
                );
                for path in paths {
                    let mut spec = published
                        .executable_spec()
                        .expect("executable package fixture");
                    spec.path = path;
                    spec.eager = true;
                    let mut config = crate::ServerConfig::default();
                    config.engine_config.decode_backend = backend;
                    config.engine_config.native_device =
                        Some(onnx_genai_engine::NativeDecodeDevice::Cpu);
                    let state = crate::AppState::load_from_specs(vec![spec], config).unwrap();
                    let router = crate::app(state);
                    for (text, expected) in [("hello", "a"), ("world", "b")] {
                        let body = serde_json::json!({"model":id,"state":text,"questions":{
                            "select":{"type":"choice","instructions":"the","criteria":{"a":"hello","b":"world"}}
                        }});
                        let response = router
                            .clone()
                            .oneshot(
                                axum::http::Request::post("/v1/systemone")
                                    .header("content-type", "application/json")
                                    .body(axum::body::Body::from(body.to_string()))
                                    .unwrap(),
                            )
                            .await
                            .unwrap();
                        let status = response.status();
                        let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
                            .await
                            .unwrap();
                        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                        assert_eq!(status, axum::http::StatusCode::OK, "{backend:?}: {value}");
                        assert_eq!(value["model"], id);
                        assert_eq!(
                            value["answers"]["select"]["choice"], expected,
                            "{backend:?}: {value}"
                        );
                        assert_eq!(value["usage"]["output_tokens"], 0);
                    }
                }
            }
            task.abort();
        }
    }

    #[tokio::test]
    async fn package_indexes_fail_closed_before_downloading_model_payloads() {
        invalid_indexes(false).await;
    }
    #[tokio::test]
    async fn default_package_invalid_indexes_fail_before_any_payload_request() {
        invalid_indexes(true).await;
    }
    async fn invalid_indexes(default_selection: bool) {
        for (fault, message) in [
            ("version", "unsupported package schema major"),
            ("empty_variants", "has no variants"),
            ("directory", "escapes"),
            ("component", "does not match"),
            ("component_path", "escapes"),
            ("shared_path", "escapes"),
            ("json", "parse package index"),
            ("short", "ended before"),
            ("long", "exceeds its declared"),
            ("oversize", "JSON limit"),
            ("hash", "SHA-256"),
            ("lfs", "inconsistent LFS"),
            ("unsafe_sibling", "unsafe"),
        ] {
            // Canonical local loading treats an unrecognizable JSON document as
            // a non-package manifest; explicit variant selection still rejects it.
            if default_selection && matches!(fault, "json" | "oversize") {
                continue;
            }
            let (client, trace, task) = package_hub(
                "tiny-native-engine",
                false,
                false,
                Some(fault),
                default_selection,
            )
            .await;
            let error = client
                .plan(
                    HubModel::new(
                        if default_selection {
                            "owner/package"
                        } else {
                            "owner/package:small"
                        }
                        .into(),
                        "main".into(),
                    )
                    .unwrap(),
                    HubLimits {
                        bytes: if fault == "oversize" {
                            onnx_model_package::MAX_JSON_BYTES + 1
                        } else {
                            64 * 1024
                        },
                        files: 16,
                    },
                )
                .await
                .unwrap_err();
            assert!(format!("{error:#}").contains(message), "{fault}: {error:#}");
            let seen = trace.lock().unwrap();
            assert!(
                seen.len() <= 2
                    && seen
                        .iter()
                        .all(|path| !path.contains("/small/") && !path.contains("/large/")),
                "{fault}: {seen:?}"
            );
            task.abort();
        }
    }

    #[tokio::test]
    async fn default_package_payload_hash_failure_never_publishes_and_valid_retry_loads() {
        let (client, _, task) = package_hub(
            "tiny-native-engine",
            false,
            false,
            Some("payload_hash"),
            true,
        )
        .await;
        let plan = client
            .plan(
                HubModel::new("owner/package".into(), "main".into()).unwrap(),
                HubLimits {
                    bytes: 64 * 1024,
                    files: 16,
                },
            )
            .await
            .unwrap();
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = crate::model_cache::ModelCache::open(
            root.path(),
            crate::model_cache::CacheLimits {
                bytes: 1024 * 1024,
                files: 32,
                models: 2,
            },
        )
        .unwrap();
        let mut transfer = cache.begin_seeded(plan, &[]).unwrap();
        let (_control, mut pause) = tokio::sync::watch::channel(false);
        let error = client
            .download(&mut transfer, &mut pause, |_| {})
            .await
            .unwrap_err();
        assert!(format!("{error:#}").contains("SHA-256"), "{error:#}");
        transfer.cancel().unwrap();
        task.abort();
        let (client, _, task) = package_hub("tiny-native-engine", false, false, None, true).await;
        let plan = client
            .plan(
                HubModel::new("owner/package".into(), "main".into()).unwrap(),
                HubLimits {
                    bytes: 64 * 1024,
                    files: 16,
                },
            )
            .await
            .unwrap();
        let transfer = cache.begin_seeded(plan, &[]).unwrap();
        let completed = match transfer.run(&client, &mut pause, |_| {}).await {
            crate::model_cache::TransferOutcome::Complete(completed) => completed,
            crate::model_cache::TransferOutcome::Failed(failure) => panic!(
                "corrected default package failed: {:#}; inspect the fixture's portable file paths and retry",
                failure.cause
            ),
            crate::model_cache::TransferOutcome::Paused(_) => panic!(
                "corrected default package paused unexpectedly; retain its live false pause sender until completion"
            ),
        };
        let published = completed.publish().unwrap();
        assert_eq!(published.id(), "owner/package");
        assert!(
            onnx_genai_model_io::ModelDirectory::load_with_package_selection(
                &published
                    .executable_spec()
                    .expect("executable package fixture")
                    .path,
                &HubModel::new("owner/package".into(), "main".into())
                    .unwrap()
                    .package_selection()
            )
            .is_ok()
        );
        task.abort();
    }

    #[tokio::test]
    async fn legacy_package_without_manifest_retains_complete_download_plan() {
        let (client, task) = super::super::tests::hub(super::super::tests::Transfer::Valid).await;
        let plan = client
            .plan(
                HubModel::new("owner/package".into(), "main".into()).unwrap(),
                HubLimits {
                    bytes: 1024 * 1024,
                    files: 16,
                },
            )
            .await
            .unwrap();
        assert!(plan.model().variant().is_none());
        assert!(
            plan.files()
                .any(|(name, _)| name == "inference_metadata.yaml")
        );
        assert!(plan.files().any(|(name, _)| name == "model.onnx.textproto"));
        assert!(plan.files().all(|(name, _)| name != "manifest.json"));
        assert_eq!(plan.file_count(), 3);
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = crate::model_cache::ModelCache::open(
            root.path(),
            crate::model_cache::CacheLimits {
                bytes: 2 * 1024 * 1024,
                files: 32,
                models: 2,
            },
        )
        .unwrap();
        let mut transfer = cache.begin_seeded(plan, &[]).unwrap();
        let (_control, mut pause) = tokio::sync::watch::channel(false);
        assert_eq!(
            client
                .download(&mut transfer, &mut pause, |_| {})
                .await
                .unwrap(),
            DownloadStatus::Complete
        );
        assert!(
            onnx_genai_model_io::ModelDirectory::load_with_package_selection(
                transfer.path(),
                &transfer.plan().model().package_selection()
            )
            .is_ok()
        );
        transfer.cancel().unwrap();
        task.abort();
    }

    #[tokio::test]
    async fn flat_package_with_unrelated_manifest_preserves_full_transfer_and_local_loading() {
        for fault in [
            "unrelated_manifest",
            "unrelated_invalid_json",
            "oversized_manifest",
        ] {
            let oversized = fault == "oversized_manifest";
            let limit = onnx_model_package::MAX_JSON_BYTES + 1024 * 1024;
            let (client, trace, task) =
                package_hub("tiny-native-engine", false, false, Some(fault), true).await;
            let plan = client
                .plan(
                    HubModel::new("owner/package".into(), "main".into()).unwrap(),
                    HubLimits {
                        bytes: limit,
                        files: 16,
                    },
                )
                .await
                .unwrap();
            assert_eq!(plan.file_count(), 5);
            assert!(plan.files().any(|(name, _)| name == "README.md"));
            assert!(plan.model().variant().is_none());
            if oversized {
                assert_eq!(
                    trace.lock().unwrap().len(),
                    1,
                    "known oversized manifest must not be fetched for classification"
                );
            }
            let root = tempfile::tempdir().unwrap();
            let (cache, _, _) = crate::model_cache::ModelCache::open(
                root.path(),
                crate::model_cache::CacheLimits {
                    bytes: limit * 2,
                    files: 32,
                    models: 2,
                },
            )
            .unwrap();
            let mut transfer = cache.begin_seeded(plan, &[]).unwrap();
            let (_control, mut pause) = tokio::sync::watch::channel(false);
            assert_eq!(
                client
                    .download(&mut transfer, &mut pause, |_| {})
                    .await
                    .unwrap(),
                DownloadStatus::Complete
            );
            assert!(!onnx_model_package::is_model_package_directory(
                transfer.path()
            ));
            let loaded = onnx_genai_model_io::ModelDirectory::load_with_package_selection(
                transfer.path(),
                &transfer.plan().model().package_selection(),
            )
            .unwrap();
            assert!(loaded.model_path.ends_with("model.onnx.textproto"));
            assert_eq!(
                std::fs::read(transfer.path().join("README.md")).unwrap(),
                b"ordinary repository documentation"
            );
            transfer.cancel().unwrap();
            trace.lock().unwrap().clear();
            let error = client
                .plan(
                    HubModel::new("owner/package:small".into(), "main".into()).unwrap(),
                    HubLimits {
                        bytes: limit,
                        files: 16,
                    },
                )
                .await
                .unwrap_err();
            assert!(
                format!("{error:#}").contains(if oversized {
                    "JSON limit"
                } else {
                    "parse package index"
                }),
                "{error:#}"
            );
            assert!(
                trace
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|path| path.starts_with("/api/") || path.ends_with("/manifest.json"))
            );
            task.abort();
        }
    }

    #[tokio::test]
    async fn oversized_stream_probe_falls_back_but_full_transfer_still_rejects_false_length() {
        let (client, trace, task) = package_hub(
            "tiny-native-engine",
            false,
            false,
            Some("oversized_untrusted"),
            true,
        )
        .await;
        let limit = onnx_model_package::MAX_JSON_BYTES + 1024 * 1024;
        let plan = client
            .plan(
                HubModel::new("owner/package".into(), "main".into()).unwrap(),
                HubLimits {
                    bytes: limit,
                    files: 16,
                },
            )
            .await
            .unwrap();
        assert_eq!(
            plan.file_count(),
            5,
            "typed oversized probe must preserve the complete legacy plan"
        );
        assert_eq!(
            trace.lock().unwrap().len(),
            2,
            "untrusted size requires a bounded actual stream probe"
        );
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = crate::model_cache::ModelCache::open(
            root.path(),
            crate::model_cache::CacheLimits {
                bytes: limit * 2,
                files: 32,
                models: 2,
            },
        )
        .unwrap();
        let mut transfer = cache.begin_seeded(plan, &[]).unwrap();
        let (_control, mut pause) = tokio::sync::watch::channel(false);
        let error = client
            .download(&mut transfer, &mut pause, |_| {})
            .await
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("exceeds its declared"),
            "fallback must not suppress final artifact integrity: {error:#}"
        );
        transfer.cancel().unwrap();
        let error = client
            .plan(
                HubModel::new("owner/package:small".into(), "main".into()).unwrap(),
                HubLimits {
                    bytes: limit,
                    files: 16,
                },
            )
            .await
            .unwrap_err();
        assert!(format!("{error:#}").contains("JSON limit"), "{error:#}");
        task.abort();
    }

    #[tokio::test]
    async fn default_package_declared_weight_and_index_work_obey_transfer_limits() {
        let (client, trace, task) =
            package_hub("tiny-native-engine", true, false, None, true).await;
        let bytes = client
            .client
            .get(
                client
                    .endpoint
                    .join("api/models/owner/package/revision/main")
                    .unwrap(),
            )
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let info: RepositoryInfo = serde_json::from_slice(&bytes).unwrap();
        let indexes = [
            "manifest.json",
            "auxiliary/component.json",
            "components/component.json",
        ];
        let manifest_file = info
            .siblings
            .iter()
            .find(|file| file.rfilename == "manifest.json")
            .unwrap();
        let manifest: Manifest = client
            .read_package_index(
                &HubModel::new("owner/package".into(), "main".into()).unwrap(),
                &info.sha,
                manifest_file,
            )
            .await
            .unwrap();
        let external_paths = manifest
            .components
            .values()
            .map(|reference| {
                let ComponentReference::External(reference) = reference else {
                    panic!("fixture must declare two external indexes")
                };
                let path = index_path(&manifest, reference).unwrap();
                if info.siblings.iter().any(|file| file.rfilename == path) {
                    path
                } else {
                    format!("{path}/component.json")
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(external_paths.len(), 2);
        let index_bytes: u64 = info
            .siblings
            .iter()
            .filter(|file| indexes.contains(&file.rfilename.as_str()))
            .map(|file| file.size.unwrap())
            .sum();
        for limits in [
            HubLimits {
                bytes: 64 * 1024,
                files: 2,
            },
            HubLimits {
                bytes: index_bytes - 1,
                files: 16,
            },
        ] {
            trace.lock().unwrap().clear();
            let error = client
                .plan(
                    HubModel::new("owner/package".into(), "main".into()).unwrap(),
                    limits,
                )
                .await
                .unwrap_err();
            assert!(
                format!("{error:#}")
                    .contains("required package indexes exceed configured transfer limits"),
                "{error:#}"
            );
            let seen = trace.lock().unwrap();
            assert_eq!(
                seen.len(),
                3,
                "stop before reading the next known unaffordable index: {seen:?}"
            );
            assert!(
                seen.iter()
                    .any(|path| path.ends_with(&format!("/{}", external_paths[0])))
            );
            assert!(
                !seen
                    .iter()
                    .any(|path| path.ends_with(&format!("/{}", external_paths[1])))
            );
        }
        task.abort();
        let (client, _, task) = package_hub(
            "tiny-native-engine",
            false,
            false,
            Some("declared_huge"),
            true,
        )
        .await;
        let error = client
            .plan(
                HubModel::new("owner/package".into(), "main".into()).unwrap(),
                HubLimits {
                    bytes: 64 * 1024,
                    files: 16,
                },
            )
            .await
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("exceeds configured download limit"),
            "declared variant payload must remain charged: {error:#}"
        );
        task.abort();
    }

    #[tokio::test]
    async fn unpublished_package_variant_is_rejected_before_payload_download() {
        let (client, trace, task) = variant_hub("tiny-native-engine", false, false, None).await;
        let error = client
            .plan(
                HubModel::new("owner/package:unpublished".into(), "main".into()).unwrap(),
                HubLimits {
                    bytes: 64 * 1024,
                    files: 16,
                },
            )
            .await
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("variant 'unpublished'"),
            "{error:#}"
        );
        assert_eq!(trace.lock().unwrap().len(), 2);
        task.abort();
    }
    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn explicit_named_variant_roots_transfer_and_execute_distinct_native_graphs() {
        let (client, trace, server) = variant_hub(
            "tiny-native-engine",
            false,
            false,
            Some("distinct_named_roots"),
        )
        .await;
        let root = tempfile::tempdir().unwrap();
        let (cache, _, _) = crate::model_cache::ModelCache::open(
            root.path(),
            crate::model_cache::CacheLimits {
                bytes: 1024 * 1024,
                files: 32,
                models: 2,
            },
        )
        .unwrap();
        for (variant, expected) in [("small", 1), ("large", 0)] {
            let id = format!("owner/package:{variant}");
            let plan = client
                .plan(
                    HubModel::new(id.clone(), "main".into()).unwrap(),
                    cache.hub_limits(),
                )
                .await
                .unwrap();
            let paths = plan
                .files()
                .map(|(name, _)| name.to_owned())
                .collect::<BTreeSet<_>>();
            assert!(
                paths.contains(&format!("{variant}/model.onnx.textproto")),
                "{paths:?}"
            );
            let other = if variant == "small" { "large" } else { "small" };
            assert!(!paths.iter().any(|p| p.starts_with(&format!("{other}/"))));
            let published = crate::model_cache::tests::complete(&cache, &client, plan).await;
            let spec = published
                .executable_spec()
                .expect("authored executable variant");
            let selected = onnx_genai_model_io::ModelDirectory::load_with_package_selection(
                &spec.path,
                &onnx_genai_ort::ModelPackageSelection {
                    variant: Some(variant.into()),
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(
                selected
                    .model_path
                    .ends_with(format!("{variant}/model.onnx.textproto"))
            );
            let mut engine = onnx_genai_engine::Engine::from_dir(
                &spec.path,
                onnx_genai_engine::EngineConfig {
                    decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                    package_variant: Some(variant.into()),
                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )
            .unwrap();
            let mut request = onnx_genai_engine::GenerateRequest::new(
                onnx_genai_engine::GeneratePrompt::TokenIds(vec![0]),
            );
            request.options.greedy = true;
            request.options.max_new_tokens = 2;
            request.options.stop_on_eos = false;
            assert_eq!(
                engine.generate(request).unwrap().token_ids,
                vec![expected, expected],
                "explicit {variant} must execute its distinct graph, not merely relabel a default root"
            );
        }
        let paths = trace.lock().unwrap();
        assert!(paths.iter().any(|p| p.contains("/small/")));
        assert!(paths.iter().any(|p| p.contains("/large/")));
        assert!(!paths.iter().any(|p| p.contains("/unrelated/")));
        drop(paths);
        drop(cache);
        server.abort();
    }
    #[tokio::test]
    async fn purpose_probe_distinguishes_invalid_json_from_unrelated_valid_manifest_without_refetch()
     {
        for (fault, valid) in [
            ("classification_invalid", false),
            ("classification_unrelated", true),
        ] {
            let (client, trace, server) =
                variant_hub("tiny-native-engine", false, false, Some(fault)).await;
            let result = client
                .plan(
                    HubModel::new("owner/package:Q4_K_M".into(), "main".into()).unwrap(),
                    HubLimits {
                        bytes: 64 * 1024,
                        files: 16,
                    },
                )
                .await;
            if valid {
                let plan = result.unwrap();
                assert_eq!(plan.artifacts().unwrap().primary, ["model-Q4_K_M.gguf"]);
                assert_eq!(
                    plan.files().map(|(name, _)| name).collect::<Vec<_>>(),
                    ["model-Q4_K_M.gguf"]
                );
            } else {
                let error = format!("{:#}", result.unwrap_err());
                assert!(
                    error.contains("parse package index")
                        && error.contains("manifest.json")
                        && error.contains("owner/package:Q4_K_M")
                        && error.contains("repair the JSON"),
                    "{error}"
                );
                assert!(
                    !error.contains("no primary GGUF"),
                    "syntax errors must not become a filename-selection fallback: {error}"
                );
            }
            let paths = trace.lock().unwrap();
            assert_eq!(
                paths.len(),
                2,
                "purpose classification fetches metadata and one bounded manifest only: {paths:?}"
            );
            assert_eq!(
                paths
                    .iter()
                    .filter(|path| path.ends_with("/manifest.json"))
                    .count(),
                1
            );
            assert!(
                !paths.iter().any(|path| path.ends_with(".gguf")),
                "no payload is needed to distinguish invalid from unrelated JSON: {paths:?}"
            );
            drop(paths);
            server.abort();
        }
    }
}
