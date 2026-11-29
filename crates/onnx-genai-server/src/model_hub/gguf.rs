//! Filename-based artifact selection, independent of executable graph import.
use super::{RepositoryInfo, valid_file};
use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, sync::LazyLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum SidecarKind {
    Mmproj,
    Mtp,
    Dflash,
    Eagle3,
    Dspark,
}
impl SidecarKind {
    const ALL: [Self; 5] = [
        Self::Mmproj,
        Self::Mtp,
        Self::Dflash,
        Self::Eagle3,
        Self::Dspark,
    ];
    pub(crate) fn parse(value: &str) -> anyhow::Result<Self> {
        match value {
            "mmproj" => Ok(Self::Mmproj),
            "mtp" => Ok(Self::Mtp),
            "dflash" => Ok(Self::Dflash),
            "eagle3" => Ok(Self::Eagle3),
            "dspark" => Ok(Self::Dspark),
            _ => anyhow::bail!(
                "unknown sidecar {value:?}; choose mmproj, mtp, dflash, eagle3 or dspark"
            ),
        }
    }
    pub(crate) fn is_draft(self) -> bool {
        self != Self::Mmproj
    }
    fn keyword(self) -> &'static str {
        match self {
            Self::Mmproj => "mmproj",
            Self::Mtp => "mtp-",
            Self::Dflash => "dflash-",
            Self::Eagle3 => "eagle3-",
            Self::Dspark => "dspark-",
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GgufArtifacts {
    pub(crate) primary: Vec<String>,
    pub(crate) sidecars: Vec<SidecarArtifact>,
    /// Kinds satisfied by cached roles or proven absent by the bounded listing
    /// at this immutable commit. Present but unrequested files are not covered.
    pub(crate) resolved_sidecars: BTreeSet<SidecarKind>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SidecarArtifact {
    pub(crate) kind: SidecarKind,
    pub(crate) files: Vec<String>,
}
impl GgufArtifacts {
    pub(crate) fn names(&self) -> BTreeSet<&str> {
        self.primary
            .iter()
            .chain(self.sidecars.iter().flat_map(|s| s.files.iter()))
            .map(String::as_str)
            .collect()
    }
    pub(crate) fn validate(&self, names: &BTreeSet<String>) -> anyhow::Result<()> {
        ensure!(
            !self.primary.is_empty()
                || (!self.sidecars.is_empty() && self.sidecars.iter().all(|s| s.kind.is_draft())),
            "cached GGUF artifact set has neither primary nor draft files; restore a primary or draft-only artifact manifest (projectors require a primary)"
        );
        let mut kinds = BTreeSet::new();
        ensure!(
            self.sidecars
                .iter()
                .all(|s| !s.files.is_empty() && kinds.insert(s.kind)),
            "cached GGUF sidecar roles are empty or duplicated; restore the original artifact manifest"
        );
        let mut roles = BTreeSet::new();
        ensure!(
            self.primary
                .iter()
                .chain(self.sidecars.iter().flat_map(|s| s.files.iter()))
                .all(|name| roles.insert(name.as_str())),
            "cached GGUF artifact roles repeat or overlap a file; restore a manifest where each file has exactly one primary/sidecar role"
        );
        ensure!(
            self.sidecars
                .iter()
                .all(|s| self.resolved_sidecars.contains(&s.kind)),
            "cached GGUF sidecar roles lack resolved-kind coverage; restore the complete immutable selection manifest"
        );
        ensure!(
            self.names() == names.iter().map(String::as_str).collect(),
            "cached GGUF artifact roles do not cover the selected files; restore the original artifact manifest"
        );
        Ok(())
    }
}
struct Filename<'a> {
    prefix: &'a str,
    tag: String,
    index: usize,
    count: usize,
}
fn filename(path: &str) -> Option<Filename<'_>> {
    static SPLIT: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"(?i)^(.+)-([0-9]{5})-of-([0-9]{5})$")
            .expect("constant split expression")
    });
    static TAG: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"(?i)[-.]([A-Z0-9_]+)$").expect("constant quant expression")
    });
    let stem = path.strip_suffix(".gguf")?;
    let (prefix, index, count) = if let Some(c) = SPLIT.captures(stem) {
        (c.get(1)?.as_str(), c[2].parse().ok()?, c[3].parse().ok()?)
    } else {
        (stem, 1, 1)
    };
    let tag = TAG
        .captures(prefix)
        .map(|c| c[1].to_ascii_uppercase())
        .unwrap_or_default();
    Some(Filename {
        prefix,
        tag,
        index,
        count,
    })
}
fn bits(tag: &str) -> i64 {
    tag.find(|c: char| c.is_ascii_digit())
        .and_then(|i| {
            tag[i..]
                .split(|c: char| !c.is_ascii_digit())
                .next()?
                .parse()
                .ok()
        })
        .unwrap_or(0)
}
fn tag_matches(path: &str, tag: &str) -> bool {
    let upper = path.to_ascii_uppercase();
    let tag = tag.to_ascii_uppercase();
    upper.match_indices(&tag).any(|(start, _)| {
        (start == 0 || matches!(upper.as_bytes()[start - 1], b'-' | b'.' | b'/'))
            && upper
                .as_bytes()
                .get(start + tag.len())
                .is_some_and(|b| matches!(b, b'.' | b'-'))
    })
}
fn primary(path: &str) -> bool {
    let basename = path.rsplit('/').next().unwrap_or(path);
    filename(path).is_some_and(|f| f.index == 1 && f.count > 0)
        && !basename.contains("imatrix")
        && ![
            SidecarKind::Mmproj,
            SidecarKind::Mtp,
            SidecarKind::Dflash,
            SidecarKind::Eagle3,
            SidecarKind::Dspark,
        ]
        .iter()
        .any(|k| basename.contains(k.keyword()))
}
fn shards(info: &RepositoryInfo, selected: &str) -> anyhow::Result<Vec<String>> {
    let Some(f) = filename(selected) else {
        return Ok(vec![selected.to_owned()]);
    };
    ensure!(
        (1..=f.count).contains(&f.index) && f.count <= info.siblings.len(),
        "GGUF shard {selected:?} has invalid shard index/count; publish complete 00001-of-NNNNN shards"
    );
    if f.count == 1 {
        return Ok(vec![selected.into()]);
    }
    let mut result = vec![None; f.count];
    for file in &info.siblings {
        if let Some(s) = filename(&file.rfilename)
            && s.prefix == f.prefix
            && s.count == f.count
        {
            ensure!(
                (1..=f.count).contains(&s.index) && result[s.index - 1].is_none(),
                "GGUF shard {:?} has a duplicate or out-of-range index; repair the repository",
                file.rfilename
            );
            result[s.index - 1] = Some(file.rfilename.clone());
        }
    }
    result
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            name.with_context(|| {
                format!(
                    "GGUF artifact {selected:?} is missing shard {}; publish every declared shard",
                    i + 1
                )
            })
        })
        .collect()
}
pub(super) fn select(
    info: &mut RepositoryInfo,
    tag: Option<&str>,
    explicit_file: Option<&str>,
    requested: &[SidecarKind],
    max_files: usize,
) -> anyhow::Result<GgufArtifacts> {
    ensure!(
        info.siblings.len() <= max_files,
        "Hub repository has {} entries, exceeding file metadata limit {max_files}; raise --model-cache-max-files",
        info.siblings.len()
    );
    let mut seen = BTreeSet::new();
    for file in &info.siblings {
        ensure!(
            valid_file(&file.rfilename) && seen.insert(file.rfilename.as_str()),
            "Hub file {:?} has an unsafe or duplicate path; repair the repository",
            file.rfilename
        );
    }
    let find = |tag: &str| {
        info.siblings
            .iter()
            .find(|f| primary(&f.rfilename) && tag_matches(&f.rfilename, tag))
    };
    let model = if let Some(path) = explicit_file {
        Some(info.siblings.iter().find(|file| file.rfilename == path).with_context(|| format!("hf-file {path:?} does not exist at commit {}; copy an exact case-sensitive repository path; quant fallback is disabled for explicit files", info.sha))?)
    } else {
        match tag {
            Some(t) => find(t),
            None => find("Q4_K_M")
                .or_else(|| find("Q8_0"))
                .or_else(|| info.siblings.iter().find(|f| primary(&f.rfilename))),
        }
    };
    let path = model
        .map(|model| model.rfilename.clone())
        .unwrap_or_default();
    let model_parts = path.split('/').collect::<Vec<_>>();
    let model_quant = filename(&path).map(|file| file.tag).unwrap_or_default();
    let mut sidecars = Vec::new();
    let mut resolved_sidecars = BTreeSet::new();
    // There are exactly five protocol kinds. Resolve absence for all of them
    // from the same listing; unrequested existing files remain unaffordable
    // until requested, and never gain positive cache coverage here.
    for kind in SidecarKind::ALL {
        let wanted = requested.contains(&kind);
        if model.is_none() && !kind.is_draft() {
            resolved_sidecars.insert(kind);
            continue;
        }
        let desired = if kind == SidecarKind::Mmproj {
            ""
        } else {
            tag.unwrap_or("")
        };
        let desired = desired.to_ascii_uppercase();
        let target_bits = bits(if desired.is_empty() {
            &model_quant
        } else {
            &desired
        });
        let mut best = None;
        for file in &info.siblings {
            let name = &file.rfilename;
            let Some(f) = filename(name) else { continue };
            if !name.contains(kind.keyword()) || f.index != 1 {
                continue;
            }
            let parts = name.split('/').collect::<Vec<_>>();
            let depth = parts.len() - 1;
            if depth >= model_parts.len() || parts[..depth] != model_parts[..depth] {
                continue;
            }
            let exact =
                !desired.is_empty() && name.to_ascii_uppercase().contains(&format!("-{desired}."));
            let key = (depth, exact, -(bits(&f.tag) - target_bits).abs());
            if best.as_ref().is_none_or(|(old, _)| key > *old) {
                best = Some((key, name));
            }
        }
        if let Some((_, name)) = best {
            if wanted {
                sidecars.push(SidecarArtifact {
                    kind,
                    files: shards(info, name)?,
                });
                resolved_sidecars.insert(kind);
            }
        } else {
            resolved_sidecars.insert(kind);
        }
    }
    let result = GgufArtifacts {
        resolved_sidecars,
        primary: if model.is_some() {
            shards(info, &path)?
        } else {
            Vec::new()
        },
        sidecars,
    };
    ensure!(
        !result.primary.is_empty() || result.sidecars.iter().any(|s| s.kind.is_draft()),
        "no primary GGUF artifact matches quant {tag:?} and no requested draft resolved; choose a published quant, request a published draft sidecar, or use an explicit nxrt manifest variant"
    );
    let selected = result.names();
    info.siblings
        .retain(|f| selected.contains(f.rfilename.as_str()));
    Ok(result)
}

#[cfg(test)]
pub(crate) async fn fixture() -> (
    super::HubClient,
    std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    tokio::task::JoinHandle<()>,
) {
    let (client, trace, _, server) = fixture_with_unrelated_transfer().await;
    (client, trace, server)
}
#[cfg(test)]
pub(crate) async fn fixture_with_unrelated_transfer() -> (
    super::HubClient,
    std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    std::sync::Arc<tokio::sync::Semaphore>,
    tokio::task::JoinHandle<()>,
) {
    fixture_with_transfer_gate(false, false).await
}
#[cfg(test)]
pub(crate) async fn fixture_with_related_transfer() -> (
    super::HubClient,
    std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    std::sync::Arc<tokio::sync::Semaphore>,
    tokio::task::JoinHandle<()>,
) {
    fixture_with_transfer_gate(true, false).await
}
#[cfg(test)]
async fn fixture_with_transfer_gate(
    gate_primary: bool,
    cleanup_capacity: bool,
) -> (
    super::HubClient,
    std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    std::sync::Arc<tokio::sync::Semaphore>,
    tokio::task::JoinHandle<()>,
) {
    use axum::{Router, extract::Request, response::IntoResponse, routing::get};
    use sha2::{Digest, Sha256};
    let mut files = std::collections::BTreeMap::from([
        (
            "manifest.json".to_owned(),
            br#"{"application":"unrelated"}"#.to_vec(),
        ),
        (
            "model-Q4_K_M-00001-of-00002.gguf".to_owned(),
            b"GGUF-primary-q4-first".to_vec(),
        ),
        (
            "model-Q4_K_M-00002-of-00002.gguf".to_owned(),
            b"GGUF-primary-q4-second".to_vec(),
        ),
        ("model-Q8_0.gguf".to_owned(), b"GGUF-primary-q8".to_vec()),
        (
            "mmproj-F16.gguf".to_owned(),
            b"GGUF-shared-projector".to_vec(),
        ),
        ("mtp-Q4_K_M.gguf".to_owned(), b"GGUF-draft-q4".to_vec()),
        ("mtp-Q8_0.gguf".to_owned(), b"GGUF-draft-q8".to_vec()),
        (
            "dflash-Q8_0.gguf".to_owned(),
            b"GGUF-draft-dflash-q8".to_vec(),
        ),
    ]);
    if cleanup_capacity {
        for name in [
            "model-Q4_K_M-00001-of-00002.gguf",
            "model-Q4_K_M-00002-of-00002.gguf",
        ] {
            let mut bytes = vec![0x5au8; 1024 * 1024];
            bytes[..4].copy_from_slice(b"GGUF");
            files.insert(name.into(), bytes);
        }
        files.insert("mmproj-F16.gguf".into(), vec![0x31u8; 64 * 1024]);
    }
    let mut siblings=files.iter().map(|(name,bytes)|serde_json::json!({"rfilename":name,"size":bytes.len(),"lfs":{"size":bytes.len(),"sha256":format!("{:x}",Sha256::digest(bytes))}})).collect::<Vec<_>>();
    // Unselected payload must not count against selected download byte quota.
    siblings.push(serde_json::json!({"rfilename":"model-F64.gguf","size":u64::MAX}));
    let info = serde_json::json!({"sha":"a".repeat(40),"siblings":siblings});
    let trace = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let gate = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
    let controlled_gate = gate.clone();
    let seen = trace.clone();
    let router = Router::new().fallback_service(get(move |request: Request| {
        let gate = controlled_gate.clone();
        let info = info.clone();
        let files = files.clone();
        let seen = seen.clone();
        async move {
            let path = request.uri().path().to_owned();
            seen.lock().unwrap().push(path.clone());
            {
                let repo = "noprojector";
                if path == format!("/api/models/owner/{repo}/revision/main")
                    || path == format!("/api/models/owner/{repo}/revision/{}", "a".repeat(40))
                {
                    let mut info = info.clone();
                    info["siblings"].as_array_mut().unwrap().retain(|f| {
                        f["rfilename"].as_str().is_some_and(|name| {
                            name.starts_with("model-Q4_K_M-") || name == "mtp-Q8_0.gguf"
                        })
                    });
                    return axum::Json(info).into_response();
                }
                let prefix = format!("/owner/{repo}/resolve/{}/", "a".repeat(40));
                if let Some(bytes) = path.strip_prefix(&prefix).and_then(|name| files.get(name)) {
                    return bytes.clone().into_response();
                }
            }
            for repo in ["draft", "drafts"] {
                if path == format!("/api/models/owner/{repo}/revision/main")
                    || path == format!("/api/models/owner/{repo}/revision/{}", "a".repeat(40))
                {
                    let mut info = info.clone();
                    info["siblings"].as_array_mut().unwrap().retain(|f| {
                        f["rfilename"] == "mtp-Q8_0.gguf"
                            || (repo == "drafts" && f["rfilename"] == "dflash-Q8_0.gguf")
                    });
                    return axum::Json(info).into_response();
                }
                let prefix = format!("/owner/{repo}/resolve/{}/", "a".repeat(40));
                if let Some(bytes) = path.strip_prefix(&prefix).and_then(|name| files.get(name)) {
                    return bytes.clone().into_response();
                }
            }
            if path == "/api/models/owner/other/revision/main"
                || path == "/api/models/owner/gguf/revision/main"
                || path == format!("/api/models/owner/gguf/revision/{}", "a".repeat(40))
            {
                return axum::Json(info).into_response();
            }
            let other_prefix = format!("/owner/other/resolve/{}/", "a".repeat(40));
            if let Some(bytes) = path
                .strip_prefix(&other_prefix)
                .and_then(|name| files.get(name))
            {
                if !gate_primary && path.ends_with(".gguf") {
                    if let Some(range) = request
                        .headers()
                        .get(axum::http::header::RANGE)
                        .and_then(|value| value.to_str().ok())
                    {
                        seen.lock().unwrap().push(format!("range:{range}"));
                        let start = range
                            .strip_prefix("bytes=")
                            .and_then(|v| v.strip_suffix('-'))
                            .and_then(|v| v.parse::<usize>().ok())
                            .unwrap();
                        assert!(start > 0 && start < bytes.len());
                        return (
                            axum::http::StatusCode::PARTIAL_CONTENT,
                            [(
                                axum::http::header::CONTENT_RANGE,
                                format!("bytes {start}-{}/{}", bytes.len() - 1, bytes.len()),
                            )],
                            bytes[start..].to_vec(),
                        )
                            .into_response();
                    }
                    let bytes = bytes.clone();
                    let total = bytes.len();
                    let split = total / 2;
                    let (sender, receiver) =
                        tokio::sync::mpsc::channel::<Result<Vec<u8>, std::io::Error>>(1);
                    tokio::spawn(async move {
                        if sender.send(Ok(bytes[..split].to_vec())).await.is_err() {
                            return;
                        }
                        let _permit = gate.acquire().await.unwrap();
                        let _ = sender.send(Ok(bytes[split..].to_vec())).await;
                    });
                    return (
                        [(axum::http::header::CONTENT_LENGTH, total.to_string())],
                        axum::body::Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(
                            receiver,
                        )),
                    )
                        .into_response();
                }
                return bytes.clone().into_response();
            }
            let prefix = format!("/owner/gguf/resolve/{}/", "a".repeat(40));
            if let Some(bytes) = path.strip_prefix(&prefix).and_then(|name| files.get(name)) {
                if gate_primary && path.ends_with(".gguf") {
                    let _permit = gate.acquire().await.unwrap();
                }
                return bytes.clone().into_response();
            }
            axum::http::StatusCode::NOT_FOUND.into_response()
        }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}/", listener.local_addr().unwrap())
        .parse()
        .unwrap();
    let task = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    (
        super::HubClient {
            client: reqwest::Client::new(),
            endpoint,
        },
        trace,
        gate,
        task,
    )
}

#[cfg(test)]
pub(crate) async fn fixture_for_cleanup_capacity() -> (
    super::HubClient,
    std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    tokio::task::JoinHandle<()>,
) {
    let (client, trace, _, server) = fixture_with_transfer_gate(false, true).await;
    (client, trace, server)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn info(names: &[&str]) -> RepositoryInfo {
        RepositoryInfo {
            sha: "a".repeat(40),
            siblings: names
                .iter()
                .map(|n| super::super::RepositoryFile {
                    rfilename: (*n).into(),
                    size: Some(1),
                    lfs: None,
                })
                .collect(),
        }
    }
    #[test]
    fn quant_defaults_boundaries_and_explicit_failure() {
        let mut i = info(&[
            "model.BF16.gguf",
            "model.Q8_0.gguf",
            "model.q4_k_m.gguf",
            "mmproj-Q4_K_M.gguf",
        ]);
        assert_eq!(
            select(&mut i, None, None, &[], 100).unwrap().primary,
            ["model.q4_k_m.gguf"]
        );
        let mut i = info(&["model.BF16.gguf", "model.Q8_0.gguf"]);
        assert_eq!(
            select(&mut i, None, None, &[], 100).unwrap().primary,
            ["model.Q8_0.gguf"]
        );
        assert!(select(&mut info(&["model.BF16.gguf"]), Some("F16"), None, &[], 100).is_err());
        assert_eq!(
            select(
                &mut info(&["model.BF16.gguf"]),
                Some("bf16"),
                None,
                &[],
                100
            )
            .unwrap()
            .primary,
            ["model.BF16.gguf"]
        );
        assert_eq!(
            select(&mut info(&["model.F16.gguf"]), None, None, &[], 100)
                .unwrap()
                .primary,
            ["model.F16.gguf"]
        );
    }
    #[test]
    fn shards_are_complete_and_ordered() {
        let mut i = info(&[
            "x-Q4_K_M-00002-of-00002.gguf",
            "x-Q4_K_M-00001-of-00002.gguf",
        ]);
        assert_eq!(
            select(&mut i, None, None, &[], 100).unwrap().primary,
            [
                "x-Q4_K_M-00001-of-00002.gguf",
                "x-Q4_K_M-00002-of-00002.gguf"
            ]
        );
        assert!(
            select(
                &mut info(&["x-Q4_K_M-00001-of-00002.gguf"]),
                None,
                None,
                &[],
                100
            )
            .is_err()
        );
    }
    #[test]
    fn sidecar_directory_tag_distance_and_listing_order() {
        let mut i = info(&[
            "nested/model-Q4_K_M.gguf",
            "mmproj-Q4_K_M.gguf",
            "nested/mmproj-F16.gguf",
            "nested/mmproj-Q5_K_M.gguf",
            "nested/mmproj-Q3_K_M.gguf",
            "nested/child/mmproj-Q4_K_M.gguf",
            "nested/mtp-Q4_K_M.gguf",
            "nested/mtp-Q8_0.gguf",
        ]);
        let s = select(
            &mut i,
            Some("Q4_K_M"),
            None,
            &[SidecarKind::Mmproj, SidecarKind::Mtp],
            100,
        )
        .unwrap();
        assert_eq!(s.sidecars[0].files, ["nested/mmproj-Q5_K_M.gguf"]);
        assert_eq!(s.sidecars[1].files, ["nested/mtp-Q4_K_M.gguf"]);
    }

    #[test]
    fn all_sidecar_kinds_are_optional_and_unknown_names_are_actionable() {
        let mut i = info(&[
            "model-Q4_K_M.gguf",
            "mmproj-F16.gguf",
            "mtp-Q4_K_M.gguf",
            "dflash-Q4_K_M.gguf",
            "eagle3-Q4_K_M.gguf",
            "dspark-Q4_K_M.gguf",
        ]);
        let kinds = [
            SidecarKind::Mmproj,
            SidecarKind::Mtp,
            SidecarKind::Dflash,
            SidecarKind::Eagle3,
            SidecarKind::Dspark,
        ];
        let result = select(&mut i, None, None, &kinds, 100).unwrap();
        assert_eq!(
            result.sidecars.iter().map(|s| s.kind).collect::<Vec<_>>(),
            kinds
        );
        assert!(
            select(&mut info(&["model-Q4_K_M.gguf"]), None, None, &kinds, 100)
                .unwrap()
                .sidecars
                .is_empty()
        );
        let error = SidecarKind::parse("arbitrary").unwrap_err().to_string();
        assert!(error.contains("arbitrary") && error.contains("mmproj"));
    }
    #[test]
    fn unsafe_unselected_names_and_incomplete_sidecar_shards_reject() {
        assert!(
            select(
                &mut info(&["model-Q4_K_M.gguf", "../unselected-F16.gguf"]),
                None,
                None,
                &[],
                100
            )
            .is_err()
        );
        assert!(
            select(
                &mut info(&["model-Q4_K_M.gguf", "mmproj-F16-00001-of-00002.gguf"]),
                None,
                None,
                &[SidecarKind::Mmproj],
                100
            )
            .is_err()
        );
        assert!(
            select(
                &mut info(&["model-Q4_K_M.gguf", "model-Q4_K_M.gguf"]),
                None,
                None,
                &[],
                100
            )
            .is_err()
        );
    }
    #[test]
    fn draft_only_selection_follows_upstream_without_a_matching_primary() {
        for (kind, name) in [
            (SidecarKind::Mtp, "mtp-Q8_0.gguf"),
            (SidecarKind::Dflash, "dflash-Q8_0.gguf"),
            (SidecarKind::Eagle3, "eagle3-Q8_0.gguf"),
            (SidecarKind::Dspark, "dspark-Q8_0.gguf"),
        ] {
            for names in [vec![name], vec!["model-Q4_K_M.gguf", name]] {
                let mut i = info(&names);
                let result = select(
                    &mut i,
                    Some("Q8_0"),
                    None,
                    &[SidecarKind::Mmproj, kind],
                    100,
                )
                .unwrap();
                assert!(result.primary.is_empty());
                assert_eq!(result.sidecars.len(), 1);
                assert_eq!(result.sidecars[0].kind, kind);
                assert_eq!(result.sidecars[0].files, [name]);
                result
                    .validate(&result.names().into_iter().map(str::to_owned).collect())
                    .unwrap();
            }
        }
        assert!(
            select(
                &mut info(&["mmproj-Q8_0.gguf"]),
                Some("Q8_0"),
                None,
                &[SidecarKind::Mmproj],
                100
            )
            .is_err()
        );
        assert!(select(&mut info(&["mtp-Q8_0.gguf"]), Some("Q8_0"), None, &[], 100).is_err());
        assert!(
            select(
                &mut info(&["nested/mtp-Q8_0.gguf"]),
                Some("Q8_0"),
                None,
                &[SidecarKind::Mtp],
                100
            )
            .is_err()
        );
        let invalid = GgufArtifacts {
            resolved_sidecars: [SidecarKind::Mmproj].into_iter().collect(),
            primary: Vec::new(),
            sidecars: vec![SidecarArtifact {
                kind: SidecarKind::Mmproj,
                files: vec!["mmproj-Q8_0.gguf".into()],
            }],
        };
        assert!(
            invalid
                .validate(&["mmproj-Q8_0.gguf".into()].into_iter().collect())
                .is_err()
        );
    }
}
