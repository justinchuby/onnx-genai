//! Bind shared artifact selection to an admitted immutable Hub listing.
use super::{RepositoryInfo, valid_file};
use anyhow::{Context, ensure};
use nxrt_model_io::gguf_catalog::{GgufArtifacts, SidecarKind, select_gguf_artifacts};
use std::collections::BTreeSet;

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
    let mut names = Vec::with_capacity(info.siblings.len());
    let mut explicit_index = None;
    for (index, file) in info.siblings.iter().enumerate() {
        let name = file.rfilename.as_str();
        ensure!(
            valid_file(name) && seen.insert(name),
            "Hub file {name:?} has an unsafe or duplicate path; repair the repository"
        );
        if explicit_file == Some(name) {
            explicit_index = Some(index);
        }
        names.push(name);
    }
    if let Some(path) = explicit_file {
        explicit_index.with_context(|| format!("hf-file {path:?} does not exist at commit {}; copy an exact case-sensitive repository path; quant fallback is disabled for explicit files", info.sha))?;
    }
    let result = select_gguf_artifacts(&names, tag, explicit_index, requested)?;
    let selected = result.names();
    info.siblings
        .retain(|f| selected.contains(f.rfilename.as_str()));
    Ok(result)
}

#[cfg(any(test, feature = "test-support"))]
pub async fn fixture() -> (
    super::HubClient,
    std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    tokio::task::JoinHandle<()>,
) {
    let (client, trace, _, server) = fixture_with_unrelated_transfer().await;
    (client, trace, server)
}
#[cfg(any(test, feature = "test-support"))]
pub async fn fixture_with_unrelated_transfer() -> (
    super::HubClient,
    std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    std::sync::Arc<tokio::sync::Semaphore>,
    tokio::task::JoinHandle<()>,
) {
    fixture_with_transfer_gate(false, false).await
}
#[cfg(any(test, feature = "test-support"))]
pub async fn fixture_with_related_transfer() -> (
    super::HubClient,
    std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    std::sync::Arc<tokio::sync::Semaphore>,
    tokio::task::JoinHandle<()>,
) {
    fixture_with_transfer_gate(true, false).await
}
#[cfg(any(test, feature = "test-support"))]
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

#[cfg(any(test, feature = "test-support"))]
pub async fn fixture_for_cleanup_capacity() -> (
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
    use nxrt_model_io::gguf_catalog::SidecarArtifact;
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
