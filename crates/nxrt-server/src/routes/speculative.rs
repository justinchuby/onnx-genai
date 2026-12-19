//! Live speculative proposer-pool hot-switch endpoints and per-request parser.
//!
//! - `GET /v1/speculative[?model=<id>]` returns the active strategy, loaded
//!   sidecars, available hot-switch modes, and live acceptance telemetry.
//! - `POST /v1/speculative` switches the default strategy (`action="switch"`),
//!   hot-attaches a sidecar GGUF (`action="attach"`), or detaches a sidecar
//!   (`action="detach"`) with zero trunk reload.
//! - Also parses per-request `"speculative": {"type": "...", "draft_max": N}`
//!   and Open WebUI `@<alias>` model suffixes (`qwen4@plain`, `qwen4@mtp`,
//!   `qwen4@ngram`, `qwen4@dflash2`, `qwen4@dmtp`, `qwen4@eagle3`).

use std::path::PathBuf;

use axum::{
    Json,
    extract::{Query, State},
};
use nxrt_engine::{SpeculativePoolStatus, SpeculativeSidecarKind};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::*;
use crate::driver::SpeculativeControlOp;

pub(crate) use nxrt_serving::prompt::parse_speculative_mode;
/// If `body["model"]` carries a recognized `@<alias>` suffix (e.g.
/// `qwen4@mtp`, `qwen4@plain`, `qwen4@ngram`), rewrite `body["model"]` to the
/// base model id and populate `body["speculative"]` when not already set.
pub(crate) fn rewrite_model_speculative_alias(body: &mut Map<String, Value>) {
    let Some(model_str) = body.get("model").and_then(Value::as_str).map(str::to_owned) else {
        return;
    };
    let Some((base, alias)) = model_str.rsplit_once('@') else {
        return;
    };
    if base.is_empty() {
        return;
    }
    let mapped = match alias.to_ascii_lowercase().as_str() {
        "plain" | "none" => Some("plain"),
        "mtp" => Some("mtp"),
        "dflash2" | "dflash" => Some("dflash2"),
        "dmtp" => Some("dmtp"),
        "eagle3" => Some("eagle3"),
        "ngram" | "ngram-simple" => Some("ngram-simple"),
        "lookup" | "prompt-lookup" => Some("prompt-lookup"),
        _ => None,
    };
    if let Some(kind) = mapped {
        body.insert("model".into(), Value::String(base.to_owned()));
        if !body.contains_key("speculative") {
            body.insert("speculative".into(), json!({ "type": kind }));
        }
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct SpeculativeQuery {
    #[serde(default)]
    pub(crate) model: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct SpeculativeEndpointResponse {
    pub(crate) model: String,
    #[serde(flatten)]
    pub(crate) status: SpeculativePoolStatus,
}

#[derive(Debug, Deserialize)]
pub(crate) struct SpeculativeControlRequest {
    #[serde(default)]
    pub(crate) model: Option<String>,
    /// `"switch"` (default), `"attach"`, or `"detach"`.
    #[serde(default = "default_action")]
    pub(crate) action: String,
    #[serde(rename = "type", default)]
    pub(crate) kind: Option<String>,
    #[serde(default)]
    pub(crate) draft_max: Option<usize>,
    #[serde(default)]
    pub(crate) ngram_n: Option<u16>,
    #[serde(default)]
    pub(crate) path: Option<PathBuf>,
    /// When `true` on `action="attach"`, immediately switch the active strategy
    /// to the newly attached sidecar using `draft_max` (or its default width).
    #[serde(default)]
    pub(crate) activate: bool,
}

fn default_action() -> String {
    "switch".to_owned()
}

fn parse_sidecar_kind(name: &str) -> Result<SpeculativeSidecarKind, ApiError> {
    match name.trim().to_ascii_lowercase().as_str() {
        "mtp" | "qwen4-mtp" => Ok(SpeculativeSidecarKind::Mtp),
        "dflash2" | "dflash" => Ok(SpeculativeSidecarKind::Dflash2),
        "eagle3" | "eagle" => Ok(SpeculativeSidecarKind::Eagle3),
        other => Err(ApiError::invalid_request(format!(
            "unknown sidecar type {other:?}; expected mtp, dflash2, or eagle3"
        ))),
    }
}

async fn resolve_target_handle(
    state: &AppState,
    requested_model: Option<&str>,
) -> Result<(String, Arc<ModelHandle>), ApiError> {
    let model_id = match requested_model {
        Some(m) if !m.trim().is_empty() => m.trim().to_owned(),
        _ => state
            .registry
            .default_id()
            .map_err(map_registry_error)?
            .ok_or_else(|| ApiError::not_found("no default model is loaded"))?,
    };
    let handle = state
        .registry
        .lookup_loaded(&model_id)
        .map_err(map_registry_error)?
        .ok_or_else(|| ApiError::not_found(format!("model '{model_id}' is not loaded")))?;
    Ok((model_id, handle))
}

/// Redact full server-local sidecar filesystem paths to filenames when model
/// management / admin endpoints are disabled.
fn sanitize_pool_status(
    mut status: SpeculativePoolStatus,
    expose_paths: bool,
) -> SpeculativePoolStatus {
    if !expose_paths {
        for sidecar in &mut status.loaded_sidecars {
            if let Some(name) = std::path::Path::new(&sidecar.path)
                .file_name()
                .and_then(|s| s.to_str())
            {
                sidecar.path = name.to_owned();
            }
        }
    }
    status
}

pub(crate) async fn get_speculative(
    State(state): State<AppState>,
    Query(query): Query<SpeculativeQuery>,
) -> Result<Json<SpeculativeEndpointResponse>, ApiError> {
    let (model, handle) = resolve_target_handle(&state, query.model.as_deref()).await?;
    let status = handle
        .engine
        .speculative_control(SpeculativeControlOp::Status)
        .await
        .map_err(|e| ApiError::internal(format!("query speculative status failed: {e:#}")))?;
    let expose_paths =
        state.config.enable_admin_endpoints || state.config.enable_model_management_endpoints;
    Ok(Json(SpeculativeEndpointResponse {
        model,
        status: sanitize_pool_status(status, expose_paths),
    }))
}

pub(crate) async fn post_speculative(
    State(state): State<AppState>,
    ApiJson(req): ApiJson<SpeculativeControlRequest>,
) -> Result<Json<SpeculativeEndpointResponse>, ApiError> {
    let (model, handle) = resolve_target_handle(&state, req.model.as_deref()).await?;
    let op = match req.action.trim().to_ascii_lowercase().as_str() {
        "status" => SpeculativeControlOp::Status,
        "switch" => {
            let kind = req.kind.as_deref().ok_or_else(|| {
                ApiError::invalid_request(
                    "POST /v1/speculative action=\"switch\" requires \"type\" (e.g. \"mtp\", \"plain\", \"ngram-simple\")",
                )
            })?;
            let mode = parse_speculative_mode(kind, req.draft_max, req.ngram_n)?;
            SpeculativeControlOp::Switch(mode)
        }
        "attach" => {
            let kind_str = req.kind.as_deref().ok_or_else(|| {
                ApiError::invalid_request(
                    "POST /v1/speculative action=\"attach\" requires \"type\" (\"mtp\", \"dflash2\", or \"eagle3\")",
                )
            })?;
            let kind = parse_sidecar_kind(kind_str)?;
            let path = req.path.ok_or_else(|| {
                ApiError::invalid_request(
                    "POST /v1/speculative action=\"attach\" requires \"path\" to the sidecar GGUF file",
                )
            })?;
            let activate = if req.activate {
                Some(parse_speculative_mode(
                    kind_str,
                    req.draft_max,
                    req.ngram_n,
                )?)
            } else {
                None
            };
            SpeculativeControlOp::Attach {
                kind,
                path,
                activate,
            }
        }
        "detach" => {
            let kind_str = req.kind.as_deref().ok_or_else(|| {
                ApiError::invalid_request(
                    "POST /v1/speculative action=\"detach\" requires \"type\" (\"mtp\", \"dflash2\", or \"eagle3\")",
                )
            })?;
            let kind = parse_sidecar_kind(kind_str)?;
            SpeculativeControlOp::Detach { kind }
        }
        other => {
            return Err(ApiError::invalid_request(format!(
                "unknown speculative action {other:?}; expected switch, attach, detach, or status"
            )));
        }
    };
    let status = handle
        .engine
        .speculative_control(op)
        .await
        .map_err(|e| ApiError::invalid_request(format!("speculative control failed: {e:#}")))?;
    Ok(Json(SpeculativeEndpointResponse { model, status }))
}
