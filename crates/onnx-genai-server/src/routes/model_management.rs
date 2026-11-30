//! llama-server cache download/delete protocol. Files stay in an operator-owned root.
use super::*;
use axum::extract::Query;
use serde_json::{Value, json};
#[derive(Deserialize)]
pub(crate) struct DownloadRequest {
    #[serde(default)]
    model: String,
    #[serde(default, deserialize_with = "optional_revision")]
    revision: Option<String>,
    #[serde(default)]
    sidecars: Option<Vec<String>>,
}
fn optional_revision<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    <String as serde::Deserialize>::deserialize(deserializer).map(Some)
}
#[derive(Deserialize)]
pub(crate) struct DeleteQuery {
    model: String,
    sidecar: Option<String>,
}
fn manager(state: &AppState) -> Result<&crate::model_management::ModelManager, ApiError> {
    state.model_manager.as_ref().ok_or_else(||ApiError{status:StatusCode::FORBIDDEN,kind:"feature_disabled",message:"model downloads and deletion are disabled; start nxrt serve with --model-cache-dir <operator-owned-directory> to enable them".into(),retry_after_secs: None, startup_context: false})
}
pub(crate) async fn download(
    State(state): State<AppState>,
    ApiJson(request): ApiJson<DownloadRequest>,
) -> Result<Json<Value>, ApiError> {
    let manager = manager(&state)?;
    let model = manager.request_from_wire(request.model, request.revision, request.sidecars)?;
    manager.start(model).await?;
    Ok(Json(json!({"success":true})))
}
pub(crate) async fn delete(
    State(state): State<AppState>,
    query: Result<Query<DeleteQuery>, axum::extract::rejection::QueryRejection>,
) -> Result<Json<Value>, ApiError> {
    let manager = manager(&state)?;
    let Query(query) = query.map_err(|error| {
        ApiError::invalid_request(format!(
            "invalid model deletion query: {error}; supply ?model=<model-id>"
        ))
    })?;
    if query.model.trim().is_empty() {
        return Err(ApiError::invalid_request(
            "model must be a non-empty query string; supply ?model=<model-id>",
        ));
    }
    if let Some(sidecar) = query.sidecar {
        let kind = crate::model_hub::SidecarKind::parse(&sidecar)
            .map_err(|error| ApiError::invalid_request(format!("{error:#}")))?;
        manager.delete_sidecar(&query.model, kind).await?;
    } else {
        manager.delete(&query.model).await?;
    }
    Ok(Json(json!({"success":true})))
}
