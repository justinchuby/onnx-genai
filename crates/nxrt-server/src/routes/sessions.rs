use super::*;
use nxrt_serving::conversation;
pub(crate) async fn create_session(
    State(state): State<AppState>,
) -> Result<Json<SessionResponse>, ApiError> {
    let id = conversation::create_session(&state.runtime).await?;
    Ok(Json(SessionResponse {
        id,
        object: "session",
    }))
}
pub(crate) async fn fork_session(
    State(state): State<AppState>,
    AxumPath(source_id): AxumPath<String>,
    ApiJson(request): ApiJson<SessionForkRequest>,
) -> Result<Json<SessionResponse>, ApiError> {
    let id = conversation::fork_session(
        &state.runtime,
        &source_id,
        nxrt_engine::SessionPosition::new(request.position),
    )
    .await?;
    Ok(Json(SessionResponse {
        id,
        object: "session",
    }))
}
pub(crate) async fn delete_session(
    State(state): State<AppState>,
    AxumPath(client_id): AxumPath<String>,
) -> Result<StatusCode, ApiError> {
    conversation::delete_session(&state.runtime, &client_id).await?;
    Ok(StatusCode::NO_CONTENT)
}
impl From<conversation::ConversationError> for ApiError {
    fn from(value: conversation::ConversationError) -> Self {
        use conversation::ConversationError::*;
        match value {
            Input(e) => e.into(),
            Submission(e) => map_generate_submit_error(e),
            Registry(e) => map_registry_error(e),
            Session(e) => session_registry_failure(e),
            Package(e) => package_execution_failure(e),
            Create(e) => session_create_failure(e),
            Fork(e) => session_fork_failure(e),
            Close(id, e) => session_close_failure(&id, e),
            Internal(s) => Self::internal(s),
            Conflict(s) => Self::conflict(s),
            NotFound(s) => Self::not_found(s),
            Unavailable(s) => Self::unavailable(s),
            Invalid(s) => Self::invalid_request(s),
        }
    }
}
