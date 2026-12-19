#[cfg(test)]
use crate::registry::ModelHandle;
use crate::{
    AppState,
    routes::{ApiError, ApiJson},
};
use axum::{Json, extract::State};
pub(crate) use nxrt_serving::completion_control::*;
use serde::Deserialize;
use serde_json::Value;
#[cfg(test)]
use serde_json::json;

#[derive(Deserialize)]
pub(crate) struct ControlRequest {
    id: String,
    action: String,
    model: Option<String>,
}
pub(crate) async fn control(
    State(state): State<AppState>,
    ApiJson(request): ApiJson<ControlRequest>,
) -> Result<Json<Value>, ApiError> {
    if request.action != "reasoning_end" {
        return Err(ApiError::invalid_request(format!(
            "unsupported control action {:?}; use action=reasoning_end",
            request.action
        )));
    }
    if request.id.is_empty() {
        return Err(ApiError::invalid_request(
            "control id must be a nonempty live completion identifier",
        ));
    }
    let is_router = state.registry.is_router().map_err(|error| {
        ApiError::internal(format!("inspect model catalogue for reasoning control: {error}; restart the server to restore the registry"))
    })?;
    let model = if is_router {
        let model = request.model.as_deref().filter(|model| !model.trim().is_empty())
            .ok_or_else(|| ApiError::invalid_request("control model is required in router mode; send the configured model id with id and action=reasoning_end"))?;
        if !state.registry.contains_available(model).map_err(|error| ApiError::internal(format!("resolve reasoning control model {model:?}: {error}; restart the server to restore the registry")))? {
            return Err(ApiError::not_found(format!("reasoning control model {model:?} is not configured; choose an id from GET /v1/models")));
        }
        Some(model)
    } else {
        None
    };
    state
        .completion_controls
        .end_reasoning(&request.id, model)
        .map(Json)
        .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn canonical_control_routes_model_scopes_without_loading_idle_models()
    -> anyhow::Result<()> {
        use nxrt_engine::{
            GenerateOptions, GeneratePrompt, GenerateRequest, ToolCallPolicy,
            logits::LogitBias,
            reasoning::{ReasoningBudget, ReasoningBudgetSpec},
        };
        use tower::ServiceExt;
        let fixture =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let specs = ["model-a", "model-b", "idle-model"].map(|id| crate::ModelSpec {
            preset: None,
            package_variant: None,
            id: id.into(),
            path: fixture.clone().into(),
            eager: id != "idle-model",
            warmup: false,
            pinned: false,
        });
        let state =
            crate::AppState::load_from_specs(specs.to_vec(), crate::ServerConfig::default())?;
        let handle = state.registry.lookup_loaded("model-a")?.unwrap();
        let budget = ReasoningBudget::resolve(
            &handle.tokenizer,
            ReasoningBudgetSpec {
                start_sequences: Vec::new(),
                initially_active: true,
                end_sequences: vec![vec![23]],
                forced_tokens: vec![23],
                prefix_tokens: Vec::new(),
                max_tokens: None,
            },
        )?;
        let _owner = state
            .completion_controls
            .register(
                "chatcmpl-a",
                ActiveCompletion::new(&handle, Some(budget.control())),
            )
            .unwrap();
        let router = crate::app(state.clone());
        async fn control(router: axum::Router, body: Value) -> (axum::http::StatusCode, Value) {
            let response = router
                .oneshot(
                    axum::http::Request::post("/v1/chat/completions/control")
                        .header("content-type", "application/json")
                        .body(axum::body::Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
                .await
                .unwrap();
            (status, serde_json::from_slice(&body).unwrap())
        }
        for model in [Value::Null, json!(""), json!(" ")] {
            let (status, body) = control(
                router.clone(),
                json!({"id":"chatcmpl-a","action":"reasoning_end","model":model}),
            )
            .await;
            assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{body}");
            assert!(
                body["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("model is required in router mode")
            );
        }
        let (status, body) = control(
            router.clone(),
            json!({"id":"chatcmpl-a","action":"reasoning_end","model":"unknown-model"}),
        )
        .await;
        assert_eq!(status, axum::http::StatusCode::NOT_FOUND);
        let error = body["error"]["message"].as_str().unwrap();
        assert!(error.contains("unknown-model") && error.contains("/v1/models"));
        for model in ["model-b", "idle-model"] {
            let (status, body) = control(
                router.clone(),
                json!({"id":"chatcmpl-a","action":"reasoning_end","model":model}),
            )
            .await;
            assert_eq!(status, axum::http::StatusCode::OK);
            assert_eq!(body["success"], false);
        }
        assert!(
            state.registry.lookup_loaded("idle-model")?.is_none(),
            "control must not autoload an idle model"
        );
        async fn sample(handle: &ModelHandle, budget: ReasoningBudget) -> nxrt_engine::TokenIds {
            let mut options = GenerateOptions {
                greedy: true,
                max_new_tokens: 2,
                stop_on_eos: false,
                reasoning_budget: Some(budget),
                ..Default::default()
            };
            options.logit_bias.insert(4, LogitBias::Add(1000.0));
            let generation = handle
                .engine
                .submit_generation(
                    None,
                    GenerateRequest {
                        prompt: GeneratePrompt::TokenIds(vec![4]),
                        options,
                    },
                    ToolCallPolicy::Disabled,
                    None,
                    crate::driver::GenerationDelivery::Buffered,
                    None,
                )
                .await
                .unwrap();
            generation.admission.await.unwrap().unwrap();
            let mut events = generation.events;
            loop {
                match events.recv().await.unwrap() {
                    crate::driver::DriverEvent::Finished(result) => return result.token_ids,
                    crate::driver::DriverEvent::Error(error) => panic!("{error:?}"),
                    _ => {}
                }
            }
        }
        // Wrong-model controls must not mutate the real model-a sampler signal.
        assert_eq!(sample(&handle, budget.clone()).await, [4, 4]);
        let (status, body) = control(
            router.clone(),
            json!({"id":"chatcmpl-a","action":"reasoning_end","model":"model-a"}),
        )
        .await;
        assert_eq!(status, axum::http::StatusCode::OK);
        assert_eq!(body["success"], true);
        assert_eq!(sample(&handle, budget).await, [23, 4]);
        let response = router
            .clone()
            .oneshot(axum::http::Request::post("/control").body(axum::body::Body::empty())?)
            .await?;
        assert_eq!(response.status(), axum::http::StatusCode::NOT_FOUND);
        state.registry.poison_for_test();
        let (status, body) = control(
            router,
            json!({"id":"chatcmpl-a","action":"reasoning_end","model":"model-a"}),
        )
        .await;
        assert_eq!(status, axum::http::StatusCode::INTERNAL_SERVER_ERROR);
        let error = body["error"]["message"].as_str().unwrap();
        assert!(
            error.contains("inspect model catalogue")
                && error.contains("registry lock poisoned")
                && error.contains("restart the server")
        );
        Ok(())
    }
}
