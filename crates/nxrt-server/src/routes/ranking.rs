//! Native Jina/TEI reranking over declared text/image-pair workflows.
use super::*;
use nxrt_serving::ranking::{Item, Ranking};
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RerankRequest {
    #[serde(default)]
    model: String,
    query: Value,
    #[serde(default)]
    documents: Option<Vec<Value>>,
    #[serde(default)]
    texts: Option<Vec<Value>>,
    #[serde(default)]
    top_n: Option<usize>,
    #[serde(default)]
    return_text: bool,
}
fn item(item: Value, field: &str) -> Result<Item, ApiError> {
    if let Value::String(text) = item {
        return Ok(Item {
            text,
            images: Vec::new(),
        });
    }
    let Value::Object(mut object) = item else {
        return Err(ApiError::invalid_request(format!(
            "{field} must be text or an object with text and optional image fields"
        )));
    };
    let text = match object.remove("text") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text,
        Some(Value::Array(parts)) => parts
            .into_iter()
            .enumerate()
            .map(|(index, part)| {
                part.as_str().map(str::to_owned).ok_or_else(|| {
                    ApiError::invalid_request(format!("{field}.text[{index}] must be a string"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?
            .concat(),
        Some(_) => {
            return Err(ApiError::invalid_request(format!(
                "{field}.text must be a string or string array"
            )));
        }
    };
    let images = match object.remove("image") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(image)) => vec![image],
        Some(Value::Array(images)) => images.into_iter().enumerate().map(|(index,image)| {
            image.as_str().map(str::to_owned).ok_or_else(|| ApiError::invalid_request(format!("{field}.image[{index}] must be an HTTP(S) URL, image data URI or raw base64 string")))
        }).collect::<Result<Vec<_>,_>>()?,
        Some(_) => return Err(ApiError::invalid_request(format!("{field}.image must be an image string or ordered array of image strings"))),
    };
    if !object.is_empty() {
        return Err(ApiError::invalid_request(format!(
            "{field} contains unsupported fields {:?}; use text and image (video/fps/max_frames are not reranking inputs)",
            object.keys().collect::<Vec<_>>()
        )));
    }
    Ok(Item { text, images })
}

pub(crate) async fn rerank(
    State(state): State<AppState>,
    ApiJson(request): ApiJson<RerankRequest>,
) -> Result<Json<Value>, ApiError> {
    let tei = request.texts.is_some();
    // Upstream selects response shape from texts, while documents takes input
    // precedence when both keys are present.
    let documents = request.documents.or(request.texts).ok_or_else(|| {
        ApiError::invalid_request(
            "documents or texts must provide a nonempty reranking input array",
        )
    })?;
    if documents.is_empty() || documents.len() > state.runtime.config.max_rerank_documents.get() {
        return Err(ApiError::invalid_request(format!(
            "documents/texts must contain 1..={} items; split larger requests or raise --max-rerank-documents",
            state.runtime.config.max_rerank_documents
        )));
    }
    let query = item(request.query, "query")?;
    let documents = documents
        .into_iter()
        .enumerate()
        .map(|(index, value)| item(value, &format!("documents[{index}]")))
        .collect::<Result<Vec<_>, _>>()?;
    let handle = resolve_model(&state.registry, &request.model).await?;
    let Ranking {
        ranked,
        prompt_tokens,
    } = nxrt_serving::ranking::rerank(
        &handle,
        &state.runtime.config,
        &query,
        &documents,
        request.top_n,
    )
    .await?;
    let rows = ranked
        .into_iter()
        .map(|(index, score)| {
            if tei {
                let mut row = json!({"index":index,"score":score});
                if request.return_text {
                    row["text"] = json!(documents[index].text);
                }
                row
            } else {
                json!({"index":index,"relevance_score":score})
            }
        })
        .collect::<Vec<_>>();
    Ok(Json(if tei {
        json!(rows)
    } else {
        json!({"model":if request.model.is_empty(){&handle.id}else{&request.model},"object":"list","usage":{"prompt_tokens":prompt_tokens,"total_tokens":prompt_tokens},"results":rows})
    }))
}
