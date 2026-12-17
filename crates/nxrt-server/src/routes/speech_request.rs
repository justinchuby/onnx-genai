//! Speech JSON and multipart text bodies share one typed request boundary.
//! This restores wire scalar types; model capabilities still decide which
//! synthesis controls are supported. Uploaded voice references are not ignored.
use super::{ApiError, ApiJson};
use axum::{
    extract::{FromRequest, Multipart, Request, multipart::MultipartError},
    http::{StatusCode, header},
};
use serde_json::{Map, Number, Value};

pub(crate) struct SpeechRequestBody(pub(crate) Map<String, Value>);

fn multipart_error(error: MultipartError) -> ApiError {
    if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
        ApiError::payload_too_large(error.body_text())
    } else {
        ApiError::invalid_request(format!(
            "invalid speech multipart form: {error}; send named text fields with a complete multipart boundary"
        ))
    }
}

impl<S: Send + Sync> FromRequest<S> for SpeechRequestBody {
    type Rejection = ApiError;

    async fn from_request(request: Request, state: &S) -> Result<Self, Self::Rejection> {
        let multipart = request
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.split(';').next())
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("multipart/form-data"));
        let mut body = if multipart {
            let mut fields = Multipart::from_request(request, state)
                .await
                .map_err(|error| {
                    ApiError::invalid_request(format!(
                        "invalid speech multipart headers: {error}; supply Content-Type multipart/form-data with its boundary"
                    ))
                })?;
            let mut body = Map::new();
            while let Some(field) = fields.next_field().await.map_err(multipart_error)? {
                let name = field
                    .name()
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| {
                        ApiError::invalid_request("speech multipart fields require a nonempty name")
                    })?
                    .to_owned();
                if field.file_name().is_some() {
                    return Err(ApiError::invalid_request(format!(
                        "speech multipart file field {name:?} is not supported by this text-assembly endpoint; send text in input/prompt, or use a speech contract exposing reference-audio conditioning"
                    )));
                }
                let bytes = field.bytes().await.map_err(|error| {
                    let message = format!("speech multipart field {name:?}: {}", error.body_text());
                    if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
                        ApiError::payload_too_large(message)
                    } else {
                        ApiError::invalid_request(format!(
                            "{message}; send a complete text field and multipart boundary"
                        ))
                    }
                })?;
                // JSON and form speech text both use strict UTF-8. Do not let
                // Multer's text/charset replacement silently alter the prompt.
                let text = std::str::from_utf8(&bytes).map_err(|error| {
                    ApiError::invalid_request(format!(
                        "speech multipart field {name:?} is not UTF-8 at byte {}; encode text fields as UTF-8 rather than relying on charset replacement",
                        error.valid_up_to()
                    ))
                })?;
                let value = Value::String(text.to_owned());
                match body.entry(name) {
                    serde_json::map::Entry::Vacant(entry) => {
                        entry.insert(value);
                    }
                    serde_json::map::Entry::Occupied(mut entry) => match entry.get_mut() {
                        Value::Array(values) => values.push(value),
                        previous => {
                            let first = std::mem::replace(previous, Value::Null);
                            *previous = Value::Array(vec![first, value]);
                        }
                    },
                }
            }
            body
        } else {
            let ApiJson(body) = ApiJson::<Map<String, Value>>::from_request(request, state).await?;
            body
        };
        normalize_scalars(&mut body)?;
        Ok(Self(body))
    }
}

/// The upstream TTS body parser restores these numeric/boolean fields even
/// when their string representation arrived in JSON rather than a form.
/// Parsing is whole-value and finite: malformed suffixes or NaN never become
/// silently accepted partial numbers. Ordinary text and unknown fields remain
/// untouched for the endpoint's existing capability/unknown-field validation.
fn normalize_scalars(body: &mut Map<String, Value>) -> Result<(), ApiError> {
    for key in ["top_k", "n_predict", "max_tokens", "flow_steps"] {
        if let Some(Value::String(text)) = body.get(key) {
            let value = text.trim().parse::<i64>().map_err(|_| {
                ApiError::invalid_request(format!(
                    "speech field {key:?} must contain a complete signed 64-bit integer"
                ))
            })?;
            body.insert(key.into(), value.into());
        }
    }
    if let Some(Value::String(text)) = body.get("seed") {
        let text = text.trim();
        let value = if text == "-1" {
            Value::from(-1)
        } else {
            Value::from(text.parse::<u64>().map_err(|_| {
                ApiError::invalid_request(
                    "speech seed must be -1, a non-negative u64 integer, or null",
                )
            })?)
        };
        body.insert("seed".into(), value);
    }
    // This nxrt field counts declared workflow units, not backbone tokens.
    if let Some(Value::String(text)) = body.get("max_output_units") {
        let value = text.trim().parse::<u64>().map_err(|_| {
            ApiError::invalid_request(
                "speech field 'max_output_units' must contain a complete non-negative integer; its positive model limit is checked by the speech contract",
            )
        })?;
        body.insert("max_output_units".into(), value.into());
    }
    for key in [
        "top_p",
        "temperature",
        "repeat_penalty",
        "repetition_penalty",
        "speed",
        "loudness",
        "cfg_scale",
    ] {
        // Canonical non-null values shadow the alias before parsing it.
        // A malformed unused alias must not reject a valid canonical request.
        if key == "repetition_penalty"
            && body
                .get("repeat_penalty")
                .is_some_and(|value| !value.is_null())
        {
            continue;
        }
        if let Some(Value::String(text)) = body.get(key) {
            let value = text
                .trim()
                .parse::<f32>()
                .ok()
                .filter(|value| value.is_finite())
                .and_then(|value| Number::from_f64(f64::from(value)))
                .ok_or_else(|| {
                    ApiError::invalid_request(format!(
                        "speech field {key:?} must contain a complete finite floating-point number"
                    ))
                })?;
            body.insert(key.into(), Value::Number(value));
        }
    }
    for key in ["stream", "raw_prompt"] {
        if let Some(Value::String(text)) = body.get(key) {
            let value = text.trim().parse::<bool>().map_err(|_| {
                ApiError::invalid_request(format!("speech field {key:?} must be true or false"))
            })?;
            body.insert(key.into(), Value::Bool(value));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Json, Router,
        body::{Body, to_bytes},
        extract::DefaultBodyLimit,
        routing::post,
    };
    use serde_json::json;
    use tower::ServiceExt;

    fn app(limit: usize) -> Router {
        Router::new()
            .route(
                "/",
                post(|SpeechRequestBody(body): SpeechRequestBody| async move { Json(body) }),
            )
            .layer(DefaultBodyLimit::max(limit))
    }
    fn form(fields: &[(&str, &str)]) -> String {
        let mut body = String::new();
        for (key, value) in fields {
            body += &format!(
                "--speech-boundary\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n"
            );
        }
        body + "--speech-boundary--\r\n"
    }
    #[tokio::test]
    async fn speech_body_multipart_and_json_restore_scalars_without_converting_text() {
        let fields = [
            ("input", "1.25"),
            ("stream", "false"),
            ("raw_prompt", "true"),
            ("max_output_units", "2"),
            ("seed", "-1"),
            ("speed", " 1.0 "),
            ("repetition_penalty", "1.25"),
        ];
        let strings: Map<String, Value> = fields
            .iter()
            .map(|(key, value)| ((*key).into(), json!(value)))
            .collect();
        let mut actual = Vec::new();
        for (content_type, body) in [
            (
                "multipart/form-data; boundary=speech-boundary",
                form(&fields),
            ),
            ("application/json", serde_json::to_string(&strings).unwrap()),
        ] {
            let response = app(8192)
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/")
                        .header(header::CONTENT_TYPE, content_type)
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            actual.push(
                serde_json::from_slice::<Value>(
                    &to_bytes(response.into_body(), 8192).await.unwrap(),
                )
                .unwrap(),
            );
        }
        let mut shadowed = json!({"repeat_penalty":"1.25","repetition_penalty":"invalid"})
            .as_object()
            .unwrap()
            .clone();
        normalize_scalars(&mut shadowed).unwrap();
        assert_eq!(shadowed["repeat_penalty"], json!(1.25));
        assert_eq!(shadowed["repetition_penalty"], json!("invalid"));
        let mut fallback = json!({"repeat_penalty":null,"repetition_penalty":"1.25"})
            .as_object()
            .unwrap()
            .clone();
        normalize_scalars(&mut fallback).unwrap();
        assert_eq!(fallback["repetition_penalty"], json!(1.25));
        assert_eq!(actual[0], actual[1]);
        assert_eq!(
            actual[0],
            json!({"input":"1.25","stream":false,"raw_prompt":true,"max_output_units":2,"seed":-1,"speed":1.0,"repetition_penalty":1.25})
        );
    }
    #[tokio::test]
    async fn speech_body_preserves_duplicates_and_rejects_bad_scalars_files_and_oversized_forms() {
        let response = app(8192)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/")
                    .header(
                        header::CONTENT_TYPE,
                        "multipart/form-data; boundary=speech-boundary",
                    )
                    .body(Body::from(form(&[("input", "first"), ("input", "second")])))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 8192).await.unwrap()).unwrap();
        assert_eq!(body["input"], json!(["first", "second"]));
        for (field, value) in [
            ("speed", "NaN"),
            ("speed", "1garbage"),
            ("stream", "truthy"),
            ("seed", "18446744073709551616"),
        ] {
            let response = app(8192)
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/")
                        .header(
                            header::CONTENT_TYPE,
                            "multipart/form-data; boundary=speech-boundary",
                        )
                        .body(Body::from(form(&[(field, value)])))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let body: Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 8192).await.unwrap())
                    .unwrap();
            assert!(body["error"]["message"].as_str().unwrap().contains(field));
        }
        let file = "--speech-boundary\r\nContent-Disposition: form-data; name=\"speaker_ref\"; filename=\"voice.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n--speech-boundary--\r\n";
        let response = app(8192)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/")
                    .header(
                        header::CONTENT_TYPE,
                        "multipart/form-data; boundary=speech-boundary",
                    )
                    .body(Body::from(file))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 8192).await.unwrap()).unwrap();
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("speaker_ref")
        );
        let response = app(128)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/")
                    .header(
                        header::CONTENT_TYPE,
                        "multipart/form-data; boundary=speech-boundary",
                    )
                    .body(Body::from(form(&[("input", &"x".repeat(1024))])))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let mut invalid_utf8 = b"--speech-boundary\r\nContent-Disposition: form-data; name=\"input\"\r\nContent-Type: text/plain; charset=iso-8859-1\r\n\r\n".to_vec();
        invalid_utf8.push(0xff);
        invalid_utf8.extend_from_slice(b"\r\n--speech-boundary--\r\n");
        for (bytes, diagnostic) in [
            (invalid_utf8, "UTF-8"),
            (b"--speech-boundary\r\nContent-Disposition: form-data; name=\"input\"\r\n\r\ntruncated".to_vec(), "input"),
        ] {
            let response = app(8192).oneshot(Request::builder().method("POST").uri("/")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=speech-boundary")
                .body(Body::from(bytes)).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let error: Value = serde_json::from_slice(&to_bytes(response.into_body(),8192).await.unwrap()).unwrap();
            let message = error["error"]["message"].as_str().unwrap();
            assert!(message.contains("input") && message.contains(diagnostic), "{message}");
        }
    }
}
