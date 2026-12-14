//! Wire reasoning controls lowered through explicit tokenizer/channel contracts.
use crate::types::ChatCompletionRequest;
use anyhow::{Context, ensure};
use onnx_genai_engine::{
    GenerateOptions,
    config::GenerateConstraint,
    reasoning::{ReasoningBudget, ReasoningBudgetSpec},
    response_template::{ReasoningBoundary, ResponseTemplate},
};
use onnx_genai_model_io::{TokenizationOptions, Tokenizer};
use serde::Deserialize;
use std::sync::Arc;

const FIELDS: &[&str] = &[
    "reasoning_budget_tokens",
    "thinking_budget_tokens",
    "reasoning_budget_start_tag",
    "reasoning_budget_end_tags",
    "reasoning_budget_end_tag",
    "reasoning_budget_message",
    "reasoning_control",
    "generation_prompt",
];

#[derive(Default, Deserialize)]
pub(crate) struct ReasoningRequest {
    reasoning_budget_tokens: Option<i64>,
    thinking_budget_tokens: Option<i64>,
    reasoning_budget_start_tag: Option<String>,
    reasoning_budget_end_tags: Option<Vec<String>>,
    reasoning_budget_end_tag: Option<String>,
    #[serde(default)]
    reasoning_budget_message: Option<String>,
    #[serde(default)]
    pub(crate) reasoning_control: bool,
    generation_prompt: Option<String>,
}
/// The upstream chat wrapper normalizes -1 and injects its operator message.
/// Raw/legacy schema requests instead preserve explicit -1 and message absence.
#[derive(Clone, Copy)]
pub(crate) enum DefaultsContext {
    Chat,
    Raw,
}

pub(crate) enum BudgetContext<'a> {
    Raw,
    Chat {
        template: Option<&'a Arc<ResponseTemplate>>,
        prompt: &'a str,
    },
}
impl ReasoningRequest {
    pub(crate) fn is_field(name: &str) -> bool {
        FIELDS.contains(&name)
    }
    pub(crate) fn extract(request: &ChatCompletionRequest) -> anyhow::Result<Self> {
        let fields = request
            .extensions
            .iter()
            .filter(|(name, _)| Self::is_field(name))
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect::<serde_json::Map<_, _>>();
        let parsed:Self=serde_path_to_error::deserialize(serde_json::Value::Object(fields))
            .context("parse reasoning controls; supply integer budgets, text delimiters and a boolean reasoning_control")?;
        for (name, value) in [
            ("reasoning_budget_tokens", parsed.reasoning_budget_tokens),
            ("thinking_budget_tokens", parsed.thinking_budget_tokens),
        ] {
            if let Some(value) = value {
                ensure!(
                    (-1..=i64::from(i32::MAX)).contains(&value),
                    "{name} must be -1 for the default/unlimited budget or an integer in 0..={}; received {value}",
                    i32::MAX
                );
            }
        }
        Ok(parsed)
    }
    /// Resolve protocol-specific operator inheritance before sampler admission.
    pub(crate) fn with_defaults(
        mut self,
        defaults: &crate::ReasoningDefaults,
        context: DefaultsContext,
    ) -> Self {
        let requested = self.reasoning_budget_tokens.or(self.thinking_budget_tokens);
        self.reasoning_budget_tokens = Some(match (requested, context) {
            (None, _) | (Some(-1), DefaultsContext::Chat) => i64::from(defaults.budget.tokens()),
            (Some(tokens), _) => tokens,
        });
        if matches!(context, DefaultsContext::Chat) && self.reasoning_budget_message.is_none() {
            self.reasoning_budget_message = Some(defaults.message.clone());
        }
        self
    }

    fn limit(&self) -> Option<usize> {
        self.reasoning_budget_tokens
            .or(self.thinking_budget_tokens)
            .filter(|value| *value >= 0)
            .map(|value| value as usize)
    }
    fn end_override(&self) -> Option<Vec<String>> {
        self.reasoning_budget_end_tags.clone().or_else(|| {
            self.reasoning_budget_end_tag
                .as_ref()
                .map(|tag| vec![tag.clone()])
        })
    }
    fn apply_generation_prompt(
        &self,
        options: &mut GenerateOptions,
        context: &BudgetContext<'_>,
        tokenizer: &Tokenizer,
    ) -> anyhow::Result<()> {
        let Some(explicit) = self.generation_prompt.as_deref() else {
            return Ok(());
        };
        match context {
            BudgetContext::Chat {
                template: Some(template),
                prompt,
            } => {
                ensure!(
                    template.generation_prefix(prompt)? == explicit,
                    "generation_prompt conflicts with the final assistant prefill from response_template; omit it or supply that exact suffix"
                );
            }
            BudgetContext::Chat { prompt, .. } => ensure!(
                prompt.ends_with(explicit),
                "generation_prompt is not a suffix of the rendered chat prompt; supply the actual assistant prefill"
            ),
            BudgetContext::Raw => {}
        }
        // A resolved projection already owns the complete declared prefix.
        if let Some(projection) = options.response_projection.as_ref() {
            if matches!(context, BudgetContext::Raw) {
                options.response_projection = Some(
                    onnx_genai_engine::response_template::ResponseProjection::resolve(
                        projection.template().clone(),
                        explicit.to_owned(),
                        projection.max_bytes(),
                        Some(tokenizer),
                    )?,
                );
            }
            return Ok(());
        }
        if let Some(
            GenerateConstraint::Json { prefix }
            | GenerateConstraint::JsonSchema { prefix, .. }
            | GenerateConstraint::Regex { prefix, .. }
            | GenerateConstraint::Lark { prefix, .. }
            | GenerateConstraint::LarkCatalog { prefix, .. },
        ) = options.constraint.as_mut()
        {
            if matches!(context, BudgetContext::Chat { .. }) && !prefix.is_empty() {
                ensure!(
                    prefix == explicit,
                    "generation_prompt conflicts with the prepared constrained-content prefix; preserve the existing assistant continuation"
                );
            }
            *prefix = explicit.to_owned();
        }
        Ok(())
    }

    fn has_explicit_protocol(&self) -> bool {
        self.reasoning_budget_start_tag.is_some()
            || self.reasoning_budget_end_tags.is_some()
            || self.reasoning_budget_end_tag.is_some()
    }

    pub(crate) fn apply(
        &self,
        options: &mut GenerateOptions,
        tokenizer: &Tokenizer,
        context: BudgetContext<'_>,
    ) -> anyhow::Result<()> {
        let hint_only = self.reasoning_control
            && self.limit().is_none()
            && !self.has_explicit_protocol()
            && self.generation_prompt.is_none()
            && self
                .reasoning_budget_message
                .as_deref()
                .unwrap_or_default()
                .is_empty();
        match self.apply_protocol(options, tokenizer, context) {
            Err(error) if hint_only => {
                tracing::debug!(reason=%format!("{error:#}"),"optional reasoning control is unavailable for this tokenizer/template contract");
                options.reasoning_budget = None;
                Ok(())
            }
            result => result,
        }
    }

    fn apply_protocol(
        &self,
        options: &mut GenerateOptions,
        tokenizer: &Tokenizer,
        context: BudgetContext<'_>,
    ) -> anyhow::Result<()> {
        self.apply_generation_prompt(options, &context, tokenizer)?;
        if self.limit().is_none() && !self.reasoning_control {
            return Ok(());
        }
        // The upstream frontend requests optional control on every model. A
        // model with no declared/explicit reasoning protocol has no applicable
        // block to count or arm; do not infer delimiters from template text.
        let explicit_protocol = self.has_explicit_protocol();
        if !explicit_protocol {
            match &context {
                BudgetContext::Raw => return Ok(()),
                BudgetContext::Chat { template, .. }
                    if template.is_none_or(|template| !template.has_reasoning_channel()) =>
                {
                    return Ok(());
                }
                _ => {}
            }
        }
        let (starts, ends, prefix, initially_active) = match context {
            BudgetContext::Chat {
                template: Some(template),
                prompt,
            } => {
                let boundaries = template.reasoning_boundaries()?;
                let prefix = template.generation_prefix(prompt)?;
                ensure!(
                    self.generation_prompt
                        .as_deref()
                        .is_none_or(|explicit| explicit == prefix),
                    "generation_prompt conflicts with the final assistant prefix derived from response_template; omit it for chat requests or provide that exact prefix"
                );
                let starts = if let Some(start) = boundaries.start.as_ref() {
                    marker_alternatives(
                        start,
                        self.reasoning_budget_start_tag
                            .as_ref()
                            .map(|tag| vec![tag.clone()]),
                        "reasoning_budget_start_tag",
                    )?
                } else {
                    ensure!(
                        self.reasoning_budget_start_tag.is_none(),
                        "response_template declares an implicit reasoning channel; omit reasoning_budget_start_tag instead of inventing an opener"
                    );
                    Vec::new()
                };
                let ends = marker_alternatives(
                    &boundaries.end,
                    self.end_override(),
                    "reasoning_budget_end_tags",
                )?;
                (starts, ends, prefix.to_owned(), boundaries.start.is_none())
            }
            context => {
                let start=self.reasoning_budget_start_tag.clone().context("reasoning budget needs a declared response_template or explicit reasoning_budget_start_tag; supply the model's actual reasoning protocol")?;
                let ends=self.end_override().context("reasoning budget needs a declared response_template or explicit reasoning_budget_end_tags; supply a nonempty closer list")?;
                let prefix = match context {
                    BudgetContext::Raw => self.generation_prompt.clone().unwrap_or_default(),
                    BudgetContext::Chat { prompt, .. } => {
                        let prefix=self.generation_prompt.clone().context("chat reasoning controls without a response_template require explicit generation_prompt matching the actual assistant prefill; declare response_template or supply that suffix")?;
                        ensure!(
                            prompt.ends_with(&prefix),
                            "generation_prompt must be a suffix of the rendered chat prompt; use its actual final assistant prefill"
                        );
                        prefix
                    }
                };
                (vec![start], ends, prefix, false)
            }
        };
        let start_sequences = starts
            .iter()
            .map(|tag| encode_delimiter(tokenizer, tag, "reasoning_budget_start_tag"))
            .collect::<anyhow::Result<_>>()?;
        let end_sequences = ends
            .iter()
            .map(|tag| encode_delimiter(tokenizer, tag, "reasoning_budget_end_tags"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        ensure!(
            !end_sequences.is_empty(),
            "reasoning_budget_end_tags must contain a nonempty closer; provide the declared end-of-reasoning token sequence"
        );
        let mut forced_tokens = tokenizer
            .encode_with_options(
                self.reasoning_budget_message.as_deref().unwrap_or_default(),
                TokenizationOptions {
                    add_special: false,
                    parse_special: true,
                },
            )
            .context("tokenize reasoning_budget_message")?;
        forced_tokens.extend_from_slice(&end_sequences[0]);
        let prefix_tokens = tokenizer
            .encode_with_options(
                &prefix,
                TokenizationOptions {
                    add_special: false,
                    parse_special: true,
                },
            )
            .context("tokenize existing reasoning generation_prompt")?;
        options.reasoning_budget = Some(
            ReasoningBudget::resolve(
                tokenizer,
                ReasoningBudgetSpec {
                    start_sequences,
                    end_sequences,
                    forced_tokens,
                    prefix_tokens,
                    max_tokens: self.limit(),
                    initially_active,
                },
            )
            .context("resolve request reasoning budget against the declared tokenizer protocol")?,
        );
        Ok(())
    }
}
fn marker_alternatives(
    boundary: &ReasoningBoundary<'_>,
    explicit: Option<Vec<String>>,
    field: &str,
) -> anyhow::Result<Vec<String>> {
    let alternatives=explicit.or_else(||boundary.literal_alternatives().map(<[String]>::to_vec))
        .with_context(||format!("{field} uses a patterned response_template boundary; supply an explicit matching delimiter instead of guessing one"))?;
    ensure!(
        !alternatives.is_empty(),
        "{field} requires a nonempty delimiter list"
    );
    for literal in &alternatives {
        boundary
            .validate_literal(literal)
            .with_context(|| format!("validate {field} against response_template"))?;
    }
    Ok(alternatives)
}
fn encode_delimiter(tokenizer: &Tokenizer, text: &str, field: &str) -> anyhow::Result<Vec<u32>> {
    ensure!(
        !text.is_empty(),
        "{field} must not contain an empty delimiter"
    );
    let tokens = tokenizer
        .encode_with_options(
            text,
            TokenizationOptions {
                add_special: false,
                parse_special: true,
            },
        )
        .with_context(|| format!("tokenize {field}"))?;
    ensure!(
        !tokens.is_empty(),
        "{field} encodes to no tokens; repair the tokenizer protocol"
    );
    let decoded = tokenizer
        .decode_with_special_tokens(&tokens)
        .with_context(|| format!("validate {field} tokenizer round-trip"))?;
    ensure!(
        decoded == text,
        "{field} encodes as {decoded:?}, not the declared {text:?}; provide a lossless delimiter or repair the tokenizer vocabulary/decoder"
    );
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    fn request(fields: Value) -> ChatCompletionRequest {
        let mut body = json!({"messages":[{"role":"user","content":"hello"}]});
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        serde_json::from_value(body).unwrap()
    }
    fn tokenizer() -> Tokenizer {
        Tokenizer::from_file(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
        )
        .unwrap()
    }
    #[test]
    fn reasoning_operator_defaults_preserve_wire_precedence_and_explicit_empty_message() {
        let defaults = crate::ReasoningDefaults {
            budget: crate::ReasoningBudgetTokens::new(7).unwrap(),
            message: "finish".into(),
        };
        for (fields, expected, message) in [
            (json!({}), 7, "finish"),
            (json!({"reasoning_budget_tokens":-1}), 7, "finish"),
            (json!({"thinking_budget_tokens":-1}), 7, "finish"),
            (json!({"reasoning_budget_tokens":0}), 0, "finish"),
            (json!({"thinking_budget_tokens":2}), 2, "finish"),
            (
                json!({"reasoning_budget_tokens":-1,"thinking_budget_tokens":0}),
                7,
                "finish",
            ),
            (
                json!({"reasoning_budget_tokens":0,"thinking_budget_tokens":2}),
                0,
                "finish",
            ),
            (json!({"reasoning_budget_message":""}), 7, ""),
            (
                json!({"reasoning_budget_message":"override"}),
                7,
                "override",
            ),
            (json!({"reasoning_budget_message":null}), 7, "finish"),
        ] {
            let controls = ReasoningRequest::extract(&request(fields))
                .unwrap()
                .with_defaults(&defaults, DefaultsContext::Chat);
            assert_eq!(controls.limit(), Some(expected));
            assert_eq!(controls.reasoning_budget_message.as_deref(), Some(message));
        }
        for (fields, limit, message) in [
            (json!({}), Some(7), None),
            (json!({"reasoning_budget_tokens":null}), Some(7), None),
            (json!({"reasoning_budget_tokens":-1}), None, None),
            (json!({"thinking_budget_tokens":-1}), None, None),
            (json!({"reasoning_budget_tokens":0}), Some(0), None),
            (json!({"reasoning_budget_message":""}), Some(7), Some("")),
            (
                json!({"reasoning_budget_message":"override"}),
                Some(7),
                Some("override"),
            ),
        ] {
            let controls = ReasoningRequest::extract(&request(fields))
                .unwrap()
                .with_defaults(&defaults, DefaultsContext::Raw);
            assert_eq!(controls.limit(), limit);
            assert_eq!(controls.reasoning_budget_message.as_deref(), message);
        }
        let controls = ReasoningRequest::extract(&request(json!({"reasoning_budget_tokens":-1})))
            .unwrap()
            .with_defaults(&crate::ReasoningDefaults::default(), DefaultsContext::Chat);
        assert_eq!(controls.limit(), None);
    }

    #[test]
    fn reasoning_budget_wire_precedence_and_range_match_upstream_fields() {
        let parsed = ReasoningRequest::extract(&request(
            json!({"reasoning_budget_tokens":3,"thinking_budget_tokens":9,
            "reasoning_budget_end_tags":["tok23"],"reasoning_budget_end_tag":"tok24"}),
        ))
        .unwrap();
        assert_eq!(parsed.limit(), Some(3));
        assert_eq!(parsed.end_override().unwrap(), ["tok23"]);
        assert_eq!(
            ReasoningRequest::extract(&request(json!({"thinking_budget_tokens":0})))
                .unwrap()
                .limit(),
            Some(0)
        );
        for fields in [
            json!({"reasoning_budget_tokens":-2}),
            json!({"thinking_budget_tokens":2147483648i64}),
            json!({"reasoning_control":"true"}),
        ] {
            assert!(ReasoningRequest::extract(&request(fields)).is_err());
        }
    }
    #[test]
    fn reasoning_budget_wire_resolves_explicit_raw_protocol_and_rejects_lossy_markers() {
        let tokenizer = tokenizer();
        let mut options = GenerateOptions::default();
        let request = request(
            json!({"thinking_budget_tokens":0,"reasoning_budget_start_tag":"tok22",
            "reasoning_budget_end_tag":"tok23","generation_prompt":"tok22"}),
        );
        ReasoningRequest::extract(&request)
            .unwrap()
            .apply(&mut options, &tokenizer, BudgetContext::Raw)
            .unwrap();
        assert!(options.reasoning_budget.is_some());
        options.validate_processors(&tokenizer).unwrap();
        let bad = request_with_tags("not-in-vocabulary");
        assert!(
            ReasoningRequest::extract(&bad)
                .unwrap()
                .apply(&mut options, &tokenizer, BudgetContext::Raw)
                .unwrap_err()
                .to_string()
                .contains("encodes as")
        );
    }
    fn request_with_tags(start: &str) -> ChatCompletionRequest {
        request(
            json!({"reasoning_budget_tokens":0,"reasoning_budget_start_tag":start,"reasoning_budget_end_tag":"tok23"}),
        )
    }
    #[test]
    fn reasoning_budget_wire_derives_declared_chat_boundaries_and_final_prefill() {
        let tokenizer = tokenizer();
        let mut options = GenerateOptions::default();
        let template = ResponseTemplate::compile(&json!({"start_anchor":"anchor","fields":{
            "reasoning_content":{"open":"tok22","close":["tok23","tok24"]},"content":{}
        }}))
        .unwrap();
        ReasoningRequest::extract(&request(json!({"reasoning_budget_tokens":0})))
            .unwrap()
            .apply(
                &mut options,
                &tokenizer,
                BudgetContext::Chat {
                    template: Some(&template),
                    prompt: "anchor tok22 prior tok23 user anchor tok22",
                },
            )
            .unwrap();
        assert!(options.reasoning_budget.is_some());
        options.validate_processors(&tokenizer).unwrap();
    }
    #[test]
    fn reasoning_budget_wire_supports_implicit_and_explicit_pattern_delimiters() {
        let tokenizer = tokenizer();
        let mut options = GenerateOptions::default();
        let template = ResponseTemplate::compile(&json!({"start_anchor":"anchor","fields":{
            "reasoning_content":{},"content":{"open_pattern":"tok2[34]"}
        }}))
        .unwrap();
        let explicit = ReasoningRequest::extract(&request(
            json!({"reasoning_budget_tokens":0,"reasoning_budget_end_tags":["tok23"]}),
        ))
        .unwrap();
        explicit
            .apply(
                &mut options,
                &tokenizer,
                BudgetContext::Chat {
                    template: Some(&template),
                    prompt: "anchor",
                },
            )
            .unwrap();
        assert!(options.reasoning_budget.is_some());
        options.validate_processors(&tokenizer).unwrap();
        let missing =
            ReasoningRequest::extract(&request(json!({"reasoning_budget_tokens":0}))).unwrap();
        assert!(
            missing
                .apply(
                    &mut options,
                    &tokenizer,
                    BudgetContext::Chat {
                        template: Some(&template),
                        prompt: "anchor"
                    }
                )
                .unwrap_err()
                .to_string()
                .contains("patterned")
        );
    }
    #[test]
    fn reasoning_budget_wire_disabled_budget_does_not_require_a_protocol() {
        let tokenizer = tokenizer();
        let mut options = GenerateOptions::default();
        ReasoningRequest::extract(&request(json!({"reasoning_budget_tokens":-1})))
            .unwrap()
            .apply(&mut options, &tokenizer, BudgetContext::Raw)
            .unwrap();
        assert!(options.reasoning_budget.is_none());
        let enabled =
            ReasoningRequest::extract(&request(json!({"reasoning_budget_tokens":0}))).unwrap();
        enabled
            .apply(&mut options, &tokenizer, BudgetContext::Raw)
            .unwrap();
        assert!(options.reasoning_budget.is_none());
        let partial = ReasoningRequest::extract(&request(
            serde_json::json!({"reasoning_budget_tokens":0,"reasoning_budget_start_tag":"tok22"}),
        ))
        .unwrap();
        assert!(
            partial
                .apply(&mut options, &tokenizer, BudgetContext::Raw)
                .is_err()
        );
    }
    #[test]
    fn reasoning_budget_wire_frontend_control_hint_is_inapplicable_without_a_reasoning_channel() {
        let tokenizer = tokenizer();
        let template =
            ResponseTemplate::compile(&json!({"start_anchor":"anchor","fields":{"content":{}}}))
                .unwrap();
        for declared in [None, Some(&template)] {
            let controls = ReasoningRequest::extract(&request(
                json!({"reasoning_control":true,"thinking_budget_tokens":0}),
            ))
            .unwrap();
            let mut options = GenerateOptions::default();
            controls
                .apply(
                    &mut options,
                    &tokenizer,
                    BudgetContext::Chat {
                        template: declared,
                        prompt: "anchor hello",
                    },
                )
                .unwrap();
            assert!(options.reasoning_budget.is_none());
        }
    }
    #[test]
    fn reasoning_budget_wire_generation_prompt_seeds_grammar_even_without_a_budget() {
        let tokenizer = tokenizer();
        let controls =
            ReasoningRequest::extract(&request(json!({"generation_prompt":"tok22"}))).unwrap();
        let mut options = GenerateOptions {
            constraint: Some(GenerateConstraint::Regex {
                pattern: "tok22tok23".into(),
                prefix: String::new(),
            }),
            ..Default::default()
        };
        controls
            .apply(&mut options, &tokenizer, BudgetContext::Raw)
            .unwrap();
        assert!(
            matches!(options.constraint,Some(GenerateConstraint::Regex {ref prefix,..}) if prefix=="tok22")
        );
        assert!(options.reasoning_budget.is_none());
        options.constraint = Some(GenerateConstraint::Json {
            prefix: String::new(),
        });
        let controls =
            ReasoningRequest::extract(&request(json!({"generation_prompt":"{\"value\":"})))
                .unwrap();
        controls
            .apply(&mut options, &tokenizer, BudgetContext::Raw)
            .unwrap();
        assert!(
            matches!(options.constraint,Some(GenerateConstraint::Json {ref prefix}) if prefix=="{\"value\":")
        );
    }
    fn model_state() -> (tempfile::TempDir, crate::AppState) {
        model_state_with_config(crate::ServerConfig::default())
    }
    fn model_state_with_config(
        config: crate::ServerConfig,
    ) -> (tempfile::TempDir, crate::AppState) {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
            }
        }
        std::fs::write(
            scratch.path().join("tokenizer_config.json"),
            json!({
                "chat_template":"{% for m in messages %}{{ m.content }} {% endfor %}anchor tok22",
                "response_template":{"start_anchor":"anchor","fields":{
                    "reasoning_content":{"open":"tok22","close":"tok23"},"content":{}
                }}
            })
            .to_string(),
        )
        .unwrap();
        let state =
            crate::AppState::load_with_config(scratch.path(), Some("budget-wire".into()), config)
                .unwrap();
        (scratch, state)
    }
    async fn post(router: axum::Router, body: Value) -> axum::response::Response {
        use tower::ServiceExt as _;
        router
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header(axum::http::header::CONTENT_TYPE, "application/json")
                    .body(axum::body::Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
    }
    #[tokio::test]
    async fn reasoning_operator_defaults_real_ort_http_and_transport_precedence() {
        operator_defaults_http_case(onnx_genai::advanced::engine::EngineDecodeBackend::Ort).await;
    }
    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn reasoning_operator_defaults_real_native_cpu_http_and_transport_precedence() {
        operator_defaults_http_case(onnx_genai::advanced::engine::EngineDecodeBackend::Native)
            .await;
    }
    async fn operator_defaults_http_case(
        backend: onnx_genai::advanced::engine::EngineDecodeBackend,
    ) {
        use tower::ServiceExt as _;
        let (_scratch, state) = model_state_with_config(crate::ServerConfig {
            engine_config: onnx_genai::EngineConfig {
                decode_backend: backend,
                native_device: Some(
                    onnx_genai_engine::native_decode_device::NativeDecodeDevice::Cpu,
                ),
                ..Default::default()
            },
            reasoning_defaults: crate::ReasoningDefaults {
                budget: crate::ReasoningBudgetTokens::new(1).unwrap(),
                message: "tok24".into(),
            },
            ..Default::default()
        });
        let router = crate::app(state);
        for (fields, budget, message_id, raw_expected) in [
            (json!({}), 1, Some(24), vec![4, 23, 4, 4]),
            (
                json!({"reasoning_budget_tokens":-1,"thinking_budget_tokens":0}),
                1,
                Some(24),
                vec![4, 4, 4, 4],
            ),
            (
                json!({"thinking_budget_tokens":-1}),
                1,
                Some(24),
                vec![4, 4, 4, 4],
            ),
            (
                json!({"reasoning_budget_tokens":0,"thinking_budget_tokens":9}),
                0,
                Some(24),
                vec![23, 4, 4],
            ),
            (
                json!({"thinking_budget_tokens":2}),
                2,
                Some(24),
                vec![4, 4, 23, 4, 4],
            ),
            (
                json!({"reasoning_budget_message":""}),
                1,
                None,
                vec![4, 23, 4],
            ),
            (
                json!({"reasoning_budget_message":"tok25"}),
                1,
                Some(25),
                vec![4, 25, 23, 4],
            ),
        ] {
            let count = budget + usize::from(message_id.is_some()) + 2;
            // Native token receipts prove that forcing was selected by the real
            // decoder; HTTP serialization cannot fabricate these token IDs.
            let mut raw = json!({"prompt":"hello tok22", "generation_prompt":"tok22",
                "reasoning_budget_start_tag":"tok22", "reasoning_budget_end_tag":"tok23",
                "n_predict":count, "temperature":0, "logit_bias":{"4":1000},
                "return_tokens":true,"cache_prompt":false});
            raw.as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            let response = router
                .clone()
                .oneshot(
                    axum::http::Request::post("/completion")
                        .header("content-type", "application/json")
                        .body(axum::body::Body::from(raw.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap();
            assert_eq!(
                status,
                axum::http::StatusCode::OK,
                "{}",
                String::from_utf8_lossy(&bytes)
            );
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["tokens"], json!(raw_expected), "{value}");
            // Legacy completion uses the same defaults, including explicit
            // request overrides. Its logprob records expose actual selection.
            raw["max_tokens"] = json!(count);
            raw.as_object_mut().unwrap().remove("n_predict");
            raw.as_object_mut().unwrap().remove("return_tokens");
            raw["logprobs"] = json!(0);
            let response = router
                .clone()
                .oneshot(
                    axum::http::Request::post("/v1/completions")
                        .header("content-type", "application/json")
                        .body(axum::body::Body::from(raw.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap();
            assert_eq!(
                status,
                axum::http::StatusCode::OK,
                "{}",
                String::from_utf8_lossy(&bytes)
            );
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["usage"]["completion_tokens"], count);
            assert_eq!(
                value["choices"][0]["logprobs"]["tokens"]
                    .as_array()
                    .unwrap()
                    .len(),
                count
            );
            let selected_text = value["choices"][0]["logprobs"]["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|token| token.as_str().unwrap())
                .collect::<String>();
            assert_eq!(
                selected_text.matches("hello").count(),
                raw_expected.iter().filter(|&&id| id == 4).count(),
                "{value}"
            );
            assert_eq!(
                selected_text.contains("tok24"),
                raw_expected.contains(&24),
                "{value}"
            );
            assert_eq!(
                selected_text.contains("tok25"),
                raw_expected.contains(&25),
                "{value}"
            );
            for stream in [false, true] {
                let mut chat = json!({"messages":[{"role":"user","content":"hello"}],
                    "max_tokens":count,"temperature":0,"logit_bias":{"4":1000},"stream":stream,"logprobs":true});
                chat.as_object_mut()
                    .unwrap()
                    .extend(fields.as_object().unwrap().clone());
                let response = post(router.clone(), chat).await;
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                    .await
                    .unwrap();
                assert_eq!(
                    status,
                    axum::http::StatusCode::OK,
                    "{}",
                    String::from_utf8_lossy(&bytes)
                );
                let mut reasoning = String::new();
                let mut content = String::new();
                if stream {
                    for line in std::str::from_utf8(&bytes)
                        .unwrap()
                        .lines()
                        .filter_map(|line| line.strip_prefix("data: "))
                    {
                        if line == "[DONE]" {
                            continue;
                        }
                        let chunk: Value = serde_json::from_str(line).unwrap();
                        assert!(chunk.get("error").is_none(), "{chunk}");
                        content.push_str(
                            chunk["choices"][0]["delta"]["content"]
                                .as_str()
                                .unwrap_or(""),
                        );
                        reasoning.push_str(
                            chunk["choices"][0]["delta"]["reasoning_content"]
                                .as_str()
                                .unwrap_or(""),
                        );
                    }
                } else {
                    let value: Value = serde_json::from_slice(&bytes).unwrap();
                    assert_eq!(value["usage"]["completion_tokens"], count);
                    reasoning = value["choices"][0]["message"]["reasoning_content"]
                        .as_str()
                        .unwrap_or("")
                        .into();
                    assert_eq!(value["choices"][0]["message"]["content"], "hello");
                }
                if stream {
                    assert_eq!(content, "hello");
                }
                assert_eq!(reasoning.matches("hello").count(), budget, "{reasoning:?}");
                assert_eq!(
                    reasoning.contains("tok24"),
                    message_id == Some(24),
                    "{reasoning:?}"
                );
                assert_eq!(
                    reasoning.contains("tok25"),
                    message_id == Some(25),
                    "{reasoning:?}"
                );
            }
        }
        // Operator zero and unrestricted defaults execute too; these are not
        // inferred from a request override or a standalone parser test.
        for (default_budget, count, expected) in [(0, 3, vec![23, 4, 4]), (-1, 2, vec![4, 4])] {
            let (_scratch, state) = model_state_with_config(crate::ServerConfig {
                engine_config: onnx_genai::EngineConfig {
                    decode_backend: backend,
                    native_device: Some(
                        onnx_genai_engine::native_decode_device::NativeDecodeDevice::Cpu,
                    ),
                    ..Default::default()
                },
                reasoning_defaults: crate::ReasoningDefaults {
                    budget: crate::ReasoningBudgetTokens::new(default_budget).unwrap(),
                    message: "tok24".into(),
                },
                ..Default::default()
            });
            let response=crate::app(state).oneshot(axum::http::Request::post("/completion")
                .header("content-type","application/json")
                .body(axum::body::Body::from(json!({"prompt":"hello tok22", "generation_prompt":"tok22",
                    "reasoning_budget_start_tag":"tok22","reasoning_budget_end_tag":"tok23",
                    "n_predict":count,"temperature":0,"logit_bias":{"4":1000},"return_tokens":true,"cache_prompt":false}).to_string())).unwrap()).await.unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap();
            assert_eq!(
                status,
                axum::http::StatusCode::OK,
                "{}",
                String::from_utf8_lossy(&bytes)
            );
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["tokens"], json!(expected), "{value}");
        }
        // Both adapters inherit defaults and preserve request overrides,
        // including streaming adapters and Anthropic's thinking alias.
        for path in ["/v1/responses", "/v1/messages"] {
            for stream in [false, true] {
                for fields in [
                    json!({}),
                    json!({"reasoning_budget_tokens":-1}),
                    json!({"reasoning_budget_tokens":0,"reasoning_budget_message":""}),
                ] {
                    let expects_message = fields.get("reasoning_budget_message").is_none();
                    let mut body = if path == "/v1/responses" {
                        json!({"input":"hello","max_output_tokens":4,"temperature":0,"logit_bias":{"4":1000},"stream":stream})
                    } else {
                        json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":4,
                            "thinking":{"type":"enabled","budget_tokens":-1},
                            "temperature":0,"logit_bias":{"4":1000},"stream":stream})
                    };
                    body.as_object_mut()
                        .unwrap()
                        .extend(fields.as_object().unwrap().clone());
                    let response = router
                        .clone()
                        .oneshot(
                            axum::http::Request::post(path)
                                .header("content-type", "application/json")
                                .body(axum::body::Body::from(body.to_string()))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    let status = response.status();
                    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                        .await
                        .unwrap();
                    let text = std::str::from_utf8(&bytes).unwrap();
                    assert_eq!(status, axum::http::StatusCode::OK, "{path}: {text}");
                    let expected_reasoning = if expects_message { "hello tok24" } else { "" };
                    let expected_content = tokenizer()
                        .decode(&vec![4; if expects_message { 1 } else { 3 }])
                        .unwrap();
                    if stream {
                        let events = text
                            .lines()
                            .filter_map(|line| line.strip_prefix("data: "))
                            .filter(|line| *line != "[DONE]")
                            .map(|line| serde_json::from_str::<Value>(line).unwrap())
                            .collect::<Vec<_>>();
                        for chunk in &events {
                            assert!(
                                chunk.get("error").is_none_or(Value::is_null),
                                "{path}: {chunk}"
                            );
                            assert!(
                                chunk["type"] != "error" && chunk["type"] != "response.failed",
                                "{path}: {chunk}"
                            );
                        }
                        let mut reasoning = String::new();
                        let mut content = String::new();
                        if path == "/v1/responses" {
                            let terminals = events
                                .iter()
                                .filter(|chunk| {
                                    matches!(
                                        chunk["type"].as_str(),
                                        Some("response.completed" | "response.incomplete")
                                    )
                                })
                                .collect::<Vec<_>>();
                            assert_eq!(terminals.len(), 1, "{text}");
                            assert_eq!(terminals[0]["type"], "response.incomplete", "{text}");
                            assert_eq!(
                                events.last().unwrap()["type"],
                                "response.incomplete",
                                "{text}"
                            );
                            assert_responses_budget_length(
                                &terminals[0]["response"],
                                expected_reasoning,
                                &expected_content,
                            );
                            for chunk in &events {
                                match chunk["type"].as_str() {
                                    Some("response.reasoning_summary_text.delta") => {
                                        reasoning.push_str(chunk["delta"].as_str().unwrap())
                                    }
                                    Some("response.output_text.delta") => {
                                        content.push_str(chunk["delta"].as_str().unwrap())
                                    }
                                    _ => {}
                                }
                            }
                        } else {
                            assert_eq!(
                                events
                                    .iter()
                                    .filter(|chunk| chunk["type"] == "message_stop")
                                    .count(),
                                1,
                                "{text}"
                            );
                            assert_eq!(events.last().unwrap()["type"], "message_stop", "{text}");
                            let finishes = events
                                .iter()
                                .filter(|chunk| chunk["type"] == "message_delta")
                                .collect::<Vec<_>>();
                            assert_eq!(finishes.len(), 1, "{text}");
                            assert_eq!(finishes[0]["delta"]["stop_reason"], "max_tokens", "{text}");
                            assert!(finishes[0]["delta"]["stop_sequence"].is_null(), "{text}");
                            assert_eq!(finishes[0]["usage"]["output_tokens"], 4, "{text}");
                            assert!(
                                finishes[0]["usage"]["input_tokens"]
                                    .as_u64()
                                    .is_some_and(|n| n > 0),
                                "{text}"
                            );
                            for chunk in &events {
                                if chunk["type"] == "content_block_delta" {
                                    match chunk["delta"]["type"].as_str() {
                                        Some("thinking_delta") => reasoning
                                            .push_str(chunk["delta"]["thinking"].as_str().unwrap()),
                                        Some("text_delta") => content
                                            .push_str(chunk["delta"]["text"].as_str().unwrap()),
                                        _ => panic!("unexpected Messages delta: {chunk}"),
                                    }
                                }
                            }
                        }
                        assert_eq!(reasoning, expected_reasoning, "{path}: {text}");
                        assert_eq!(content, expected_content, "{path}: {text}");
                    } else {
                        let value: Value = serde_json::from_slice(&bytes).unwrap();
                        if path == "/v1/responses" {
                            assert_responses_budget_length(
                                &value,
                                expected_reasoning,
                                &expected_content,
                            );
                        } else {
                            assert_eq!(value["type"], "message", "{value}");
                            assert!(value.get("error").is_none(), "{value}");
                            assert_eq!(value["stop_reason"], "max_tokens", "{value}");
                            assert!(value["stop_sequence"].is_null(), "{value}");
                            assert_eq!(value["usage"]["output_tokens"], 4, "{value}");
                            assert!(
                                value["usage"]["input_tokens"]
                                    .as_u64()
                                    .is_some_and(|n| n > 0),
                                "{value}"
                            );
                            let blocks = value["content"].as_array().unwrap();
                            let reasoning = blocks
                                .iter()
                                .filter(|block| block["type"] == "thinking")
                                .map(|block| block["thinking"].as_str().unwrap())
                                .collect::<String>();
                            let content = blocks
                                .iter()
                                .filter(|block| block["type"] == "text")
                                .map(|block| block["text"].as_str().unwrap())
                                .collect::<String>();
                            assert_eq!(reasoning, expected_reasoning, "{value}");
                            assert_eq!(content, expected_content, "{value}");
                        }
                    }
                    assert_eq!(
                        text.contains("tok24"),
                        expects_message,
                        "{path} stream={stream}: {text}"
                    );
                }
            }
        }
        // Upstream props uses task_params::to_json(true), whose metrics subset
        // intentionally omits these reasoning configuration fields.
        let response = router
            .oneshot(
                axum::http::Request::get("/props")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let value: Value = serde_json::from_slice(
            &axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap(),
        )
        .unwrap();
        let params = &value["default_generation_settings"]["params"];
        assert!(params.get("reasoning_budget_tokens").is_none());
        assert!(params.get("reasoning_budget_message").is_none());
    }

    fn assert_responses_budget_length(value: &Value, reasoning: &str, content: &str) {
        assert_eq!(value["object"], "response", "{value}");
        assert_eq!(value.get("error"), Some(&Value::Null), "{value}");
        assert_eq!(value["status"], "incomplete", "{value}");
        assert_eq!(
            value["incomplete_details"]["reason"], "max_output_tokens",
            "{value}"
        );
        assert_eq!(value["usage"]["output_tokens"], 4, "{value}");
        let input = value["usage"]["input_tokens"].as_u64().unwrap();
        assert!(input > 0, "{value}");
        assert_eq!(value["usage"]["total_tokens"], input + 4, "{value}");
        let items = value["output"].as_array().unwrap();
        let actual_reasoning = items
            .iter()
            .filter(|item| item["type"] == "reasoning")
            .flat_map(|item| item["summary"].as_array().unwrap())
            .map(|part| part["text"].as_str().unwrap())
            .collect::<String>();
        let actual_content = items
            .iter()
            .filter(|item| item["type"] == "message")
            .flat_map(|item| item["content"].as_array().unwrap())
            .map(|part| part["text"].as_str().unwrap())
            .collect::<String>();
        assert_eq!(actual_reasoning, reasoning, "{value}");
        assert_eq!(actual_content, content, "{value}");
    }

    #[tokio::test]
    async fn reasoning_budget_wire_real_onnx_closes_reasoning_in_buffered_and_logprob_sse() {
        let (_scratch, state) = model_state();
        let router = crate::app(state);
        for budget in [0, 1] {
            for stream in [false, true] {
                for logprobs in [false, true] {
                    let response=post(router.clone(),json!({"messages":[{"role":"user","content":"hello"}],
                        "thinking_budget_tokens":budget,"reasoning_control":true,"max_tokens":budget+2,
                        "temperature":0,"logit_bias":{"4":1000},"stream":stream,"logprobs":logprobs})).await;
                    assert_eq!(response.status(), axum::http::StatusCode::OK);
                    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
                        .await
                        .unwrap();
                    let expected = if budget == 0 { "" } else { "hello" };
                    if stream {
                        let text = std::str::from_utf8(&bytes).unwrap();
                        let mut content = String::new();
                        let mut reasoning = String::new();
                        for line in text.lines().filter_map(|line| line.strip_prefix("data: ")) {
                            if line == "[DONE]" {
                                continue;
                            }
                            let chunk: Value = serde_json::from_str(line).unwrap();
                            assert!(chunk.get("error").is_none(), "{chunk}");
                            content.push_str(
                                chunk["choices"][0]["delta"]["content"]
                                    .as_str()
                                    .unwrap_or(""),
                            );
                            reasoning.push_str(
                                chunk["choices"][0]["delta"]["reasoning_content"]
                                    .as_str()
                                    .unwrap_or(""),
                            );
                        }
                        assert_eq!(content, "hello", "{text}");
                        assert_eq!(reasoning, expected, "{text}");
                    } else {
                        let body: Value = serde_json::from_slice(&bytes).unwrap();
                        assert_eq!(body["choices"][0]["message"]["content"], "hello", "{body}");
                        assert_eq!(
                            body["choices"][0]["message"]["reasoning_content"]
                                .as_str()
                                .unwrap_or(""),
                            expected,
                            "{body}"
                        );
                        assert_eq!(body["usage"]["completion_tokens"], budget + 2, "{body}");
                    }
                }
            }
        }
    }
    #[tokio::test]
    async fn reasoning_budget_wire_http_control_reaches_real_sampler_and_releases() {
        use onnx_genai_engine::{
            GeneratePrompt, GenerateRequest, ToolCallPolicy, logits::LogitBias,
        };
        use tower::ServiceExt as _;
        let (_scratch, state) = model_state();
        let handle = state.registry.lookup_loaded("").unwrap().unwrap();
        let router = crate::app(state.clone());
        let mut options = GenerateOptions {
            max_new_tokens: 2,
            stop_on_eos: false,
            greedy: true,
            ..Default::default()
        };
        options.logit_bias.insert(4, LogitBias::Add(1000.0));
        let controls =
            ReasoningRequest::extract(&request(json!({"reasoning_control":true}))).unwrap();
        controls
            .apply(
                &mut options,
                &handle.tokenizer,
                BudgetContext::Chat {
                    template: handle.response_template.as_ref(),
                    prompt: "anchor tok22",
                },
            )
            .unwrap();
        let budget = options.reasoning_budget.as_ref().unwrap();
        let registration = state
            .completion_controls
            .register(
                "chatcmpl-control-test",
                crate::completion_control::ActiveCompletion::new(&handle, Some(budget.control())),
            )
            .unwrap();
        let unarmed = state
            .completion_controls
            .register(
                "chatcmpl-unarmed",
                crate::completion_control::ActiveCompletion::new(&handle, None),
            )
            .unwrap();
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
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap();
            (status, serde_json::from_slice(&bytes).unwrap())
        }
        for invalid in [
            json!({"action":"reasoning_end"}),
            json!({"id":"x","action":"cancel"}),
            json!({"id":"","action":"reasoning_end"}),
        ] {
            assert_eq!(
                control(router.clone(), invalid).await.0,
                axum::http::StatusCode::BAD_REQUEST
            );
        }
        for id in ["unknown", "chatcmpl-unarmed"] {
            let (status, body) =
                control(router.clone(), json!({"id":id,"action":"reasoning_end"})).await;
            assert_eq!(status, axum::http::StatusCode::OK);
            assert_eq!(body["success"], false);
        }
        assert_eq!(
            control(
                router.clone(),
                json!({"id":"chatcmpl-control-test","action":"reasoning_end","model":"ignored-in-single-model-mode"})
            )
            .await
            .1,
            json!({"success":true})
        );
        // The HTTP lookup and real ONNX decoder share this exact resolved budget.
        // Signal before submission avoids a timing race with the tiny model.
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
        let result = loop {
            match events.recv().await.unwrap() {
                crate::driver::DriverEvent::Finished(result) => break result,
                crate::driver::DriverEvent::Error(error) => panic!("{error:?}"),
                _ => {}
            }
        };
        assert_eq!(result.token_ids, [23, 4]);
        drop(registration);
        assert_eq!(
            control(
                router.clone(),
                json!({"id":"chatcmpl-control-test","action":"reasoning_end"})
            )
            .await
            .1["success"],
            false
        );
        drop(unarmed);
    }

    #[tokio::test]
    async fn reasoning_budget_wire_control_capacity_and_completed_ids() {
        use tower::ServiceExt as _;
        let (_scratch, state) = model_state_with_config(crate::ServerConfig {
            max_queue_depth: 1,
            ..Default::default()
        });
        let handle = state.registry.lookup_loaded("").unwrap().unwrap();
        let router = crate::app(state.clone());
        let occupied = state
            .completion_controls
            .register(
                "occupied",
                crate::completion_control::ActiveCompletion::new(&handle, None),
            )
            .unwrap();
        let response = post(
            router.clone(),
            json!({"messages":[{"role":"user","content":"hello"}],"stream":true,"max_tokens":1}),
        )
        .await;
        assert_eq!(response.status(), axum::http::StatusCode::TOO_MANY_REQUESTS);
        drop(occupied);
        for path in ["/v1/chat/completions", "/v1/completions"] {
            for stream in [false, true] {
                let mut body = json!({"max_tokens":2,"stream":stream,"reasoning_control":true});
                if path == "/v1/chat/completions" {
                    body["messages"] = json!([{"role":"user","content":"hello"}]);
                    body["reasoning_budget_tokens"] = json!(0);
                } else {
                    body["prompt"] = json!("hello");
                }
                let response = router
                    .clone()
                    .oneshot(
                        axum::http::Request::post(path)
                            .header("content-type", "application/json")
                            .body(axum::body::Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                    .await
                    .unwrap();
                let text = std::str::from_utf8(&bytes).unwrap();
                assert_eq!(
                    status,
                    axum::http::StatusCode::OK,
                    "{path} stream={stream}: {text}"
                );
                let id = if stream {
                    let value: Value = serde_json::from_str(
                        text.lines()
                            .find_map(|line| line.strip_prefix("data: "))
                            .unwrap(),
                    )
                    .unwrap();
                    value["id"].as_str().unwrap().to_owned()
                } else {
                    serde_json::from_slice::<Value>(&bytes).unwrap()["id"]
                        .as_str()
                        .unwrap()
                        .to_owned()
                };
                let response = router
                    .clone()
                    .oneshot(
                        axum::http::Request::post("/v1/chat/completions/control")
                            .header("content-type", "application/json")
                            .body(axum::body::Body::from(
                                json!({"id":id,"action":"reasoning_end"}).to_string(),
                            ))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let value: Value = serde_json::from_slice(
                    &axum::body::to_bytes(response.into_body(), 1 << 20)
                        .await
                        .unwrap(),
                )
                .unwrap();
                assert_eq!(value["success"], false, "{value}");
                // A one-entry registry admits the next request after completion.
                let guard = state
                    .completion_controls
                    .register(
                        "released",
                        crate::completion_control::ActiveCompletion::new(&handle, None),
                    )
                    .unwrap();
                drop(guard);
            }
        }
    }

    #[tokio::test]
    async fn projected_tool_grammar_ignores_tool_examples_inside_reasoning() {
        projected_tool_grammar_case(crate::ServerConfig {
            engine_config: onnx_genai::EngineConfig {
                decode_backend: onnx_genai::advanced::engine::EngineDecodeBackend::Ort,
                ..Default::default()
            },
            ..Default::default()
        })
        .await;
    }
    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn projected_tool_grammar_native_backend_ignores_reasoning_examples() {
        projected_tool_grammar_case(crate::ServerConfig {
            engine_config: onnx_genai::EngineConfig {
                decode_backend: onnx_genai::advanced::engine::EngineDecodeBackend::Native,
                ..Default::default()
            },
            ..Default::default()
        })
        .await;
    }
    async fn projected_tool_grammar_case(config: crate::ServerConfig) {
        let scratch = tempfile::tempdir().unwrap();
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-tool-call");
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
            }
        }
        let path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        for (id, text) in [
            (
                22,
                "<tool_call>\n{\"name\":\"weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>",
            ),
            (
                25,
                "<tool_call>{\"name\":\"example_only\",\"arguments\":{}}</tool_call>",
            ),
        ] {
            let old = vocab
                .iter()
                .find(|(_, value)| **value == json!(id))
                .unwrap()
                .0
                .clone();
            vocab.remove(&old);
            vocab.insert(text.to_owned(), json!(id));
        }
        std::fs::write(path, tokenizer.to_string()).unwrap();
        std::fs::write(
            scratch.path().join("tokenizer_config.json"),
            json!({
                "chat_template":"A unused-8{% if messages[-1].role == 'assistant' %}unused-9{{ messages[-1].content }}{% endif %}",
                "response_template":{"start_anchor":"A","fields":{
                    "reasoning_content":{"open":"unused-8","close":"unused-9"},
                    "content":{"close":"<tool-eos>","optional":true}
                }}
            })
            .to_string(),
        )
        .unwrap();
        let router = crate::app(
            crate::AppState::load_with_config(
                scratch.path(),
                Some("projected-tools".into()),
                config,
            )
            .unwrap(),
        );
        for budget in [0, 1] {
            for stream in [false, true] {
                for logprobs in [false, true] {
                    let response = post(router.clone(), json!({
                    "messages":[{"role":"user","content":"hello"}],
                    "tools":[{"type":"function","function":{"name":"weather","parameters":{
                        "type":"object","properties":{"city":{"const":"Paris"}},"required":["city"],"additionalProperties":false
                    }}}],
                    "tool_choice":{"type":"function","function":{"name":"weather"}},
                    "reasoning_budget_tokens":budget,"max_tokens":budget+2,
                    "temperature":0,"logit_bias":{"25":1000,"22":500},"stream":stream,"logprobs":logprobs
                })).await;
                    let status = response.status();
                    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                        .await
                        .unwrap();
                    let text = std::str::from_utf8(&bytes).unwrap();
                    assert_eq!(status, axum::http::StatusCode::OK, "{text}");
                    let values = if stream {
                        text.lines()
                            .filter_map(|line| line.strip_prefix("data: "))
                            .filter(|line| *line != "[DONE]")
                            .map(|line| serde_json::from_str::<Value>(line).unwrap())
                            .collect::<Vec<_>>()
                    } else {
                        vec![serde_json::from_slice::<Value>(&bytes).unwrap()]
                    };
                    assert!(
                        values.iter().all(|value| value.get("error").is_none()),
                        "{text}"
                    );
                    let reasoning = values
                        .iter()
                        .map(|value| {
                            let message = if stream {
                                &value["choices"][0]["delta"]
                            } else {
                                &value["choices"][0]["message"]
                            };
                            message["reasoning_content"].as_str().unwrap_or("")
                        })
                        .collect::<String>();
                    assert_eq!(
                        reasoning,
                        if budget == 0 {
                            ""
                        } else {
                            "<tool_call>{\"name\":\"example_only\",\"arguments\":{}}</tool_call>"
                        },
                        "{text}"
                    );

                    assert!(
                        values.iter().any(|value| {
                            let message = if stream {
                                &value["choices"][0]["delta"]
                            } else {
                                &value["choices"][0]["message"]
                            };
                            message["tool_calls"][0]["function"]["name"] == "weather"
                        }),
                        "{text}"
                    );
                    assert!(
                        values.iter().all(|value| {
                            let message = if stream {
                                &value["choices"][0]["delta"]
                            } else {
                                &value["choices"][0]["message"]
                            };
                            message["tool_calls"].as_array().is_none_or(|calls| {
                                calls
                                    .iter()
                                    .all(|call| call["function"]["name"] != "example_only")
                            })
                        }),
                        "{text}"
                    );
                }
            }
        }
        for stream in [false, true] {
            let response = post(router.clone(), json!({
                "messages":[{"role":"user","content":"hello"}],
                "tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],
                "tool_choice":"auto", "reasoning_budget_tokens":1, "max_tokens":2,
                "temperature":0, "logit_bias":{"25":1000}, "stream":stream
            })).await;
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap();
            let text = std::str::from_utf8(&bytes).unwrap();
            assert_eq!(status, axum::http::StatusCode::OK, "{text}");
            let values = if stream {
                text.lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|line| *line != "[DONE]")
                    .map(|line| serde_json::from_str::<Value>(line).unwrap())
                    .collect::<Vec<_>>()
            } else {
                vec![serde_json::from_slice::<Value>(&bytes).unwrap()]
            };
            assert!(
                values.iter().all(|value| value.get("error").is_none()),
                "{text}"
            );
            assert!(
                values.iter().all(|value| {
                    let message = if stream {
                        &value["choices"][0]["delta"]
                    } else {
                        &value["choices"][0]["message"]
                    };
                    message.get("tool_calls").is_none()
                }),
                "{text}"
            );
            assert!(
                values.iter().any(|value| {
                    let message = if stream {
                        &value["choices"][0]["delta"]
                    } else {
                        &value["choices"][0]["message"]
                    };
                    message["reasoning_content"]
                        .as_str()
                        .is_some_and(|text| text.contains("example_only"))
                }),
                "{text}"
            );
        }
        for stream in [false, true] {
            let response = post(router.clone(), json!({
                "messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"<tool_call>{bad}</tool_call>"}],
                "tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],
                "tool_choice":"auto","continue_final_message":"content","max_tokens":1,"stream":stream
            })).await;
            let status = response.status();
            let content_type = response
                .headers()
                .get(axum::http::header::CONTENT_TYPE)
                .unwrap()
                .to_str()
                .unwrap()
                .to_owned();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap();
            let text = std::str::from_utf8(&bytes).unwrap();
            assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{text}");
            assert!(
                !content_type.contains("text/event-stream"),
                "{content_type}"
            );
            assert!(text.contains("assistant tool prefix"), "{text}");
        }
    }

    #[tokio::test]
    async fn reasoning_budget_wire_banned_closer_is_rejected_before_sse_headers() {
        let (_scratch, state) = model_state();
        let response = post(
            crate::app(state),
            json!({"messages":[{"role":"user","content":"hello"}],
            "reasoning_budget_tokens":0,"stream":true,"logit_bias":{"23":false},"max_tokens":2}),
        )
        .await;
        assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
        assert!(
            !response.headers()[axum::http::header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .contains("event-stream")
        );
        let bytes = axum::body::to_bytes(response.into_body(), 65536)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&bytes).contains("closer token 23 is banned"));
    }
    #[tokio::test]
    async fn reasoning_budget_wire_native_and_legacy_routes_keep_raw_protocol_text() {
        use tower::ServiceExt as _;
        let (_scratch, state) = model_state();
        let router = crate::app(state);
        for path in ["/completion", "/v1/completions"] {
            for stream in [false, true] {
                let mut body = json!({"prompt":"hello tok22","temperature":0,"stream":stream,
                    "reasoning_budget_tokens":0,"reasoning_budget_start_tag":"tok22",
                    "reasoning_budget_end_tag":"tok23","generation_prompt":"tok22","logit_bias":{"4":1000}});
                body[if path == "/completion" {
                    "n_predict"
                } else {
                    "max_tokens"
                }] = json!(2);
                let response = router
                    .clone()
                    .oneshot(
                        axum::http::Request::post(path)
                            .header(axum::http::header::CONTENT_TYPE, "application/json")
                            .body(axum::body::Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), axum::http::StatusCode::OK, "{path}");
                let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
                    .await
                    .unwrap();
                if stream {
                    let text = std::str::from_utf8(&bytes).unwrap();
                    assert!(
                        text.contains("tok23") && text.contains("hello"),
                        "{path}: {text}"
                    );
                    assert!(!text.contains("\"error\":"), "{path}: {text}");
                } else {
                    let result: Value = serde_json::from_slice(&bytes).unwrap();
                    let output = if path == "/completion" {
                        &result["content"]
                    } else {
                        &result["choices"][0]["text"]
                    };
                    assert_eq!(output, "tok23 hello", "{path}: {result}");
                }
            }
        }
    }
    #[tokio::test]
    async fn reasoning_budget_wire_anthropic_enabled_uses_the_real_sampler() {
        use tower::ServiceExt as _;
        let (_scratch, state) = model_state();
        let router = crate::app(state);
        for stream in [false, true] {
            let body = json!({"model":"budget-wire","messages":[{"role":"user","content":"hello"}],
                "thinking":{"type":"enabled","budget_tokens":0},"max_tokens":2,
                "temperature":0,"logit_bias":{"4":1000},"stream":stream});
            let response = router
                .clone()
                .oneshot(
                    axum::http::Request::post("/v1/messages")
                        .header(axum::http::header::CONTENT_TYPE, "application/json")
                        .body(axum::body::Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), axum::http::StatusCode::OK);
            let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
                .await
                .unwrap();
            if stream {
                let text = std::str::from_utf8(&bytes).unwrap();
                assert!(text.contains("hello"), "{text}");
                assert!(!text.contains("\"type\":\"error\""), "{text}");
            } else {
                let result: Value = serde_json::from_slice(&bytes).unwrap();
                assert!(
                    result["content"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|part| part["type"] == "text" && part["text"] == "hello"),
                    "{result}"
                );
                assert_eq!(result["usage"]["output_tokens"], 2, "{result}");
            }
        }
    }
    #[test]
    fn reasoning_budget_wire_optional_control_does_not_break_parser_only_models() {
        let tokenizer = tokenizer();
        let mut options = GenerateOptions::default();
        let template = ResponseTemplate::compile(&json!({"start_anchor":"anchor","fields":{
            "reasoning_content":{"open":"[r]","close":"[/r]"},"content":{}
        }}))
        .unwrap();
        let hint = ReasoningRequest::extract(&request(json!({"reasoning_control":true}))).unwrap();
        hint.apply(
            &mut options,
            &tokenizer,
            BudgetContext::Chat {
                template: Some(&template),
                prompt: "anchor[r]",
            },
        )
        .unwrap();
        assert!(options.reasoning_budget.is_none());
        let finite = ReasoningRequest::extract(&request(
            json!({"reasoning_control":true,"reasoning_budget_tokens":0}),
        ))
        .unwrap();
        assert!(
            finite
                .apply(
                    &mut options,
                    &tokenizer,
                    BudgetContext::Chat {
                        template: Some(&template),
                        prompt: "anchor[r]"
                    }
                )
                .is_err()
        );
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn reasoning_budget_wire_native_backend_observes_the_mandatory_budget() {
        let (_scratch, state) = model_state_with_config(crate::ServerConfig {
            engine_config: onnx_genai::EngineConfig {
                decode_backend: onnx_genai::advanced::engine::EngineDecodeBackend::Native,
                ..Default::default()
            },
            ..Default::default()
        });
        let router = crate::app(state);
        for budget in [0, 1] {
            let response=post(router.clone(),json!({"messages":[{"role":"user","content":"hello"}],
                "reasoning_budget_tokens":budget,"max_tokens":budget+2,"temperature":0,"logit_bias":{"4":1000}})).await;
            assert_eq!(response.status(), axum::http::StatusCode::OK);
            let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
                .await
                .unwrap();
            let result: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(
                result["choices"][0]["message"]["content"], "hello",
                "{result}"
            );
            assert_eq!(
                result["choices"][0]["message"]["reasoning_content"]
                    .as_str()
                    .unwrap_or(""),
                if budget == 0 { "" } else { "hello" },
                "{result}"
            );
        }
    }
}
