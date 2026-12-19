//! Wire aliases and operator defaults for reasoning controls.
use crate::types::ChatCompletionRequest;
use anyhow::{Context, ensure};
use nxrt_engine::{
    GenerateOptions,
    reasoning::{BudgetContext, ReasoningTextControls},
};
use nxrt_model_io::Tokenizer;
use serde::Deserialize;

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
pub struct ReasoningRequest {
    reasoning_budget_tokens: Option<i64>,
    thinking_budget_tokens: Option<i64>,
    reasoning_budget_start_tag: Option<String>,
    reasoning_budget_end_tags: Option<Vec<String>>,
    reasoning_budget_end_tag: Option<String>,
    #[serde(default)]
    reasoning_budget_message: Option<String>,
    #[serde(default)]
    pub reasoning_control: bool,
    generation_prompt: Option<String>,
}
/// The upstream chat wrapper normalizes -1 and injects its operator message.
/// Raw/legacy schema requests instead preserve explicit -1 and message absence.
#[derive(Clone, Copy)]
pub enum DefaultsContext {
    Chat,
    Raw,
}

impl ReasoningRequest {
    pub fn is_field(name: &str) -> bool {
        FIELDS.contains(&name)
    }
    pub fn extract(request: &ChatCompletionRequest) -> anyhow::Result<Self> {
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
    pub fn with_defaults(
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
    fn end_override(&self) -> Option<&[String]> {
        self.reasoning_budget_end_tags.as_deref().or_else(|| {
            self.reasoning_budget_end_tag
                .as_ref()
                .map(std::slice::from_ref)
        })
    }

    pub fn apply(
        &self,
        options: &mut GenerateOptions,
        tokenizer: &Tokenizer,
        context: BudgetContext<'_>,
    ) -> anyhow::Result<()> {
        ReasoningTextControls {
            max_tokens: self.limit(),
            start: self.reasoning_budget_start_tag.as_deref(),
            ends: self.end_override(),
            message: self.reasoning_budget_message.as_deref(),
            control: self.reasoning_control,
            generation_prompt: self.generation_prompt.as_deref(),
        }
        .apply(options, tokenizer, context)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_engine::{config::GenerateConstraint, response_template::ResponseTemplate};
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
                        template: declared.map(AsRef::as_ref),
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
}
