//! Resolve startup output constraints before deserializing request parameters.
//!
//! Presence matters: an explicit response_format (including null) opts out of
//! the startup chat schema. Resolve on the original object, not Option fields.

use serde_json::{Map, Value};

#[derive(Clone, Debug, PartialEq)]
pub struct OutputConstraintDefault(std::sync::Arc<ResolvedConstraint>);

#[derive(Clone, Debug, PartialEq)]
struct ResolvedConstraint {
    value: std::sync::Arc<Constraint>,
    origin: ConstraintOrigin,
}

#[derive(Clone, Debug, PartialEq)]
enum ConstraintOrigin {
    Preset {
        key: String,
        origin: crate::model_preset::OptionOrigin,
        file: Option<std::path::PathBuf>,
    },
    GrammarArgument,
    SchemaArgument,
    GrammarFile(std::path::PathBuf),
    SchemaFile(std::path::PathBuf),
}

#[derive(Clone, Debug, PartialEq)]
enum Constraint {
    Grammar(String),
    JsonSchema(Value),
}

/// Native sampling interprets an explicitly null schema as any JSON object.
/// Resolve it before Option deserialization discards field presence.
pub fn apply_completion_defaults(
    body: &mut Map<String, Value>,
    default: Option<&OutputConstraintDefault>,
) -> Option<OutputConstraintDefault> {
    if let Some(grammar) = body.get("grammar") {
        let inherits_startup = grammar.is_null() || grammar.as_str() == Some("");
        // Native field selection chooses grammar by presence, even when empty.
        // Keep malformed grammar values for typed diagnostics, while ignoring
        // the schema field that the upstream sampler would not evaluate.
        body.remove("json_schema");
        if !inherits_startup {
            return None;
        }
    } else if body.get("json_schema") == Some(&Value::Null) {
        body.insert("json_schema".into(), serde_json::json!({"type":"object"}));
    }
    default.and_then(|default| default.apply_completion(body))
}

impl OutputConstraintDefault {
    pub fn grammar(grammar: String) -> anyhow::Result<Self> {
        use anyhow::Context;
        let limit = nxrt_engine::GenerateOptions::default().max_constraint_bytes;
        anyhow::ensure!(
            grammar.len() <= limit,
            "startup grammar exceeds the {limit}-byte constraint budget; shorten --grammar or --grammar-file"
        );
        let request: crate::types::ChatCompletionRequest =
            serde_json::from_value(serde_json::json!({"messages":[],"grammar":grammar}))?;
        request.validate_grammar().context("invalid startup grammar; correct --grammar or --grammar-file before starting the server")?;
        Ok(Self(std::sync::Arc::new(ResolvedConstraint {
            value: std::sync::Arc::new(Constraint::Grammar(grammar)),
            origin: ConstraintOrigin::GrammarArgument,
        })))
    }

    pub fn json_schema(schema: &str) -> anyhow::Result<Self> {
        use anyhow::Context;
        let limit = nxrt_engine::GenerateOptions::default().max_constraint_bytes;
        anyhow::ensure!(
            schema.len() <= limit,
            "startup JSON Schema exceeds the {limit}-byte constraint budget; shorten --json-schema or --json-schema-file"
        );
        let document: crate::types::JsonSchemaDocument = serde_json::from_str(schema)
            .context("invalid startup JSON Schema; supply an object or boolean using --json-schema or --json-schema-file")?;
        let schema = document.into_raw_value();
        anyhow::ensure!(
            nxrt_engine::byte_grammar::json_schema_is_satisfiable(&schema)
                .context("cannot compile startup JSON Schema; supply a supported schema using --json-schema or --json-schema-file")?,
            "startup JSON Schema has no valid output; supply a satisfiable schema using --json-schema or --json-schema-file"
        );
        Ok(Self(std::sync::Arc::new(ResolvedConstraint {
            value: std::sync::Arc::new(Constraint::JsonSchema(schema)),
            origin: ConstraintOrigin::SchemaArgument,
        })))
    }

    pub fn with_file_origin(mut self, path: std::path::PathBuf) -> Self {
        let resolved = std::sync::Arc::make_mut(&mut self.0);
        resolved.origin = match &*resolved.value {
            Constraint::Grammar(_) => ConstraintOrigin::GrammarFile(path),
            Constraint::JsonSchema(_) => ConstraintOrigin::SchemaFile(path),
        };
        self
    }

    pub fn with_preset_origin(
        mut self,
        key: &str,
        origin: crate::model_preset::OptionOrigin,
    ) -> Self {
        let resolved = std::sync::Arc::make_mut(&mut self.0);
        let file = match &resolved.origin {
            ConstraintOrigin::GrammarFile(path) | ConstraintOrigin::SchemaFile(path) => {
                Some(path.clone())
            }
            _ => None,
        };
        resolved.origin = ConstraintOrigin::Preset {
            key: key.into(),
            origin,
            file,
        };
        self
    }

    pub fn error_context(&self) -> String {
        let source = match &self.0.origin {
            ConstraintOrigin::Preset { key, origin, file } => format!(
                "preset {key} from {origin:?}{}",
                file.as_ref()
                    .map(|p| format!("; constraint file {}", p.display()))
                    .unwrap_or_default()
            ),
            ConstraintOrigin::GrammarArgument => "--grammar".to_owned(),
            ConstraintOrigin::SchemaArgument => "--json-schema".to_owned(),
            ConstraintOrigin::GrammarFile(path) => format!("--grammar-file {}", path.display()),
            ConstraintOrigin::SchemaFile(path) => format!("--json-schema-file {}", path.display()),
        };
        format!("selected startup constraint from {source}")
    }

    pub fn retained_payload_bytes(&self) -> anyhow::Result<usize> {
        match &*self.0.value {
            Constraint::Grammar(text) => Ok(text.len()),
            Constraint::JsonSchema(value) => Ok(serde_json::to_vec(value)?.len()),
        }
    }

    pub fn advertised_parameter(&self) -> (&'static str, Value) {
        match &*self.0.value {
            Constraint::Grammar(grammar) => ("grammar", Value::String(grammar.clone())),
            Constraint::JsonSchema(schema) => ("json_schema", schema.clone()),
        }
    }

    fn apply_completion(&self, body: &mut Map<String, Value>) -> Option<Self> {
        if body.contains_key("json_schema") {
            return None;
        }
        // response_format is a chat control, not a native sampler override.
        // Keep the pre-existing raw extension when no operator default exists;
        // inheriting an operator default follows the native field selection.
        body.remove("response_format");
        // The native startup sampler compiles {} as any JSON value. The
        // shared wire DTO deliberately resolves an explicit empty document to
        // an object; use the standard equivalent true schema only for this
        // selected startup owner, retaining its authored {} in /props.
        match &*self.0.value {
            Constraint::JsonSchema(Value::Object(schema)) if schema.is_empty() => {
                body.insert("json_schema".into(), Value::Bool(true));
            }
            _ => self.insert(body),
        }
        Some(self.clone())
    }

    pub fn apply_chat(&self, body: &mut Map<String, Value>) -> Option<Self> {
        let uses_tools = body
            .get("tools")
            .and_then(Value::as_array)
            .is_some_and(|tools| !tools.is_empty())
            && body.get("tool_choice").and_then(Value::as_str) != Some("none");
        if uses_tools {
            return None;
        }
        if body
            .get("grammar")
            .is_some_and(|value| !value.is_null() && !value.is_string())
        {
            // Keep malformed request values visible to typed deserialization.
            return None;
        }
        let has_grammar = body
            .get("grammar")
            .and_then(Value::as_str)
            .is_some_and(|grammar| !grammar.is_empty());
        let has_schema = body
            .get("json_schema")
            .is_some_and(|value| !value.is_null());
        if has_grammar || has_schema {
            return None;
        }
        if self.format_overrides(
            body.contains_key("response_format"),
            has_json_response_format(body),
        ) {
            return None;
        }
        self.insert(body);
        Some(self.clone())
    }

    // Explicit plain text suppresses a schema default. Only a JSON format
    // suppresses a grammar default. The raw adapter additionally tracks null.
    fn format_overrides(&self, present: bool, json: bool) -> bool {
        match &*self.0.value {
            Constraint::Grammar(_) => json,
            Constraint::JsonSchema(_) => present,
        }
    }

    /// Resolve a typed request without serializing its messages or media.
    /// Typed callers use `Some(ResponseFormat::Text)` to opt out of a default
    /// schema. For raw JSON with explicit null, call `apply_chat` before parsing.
    pub fn apply_typed_chat(
        &self,
        request: &mut crate::types::ChatCompletionRequest,
    ) -> anyhow::Result<()> {
        use crate::types::{ResponseFormat, ToolChoice, ToolChoiceMode};
        let uses_tools = request
            .tools
            .as_ref()
            .is_some_and(|tools| !tools.is_empty())
            && !matches!(
                &request.tool_choice,
                Some(ToolChoice::Mode(ToolChoiceMode::None))
            );
        let format = request.response_format.as_ref();
        if uses_tools
            || request
                .grammar
                .as_ref()
                .is_some_and(|grammar| !grammar.is_empty())
            || request.json_schema.is_some()
            || self.format_overrides(
                format.is_some(),
                matches!(
                    format,
                    Some(ResponseFormat::JsonObject { .. } | ResponseFormat::JsonSchema { .. })
                ),
            )
        {
            return Ok(());
        }
        match &*self.0.value {
            Constraint::Grammar(text) => request.grammar = Some(text.clone()),
            Constraint::JsonSchema(schema) => {
                request.json_schema = Some(serde_json::from_value(schema.clone())?)
            }
        }
        request.startup_constraint = Some(self.clone());
        Ok(())
    }

    fn insert(&self, body: &mut Map<String, Value>) {
        let (field, value) = self.advertised_parameter();
        body.insert(field.into(), value);
    }
}

fn has_json_response_format(body: &Map<String, Value>) -> bool {
    matches!(
        body.get("response_format")
            .and_then(|value| value.get("type"))
            .and_then(Value::as_str),
        Some("json_object" | "json_schema")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn startup_empty_schema_preserves_raw_any_and_chat_object_contracts() {
        let owner = OutputConstraintDefault::json_schema("{}").unwrap();
        assert_eq!(owner.advertised_parameter(), ("json_schema", json!({})));
        let mut native = Map::new();
        assert!(apply_completion_defaults(&mut native, Some(&owner)).is_some());
        assert_eq!(native["json_schema"], json!(true));
        let mut chat = Map::new();
        assert!(owner.apply_chat(&mut chat).is_some());
        assert_eq!(chat["json_schema"], json!({}));
        let projected: crate::types::JsonSchemaDocument =
            serde_json::from_value(chat["json_schema"].clone()).unwrap();
        assert_eq!(projected.resolved_value(), json!({"type":"object"}));
        for schema in [json!({}), json!({"type":"object"})] {
            let mut explicit = json!({"json_schema":schema}).as_object().unwrap().clone();
            assert!(apply_completion_defaults(&mut explicit, Some(&owner)).is_none());
            let document: crate::types::JsonSchemaDocument =
                serde_json::from_value(explicit["json_schema"].clone()).unwrap();
            assert_eq!(document.resolved_value(), json!({"type":"object"}));
        }
        let typed = OutputConstraintDefault::json_schema(r#"{"type":"object"}"#).unwrap();
        let mut native = Map::new();
        assert!(apply_completion_defaults(&mut native, Some(&typed)).is_some());
        assert_eq!(native["json_schema"], json!({"type":"object"}));
    }

    #[test]
    fn startup_default_model_origins_share_payload_backing() {
        use crate::model_preset::OptionOrigin;
        for owner in [
            OutputConstraintDefault::grammar("root ::= \"world\"".into()).unwrap(),
            OutputConstraintDefault::json_schema(r#"{"const":"world"}"#).unwrap(),
        ] {
            let first = owner
                .clone()
                .with_preset_origin("constraint", OptionOrigin::Catalog { id: "first".into() });
            let second = owner.clone().with_preset_origin(
                "constraint",
                OptionOrigin::Catalog {
                    id: "second".into(),
                },
            );
            assert!(std::sync::Arc::ptr_eq(&owner.0.value, &first.0.value));
            assert!(std::sync::Arc::ptr_eq(&first.0.value, &second.0.value));
            assert!(first.error_context().contains("first"));
            assert!(second.error_context().contains("second"));
        }
    }

    #[test]
    fn startup_native_response_format_does_not_override_selected_operator_constraint() {
        let default = OutputConstraintDefault::json_schema(r#"{"const":"world"}"#).unwrap();
        for format in [
            json!({"type":"json_object"}),
            json!({"type":"json_schema","json_schema":{"name":"other","schema":{"const":"other"}}}),
        ] {
            for grammar in [None, Some(Value::Null), Some(json!(""))] {
                let mut body = json!({"response_format":format})
                    .as_object()
                    .unwrap()
                    .clone();
                if let Some(grammar) = grammar {
                    body.insert("grammar".into(), grammar);
                }
                assert!(apply_completion_defaults(&mut body, Some(&default)).is_some());
                assert!(!body.contains_key("response_format"));
                assert_eq!(body["json_schema"], json!({"const":"world"}));
            }
            let mut extension = json!({"response_format":format})
                .as_object()
                .unwrap()
                .clone();
            assert!(apply_completion_defaults(&mut extension, None).is_none());
            assert_eq!(extension["response_format"], format);
        }
    }

    #[test]
    fn startup_default_owner_cannot_be_supplied_by_request_json() {
        let request: crate::types::ChatCompletionRequest = serde_json::from_value(
            json!({"messages":[],"startup_constraint":{"grammar":"forged","path":"forged-file"}}),
        )
        .unwrap();
        assert!(request.startup_constraint.is_none());
    }

    #[test]
    fn startup_native_grammar_presence_ignores_schema_with_and_without_defaults() {
        let default = OutputConstraintDefault::json_schema(r#"{"const":"world"}"#).unwrap();
        for default in [None, Some(&default)] {
            for grammar in [
                Value::Null,
                serde_json::json!(""),
                serde_json::json!(r#"root ::= "request""#),
            ] {
                let inherits = grammar.is_null() || grammar == "";
                let mut body = serde_json::json!({"grammar":grammar,"json_schema":false})
                    .as_object()
                    .unwrap()
                    .clone();
                let selected = apply_completion_defaults(&mut body, default);
                assert_eq!(selected.is_some(), inherits && default.is_some());
                if inherits {
                    assert_eq!(body.get("grammar"), Some(&grammar));
                    assert_eq!(
                        body.get("json_schema"),
                        default.map(|value| value.advertised_parameter().1).as_ref()
                    );
                } else {
                    assert_eq!(body["grammar"], grammar);
                    assert!(!body.contains_key("json_schema"));
                }
            }
        }
    }

    #[test]
    fn startup_native_null_schema_selects_any_object_even_without_a_default() {
        let default = OutputConstraintDefault::json_schema(r#"{"const":"world"}"#).unwrap();
        for default in [None, Some(&default)] {
            let mut body = serde_json::json!({"json_schema":null})
                .as_object()
                .unwrap()
                .clone();
            assert!(apply_completion_defaults(&mut body, default).is_none());
            assert_eq!(body["json_schema"], serde_json::json!({"type":"object"}));
        }
    }

    #[test]
    fn startup_constraints_reject_impossible_or_malformed_documents() {
        let error = OutputConstraintDefault::json_schema("false")
            .unwrap_err()
            .to_string();
        assert!(error.contains("no valid output"), "{error}");
        let error = OutputConstraintDefault::json_schema("[]")
            .unwrap_err()
            .to_string();
        assert!(error.contains("startup JSON Schema"), "{error}");
        assert!(OutputConstraintDefault::grammar("root ::= ?".into()).is_err());
    }

    #[test]
    fn startup_user_grammar_survives_empty_grammar_and_plain_text_requests() {
        let default = OutputConstraintDefault::grammar("root ::= \"world\"".into()).unwrap();
        for fields in [
            json!({}),
            json!({"grammar":""}),
            json!({"response_format":null}),
            json!({"response_format":{"type":"text"}}),
        ] {
            let mut body = fields.as_object().unwrap().clone();
            assert!(default.apply_chat(&mut body).is_some());
            assert_eq!(body["grammar"], "root ::= \"world\"");
        }
        let mut invalid = json!({"grammar":42}).as_object().unwrap().clone();
        assert!(default.apply_chat(&mut invalid).is_none());
        assert_eq!(invalid["grammar"], 42);
        let mut explicit = json!({"response_format":{"type":"json_object"}})
            .as_object()
            .unwrap()
            .clone();
        assert!(default.apply_chat(&mut explicit).is_none());
        assert!(!explicit.contains_key("grammar"));
    }

    #[test]
    fn native_empty_grammar_retains_startup_constraint_and_ignores_request_schema() {
        let defaults = [
            OutputConstraintDefault::grammar("root ::= \"world\"".into()).unwrap(),
            OutputConstraintDefault::json_schema(r#"{"const":"world"}"#).unwrap(),
        ];
        for default in defaults {
            for fields in [
                json!({"grammar":""}),
                json!({"grammar":"","json_schema":{"const":"other"}}),
                json!({"response_format":{"type":"text"}}),
            ] {
                let mut body = fields.as_object().unwrap().clone();
                assert!(apply_completion_defaults(&mut body, Some(&default)).is_some());
                let (field, value) = default.advertised_parameter();
                assert_eq!(body[field], value);
            }
        }
    }

    #[test]
    fn startup_schema_obeys_explicit_request_and_tool_precedence() {
        let defaults = OutputConstraintDefault::json_schema(r#"{"const":"world"}"#).unwrap();
        for override_fields in [
            json!({"response_format":null}),
            json!({"response_format":{"type":"text"}}),
            json!({"json_schema":{"const":"other"}}),
            json!({"grammar":"root ::= \"other\""}),
            json!({"tools":[{"type":"function","function":{"name":"lookup"}}]}),
        ] {
            let mut body = override_fields.as_object().unwrap().clone();
            let before = body.clone();
            assert!(defaults.apply_chat(&mut body).is_none());
            assert_eq!(body, before);
        }
        for fields in [
            json!({}),
            json!({"grammar":"","json_schema":null}),
            json!({"tools":[]}),
            json!({"tools":[{"type":"function","function":{"name":"lookup"}}],"tool_choice":"none"}),
        ] {
            let mut body = fields.as_object().unwrap().clone();
            assert!(defaults.apply_chat(&mut body).is_some());
            assert_eq!(body["json_schema"], json!({"const":"world"}));
        }
    }
}

#[cfg(test)]
mod typed_defaults {
    use super::*;
    use crate::types::ChatCompletionRequest;
    #[test]
    fn typed_and_serialized_defaults_select_the_same_owner() {
        let defaults = [
            OutputConstraintDefault::grammar("root ::= \"a\"".into()).unwrap(),
            OutputConstraintDefault::json_schema("{}").unwrap(),
        ];
        for default in defaults {
            for fields in [
                serde_json::json!({}),
                serde_json::json!({"response_format":{"type":"text"}}),
                serde_json::json!({"response_format":{"type":"json_object"}}),
                serde_json::json!({"grammar":"root ::= \"b\""}),
                serde_json::json!({"json_schema":true}),
                serde_json::json!({"tools":[{"type":"function","function":{"name":"example"}}]}),
                serde_json::json!({"tools":[{"type":"function","function":{"name":"example"}}],"tool_choice":"none"}),
            ] {
                let mut body = fields;
                body["messages"] = serde_json::json!([{"role":"user","content":"hello"}]);
                let mut typed: ChatCompletionRequest =
                    serde_json::from_value(body.clone()).unwrap();
                default.apply_typed_chat(&mut typed).unwrap();
                let owner = default.apply_chat(body.as_object_mut().unwrap());
                let expected: ChatCompletionRequest = serde_json::from_value(body).unwrap();
                assert_eq!(typed.startup_constraint, owner);
                assert_eq!(typed.grammar, expected.grammar);
                assert_eq!(
                    typed.json_schema.map(|x| x.into_raw_value()),
                    expected.json_schema.map(|x| x.into_raw_value())
                );
            }
        }
    }
}
