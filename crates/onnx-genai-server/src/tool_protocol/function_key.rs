//! Generation spelling for the function-name-as-key JSON dialect. Each tool's
//! parameter document stays an independent %json root: do not relocate $defs,
//! anchors, relative references or dialect into an envelope JSON Schema.
use super::*;

pub(super) fn validate_request(request: &ChatCompletionRequest) -> Result<(), ToolProtocolError> {
    validate_untrusted_request_values(request, "function-key-json", "v1")?;
    if matches!(
        request.tool_choice,
        Some(ToolChoice::Mode(ToolChoiceMode::Required))
    ) && request.tools.as_ref().is_none_or(Vec::is_empty)
    {
        return Err(ToolProtocolError("function-key-json@v1 tool_choice required needs at least one offered function in tools".into()));
    }
    if let Some(ToolChoice::Specific(choice)) = &request.tool_choice {
        if choice.kind != "function"
            || !request
                .tools
                .as_deref()
                .unwrap_or_default()
                .iter()
                .any(|tool| tool.kind == "function" && tool.function.name == choice.function.name)
        {
            return Err(ToolProtocolError(format!(
                "function-key-json@v1 tool_choice.function.name {:?} was not offered in tools; select an offered function",
                choice.function.name
            )));
        }
    }
    Ok(())
}

pub(super) fn constraint(
    request: &ChatCompletionRequest,
    maximum_calls: usize,
) -> Result<ToolOutputConstraint, ToolProtocolError> {
    validate_request(request)?;
    // The frozen source oracle selects the standalone response JSON branch
    // before tool grammar. Its markup inside JSON strings is ordinary data.
    if request.response_schema().is_some() {
        return Ok(ToolOutputConstraint::Unchanged);
    }
    if !(1..=MAX_TOOL_CALLS).contains(&maximum_calls) {
        return Err(ToolProtocolError(format!(
            "function-key-json@v1 maximum_calls must be 1 to {MAX_TOOL_CALLS}"
        )));
    }
    let Some(schemas) = forced_tool_choice_schemas(request)? else {
        return Ok(ToolOutputConstraint::Unchanged);
    };
    // Source-only preparation: schema compilation belongs to the actual
    // Engine request owner. One ordered document map fixes root ordinals for
    // both envelope generation and parameter observation.
    let parameters = request
        .tools
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|tool| Ok((tool.function.name.clone(), tool_argument_schema(tool)?)))
        .collect::<Result<BTreeMap<_, _>, ToolProtocolError>>()?;
    let ordinals = parameters
        .keys()
        .enumerate()
        .map(|(index, name)| (name.as_str(), index))
        .collect::<BTreeMap<_, _>>();
    let selected = Some(
        schemas
            .iter()
            .map(|(tool, _)| tool.function.name.clone())
            .collect(),
    );
    let mut alternatives = Vec::new();
    let mut rules = String::new();
    for (index, (tool, _schema)) in schemas.into_iter().enumerate() {
        let root_index = ordinals.get(tool.function.name.as_str()).ok_or_else(||
            ToolProtocolError(format!("selected function {:?} has no offered parameter document; repair tools/tool_choice", tool.function.name)))?;
        let rule = format!("function_{index}");
        alternatives.push(rule.clone());
        let name = serde_json::to_string(&serde_json::json!({"const":tool.function.name}))
            .map_err(|error| ToolProtocolError(error.to_string()))?;
        rules.push_str(&format!("{rule}: \"{{\" ws {rule}_name ws \":\" ws {rule}_arguments ws \"}}\"\n{rule}_name: %json {name}\n{rule}_arguments: @parameter_{root_index}\n"));
    }
    if alternatives.is_empty() {
        return Err(ToolProtocolError("function-key-json@v1 forced choice has no selected offered functions; provide tools or choose automatic/none".into()));
    }
    // before_N recognizes exactly strings not containing the trigger: a
    // deterministic regular prefix automaton, without unsupported lookahead.
    // This marker has one '<'; a mismatch '<' restarts at state1.
    let trigger = "<|tools_prefix|>";
    let chars: Vec<char> = trigger.chars().collect();
    let mut grammar = format!(
        "start: before_0 \"<|tools_prefix|>\" ws \"[\" ws call sequence_0 ws \"]\" ws (\"<|tools_suffix|>\")? after\nws: /[ \\t\\r\\n]+/?\ncall: {}\nafter: /[\\s\\S]*/\n",
        alternatives.join(" | ")
    );
    grammar.push_str("before_0: /[^<]/ before_0 | \"<\" before_1 | \"\"\n");
    for index in 1..chars.len() {
        let expected = chars[index];
        let expected_literal = serde_json::to_string(&expected.to_string())
            .map_err(|e| ToolProtocolError(e.to_string()))?;
        grammar.push_str(&format!(
            "before_{index}: /[^<{expected}]/ before_0 | \"<\" before_1"
        ));
        if index + 1 < chars.len() {
            grammar.push_str(&format!(" | {expected_literal} before_{}", index + 1));
        }
        grammar.push_str(" | \"\"\n");
    }
    // A finite grammar bound matches the inbound parser's complete batch cap.
    // required/specific always emit >=1. Auto/none retain response_format.
    for index in 0..maximum_calls {
        if index + 1 == maximum_calls {
            grammar.push_str(&format!("sequence_{index}: \"\"\n"));
        } else {
            grammar.push_str(&format!(
                "sequence_{index}: (ws \",\" ws call sequence_{})?\n",
                index + 1
            ));
        }
    }
    grammar.push_str(&rules);
    Ok(ToolOutputConstraint::Set(Some(
        GenerateConstraint::LarkCatalog {
            grammar,
            parameters,
            selected,
            spelling: onnx_genai_engine::GrammarSpelling::Literal,
            prefix: String::new(),
        },
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_genai_engine::byte_grammar::GrammarCandidate;
    use serde_json::json;
    #[test]
    fn function_key_grammar_preserves_root_refs_atomic_keys_and_exact_batch_bound() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model":"fixture", "messages":[{"role":"user","content":"lookup"}],
            "tools":[{"type":"function","function":{"name":"read","parameters":{"$id":"https://example.invalid/args","$defs":{"A":{"type":"object","properties":{"x":{"const":1}},"required":["x"],"additionalProperties":false}},"$ref":"#/$defs/A"}}},
                     {"type":"function","function":{"name":"read_more","parameters":{"type":"object","properties":{"x":{"const":2}},"required":["x"],"additionalProperties":false}}}],
            "tool_choice":"required"
        })).unwrap();
        for maximum in [1, 2] {
            let ToolOutputConstraint::Set(Some(GenerateConstraint::LarkCatalog {
                grammar,
                parameters,
                ..
            })) = constraint(&request, maximum).unwrap()
            else {
                panic!("forced choice lost its envelope")
            };
            let cursor =
                super::super::catalog_cursor_for_test(&grammar, &parameters, 16384).unwrap();
            for (body, expected) in [
                (r#"[{"read":{"x":1}}]"#, true),
                (r#"[{"read_more":{"x":2}}]"#, true),
                (r#"[{"read":{"x":2}}]"#, false),
                (r#"[{"read":{"x":1},"read_more":{"x":2}}]"#, false),
                (r#"[{"read":{"x":1},"read":{"x":1}}]"#, false),
                (r#"[{"read":{"x":1}},{"read_more":{"x":2}}]"#, maximum == 2),
            ] {
                let text = format!("<|tools_prefix|>{body}<|tools_suffix|>");
                assert_eq!(
                    matches!(
                        cursor.preview_root(text.as_bytes()).unwrap(),
                        GrammarCandidate::Viable { complete: true }
                    ),
                    expected,
                    "{text} maximum={maximum}"
                );
            }
        }
    }
    #[test]
    fn function_key_auto_none_preserve_response_format_and_specific_selects_one_root() {
        for mode in [json!("auto"), json!("none")] {
            let request: ChatCompletionRequest = serde_json::from_value(json!({"model":"fixture","messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":mode,"response_format":{"type":"json_object"}})).unwrap();
            assert!(matches!(
                constraint(&request, 1).unwrap(),
                ToolOutputConstraint::Unchanged
            ));
        }
        let request: ChatCompletionRequest = serde_json::from_value(json!({"model":"fixture","messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"f_more"}}],"tool_choice":{"type":"function","function":{"name":"f_more"}}})).unwrap();
        let ToolOutputConstraint::Set(Some(GenerateConstraint::LarkCatalog {
            grammar,
            parameters,
            ..
        })) = constraint(&request, 1).unwrap()
        else {
            panic!("specific choice lost grammar")
        };
        let cursor = super::super::catalog_cursor_for_test(&grammar, &parameters, 16384).unwrap();
        assert!(matches!(
            cursor
                .preview_root(b"<|tools_prefix|>[{\"f_more\":{}}]<|tools_suffix|>")
                .unwrap(),
            GrammarCandidate::Viable { complete: true }
        ));
        assert!(matches!(
            cursor
                .preview_root(b"<|tools_prefix|>[{\"f\":{}}]<|tools_suffix|>")
                .unwrap(),
            GrammarCandidate::Rejected { .. }
        ));
    }
    #[test]
    fn function_key_response_schema_priority_and_parallel_request_share_exact_policy() {
        let protocol = ToolProtocol(ParsedToolProtocol::FunctionKeyJsonV1);
        for parallel in [false, true] {
            let request: ChatCompletionRequest = serde_json::from_value(json!({"model":"fixture","messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}],"tool_choice":"required","parallel_tool_calls":parallel})).unwrap();
            let policy = request_policy(&request, Some(&protocol)).unwrap();
            assert_eq!(
                policy.maximum_calls(),
                if parallel { MAX_TOOL_CALLS } else { 1 }
            );
            assert!(matches!(policy.requirement(), ToolCallPolicy::Required));
            assert!(policy.parameter_schemas().unwrap().contains_key("read"));
        }
        let request: ChatCompletionRequest = serde_json::from_value(json!({"model":"fixture","messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"read"}}],"tool_choice":"required","response_format":{"type":"json_object"}})).unwrap();
        assert_eq!(
            request_policy(&request, Some(&protocol)).unwrap(),
            ToolCallPolicy::Disabled
        );
        assert!(matches!(
            constraint(&request, 1).unwrap(),
            ToolOutputConstraint::Unchanged
        ));
        let unknown:ChatCompletionRequest=serde_json::from_value(json!({"model":"fixture","messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"read"}}],"tool_choice":{"type":"function","function":{"name":"missing"}}})).unwrap();
        assert!(
            validate_request(&unknown)
                .unwrap_err()
                .to_string()
                .contains("not offered")
        );
    }
    #[test]
    fn function_key_grammar_content_and_optional_suffix_agree_with_authoritative_parser() {
        let request:ChatCompletionRequest=serde_json::from_value(json!({"model":"fixture","messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"x":{"const":1}},"required":["x"],"additionalProperties":false}}}],"tool_choice":"required"})).unwrap();
        let ToolOutputConstraint::Set(Some(GenerateConstraint::LarkCatalog {
            grammar,
            parameters,
            ..
        })) = constraint(&request, 2).unwrap()
        else {
            panic!("missing grammar")
        };
        let cursor = super::super::catalog_cursor_for_test(&grammar, &parameters, 32768).unwrap();
        for text in [
            "before<|tools_prefix|>[{\"f\":{\"x\":1}}]<|tools_suffix|>after",
            "<x<|tools_prefix|>[{\"f\":{\"x\":1}}]after",
            "<|tools_prefix|>[{\"f\":{\"x\":1}},{\"f\":{\"x\":1}}]",
            "<|tools_prefix|>[{\"f\":{\"x\":1}}]<|tools_suf",
        ] {
            assert!(
                matches!(
                    ParsedToolProtocol::FunctionKeyJsonV1.parse(text),
                    onnx_genai_metadata::ToolParseOutcome::CompleteSoFar(_)
                ),
                "{text}"
            );
            assert!(
                matches!(
                    cursor.preview_root(text.as_bytes()).unwrap(),
                    GrammarCandidate::Viable { complete: true }
                ),
                "{text}"
            );
        }
        assert!(matches!(
            cursor.preview_root(b"before only").unwrap(),
            GrammarCandidate::Viable { complete: false }
        ));
    }
}
