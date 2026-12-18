//! Text grammar for the wire envelope; argument documents remain independent
//! roots linked by the caller, in the same order as the catalog's keys.

use super::{MAX_TOOL_CALL_ID_BYTES, MAX_TOOL_CALLS, TAGGED_JSON_MARKERS, ToolProtocolError};
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn selected_roots<'a>(
    arguments: &BTreeMap<String, Value>,
    selected: impl IntoIterator<Item = &'a str>,
) -> Result<Vec<(&'a str, usize)>, ToolProtocolError> {
    let ordinals = arguments
        .keys()
        .enumerate()
        .map(|(index, name)| (name.as_str(), index))
        .collect::<BTreeMap<_, _>>();
    let roots = selected
        .into_iter()
        .map(|name| {
            let index = ordinals.get(name).copied().ok_or_else(|| {
                ToolProtocolError(format!(
                    "selected function {name:?} has no declared parameter root; supply its argument document or choose another function"
                ))
            })?;
            Ok((name, index))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if roots.is_empty() {
        return Err(ToolProtocolError(
            "forced tool grammar has no selected functions; select an offered function or use automatic tool calls".into(),
        ));
    }
    Ok(roots)
}

/// Wire source for tagged JSON and the logical JSON projection of canonical
/// ATEM XML. The caller links `arguments` as independent, ordered schema roots.
pub fn tagged_tool_grammar_source<'a>(
    arguments: &BTreeMap<String, Value>,
    selected: impl IntoIterator<Item = &'a str>,
) -> Result<String, ToolProtocolError> {
    let roots = selected_roots(arguments, selected)?;
    let names = (0..roots.len())
        .map(|index| format!("tool_{index}"))
        .collect::<Vec<_>>();
    let open = TAGGED_JSON_MARKERS[0];
    let close = TAGGED_JSON_MARKERS[1];
    let mut grammar = format!(
        "start: \"{open}\\n\" ws tool ws \"\\n{close}\"\ntool: {}\n",
        names.join(" | ")
    );
    grammar.push_str(concat!(
        "ws: /[ \\t\\r\\n]+/?\n",
        "name_key: %json {\"const\":\"name\"}\n",
        "arguments_key: %json {\"const\":\"arguments\"}\n",
        "id_key: %json {\"const\":\"id\"}\n",
        "id_field: id_key ws \":\" ws call_id\n",
    ));
    grammar.push_str(&format!(
        "call_id: %json {}\n",
        json!({"type":"string","minLength":1,"maxLength":MAX_TOOL_CALL_ID_BYTES})
    ));
    for (rule, (name, root_index)) in names.iter().zip(roots) {
        let fields = [
            format!("{rule}_name"),
            "id_field".into(),
            format!("{rule}_arguments"),
        ];
        let mut alternatives = vec![
            format!("{} ws \",\" ws {}", fields[0], fields[2]),
            format!("{} ws \",\" ws {}", fields[2], fields[0]),
        ];
        for first in 0..fields.len() {
            for second in 0..fields.len() {
                for third in 0..fields.len() {
                    if first != second && first != third && second != third {
                        alternatives.push(format!(
                            "{} ws \",\" ws {} ws \",\" ws {}",
                            fields[first], fields[second], fields[third]
                        ));
                    }
                }
            }
        }
        grammar.push_str(&format!(
            "{rule}: \"{{\" ws ({}) ws \"}}\"\n{rule}_name: name_key ws \":\" ws {rule}_name_value\n{rule}_arguments: arguments_key ws \":\" ws {rule}_arguments_value\n{rule}_name_value: %json {}\n{rule}_arguments_value: @parameter_{root_index}\n",
            alternatives.join(" | "), json!({"enum":[name]})
        ));
    }
    Ok(grammar)
}

/// Wire source for the function-name-as-key JSON dialect. The caller links
/// `arguments` as independent, ordered schema roots.
pub fn function_key_tool_grammar_source<'a>(
    arguments: &BTreeMap<String, Value>,
    selected: impl IntoIterator<Item = &'a str>,
    maximum_calls: usize,
) -> Result<String, ToolProtocolError> {
    if !(1..=MAX_TOOL_CALLS).contains(&maximum_calls) {
        return Err(ToolProtocolError(format!(
            "function-key-json@v1 maximum_calls must be 1 to {MAX_TOOL_CALLS}"
        )));
    }
    let mut alternatives = Vec::new();
    let mut rules = String::new();
    for (index, (name, root_index)) in selected_roots(arguments, selected)?.into_iter().enumerate()
    {
        let rule = format!("function_{index}");
        alternatives.push(rule.clone());
        let name = json!({"const":name});
        rules.push_str(&format!("{rule}: \"{{\" ws {rule}_name ws \":\" ws {rule}_arguments ws \"}}\"\n{rule}_name: %json {name}\n{rule}_arguments: @parameter_{root_index}\n"));
    }

    // The trigger has one '<': on a mismatching '<', restart at the first
    // character after it. This excludes the trigger without lookahead.
    let [trigger, end] = [
        super::function_key::MARKERS[0],
        super::function_key::MARKERS[1],
    ];
    let chars: Vec<char> = trigger.chars().collect();
    let mut grammar = format!(
        "start: before_0 \"{trigger}\" ws \"[\" ws call sequence_0 ws \"]\" ws (\"{end}\")? after\nws: /[ \\t\\r\\n]+/?\ncall: {}\nafter: /[\\s\\S]*/\n",
        alternatives.join(" | ")
    );
    grammar.push_str("before_0: /[^<]/ before_0 | \"<\" before_1 | \"\"\n");
    for index in 1..chars.len() {
        let expected = chars[index];
        let expected_literal = json!(expected.to_string());
        grammar.push_str(&format!(
            "before_{index}: /[^<{expected}]/ before_0 | \"<\" before_1"
        ));
        if index + 1 < chars.len() {
            grammar.push_str(&format!(" | {expected_literal} before_{}", index + 1));
        }
        grammar.push_str(" | \"\"\n");
    }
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
    Ok(grammar)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_envelopes_keep_selected_argument_roots_in_full_catalog_order() {
        let arguments = BTreeMap::from([
            ("a".into(), json!({"$id":"urn:test:a"})),
            ("unused".into(), json!({"type":"object"})),
            ("z".into(), json!({"$ref":"urn:test:z"})),
        ]);
        let tagged = tagged_tool_grammar_source(&arguments, ["z", "a"]).unwrap();
        assert!(tagged.contains("tool_0_arguments_value: @parameter_2"));
        assert!(tagged.contains("tool_1_arguments_value: @parameter_0"));

        let keyed = function_key_tool_grammar_source(&arguments, ["z", "a"], 2).unwrap();
        assert!(keyed.contains("function_0_arguments: @parameter_2"));
        assert!(keyed.contains("function_1_arguments: @parameter_0"));
        for grammar in [tagged, keyed] {
            assert!(!grammar.contains("@parameter_1"));
            assert!(!grammar.contains("urn:test:"));
        }
        assert!(tagged_tool_grammar_source(&arguments, ["missing"]).is_err());
    }
}
