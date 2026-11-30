use onnx_genai_ort::{ChatMessage, ChatTemplate, Tokenizer};

#[test]
fn renders_qwen_chatml_with_generation_prompt() {
    let template =
        ChatTemplate::from_model_dir(std::path::Path::new("tests/fixtures/chatml")).unwrap();
    let rendered = template
        .render(
            &[
                ChatMessage::system("You are helpful."),
                ChatMessage::user("Hello"),
            ],
            None,
            true,
        )
        .unwrap();

    assert_eq!(
        rendered,
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
fn renders_deepseek_template_with_assistant_generation_prompt() {
    let template =
        ChatTemplate::from_model_dir(std::path::Path::new("tests/fixtures/deepseek")).unwrap();
    let rendered = template
        .render(&[ChatMessage::user("Explain recursion.")], None, true)
        .unwrap();

    assert_eq!(
        rendered,
        "<｜begin▁of▁sentence｜><｜User｜>Explain recursion.<｜Assistant｜><think>\n"
    );
}

#[test]
fn renders_tools_for_qwen_template() {
    let template =
        ChatTemplate::from_model_dir(std::path::Path::new("tests/fixtures/chatml")).unwrap();
    let rendered = template
        .render(
            &[ChatMessage::user("What time is it?")],
            Some(r#"[{"type":"function","function":{"name":"clock","description":"Get time"}}]"#),
            true,
        )
        .unwrap();

    assert!(rendered.contains("<tools>\n"));
    // `tojson` mirrors Python's `json.dumps`, which separates keys with `": "`.
    assert!(rendered.contains(r#""name": "clock""#));
    assert!(rendered.contains("<tool_call>"));
    assert!(rendered.ends_with("<|im_start|>assistant\n"));
}

#[test]
fn tokenizer_surfaces_string_to_id_mappings_without_owning_eos_policy() {
    let tokenizer = Tokenizer::from_file("tests/fixtures/chatml/tokenizer.json").unwrap();

    assert_eq!(tokenizer.token_id("<|im_start|>"), Some(151644));
    assert_eq!(tokenizer.token_id("<|im_end|>"), Some(151645));
    assert!(
        tokenizer
            .decode_with_special_tokens(&[151644, 151645])
            .unwrap()
            .contains("<|im_end|>")
    );
}

/// Literal expectations follow Python str.replace, including Unicode character
/// boundaries for an empty old string. Exercise the production renderer, not a
/// separate MiniJinja environment or a copied replacement implementation.
#[test]
fn python_string_replace_count_matches_python_for_positional_and_keyword_calls() {
    for (input, old, new, count, expected) in [
        ("banana", "a", "X", 0_i64, "banana"),
        ("banana", "a", "X", 1, "bXnana"),
        ("banana", "a", "X", 2, "bXnXna"),
        ("banana", "a", "X", -1, "bXnXnX"),
        ("banana", "a", "X", -7, "bXnXnX"),
        ("banana", "a", "X", 2_147_483_648, "bXnXnX"),
        ("banana", "a", "X", i64::MAX, "bXnXnX"),
        ("banana", "a", "X", i64::MIN, "bXnXnX"),
        ("é猫é", "é", "🙂", 1, "🙂猫é"),
        ("é猫", "", "|", 0, "é猫"),
        ("é猫", "", "|", 1, "|é猫"),
        ("é猫", "", "|", 2, "|é|猫"),
        ("é猫", "", "|", -1, "|é|猫|"),
        ("", "", "|", 0, ""),
        ("", "", "|", 1, "|"),
        ("banana", "missing", "X", 1, "banana"),
    ] {
        for argument in [count.to_string(), format!("count={count}")] {
            let source = format!(
                "{{{{ messages[0].content.replace({}, {}, {argument}) }}}}",
                serde_json::to_string(old).unwrap(),
                serde_json::to_string(new).unwrap(),
            );
            let rendered = ChatTemplate::from_source(&source)
                .render(&[ChatMessage::user(input)], None, false)
                .unwrap_or_else(|error| panic!("{source} input={input:?}: {error}"));
            assert_eq!(rendered, expected, "{source} input={input:?}");
        }
    }
    for (input, old, new, expected) in [
        ("banana", "a", "X", "bXnXnX"),
        ("é猫", "", "|", "|é|猫|"),
        ("", "", "|", "|"),
    ] {
        let source = format!(
            "{{{{ messages[0].content.replace({}, {}) }}}}",
            serde_json::to_string(old).unwrap(),
            serde_json::to_string(new).unwrap()
        );
        assert_eq!(
            ChatTemplate::from_source(source)
                .render(&[ChatMessage::user(input)], None, false)
                .unwrap(),
            expected
        );
    }
}

#[test]
fn python_string_replace_rejects_duplicate_unknown_and_noninteger_counts() {
    for expression in [
        "messages[0].content.replace('a', 'X', 1, count=0)",
        "messages[0].content.replace('a', 'X', counts=0)",
        "messages[0].content.replace('a', 'X', count='zero')",
        "messages[0].content.replace(old='a', new='X', count=0)",
        "messages[0].content.replace('a', 'X', count=none)",
        "messages[0].content.replace('a', 'X', none)",
        "messages[0].content.replace('a', 'X', 1, 2)",
        "messages[0].content.replace('a', 'X', 0.0)",
        "messages[0].content.replace('a', 'X', 1.0)",
        "messages[0].content.replace('a', 'X', 0.5)",
        "messages[0].content.replace('a', 'X', count=0.0)",
        "messages[0].content.replace('a', 'X', count=1.0)",
        "messages[0].content.replace('a', 'X', count=0.5)",
    ] {
        let error = ChatTemplate::from_source(format!("{{{{ {expression} }}}}"))
            .render(&[ChatMessage::user("banana")], None, false)
            .unwrap_err();
        assert!(
            error.to_string().contains("chat template render failed"),
            "{expression}: {error}"
        );
    }
    for count in ["9223372036854775808", "-9223372036854775809"] {
        for argument in [count.to_string(), format!("count={count}")] {
            for operation in [".replace", "|replace"] {
                let source = format!("{{{{ 'banana'{operation}('a','X',{argument}) }}}}");
                let error = ChatTemplate::from_source(&source)
                    .render(&[], None, false)
                    .unwrap_err();
                assert!(
                    error.to_string().contains("replace count exceeds")
                        && error.to_string().contains("64-bit integer range"),
                    "{source}: {error}"
                );
            }
        }
    }
    // Count zero also works in the standard filter; unrelated Python
    // string methods still use the original pycompat delegation.
    let template = ChatTemplate::from_source(
        "{{ messages[0].content|replace('a','X',0) }}|{{ messages[0].content.upper() }}",
    );
    assert_eq!(
        template
            .render(&[ChatMessage::user("banana")], None, false)
            .unwrap(),
        "banana|BANANA"
    );
}

#[test]
fn python_string_replace_accepts_boolean_count_as_python_integer() {
    for (count, expected) in [("false", "banana"), ("true", "bXnana")] {
        for argument in [count.to_string(), format!("count={count}")] {
            let template = ChatTemplate::from_source(format!(
                "{{{{ messages[0].content.replace('a','X',{argument}) }}}}"
            ));
            assert_eq!(
                template
                    .render(&[ChatMessage::user("banana")], None, false)
                    .unwrap(),
                expected
            );
        }
    }
}

#[test]
fn jinja_replace_filter_count_preserves_defaults_conversions_and_unicode() {
    for (input, old, new, count, expected) in [
        ("banana", "a", "X", "0", "banana"),
        ("banana", "a", "X", "1", "bXnana"),
        ("banana", "a", "X", "2", "bXnXna"),
        ("banana", "a", "X", "-1", "bXnXnX"),
        ("banana", "a", "X", "none", "bXnXnX"),
        ("banana", "a", "X", "true", "bXnana"),
        ("banana", "a", "X", "false", "banana"),
        ("é猫", "", "|", "0", "é猫"),
        ("é猫", "", "|", "2", "|é|猫"),
        ("é猫", "", "|", "-1", "|é|猫|"),
        ("é猫", "", "|", "none", "|é|猫|"),
        ("", "", "|", "1", "|"),
    ] {
        for argument in [count.to_string(), format!("count={count}")] {
            let source = format!(
                "{{{{ messages[0].content|replace({}, {}, {argument}) }}}}",
                serde_json::to_string(old).unwrap(),
                serde_json::to_string(new).unwrap()
            );
            assert_eq!(
                ChatTemplate::from_source(&source)
                    .render(&[ChatMessage::user(input)], None, false)
                    .unwrap(),
                expected,
                "{source}"
            );
        }
    }
    for (source, expected) in [
        ("{{ 'banana'|replace('a','X') }}", "bXnXnX"),
        ("{{ 'é猫'|replace('','|') }}", "|é|猫|"),
        ("{{ 121|replace(1,2) }}", "222"),
        ("{{ 121|replace(1,2,1) }}", "221"),
        ("{{ '<a>'|safe|replace('a','b',1) }}", "<b>"),
        ("{{ '<a>'|safe|replace('a','b',0) }}", "<a>"),
        ("{{ '<a>'|safe|replace('a','b') }}", "<b>"),
    ] {
        assert_eq!(
            ChatTemplate::from_source(source)
                .render(&[], None, false)
                .unwrap(),
            expected
        );
    }
    for count in ["0.0", "1.0", "0.5"] {
        for argument in [count.to_string(), format!("count={count}")] {
            let source = format!("{{{{ 'banana'|replace('a','X',{argument}) }}}}");
            let error = ChatTemplate::from_source(&source)
                .render(&[], None, false)
                .unwrap_err();
            assert!(
                error.to_string().contains("count must be an integer"),
                "{source}: {error}"
            );
        }
    }
}
