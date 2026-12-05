use onnx_genai_model_io::{ChatMessage, ChatTemplate, Tokenizer};

/// End-relative indexing is needed by chat templates that inspect trailing text.
/// Exercise the production renderer with both literals and runtime strings;
/// expected Unicode positions are code points, including combining marks.
#[test]
fn jinja_string_negative_indices_follow_end_relative_character_positions() {
    for (expression, content, expected) in [
        ("'abc'", "unused", "c|b|a"),
        ("messages[0].content", "abc", "c|b|a"),
        (
            "messages[0].content",
            "a longer runtime string ending in é猫🙂",
            "🙂|猫|é",
        ),
        ("messages[0].content", "e\u{301}🙂", "🙂|\u{301}|e"),
    ] {
        let source = format!(
            "{{{{ {expression}[-1] }}}}|{{{{ {expression}[-2] }}}}|{{{{ {expression}[-3] }}}}"
        );
        let rendered = ChatTemplate::from_source(&source)
            .render(&[ChatMessage::user(content)], None, false)
            .unwrap();
        assert_eq!(
            rendered, expected,
            "expression={expression}, content={content:?}"
        );
    }
}

#[test]
fn jinja_string_index_bounds_are_undefined_without_signed_integer_overflow() {
    let template = ChatTemplate::from_source(
        "{% set value = messages[0].content[index] %}\
         {% if value is undefined %}<undefined>{% else %}{{ value }}{% endif %}",
    );
    for (content, index, expected) in [
        ("abc", -1_i64, "c"),
        ("abc", -3, "a"),
        ("abc", 0, "a"),
        ("abc", -4, "<undefined>"),
        ("abc", 3, "<undefined>"),
        ("abc", i64::MIN, "<undefined>"),
        ("abc", i64::MAX, "<undefined>"),
        ("", -1, "<undefined>"),
        ("", 0, "<undefined>"),
        ("é猫🙂", -3, "é"),
        ("é猫🙂", -4, "<undefined>"),
    ] {
        let kwargs = std::collections::BTreeMap::from([("index".into(), serde_json::json!(index))]);
        let rendered = template
            .render_with_kwargs(&[ChatMessage::user(content)], None, false, None, &kwargs)
            .unwrap();
        assert_eq!(rendered, expected, "content={content:?}, index={index}");
    }
}

#[test]
fn jinja_string_negative_indices_survive_concatenation_and_trailing_newline_guards() {
    let reversed = ChatTemplate::from_source(
        "{% set text = messages[0].content + suffix %}\
         {% for offset in [-1, -2, -3] %}{{ text[offset] }}{% endfor %}",
    );
    for (prefix, suffix, expected) in [("a", "bc", "cba"), ("é", "猫🙂", "🙂猫é")] {
        let kwargs =
            std::collections::BTreeMap::from([("suffix".into(), serde_json::json!(suffix))]);
        assert_eq!(
            reversed
                .render_with_kwargs(&[ChatMessage::user(prefix)], None, false, None, &kwargs)
                .unwrap(),
            expected
        );
    }

    let newline_guard = ChatTemplate::from_source(
        "{% set text = messages[-1].content %}\
         {% if text and text[-1] != '\\n' %}{{ text }}\n{% else %}{{ text }}{% endif %}",
    );
    for (content, expected) in [
        ("question", "question\n"),
        ("question\n", "question\n"),
        ("", ""),
    ] {
        assert_eq!(
            newline_guard
                .render(&[ChatMessage::user(content)], None, false)
                .unwrap(),
            expected
        );
    }
}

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
