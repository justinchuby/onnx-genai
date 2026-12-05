//! Actual Python/Jinja callable values; no trial invocation or repr guessing.
use onnx_genai_model_io::ChatTemplate;
use std::collections::BTreeMap;
fn render(source: &str) -> String {
    ChatTemplate::from_source(source)
        .render_with_kwargs(&[], None, false, None, &BTreeMap::new())
        .unwrap()
}
#[test]
fn callable_covers_bound_methods_builtins_macros_and_loop_not_plain_data() {
    assert_eq!(
        render(
            "{{ ''.strip is callable }}|{{ {}['items'] is callable }}|{{ range is callable }}|{{ dict is callable }}|{% macro m(x) %}{{ raise_exception('must not run') }}{% endmacro %}{{ m is callable }}|{% for x in [1] %}{{ loop is callable }}{% endfor %}|{{ namespace() is callable }}|{{ {} is callable }}|{{ [] is callable }}|{{ 'text' is callable }}|{{ none is callable }}|{{ absent is callable }}"
        ),
        "True|True|True|True|True|True|False|False|False|False|False|False"
    );
}
#[test]
fn existing_key_and_dot_method_precedence_preserve_true_call_capability() {
    assert_eq!(
        render(
            "{% set x = {'items': false} %}{{ x['items'] is callable }}|{{ x.items is callable }}|{% set get = {'n':7}['get'] %}{{ get is callable }}|{{ get('n') }}|{{ get['type'] is defined }}"
        ),
        "False|True|True|7|False"
    );
}
#[test]
fn deferred_method_query_does_not_execute_or_require_method_arguments() {
    // dict.get requires a key. Merely inspecting its capability must not call it
    // with invented arguments, even when no arguments could make it succeed.
    assert_eq!(
        render(
            "{% set get = {}['get'] %}{{ get is callable }}|{% set strip = ' Hi '.strip %}{{ strip is callable }}|{{ strip() }}"
        ),
        "True|True|Hi"
    );
}

#[test]
fn contrib_uses_the_same_maintained_value_and_state_types() {
    let env = minijinja::Environment::new();
    let template = env.template_from_str("").unwrap();
    let mut state = template.new_state();
    let value = minijinja::Value::from("HI");
    let result =
        minijinja_contrib::pycompat::unknown_method_callback(&mut state, &value, "lower", &[])
            .unwrap();
    assert_eq!(result.as_str(), Some("hi"));
    assert!(minijinja::Value::from_function(|_: u32| 1).is_callable());
}
