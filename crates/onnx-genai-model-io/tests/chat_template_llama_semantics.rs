use onnx_genai_model_io::ChatTemplate;
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn render(source: &str, schema: Value) -> String {
    ChatTemplate::from_source(source)
        .render_with_kwargs(
            &[],
            None,
            false,
            None,
            &BTreeMap::from([("schema".into(), schema)]),
        )
        .unwrap()
}

#[test]
fn missing_schema_items_is_a_truthy_function_without_attributes() {
    // llama.cpp #33419: missing schema keys may resolve to Jinja methods.
    // A callable is truthy, but is not itself a parameter schema document.
    assert_eq!(
        render(
            "{% if schema['items'] %}callable{% else %}missing{% endif %}|{{ schema['items']['type'] is defined }}|{{ schema['items'].type is defined }}",
            json!({"type": "array"}),
        ),
        "callable|False|False"
    );
    assert_eq!(
        render(
            "{{ schema['items']['type'] }}",
            json!({"items": {"type": "integer"}})
        ),
        "integer"
    );
}

#[test]
fn string_loops_preserve_filtered_metadata_and_nested_order() {
    assert_eq!(
        render(
            "{% for c in 'wxyz' if c != 'x' %}{{ loop.index }}/{{ loop.length }}:{{ c }}{% if loop.last %}!{% endif %};{% endfor %}",
            json!({}),
        ),
        "1/3:w;2/3:y;3/3:z!;"
    );
    assert_eq!(
        render("{% for c in '' %}bad{% else %}empty{% endfor %}", json!({})),
        "empty"
    );
    assert_eq!(
        render(
            "{% for a in 'ab' %}{% for b in '34' %}{{ a }}{{ b }};{% endfor %}{% endfor %}",
            json!({})
        ),
        "a3;a4;b3;b4;"
    );
}

#[test]
fn unicode_string_loops_follow_python_characters() {
    // llama.cpp #33433 documents byte iteration as a known Python divergence.
    // Keep valid Unicode characters rather than reproduce split UTF-8 bytes.
    assert_eq!(
        render(
            "{% for c in 'é🦀' %}{{ loop.index }}/{{ loop.length }}:{{ c }};{% endfor %}",
            json!({})
        ),
        "1/2:é;2/2:🦀;"
    );
}
