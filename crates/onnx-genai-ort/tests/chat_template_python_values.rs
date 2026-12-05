use onnx_genai_model_io::ChatTemplate;
use serde_json::{Value, json};
use std::collections::BTreeMap;
fn render(source: &str, kwargs: BTreeMap<String, Value>) -> String {
    ChatTemplate::from_source(source)
        .render_with_kwargs(&[], None, false, None, &kwargs)
        .unwrap()
}
#[test]
fn bracket_keys_win_but_dot_methods_win_and_unknown_attributes_remain_missing() {
    let kwargs = BTreeMap::from([("schema".into(), json!({"items":{"type":"integer"}}))]);
    assert_eq!(
        render(
            "{{ schema['items']['type'] }}|{% if schema.items %}True{% else %}False{% endif %}|{{ schema['absent'] is defined }}",
            kwargs
        ),
        "integer|True|False"
    );
    assert_eq!(
        render(
            "{% set x = {'items': none} %}{{ x['items'] is none }}|{% if x.items %}True{% else %}False{% endif %}|{% if x['keys'] %}True{% else %}False{% endif %}|{{ x['keys']['type'] is defined }}",
            BTreeMap::new()
        ),
        "True|True|True|False"
    );
    assert_eq!(
        render(
            "{% set x = {'items': missing_value} %}{{ x['items'] is undefined }}|{% if x.items %}True{% else %}False{% endif %}",
            BTreeMap::new()
        ),
        "True|True"
    );
}
#[test]
fn method_values_apply_generically_to_literals_constructors_filter_results_and_nested_reads() {
    assert_eq!(
        render(
            "{{ {}['get']('x', 7) }}|{{ dict(x=9)['get']('x') }}|{{ ([{'x':5}]|first)['get']('x') }}|{{ 'Ab'['lower']() }}|{{ [1,1,2]['count'](1) }}",
            BTreeMap::new()
        ),
        "7|9|5|ab|2"
    );
    assert_eq!(
        render(
            "{% set f = {'x':3}.get %}{{ f('x') }}|{{ f.type is defined }}|{{ {'a': {'n': 4}}['a']['n'] }}",
            BTreeMap::new()
        ),
        "3|False|4"
    );
}
#[test]
fn canonical_ast_rewrite_preserves_macro_raw_comments_trim_and_namespace_assignment() {
    let source = " A  {%- macro m(x) -%}{{ x['get']('v') }}{%- endmacro -%}{% set ns = namespace(v='') %}{% set ns.v = m({'v':'ok'}) %}{{ ns.v }}|{% raw %}{{ missing['items'] }}{% endraw %}{# missing['items'] #}";
    assert_eq!(
        render(source, BTreeMap::new()),
        " Aok|{{ missing['items'] }}"
    );
    assert_eq!(
        render(
            "{% set x = {'v': ' yes '} %}{{ x.get('v').strip() }}|{{ (x['get'])('v').strip() }}",
            BTreeMap::new()
        ),
        "yes|yes"
    );
}
#[test]
fn loop_metadata_is_sized_for_characters_filtered_nested_and_nonstring_loops() {
    assert_eq!(
        render(
            "{% for c in 'é🦀' %}{{ loop.index }}/{{ loop.length }}/{{ loop.revindex }}:{{ c }}{% if loop.last %}!{% endif %};{% endfor %}",
            BTreeMap::new()
        ),
        "1/2/2:é;2/2/1:🦀!;"
    );
    assert_eq!(
        render(
            "{% for c in 'éx🦀' if c != 'x' %}{{ loop.index }}/{{ loop.length }}:{{ c }};{% endfor %}",
            BTreeMap::new()
        ),
        "1/2:é;2/2:🦀;"
    );
    assert_eq!(
        render(
            "{% for a in 'ab' %}{% for b in '12' %}{{ a }}{{ b }}/{{ loop.length }};{% endfor %}{% endfor %}|{% for x in '' %}bad{% else %}empty{% endfor %}|{% for x in [2,3] %}{{ x }}/{{ loop.length }};{% endfor %}",
            BTreeMap::new()
        ),
        "a1/2;a2/2;b1/2;b2/2;|empty|2/2;3/2;"
    );
}
#[test]
fn private_filter_bindings_are_not_context_globals_and_receiver_calls_are_not_duplicated() {
    let kwargs = BTreeMap::from([
        ("__nxrt_python_item".into(), json!("not a callable")),
        ("__nxrt_python_attr".into(), json!(false)),
        ("__nxrt_python_iter".into(), json!([])),
    ]);
    assert_eq!(
        render(
            "{{ {'x':8}['get']('x') }}|{{ 'Hi'.lower() }}|{% for c in 'é🦀' %}{{ loop.length }}{% endfor %}",
            kwargs
        ),
        "8|hi|22"
    );
    assert_eq!(
        render(
            "{% set get = {}['get'] %}{% if get %}True{% else %}False{% endif %}|{{ get('absent', 4) }}",
            BTreeMap::new()
        ),
        "True|4"
    );
}
