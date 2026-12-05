//! Python arithmetic contracts used by llama.cpp chat templates.
use onnx_genai_model_io::ChatTemplate;
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn check(source: &str, lhs: Value, rhs: Value, expected: Value) {
    let kwargs = BTreeMap::from([("lhs".into(), lhs.clone()), ("rhs".into(), rhs.clone())]);
    for expression in [
        source.to_owned(),
        source
            .replace("lhs", &lhs.to_string())
            .replace("rhs", &format!("({rhs})")),
    ] {
        let rendered = ChatTemplate::from_source(format!("{{{{ ({expression})|tojson }}}}"))
            .render_with_kwargs(&[], None, false, None, &kwargs)
            .unwrap();
        let actual: Value = serde_json::from_str(&rendered).unwrap();
        if let Some(wanted) = expected.as_f64().filter(|_| expected.is_f64()) {
            assert_eq!(
                actual.as_f64().unwrap().to_bits(),
                wanted.to_bits(),
                "{expression}: {rendered}"
            );
        } else {
            assert_eq!(actual, expected, "{expression}");
        }
    }
}

#[test]
fn python_modulo_case_00() {
    check("lhs % rhs", json!(5), json!(3), json!(2));
}

#[test]
fn python_modulo_case_01() {
    check("lhs % rhs", json!(-5), json!(3), json!(1));
}

#[test]
fn python_modulo_case_02() {
    check("lhs % rhs", json!(5), json!(-3), json!(-1));
}

#[test]
fn python_modulo_case_03() {
    check("lhs % rhs", json!(-5), json!(-3), json!(-2));
}

#[test]
fn python_modulo_case_04() {
    check("lhs % rhs", json!(6), json!(-3), json!(0));
}

#[test]
fn python_modulo_case_05() {
    check("lhs % rhs", json!(0), json!(-3), json!(0));
}

#[test]
fn python_modulo_case_06() {
    check("lhs % rhs", json!(5.5), json!(3.0), json!(2.5));
}

#[test]
fn python_modulo_case_07() {
    check("lhs % rhs", json!(-5.5), json!(3.0), json!(0.5));
}

#[test]
fn python_modulo_case_08() {
    check("lhs % rhs", json!(5.5), json!(-3.0), json!(-0.5));
}

#[test]
fn python_modulo_case_09() {
    check("lhs % rhs", json!(-5.5), json!(-3.0), json!(-2.5));
}

#[test]
fn python_modulo_case_10() {
    check("lhs % rhs", json!(6.0), json!(-3.0), json!(-0.0));
}

#[test]
fn python_modulo_case_11() {
    check("lhs % rhs", json!(-6.0), json!(3.0), json!(0.0));
}

#[test]
fn python_floor_division_case_00() {
    check("lhs // rhs", json!(5), json!(3), json!(1));
}

#[test]
fn python_floor_division_case_01() {
    check("lhs // rhs", json!(-5), json!(3), json!(-2));
}

#[test]
fn python_floor_division_case_02() {
    check("lhs // rhs", json!(5), json!(-3), json!(-2));
}

#[test]
fn python_floor_division_case_03() {
    check("lhs // rhs", json!(-5), json!(-3), json!(1));
}

#[test]
fn python_floor_division_case_04() {
    check("lhs // rhs", json!(5.5), json!(-3.0), json!(-2.0));
}

#[test]
fn python_floor_division_case_05() {
    check("lhs // rhs", json!(-5.5), json!(3.0), json!(-2.0));
}

#[test]
fn python_arithmetic_rejects_zero_divisors_with_render_context() {
    for op in ["/", "//", "%"] {
        for zero in ["0", "0.0"] {
            let source = format!("{{{{ 1.0 {op} {zero} }}}}");
            let error = ChatTemplate::from_source(source)
                .render(&[], None, false)
                .unwrap_err();
            let message = error.to_string();
            assert!(
                message.contains("render") && message.contains(&format!("1.0 {op} {zero}")),
                "{op} {zero}: {message}"
            );
        }
    }
}

/// llama.cpp value_bool_t::as_string and Jinja2 use Python spelling for text;
/// JSON remains lowercase independently of direct value formatting.
#[test]
fn python_boolean_text_and_json_have_distinct_spelling() {
    let kwargs = BTreeMap::from([("yes".into(), json!(true)), ("no".into(), json!(false))]);
    let rendered = ChatTemplate::from_source("{{ yes }}|{{ no }}|{{ yes|tojson }}|{{ no|tojson }}")
        .render_with_kwargs(&[], None, false, None, &kwargs)
        .unwrap();
    assert_eq!(rendered, "True|False|true|false");
}
