//! Bounded rendering of explicitly authored graph topology. Container importers
//! supply selected, validated metadata as facts; no model identity is guessed.
//! The caller admits the facts, template compiler metadata and output scratch
//! through its owning allocation scope. This module never opens weight files.

pub mod catalog;
pub mod gguf_facts;
pub mod metadata;

/// Explicit topology data for the dense GGUF LLAMA profile. Selecting this
/// recipe does not provide payload admission or enable an Engine importer.
pub const LLAMA_DENSE_GRAPH_RECIPE: &str =
    include_str!("graph_recipe/recipes/llama-dense.textproto.jinja");

/// Companion semantic ports and package facts for the same authored topology.
pub const LLAMA_DENSE_METADATA_RECIPE: &str =
    include_str!("graph_recipe/recipes/llama-dense.metadata.json.jinja");

use crate::{OrtError, Result};
use minijinja::{AutoEscape, Environment, Error, ErrorKind, UndefinedBehavior};
use std::{io::Write, num::NonZeroU64};

struct Output<'a> {
    storage: &'a mut [u8],
    written: usize,
}
impl Write for Output<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > self.storage.len() - self.written {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "ONNX graph recipe exceeds its admitted output scratch; admit a larger graph buffer",
            ));
        }
        self.storage[self.written..self.written + bytes.len()].copy_from_slice(bytes);
        self.written += bytes.len();
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn arithmetic_error(field: &str, detail: impl std::fmt::Display) -> Error {
    Error::new(
        ErrorKind::InvalidOperation,
        format!("graph parameter {field:?}: {detail}; repair its declared metadata or recipe"),
    )
}

/// Render an ONNX TextFormat recipe into caller-owned, pre-admitted scratch.
///
/// Undefined facts are errors. `exact_div`, `checked_mul` and `checked_add`
/// resolve integral geometry without rounding or overflow. Their first argument
/// names the parameter for diagnostics. Templates quote string facts with
/// `tojson`; the canonical ONNX TextFormat parser validates the rendered text.
///
/// The byte limit is exactly `output.len()`. On error the buffer may contain an
/// incomplete prefix and must not be parsed or published. On success only the
/// returned prefix is initialized graph text. Compiled model/IR allocations
/// and their retained owners are the importer's separate admission boundary.
pub fn render_graph_recipe_into(
    source: &str,
    facts: &serde_json::Value,
    max_operations: NonZeroU64,
    output: &mut [u8],
) -> Result<usize> {
    let mut env = Environment::new();
    env.set_undefined_behavior(UndefinedBehavior::Strict);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.set_auto_escape_callback(|_| AutoEscape::None);
    env.set_fuel(Some(max_operations.get()));
    env.add_function(
        "exact_div",
        |field: &str, numerator: u64, denominator: u64| -> std::result::Result<u64, Error> {
            if denominator == 0 || !numerator.is_multiple_of(denominator) {
                return Err(arithmetic_error(
                    field,
                    format_args!("{numerator} is not exactly divisible by {denominator}"),
                ));
            }
            Ok(numerator / denominator)
        },
    );
    env.add_function(
        "checked_mul",
        |field: &str, left: u64, right: u64| -> std::result::Result<u64, Error> {
            left.checked_mul(right).ok_or_else(|| {
                arithmetic_error(field, format_args!("{left} * {right} exceeds u64"))
            })
        },
    );
    env.add_function(
        "checked_add",
        |field: &str, left: u64, right: u64| -> std::result::Result<u64, Error> {
            left.checked_add(right).ok_or_else(|| {
                arithmetic_error(field, format_args!("{left} + {right} exceeds u64"))
            })
        },
    );
    env.add_function(
        "require",
        |field: &str, condition: bool, repair: &str| -> std::result::Result<bool, Error> {
            if condition {
                Ok(true)
            } else {
                Err(arithmetic_error(field, repair))
            }
        },
    );
    let template = env.template_from_str(source).map_err(|error| {
        OrtError::InvalidArgument(format!(
            "compile declared ONNX graph recipe: {error:#}; repair the recipe syntax"
        ))
    })?;
    let max_bytes = output.len();
    let mut writer = Output {
        storage: output,
        written: 0,
    };
    template
        .render_captured_to(minijinja::Value::from(minijinja::value::Serde(facts)), &mut writer)
        .map_err(|error| {
            OrtError::InvalidArgument(format!(
                "render declared ONNX graph recipe (max_output_bytes={max_bytes}, max_operations={max_operations}): {error:#}; supply all required typed facts and sufficient admitted output/operation limits"
            ))
        })?;
    Ok(writer.written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_loader::proto::{decode_model, textproto_to_binary};
    use serde_json::json;

    #[test]
    fn recipe_renders_arbitrary_per_port_geometry_through_the_canonical_onnx_parser() {
        let source = r#"
          ir_version: 11
          opset_import { version: 24 }
          graph {
            name: {{ graph_name | tojson }}
            {% for port in ports %}
            input { name: {{ port.name | tojson }} type { tensor_type {
              elem_type: 1 shape { dim { dim_value: {{ exact_div(port.name, port.width, port.heads) }} } }
            } } }
            {% endfor %}
          }
        "#;
        let facts = json!({"graph_name": "quoted\"\\\ngraph", "ports": [
            {"name": "a", "width": 15, "heads": 5},
            {"name": "b", "width": 35, "heads": 7},
            {"name": "c", "width": 77, "heads": 11}
        ]});
        let mut output = vec![0; 4096];
        let len = render_graph_recipe_into(
            source,
            &facts,
            NonZeroU64::new(10_000).unwrap(),
            &mut output,
        )
        .unwrap();
        let model = decode_model(
            &textproto_to_binary(
                std::str::from_utf8(&output[..len]).unwrap(),
                &onnx_runtime_loader::OnnxLoadLimits::default(),
            )
            .unwrap(),
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )
        .unwrap();
        let graph = model.graph.unwrap();
        assert_eq!(graph.name, facts["graph_name"].as_str().unwrap());
        let io = crate::graph_io_from_model_bytes(
            &textproto_to_binary(
                std::str::from_utf8(&output[..len]).unwrap(),
                &onnx_runtime_loader::OnnxLoadLimits::default(),
            )
            .unwrap(),
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )
        .unwrap();
        use crate::GraphIo;
        assert_eq!(
            io.inputs()
                .iter()
                .map(|port| port.shape[0])
                .collect::<Vec<_>>(),
            [3, 5, 7]
        );
    }

    #[test]
    fn missing_facts_and_inexact_or_overflowing_geometry_refuse_with_the_parameter() {
        for (source, facts, required) in [
            ("{{ missing_geometry }}", json!({}), "undefined"),
            (
                "{{ exact_div('head_size', width, heads) }}",
                json!({"width": 12, "heads": 5}),
                "head_size",
            ),
            (
                "{{ exact_div('head_size', width, heads) }}",
                json!({"width": 12, "heads": 0}),
                "head_size",
            ),
            (
                "{{ checked_mul('cache_bytes', left, right) }}",
                json!({"left": u64::MAX, "right": 2}),
                "cache_bytes",
            ),
            (
                "{{ checked_add('cache_end', left, right) }}",
                json!({"left": u64::MAX, "right": 1}),
                "cache_end",
            ),
        ] {
            let mut output = [0; 256];
            let error = render_graph_recipe_into(
                source,
                &facts,
                NonZeroU64::new(1000).unwrap(),
                &mut output,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(required), "{source}: {error}");
        }
    }

    #[test]
    fn output_capacity_and_operation_fuel_are_separate_enforced_limits() {
        let mut storage = [0x7f; 10];
        let error = render_graph_recipe_into(
            "too much output",
            &json!({}),
            NonZeroU64::new(100).unwrap(),
            &mut storage[1..9],
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("max_output_bytes=8"), "{error}");
        assert_eq!(storage[0], 0x7f);
        assert_eq!(storage[9], 0x7f);
        let error = render_graph_recipe_into(
            "{% for i in range(10000) %}{% set x = i %}{% endfor %}",
            &json!({}),
            NonZeroU64::new(20).unwrap(),
            &mut storage,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("fuel"), "{error}");
    }
}

#[cfg(test)]
mod recipe_tests;
