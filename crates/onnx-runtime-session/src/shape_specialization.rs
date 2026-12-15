//! Compile-time dimension bindings for shape-specialized sessions.

use std::collections::HashMap;

use onnx_runtime_ir::{Dim, Graph};

use crate::{Result, SessionError};

pub(super) fn apply(graph: &mut Graph, overrides: &[(String, usize, usize)]) -> Result<()> {
    if overrides.is_empty() {
        return Ok(());
    }
    let invalid = SessionError::InvalidDimensionOverrides;
    let ports: HashMap<_, _> = graph
        .inputs()
        .iter()
        .chain(graph.outputs())
        .filter_map(|&id| {
            let value = graph.value(id);
            Some((value.name.as_deref()?, value))
        })
        .collect();
    let mut bindings = HashMap::new();
    for (port, axis, extent) in overrides {
        let value = ports.get(port.as_str()).ok_or_else(|| {
            invalid(format!(
                "{port:?} is not a named input or output; use a model port name"
            ))
        })?;
        // Initializer defaults have independently owned shapes.
        if graph.initializers().contains_key(&value.id()) {
            return Err(invalid(format!(
                "{port:?} has an initializer; override an ordinary input or output axis instead"
            )));
        }
        let shape = value.tensor_shape().ok_or_else(|| {
            invalid(format!(
                "{port:?} needs a tensor with declared rank to override axis {axis}"
            ))
        })?;
        match shape.get(*axis) {
            Some(Dim::Static(actual)) if actual == extent => {}
            Some(Dim::Static(actual)) => {
                return Err(invalid(format!(
                    "{port:?} axis {axis} has fixed extent {actual}, requested {extent}"
                )));
            }
            Some(Dim::Symbolic(symbol)) => {
                if graph
                    .symbol_constraints
                    .get(symbol)
                    .is_some_and(|constraint| !constraint.accepts(*extent))
                {
                    return Err(invalid(format!(
                        "{port:?} axis {axis} extent {extent} violates the model constraints for {symbol:?}"
                    )));
                }
                if let Some(previous) = bindings.insert(*symbol, *extent)
                    && previous != *extent
                {
                    return Err(invalid(format!(
                        "{port:?} axis {axis} requests {extent}, while another axis fixes {symbol:?} at {previous}; use one extent per symbol"
                    )));
                }
            }
            None => {
                return Err(invalid(format!(
                    "{port:?} axis {axis} is out of bounds for rank {}; use an axis below the rank",
                    shape.len()
                )));
            }
        }
    }

    for value in graph.values.values_mut() {
        value.map_shape_dims(|dim| match dim {
            Dim::Symbolic(symbol) => bindings
                .get(&symbol)
                .copied()
                .map_or(dim, Dim::Static),
            other => other,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{DataType, SymbolId};

    #[test]
    fn specialization_is_consistent_and_atomic() {
        let mut graph = Graph::new();
        let symbol = Dim::Symbolic(SymbolId(0));
        let input = graph.create_named_value("input", DataType::Float32, vec![symbol]);
        let output = graph.create_named_value("output", DataType::Float32, vec![symbol]);
        graph.add_input(input);
        graph.add_output(output);

        let error = apply(
            &mut graph,
            &[("input".into(), 0, 3), ("output".into(), 0, 4)],
        )
        .unwrap_err();
        assert!(error.to_string().contains("while another axis fixes"));
        assert_eq!(graph.value(input).shape(), [symbol]);

        apply(&mut graph, &[("input".into(), 0, 3)]).unwrap();
        assert_eq!(graph.value(input).shape(), [Dim::Static(3)]);
        assert_eq!(graph.value(output).shape(), [Dim::Static(3)]);
    }
}
