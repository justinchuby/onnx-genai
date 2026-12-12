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
        .inputs
        .iter()
        .chain(&graph.outputs)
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
        if graph.initializers.contains_key(&value.id) {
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
        for dim in &mut value.shape {
            if let Dim::Symbolic(symbol) = dim
                && let Some(&extent) = bindings.get(symbol)
            {
                *dim = Dim::Static(extent);
            }
        }
    }
    Ok(())
}

/// Specialize an audit copy at one externally supplied INT64 position row.
#[cfg(feature = "resident-kv-diagnostics")]
pub fn resident_audit_one_row(graph: &Graph, port: onnx_runtime_ir::ValueId) -> Result<Graph> {
    let invalid = SessionError::InvalidDimensionOverrides;
    let value = graph.try_value(port).ok_or_else(|| {
        invalid(format!(
            "position port {port:?} is not live; supply a partition input"
        ))
    })?;
    let Some(name) = &value.name else {
        return Err(invalid(format!(
            "position port {port:?} is unnamed; supply a named partition input"
        )));
    };
    if !graph.inputs.contains(&port)
        || value.tensor_dtype() != Some(onnx_runtime_ir::DataType::Int64)
        || !matches!(
            value.tensor_shape().map(Vec::as_slice),
            Some([Dim::Static(1), _])
        )
    {
        return Err(invalid(format!(
            "position port {name:?} must be an INT64 partition input with shape [1, rows]"
        )));
    }
    let mut body = graph.clone();
    apply(&mut body, &[(name.clone(), 1, 1)])?;
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{DataType, SymbolId};

    #[cfg(feature = "resident-kv-diagnostics")]
    #[test]
    fn resident_one_row_uses_only_the_position_binding() {
        let mut graph = Graph::new();
        let rows = graph.intern_symbol("rows");
        let other = graph.intern_symbol("other");
        let position = graph.create_named_value(
            "position",
            DataType::Int64,
            vec![Dim::Static(1), Dim::Symbolic(rows)],
        );
        graph.add_input(position);
        let update = graph.create_value(
            DataType::Float16,
            vec![Dim::Symbolic(rows), Dim::Symbolic(other)],
        );
        let copy = resident_audit_one_row(&graph, position).unwrap();
        assert_eq!(
            copy.value(update).shape,
            [Dim::Static(1), Dim::Symbolic(other)]
        );
        assert_eq!(
            graph.value(update).shape,
            [Dim::Symbolic(rows), Dim::Symbolic(other)]
        );
        assert!(resident_audit_one_row(&graph, update).is_err());
        graph.symbol_constraints.get_mut(&rows).unwrap().min = Some(2);
        assert!(resident_audit_one_row(&graph, position).is_err());
    }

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
        assert_eq!(graph.value(input).shape, [symbol]);

        apply(&mut graph, &[("input".into(), 0, 3)]).unwrap();
        assert_eq!(graph.value(input).shape, [Dim::Static(3)]);
        assert_eq!(graph.value(output).shape, [Dim::Static(3)]);
    }
}
