//! Compile-time dimension bindings for shape-specialized sessions.

use std::collections::HashMap;

use nxrt_ir::{Dim, Graph, Value};

use crate::{Result, SessionError};

fn boundary_ports(graph: &Graph) -> HashMap<&str, &Value> {
    graph
        .inputs()
        .iter()
        .chain(graph.outputs())
        .filter_map(|&id| {
            let value = graph.value(id);
            Some((value.name.as_deref()?, value))
        })
        .collect()
}

pub(super) fn declare_varying_extents(
    graph: &mut Graph,
    extents: &[(String, usize)],
) -> Result<()> {
    if extents.is_empty() {
        return Ok(());
    }
    let ports = boundary_ports(graph);
    let invalid = SessionError::InvalidVaryingBoundaryExtent;
    for (port, axis) in extents {
        let value = ports.get(port.as_str()).ok_or_else(|| {
            invalid(format!(
                "{port:?} is not a named input or output; use a model port name"
            ))
        })?;
        if let Some(rank) = value.rank()
            && *axis >= rank
        {
            return Err(invalid(format!(
                "{port:?} axis {axis} is out of bounds for rank {rank}; use an axis below the rank"
            )));
        }
    }
    for (port, axis) in extents {
        graph.declare_varying_boundary_extent(port.as_str(), *axis);
    }
    Ok(())
}

pub(super) fn apply(graph: &mut Graph, overrides: &[(String, usize, usize)]) -> Result<()> {
    if overrides.is_empty() {
        return Ok(());
    }
    let invalid = SessionError::InvalidDimensionOverrides;
    let ports = boundary_ports(graph);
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

    for mut value in graph.values_mut() {
        value.map_shape_dims(|dim| match dim {
            Dim::Symbolic(symbol) => bindings.get(&symbol).copied().map_or(dim, Dim::Static),
            other => other,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, SymbolId};

    #[test]
    fn varying_extent_declarations_resolve_boundary_symbols_without_changing_shapes() {
        let mut graph = Graph::new();
        let width = graph.intern_symbol("changing_width");
        let input = graph.create_named_value(
            "buffer",
            DataType::Float32,
            vec![Dim::Static(2), Dim::Symbolic(width)],
        );
        graph.add_input(input);

        assert!(
            declare_varying_extents(&mut graph, &[("buffer".into(), 1), ("buffer".into(), 2)])
                .unwrap_err()
                .to_string()
                .contains("out of bounds for rank 2")
        );
        assert_eq!(graph.varying_extent_symbols().count(), 0);

        declare_varying_extents(&mut graph, &[("buffer".into(), 0), ("buffer".into(), 1)]).unwrap();
        assert_eq!(graph.varying_extent_symbols().collect::<Vec<_>>(), [width]);
        assert_eq!(
            graph.value(input).shape(),
            [Dim::Static(2), Dim::Symbolic(width)]
        );
    }

    #[test]
    fn session_builder_carries_output_extent_through_shape_inference() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 17);
        let extent = graph.intern_symbol("width");
        let input = graph.create_named_value(
            "buffer",
            DataType::Float32,
            vec![Dim::Static(2), Dim::Symbolic(extent), Dim::Static(3)],
        );
        let output = graph.create_named_value("result", DataType::Float32, vec![]);
        graph.value_mut(output).clear_shape();
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(nxrt_ir::Node::new(
            nxrt_ir::NodeId(0),
            "Flatten",
            vec![Some(input)],
            vec![output],
        ));

        let session = crate::InferenceSession::builder()
            .model_graph(graph, std::sync::Arc::new(nxrt_loader::WeightStore::new()))
            .device(crate::DevicePreference::Cpu)
            .varying_boundary_extent("result", 1)
            .build()
            .unwrap();
        let graph = session.graph();
        let [Dim::Static(2), Dim::Symbolic(derived)] = graph.value(graph.outputs()[0]).shape()
        else {
            panic!("Flatten must infer [2, width * 3]");
        };
        assert_ne!(*derived, extent);
        assert_eq!(
            graph.varying_extent_symbols().collect::<Vec<_>>(),
            [*derived]
        );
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
        assert_eq!(graph.value(input).shape(), [symbol]);

        apply(&mut graph, &[("input".into(), 0, 3)]).unwrap();
        assert_eq!(graph.value(input).shape(), [Dim::Static(3)]);
        assert_eq!(graph.value(output).shape(), [Dim::Static(3)]);
    }
}
