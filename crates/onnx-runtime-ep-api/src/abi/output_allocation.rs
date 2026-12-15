//! Cold allocation selection for an actual plugin claim boundary.
use super::SubgraphClaim;
use crate::{EpError, Result};
use onnx_runtime_ir::{DataType, Dim, Graph};
use std::collections::HashSet;

pub(super) fn kernel_sized_dtypes(
    graph: &Graph,
    claim: &SubgraphClaim,
) -> Result<Option<Vec<DataType>>> {
    // Session binds graph-input symbols from the actual Run inputs; its
    // private claim shape graph also binds each boundary-input symbol. These
    // outputs can use the existing caller-sized path without an owned Vec.
    let bound: HashSet<_> = graph
        .inputs()
        .iter()
        .chain(&claim.input_values)
        .filter_map(|&id| graph.value(id).tensor_shape())
        .flatten()
        .filter_map(|dim| match dim {
            Dim::Symbolic(symbol) => Some(*symbol),
            Dim::Static(_) => None,
        })
        .collect();
    let unresolved = claim.output_values.iter().any(|&id| {
        let value = graph.value(id);
        value.tensor_shape().is_none_or(|shape| {
            shape.iter().any(|dim| match dim {
                Dim::Static(_) => false,
                Dim::Symbolic(symbol) => !bound.contains(symbol),
            })
        }) || value.tensor_dtype().is_none()
    });
    // A fresh output symbol might also be inferable by the private shape
    // program. Conservatively use kernel sizing here rather than introduce a
    // second shape interpreter in the ABI's cold allocation selection.
    if !unresolved {
        return Ok(None);
    }
    claim
        .output_values
        .iter()
        .map(|&id| {
            let value = graph.value(id);
            value
                .tensor_dtype()
                .filter(|dtype| !matches!(dtype, DataType::Undefined | DataType::String))
                .ok_or_else(|| EpError::KernelFailed(format!(
                    "plugin claim {:?} output value#{} ({:?}) requires kernel-sized allocation but has unsupported type {:?}; declare fixed-width tensor outputs before Compile; sequence/string outputs require a separate allocation protocol",
                    claim.node_ids, id.0, value.name, value.declared_type
                )))
        })
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EpId;
    use onnx_runtime_ir::{Dim, NodeId, SymbolId, static_shape};

    #[test]
    fn symbolic_claim_boundary_uses_kernel_allocation_without_control_flow() {
        let mut graph = Graph::new();
        let rows = graph.create_named_value(
            "rows",
            DataType::Float32,
            vec![Dim::Symbolic(SymbolId(0)), Dim::Static(4)],
        );
        let scalar = graph.create_named_value("count", DataType::Int64, vec![]);
        let claim = SubgraphClaim {
            ep_id: EpId(0),
            node_ids: vec![NodeId(0)],
            input_values: vec![],
            output_values: vec![rows, scalar],
            meta_def: None,
        };
        assert_eq!(
            kernel_sized_dtypes(&graph, &claim).unwrap(),
            Some(vec![DataType::Float32, DataType::Int64])
        );
        graph.value_mut(rows).clear_shape();
        assert!(
            kernel_sized_dtypes(&graph, &claim).unwrap().is_some(),
            "unknown rank differs from scalar"
        );
        graph
            .value_mut(rows)
            .set_tensor_facts(DataType::Float32, static_shape([0, 4]));
        graph.insert_node(onnx_runtime_ir::Node::new(
            NodeId(0),
            "If",
            vec![],
            vec![rows, scalar],
        ));
        graph.set_subgraph(NodeId(0), "then_branch", Graph::new());
        assert_eq!(
            kernel_sized_dtypes(&graph, &claim).unwrap(),
            None,
            "static zero extents and scalars need no dynamic allocation"
        );
    }

    #[test]
    fn input_bound_symbols_keep_caller_allocation_but_new_output_symbols_do_not() {
        let mut graph = Graph::new();
        let input = graph.create_named_value(
            "input",
            DataType::Float32,
            vec![Dim::Symbolic(SymbolId(0)), Dim::Static(4)],
        );
        graph.add_input(input);
        let boundary = graph.create_named_value(
            "boundary",
            DataType::Float32,
            vec![Dim::Symbolic(SymbolId(1)), Dim::Static(4)],
        );
        let output = graph.create_named_value(
            "output",
            DataType::Float32,
            vec![Dim::Symbolic(SymbolId(1)), Dim::Static(4)],
        );
        let claim = SubgraphClaim {
            ep_id: EpId(0),
            node_ids: vec![NodeId(0)],
            input_values: vec![boundary],
            output_values: vec![output],
            meta_def: None,
        };
        assert_eq!(
            kernel_sized_dtypes(&graph, &claim).unwrap(),
            None,
            "boundary input binds its own runtime shape, even when it came from a data-dependent preceding claim"
        );
        graph
            .value_mut(output)
            .set_dim(0, Dim::Symbolic(SymbolId(0)));
        assert_eq!(
            kernel_sized_dtypes(&graph, &claim).unwrap(),
            None,
            "outer graph input symbols are already bound by Session"
        );
        graph
            .value_mut(output)
            .set_dim(0, Dim::Symbolic(SymbolId(2)));
        assert_eq!(
            kernel_sized_dtypes(&graph, &claim).unwrap(),
            Some(vec![DataType::Float32]),
            "new data-dependent dimensions require the existing kernel-sized protocol"
        );
        graph.mark_value_shape_unknown(boundary);
        graph
            .value_mut(output)
            .set_dim(0, Dim::Symbolic(SymbolId(1)));
        assert!(
            kernel_sized_dtypes(&graph, &claim).unwrap().is_some(),
            "unknown-rank placeholder dimensions cannot mint binding facts"
        );
    }

    #[test]
    fn dynamic_claim_rejects_non_tensor_output_without_undefined_fallback() {
        let mut graph = Graph::new();
        let output = graph.create_named_value("sequence", DataType::Float32, vec![]);
        graph
            .value_mut(output)
            .set_declared_type(Some(onnx_runtime_ir::TypeProto {
                value: Some(onnx_runtime_ir::onnx::type_proto::Value::SequenceType(
                    Default::default(),
                )),
                ..Default::default()
            }));
        let claim = SubgraphClaim {
            ep_id: EpId(0),
            node_ids: vec![NodeId(0)],
            input_values: vec![],
            output_values: vec![output],
            meta_def: None,
        };
        assert!(
            kernel_sized_dtypes(&graph, &claim)
                .unwrap_err()
                .to_string()
                .contains("sequence/string outputs require a separate allocation protocol")
        );
    }

    #[test]
    fn dynamic_claim_rejects_unsupported_boundary_dtype_before_compile() {
        let mut graph = Graph::new();
        let output =
            graph.create_named_value("text", DataType::String, vec![Dim::Symbolic(SymbolId(0))]);
        let claim = SubgraphClaim {
            ep_id: EpId(0),
            node_ids: vec![NodeId(7)],
            input_values: vec![],
            output_values: vec![output],
            meta_def: None,
        };
        let message = kernel_sized_dtypes(&graph, &claim).unwrap_err().to_string();
        assert!(
            message.contains("value#0")
                && message.contains("text")
                && message.contains("before Compile"),
            "{message}"
        );
    }
}
