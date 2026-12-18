//! Scope-local TopK index provenance, with live geometry validation.
//!
//! A proof is structural, never an observation of previously valid index data.
//! Consumers retain the original score binding and validate its live shape before
//! using the proof. A region input cannot inherit a producer from another scope.

use crate::{DataType, Graph, NodeId, ValueId, WeightRef, is_default_domain};
use std::{collections::HashSet, num::NonZeroUsize};

/// Structural snapshot for one finalized compiled region. Rebuild it if any
/// producer or immutable initializer binding changes; live shape validation
/// does not authorize a different program or a mutable replacement constant.
#[derive(Clone, Debug)]
pub struct TopKIndexProof {
    scores: ValueId,
    axis: i64,
    reflected_extent: Option<usize>,
}

impl TopKIndexProof {
    pub fn scores(&self) -> ValueId {
        self.scores
    }

    /// Prove indices from nodes that actually execute in the consumer's region.
    /// Integer views preserve occurrences. `C - index` preserves the index range
    /// only when every reflection has C = live expert extent - 1.
    pub fn recognize(
        graph: &Graph,
        mut value: ValueId,
        region: &HashSet<NodeId>,
    ) -> Result<Self, &'static str> {
        let mut reflected_extent = None;
        for _ in 0..=region.len() {
            let v = graph.try_value(value).ok_or("routing value is missing")?;
            if graph.inputs().contains(&value) || graph.initializers().contains_key(&value) {
                return Err(
                    "routing value is a region input or initializer, not local TopK provenance",
                );
            }
            if v.tensor_dtype() != Some(DataType::Int64) {
                return Err(
                    "routing provenance requires INT64 TopK indices and value-preserving views",
                );
            }
            let id = v.producer.ok_or("routing value has no local producer")?;
            if !region.contains(&id) {
                return Err("routing producer is outside the compiled region");
            }
            let node = graph.try_node(id).ok_or("routing producer is missing")?;
            if !is_default_domain(&node.domain)
                || !node.overload.is_empty()
                || graph.subgraphs().keys().any(|(owner, _)| *owner == id)
            {
                return Err("routing producer is not a standard ONNX operation");
            }
            let version = graph
                .effective_opset(node)
                .ok_or("routing producer has no resolved opset")?;
            if node.op_type == "TopK" {
                if !(1..=29).contains(&version)
                    || node.outputs.len() != 2
                    || node.outputs[1] != Some(value)
                    || node.inputs.len() != if version < 10 { 1 } else { 2 }
                    || node.inputs.iter().any(Option::is_none)
                    || (version < 10
                        && !matches!(node.attr("k").and_then(|a| a.as_int()), Some(k) if k > 0))
                    || node
                        .attributes
                        .iter()
                        .any(|(name, attr)| match name.as_str() {
                            "axis" => attr.as_int().is_none(),
                            "k" if version < 10 => !matches!(attr.as_int(), Some(k) if k > 0),
                            "largest" | "sorted" if version >= 11 => {
                                !matches!(attr.as_int(), Some(0 | 1))
                            }
                            _ => true,
                        })
                {
                    return Err("routing producer is not a supported TopK index output");
                }
                let scores = node.inputs[0].unwrap();
                graph
                    .try_value(scores)
                    .ok_or("TopK score binding is missing")?;
                return Ok(Self {
                    scores,
                    axis: node.attr("axis").map_or(-1, |a| a.as_int().unwrap()),
                    reflected_extent,
                });
            }
            if node.outputs.as_slice() != [Some(value)] || !(1..=29).contains(&version) {
                return Err("routing transform is not a supported single-output operation");
            }
            let next = match node.op_type.as_str() {
                "Identity" | "Transpose" if node.inputs.len() == 1 => node.inputs[0],
                "Reshape" if version >= 5 && node.inputs.len() == 2 => node.inputs[0],
                "Squeeze" | "Unsqueeze" if (1..=2).contains(&node.inputs.len()) => node.inputs[0],
                "Sub" if version >= 14 && node.inputs.len() == 2 && node.attributes.is_empty() => {
                    let constant = node.inputs[0].ok_or("index reflection has no constant")?;
                    let constant_value = graph
                        .try_value(constant)
                        .ok_or("index reflection constant is missing")?;
                    if !graph.is_constant_initializer(constant) || constant_value.producer.is_some()
                    {
                        return Err("index reflection constant is overridable");
                    }
                    let Some(WeightRef::Inline(tensor)) = graph.initializers().get(&constant)
                    else {
                        return Err("index reflection requires an owned immutable integer scalar");
                    };
                    if graph
                        .try_value(constant)
                        .and_then(|value| value.tensor_dtype())
                        != Some(DataType::Int64)
                        || tensor.dtype != DataType::Int64
                        || tensor.dims.iter().any(|&dim| dim != 1)
                        || tensor.data.len() != 8
                    {
                        return Err("index reflection requires one INT64 constant element");
                    }
                    let extent = i64::from_le_bytes(tensor.data.as_slice().try_into().unwrap())
                        .checked_add(1)
                        .and_then(|n| usize::try_from(n).ok())
                        .filter(|&n| n > 0)
                        .ok_or("index reflection extent is invalid or overflows")?;
                    if reflected_extent.is_some_and(|old| old != extent) {
                        return Err("index reflections require the same expert extent");
                    }
                    reflected_extent = Some(extent);
                    node.inputs[1]
                }
                _ => {
                    return Err(
                        "routing transform does not preserve the TopK index range and multiplicity",
                    );
                }
            };
            value = next.ok_or("routing transform has no index input")?;
        }
        Err("routing provenance contains a cycle or exceeds the compiled region")
    }

    /// Validate against the *current* score shape and bank extent. The product
    /// of non-selection axes bounds each expert's occurrences, including after
    /// flattening or an index reflection. Backend-specific small-row thresholds
    /// remain the consumer's policy, rather than part of this semantic proof.
    pub fn rows_per_index<T: Copy + TryInto<usize>>(
        &self,
        shape: &[T],
        experts: usize,
    ) -> Result<NonZeroUsize, &'static str> {
        let rank = i64::try_from(shape.len()).map_err(|_| "TopK score rank overflows")?;
        let axis = if self.axis < 0 {
            self.axis.checked_add(rank)
        } else {
            Some(self.axis)
        }
        .and_then(|axis| usize::try_from(axis).ok())
        .filter(|&axis| axis < shape.len())
        .ok_or("TopK axis is outside the live score rank")?;
        let extent = shape[axis]
            .try_into()
            .ok()
            .ok_or("TopK expert axis is negative or overflows")?;
        if experts == 0 || extent != experts || self.reflected_extent.is_some_and(|n| n != experts)
        {
            return Err("live TopK expert extent does not match the bank and index reflections");
        }
        let rows = shape
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != axis)
            .try_fold(1usize, |rows, (_, &dim)| {
                rows.checked_mul(dim.try_into().ok()?)
            })
            .and_then(NonZeroUsize::new)
            .ok_or("live TopK row product is zero, negative or overflows")?;
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Attribute, Node, TensorData, static_shape};
    use std::sync::Arc;

    fn recognize(
        graph: &Graph,
        value: ValueId,
        region: &[NodeId],
    ) -> Result<TopKIndexProof, &'static str> {
        TopKIndexProof::recognize(graph, value, &region.iter().copied().collect())
    }

    fn fixture(reflect: bool) -> (Graph, ValueId, ValueId, ValueId, Vec<NodeId>) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let scores = graph.create_value(DataType::Float32, static_shape([2, 3]));
        graph.add_input(scores);
        let k = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            k,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                2i64.to_le_bytes().to_vec(),
            ))),
        );
        let logits = graph.create_value(DataType::Float32, static_shape([2, 2]));
        let indices = graph.create_value(DataType::Int64, static_shape([2, 2]));
        let top = graph.insert_node(Node::new(
            NodeId(0),
            "TopK",
            vec![Some(scores), Some(k)],
            vec![logits, indices],
        ));
        let scalar = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            scalar,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                2i64.to_le_bytes().to_vec(),
            ))),
        );
        let output = graph.create_value(DataType::Int64, static_shape([2, 2]));
        let node = graph.insert_node(Node::new(
            NodeId(0),
            if reflect { "Sub" } else { "Identity" },
            if reflect {
                vec![Some(scalar), Some(indices)]
            } else {
                vec![Some(indices)]
            },
            vec![output],
        ));
        (graph, scores, scalar, output, vec![top, node])
    }

    #[test]
    fn local_views_and_reflections_validate_the_live_geometry() {
        for reflect in [false, true] {
            let (graph, scores, _, out, region) = fixture(reflect);
            let proof = recognize(&graph, out, &region).unwrap();
            assert_eq!(proof.scores(), scores);
            assert_eq!(proof.rows_per_index(&[2i32, 3], 3).unwrap().get(), 2);
            assert_eq!(proof.rows_per_index(&[2i32, 2, 3], 3).unwrap().get(), 4);
            assert!(proof.rows_per_index(&[2i32, 4], 3).is_err());
            assert_eq!(proof.rows_per_index(&[2i32, 4], 4).is_err(), reflect);
            assert!(proof.rows_per_index(&[0i32, 3], 3).is_err());
            assert!(proof.rows_per_index(&[-1i32, 3], 3).is_err());
            assert!(proof.rows_per_index(&[usize::MAX, 2, 3], 3).is_err());
            assert!(proof.rows_per_index::<usize>(&[], 3).is_err());
        }
    }

    #[test]
    fn every_integer_view_preserves_occurrences_after_flattening() {
        let (mut graph, _, _, mut out, mut region) = fixture(true);
        let shape = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            shape,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                4i64.to_le_bytes().to_vec(),
            ))),
        );
        let axes = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            axes,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                0i64.to_le_bytes().to_vec(),
            ))),
        );
        for (op, dims) in [
            ("Reshape", vec![4]),
            ("Squeeze", vec![4]),
            ("Unsqueeze", vec![1, 4]),
            ("Transpose", vec![4, 1]),
            ("Identity", vec![4, 1]),
        ] {
            let next = graph.create_value(DataType::Int64, static_shape(dims));
            let inputs = match op {
                "Reshape" => vec![Some(out), Some(shape)],
                "Unsqueeze" => vec![Some(out), Some(axes)],
                _ => vec![Some(out)],
            };
            let node = graph.insert_node(Node::new(NodeId(0), op, inputs, vec![next]));
            region.push(node);
            out = next;
        }
        let proof = recognize(&graph, out, &region).unwrap();
        assert_eq!(proof.rows_per_index(&[2i32, 3], 3).unwrap().get(), 2);
    }

    #[test]
    fn region_boundary_and_overridable_constants_do_not_inherit_proofs() {
        let (graph, _, constant, out, region) = fixture(true);
        assert!(recognize(&graph, out, &region[1..]).is_err());
        let mut boundary = graph.clone();
        boundary.add_input(out);
        assert!(recognize(&boundary, out, &region).is_err());
        let mut overridden = graph.clone();
        overridden.add_input(constant);
        assert!(recognize(&overridden, out, &region).is_err());
        let mut legacy_constant = overridden.clone();
        legacy_constant.ir_version = Some(3);
        assert!(recognize(&legacy_constant, out, &region).is_ok());
        overridden.ir_version = Some(11);
        assert!(recognize(&overridden, out, &region).is_err());
        let indices = graph.node(region[0]).outputs[1].unwrap();
        let mut boundary = graph.clone();
        boundary.add_input(indices);
        assert!(recognize(&boundary, out, &region).is_err());
    }

    #[test]
    fn rejects_unproved_operations_wrong_topk_output_and_custom_domains() {
        let (graph, _, _, out, region) = fixture(false);
        for op in ["Add", "Cast", "Gather", "Expand", "Tile", "Neg"] {
            let mut invalid = graph.clone();
            invalid.node_mut(region[1]).set_op_type(op);
            assert!(recognize(&invalid, out, &region).is_err(), "{op}");
        }
        let mut wrong = graph.clone();
        let outs = wrong.node(region[0]).outputs().to_vec();
        wrong.set_node_outputs(region[0], vec![outs[1], outs[0]]);
        assert!(recognize(&wrong, out, &region).is_err());
        let mut custom = graph.clone();
        custom.node_mut(region[1]).set_domain("custom");
        assert!(recognize(&custom, out, &region).is_err());
        let mut overloaded = graph.clone();
        overloaded.node_mut(region[1]).set_overload("other");
        assert!(recognize(&overloaded, out, &region).is_err());
    }

    #[test]
    fn rejects_invalid_reflection_constants_and_reversed_subtraction() {
        let (graph, _, constant, out, region) = fixture(true);
        for c in [-1, i64::MAX] {
            let mut invalid = graph.clone();
            invalid.set_initializer(
                constant,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    c.to_le_bytes().to_vec(),
                ))),
            );
            assert!(recognize(&invalid, out, &region).is_err());
        }
        let mut wrong = graph.clone();
        let ins = wrong.node(region[1]).inputs().to_vec();
        wrong.set_node_inputs(region[1], vec![ins[1], ins[0]]);
        assert!(recognize(&wrong, out, &region).is_err());
        let mut vector = graph.clone();
        vector.set_initializer(
            constant,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [2i64.to_le_bytes(), 2i64.to_le_bytes()].concat(),
            ))),
        );
        assert!(recognize(&vector, out, &region).is_err());
    }

    #[test]
    fn validates_axis_attributes_versions_and_index_dtype() {
        let (graph, _, _, out, region) = fixture(false);
        let mut axis = graph.clone();
        axis.node_mut(region[0])
            .attributes_mut()
            .insert("axis".into(), Attribute::Int(1));
        let proof = recognize(&axis, out, &region).unwrap();
        assert_eq!(proof.rows_per_index(&[2i32, 3, 2], 3).unwrap().get(), 4);
        assert!(proof.rows_per_index(&[2i32], 3).is_err());
        for version in [10, 11, 29] {
            let mut valid = graph.clone();
            valid.node_mut(region[0]).set_version(Some(version));
            assert!(recognize(&valid, out, &region).is_ok());
        }
        for version in [1, 30] {
            let mut invalid = graph.clone();
            invalid.node_mut(region[0]).set_version(Some(version));
            assert!(recognize(&invalid, out, &region).is_err());
        }
        let mut attr = graph.clone();
        attr.node_mut(region[0])
            .attributes_mut()
            .insert("axis".into(), Attribute::Float(1.));
        assert!(recognize(&attr, out, &region).is_err());
        let mut dtype = graph.clone();
        dtype.value_mut(out).set_dtype(DataType::Float32);
        assert!(recognize(&dtype, out, &region).is_err());
    }
    #[test]
    fn legacy_topk_and_cycles_keep_their_semantic_boundaries() {
        let (mut graph, _, _, out, region) = fixture(false);
        graph.node_mut(region[0]).set_version(Some(1));
        graph.truncate_inputs(region[0], 1);
        graph
            .node_mut(region[0])
            .attributes_mut()
            .insert("k".into(), Attribute::Int(2));
        let proof = recognize(&graph, out, &region).unwrap();
        assert_eq!(proof.rows_per_index(&[2i32, 3], 3).unwrap().get(), 2);
        let mut cycle = graph.clone();
        cycle.replace_input(region[1], 0, Some(out));
        assert!(recognize(&cycle, out, &region).is_err());
        graph.set_subgraph(region[1], "body", Graph::new());
        assert!(recognize(&graph, out, &region).is_err());
    }

    #[test]
    fn repeated_reflections_require_one_live_extent() {
        let (mut graph, _, constant, out, mut region) = fixture(true);
        let reflected = graph.create_value(DataType::Int64, static_shape([2, 2]));
        let node = graph.insert_node(Node::new(
            NodeId(0),
            "Sub",
            vec![Some(constant), Some(out)],
            vec![reflected],
        ));
        region.push(node);
        let proof = recognize(&graph, reflected, &region).unwrap();
        assert_eq!(proof.rows_per_index(&[2i32, 3], 3).unwrap().get(), 2);
        let other = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            other,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                3i64.to_le_bytes().to_vec(),
            ))),
        );
        graph.replace_input(node, 0, Some(other));
        assert!(recognize(&graph, reflected, &region).is_err());
    }
}
