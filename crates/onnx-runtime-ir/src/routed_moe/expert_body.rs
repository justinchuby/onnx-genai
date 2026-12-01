//! Canonical no-routing body of the proved SelectedLogits source contract.
//! Runtime expert slices replace whole-bank initializers. Routing, threshold
//! masking, weighting and final reduction remain with the enclosing operation.
use super::{Attributes, BankEncoding};
use crate::{
    Attribute, DataType, Dim, Graph, Node, NodeId, ValueId, as_static_shape, static_shape,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceInputSlot(usize);
impl SourceInputSlot {
    pub fn get(self) -> usize {
        self.0
    }
}

/// A verified contiguous expert-major source operand. Runtime binders must
/// validate actual layout before using the per-expert byte stride.
pub struct ExpertOperand {
    source: SourceInputSlot,
    value: ValueId,
    source_shape: Vec<usize>,
    body_shape: Vec<usize>,
    bytes: usize,
    dtype: DataType,
}
impl ExpertOperand {
    pub fn source(&self) -> SourceInputSlot {
        self.source
    }
    pub fn value(&self) -> ValueId {
        self.value
    }
    pub fn source_shape(&self) -> &[usize] {
        &self.source_shape
    }
    pub fn body_shape(&self) -> &[usize] {
        &self.body_shape
    }
    pub fn expert_bytes(&self) -> usize {
        self.bytes
    }
    pub fn dtype(&self) -> DataType {
        self.dtype
    }
}

pub struct AffineExpertBody {
    graph: Graph,
    activation: ValueId,
    operands: Vec<ExpertOperand>,
    experts: usize,
    hidden: usize,
    intermediate: usize,
}
impl AffineExpertBody {
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    pub fn activation(&self) -> ValueId {
        self.activation
    }
    pub fn operands(&self) -> &[ExpertOperand] {
        &self.operands
    }
    pub fn experts(&self) -> usize {
        self.experts
    }
    pub fn hidden(&self) -> usize {
        self.hidden
    }
    pub fn intermediate(&self) -> usize {
        self.intermediate
    }
    /// This conversion requires exact MatMulNBits layout compatibility. Other
    /// legal source encodings are explicit declines, not approximate rewrites.
    pub fn from_source(source: &Graph, node: &Node) -> Result<Self, String> {
        if node.op_type != super::OP
            || node.domain != crate::RUNTIME_DOMAIN
            || !node.overload.is_empty()
            || source.effective_opset(node) != Some(1)
        {
            return Err("expert body requires the selected QuantizedRoutedMoE-1 contract in pkg.nxrt._private".into());
        }
        let attributes = Attributes::from_node(node)?;
        if !matches!(attributes.first, BankEncoding::Affine { .. })
            || !matches!(attributes.down, BankEncoding::Affine { .. })
        {
            return Err("packed/GGUF expert banks require their source decoding program; affine body conversion declines this encoding".into());
        }
        if let Some(value) = node
            .input_values()
            .find(|&value| source.try_value(value).is_none())
        {
            return Err(format!(
                "expert body source input {value:?} is not live; supply a valid complete source graph"
            ));
        }
        let fail =
            |message: &str| format!("{} node {:?} expert body: {message}", super::OP, node.id);
        let [
            Some(x),
            Some(_),
            Some(first),
            Some(_),
            _,
            Some(_),
            Some(_),
            _,
        ] = node.inputs.as_slice()
        else {
            return Err(fail(
                "expected complete positional activation/router and two affine bank signatures",
            ));
        };
        let shape = |slot: usize| {
            node.inputs
                .get(slot)
                .copied()
                .flatten()
                .and_then(|id| source.try_value(id))
                .and_then(|value| value.tensor_shape())
                .and_then(|shape| as_static_shape(shape))
                .ok_or_else(|| fail("expert bank shapes must be concrete"))
        };
        let first_shape = shape(2)?;
        let [experts, first_rows, _] = first_shape.as_slice() else {
            return Err(fail("first codes must be rank three"));
        };
        let hidden = source
            .value(*x)
            .tensor_shape()
            .and_then(|s| s.last())
            .and_then(|dim| dim.as_static())
            .filter(|&v| v > 0)
            .ok_or_else(|| fail("activation hidden width must be positive and concrete"))?;
        if *experts == 0 || *first_rows == 0 || !first_rows.is_multiple_of(2) {
            return Err(fail(
                "expert count must be positive and first projection must have paired gate/up rows",
            ));
        }
        let intermediate = *first_rows / 2;
        if attributes.k.get() > *experts {
            return Err(fail("top-k exceeds expert count"));
        }
        if source.value(*first).dtype != DataType::Uint8
            || source.value(*x).dtype != DataType::Float32
        {
            return Err(fail(
                "body requires FLOAT activation and byte-encoded expert codes",
            ));
        }
        let mut graph = Graph::new();
        graph.ir_version = source.ir_version;
        graph.model_metadata_props = source.model_metadata_props.clone();
        graph.opset_imports.insert(String::new(), 29);
        graph.opset_imports.insert("com.microsoft".into(), 1);
        let rows = graph.intern_symbol("expert_rows");
        let activation = graph.create_named_value(
            "expert_input",
            DataType::Float32,
            vec![Dim::Symbolic(rows), Dim::Static(hidden)],
        );
        graph.add_input(activation);
        let mut operands = Vec::new();
        let mut projection = |graph: &mut Graph,
                              input,
                              encoding: &BankEncoding,
                              start: usize,
                              width: usize,
                              depth: usize|
         -> Result<ValueId, String> {
            let BankEncoding::Affine { block, zero } = encoding else {
                return Err(fail(
                    "packed/GGUF banks need their source decoding program; this affine conversion cannot reinterpret them",
                ));
            };
            if *block < 16 || !block.is_power_of_two() || !depth.is_multiple_of(*block) {
                return Err(fail(
                    "MatMulNBits conversion requires a power-of-two block >=16 dividing the full depth",
                ));
            }
            let blocks = depth / block;
            let has_zero = node.inputs[start + 2].is_some();
            if !has_zero && *zero != 8 {
                return Err(fail(
                    "omitted source zero points must equal MatMulNBits default 8; preserve explicit packed zero points for other defaults",
                ));
            }
            let mut inputs = vec![Some(input)];
            for (slot, dtype, source_dims, body_dims) in [
                (
                    start,
                    DataType::Uint8,
                    vec![*experts, width, depth / 2],
                    vec![width, blocks, block / 2],
                ),
                (
                    start + 1,
                    DataType::Float32,
                    vec![*experts, width, blocks],
                    vec![width, blocks],
                ),
                (
                    start + 2,
                    DataType::Uint8,
                    vec![*experts, width, blocks.div_ceil(2)],
                    vec![width, blocks.div_ceil(2)],
                ),
            ] {
                let Some(id) = node.inputs[slot] else {
                    inputs.push(None);
                    continue;
                };
                if source.value(id).dtype != dtype || shape(slot)? != source_dims {
                    return Err(fail(
                        "source codes/scales/zero geometry is incompatible with the exact row/block/nibble layout",
                    ));
                }
                let elements = body_dims
                    .iter()
                    .try_fold(1usize, |n, &d| n.checked_mul(d))
                    .ok_or_else(|| fail("expert extent overflow"))?;
                let bytes = dtype
                    .checked_storage_bytes(elements)
                    .filter(|&v| v <= isize::MAX as usize)
                    .ok_or_else(|| fail("expert storage is unaddressable"))?;
                bytes
                    .checked_mul(*experts)
                    .filter(|&v| v <= isize::MAX as usize)
                    .ok_or_else(|| fail("bank storage is unaddressable"))?;
                let value = graph.create_named_value(
                    format!("source_input_{slot}"),
                    dtype,
                    static_shape(body_dims.iter().copied()),
                );
                graph.add_input(value);
                operands.push(ExpertOperand {
                    source: SourceInputSlot(slot),
                    value,
                    source_shape: source_dims,
                    body_shape: body_dims,
                    bytes,
                    dtype,
                });
                inputs.push(Some(value));
            }
            let output = graph.create_value(
                DataType::Float32,
                vec![Dim::Symbolic(rows), Dim::Static(width)],
            );
            let mut projection = Node::new(NodeId(0), "MatMulNBits", inputs, vec![output]);
            projection.domain = "com.microsoft".into();
            projection.version = Some(1);
            for (name, value) in [
                ("K", depth),
                ("N", width),
                ("bits", 4),
                ("block_size", *block),
                ("accuracy_level", 0),
            ] {
                projection.attributes.insert(
                    name.into(),
                    Attribute::Int(
                        i64::try_from(value)
                            .map_err(|_| fail("projection attribute exceeds INT64"))?,
                    ),
                );
            }
            graph.insert_node(projection);
            Ok(output)
        };
        let first = projection(
            &mut graph,
            activation,
            &attributes.first,
            2,
            *first_rows,
            hidden,
        )?;
        let ints = |graph: &mut Graph, values: &[i64]| {
            let value = graph.create_value(DataType::Int64, static_shape([values.len()]));
            graph.set_initializer(
                value,
                crate::WeightRef::Inline(std::sync::Arc::new(crate::TensorData::from_raw(
                    DataType::Int64,
                    vec![values.len()],
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ))),
            );
            value
        };
        let end = ints(
            &mut graph,
            &[i64::try_from(*first_rows).map_err(|_| fail("first width exceeds INT64"))?],
        );
        let axis = ints(&mut graph, &[1]);
        let step = ints(&mut graph, &[2]);
        let slice = |graph: &mut Graph, offset| {
            let start = ints(graph, &[offset]);
            let output = graph.create_value(
                DataType::Float32,
                vec![Dim::Symbolic(rows), Dim::Static(intermediate)],
            );
            graph.insert_node(Node::new(
                NodeId(0),
                "Slice",
                vec![Some(first), Some(start), Some(end), Some(axis), Some(step)],
                vec![output],
            ));
            output
        };
        let gate = slice(&mut graph, 0);
        let up = slice(&mut graph, 1);
        let scalar = |graph: &mut Graph, float: f32| {
            let value = graph.create_value(DataType::Float32, static_shape([]));
            graph.set_initializer(
                value,
                crate::WeightRef::Inline(std::sync::Arc::new(crate::TensorData::from_raw(
                    DataType::Float32,
                    vec![],
                    float.to_le_bytes().to_vec(),
                ))),
            );
            value
        };
        let limit = scalar(&mut graph, attributes.limit);
        let minimum = scalar(&mut graph, -attributes.limit);
        let beta = scalar(&mut graph, attributes.beta);
        let op = |graph: &mut Graph, name, inputs: Vec<_>| {
            let value = graph.create_value(
                DataType::Float32,
                vec![Dim::Symbolic(rows), Dim::Static(intermediate)],
            );
            graph.insert_node(Node::new(NodeId(0), name, inputs, vec![value]));
            value
        };
        let gate = op(&mut graph, "Min", vec![Some(gate), Some(limit)]);
        let up = op(
            &mut graph,
            "Clip",
            vec![Some(up), Some(minimum), Some(limit)],
        );
        let up = op(&mut graph, "Add", vec![Some(up), Some(beta)]);
        let activated = graph.create_value(
            DataType::Float32,
            vec![Dim::Symbolic(rows), Dim::Static(intermediate)],
        );
        let mut activation_node = Node::new(
            NodeId(0),
            "SwiGLU",
            vec![Some(gate), Some(up)],
            vec![activated],
        );
        activation_node
            .attributes
            .insert("alpha".into(), Attribute::Float(attributes.alpha));
        graph.insert_node(activation_node);
        let output = projection(
            &mut graph,
            activated,
            &attributes.down,
            5,
            hidden,
            intermediate,
        )?;
        graph.add_output(output);
        graph
            .validate()
            .map_err(|errors| fail(&format!("generated body graph is invalid: {errors:?}")))?;
        Ok(Self {
            graph,
            activation,
            operands,
            experts: *experts,
            hidden,
            intermediate,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn source() -> (Graph, NodeId) {
        let mut graph = Graph::new();
        graph.opset_imports.insert(crate::RUNTIME_DOMAIN.into(), 1);
        let mut inputs = Vec::new();
        for (dtype, shape) in [
            (DataType::Float32, vec![2, 16]),
            (DataType::Float32, vec![2, 3]),
            (DataType::Uint8, vec![3, 32, 8]),
            (DataType::Float32, vec![3, 32, 1]),
            (DataType::Uint8, vec![3, 32, 1]),
            (DataType::Uint8, vec![3, 16, 8]),
            (DataType::Float32, vec![3, 16, 1]),
            (DataType::Uint8, vec![3, 16, 1]),
        ] {
            let value = graph.create_value(dtype, static_shape(shape));
            graph.add_input(value);
            inputs.push(Some(value));
        }
        let y = graph.create_value(DataType::Float32, static_shape([2, 16]));
        let mut node = Node::new(NodeId(0), super::super::OP, inputs, vec![y]);
        node.domain = crate::RUNTIME_DOMAIN.into();
        node.attributes = [
            ("k", Attribute::Int(2)),
            ("alpha", Attribute::Float(1.7)),
            ("beta", Attribute::Float(0.125)),
            ("limit", Attribute::Float(0.75)),
        ]
        .into_iter()
        .map(|(k, v)| (k.into(), v))
        .collect();
        for prefix in ["first", "down"] {
            BankEncoding::Affine { block: 16, zero: 8 }
                .write_attributes(&mut node, prefix)
                .unwrap();
        }
        let id = graph.insert_node(node);
        graph.add_output(y);
        (graph, id)
    }
    #[test]
    fn body_has_complete_interleaved_math_runtime_slices_and_no_routing() {
        let (graph, node) = source();
        let body = AffineExpertBody::from_source(&graph, graph.node(node)).unwrap();
        assert_eq!((body.experts, body.hidden, body.intermediate), (3, 16, 16));
        assert_eq!(
            body.graph.initializers.len(),
            8,
            "only fixed source literals are initializers"
        );
        assert!(
            body.graph
                .inputs
                .iter()
                .all(|id| !body.graph.initializers.contains_key(id)),
            "activation and every expert bank slice stay runtime operands"
        );
        assert_eq!(body.graph.inputs.len(), 7);
        assert_eq!(
            body.operands
                .iter()
                .map(|x| x.source().get())
                .collect::<Vec<_>>(),
            [2, 3, 4, 5, 6, 7]
        );
        assert_eq!(body.operands[0].body_shape(), [32, 1, 8]);
        assert_eq!(body.operands[0].source_shape(), [3, 32, 8]);
        assert_eq!(body.operands[0].expert_bytes(), 256);
        let nodes: Vec<_> = body.graph.nodes.values().collect();
        assert_eq!(
            nodes.iter().filter(|x| x.op_type == "MatMulNBits").count(),
            2
        );
        assert!(nodes.iter().all(|x| !matches!(
            x.op_type.as_str(),
            "TopK" | "Softmax" | "Where" | "ReduceSum"
        )));
        assert_eq!(
            nodes
                .iter()
                .find(|x| x.op_type == "SwiGLU")
                .unwrap()
                .attr("alpha")
                .and_then(Attribute::as_float),
            Some(1.7)
        );
        body.graph.validate().unwrap();
    }
    #[test]
    fn conversion_declines_incompatible_block_and_implicit_zero_without_changing_math() {
        let (mut graph, node) = source();
        graph.node_mut(node).inputs[4] = None;
        graph
            .node_mut(node)
            .attributes
            .insert("first_zero".into(), Attribute::Int(7));
        let reason = AffineExpertBody::from_source(&graph, graph.node(node))
            .err()
            .unwrap();
        assert!(reason.contains("default 8"), "{reason}");
        graph
            .node_mut(node)
            .attributes
            .insert("first_zero".into(), Attribute::Int(8));
        assert!(AffineExpertBody::from_source(&graph, graph.node(node)).is_ok());
        graph
            .node_mut(node)
            .attributes
            .insert("first_block".into(), Attribute::Int(8));
        let reason = AffineExpertBody::from_source(&graph, graph.node(node))
            .err()
            .unwrap();
        assert!(reason.contains("power-of-two block >=16"), "{reason}");
    }
}
