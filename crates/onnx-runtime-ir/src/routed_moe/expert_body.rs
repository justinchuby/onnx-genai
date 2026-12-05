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

pub struct SelectedExpertBody {
    graph: Graph,
    activation: ValueId,
    operands: Vec<ExpertOperand>,
    experts: usize,
    hidden: usize,
    intermediate: usize,
}
impl SelectedExpertBody {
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
    /// Preserve the selected source decoding program: affine banks use exact
    /// MatMulNBits-compatible layouts; Q4_0 banks use DequantizePacked-29.
    /// Other or mixed encodings decline instead of reinterpreting their bytes.
    pub fn from_source(source: &Graph, node: &Node) -> Result<Self, String> {
        if node.op_type != super::OP
            || node.domain != crate::RUNTIME_DOMAIN
            || !node.overload.is_empty()
            || source.effective_opset(node) != Some(1)
        {
            return Err("expert body requires the selected QuantizedRoutedMoE-1 contract in pkg.nxrt._private".into());
        }
        let attributes = Attributes::from_node(node)?;
        let affine = matches!(
            (&attributes.first, &attributes.down),
            (BankEncoding::Affine { .. }, BankEncoding::Affine { .. })
        );
        let q4 = matches!((&attributes.first, &attributes.down),
            (BankEncoding::Packed(first), BankEncoding::Packed(down))
                if first.format() == crate::dequantize_packed::Format::Q4_0
                    && down.format() == crate::dequantize_packed::Format::Q4_0
                    && first.dtype() == DataType::Float32 && down.dtype() == DataType::Float32);
        if !affine && !q4 {
            let describe = |encoding: &BankEncoding| match encoding {
                BankEncoding::Packed(metadata) => format!(
                    "{} {:?} {:?}",
                    metadata.format().name(),
                    metadata.dtype(),
                    metadata.shape()
                ),
                BankEncoding::Affine { block, zero } => {
                    format!("affine:u4 Uint8/FLOAT block={block} zero={zero}")
                }
            };
            return Err(format!(
                "{} node {:?} '{}': packed/GGUF expert placement rejected first={}, down={}; supports Q4_0 x Q4_0 FLOAT source bodies or existing affine x affine layouts; preserve the CPU path or select a supported source encoding",
                node.op_type,
                node.id,
                node.name,
                describe(&attributes.first),
                describe(&attributes.down)
            ));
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
        let [Some(x), Some(_), Some(first), _, _, Some(_), _, _] = node.inputs.as_slice() else {
            return Err(fail(
                "expected the complete activation/router and two positional bank signatures",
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
        let first_shape = match &attributes.first {
            BankEncoding::Affine { .. } => shape(2)?,
            BankEncoding::Packed(metadata) => metadata.shape().to_vec(),
        };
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
            if let BankEncoding::Packed(metadata) = encoding {
                if metadata.format() != crate::dequantize_packed::Format::Q4_0
                    || metadata.dtype() != DataType::Float32
                    || metadata.shape() != [*experts, width, depth]
                    || node.inputs[start + 1].is_some()
                    || node.inputs[start + 2].is_some()
                {
                    return Err(fail(
                        "Q4_0 source bank must match the complete expert-major FLOAT logical shape and omit affine scale/zero inputs",
                    ));
                }
                let id = node.inputs[start].ok_or_else(|| fail("missing Q4_0 bank"))?;
                let source_dims = shape(start)?;
                metadata
                    .validate_input(source.value(id).dtype, &source_dims)
                    .map_err(|reason| fail(&format!("Q4_0 source input {start}: {reason}")))?;
                let mut decode = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
                decode.attributes.insert(
                    "format".into(),
                    Attribute::String(metadata.format().name().as_bytes().to_vec()),
                );
                decode.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(
                        [width, depth]
                            .into_iter()
                            .map(|n| {
                                i64::try_from(n)
                                    .map_err(|_| fail("Q4_0 body dimension exceeds INT64"))
                            })
                            .collect::<Result<_, _>>()?,
                    ),
                );
                decode.attributes.insert(
                    "output_dtype".into(),
                    Attribute::Int(i64::from(DataType::Float32.to_onnx())),
                );
                let body_metadata = crate::dequantize_packed::Metadata::from_node(&decode)?;
                let bytes = body_metadata.packed_bytes();
                if bytes.checked_mul(*experts) != Some(metadata.packed_bytes()) {
                    return Err(fail(
                        "Q4_0 expert byte ranges do not exactly partition the original bank",
                    ));
                }
                let encoded = graph.create_named_value(
                    format!("source_input_{start}"),
                    DataType::Uint8,
                    static_shape([bytes]),
                );
                graph.add_input(encoded);
                operands.push(ExpertOperand {
                    source: SourceInputSlot(start),
                    value: encoded,
                    source_shape: source_dims,
                    body_shape: vec![bytes],
                    bytes,
                    dtype: DataType::Uint8,
                });
                let decoded = graph.create_value(DataType::Float32, static_shape([width, depth]));
                decode.inputs = vec![Some(encoded)];
                decode.outputs = vec![Some(decoded)];
                graph.insert_node(decode);
                let transposed =
                    graph.create_value(DataType::Float32, static_shape([depth, width]));
                let mut transpose = Node::new(
                    NodeId(0),
                    "Transpose",
                    vec![Some(decoded)],
                    vec![transposed],
                );
                transpose
                    .attributes
                    .insert("perm".into(), Attribute::Ints(vec![1, 0]));
                graph.insert_node(transpose);
                let output = graph.create_value(
                    DataType::Float32,
                    vec![Dim::Symbolic(rows), Dim::Static(width)],
                );
                graph.insert_node(Node::new(
                    NodeId(0),
                    "MatMul",
                    vec![Some(input), Some(transposed)],
                    vec![output],
                ));
                return Ok(output);
            }
            let BankEncoding::Affine { block, zero } = encoding else {
                unreachable!("every selected source encoding was handled above")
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
    fn packed_source(
        first: crate::dequantize_packed::Format,
        down: crate::dequantize_packed::Format,
    ) -> (Graph, NodeId) {
        let mut graph = Graph::new();
        graph.opset_imports.insert(crate::RUNTIME_DOMAIN.into(), 1);
        let x = graph.create_value(DataType::Float32, static_shape([2, 32]));
        let router = graph.create_value(DataType::Float32, static_shape([2, 3]));
        graph.add_input(x);
        graph.add_input(router);
        let mut inputs = vec![Some(x), Some(router)];
        let y = graph.create_value(DataType::Float32, static_shape([2, 32]));
        let mut node = Node::new(NodeId(0), super::super::OP, vec![], vec![y]);
        node.domain = crate::RUNTIME_DOMAIN.into();
        node.name = "packed_source_witness".into();
        node.attributes.insert("k".into(), Attribute::Int(2));
        node.attributes
            .insert("alpha".into(), Attribute::Float(1.7));
        node.attributes
            .insert("beta".into(), Attribute::Float(0.125));
        node.attributes
            .insert("limit".into(), Attribute::Float(0.75));
        for (prefix, format, dims) in [
            ("first", first, vec![3, 128, 32]),
            ("down", down, vec![3, 32, 64]),
        ] {
            let mut descriptor = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
            descriptor
                .attributes
                .insert("format".into(), Attribute::String(format.name().into()));
            descriptor
                .attributes
                .insert("shape".into(), Attribute::Ints(dims));
            let metadata = crate::dequantize_packed::Metadata::from_node(&descriptor).unwrap();
            let value =
                graph.create_value(DataType::Uint8, static_shape([metadata.packed_bytes()]));
            graph.add_input(value);
            inputs.extend([Some(value), None, None]);
            BankEncoding::Packed(metadata)
                .write_attributes(&mut node, prefix)
                .unwrap();
        }
        node.inputs = inputs;
        let id = graph.insert_node(node);
        graph.add_output(y);
        (graph, id)
    }

    #[test]
    fn q4_body_preserves_flat_expert_ranges_and_standard_decoding_before_transpose() {
        use crate::dequantize_packed::{Format, Metadata};
        let (graph, id) = packed_source(Format::Q4_0, Format::Q4_0);
        let body = SelectedExpertBody::from_source(&graph, graph.node(id)).unwrap();
        assert_eq!(
            (body.experts(), body.hidden(), body.intermediate()),
            (3, 32, 64)
        );
        assert_eq!(
            body.operands()
                .iter()
                .map(|o| (
                    o.source().get(),
                    o.source_shape().to_vec(),
                    o.body_shape().to_vec(),
                    o.expert_bytes()
                ))
                .collect::<Vec<_>>(),
            vec![
                (2, vec![6912], vec![2304], 2304),
                (5, vec![3456], vec![1152], 1152)
            ]
        );
        let mut decoded = Vec::new();
        for node in body
            .graph()
            .nodes
            .values()
            .filter(|n| n.op_type == "DequantizePacked")
        {
            let metadata = Metadata::from_node(node).unwrap();
            assert_eq!(metadata.format(), Format::Q4_0);
            assert_eq!(metadata.dtype(), DataType::Float32);
            decoded.push(metadata.shape().to_vec());
        }
        decoded.sort();
        assert_eq!(decoded, vec![vec![32, 64], vec![128, 32]]);
        assert_eq!(
            body.graph()
                .nodes
                .values()
                .filter(|n| n.op_type == "MatMul")
                .count(),
            2
        );
        assert_eq!(
            body.graph()
                .nodes
                .values()
                .filter(|n| n.op_type == "Transpose"
                    && n.attr("perm").and_then(Attribute::as_ints) == Some(&[1, 0][..]))
                .count(),
            2
        );
        assert!(
            body.graph()
                .nodes
                .values()
                .all(|n| !matches!(n.op_type.as_str(), "MatMulNBits" | "TopK" | "Softmax"))
        );
        assert!(
            body.graph()
                .initializers
                .values()
                .all(|weight| weight.dtype() != DataType::Uint8),
            "encoded weights remain runtime views, never embedded or persistent decoded banks"
        );
        body.graph().validate().unwrap();
    }

    #[test]
    fn q4_export_declines_other_or_mixed_formats_and_incorrect_physical_extents() {
        use crate::dequantize_packed::Format;
        for (first, down) in [(Format::Q4_0, Format::Q8_0), (Format::Q8_0, Format::Q4_0)] {
            let (graph, id) = packed_source(first, down);
            let error = SelectedExpertBody::from_source(&graph, graph.node(id))
                .err()
                .unwrap();
            assert!(
                error.contains("node NodeId")
                    && error.contains(first.name())
                    && error.contains(down.name())
                    && error.contains("Float32"),
                "{error}"
            );
        }
        let (mut graph, id) = packed_source(Format::Q4_0, Format::Q4_0);
        let value = graph.node(id).inputs[2].unwrap();
        graph.value_mut(value).shape = static_shape([6911]);
        let error = SelectedExpertBody::from_source(&graph, graph.node(id))
            .err()
            .unwrap();
        assert!(error.contains("source input 2"), "{error}");
        graph.value_mut(value).shape = static_shape([6912]);
        assert!(SelectedExpertBody::from_source(&graph, graph.node(id)).is_ok());
    }

    #[test]
    fn body_has_complete_interleaved_math_runtime_slices_and_no_routing() {
        let (graph, node) = source();
        let body = SelectedExpertBody::from_source(&graph, graph.node(node)).unwrap();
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
        let reason = SelectedExpertBody::from_source(&graph, graph.node(node))
            .err()
            .unwrap();
        assert!(reason.contains("default 8"), "{reason}");
        graph
            .node_mut(node)
            .attributes
            .insert("first_zero".into(), Attribute::Int(8));
        assert!(SelectedExpertBody::from_source(&graph, graph.node(node)).is_ok());
        graph
            .node_mut(node)
            .attributes
            .insert("first_block".into(), Attribute::Int(8));
        let reason = SelectedExpertBody::from_source(&graph, graph.node(node))
            .err()
            .unwrap();
        assert!(reason.contains("power-of-two block >=16"), "{reason}");
    }
}
