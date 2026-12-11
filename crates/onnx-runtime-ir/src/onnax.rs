//! Canonical portable-function templates emitted by onnax.
use std::collections::HashSet;

use prost::Message;

use crate::onnx::{
    AttributeProto, FunctionProto, NodeProto, OperatorSetIdProto, TensorProto, attribute_proto,
    tensor_proto,
};

#[derive(Clone, Copy)]
enum Attr {
    None,
    Int(&'static str, i64),
    Tensor(&'static [i64], i64),
}

// SSA slots 0 and 1 are the gradient and target. Each step contributes one
// output at its table index + 2. This is the onnax shape-vector broadcast
// adjoint with the dummy singleton axis and allowzero reshape.
const SUM: [(&str, &[usize], Attr); 19] = [
    ("Shape", &[0], Attr::None),
    ("Size", &[2], Attr::None),
    ("Size", &[1], Attr::None),
    ("Sub", &[3, 4], Attr::None),
    ("Constant", &[], Attr::Tensor(&[1], 0)),
    ("Unsqueeze", &[5, 6], Attr::None),
    ("ConstantOfShape", &[7], Attr::Tensor(&[1], 1)),
    ("Concat", &[8, 1], Attr::Int("axis", 0)),
    ("Constant", &[], Attr::Tensor(&[], 1)),
    ("Equal", &[9, 10], Attr::None),
    ("NonZero", &[11], Attr::None),
    ("Constant", &[], Attr::Tensor(&[1], 0)),
    ("Squeeze", &[12, 13], Attr::None),
    ("Constant", &[], Attr::Tensor(&[1], -1)),
    ("Concat", &[14, 15], Attr::Int("axis", 0)),
    ("Constant", &[], Attr::Tensor(&[1], -1)),
    ("Unsqueeze", &[0, 17], Attr::None),
    ("ReduceSum", &[18, 16], Attr::Int("keepdims", 1)),
    ("Reshape", &[19, 1], Attr::Int("allowzero", 1)),
];

fn attribute(expected: Attr) -> Vec<AttributeProto> {
    match expected {
        Attr::None => vec![],
        Attr::Int(name, value) => vec![AttributeProto {
            name: name.into(),
            r#type: attribute_proto::AttributeType::Int as i32,
            i: value,
            ..Default::default()
        }],
        Attr::Tensor(shape, value) => vec![AttributeProto {
            name: "value".into(),
            r#type: attribute_proto::AttributeType::Tensor as i32,
            t: Some(TensorProto {
                dims: shape.to_vec(),
                data_type: tensor_proto::DataType::Int64 as i32,
                int64_data: vec![value],
                ..Default::default()
            }),
            ..Default::default()
        }],
    }
}

/// Build the canonical ONNX SumToShape body for a supported standard opset.
pub fn sum_to_shape_template(opset: i64) -> FunctionProto {
    let inputs = ["Gradient".to_string(), "TargetShape".to_string()];
    let mut names = inputs.to_vec();
    let node: Vec<NodeProto> = SUM
        .iter()
        .enumerate()
        .map(|(index, &(op, args, attr))| {
            let output = format!("value_{index}");
            let input = args.iter().map(|&slot| names[slot].clone()).collect();
            names.push(output.clone());
            NodeProto {
                op_type: op.into(),
                input,
                output: vec![output],
                attribute: attribute(attr),
                ..Default::default()
            }
        })
        .collect();
    FunctionProto {
        name: "SumToShape".into(),
        domain: "pkg.onnax".into(),
        input: inputs.to_vec(),
        output: node.last().expect("nonempty template").output.clone(),
        node,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: opset,
        }],
        ..Default::default()
    }
}

/// Verify that a declared local function has exactly the portable semantics
/// meant by the native SumToShape operator. Symbolic SSA names and comments
/// do not affect equivalence. Extra operators, attributes, or operands do.
pub fn is_sum_to_shape_function(function: &FunctionProto) -> bool {
    if function.domain != "pkg.onnax"
        || function.name != "SumToShape"
        || !function.overload.is_empty()
        || !function.attribute.is_empty()
        || !function.attribute_proto.is_empty()
        || function.node.len() != SUM.len()
        || function.input.len() != 2
        || function.output.len() != 1
        || !matches!(function.opset_import.as_slice(), [opset] if
            crate::normalize_domain(&opset.domain).is_empty() && (18..=29).contains(&opset.version))
    {
        return false;
    }
    let mut names = function
        .input
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let mut unique = names.iter().copied().collect::<HashSet<_>>();
    if unique.len() != 2 || unique.contains("") {
        return false;
    }
    for (node, &(op, args, attr)) in function.node.iter().zip(&SUM) {
        let [output] = node.output.as_slice() else {
            return false;
        };
        if node.op_type != op
            || !crate::normalize_domain(&node.domain).is_empty()
            || !node.overload.is_empty()
            || !node.device_configurations.is_empty()
            || output.is_empty()
            || !unique.insert(output.as_str())
            || !node
                .input
                .iter()
                .map(String::as_str)
                .eq(args.iter().map(|&i| names[i]))
            || !matches_attribute(&node.attribute, attr)
        {
            return false;
        }
        names.push(output);
    }
    Some(function.output[0].as_str()) == names.last().copied()
}

fn matches_attribute(actual: &[AttributeProto], expected: Attr) -> bool {
    if matches!(expected, Attr::None) {
        return actual.is_empty();
    }
    let [actual] = actual else {
        return false;
    };
    let mut normalized = actual.clone();
    normalized.doc_string.clear();
    if let Attr::Tensor(_, value) = expected
        && let Some(tensor) = &mut normalized.t
    {
        tensor.name.clear();
        tensor.doc_string.clear();
        tensor.metadata_props.clear();
        if tensor.int64_data.is_empty() && tensor.raw_data.as_slice() == value.to_le_bytes() {
            tensor.raw_data.clear();
            tensor.int64_data.push(value);
        }
    }
    attribute(expected).as_slice() == [normalized]
}

/// Plugin classifier tag for verified exporter dV with a causal bias.
pub const VERIFIED_DV_CAUSAL_BIAS: u8 = 2;
/// Plugin classifier tag for verified exporter dV without a causal bias.
pub const VERIFIED_DV_UNMASKED: u8 = 3;
/// Plugin classifier tag for an exporter Q or K centered softmax pullback.
pub const VERIFIED_CENTERED_PULLBACK: u8 = 4;

/// Exact arithmetic and shape contract embedded in a verified exported body.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExportedAttentionOptions {
    pub implicit_scale: bool,
    pub mask_rank: Option<u8>,
}

impl ExportedAttentionOptions {
    /// Decode a provider-local tag obtained through verified model-function reflection.
    pub fn from_plugin_tag(tag: u8) -> Option<Self> {
        let (implicit_scale, mask_rank) = match tag {
            VERIFIED_DV_CAUSAL_BIAS | VERIFIED_DV_UNMASKED | VERIFIED_CENTERED_PULLBACK => {
                (false, None)
            }
            5 => (true, None),
            6..=9 => (false, Some(tag - 5)),
            10..=13 => (true, Some(tag - 9)),
            _ => return None,
        };
        Some(Self {
            implicit_scale,
            mask_rank,
        })
    }

    fn plugin_tag(self, config: &crate::attention_vjp::AttentionVjp) -> u8 {
        match (self.implicit_scale, self.mask_rank) {
            (true, Some(rank)) => 9 + rank,
            (false, Some(rank)) => 5 + rank,
            (true, None) => 5,
            (false, None) if config.outputs != [2] => VERIFIED_CENTERED_PULLBACK,
            (false, None) if config.causal => VERIFIED_DV_CAUSAL_BIAS,
            (false, None) => VERIFIED_DV_UNMASKED,
        }
    }
}

/// Inspect serialized declarations from an optional plugin loader callback.
/// Large or unrecognized declarations stay on their ordinary ONNX path.
pub fn classify_verified_serialized_function(bytes: &[u8]) -> u8 {
    if bytes.len() > 16 * 1024 {
        return 0;
    }
    let Ok(function) = FunctionProto::decode(bytes) else {
        return 0;
    };
    if crate::gguf_functions::verifies_packed_mul_mat(&function) {
        return crate::gguf_functions::PACKED_MUL_MAT_TAG;
    }
    if crate::gguf_functions::verifies_packed_expert_mlp(&function) {
        return crate::gguf_functions::PACKED_EXPERT_MLP_TAG;
    }
    if crate::gguf_functions::verifies_packed_routed(&function) {
        return crate::gguf_functions::PACKED_ROUTED_TAG;
    }
    if is_sum_to_shape_function(&function) {
        return 1;
    }
    crate::onnax_attention_pullback::verified_attention_pullback(&function)
        .map_or(0, |(config, options)| options.plugin_tag(&config))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_similarly_named_functions_with_different_semantics() {
        let f = sum_to_shape_template(25);
        assert!(is_sum_to_shape_function(&f));
        let mut bad = f.clone();
        let reduction = bad
            .node
            .iter_mut()
            .find(|node| node.op_type == "ReduceSum")
            .expect("canonical body contains a reduction");
        reduction.attribute[0].i = 0;
        assert!(!is_sum_to_shape_function(&bad));

        let mut bad = f.clone();
        let gradient = bad.input[0].clone();
        let reduction = bad
            .node
            .iter_mut()
            .find(|node| node.op_type == "ReduceSum")
            .expect("canonical body contains a reduction");
        reduction.input[1] = gradient;
        assert!(!is_sum_to_shape_function(&bad));

        let mut bad = f.clone();
        let last_axis = bad
            .node
            .iter_mut()
            .flat_map(|node| &mut node.attribute)
            .filter_map(|attribute| attribute.t.as_mut())
            .find(|tensor| tensor.int64_data == [-1])
            .expect("canonical body contains a last-axis constant");
        last_axis.int64_data[0] = 0;
        assert!(!is_sum_to_shape_function(&bad));

        let mut bad = f;
        bad.node.push(NodeProto::default());
        assert!(!is_sum_to_shape_function(&bad));
    }
}
