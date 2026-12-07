use std::collections::HashSet;

use crate::{
    attention_vjp::AttentionVjp,
    onnx::{AttributeProto, FunctionProto, TensorProto, attribute_proto, tensor_proto},
};

#[derive(Clone, Copy)]
enum DvAttr {
    None,
    Int(&'static str, i64),
    Ints(&'static str, &'static [i64]),
    IntTensor(&'static [i64]),
    GroupedHeads,
    QueryHeads,
    Float(u32),
    Scale,
}

// onnax 2795b70, explicit-scale FP32 dV-only rank-four pullback,
// saved-output variant without masks or causality. Inputs 0..5 are the
// six formals; each subsequent slot is the output of the previous steps.
// Only the query/KV head counts and scale vary in this verified template.
const DV: [(&str, &[usize], DvAttr); 73] = [
    ("Shape", &[0], DvAttr::None),
    ("Constant", &[], DvAttr::IntTensor(&[0])),
    ("Gather", &[6, 7], DvAttr::Int("axis", 0)),
    ("Constant", &[], DvAttr::GroupedHeads),
    ("Shape", &[0], DvAttr::None),
    ("Constant", &[], DvAttr::IntTensor(&[2])),
    ("Gather", &[10, 11], DvAttr::Int("axis", 0)),
    ("Shape", &[0], DvAttr::None),
    ("Constant", &[], DvAttr::IntTensor(&[3])),
    ("Gather", &[13, 14], DvAttr::Int("axis", 0)),
    ("Concat", &[8, 9, 12, 15], DvAttr::Int("axis", 0)),
    ("Reshape", &[0, 16], DvAttr::Int("allowzero", 1)),
    ("Constant", &[], DvAttr::IntTensor(&[2])),
    ("Unsqueeze", &[1, 18], DvAttr::None),
    ("Constant", &[], DvAttr::IntTensor(&[2])),
    ("Unsqueeze", &[2, 20], DvAttr::None),
    ("Constant", &[], DvAttr::Scale),
    ("Sqrt", &[22], DvAttr::None),
    ("Mul", &[17, 23], DvAttr::None),
    ("Mul", &[19, 23], DvAttr::None),
    ("Transpose", &[25], DvAttr::Ints("perm", &[0, 1, 2, 4, 3])),
    ("MatMul", &[24, 26], DvAttr::None),
    ("Shape", &[1], DvAttr::None),
    ("Constant", &[], DvAttr::IntTensor(&[2])),
    ("Gather", &[28, 29], DvAttr::Int("axis", 0)),
    ("Shape", &[0], DvAttr::None),
    ("Constant", &[], DvAttr::IntTensor(&[0])),
    ("Gather", &[31, 32], DvAttr::Int("axis", 0)),
    ("Constant", &[], DvAttr::QueryHeads),
    ("Shape", &[0], DvAttr::None),
    ("Constant", &[], DvAttr::IntTensor(&[2])),
    ("Gather", &[35, 36], DvAttr::Int("axis", 0)),
    ("Concat", &[33, 34, 37, 30], DvAttr::Int("axis", 0)),
    ("Reshape", &[27, 38], DvAttr::Int("allowzero", 1)),
    ("Cast", &[39], DvAttr::Int("to", 1)),
    ("Constant", &[], DvAttr::IntTensor(&[-1])),
    ("ReduceMax", &[40, 41], DvAttr::Int("keepdims", 1)),
    ("Constant", &[], DvAttr::Float(0xff800000)),
    ("Equal", &[42, 43], DvAttr::None),
    ("Constant", &[], DvAttr::Float(0x00000000)),
    ("Where", &[44, 45, 40], DvAttr::None),
    ("Softmax", &[46], DvAttr::Int("axis", -1)),
    ("Constant", &[], DvAttr::Float(0x00000000)),
    ("Where", &[44, 48, 47], DvAttr::None),
    ("Cast", &[49], DvAttr::Int("to", 1)),
    ("Shape", &[50], DvAttr::None),
    ("Constant", &[], DvAttr::IntTensor(&[0])),
    ("Gather", &[51, 52], DvAttr::Int("axis", 0)),
    ("Constant", &[], DvAttr::GroupedHeads),
    ("Shape", &[50], DvAttr::None),
    ("Constant", &[], DvAttr::IntTensor(&[2])),
    ("Gather", &[55, 56], DvAttr::Int("axis", 0)),
    ("Shape", &[50], DvAttr::None),
    ("Constant", &[], DvAttr::IntTensor(&[3])),
    ("Gather", &[58, 59], DvAttr::Int("axis", 0)),
    ("Concat", &[53, 54, 57, 60], DvAttr::Int("axis", 0)),
    ("Reshape", &[50, 61], DvAttr::Int("allowzero", 1)),
    ("Shape", &[4], DvAttr::None),
    ("Constant", &[], DvAttr::IntTensor(&[0])),
    ("Gather", &[63, 64], DvAttr::Int("axis", 0)),
    ("Constant", &[], DvAttr::GroupedHeads),
    ("Shape", &[4], DvAttr::None),
    ("Constant", &[], DvAttr::IntTensor(&[2])),
    ("Gather", &[67, 68], DvAttr::Int("axis", 0)),
    ("Shape", &[4], DvAttr::None),
    ("Constant", &[], DvAttr::IntTensor(&[3])),
    ("Gather", &[70, 71], DvAttr::Int("axis", 0)),
    ("Concat", &[65, 66, 69, 72], DvAttr::Int("axis", 0)),
    ("Reshape", &[4, 73], DvAttr::Int("allowzero", 1)),
    ("Transpose", &[62], DvAttr::Ints("perm", &[0, 1, 2, 4, 3])),
    ("MatMul", &[75, 74], DvAttr::None),
    ("Constant", &[], DvAttr::IntTensor(&[2])),
    ("ReduceSum", &[76, 77], DvAttr::Int("keepdims", 0)),
];

pub(crate) fn verified_explicit_dv(function: &FunctionProto) -> bool {
    let Some(config) = AttentionVjp::parse(&function.name) else {
        return false;
    };
    if function.domain != "pkg.onnax"
        || !function.overload.is_empty()
        || !function.attribute.is_empty()
        || !function.attribute_proto.is_empty()
        || function.node.len() != DV.len()
        || function.input.len() != 6
        || function.output.len() != 1
        || config.rank != 4
        || config.recompute
        || config.causal
        || config.mask != 0
        || config.outputs != [2]
        || !matches!(function.opset_import.as_slice(), [opset]
            if crate::normalize_domain(&opset.domain).is_empty() && opset.version == 25)
    {
        return false;
    }
    let mut names = function
        .input
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let mut unique = names.iter().copied().collect::<HashSet<_>>();
    if unique.len() != 6 || unique.contains("") {
        return false;
    }

    for (node, &(op, inputs, attribute)) in function.node.iter().zip(&DV) {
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
                .eq(inputs.iter().map(|&slot| names[slot]))
            || !matches_attributes(attribute, &node.attribute, &config)
        {
            return false;
        }
        names.push(output);
    }
    Some(function.output[0].as_str()) == names.last().copied()
}

fn matches_attributes(expected: DvAttr, actual: &[AttributeProto], config: &AttentionVjp) -> bool {
    let int_tensor = |values: &[i64]| TensorProto {
        data_type: tensor_proto::DataType::Int64 as i32,
        dims: vec![values.len() as i64],
        int64_data: values.to_vec(),
        ..Default::default()
    };
    let float = |bits| TensorProto {
        data_type: tensor_proto::DataType::Float as i32,
        float_data: vec![f32::from_bits(bits)],
        ..Default::default()
    };
    let tensor = |value| AttributeProto {
        name: "value".into(),
        r#type: attribute_proto::AttributeType::Tensor as i32,
        t: Some(value),
        ..Default::default()
    };
    let expected = match expected {
        DvAttr::None => return actual.is_empty(),
        DvAttr::Int(name, value) => AttributeProto {
            name: name.into(),
            r#type: attribute_proto::AttributeType::Int as i32,
            i: value,
            ..Default::default()
        },
        DvAttr::Ints(name, values) => AttributeProto {
            name: name.into(),
            r#type: attribute_proto::AttributeType::Ints as i32,
            ints: values.to_vec(),
            ..Default::default()
        },
        DvAttr::IntTensor(values) => tensor(int_tensor(values)),
        DvAttr::GroupedHeads => tensor(int_tensor(&[
            config.key_heads as i64,
            (config.query_heads / config.key_heads) as i64,
        ])),
        DvAttr::QueryHeads => tensor(int_tensor(&[config.query_heads as i64])),
        DvAttr::Float(bits) => tensor(float(bits)),
        DvAttr::Scale => tensor(float(config.scale_bits)),
    };
    let [actual] = actual else {
        return false;
    };
    let mut normalized = actual.clone();
    normalized.doc_string.clear();
    if let Some((tensor, expected)) = normalized.t.as_mut().zip(expected.t.as_ref()) {
        tensor.name.clear();
        tensor.doc_string.clear();
        tensor.metadata_props.clear();
        if tensor.int64_data.is_empty()
            && !expected.int64_data.is_empty()
            && tensor
                .raw_data
                .iter()
                .copied()
                .eq(expected.int64_data.iter().flat_map(|v| v.to_le_bytes()))
        {
            tensor.raw_data.clear();
            tensor.int64_data.clone_from(&expected.int64_data);
        }
        if !expected.float_data.is_empty() {
            let [value] = expected.float_data.as_slice() else {
                return false;
            };
            if tensor.float_data.is_empty() && tensor.raw_data == value.to_le_bytes() {
                tensor.raw_data.clear();
                tensor.float_data.push(*value);
            }
            if !tensor
                .float_data
                .iter()
                .map(|v| v.to_bits())
                .eq([value.to_bits()])
            {
                return false;
            }
        }
    }
    normalized == expected
}
