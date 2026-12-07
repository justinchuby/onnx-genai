use std::collections::HashSet;

use crate::{
    attention_vjp::AttentionVjp,
    onnx::{AttributeProto, FunctionProto, TensorProto, attribute_proto, tensor_proto},
};

struct Matcher<'a> {
    nodes: std::slice::Iter<'a, crate::onnx::NodeProto>,
    names: HashSet<&'a str>,
    config: AttentionVjp,
}

impl<'a> Matcher<'a> {
    fn node(
        &mut self,
        op: &str,
        inputs: &[&str],
        attributes: &[AttributeProto],
    ) -> Option<&'a str> {
        let node = self.nodes.next()?;
        let [output] = node.output.as_slice() else {
            return None;
        };
        (node.op_type == op
            && crate::normalize_domain(&node.domain).is_empty()
            && node.overload.is_empty()
            && node.device_configurations.is_empty()
            && !output.is_empty()
            && self.names.insert(output)
            && node
                .input
                .iter()
                .map(String::as_str)
                .eq(inputs.iter().copied())
            && node.attribute.len() == attributes.len()
            && attributes.iter().all(|expected| {
                node.attribute
                    .iter()
                    .any(|actual| equivalent_attribute(expected, actual))
            }))
        .then_some(output)
    }

    fn plain(&mut self, op: &str, inputs: &[&str]) -> Option<&'a str> {
        self.node(op, inputs, &[])
    }

    fn int(&mut self, op: &str, inputs: &[&str], name: &str, value: i64) -> Option<&'a str> {
        self.node(op, inputs, &[integer(name, value)])
    }

    fn transpose(&mut self, x: &str, perm: &[i64]) -> Option<&'a str> {
        self.node(
            "Transpose",
            &[x],
            &[AttributeProto {
                name: "perm".into(),
                r#type: attribute_proto::AttributeType::Ints as i32,
                ints: perm.to_vec(),
                ..Default::default()
            }],
        )
    }

    fn ints(&mut self, values: &[i64]) -> Option<&'a str> {
        self.constant(TensorProto {
            data_type: tensor_proto::DataType::Int64 as i32,
            dims: vec![values.len() as i64],
            int64_data: values.to_vec(),
            ..Default::default()
        })
    }

    fn int_scalar(&mut self, value: i64) -> Option<&'a str> {
        self.constant(TensorProto {
            data_type: tensor_proto::DataType::Int64 as i32,
            int64_data: vec![value],
            ..Default::default()
        })
    }

    fn float(&mut self, value: f32) -> Option<&'a str> {
        self.constant(TensorProto {
            data_type: tensor_proto::DataType::Float as i32,
            float_data: vec![value],
            ..Default::default()
        })
    }

    fn constant(&mut self, value: TensorProto) -> Option<&'a str> {
        self.node(
            "Constant",
            &[],
            &[AttributeProto {
                name: "value".into(),
                r#type: attribute_proto::AttributeType::Tensor as i32,
                t: Some(value),
                ..Default::default()
            }],
        )
    }

    fn dim(&mut self, x: &str, axis: i64) -> Option<&'a str> {
        let shape = self.plain("Shape", &[x])?;
        let index = self.ints(&[axis])?;
        self.int("Gather", &[shape, index], "axis", 0)
    }

    fn to_heads(&mut self, x: &'a str, heads: i64) -> Option<&'a str> {
        if self.config.rank == 4 {
            return Some(x);
        }
        let shape = self.ints(&[0, 0, heads, -1])?;
        let value = self.plain("Reshape", &[x, shape])?;
        self.transpose(value, &[0, 2, 1, 3])
    }

    fn group(&mut self, x: &str) -> Option<&'a str> {
        let batch = self.dim(x, 0)?;
        let heads = self.ints(&[
            self.config.key_heads as i64,
            (self.config.query_heads / self.config.key_heads) as i64,
        ])?;
        let tokens = self.dim(x, 2)?;
        let width = self.dim(x, 3)?;
        let shape = self.int("Concat", &[batch, heads, tokens, width], "axis", 0)?;
        self.int("Reshape", &[x, shape], "allowzero", 1)
    }

    fn lift_kv(&mut self, x: &str) -> Option<&'a str> {
        let axis = self.ints(&[2])?;
        self.plain("Unsqueeze", &[x, axis])
    }

    fn positions(&mut self, value: &str) -> Option<&'a str> {
        let tokens = self.dim(value, 2)?;
        let axis = self.ints(&[0])?;
        let stop = self.plain("Squeeze", &[tokens, axis])?;
        let start = self.int_scalar(0)?;
        let step = self.int_scalar(1)?;
        let positions = self.plain("Range", &[start, stop, step])?;
        let axis = self.ints(&[1])?;
        self.plain("Unsqueeze", &[positions, axis])
    }

    // Match the body emitted by onnax 2795b70 with explicit FP32 scale,
    // no external mask or window, and only the V cotangent requested.
    fn pullback(&mut self, q: &'a str, k: &'a str, v: &'a str, g: &'a str) -> Option<&'a str> {
        let hq = self.config.query_heads as i64;
        let hk = self.config.key_heads as i64;
        let scale = f32::from_bits(self.config.scale_bits);
        if self.config.recompute {
            let mut attrs = vec![
                integer("is_causal", i64::from(self.config.causal)),
                AttributeProto {
                    name: "scale".into(),
                    r#type: attribute_proto::AttributeType::Float as i32,
                    f: scale,
                    ..Default::default()
                },
            ];
            if self.config.rank == 3 {
                attrs.extend([integer("q_num_heads", hq), integer("kv_num_heads", hk)]);
            }
            self.node("Attention", &[q, k, v], &attrs)?;
        }
        let q4 = self.to_heads(q, hq)?;
        let k4 = self.to_heads(k, hk)?;
        let v4 = self.to_heads(v, hk)?;
        let q5 = self.group(q4)?;
        let k5 = self.lift_kv(k4)?;
        self.lift_kv(v4)?;
        let scale = self.float(scale)?;
        let root = self.plain("Sqrt", &[scale])?;
        let sq = self.plain("Mul", &[q5, root])?;
        let sk = self.plain("Mul", &[k5, root])?;
        let sk = self.transpose(sk, &[0, 1, 2, 4, 3])?;
        let raw = self.plain("MatMul", &[sq, sk])?;
        let keys = self.dim(k4, 2)?;
        let batch = self.dim(q4, 0)?;
        let heads = self.ints(&[hq])?;
        let queries = self.dim(q4, 2)?;
        let shape = self.int("Concat", &[batch, heads, queries, keys], "axis", 0)?;
        let scores = self.int("Reshape", &[raw, shape], "allowzero", 1)?;
        let scores = if self.config.causal {
            let q = self.positions(q4)?;
            let k = self.positions(k4)?;
            let k = self.transpose(k, &[1, 0])?;
            let allowed = self.plain("LessOrEqual", &[k, q])?;
            let zero = self.float(0.0)?;
            let infinity = self.float(f32::NEG_INFINITY)?;
            let bias = self.plain("Where", &[allowed, zero, infinity])?;
            self.plain("Add", &[scores, bias])?
        } else {
            scores
        };
        let scores = self.int("Cast", &[scores], "to", 1)?;
        let axis = self.ints(&[-1])?;
        let maximum = self.int("ReduceMax", &[scores, axis], "keepdims", 1)?;
        let inf = self.float(f32::NEG_INFINITY)?;
        let empty = self.plain("Equal", &[maximum, inf])?;
        let zero = self.float(0.0)?;
        let safe = self.plain("Where", &[empty, zero, scores])?;
        let probability = self.int("Softmax", &[safe], "axis", -1)?;
        let zero = self.float(0.0)?;
        let probability = self.plain("Where", &[empty, zero, probability])?;
        let probability = self.int("Cast", &[probability], "to", 1)?;
        let probability = self.group(probability)?;
        let g4 = self.to_heads(g, hq)?;
        let g5 = self.group(g4)?;
        let probability = self.transpose(probability, &[0, 1, 2, 4, 3])?;
        let dv = self.plain("MatMul", &[probability, g5])?;
        let axis = self.ints(&[2])?;
        let dv = self.int("ReduceSum", &[dv, axis], "keepdims", 0)?;
        if self.config.rank == 3 {
            let dv = self.transpose(dv, &[0, 2, 1, 3])?;
            let shape = self.plain("Shape", &[v])?;
            return self.int("Reshape", &[dv, shape], "allowzero", 1);
        }
        Some(dv)
    }
}

pub(crate) fn verified_explicit_dv(function: &FunctionProto) -> bool {
    let Some(config) = AttentionVjp::parse(&function.name) else {
        return false;
    };
    if function.domain != "pkg.onnax"
        || !function.overload.is_empty()
        || !function.attribute.is_empty()
        || !function.attribute_proto.is_empty()
        || config.mask != 0
        || config.outputs != [2]
        || function.output.len() != 1
        || !matches!(function.opset_import.as_slice(), [opset]
            if crate::normalize_domain(&opset.domain).is_empty() && opset.version == 25)
    {
        return false;
    }

    let names = function
        .input
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    if names.len() != function.input.len() || names.contains("") {
        return false;
    }
    let (q, k, v, g) = match (config.recompute, function.input.as_slice()) {
        (false, [q, k, v, _, g, _mask]) | (true, [q, k, v, g, _mask]) => (q, k, v, g),
        _ => return false,
    };
    let mut matcher = Matcher {
        nodes: function.node.iter(),
        names,
        config,
    };
    matcher.pullback(q, k, v, g) == Some(function.output[0].as_str())
        && matcher.nodes.next().is_none()
}

fn integer(name: &str, value: i64) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        r#type: attribute_proto::AttributeType::Int as i32,
        i: value,
        ..Default::default()
    }
}

fn equivalent_attribute(expected: &AttributeProto, actual: &AttributeProto) -> bool {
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
    normalized == *expected
}
