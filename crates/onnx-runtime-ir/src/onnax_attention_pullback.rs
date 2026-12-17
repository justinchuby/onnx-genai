use std::collections::HashSet;

use crate::{
    attention_vjp::AttentionVjp,
    onnax::ExportedAttentionOptions,
    onnx::{AttributeProto, FunctionProto, TensorProto, attribute_proto, tensor_proto},
};

struct Matcher<'a> {
    nodes: std::slice::Iter<'a, crate::onnx::NodeProto>,
    names: HashSet<&'a str>,
    config: &'a AttentionVjp,
    options: ExportedAttentionOptions,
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
        self.node("Constant", &[], &[tensor_attribute(value)])
    }

    fn dim(&mut self, x: &str, axis: i64) -> Option<&'a str> {
        let shape = self.plain("Shape", &[x])?;
        let index = self.ints(&[axis])?;
        self.int("Gather", &[shape, index], "axis", 0)
    }

    fn reshape_heads(&mut self, x: &'a str, heads: i64) -> Option<&'a str> {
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

    fn reshape(&mut self, x: &str, shape: &str) -> Option<&'a str> {
        self.int("Reshape", &[x, shape], "allowzero", 1)
    }

    fn flatten_heads(&mut self, x: &str, q: &str, width: &str) -> Option<&'a str> {
        let batch = self.dim(q, 0)?;
        let heads = self.ints(&[self.config.query_heads as i64])?;
        let queries = self.dim(q, 2)?;
        let shape = self.int("Concat", &[batch, heads, queries, width], "axis", 0)?;
        self.reshape(x, shape)
    }

    fn restore(&mut self, x: &'a str, primal: &str) -> Option<&'a str> {
        if self.config.rank == 4 {
            return Some(x);
        }
        let x = self.transpose(x, &[0, 2, 1, 3])?;
        let shape = self.plain("Shape", &[primal])?;
        self.reshape(x, shape)
    }

    fn reduce_kv(&mut self, x: &str, primal: &str) -> Option<&'a str> {
        let axis = self.ints(&[2])?;
        let reduced = self.int("ReduceSum", &[x, axis], "keepdims", 0)?;
        self.restore(reduced, primal)
    }

    fn centered_softmax_product(&mut self, probability: &str, dp: &str) -> Option<&'a str> {
        let dp = self.int("Cast", &[dp], "to", 1)?;
        let probability_shape = self.plain("Shape", &[probability])?;
        let dp = self.plain("Expand", &[dp, probability_shape])?;
        let last = self.ints(&[-1])?;
        let pivot = self.node(
            "ArgMax",
            &[probability],
            &[integer("axis", -1), integer("keepdims", 1)],
        )?;
        let flat = self.ints(&[-1])?;
        let rows = self.plain("Size", &[pivot])?;
        let width = self.int("Shape", &[probability], "start", -1)?;
        let axis = self.ints(&[0])?;
        let width = self.plain("Squeeze", &[width, axis])?;
        let start = self.int_scalar(0)?;
        let step = self.int_scalar(1)?;
        let indices = self.plain("Range", &[start, rows, step])?;
        let row_start = self.plain("Mul", &[indices, width])?;
        let flat_pivot = self.reshape(pivot, flat)?;
        let flat_index = self.plain("Add", &[row_start, flat_pivot])?;
        let axis = self.ints(&[-1])?;
        let coordinates = self.plain("Unsqueeze", &[flat_index, axis])?;
        let shape = self.plain("Shape", &[flat_index])?;
        let zero = TensorProto {
            data_type: tensor_proto::DataType::Float as i32,
            dims: vec![1],
            float_data: vec![0.0],
            ..Default::default()
        };
        let zeros = self.node("ConstantOfShape", &[shape], &[tensor_attribute(zero)])?;
        let shape = self.plain("Shape", &[dp])?;
        let dp_flat = self.reshape(dp, flat)?;
        let pivot_value = self.int("Gather", &[dp_flat, flat_index], "axis", 0)?;
        let pivot_shape = self.plain("Shape", &[pivot])?;
        let pivot_value = self.reshape(pivot_value, pivot_shape)?;
        let differences = self.plain("Sub", &[dp, pivot_value])?;
        let differences = self.reshape(differences, flat)?;
        let differences = self.plain("ScatterND", &[differences, coordinates, zeros])?;
        let differences = self.reshape(differences, shape)?;
        let weighted = self.plain("Mul", &[probability, differences])?;
        let total = self.int("ReduceSum", &[weighted, last], "keepdims", 1)?;
        let centered = self.plain("Sub", &[differences, total])?;
        let deriv = self.plain("Mul", &[probability, centered])?;
        let deriv = self.reshape(deriv, flat)?;
        let others_flat = self.plain("ScatterND", &[deriv, coordinates, zeros])?;
        let others = self.reshape(others_flat, shape)?;
        let correction = self.int("ReduceSum", &[others, last], "keepdims", 1)?;
        let correction = self.plain("Neg", &[correction])?;
        let correction = self.reshape(correction, flat)?;
        let conserved = self.plain("ScatterND", &[others_flat, coordinates, correction])?;
        let conserved = self.reshape(conserved, shape)?;
        self.int("Cast", &[conserved], "to", 1)
    }

    fn mask_bias(&mut self, mask: &str, keys: &str, rank: u8) -> Option<&'a str> {
        let width = self.dim(mask, -1)?;
        let one = self.ints(&[1])?;
        let broadcast = self.plain("Equal", &[width, one])?;
        let zero = self.ints(&[0])?;
        let keys = self.dim(keys, 2)?;
        let pad = self.plain("Sub", &[keys, width])?;
        let pad = self.plain("Where", &[broadcast, zero, pad])?;
        let front = self.ints(&[0; 7][..2 * usize::from(rank) - 1])?;
        let pads = self.int("Concat", &[front, pad], "axis", 0)?;
        if self.config.mask == 1 {
            let fill = self.constant(TensorProto {
                data_type: tensor_proto::DataType::Bool as i32,
                int32_data: vec![0],
                ..Default::default()
            })?;
            let padded = self.plain("Pad", &[mask, pads, fill])?;
            let zero = self.float(0.0)?;
            let infinity = self.float(f32::NEG_INFINITY)?;
            self.plain("Where", &[padded, zero, infinity])
        } else {
            let infinity = self.float(f32::NEG_INFINITY)?;
            self.plain("Pad", &[mask, pads, infinity])
        }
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

    // Match the FP32 body emitted by onnax 2795b70, with no local window
    // or softcap and any requested Q/K/V cotangents.
    fn pullback(
        &mut self,
        q: &'a str,
        k: &'a str,
        v: &'a str,
        g: &'a str,
        mask: &'a str,
    ) -> Option<[Option<&'a str>; 3]> {
        let hq = self.config.query_heads as i64;
        let hk = self.config.key_heads as i64;
        let scale = f32::from_bits(self.config.scale_bits);
        if self.config.recompute {
            // The exported recompute node writes the nominal scale even
            // when the derivative independently derives scale from Q width.
            let mut attrs = vec![
                integer("is_causal", i64::from(self.config.causal)),
                AttributeProto {
                    name: "scale".into(),
                    r#type: attribute_proto::AttributeType::Float as i32,
                    f: Some(scale),
                    ..Default::default()
                },
            ];
            if self.config.rank == 3 {
                attrs.extend([integer("q_num_heads", hq), integer("kv_num_heads", hk)]);
            }
            let inputs = [q, k, v, mask];
            self.node(
                "Attention",
                &inputs[..3 + usize::from(self.options.mask_rank.is_some())],
                &attrs,
            )?;
        }
        let q4 = self.reshape_heads(q, hq)?;
        let k4 = self.reshape_heads(k, hk)?;
        let v4 = self.reshape_heads(v, hk)?;
        let q5 = self.group(q4)?;
        let k5 = self.lift_kv(k4)?;
        let v5 = self.lift_kv(v4)?;
        let scale = if self.options.implicit_scale {
            let width = self.dim(q4, 3)?;
            let width = self.int("Cast", &[width], "to", 1)?;
            let sqrt = self.plain("Sqrt", &[width])?;
            self.plain("Reciprocal", &[sqrt])?
        } else {
            self.float(scale)?
        };
        let root = self.plain("Sqrt", &[scale])?;
        let sq = self.plain("Mul", &[q5, root])?;
        let sk = self.plain("Mul", &[k5, root])?;
        let sk_t = self.transpose(sk, &[0, 1, 2, 4, 3])?;
        let raw = self.plain("MatMul", &[sq, sk_t])?;
        let keys = self.dim(k4, 2)?;
        let scores = self.flatten_heads(raw, q4, keys)?;
        let scores = if let Some(rank) = self.options.mask_rank {
            let bias = self.mask_bias(mask, k4, rank)?;
            self.plain("Add", &[scores, bias])?
        } else {
            scores
        };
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
        let p = self.int("Cast", &[probability], "to", 1)?;
        let p5 = self.group(p)?;
        let g4 = self.reshape_heads(g, hq)?;
        let g5 = self.group(g4)?;
        let mut result = [None; 3];
        if self.config.outputs.contains(&2) {
            let p_t = self.transpose(p5, &[0, 1, 2, 4, 3])?;
            let dv = self.plain("MatMul", &[p_t, g5])?;
            result[2] = Some(self.reduce_kv(dv, v)?);
        }
        let need_dq = self.config.outputs.contains(&0);
        let need_dk = self.config.outputs.contains(&1);
        if need_dq || need_dk {
            let v_t = self.transpose(v5, &[0, 1, 2, 4, 3])?;
            let dp = self.plain("MatMul", &[g5, v_t])?;
            let keys = self.dim(k4, 2)?;
            let dp = self.flatten_heads(dp, q4, keys)?;
            let ds = self.centered_softmax_product(probability, dp)?;
            let ds = self.group(ds)?;
            if need_dq {
                let dq = self.plain("MatMul", &[ds, sk])?;
                let dq = self.plain("Mul", &[dq, root])?;
                let width = self.dim(q4, 3)?;
                let dq = self.flatten_heads(dq, q4, width)?;
                result[0] = Some(self.restore(dq, q)?);
            }
            if need_dk {
                let ds_t = self.transpose(ds, &[0, 1, 2, 4, 3])?;
                let dk = self.plain("MatMul", &[ds_t, sq])?;
                let dk = self.plain("Mul", &[dk, root])?;
                result[1] = Some(self.reduce_kv(dk, k)?);
            }
        }
        Some(result)
    }
}

pub(crate) fn verified_attention_pullback(
    function: &FunctionProto,
) -> Option<(AttentionVjp, ExportedAttentionOptions)> {
    // The exporter registers this derivative for opsets 23 through 28.
    // Matching the full body excludes the new optional Attention ports and
    // attributes, and the Range operands are exact INT64 constants and sizes.
    let config = AttentionVjp::parse(&function.name)?;
    if function.domain != "pkg.onnax"
        || !function.overload.is_empty()
        || !function.attribute.is_empty()
        || !function.attribute_proto.is_empty()
        || function.output.len() != config.outputs.len()
        || !matches!(function.opset_import.as_slice(), [opset]
            if crate::normalize_domain(&opset.domain).is_empty() && (23..=28).contains(&opset.version))
    {
        return None;
    }

    let names = function
        .input
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    if names.len() != function.input.len() || names.contains("") {
        return None;
    }
    let (q, k, v, g, mask) = match (config.recompute, function.input.as_slice()) {
        (false, [q, k, v, _, g, mask]) | (true, [q, k, v, g, mask]) => (q, k, v, g, mask),
        _ => return None,
    };
    let nominal = ((config.head_width as f64).sqrt().recip() as f32).to_bits();
    let mask_ranks: &[Option<u8>] = if config.mask == 0 {
        &[None]
    } else {
        &[Some(1), Some(2), Some(3), Some(4)]
    };
    for &mask_rank in mask_ranks {
        for implicit_scale in [false, true] {
            if implicit_scale && config.scale_bits != nominal {
                continue;
            }
            let options = ExportedAttentionOptions {
                implicit_scale,
                mask_rank,
            };
            let mut matcher = Matcher {
                nodes: function.node.iter(),
                names: names.clone(),
                config: &config,
                options,
            };
            let matched = matcher.pullback(q, k, v, g, mask).is_some_and(|outputs| {
                outputs
                    .into_iter()
                    .flatten()
                    .eq(function.output.iter().map(String::as_str))
            }) && matcher.nodes.next().is_none();
            if matched {
                return Some((config, options));
            }
        }
    }
    None
}

fn tensor_attribute(value: TensorProto) -> AttributeProto {
    AttributeProto {
        name: "value".into(),
        r#type: attribute_proto::AttributeType::Tensor as i32,
        t: Some(value),
        ..Default::default()
    }
}

fn integer(name: &str, value: i64) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        r#type: attribute_proto::AttributeType::Int as i32,
        i: Some(value),
        ..Default::default()
    }
}

fn equivalent_attribute(expected: &AttributeProto, actual: &AttributeProto) -> bool {
    let mut normalized = actual.clone();
    normalized.doc_string.clear();
    crate::onnx::normalize_legacy_scalar_defaults(&mut normalized);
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
        if expected.data_type == tensor_proto::DataType::Bool as i32
            && expected.int32_data == [0]
            && tensor.int32_data.is_empty()
            && tensor.raw_data == [0]
        {
            tensor.raw_data.clear();
            tensor.int32_data.push(0);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equivalent_attribute_accepts_legacy_omitted_zero_scalars() {
        let legacy_zero_int = AttributeProto {
            name: "is_causal".into(),
            r#type: attribute_proto::AttributeType::Int as i32,
            i: None,
            ..Default::default()
        };
        assert!(equivalent_attribute(
            &integer("is_causal", 0),
            &legacy_zero_int
        ));
        assert!(!equivalent_attribute(
            &integer("is_causal", 1),
            &legacy_zero_int
        ));

        let legacy_zero_float = AttributeProto {
            name: "scale".into(),
            r#type: attribute_proto::AttributeType::Float as i32,
            f: None,
            ..Default::default()
        };
        let canonical_zero_float = AttributeProto {
            name: "scale".into(),
            r#type: attribute_proto::AttributeType::Float as i32,
            f: Some(0.0),
            ..Default::default()
        };
        assert!(equivalent_attribute(
            &canonical_zero_float,
            &legacy_zero_float
        ));

        let legacy_empty_string = AttributeProto {
            name: "mode".into(),
            r#type: attribute_proto::AttributeType::String as i32,
            s: None,
            ..Default::default()
        };
        let canonical_empty_string = AttributeProto {
            name: "mode".into(),
            r#type: attribute_proto::AttributeType::String as i32,
            s: Some(Vec::new()),
            ..Default::default()
        };
        assert!(equivalent_attribute(
            &canonical_empty_string,
            &legacy_empty_string
        ));

        let ref_attr = AttributeProto {
            name: "is_causal".into(),
            ref_attr_name: "is_causal".into(),
            r#type: attribute_proto::AttributeType::Int as i32,
            i: None,
            ..Default::default()
        };
        assert!(!equivalent_attribute(&integer("is_causal", 0), &ref_attr));
    }
}
