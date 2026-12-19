use super::{DataType, Graph, Node, Result, error};
use ane::{DataType::Float16, Graph as Builder, Tensor};
use nxrt_ir::{ValueId, WeightRef, as_static_shape};
use std::collections::HashMap;

pub(super) struct Plan {
    pub graph: Builder,
    pub inputs: HashMap<Tensor, usize>,
    pub outputs: Vec<Tensor>,
}

fn shape(g: &Graph, id: ValueId) -> Result<Vec<usize>> {
    let v = g.value(id);
    let dims = v.tensor_shape().and_then(|s| as_static_shape(s)).ok_or_else(|| error(format!(
        "value {id:?} requires a static nonempty shape, got {:?}; run shape inference before ANE admission", v.tensor_shape()
    )))?;
    let valid_shape = (1..=4).contains(&dims.len())
        && dims.iter().all(|&d| d > 0 && d <= i32::MAX as usize)
        && dims
            .iter()
            .try_fold(2usize, |n, d| n.checked_mul(*d))
            .is_some_and(|bytes| bytes <= isize::MAX as usize);
    if v.tensor_dtype() != Some(DataType::Float16) || !valid_shape {
        return Err(error(format!(
            "value {id:?} requires static nonempty FP16 rank 1..4, got {:?} {:?}",
            v.tensor_dtype(),
            v.tensor_shape()
        )));
    }
    Ok(dims)
}

pub(super) fn source(b: &Builder, dims: &[usize], bytes: Option<&[u8]>) -> Result<Tensor> {
    let build = |e| error(format!("creating FP16 tensor {dims:?}: {e}"));
    fn make<const N: usize>(
        b: &Builder,
        dims: [usize; N],
        bytes: Option<&[u8]>,
    ) -> std::result::Result<Tensor, ane::GraphError> {
        match bytes {
            Some(data) => b.constant_with_bytes(data, dims, Float16),
            None => b.placeholder(dims, Float16),
        }
    }
    match *dims {
        [a] => make(b, [a], bytes),
        [a, c] => make(b, [a, c], bytes),
        [a, c, d] => make(b, [a, c, d], bytes),
        [a, c, d, e] => make(b, [a, c, d, e], bytes),
        _ => return Err(error(format!("unsupported shape {dims:?}; use rank 1..4"))),
    }
    .map_err(build)
}

// Capability checks run the same shape and operator checks, without copying weights.
pub(super) fn plan(g: &Graph, materialize: bool) -> Result<Plan> {
    if g.outputs().is_empty() {
        return Err(error("provide at least one FP16 graph output"));
    };
    let b = Builder::new();
    let mut tensors = HashMap::new();
    let boundary: HashMap<_, _> = g
        .inputs()
        .iter()
        .copied()
        .enumerate()
        .map(|(slot, id)| (id, slot))
        .collect();
    let mut inputs = HashMap::new();
    for id in g
        .topological_order()
        .map_err(|e| error(format!("invalid graph order: {e}")))?
    {
        let node = g.node(id);
        let &[Some(out)] = node.outputs() else {
            return Err(error(format!("node {id:?} requires one output")));
        };
        let mut args = Vec::new();
        if node.op_type == "Conv"
            && node
                .inputs()
                .iter()
                .skip(1)
                .any(|v| !v.is_some_and(|id| g.is_constant_initializer(id)))
        {
            return Err(error(format!(
                "Conv at {id:?} requires immutable weights and bias"
            )));
        }
        for slot in node.inputs() {
            let Some(value) = *slot else {
                return Err(error(format!("missing operand of {id:?}")));
            };
            let tensor = if let Some(&t) = tensors.get(&value) {
                t
            } else {
                let dims = shape(g, value)?;
                let t = if g.is_constant_initializer(value) {
                    let Some(WeightRef::Inline(w)) = g.initializer(value) else {
                        return Err(error(format!(
                            "resolve initializer {value:?} to inline FP16 bytes before ANE compilation"
                        )));
                    };
                    if w.dtype != DataType::Float16
                        || w.dims != dims
                        || w.checked_expected_bytes() != Some(w.data.len())
                    {
                        return Err(error(format!(
                            "invalid initializer {value:?}; expected FP16 {dims:?}"
                        )));
                    }
                    source(&b, &dims, materialize.then_some(&w.data[..]))?
                } else {
                    let &i = boundary
                        .get(&value)
                        .ok_or_else(|| error(format!("unbound input {value:?} at {id:?}")))?;
                    let t = source(&b, &dims, None)?;
                    inputs.insert(t, i);
                    t
                };
                tensors.insert(value, t);
                t
            };
            args.push(tensor);
        }
        let version = g.effective_opset(node).unwrap_or(0);
        let result = op(&b, node, version, &args, materialize).map_err(|e| {
            error(format!(
                "node {id:?} {}::{} opset {version}: {e}",
                node.domain(),
                node.op_type
            ))
        })?;
        let expected = shape(g, out)?;
        if result.shape() != expected {
            return Err(error(format!(
                "node {id:?} inferred {:?}, graph declares {expected:?}; check shape inference",
                result.shape()
            )));
        }
        tensors.insert(out, result);
    }
    if inputs.is_empty() {
        return Err(error(
            "provide a graph with a runtime input and a computed output",
        ));
    }
    let outputs = g
        .outputs()
        .iter()
        .map(|target| {
            if g.value(*target).producer().is_none() {
                return Err(error("ANE requires computed outputs"));
            }
            tensors
                .get(target)
                .copied()
                .ok_or_else(|| error("graph output has no ANE binding"))
        })
        .collect::<Result<_>>()?;
    Ok(Plan {
        graph: b,
        inputs,
        outputs,
    })
}

fn convolution(
    b: &Builder,
    n: &Node,
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    materialize: bool,
) -> Result<Tensor> {
    let invalid = || {
        error(
            "Conv requires NCHW, OIHW, explicit spatial padding, positive strides, dilations and group, and optional channel bias",
        )
    };
    let input: [usize; 4] = x.shape().try_into().map_err(|_| invalid())?;
    let weight: [usize; 4] = w.shape().try_into().map_err(|_| invalid())?;
    if bias.is_some_and(|v| v.shape() != [weight[0]]) {
        return Err(invalid());
    }
    let mut d = ane::Convolution2dDescriptor::default();
    let extent = |v: i64| {
        i32::try_from(v)
            .ok()
            .filter(|&v| v >= 0)
            .map(|v| v as usize)
            .ok_or_else(invalid)
    };
    for (key, a) in &n.attributes {
        match (key.as_str(), a.as_ints()) {
            ("kernel_shape", Some([h, l])) if [extent(*h)?, extent(*l)?] == weight[2..] => {}
            ("strides", Some([h, l])) => d.strides = [extent(*h)?, extent(*l)?],
            ("dilations", Some([h, l])) => d.dilations = [extent(*h)?, extent(*l)?],
            ("pads", Some([t, l, u, r])) => {
                d.padding = [extent(*t)?, extent(*u)?, extent(*l)?, extent(*r)?]
            }
            ("group", _) => d.groups = extent(a.as_int().ok_or_else(invalid)?)?,
            ("auto_pad", _) if a.as_str() == Some("NOTSET") => {}
            _ => return Err(invalid()),
        }
    }
    let out = d.output_shape(input, weight).map_err(error)?;
    if materialize {
        b.convolution_2d(x, w, bias, &d)
    } else {
        b.placeholder(out, Float16)
    }
    .map_err(error)
}

pub(super) fn op(
    b: &Builder,
    n: &Node,
    version: u64,
    args: &[Tensor],
    materialize: bool,
) -> Result<Tensor> {
    let unsupported = || {
        error(format!(
            "unsupported FP16 signature or attributes {:?}; use standard ONNX static operators",
            n.attributes.keys()
        ))
    };
    if !n.domain().is_empty() || !(13..=25).contains(&version) {
        return Err(unsupported());
    }
    let only = |names: &[&str]| n.attributes.keys().all(|s| names.contains(&s.as_str()));
    let axis = || {
        n.attr("axis")
            .map_or(Ok(-1), |a| a.as_int().ok_or_else(unsupported))
    };
    match (n.op_type.as_str(), args) {
        ("Conv", [x, w, rest @ ..]) if rest.len() <= 1 => {
            return convolution(b, n, x, w, rest.first(), materialize);
        }
        ("AveragePool" | "MaxPool", [x]) if x.shape().len() == 4 => {
            let spec = nxrt_ir::pooling::Window2d::parse(n).map_err(error)?;
            if spec.pads != [0; 4] {
                return Err(unsupported());
            }
            let d = ane::Pooling2dDescriptor::new(
                spec.kernel.map(|v| v as usize),
                spec.strides.map(|v| v as usize),
            );
            if spec.max {
                b.max_pooling_2d(x, &d)
            } else {
                b.avg_pooling_2d(x, &d)
            }
        }
        ("Concat", [x, ..]) if only(&["axis"]) && n.attr("axis").is_some() => {
            let axis =
                nxrt_ir::try_resolve_axis(axis()?, x.shape().len()).ok_or_else(unsupported)?;
            b.concat(&args.iter().collect::<Vec<_>>(), axis, false)
        }
        ("Sub", [x, y]) if only(&[]) => b.subtraction(x, y),
        ("Div", [x, y]) if only(&[]) => b.division(x, y),
        ("Pow", [x, y]) if only(&[]) => b.power(x, y),
        ("Max", [x, y]) if only(&[]) => b.maximum(x, y),
        ("Sigmoid", [x]) if only(&[]) => b.sigmoid(x),
        ("Abs", [x]) if only(&[]) => b.absolute(x),
        ("Log", [x]) if only(&[]) => b.logarithm(x, 0.),
        ("Sqrt", [x]) if only(&[]) => b.square_root(x),

        ("MatMul", [x, y]) if only(&[]) => b.matrix_multiplication(x, y, false, false),
        ("Add", [x, y]) if only(&[]) => b.addition(x, y),
        ("Mul", [x, y]) if only(&[]) => b.multiplication(x, y),
        ("Relu", [x]) if only(&[]) => b.relu(x),
        ("Softmax", [x]) if only(&["axis"]) => b.soft_max(x, axis()?),
        ("Transpose", [x]) if only(&["perm"]) => {
            let perm = match n.attr("perm") {
                None => (0..x.shape().len()).rev().collect::<Vec<_>>(),
                Some(a) => a
                    .as_ints()
                    .ok_or_else(unsupported)?
                    .iter()
                    .map(|&i| usize::try_from(i).map_err(|_| unsupported()))
                    .collect::<Result<_>>()?,
            };
            b.transpose(x, perm)
        }
        ("LayerNormalization", [x, scale, rest @ ..])
            if version >= 17 && rest.len() <= 1 && only(&["axis", "epsilon"]) =>
        {
            let a = axis()?;
            if !(a == -1 || a == x.shape().len() as i64 - 1)
                || scale.shape() != &x.shape()[x.shape().len() - 1..]
                || rest.first().is_some_and(|v| v.shape() != scale.shape())
            {
                return Err(unsupported());
            }
            let eps = n
                .attr("epsilon")
                .map_or(Ok(1e-5), |a| a.as_float().ok_or_else(unsupported))?;
            if !eps.is_finite() || eps <= 0. || eps > 65504. {
                return Err(unsupported());
            }
            b.layer_norm(x, &[-1], None, None, eps)
                .and_then(|v| b.multiplication(&v, scale))
                .and_then(|v| match rest.first() {
                    Some(bias) => b.addition(&v, bias),
                    None => Ok(v),
                })
        }
        _ => return Err(unsupported()),
    }
    .map_err(error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId, TensorData, static_shape};
    fn graph() -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 18);
        let x = g.create_value(DataType::Float16, static_shape([2, 32]));
        let w = g.create_value(DataType::Float16, static_shape([32, 64]));
        let y = g.create_value(DataType::Float16, static_shape([2, 64]));
        g.add_input(x);
        g.set_initializer(
            w,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![32, 64], vec![0; 4096]).into(),
            ),
        );
        g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(w)],
            vec![y],
        ));
        g.add_output(y);
        g
    }
    fn reject(g: &Graph, reason: &str) {
        for materialize in [false, true] {
            let err = plan(g, materialize)
                .err()
                .expect("must decline")
                .to_string();
            assert!(err.contains(reason), "{err}");
        }
    }
    #[test]
    fn weights_are_embedded_only_when_immutable() {
        let mut g = graph();
        let p = plan(&g, true).unwrap();
        assert_eq!(p.outputs[0].shape(), [2, 64]);
        let program = p.graph.program(&p.outputs, &[Float16]).unwrap();
        assert_eq!(program.feed_tensors().len(), 1);
        let weight = *g.initializers().keys().next().unwrap();
        g.add_input(weight);
        let p = plan(&g, true).unwrap();
        assert_eq!(
            p.graph
                .program(&p.outputs, &[Float16])
                .unwrap()
                .feed_tensors()
                .len(),
            2
        );
    }
    #[test]
    fn rejects_wrong_type_and_shape() {
        let mut g = graph();
        let x = g.inputs()[0];
        g.value_mut(x).set_dtype(DataType::Float32);
        reject(&g, "FP16");
        g.value_mut(x).set_dtype(DataType::Float16);
        g.value_mut(x).set_shape(static_shape([4, 32]));
        reject(&g, "inferred");
    }
    #[test]
    fn rejects_dynamic_or_empty_input() {
        let mut g = graph();
        let x = g.inputs()[0];
        let symbol = g.intern_symbol("batch");
        g.value_mut(x).set_dim(0, nxrt_ir::Dim::Symbolic(symbol));
        reject(&g, "static nonempty");
        g.value_mut(x).set_dim(0, nxrt_ir::Dim::Static(0));
        reject(&g, "static nonempty");
    }
    #[test]
    fn rejects_unknown_attributes_and_revisions() {
        let mut g = graph();
        g.set_opset_import("", 12);
        reject(&g, "opset 12");
        g.set_opset_import("", 18);
        g.node_mut(NodeId(0))
            .attributes_mut()
            .insert("transpose".into(), Attribute::Int(1));
        reject(&g, "transpose");
    }
    #[test]
    fn convolution_preserves_output_order_and_requires_static_weights() {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        let x = g.create_value(DataType::Float16, static_shape([1, 2, 5, 6]));
        let w = g.create_value(DataType::Float16, static_shape([4, 1, 2, 3]));
        let y = g.create_value(DataType::Float16, static_shape([1, 4, 5, 6]));
        let z = g.create_value(DataType::Float16, static_shape([1, 4, 2, 3]));
        g.add_input(x);
        g.set_initializer(
            w,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![4, 1, 2, 3], vec![0; 48]).into(),
            ),
        );
        let mut conv = Node::new(NodeId(0), "Conv", vec![Some(x), Some(w)], vec![y]);
        conv.attributes.insert("group".into(), Attribute::Int(2));
        conv.attributes
            .insert("pads".into(), Attribute::Ints(vec![0, 2, 1, 0]));
        g.insert_node(conv);
        let mut pool = Node::new(NodeId(1), "AveragePool", vec![Some(y)], vec![z]);
        for key in ["strides", "kernel_shape"] {
            pool.attributes
                .insert(key.into(), Attribute::Ints(vec![2, 2]));
        }
        g.insert_node(pool);
        g.add_output(z);
        g.add_output(y);
        for materialize in [false, true] {
            let p = plan(&g, materialize).unwrap();
            assert_eq!(p.outputs[0].shape(), [1, 4, 2, 3]);
            assert_eq!(p.outputs[1].shape(), [1, 4, 5, 6]);
            if materialize {
                assert_eq!(
                    p.graph
                        .program(&p.outputs, &[Float16; 2])
                        .unwrap()
                        .feed_tensors()
                        .len(),
                    1
                );
            }
        }
        g.add_input(w);
        reject(&g, "immutable");
    }

    #[test]
    fn rejects_truncated_weight() {
        let mut g = graph();
        let w = *g.initializers().keys().next().unwrap();
        g.set_initializer(
            w,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![32, 64], vec![0; 2]).into(),
            ),
        );
        reject(&g, "invalid initializer");
    }
}
