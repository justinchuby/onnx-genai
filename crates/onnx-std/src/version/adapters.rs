use nxrt_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, TensorData, ValueId, WeightRef};

use super::{AdaptResult, ConvertError, OpAdapter};

#[derive(Clone, Copy, Debug)]
pub(super) enum Action {
    Reshape4,
    Reshape14,
    Softmax,
    Axes(&'static str),
    Axis(&'static str, usize, i64),
    DefaultInt(&'static str, i64),
    DefaultString(&'static str, &'static str),
    Remove(&'static str),
    RemoveIfInt(&'static str, i64),
    InferenceTest,
    Cast6,
    Broadcast,
    Gemm7,
    Tile6,
    Gru3,
    Recurrent7,
    Upsample7,
    Upsample9,
    Upsample10,
    Scan9,
    Clip11,
    Dropout12,
    Pad11,
    Resize11,
    Resize13,
    Slice10,
    TopK10,
    Scatter11,
    Split18,
    Batch14,
    GridSample20,
    GroupNorm21,
    Equal19,
    Quantize19,
    Erf13,
    ReduceLog28,
    Hamming29,
    LinearAttention29,
    Mvn29,
}

pub(super) struct Builtin {
    op: &'static str,
    source: u32,
    target: u32,
    action: Action,
}

impl Builtin {
    const fn new(op: &'static str, source: u32, target: u32, action: Action) -> Self {
        Self {
            op,
            source,
            target,
            action,
        }
    }
}

impl OpAdapter for Builtin {
    fn source(&self) -> (&str, &str, u32) {
        ("ai.onnx", self.op, self.source)
    }

    fn target_version(&self) -> u32 {
        self.target
    }

    fn adapt(&self, node: &Node, graph: &mut Graph) -> Result<AdaptResult, ConvertError> {
        self.adapt_for_target(node, graph, self.target)
    }

    fn adapt_for_target(
        &self,
        node: &Node,
        graph: &mut Graph,
        target: u32,
    ) -> Result<AdaptResult, ConvertError> {
        let id = node.id();
        let result = (|| -> Result<AdaptResult, ConvertError> {
            let changed = match self.action {
                Action::Reshape4 => reshape4(node, graph)?,
                Action::Reshape14 => default_int(node, graph, "allowzero", 0),
                Action::Softmax => return softmax(node, graph, target),
                Action::Axes(name) => axes_to_input(node, graph, name)?,
                Action::Axis(name, index, default) => {
                    axis_to_input(node, graph, name, index, default)?
                }
                Action::DefaultInt(name, value) => default_int(node, graph, name, value),
                Action::DefaultString(name, value) => default_string(node, graph, name, value),
                Action::Remove(name) => graph.node_mut(id).attributes_mut().remove(name).is_some(),
                Action::RemoveIfInt(name, value) => remove_if_int(node, graph, name, value)?,
                Action::InferenceTest => inference_test(node, graph)?,
                Action::Cast6 => cast6(node, graph)?,
                Action::Broadcast => broadcast(node, graph)?,
                Action::Gemm7 => gemm7(node, graph)?,
                Action::Tile6 => tile6(node, graph)?,
                Action::Gru3 => gru3(node, graph),
                Action::Recurrent7 => recurrent7(node, graph)?,
                Action::Upsample7 => upsample7(node, graph)?,
                Action::Upsample9 => upsample9(node, graph)?,
                Action::Upsample10 => {
                    let Some(input) = slot(node, 0) else {
                        return incompatible("Upsample requires a present data input");
                    };
                    let Some(scales) = slot(node, 1) else {
                        return incompatible("Upsample 9 to 10 requires scales input 1");
                    };
                    graph.node_mut(id).set_op_type("Resize");
                    graph.set_node_inputs(id, vec![Some(input), Some(scales)]);
                    true
                }
                Action::Scan9 => scan9(node, graph)?,
                Action::Clip11 => clip11(node, graph)?,
                Action::Dropout12 => dropout12(node, graph)?,
                Action::Pad11 => pad11(node, graph)?,
                Action::Resize11 => resize11(node, graph)?,
                Action::Resize13 => resize13(node, graph)?,
                Action::Slice10 => slice10(node, graph)?,
                Action::TopK10 => topk10(node, graph)?,
                Action::Scatter11 => {
                    if node.inputs().len() < 3 || node.inputs()[..3].iter().any(Option::is_none) {
                        return incompatible("Scatter 10 to 11 requires three present inputs");
                    }
                    graph.node_mut(id).set_op_type("ScatterElements");
                    true
                }
                Action::Split18 => split18(node, graph),
                Action::Batch14 => batch14(node, graph)?,
                Action::GridSample20 => grid_sample20(node, graph)?,
                Action::GroupNorm21 => group_norm21(node, graph)?,
                Action::Equal19 => {
                    // Session conversion precedes kernel validation. Upgrading the
                    // import alone would legalize invalid string comparisons.
                    if (0..2).any(|i| input_type(node, graph, i) == Some(DataType::String)) {
                        return incompatible(
                            "Equal does not accept tensor(string) at opset 18 or earlier. Export the model at opset 19 or later.",
                        );
                    }
                    false
                }
                Action::Quantize19 => quantize19(node, graph)?,
                Action::Erf13 => require_float(
                    node,
                    graph,
                    "Erf opset 13 no longer accepts integer tensors",
                )?,
                Action::ReduceLog28 => require_float(
                    node,
                    graph,
                    "ReduceLogSum/ReduceLogSumExp opset 28 only accepts floating-point data",
                )?,
                Action::Hamming29 => hamming29(node, graph)?,
                Action::LinearAttention29 => linear_attention29(node, graph)?,
                Action::Mvn29 => mvn29(node, graph)?,
            };
            Ok(if changed {
                AdaptResult::Rewritten
            } else {
                AdaptResult::Compatible
            })
        })();
        match result {
            Err(ConvertError::Adapter { message, .. }) => incompatible(message),
            other => other,
        }
    }
}

pub(super) fn register(converter: &mut super::VersionConverter) {
    use Action::*;
    converter.register(Builtin::new("Concat", 3, 4, DefaultInt("axis", 1)));
    converter.register(Builtin::new("GRU", 2, 3, Gru3));
    converter.register(Builtin::new("Reshape", 4, 5, Reshape4));
    converter.register(Builtin::new("Cast", 5, 6, Cast6));
    converter.register(Builtin::new("Tile", 5, 6, Tile6));
    converter.register(Builtin::new("Reshape", 5, 14, Reshape14));
    converter.register(Builtin::new("Reshape", 13, 14, Reshape14));
    for op in [
        "Add",
        "Mul",
        "Relu",
        "BatchNormalization",
        "Sum",
        "Dropout",
        "Abs",
        "Ceil",
        "Clip",
        "Div",
        "Elu",
        "Exp",
        "Floor",
        "HardSigmoid",
        "InstanceNormalization",
        "LeakyRelu",
        "Log",
        "Max",
        "Mean",
        "Min",
        "Neg",
        "PRelu",
        "Reciprocal",
        "Selu",
        "Sigmoid",
        "Sqrt",
        "Sub",
        "Tanh",
    ] {
        converter.register(Builtin::new(op, 5, 6, Remove("consumed_inputs")));
    }
    for op in [
        "Add", "And", "Div", "Equal", "Greater", "Less", "Mul", "Or", "Pow", "Sub", "Xor",
    ] {
        converter.register(Builtin::new(op, 6, 7, Broadcast));
    }
    converter.register(Builtin::new("Gemm", 6, 7, Gemm7));
    for op in ["GRU", "LSTM", "RNN"] {
        converter.register(Builtin::new(op, 6, 7, Recurrent7));
    }
    for op in ["BatchNormalization", "Dropout"] {
        converter.register(Builtin::new(op, 6, 7, InferenceTest));
    }
    converter.register(Builtin::new("Upsample", 6, 7, Upsample7));
    converter.register(Builtin::new(
        "BatchNormalization",
        8,
        9,
        RemoveIfInt("spatial", 1),
    ));
    converter.register(Builtin::new("Scan", 8, 9, Scan9));
    converter.register(Builtin::new("Upsample", 8, 9, Upsample9));
    converter.register(Builtin::new("Upsample", 9, 10, Upsample10));
    converter.register(Builtin::new("Slice", 9, 10, Slice10));
    converter.register(Builtin::new("TopK", 9, 10, TopK10));
    converter.register(Builtin::new("Clip", 10, 11, Clip11));
    converter.register(Builtin::new("Dropout", 11, 12, Dropout12));
    converter.register(Builtin::new("Pad", 10, 11, Pad11));
    converter.register(Builtin::new("Resize", 10, 11, Resize11));
    converter.register(Builtin::new("Scatter", 10, 11, Scatter11));
    converter.register(Builtin::new("Split", 12, 13, Axes("split")));
    for op in ["ReduceSum", "Squeeze", "Unsqueeze"] {
        converter.register(Builtin::new(op, 12, 13, Axes("axes")));
    }
    converter.register(Builtin::new("Softmax", 12, 13, Softmax));
    converter.register(Builtin::new("LogSoftmax", 12, 13, Softmax));
    converter.register(Builtin::new("Hardmax", 12, 13, Softmax));
    converter.register(Builtin::new("Erf", 12, 13, Erf13));
    converter.register(Builtin::new("Resize", 12, 13, Resize13));
    for op in ["GRU", "LSTM", "RNN"] {
        converter.register(Builtin::new(op, 13, 14, DefaultInt("layout", 0)));
    }
    converter.register(Builtin::new("BatchNormalization", 13, 14, Batch14));
    converter.register(Builtin::new(
        "RoiAlign",
        15,
        16,
        DefaultString("coordinate_transformation_mode", "output_half_pixel"),
    ));
    for op in [
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceMax",
        "ReduceMean",
        "ReduceMin",
        "ReduceProd",
        "ReduceSumSquare",
    ] {
        converter.register(Builtin::new(op, 17, 18, Axes("axes")));
    }
    converter.register(Builtin::new("Split", 17, 18, Split18));
    converter.register(Builtin::new("LpPool", 17, 18, DefaultInt("ceil_mode", 0)));
    converter.register(Builtin::new("Equal", 18, 19, Equal19));
    converter.register(Builtin::new("QuantizeLinear", 18, 19, Quantize19));
    converter.register(Builtin::new("DFT", 19, 20, Axis("axis", 2, 1)));
    converter.register(Builtin::new("GridSample", 19, 20, GridSample20));
    converter.register(Builtin::new("GroupNormalization", 20, 21, GroupNorm21));
    converter.register(Builtin::new("ReduceLogSum", 27, 28, ReduceLog28));
    converter.register(Builtin::new("ReduceLogSumExp", 27, 28, ReduceLog28));
    converter.register(Builtin::new("HammingWindow", 28, 29, Hamming29));
    converter.register(Builtin::new("LinearAttention", 28, 29, LinearAttention29));
    converter.register(Builtin::new("MeanVarianceNormalization", 28, 29, Mvn29));
}

fn incompatible(reason: impl Into<String>) -> Result<AdaptResult, ConvertError> {
    Ok(AdaptResult::Incompatible {
        reason: reason.into(),
    })
}

fn slot(node: &Node, index: usize) -> Option<ValueId> {
    node.inputs().get(index).copied().flatten()
}

fn input_type(node: &Node, graph: &Graph, index: usize) -> Option<DataType> {
    slot(node, index).and_then(|id| graph.value(id).tensor_dtype())
}

fn output_type(node: &Node, graph: &Graph) -> Option<DataType> {
    node.outputs()
        .first()
        .copied()
        .flatten()
        .and_then(|id| graph.value(id).tensor_dtype())
}

fn set_input(graph: &mut Graph, node: NodeId, index: usize, value: Option<ValueId>) {
    while graph.node(node).inputs().len() <= index {
        graph.push_input(node, None);
    }
    graph.replace_input(node, index, value);
}

fn default_int(node: &Node, graph: &mut Graph, name: &str, value: i64) -> bool {
    if node.attr(name).is_some() {
        return false;
    }
    graph
        .node_mut(node.id())
        .attributes_mut()
        .insert(name.into(), Attribute::Int(value));
    true
}

fn default_string(node: &Node, graph: &mut Graph, name: &str, value: &str) -> bool {
    if node.attr(name).is_some() {
        return false;
    }
    graph
        .node_mut(node.id())
        .attributes_mut()
        .insert(name.into(), Attribute::String(value.as_bytes().to_vec()));
    true
}

fn remove_if_int(
    node: &Node,
    graph: &mut Graph,
    name: &str,
    expected: i64,
) -> Result<bool, ConvertError> {
    let Some(attr) = node.attr(name) else {
        return Ok(false);
    };
    let Some(actual) = attr.as_int() else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: format!("attribute {name} must be an integer"),
        });
    };
    if actual != expected {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: format!(
                "attribute {name}={actual} has no equivalent at the target; omit it or explicitly use {expected}"
            ),
        });
    }
    graph.node_mut(node.id()).attributes_mut().remove(name);
    Ok(true)
}

fn inference_test(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let Some(attr) = node.attr("is_test") else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "missing is_test defaults to 0 (training) at opset 6; set is_test=1 for inference or retain opset 6 to preserve training semantics".into(),
        });
    };
    let Some(value) = attr.as_int() else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "is_test must be an integer; set is_test=1 for inference or retain opset 6 for training".into(),
        });
    };
    if value == 0 {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "is_test=0 selects training at opset 6; set is_test=1 for inference or retain opset 6 to preserve training semantics".into(),
        });
    }
    graph.node_mut(node.id()).attributes_mut().remove("is_test");
    Ok(true)
}

fn cast6(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let Some(attr) = node.attr("to") else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "Cast requires attribute to; supply an ONNX tensor type name such as FLOAT or its integer enum".into(),
        });
    };
    if let Some(value) = attr.as_int() {
        if i32::try_from(value)
            .ok()
            .and_then(DataType::from_onnx)
            .is_none()
        {
            return Err(ConvertError::Adapter {
                node: node.name.clone(),
                message: format!(
                    "Cast to={value} is not an ONNX tensor type enum; use a valid TensorProto.DataType value"
                ),
            });
        }
        return Ok(false);
    }
    let Some(name) = attr.as_str() else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "Cast to must be an ONNX tensor type name such as FLOAT or its integer enum"
                .into(),
        });
    };
    let dtype = match name {
        "FLOAT" => DataType::Float32,
        "UINT8" => DataType::Uint8,
        "INT8" => DataType::Int8,
        "UINT16" => DataType::Uint16,
        "INT16" => DataType::Int16,
        "INT32" => DataType::Int32,
        "INT64" => DataType::Int64,
        "STRING" => DataType::String,
        "BOOL" => DataType::Bool,
        "FLOAT16" => DataType::Float16,
        "DOUBLE" => DataType::Float64,
        "UINT32" => DataType::Uint32,
        "UINT64" => DataType::Uint64,
        "COMPLEX64" => DataType::Complex64,
        "COMPLEX128" => DataType::Complex128,
        "BFLOAT16" => DataType::BFloat16,
        "FLOAT8E4M3FN" => DataType::Float8E4M3FN,
        "FLOAT8E4M3FNUZ" => DataType::Float8E4M3FNUZ,
        "FLOAT8E5M2" => DataType::Float8E5M2,
        "FLOAT8E5M2FNUZ" => DataType::Float8E5M2FNUZ,
        "UINT4" => DataType::Uint4,
        "INT4" => DataType::Int4,
        "FLOAT4E2M1" => DataType::Float4E2M1,
        "FLOAT8E8M0" => DataType::Float8E8M0,
        "UINT2" => DataType::Uint2,
        "INT2" => DataType::Int2,
        "FLOAT6E2M3" => DataType::Float6E2M3,
        "FLOAT6E3M2" => DataType::Float6E3M2,
        _ => {
            return Err(ConvertError::Adapter {
                node: node.name.clone(),
                message: format!(
                    "Cast to={name:?} is not an ONNX tensor type name; use a TensorProto.DataType name such as FLOAT or DOUBLE"
                ),
            });
        }
    };
    graph
        .node_mut(node.id())
        .attributes_mut()
        .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
    Ok(true)
}

fn require_float(node: &Node, graph: &Graph, reason: &str) -> Result<bool, ConvertError> {
    if let Some(dtype) = input_type(node, graph, 0).or_else(|| output_type(node, graph))
        && !dtype.is_float()
    {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: format!("{reason}; got {dtype:?}"),
        });
    }
    Ok(false)
}

fn unknown_value(graph: &mut Graph, dtype: DataType) -> ValueId {
    let id = graph.create_value(dtype, Vec::new());
    graph.mark_value_shape_unknown(id);
    id
}

fn helper(graph: &mut Graph, op: &str, inputs: Vec<Option<ValueId>>, output: ValueId) -> NodeId {
    let node = Node::new(NodeId(0), op, inputs, vec![output]);
    graph.insert_node(node)
}

fn int_tensor(values: &[i64], scalar: bool) -> TensorData {
    let dims = if scalar {
        Vec::new()
    } else {
        vec![values.len()]
    };
    TensorData::from_raw(
        DataType::Int64,
        dims,
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
}

fn scalar_tensor(dtype: DataType, value: f32) -> Result<TensorData, String> {
    let data = match dtype {
        DataType::Float16 => half::f16::from_f32(value).to_le_bytes().to_vec(),
        DataType::BFloat16 => half::bf16::from_f32(value).to_le_bytes().to_vec(),
        DataType::Float32 => value.to_le_bytes().to_vec(),
        DataType::Float64 => f64::from(value).to_le_bytes().to_vec(),
        _ => {
            return Err(format!(
                "a floating-point attribute cannot be materialized as {dtype:?}"
            ));
        }
    };
    Ok(TensorData::from_raw(dtype, Vec::new(), data))
}

fn constant(graph: &mut Graph, tensor: TensorData) -> ValueId {
    let output = graph.create_value(
        tensor.dtype,
        nxrt_ir::static_shape(tensor.dims.iter().copied()),
    );
    let mut node = Node::new(NodeId(0), "Constant", Vec::new(), vec![output]);
    node.attributes
        .insert("value".into(), Attribute::Tensor(tensor));
    graph.insert_node(node);
    output
}

fn initializer(graph: &mut Graph, tensor: TensorData) -> ValueId {
    let mut suffix = 0;
    let name = loop {
        let name = format!("__onnx_std_version_{suffix}");
        if !graph
            .values()
            .values()
            .any(|v| v.name.as_deref() == Some(name.as_str()))
        {
            break name;
        }
        suffix += 1;
    };
    let id = graph.create_named_value(
        name,
        tensor.dtype,
        nxrt_ir::static_shape(tensor.dims.iter().copied()),
    );
    graph.set_initializer(id, WeightRef::Inline(tensor.into()));
    if graph.ir_version.is_some_and(|version| version <= 3) {
        graph.add_input(id);
    }
    id
}

fn reshape4(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let Some(attr) = node.attr("shape") else {
        return Ok(false);
    };
    let Some(values) = attr.as_ints() else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "Reshape opset 4 attribute 'shape' must be an integer list".into(),
        });
    };
    let shape = initializer(graph, int_tensor(values, false));
    set_input(graph, node.id(), 1, Some(shape));
    graph.node_mut(node.id()).attributes_mut().remove("shape");
    graph
        .node_mut(node.id())
        .attributes_mut()
        .remove("consumed_inputs");
    Ok(true)
}

fn axes_to_input(node: &Node, graph: &mut Graph, name: &str) -> Result<bool, ConvertError> {
    let Some(attr) = node.attr(name) else {
        return Ok(false);
    };
    let Some(values) = attr.as_ints() else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: format!("attribute {name} must be an integer list"),
        });
    };
    if slot(node, 1).is_some() {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: format!(
                "attribute {name} and input 1 are both present; keep only one representation"
            ),
        });
    }
    let tensor = int_tensor(values, false);
    let value = constant(graph, tensor);
    set_input(graph, node.id(), 1, Some(value));
    graph.node_mut(node.id()).attributes_mut().remove(name);
    Ok(true)
}

fn axis_to_input(
    node: &Node,
    graph: &mut Graph,
    name: &str,
    index: usize,
    default: i64,
) -> Result<bool, ConvertError> {
    let Some(axis) = node.attr(name).map_or(Some(default), Attribute::as_int) else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: format!("attribute {name} must be an integer"),
        });
    };
    let value = constant(graph, int_tensor(&[axis], true));
    set_input(graph, node.id(), index, Some(value));
    graph.node_mut(node.id()).attributes_mut().remove(name);
    Ok(true)
}

fn softmax(node: &Node, graph: &mut Graph, target: u32) -> Result<AdaptResult, ConvertError> {
    if node.inputs().len() != 1 || node.outputs().len() != 1 {
        return incompatible(format!(
            "{} requires exactly one input and one output",
            node.op_type
        ));
    }
    let Some(input) = slot(node, 0) else {
        return incompatible(format!("{} requires a present input", node.op_type));
    };
    let Some(output) = node.outputs().first().copied().flatten() else {
        return incompatible(format!("{} requires a present output", node.op_type));
    };
    let axis = node.attr("axis").map_or(Some(1), Attribute::as_int);
    let Some(axis) = axis else {
        return incompatible(format!("{} axis must be an integer", node.op_type));
    };
    let rank = graph
        .value(input)
        .rank()
        .and_then(|v| i64::try_from(v).ok());
    if axis == -1 {
        graph
            .node_mut(node.id())
            .attributes_mut()
            .insert("axis".into(), Attribute::Int(-1));
        return Ok(AdaptResult::Rewritten);
    }
    if let Some(rank) = rank {
        if rank == 0 {
            return incompatible(format!("{} input must have rank at least 1", node.op_type));
        }
        let normalized = if axis < 0 {
            axis.checked_add(rank)
        } else {
            Some(axis)
        };
        let Some(normalized) = normalized.filter(|v| (0..rank).contains(v)) else {
            return incompatible(format!(
                "{} axis {axis} is outside [-{rank}, {rank})",
                node.op_type
            ));
        };
        if normalized == rank - 1 {
            graph
                .node_mut(node.id())
                .attributes_mut()
                .insert("axis".into(), Attribute::Int(-1));
            return Ok(AdaptResult::Rewritten);
        }
        return flatten_softmax(node, graph, input, output, normalized, target);
    }
    if axis < 0 {
        return incompatible(format!(
            "{} axis {axis} requires a known input rank; annotate the input shape before conversion",
            node.op_type
        ));
    }
    flatten_softmax(node, graph, input, output, axis, target)
}

fn flatten_softmax(
    node: &Node,
    graph: &mut Graph,
    input: ValueId,
    output: ValueId,
    axis: i64,
    target: u32,
) -> Result<AdaptResult, ConvertError> {
    let literal_zeros = target >= 14;
    if !literal_zeros
        && !graph.value(input).tensor_shape().is_some_and(|shape| {
            shape
                .iter()
                .all(|dim| matches!(dim, Dim::Static(extent) if *extent > 0))
        })
    {
        return incompatible(format!(
            "{} flattening at axis {axis} needs to restore the original shape; opset {target} cannot restore zero or possibly zero extents with Reshape. Use target opset 14 or newer, or provide a statically nonempty input shape",
            node.op_type
        ));
    }
    let dtype = graph.value(input).dtype();
    let shape = unknown_value(graph, DataType::Int64);
    let flattened = unknown_value(graph, dtype);
    let intermediate = unknown_value(graph, dtype);
    let mut shape_node = Node::new(NodeId(0), "Shape", vec![Some(input)], vec![shape]);
    shape_node.device = node.device;
    let mut flatten = Node::new(NodeId(0), "Flatten", vec![Some(input)], vec![flattened]);
    flatten
        .attributes
        .insert("axis".into(), Attribute::Int(axis));
    flatten.device = node.device;
    let mut result = node.clone();
    result.set_inputs(vec![Some(flattened)]);
    result.set_outputs(vec![Some(intermediate)]);
    result.attributes.insert("axis".into(), Attribute::Int(-1));
    let mut reshape = Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(intermediate), Some(shape)],
        vec![output],
    );
    if literal_zeros {
        reshape.version = Some(14);
        reshape
            .attributes
            .insert("allowzero".into(), Attribute::Int(1));
    }
    reshape.device = node.device;
    let names = ["shape", "flatten", "", "reshape"];
    for (index, item) in [&mut shape_node, &mut flatten, &mut result, &mut reshape]
        .into_iter()
        .enumerate()
    {
        if index != 2 && !node.name.is_empty() {
            item.name = format!("{}_{}", node.name, names[index]);
        }
    }
    Ok(AdaptResult::Decomposed {
        replacement_nodes: vec![shape_node, flatten, result, reshape],
    })
}

fn broadcast(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let mut changed = false;
    if let Some(axis) = node.attr("axis") {
        let Some(axis) = axis.as_int() else {
            return Err(ConvertError::Adapter {
                node: node.name.clone(),
                message: "broadcast axis must be an integer".into(),
            });
        };
        if node.attr("broadcast").and_then(Attribute::as_int) == Some(1) {
            let (Some(a), Some(b)) = (slot(node, 0), slot(node, 1)) else {
                return Err(ConvertError::Adapter {
                    node: node.name.clone(),
                    message: "broadcast requires two present inputs".into(),
                });
            };
            let (Some(rank_a), Some(rank_b)) = (graph.value(a).rank(), graph.value(b).rank())
            else {
                return Err(ConvertError::Adapter { node: node.name.clone(), message: "legacy broadcast with an explicit axis requires known input ranks; annotate both shapes".into() });
            };
            if rank_b > rank_a {
                return Err(ConvertError::Adapter {
                    node: node.name.clone(),
                    message: format!(
                        "broadcast input ranks {rank_a} and {rank_b} are incompatible"
                    ),
                });
            }
            let axis = usize::try_from(axis)
                .ok()
                .filter(|&a| a <= rank_a - rank_b)
                .ok_or_else(|| ConvertError::Adapter {
                    node: node.name.clone(),
                    message: format!("broadcast axis {axis} is outside [0, {}]", rank_a - rank_b),
                })?;
            if axis != rank_a - rank_b {
                let axes = (0..rank_a)
                    .filter(|i| !(axis..axis + rank_b).contains(i))
                    .map(|i| i as i64)
                    .collect::<Vec<_>>();
                let dtype = graph.value(b).dtype();
                let output = unknown_value(graph, dtype);
                let unsqueeze = helper(graph, "Unsqueeze", vec![Some(b)], output);
                graph
                    .node_mut(unsqueeze)
                    .attributes_mut()
                    .insert("axes".into(), Attribute::Ints(axes));
                set_input(graph, node.id(), 1, Some(output));
            }
        }
        graph.node_mut(node.id()).attributes_mut().remove("axis");
        changed = true;
    }
    if node.attr("broadcast").is_some() {
        graph
            .node_mut(node.id())
            .attributes_mut()
            .remove("broadcast");
        changed = true;
    }
    Ok(changed)
}

fn gemm7(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    if let Some(value) = node.attr("broadcast") {
        if !matches!(value.as_int(), Some(0 | 1)) {
            return Err(ConvertError::Adapter {
                node: node.name.clone(),
                message: "Gemm broadcast must be 0 or 1".into(),
            });
        }
        graph
            .node_mut(node.id())
            .attributes_mut()
            .remove("broadcast");
        return Ok(true);
    }
    Ok(false)
}

fn static_int(graph: &Graph, value: ValueId) -> Option<i64> {
    let tensor = if let Some(WeightRef::Inline(tensor)) = graph.initializer(value) {
        if !graph.is_constant_initializer(value) {
            return None;
        }
        Some(tensor.as_ref())
    } else if let Some(producer) = graph.value(value).producer() {
        let node = graph.node(producer);
        if node.is_default_domain() && node.op_type == "Constant" {
            node.attr("value").and_then(|attribute| {
                if let Attribute::Tensor(tensor) = attribute {
                    Some(tensor)
                } else {
                    None
                }
            })
        } else {
            None
        }
    } else {
        None
    }?;
    if tensor.dtype != DataType::Int64 || tensor.checked_numel() != Some(1) {
        return None;
    }
    nxrt_ir::read_scalar_le::<i64>(tensor.data.as_slice()).ok()
}

fn tile6(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let (Some(data), Some(tiles), Some(axis)) = (slot(node, 0), slot(node, 1), slot(node, 2))
    else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "Tile 5 to 6 requires data, tiles and axis inputs".into(),
        });
    };
    let rank = graph
        .value(data)
        .rank()
        .ok_or_else(|| ConvertError::Adapter {
            node: node.name.clone(),
            message:
                "Tile 5 to 6 requires a known input rank; annotate the data shape or retain opset 5"
                    .into(),
        })?;
    let axis = static_int(graph, axis).ok_or_else(|| ConvertError::Adapter { node: node.name.clone(), message: "Tile 5 to 6 requires a static Int64 axis; use a constant or initializer axis, or retain opset 5".into() })?;
    let rank_i = i64::try_from(rank)
        .ok()
        .filter(|&rank| rank > 0)
        .ok_or_else(|| ConvertError::Adapter {
            node: node.name.clone(),
            message: "Tile 5 to 6 requires a positive input rank".into(),
        })?;
    let normalized = if axis < 0 {
        axis.checked_add(rank_i)
    } else {
        Some(axis)
    };
    let axis = normalized
        .and_then(|axis| usize::try_from(axis).ok())
        .filter(|&axis| axis < rank)
        .ok_or_else(|| ConvertError::Adapter {
            node: node.name.clone(),
            message: format!("Tile axis {axis} is outside [-{rank_i}, {rank_i})"),
        })?;
    if graph
        .value(tiles)
        .tensor_dtype()
        .is_some_and(|dtype| dtype != DataType::Int64)
    {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "Tile 5 to 6 requires Int64 tiles; cast the tiles to Int64 or retain opset 5"
                .into(),
        });
    }
    let tiles = if graph.value(tiles).rank() == Some(1)
        && graph
            .value(tiles)
            .shape()
            .first()
            .is_some_and(|dim| matches!(dim, Dim::Static(1)))
    {
        tiles
    } else {
        let output = unknown_value(graph, DataType::Int64);
        let shape = initializer(graph, int_tensor(&[1], false));
        helper(graph, "Reshape", vec![Some(tiles), Some(shape)], output);
        output
    };
    let mut parts = Vec::new();
    if axis > 0 {
        parts.push(Some(initializer(graph, int_tensor(&vec![1; axis], false))));
    }
    parts.push(Some(tiles));
    if axis + 1 < rank {
        parts.push(Some(initializer(
            graph,
            int_tensor(&vec![1; rank - axis - 1], false),
        )));
    }
    let repeats = if parts.len() == 1 {
        parts[0].expect("tile vector")
    } else {
        let output = unknown_value(graph, DataType::Int64);
        let concat = helper(graph, "Concat", parts, output);
        graph
            .node_mut(concat)
            .attributes_mut()
            .insert("axis".into(), Attribute::Int(0));
        output
    };
    graph.set_node_inputs(node.id(), vec![Some(data), Some(repeats)]);
    Ok(true)
}

fn gru3(node: &Node, graph: &mut Graph) -> bool {
    let mut changed = default_int(node, graph, "linear_before_reset", 0);
    if node.attr("direction").is_none() {
        changed |= default_string(node, graph, "direction", "forward");
    } else if node.attr("direction").and_then(Attribute::as_str) == Some("foward") {
        graph
            .node_mut(node.id())
            .attributes_mut()
            .insert("direction".into(), Attribute::String(b"forward".to_vec()));
        changed = true;
    }
    changed
}

fn recurrent7(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let Some(attr) = node.attr("output_sequence") else {
        return Ok(false);
    };
    let Some(value) = attr.as_int() else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "output_sequence must be 0 or 1".into(),
        });
    };
    if !matches!(value, 0 | 1) {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: format!("output_sequence={value} must be 0 or 1"),
        });
    }
    if value == 0 && node.outputs().first().is_some_and(Option::is_some) {
        return Err(ConvertError::Adapter { node: node.name.clone(), message: "output_sequence=0 conflicts with a present Y output at opset 7; omit Y or set output_sequence=1 before conversion".into() });
    }
    graph
        .node_mut(node.id())
        .attributes_mut()
        .remove("output_sequence");
    Ok(true)
}

fn upsample7(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let Some(width) = node.attr("width_scale").and_then(Attribute::as_float) else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "Upsample 6 to 7 requires float width_scale".into(),
        });
    };
    let Some(height) = node.attr("height_scale").and_then(Attribute::as_float) else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "Upsample 6 to 7 requires float height_scale".into(),
        });
    };
    if let Some(input) = slot(node, 0)
        && graph.value(input).rank().is_some_and(|rank| rank != 4)
    {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "legacy Upsample width_scale/height_scale requires rank-4 input".into(),
        });
    }
    let mut node = graph.node_mut(node.id());
    node.attributes_mut().remove("width_scale");
    node.attributes_mut().remove("height_scale");
    node.attributes_mut().insert(
        "scales".into(),
        Attribute::Floats(vec![1.0, 1.0, height, width]),
    );
    Ok(true)
}

fn upsample9(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let Some(scales) = node.attr("scales") else {
        return Ok(false);
    };
    let Attribute::Floats(values) = scales else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "Upsample scales must be a float list".into(),
        });
    };
    let tensor = TensorData::from_raw(
        DataType::Float32,
        vec![values.len()],
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    let input = constant(graph, tensor);
    set_input(graph, node.id(), 1, Some(input));
    graph.node_mut(node.id()).attributes_mut().remove("scales");
    Ok(true)
}

fn scan9(node: &Node, _graph: &mut Graph) -> Result<bool, ConvertError> {
    Err(ConvertError::Adapter { node: node.name.clone(), message: "Scan 8 to 9 changes the batch/time axis and body ABI; retain opset 8 or rewrite the Scan body explicitly before upgrading".into() })
}

fn clip11(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let dtype = input_type(node, graph, 0).or_else(|| output_type(node, graph));
    if dtype.is_some_and(|dtype| !dtype.is_float()) {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: format!("Clip requires floating-point data; got {dtype:?}"),
        });
    }
    let mut changed = false;
    for (index, name) in ["min", "max"].into_iter().enumerate() {
        let Some(attr) = node.attr(name) else {
            if let Some(dtype) = dtype.filter(|dtype| {
                matches!(
                    dtype,
                    DataType::Float16 | DataType::Float32 | DataType::Float64 | DataType::BFloat16
                )
            }) {
                let value = if index == 0 { -f32::MAX } else { f32::MAX };
                let tensor =
                    scalar_tensor(dtype, value).map_err(|message| ConvertError::Adapter {
                        node: node.name.clone(),
                        message,
                    })?;
                let value = constant(graph, tensor);
                set_input(graph, node.id(), index + 1, Some(value));
                changed = true;
            } else if dtype.is_none() {
                return Err(ConvertError::Adapter {
                    node: node.name.clone(),
                    message: format!(
                        "Clip omitted {name} requires a known data dtype to preserve the legacy Float32 bound; annotate the input or output"
                    ),
                });
            }
            continue;
        };
        let Some(raw) = attr.as_float() else {
            return Err(ConvertError::Adapter {
                node: node.name.clone(),
                message: format!("Clip {name} must be a float"),
            });
        };
        let dtype = dtype.filter(|dtype| dtype.is_float()).ok_or_else(|| ConvertError::Adapter {
            node: node.name.clone(), message: format!("Clip {name} conversion requires a known floating-point data type; annotate the input or output"),
        })?;
        let tensor = scalar_tensor(dtype, raw).map_err(|message| ConvertError::Adapter {
            node: node.name.clone(),
            message,
        })?;
        let value = constant(graph, tensor);
        set_input(graph, node.id(), index + 1, Some(value));
        graph.node_mut(node.id()).attributes_mut().remove(name);
        changed = true;
    }
    Ok(changed)
}

fn dropout12(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    if slot(node, 1).is_some() {
        return Err(ConvertError::Adapter { node: node.name.clone(), message: "Dropout 11 to 12 has both ratio attribute and ratio input; keep only one representation".into() });
    }
    let ratio = node
        .attr("ratio")
        .map_or(Some(0.5), Attribute::as_float)
        .ok_or_else(|| ConvertError::Adapter {
            node: node.name.clone(),
            message: "Dropout ratio must be a float".into(),
        })?;
    let ratio = constant(
        graph,
        scalar_tensor(DataType::Float32, ratio).expect("float scalar"),
    );
    set_input(graph, node.id(), 1, Some(ratio));
    graph.node_mut(node.id()).attributes_mut().remove("ratio");
    Ok(true)
}

fn pad11(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let Some(pads) = node.attr("pads") else {
        return Ok(false);
    };
    let Some(pads) = pads.as_ints() else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "Pad pads must be an integer list".into(),
        });
    };
    let pads = constant(graph, int_tensor(pads, false));
    set_input(graph, node.id(), 1, Some(pads));
    graph.node_mut(node.id()).attributes_mut().remove("pads");
    let mode = node
        .attr("mode")
        .and_then(Attribute::as_str)
        .unwrap_or("constant");
    if mode == "constant" {
        let dtype = input_type(node, graph, 0).or_else(|| output_type(node, graph));
        let value = node
            .attr("value")
            .map_or(Some(0.0), Attribute::as_float)
            .ok_or_else(|| ConvertError::Adapter {
                node: node.name.clone(),
                message: "Pad value must be a float".into(),
            })?;
        if let Some(dtype) = dtype {
            if dtype.is_float() {
                let tensor =
                    scalar_tensor(dtype, value).map_err(|message| ConvertError::Adapter {
                        node: node.name.clone(),
                        message,
                    })?;
                let value = constant(graph, tensor);
                set_input(graph, node.id(), 2, Some(value));
            } else if node.attr("value").is_some() {
                return Err(ConvertError::Adapter {
                    node: node.name.clone(),
                    message: format!(
                        "Pad legacy float value cannot be materialized for data type {dtype:?}"
                    ),
                });
            }
        } else if node.attr("value").is_some() {
            return Err(ConvertError::Adapter {
                node: node.name.clone(),
                message: "Pad value conversion requires a known input or output dtype".into(),
            });
        }
    }
    graph.node_mut(node.id()).attributes_mut().remove("value");
    Ok(true)
}

fn resize11(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let Some(data) = slot(node, 0) else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "Resize 10 to 11 requires a present data input".into(),
        });
    };
    let Some(scales) = slot(node, 1) else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "Resize 10 to 11 requires scales input 1".into(),
        });
    };
    let rank = graph.value(data).rank();
    let roi = if let Some(rank) = rank {
        let mut raw = vec![0.0f32; rank];
        raw.extend(std::iter::repeat_n(1.0, rank));
        Some(constant(
            graph,
            TensorData::from_raw(
                DataType::Float32,
                vec![2 * rank],
                raw.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
        ))
    } else {
        // Resize 11 requires an input, but ignores its bounds outside
        // tf_crop_and_resize. An empty vector is also valid at later opsets.
        Some(constant(
            graph,
            TensorData::from_raw(DataType::Float32, vec![0], Vec::new()),
        ))
    };
    set_input(graph, node.id(), 2, Some(scales));
    set_input(graph, node.id(), 1, roi);
    default_string(node, graph, "coordinate_transformation_mode", "asymmetric");
    if node
        .attr("mode")
        .and_then(Attribute::as_str)
        .unwrap_or("nearest")
        == "nearest"
    {
        default_string(node, graph, "nearest_mode", "floor");
    }
    Ok(true)
}

fn resize13(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    if node
        .attr("coordinate_transformation_mode")
        .and_then(Attribute::as_str)
        == Some("tf_half_pixel_for_nn")
    {
        return Err(ConvertError::Adapter { node: node.name.clone(), message: "Resize coordinate_transformation_mode='tf_half_pixel_for_nn' is unavailable at opset 13; retain opset 12 or use a supported coordinate mode".into() });
    }
    if slot(node, 3).is_some() && slot(node, 2).is_some() {
        set_input(graph, node.id(), 2, None);
        return Ok(true);
    }
    Ok(false)
}

fn slice10(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    for (index, name) in ["starts", "ends", "axes", "steps"].into_iter().enumerate() {
        let Some(attr) = node.attr(name) else {
            if index < 2 {
                return Err(ConvertError::Adapter {
                    node: node.name.clone(),
                    message: format!("Slice 9 to 10 requires attribute {name}"),
                });
            }
            continue;
        };
        let Some(values) = attr.as_ints() else {
            return Err(ConvertError::Adapter {
                node: node.name.clone(),
                message: format!("Slice {name} must be an integer list"),
            });
        };
        let input = constant(graph, int_tensor(values, false));
        set_input(graph, node.id(), index + 1, Some(input));
        graph.node_mut(node.id()).attributes_mut().remove(name);
    }
    Ok(true)
}

fn topk10(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let Some(k) = node.attr("k").and_then(Attribute::as_int) else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "TopK 9 to 10 requires integer attribute k".into(),
        });
    };
    let input = constant(graph, int_tensor(&[k], false));
    set_input(graph, node.id(), 1, Some(input));
    graph.node_mut(node.id()).attributes_mut().remove("k");
    Ok(true)
}

fn split18(node: &Node, graph: &mut Graph) -> bool {
    if node.attr("num_outputs").is_some() || slot(node, 1).is_some() {
        return false;
    }
    default_int(node, graph, "num_outputs", node.outputs().len() as i64)
}

fn batch14(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let [Some(x), Some(_), Some(_), Some(mean), Some(var)] = *node.inputs() else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "BatchNormalization requires exactly five present inputs; supply X, scale, B, mean and variance".into(),
        });
    };
    let outputs = node.outputs();
    if outputs.first().is_none_or(Option::is_none) || outputs.len() > 5 {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "BatchNormalization requires Y in output slot 1 and at most five legacy output slots; correct the source outputs".into(),
        });
    }
    if outputs.iter().skip(3).any(Option::is_some) {
        return Err(ConvertError::Adapter { node: node.name.clone(), message: "BatchNormalization training outputs 4 and 5 are unavailable at opset 14; omit those outputs or retain opset 13".into() });
    }
    for (index, (&output, input)) in outputs.iter().zip([x, mean, var]).enumerate() {
        let Some(shape) = output.and_then(|value| graph.value(value).tensor_shape()) else {
            continue;
        };
        let incompatible = (index != 0 && shape.len() != 1)
            || graph.value(input).tensor_shape().is_some_and(|expected| {
                expected.len() != shape.len()
                    || expected.iter().zip(shape).any(|(a, b)| {
                        matches!((a.as_static(), b.as_static()), (Some(a), Some(b)) if a != b)
                    })
            });
        if incompatible {
            return Err(ConvertError::Adapter {
                node: node.name.clone(),
                message: format!(
                    "BatchNormalization output slot {} has incompatible shape {shape:?}; match Y to X and each running statistic to its rank-one input, or retain opset 13",
                    index + 1
                ),
            });
        }
    }
    let training = outputs.len() == 5 || outputs.iter().skip(1).any(Option::is_some);
    let target_outputs = if training { 3 } else { 1 };
    if outputs.len() != target_outputs {
        let mut converted = outputs.to_vec();
        converted.resize(target_outputs, None);
        graph.set_node_outputs(node.id(), converted);
    }
    if training {
        graph
            .node_mut(node.id())
            .attributes_mut()
            .insert("training_mode".into(), Attribute::Int(1));
    }
    Ok(training || outputs.len() != target_outputs)
}

fn grid_sample20(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let Some(mode) = node.attr("mode") else {
        return Ok(false);
    };
    if let Attribute::Ref { name, .. } = mode {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: format!(
                "GridSample mode references function attribute {name}; bind a literal mode or retain opset 19 before upgrading"
            ),
        });
    }
    let Some(mode) = mode.as_str() else {
        return Ok(false);
    };
    let replacement = match mode {
        "bilinear" => "linear",
        "bicubic" => "cubic",
        _ => return Ok(false),
    };
    graph.node_mut(node.id()).attributes_mut().insert(
        "mode".into(),
        Attribute::String(replacement.as_bytes().to_vec()),
    );
    Ok(true)
}

fn group_norm21(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let Some(groups) = node.attr("num_groups").and_then(Attribute::as_int) else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "GroupNormalization 20 to 21 requires positive integer num_groups".into(),
        });
    };
    if groups <= 0 {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: format!("GroupNormalization num_groups={groups} must be positive"),
        });
    }
    let Some(data) = slot(node, 0) else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "GroupNormalization requires a present data input".into(),
        });
    };
    let dtype = graph.value(data).tensor_dtype().ok_or_else(|| ConvertError::Adapter {
        node: node.name.clone(), message: "GroupNormalization 20 to 21 requires a known data dtype to preserve stash precision".into(),
    })?;
    let channels = unknown_value(graph, DataType::Int64);
    let shape = helper(graph, "Shape", vec![Some(data)], channels);
    graph
        .node_mut(shape)
        .attributes_mut()
        .insert("start".into(), Attribute::Int(1));
    graph
        .node_mut(shape)
        .attributes_mut()
        .insert("end".into(), Attribute::Int(2));
    let groups = constant(graph, int_tensor(&[groups], false));
    let per_group = unknown_value(graph, DataType::Int64);
    helper(graph, "Div", vec![Some(channels), Some(groups)], per_group);
    let one = constant(graph, int_tensor(&[1], false));
    let expand_shape = unknown_value(graph, DataType::Int64);
    let concat = helper(
        graph,
        "Concat",
        vec![Some(one), Some(per_group)],
        expand_shape,
    );
    graph
        .node_mut(concat)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(0));
    let first_shape = constant(graph, int_tensor(&[-1, 1], false));
    let last_shape = constant(graph, int_tensor(&[-1], false));
    for index in [1, 2] {
        let Some(input) = slot(node, index) else {
            return Err(ConvertError::Adapter {
                node: node.name.clone(),
                message: format!("GroupNormalization 20 to 21 requires input {index} (scale/bias)"),
            });
        };
        let dtype = graph.value(input).dtype();
        let a = unknown_value(graph, dtype);
        let b = unknown_value(graph, dtype);
        let c = unknown_value(graph, dtype);
        helper(graph, "Reshape", vec![Some(input), Some(first_shape)], a);
        helper(graph, "Expand", vec![Some(a), Some(expand_shape)], b);
        helper(graph, "Reshape", vec![Some(b), Some(last_shape)], c);
        set_input(graph, node.id(), index, Some(c));
    }
    graph
        .node_mut(node.id())
        .attributes_mut()
        .insert("stash_type".into(), Attribute::Int(dtype as i64));
    Ok(true)
}

fn quantize19(node: &Node, graph: &Graph) -> Result<bool, ConvertError> {
    if let (Some(a), Some(b)) = (input_type(node, graph, 0), input_type(node, graph, 1))
        && a != b
    {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: format!(
                "QuantizeLinear opset 19 requires x and y_scale to share a dtype; got {a:?} and {b:?}"
            ),
        });
    }
    Ok(false)
}

fn hamming29(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let mut changed = false;
    for (name, value) in [
        ("alpha", (25.0f64 / 46.0) as f32),
        ("beta", (21.0f64 / 46.0) as f32),
    ] {
        if let Some(attribute) = node.attr(name) {
            if attribute
                .as_float()
                .is_none_or(|actual| actual.to_bits() != value.to_bits())
            {
                return Err(ConvertError::Adapter {
                    node: node.name.clone(),
                    message: format!(
                        "HammingWindow {name} is not defined before opset 29; remove it or use the legacy value {value}"
                    ),
                });
            }
        } else {
            graph
                .node_mut(node.id())
                .attributes_mut()
                .insert(name.into(), Attribute::Float(value));
            changed = true;
        }
    }
    Ok(changed)
}

fn linear_attention29(node: &Node, graph: &Graph) -> Result<bool, ConvertError> {
    for (index, expected) in [3, 3, 3, 4, 3].into_iter().enumerate() {
        let Some(value) = slot(node, index) else {
            continue;
        };
        let shape = graph.value(value).tensor_shape();
        let Some(shape) = shape.filter(|shape| shape.len() == expected) else {
            continue;
        };
        for (axis, dim) in shape.iter().enumerate().skip(2) {
            if matches!(dim, Dim::Static(0)) {
                return Err(ConvertError::Adapter {
                    node: node.name.clone(),
                    message: format!(
                        "LinearAttention input {index} has zero head width at axis {axis}; opset 29 requires positive widths; retain opset 28"
                    ),
                });
            }
        }
    }
    Ok(false)
}

fn mvn29(node: &Node, graph: &mut Graph) -> Result<bool, ConvertError> {
    let Some(input) = slot(node, 0) else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "MeanVarianceNormalization requires a present input".into(),
        });
    };
    let Some(output) = node.outputs().first().copied().flatten() else {
        return Err(ConvertError::Adapter {
            node: node.name.clone(),
            message: "MeanVarianceNormalization requires a present output".into(),
        });
    };
    let dtype = input_type(node, graph, 0).or_else(|| output_type(node, graph)).filter(|d| matches!(d, DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64))
        .ok_or_else(|| ConvertError::Adapter { node: node.name.clone(), message: "MeanVarianceNormalization 28 to 29 requires known float16, bfloat16, float32 or float64 data; annotate the input/output".into() })?;
    let axes = node
        .attr("axes")
        .map_or(Some(vec![0, 2, 3]), |a| a.as_ints().map(<[i64]>::to_vec))
        .ok_or_else(|| ConvertError::Adapter {
            node: node.name.clone(),
            message: "MeanVarianceNormalization axes must be an integer list".into(),
        })?;
    let axes = constant(graph, int_tensor(&axes, false));
    let two = constant(graph, scalar_tensor(dtype, 2.0).expect("floating dtype"));
    let epsilon = constant(graph, scalar_tensor(dtype, 1e-9).expect("floating dtype"));
    let new = |graph: &mut Graph| unknown_value(graph, dtype);
    let mean = new(graph);
    let squared = new(graph);
    let mean_squared = new(graph);
    let input_squared = new(graph);
    let variance = new(graph);
    let stddev = new(graph);
    let centered = new(graph);
    let denominator = new(graph);
    let reduce = |graph: &mut Graph, input, out| {
        let id = helper(graph, "ReduceMean", vec![Some(input), Some(axes)], out);
        graph
            .node_mut(id)
            .attributes_mut()
            .insert("keepdims".into(), Attribute::Int(1));
    };
    reduce(graph, input, mean);
    helper(graph, "Pow", vec![Some(mean), Some(two)], mean_squared);
    helper(graph, "Pow", vec![Some(input), Some(two)], input_squared);
    reduce(graph, input_squared, squared);
    helper(
        graph,
        "Sub",
        vec![Some(squared), Some(mean_squared)],
        variance,
    );
    helper(graph, "Sqrt", vec![Some(variance)], stddev);
    helper(graph, "Sub", vec![Some(input), Some(mean)], centered);
    helper(graph, "Add", vec![Some(stddev), Some(epsilon)], denominator);
    graph.node_mut(node.id()).set_op_type("Div");
    graph.set_node_inputs(node.id(), vec![Some(centered), Some(denominator)]);
    graph.set_node_outputs(node.id(), vec![Some(output)]);
    graph.node_mut(node.id()).attributes_mut().clear();
    Ok(true)
}
