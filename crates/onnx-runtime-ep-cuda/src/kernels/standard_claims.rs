//! Claim-time contracts for CUDA's constrained standard operators.
//!
//! These kernels intentionally cover only a subset of their ONNX dtype
//! matrices. Keep their placement checks in sync with those runtime limits so a
//! node is never claimed only to fail while constructing or executing a kernel.

use onnx_runtime_ir::modulo::ModMode;
use onnx_runtime_ir::qlinear_matmul::{ScaleSupport, ScaleType};
use onnx_runtime_ir::scatter::{ScatterReduction, validate_nd_index_type};
use onnx_runtime_ir::{Attribute, DataType, Node, Shape};

pub(crate) fn unsupported_reason_at_opset(
    node: &Node,
    opset: u64,
    input_shapes: &[Shape],
    input_dtypes: &[DataType],
    conv_transpose_contract: super::conv_transpose::Contract,
) -> Option<String> {
    if node.op_type == "MaxUnpool" {
        return onnx_runtime_ir::max_unpool::validate_claim(node, opset, input_dtypes).err();
    }
    let result = match node.op_type.as_str() {
        "Pad" => {
            return input_dtypes
                .first()
                .filter(|&&dtype| dtype != DataType::Undefined)
                .and_then(|&dtype| onnx_runtime_ir::pad::validate_dtype(dtype, opset).err());
        }
        "RNN" | "GRU" | "LSTM" => {
            return onnx_runtime_ep_api::rnn::unsupported_reason(node, input_dtypes);
        }
        "ScatterElements" | "ScatterND" => scatter(node, opset, input_dtypes),
        "GatherND" => gather_nd(node, opset, input_dtypes),
        "Mod"
            if matches!(
                conv_transpose_contract,
                super::conv_transpose::Contract::Standalone
            ) =>
        {
            mod_op(node, opset, input_dtypes)
        }
        "QuantizeLinear" | "DequantizeLinear" => {
            if matches!(
                conv_transpose_contract,
                super::conv_transpose::Contract::Standalone
            ) && let Some(result) =
                super::quantization::claim_int16(node, opset, input_shapes, input_dtypes)
            {
                return result
                    .err()
                    .map(|reason| format!("{}: {reason}", node.op_type));
            }
            return unsupported_reason(node, input_shapes, input_dtypes).or_else(|| {
                super::quantization::unsupported_reason(node, input_shapes, input_dtypes)
            });
        }
        "OneHot" => one_hot(node, opset, input_dtypes),
        "GridSample" => match conv_transpose_contract {
            super::conv_transpose::Contract::Standalone => {
                super::grid_sample::validate_claim(node, opset, input_shapes, input_dtypes)
            }
            super::conv_transpose::Contract::OrtPlugin => {
                grid_sample(node, input_shapes, input_dtypes)
            }
        },
        "QLinearMatMul" => qlinear_matmul(
            node,
            super::qlinear_matmul::scale_support(conv_transpose_contract),
            input_dtypes,
        ),
        "Dropout" => {
            onnx_runtime_ir::dropout::validate_claim(node, opset, input_shapes, input_dtypes)
        }
        "LpPool" => lp_pool(node, opset, input_dtypes),
        "EyeLike" => {
            onnx_runtime_ir::eye_like::validate_claim(node, opset, input_shapes, input_dtypes)
        }
        "ReverseSequence" => {
            return onnx_runtime_ep_api::reverse_sequence::unsupported_reason(
                node,
                opset,
                input_shapes,
                input_dtypes,
            );
        }
        "AveragePool" => {
            return super::pooling::validate_average_claim(node, opset, input_shapes, input_dtypes)
                .err()
                .map(|error| error.to_string());
        }
        "MaxPool" => {
            return onnx_runtime_ir::pooling::validate_dtype_at_opset(node, opset, input_dtypes)
                .err();
        }
        "ConvTranspose" => conv_transpose(
            node,
            opset,
            input_shapes,
            input_dtypes,
            conv_transpose_contract,
        ),
        "Celu"
            if matches!(
                conv_transpose_contract,
                super::conv_transpose::Contract::Standalone
            ) =>
        {
            required_arity(node, input_dtypes, 1, 1, 1)
                .and_then(|()| require_one_of(input_dtypes, 0, super::celu_dtypes(opset), "X"))
        }
        "DepthToSpace" | "SpaceToDepth"
            if matches!(
                conv_transpose_contract,
                super::conv_transpose::Contract::Standalone
            ) =>
        {
            onnx_runtime_ir::space_depth::SpaceDepth::validate_claim(
                node,
                opset,
                input_shapes,
                input_dtypes,
            )
        }
        "InstanceNormalization" => instance_normalization(node, opset, input_dtypes),
        "HannWindow" | "HammingWindow" | "BlackmanWindow" => window(node, opset, input_dtypes),
        "ReduceMax" | "ReduceMin" if input_dtypes.first() == Some(&DataType::Bool) => {
            super::reduce::require_bool_extrema_opset(opset)
        }
        _ => return unsupported_reason(node, input_shapes, input_dtypes),
    };
    result
        .err()
        .map(|reason| format!("{}: {reason}", node.op_type))
}

pub(crate) fn unsupported_reason(
    node: &Node,
    input_shapes: &[Shape],
    input_dtypes: &[DataType],
) -> Option<String> {
    let result = match node.op_type.as_str() {
        "RMSNormalization" => rms_normalization(node, input_dtypes),
        "RotaryEmbedding" => rotary_embedding(node, input_dtypes),
        "TopK" => topk(node, input_dtypes),
        "CumSum" => cumsum(node, input_dtypes),
        "Trilu" => trilu(node, input_dtypes),
        "Gather" => gather(node, input_dtypes),
        "GatherElements" => gather_elements(node, input_dtypes),
        "Where" => where_op(node, input_dtypes),
        "Expand" => expand(node, input_dtypes),
        "ConstantOfShape" => constant_of_shape(node, input_dtypes),
        "Gelu" => gelu(node, input_dtypes),
        "SpaceToDepth" => legacy_space_to_depth(node, input_dtypes),
        "ReduceProd" | "ReduceSumSquare" | "ReduceL1" | "ReduceL2" | "ReduceLogSum"
        | "ReduceLogSumExp" => reduce_float(node, input_dtypes),
        "Swish" | "ThresholdedRelu" => float_activation(node, input_dtypes),
        "Sum" | "Mean" => variadic_float(node, input_dtypes),
        "Mod" => legacy_mod(node, input_dtypes),
        "QuantizeLinear" => quantize_linear(node, input_dtypes),
        "DequantizeLinear" => dequantize_linear(node, input_dtypes),
        "DequantizePacked" => {
            onnx_runtime_ir::dequantize_packed::validate_claim(node, input_shapes, input_dtypes)
        }
        "NonZero" => nonzero(node, input_dtypes),
        "AffineGrid" => affine_grid(node, input_dtypes),
        "BatchNormalization" => batch_normalization(node, input_dtypes),
        "Compress" => compress(node, input_dtypes),
        "DynamicQuantizeLinear" => dynamic_quantize_linear(node, input_dtypes),
        "GlobalAveragePool" | "GlobalMaxPool" => global_pool(node, input_dtypes),
        "GlobalLpPool" => global_lp_pool(node, input_dtypes),
        "LpNormalization" => lp_normalization(node, input_dtypes),
        "GroupNormalization" => normalization(node, input_dtypes),
        "CenterCropPad" => center_crop_pad(node, input_dtypes),
        "Col2Im" => col2im(node, input_dtypes),
        "Resize" => resize(node, input_dtypes),
        _ => return None,
    };
    result
        .err()
        .map(|reason| format!("{}: {reason}", node.op_type))
}

const CUDA_FLOAT_DTYPES: &[DataType] = &[DataType::Float32, DataType::Float16, DataType::BFloat16];

fn affine_grid(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 2, 1, 1)?;
    super::data_transform::AffineGridDtype::from_theta(input_dtypes[0])?;
    require_dtype(input_dtypes, 1, DataType::Int64, "size")?;
    bool_attribute(node, "align_corners")
}

fn batch_normalization(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 5, 1, 1)?;
    require_one_of(input_dtypes, 0, CUDA_FLOAT_DTYPES, "X")?;
    for (index, name) in [(1, "scale"), (2, "B"), (3, "input_mean"), (4, "input_var")] {
        if input_dtypes[index] != input_dtypes[0] {
            return Err(format!(
                "input {index} ('{name}') dtype {:?} must match X dtype {:?}",
                input_dtypes[index], input_dtypes[0]
            ));
        }
    }
    match node.attr("training_mode") {
        None => Ok(()),
        Some(attribute) if attribute.as_int() == Some(0) => Ok(()),
        Some(_) => Err("attribute 'training_mode' must be 0".into()),
    }
}

fn compress(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 2, 1, 1)?;
    require_fixed_width(input_dtypes, 0, "input")?;
    require_dtype(input_dtypes, 1, DataType::Bool, "condition")
}

fn dynamic_quantize_linear(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 1, 3, 3)?;
    require_dtype(input_dtypes, 0, DataType::Float32, "X")
}

fn global_pool(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 1, 1, 1)?;
    require_one_of(input_dtypes, 0, CUDA_FLOAT_DTYPES, "X")
}

fn global_lp_pool(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    global_pool(node, input_dtypes)?;
    match node.attr("p") {
        None => Ok(()),
        Some(attribute) if matches!(attribute.as_int(), Some(value) if value > 0 && value <= i32::MAX as i64) => {
            Ok(())
        }
        Some(_) => Err("attribute 'p' must be a positive 32-bit integer".into()),
    }
}

fn lp_normalization(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    global_pool(node, input_dtypes)?;
    match node.attr("p") {
        None => Ok(()),
        Some(attribute) if matches!(attribute.as_int(), Some(1 | 2)) => Ok(()),
        Some(_) => Err("attribute 'p' must be 1 or 2".into()),
    }
}

fn normalization(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 3, 1, 1)?;
    require_one_of(input_dtypes, 0, CUDA_FLOAT_DTYPES, "X")?;
    if input_dtypes[1] != input_dtypes[0] || input_dtypes[2] != input_dtypes[0] {
        return Err("scale and bias dtypes must match X".into());
    }

    Ok(())
}

fn instance_normalization(
    node: &Node,
    opset: u64,
    input_dtypes: &[DataType],
) -> Result<(), String> {
    normalization(node, input_dtypes)?;
    if input_dtypes.first() == Some(&DataType::BFloat16) && opset < 22 {
        return Err(format!(
            "input 'X' dtype BFloat16 requires ONNX opset 22 or later; export this node at opset 22+, or use Float16 or Float32 at opset {opset}"
        ));
    }
    Ok(())
}

fn lp_pool(node: &Node, opset: u64, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 1, 1, 1)?;
    onnx_runtime_ir::lp_pool::validate_dtype(opset, input_dtypes[0])
}

fn center_crop_pad(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 2, 1, 1)?;
    require_fixed_width(input_dtypes, 0, "input")?;
    require_dtype(input_dtypes, 1, DataType::Int64, "shape")
}

fn col2im(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 3, 1, 1)?;
    require_one_of(input_dtypes, 0, CUDA_FLOAT_DTYPES, "input")?;
    require_dtype(input_dtypes, 1, DataType::Int64, "image_shape")?;
    require_dtype(input_dtypes, 2, DataType::Int64, "block_shape")
}

fn qlinear_matmul(
    node: &Node,
    scale_support: ScaleSupport,
    input_dtypes: &[DataType],
) -> Result<(), String> {
    required_arity(node, input_dtypes, 8, 1, 1)?;
    for (index, name) in [(0, "A"), (3, "B"), (7, "y_zero_point")] {
        require_one_of(
            input_dtypes,
            index,
            &[DataType::Int8, DataType::Uint8],
            name,
        )?;
    }

    ScaleType::resolve(
        scale_support,
        input_dtypes[1],
        input_dtypes[4],
        input_dtypes[6],
    )?;
    if input_dtypes[2] != input_dtypes[0] {
        return Err("a_zero_point dtype must match A".into());
    }
    if input_dtypes[5] != input_dtypes[3] {
        return Err("b_zero_point dtype must match B".into());
    }
    Ok(())
}

fn conv_transpose(
    node: &Node,
    opset: u64,
    input_shapes: &[Shape],
    input_dtypes: &[DataType],
    contract: super::conv_transpose::Contract,
) -> Result<(), String> {
    if !(2..=3).contains(&node.inputs().len()) || node.outputs().len() != 1 {
        return Err("requires X, W, optional B, and one output".into());
    }
    metadata_arity(node, input_dtypes)?;
    if node.inputs().iter().any(Option::is_none) {
        return Err("all declared inputs must be present".into());
    }
    match contract {
        super::conv_transpose::Contract::Standalone => {
            super::conv_transpose::storage(input_dtypes[0], opset)?;
        }
        super::conv_transpose::Contract::OrtPlugin => {
            require_one_of(input_dtypes, 0, CUDA_FLOAT_DTYPES, "X")?;
        }
    }
    if input_dtypes[1] != input_dtypes[0]
        || input_dtypes
            .get(2)
            .is_some_and(|dtype| *dtype != input_dtypes[0])
    {
        return Err("W and optional B must match X dtype".into());
    }
    match contract {
        super::conv_transpose::Contract::Standalone => {
            super::conv_transpose::validate_claim(node, input_shapes)
                .map_err(|error| error.to_string())
        }
        super::conv_transpose::Contract::OrtPlugin => {
            super::conv_transpose_ort::reject_deferred(node).map_err(|error| error.to_string())?;
            require_input_rank(input_shapes, 0, &[3, 4], "X")
        }
    }
}

fn grid_sample(
    node: &Node,
    input_shapes: &[Shape],
    input_dtypes: &[DataType],
) -> Result<(), String> {
    required_arity(node, input_dtypes, 2, 1, 1)?;
    require_one_of(input_dtypes, 0, CUDA_FLOAT_DTYPES, "X")?;
    if input_dtypes[1] != input_dtypes[0] {
        return Err("grid dtype must match X".into());
    }
    match node
        .attr("mode")
        .and_then(Attribute::as_str)
        .unwrap_or("linear")
    {
        "linear" | "bilinear" | "nearest" => {}
        value => return Err(format!("mode {value:?} is deferred")),
    }
    match node
        .attr("padding_mode")
        .and_then(Attribute::as_str)
        .unwrap_or("zeros")
    {
        "zeros" | "border" | "reflection" => {}
        value => return Err(format!("padding_mode {value:?} unsupported")),
    }
    match node.attr("align_corners").and_then(Attribute::as_int) {
        None | Some(0 | 1) => {}
        Some(_) => return Err("align_corners must be 0 or 1".into()),
    }
    require_input_rank(input_shapes, 0, &[4], "X")
}

fn require_input_rank(
    input_shapes: &[Shape],
    index: usize,
    supported_ranks: &[usize],
    name: &str,
) -> Result<(), String> {
    let rank = input_shapes
        .get(index)
        .ok_or_else(|| format!("missing shape metadata for input {index} ('{name}')"))?
        .len();
    if supported_ranks.contains(&rank) {
        Ok(())
    } else {
        Err(format!(
            "input {index} ('{name}') rank {rank} unsupported; expected one of {supported_ranks:?}"
        ))
    }
}

fn resize(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    if node.outputs().len() != 1 || node.inputs().is_empty() || node.inputs().len() > 4 {
        return Err("requires 1..=4 inputs and exactly 1 output".into());
    }
    metadata_arity(node, input_dtypes)?;
    if node.inputs()[0].is_none() {
        return Err("requires present data input".into());
    }
    const RESIZE_DTYPES: &[DataType] = &[
        DataType::Float32,
        DataType::Float16,
        DataType::BFloat16,
        DataType::Float64,
    ];
    require_one_of(input_dtypes, 0, RESIZE_DTYPES, "X")?;
    match node.attr("mode").and_then(Attribute::as_str) {
        None | Some("nearest" | "linear" | "cubic") => {}
        Some(value) => {
            return Err(format!(
                "mode {value:?} unsupported; expected nearest, linear, or cubic"
            ));
        }
    }
    if let Some(value) = node
        .attr("coordinate_transformation_mode")
        .and_then(Attribute::as_str)
    {
        super::resize::CoordinateMode::parse(value)?;
    }
    match node.attr("nearest_mode").and_then(Attribute::as_str) {
        None | Some("round_prefer_floor" | "round_prefer_ceil" | "floor" | "ceil") => {}
        Some(value) => return Err(format!("nearest_mode {value:?} unsupported")),
    }
    bool_attribute(node, "antialias")?;
    bool_attribute(node, "exclude_outside")?;
    match node
        .attr("keep_aspect_ratio_policy")
        .and_then(Attribute::as_str)
    {
        None | Some("stretch" | "not_larger" | "not_smaller") => {}
        Some(value) => return Err(format!("keep_aspect_ratio_policy {value:?} unsupported")),
    }
    if node.inputs().len() == 2 {
        if node.inputs()[1].is_none() {
            return Err("opset-10 form requires a present scales input".into());
        }
        return require_dtype(input_dtypes, 1, DataType::Float32, "scales");
    }
    if node.inputs().get(1).is_some_and(Option::is_some) {
        require_one_of(input_dtypes, 1, RESIZE_DTYPES, "roi")?;
    }
    let scales_present = node.inputs().get(2).is_some_and(Option::is_some);
    let sizes_present = node.inputs().get(3).is_some_and(Option::is_some);
    if !scales_present && !sizes_present {
        return Err("requires a present scales or sizes input".into());
    }
    if scales_present {
        require_dtype(input_dtypes, 2, DataType::Float32, "scales")?;
    }
    if sizes_present {
        require_dtype(input_dtypes, 3, DataType::Int64, "sizes")?;
    }
    Ok(())
}

fn quantize_linear(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, node.inputs().len(), 1, 1)?;
    if !(2..=3).contains(&node.inputs().len()) {
        return Err("requires 2 or 3 inputs".into());
    }
    require_dtype(input_dtypes, 0, DataType::Float32, "x")?;
    require_dtype(input_dtypes, 1, DataType::Float32, "scale")?;
    if input_dtypes.len() == 3 {
        require_one_of(
            input_dtypes,
            2,
            &[DataType::Int8, DataType::Uint8],
            "zero_point",
        )?;
    }
    Ok(())
}

fn dequantize_linear(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    if !(2..=3).contains(&node.inputs().len())
        || node.inputs()[..2].iter().any(Option::is_none)
        || !matches!(node.outputs(), [Some(_)])
    {
        return Err(format!(
            "requires x, scale, optional zero_point, and one present output; got input slots {:?} and output slots {:?}",
            node.inputs(),
            node.outputs()
        ));
    }
    // Some placement callers compact missing trailing inputs out of metadata.
    if node.inputs().get(2) != Some(&None) || input_dtypes.len() != 2 {
        metadata_arity(node, input_dtypes)?;
    }
    require_one_of(
        input_dtypes,
        0,
        &[
            DataType::Int8,
            DataType::Uint8,
            DataType::Int4,
            DataType::Uint4,
        ],
        "x",
    )?;
    require_dtype(input_dtypes, 1, DataType::Float32, "scale")?;
    if node.inputs().get(2).is_some_and(Option::is_some) && input_dtypes[2] != input_dtypes[0] {
        return Err("zero_point dtype must match x".into());
    }
    Ok(())
}

fn nonzero(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 1, 1, 1)?;
    require_one_of(
        input_dtypes,
        0,
        &[
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Bool,
        ],
        "X",
    )
}

fn required_arity(
    node: &Node,
    input_dtypes: &[DataType],
    inputs: usize,
    min_outputs: usize,
    max_outputs: usize,
) -> Result<(), String> {
    if node.inputs().len() != inputs
        || !(min_outputs..=max_outputs).contains(&node.outputs().len())
        || node.inputs().iter().any(Option::is_none)
    {
        return Err(format!(
            "requires {inputs} present inputs and {min_outputs}..={max_outputs} outputs, got {} inputs and {} outputs",
            node.inputs().len(),
            node.outputs().len()
        ));
    }
    metadata_arity(node, input_dtypes)
}

fn metadata_arity(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    if input_dtypes.len() != node.inputs().len() {
        return Err(format!(
            "claim dtype metadata covers {} inputs, expected {}",
            input_dtypes.len(),
            node.inputs().len()
        ));
    }
    Ok(())
}

fn require_dtype(
    input_dtypes: &[DataType],
    index: usize,
    expected: DataType,
    name: &str,
) -> Result<(), String> {
    let got = input_dtypes[index];
    if got != expected {
        return Err(format!(
            "input {index} ('{name}') dtype {got:?} unsupported; expected {expected:?}"
        ));
    }
    Ok(())
}

fn require_one_of(
    input_dtypes: &[DataType],
    index: usize,
    expected: &[DataType],
    name: &str,
) -> Result<(), String> {
    let got = input_dtypes[index];
    if !expected.contains(&got) {
        return Err(format!(
            "input {index} ('{name}') dtype {got:?} unsupported; expected one of {expected:?}"
        ));
    }
    Ok(())
}

fn require_fixed_width(input_dtypes: &[DataType], index: usize, name: &str) -> Result<(), String> {
    let got = input_dtypes[index];
    if got.byte_size() == 0 {
        return Err(format!(
            "input {index} ('{name}') dtype {got:?} is packed or variable-width"
        ));
    }
    Ok(())
}

fn bool_attribute(node: &Node, name: &str) -> Result<(), String> {
    let Some(attribute) = node.attr(name) else {
        return Ok(());
    };
    match attribute.as_int() {
        Some(0 | 1) => Ok(()),
        _ => Err(format!("attribute '{name}' must be 0 or 1")),
    }
}

fn rms_normalization(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 2, 1, 2)?;
    require_one_of(
        input_dtypes,
        0,
        &[DataType::Float16, DataType::BFloat16, DataType::Float32],
        "X",
    )?;
    require_one_of(
        input_dtypes,
        1,
        &[DataType::Float16, DataType::BFloat16, DataType::Float32],
        "scale",
    )?;
    if input_dtypes[0] == DataType::Float32 && input_dtypes[1] != DataType::Float32 {
        return Err("f32 X requires f32 scale".into());
    }

    if input_dtypes[0] != DataType::Float32
        && input_dtypes[1] != DataType::Float32
        && input_dtypes[1] != input_dtypes[0]
    {
        return Err("f16/bf16 X requires matching storage dtype or f32 scale".into());
    }

    match node.attr("stash_type") {
        None => Ok(()),
        Some(attribute) if matches!(attribute.as_int(), Some(1 | 10 | 11 | 16)) => Ok(()),
        Some(attribute) => Err(format!(
            "attribute 'stash_type' must be FLOAT (1), FLOAT16 (10), DOUBLE (11), or BFLOAT16 (16), got {:?}",
            attribute.as_int()
        )),
    }
}

fn rotary_embedding(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    if !(3..=4).contains(&node.inputs().len())
        || node.outputs().len() != 1
        || node.inputs()[..3].iter().any(Option::is_none)
    {
        return Err(format!(
            "requires 3-4 inputs with X/cos_cache/sin_cache present and 1 output, got {} inputs and {} outputs",
            node.inputs().len(),
            node.outputs().len()
        ));
    }
    metadata_arity(node, input_dtypes)?;
    require_one_of(
        input_dtypes,
        0,
        &[DataType::Float16, DataType::BFloat16, DataType::Float32],
        "X",
    )?;
    for (index, name) in [(1, "cos_cache"), (2, "sin_cache")] {
        if input_dtypes[index] != input_dtypes[0] {
            return Err(format!(
                "input {index} ('{name}') dtype {:?} must match X dtype {:?}",
                input_dtypes[index], input_dtypes[0]
            ));
        }
    }
    if node.inputs().get(3).is_some_and(Option::is_some) {
        require_dtype(input_dtypes, 3, DataType::Int64, "position_ids")?;
    }
    bool_attribute(node, "interleaved")?;
    for name in ["num_heads", "rotary_embedding_dim"] {
        if node
            .attr(name)
            .is_some_and(|attribute| !matches!(attribute.as_int(), Some(value) if value >= 0))
        {
            return Err(format!("attribute '{name}' must be a non-negative integer"));
        }
    }
    Ok(())
}

fn topk(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 2, 2, 2)?;
    require_one_of(input_dtypes, 0, super::topk::TOPK_VALUE_DTYPES, "X")?;
    require_dtype(input_dtypes, 1, DataType::Int64, "K")?;
    bool_attribute(node, "largest")?;
    bool_attribute(node, "sorted")
}

fn cumsum(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 2, 1, 1)?;
    require_one_of(input_dtypes, 0, &[DataType::Float32, DataType::Int64], "X")?;
    require_dtype(input_dtypes, 1, DataType::Int64, "axis")?;
    bool_attribute(node, "exclusive")?;
    bool_attribute(node, "reverse")
}

fn trilu(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    if !(1..=2).contains(&node.inputs().len())
        || node.outputs().len() != 1
        || node.inputs().first().is_none_or(Option::is_none)
    {
        return Err(format!(
            "requires 1-2 inputs with the matrix present and 1 output, got {} inputs and {} outputs",
            node.inputs().len(),
            node.outputs().len()
        ));
    }
    metadata_arity(node, input_dtypes)?;
    require_fixed_width(input_dtypes, 0, "input")?;
    if node.inputs().get(1).is_some_and(Option::is_some) {
        require_dtype(input_dtypes, 1, DataType::Int64, "k")?;
    }
    bool_attribute(node, "upper")
}

fn gather(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 2, 1, 1)?;
    require_fixed_width(input_dtypes, 0, "data")?;
    require_one_of(
        input_dtypes,
        1,
        &[DataType::Int32, DataType::Int64],
        "indices",
    )
}

fn gather_elements(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 2, 1, 1)?;
    require_fixed_width(input_dtypes, 0, "data")?;
    require_dtype(input_dtypes, 1, DataType::Int64, "indices")
}

fn gather_nd(node: &Node, opset: u64, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 2, 1, 1)?;
    require_fixed_width(input_dtypes, 0, "data")?;
    validate_nd_index_type("GatherND", opset, input_dtypes[1])?;
    if node
        .attr("batch_dims")
        .is_some_and(|attribute| !matches!(attribute.as_int(), Some(value) if value >= 0))
    {
        return Err("attribute 'batch_dims' must be a non-negative integer".into());
    }
    Ok(())
}

fn legacy_space_to_depth(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 1, 1, 1)?;
    require_fixed_width(input_dtypes, 0, "input")?;
    if !matches!(node.attr("blocksize").and_then(Attribute::as_int), Some(value) if value > 0) {
        return Err("attribute 'blocksize' must be a positive integer".into());
    }
    Ok(())
}

fn scatter(node: &Node, opset: u64, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 3, 1, 1)?;
    require_one_of(
        input_dtypes,
        0,
        &[
            DataType::Float16,
            DataType::Float32,
            DataType::BFloat16,
            DataType::Int64,
        ],
        "data",
    )?;
    if node.op_type == "ScatterND" {
        validate_nd_index_type("ScatterND", opset, input_dtypes[1])?;
    } else {
        require_one_of(
            input_dtypes,
            1,
            &[DataType::Int32, DataType::Int64],
            "indices",
        )?;
    }
    require_dtype(input_dtypes, 2, input_dtypes[0], "updates")?;
    ScatterReduction::parse(node, opset).map(|_| ())
}

fn window(node: &Node, opset: u64, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 1, 1, 1)?;
    require_dtype(input_dtypes, 0, DataType::Int64, "size")?;
    bool_attribute(node, "periodic")?;
    if node.op_type == "HammingWindow" {
        onnx_runtime_ep_api::window::parse_hamming_coeffs(node, opset).map_err(|reason| {
            reason
                .strip_prefix("HammingWindow: ")
                .unwrap_or(&reason)
                .to_string()
        })?;
    }
    if let Some(attribute) = node.attr("output_datatype") {
        let value = attribute
            .as_int()
            .ok_or_else(|| "attribute 'output_datatype' must be an integer".to_string())?;
        let value = i32::try_from(value)
            .map_err(|_| format!("attribute 'output_datatype' value {value} is invalid"))?;
        let dtype = DataType::from_onnx(value)
            .ok_or_else(|| format!("attribute 'output_datatype' value {value} is invalid"))?;
        if !matches!(
            dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
        ) {
            return Err(format!(
                "attribute 'output_datatype' selects unsupported {dtype:?}"
            ));
        }
    }
    Ok(())
}

fn where_op(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 3, 1, 1)?;
    require_dtype(input_dtypes, 0, DataType::Bool, "condition")?;
    require_fixed_width(input_dtypes, 1, "X")?;
    require_dtype(input_dtypes, 2, input_dtypes[1], "Y")
}

fn expand(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 2, 1, 1)?;
    require_fixed_width(input_dtypes, 0, "input")?;
    require_dtype(input_dtypes, 1, DataType::Int64, "shape")
}

fn constant_of_shape(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 1, 1, 1)?;
    require_dtype(input_dtypes, 0, DataType::Int64, "input")?;
    let Some(attribute) = node.attr("value") else {
        return Ok(());
    };
    let Attribute::Tensor(tensor) = attribute else {
        return Err("attribute 'value' must be a tensor".into());
    };
    if tensor.numel() != 1 {
        return Err("attribute 'value' must contain exactly one element".into());
    }
    if tensor.dtype.is_float() || tensor.dtype.is_int() || tensor.dtype == DataType::Bool {
        Ok(())
    } else {
        Err(format!(
            "attribute 'value' dtype {:?} unsupported; expected numeric or bool",
            tensor.dtype
        ))
    }
}

fn gelu(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 1, 1, 1)?;
    super::elementwise::StandardGeluFactory::validate(node, input_dtypes[0])
        .map_err(|error| error.to_string())
}

fn one_hot(node: &Node, opset: u64, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 3, 1, 1)?;
    require_one_of(
        input_dtypes,
        0,
        &[DataType::Int32, DataType::Int64],
        "indices",
    )?;
    require_one_of(
        input_dtypes,
        1,
        &[DataType::Int32, DataType::Int64],
        "depth",
    )?;
    require_fixed_width(input_dtypes, 2, "values")?;
    onnx_runtime_ep_api::one_hot::validate_values_dtype(opset, input_dtypes)
}

/// `ReduceProd`/`ReduceSumSquare`/`ReduceL1`/`ReduceL2`/`ReduceLogSum`/
/// `ReduceLogSumExp`: floating-point block reductions with f32 accumulation and
/// an optional opset-18 int32/int64 `axes` input.
fn reduce_float(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    if !(1..=2).contains(&node.inputs().len())
        || node.outputs().len() != 1
        || node.inputs().first().is_none_or(Option::is_none)
    {
        return Err(format!(
            "requires 1-2 inputs with data present and 1 output, got {} inputs and {} outputs",
            node.inputs().len(),
            node.outputs().len()
        ));
    }
    metadata_arity(node, input_dtypes)?;
    require_one_of(
        input_dtypes,
        0,
        &[DataType::Float16, DataType::Float32, DataType::BFloat16],
        "data",
    )?;
    if node.inputs().get(1).is_some_and(Option::is_some) {
        require_one_of(input_dtypes, 1, &[DataType::Int32, DataType::Int64], "axes")?;
    }
    bool_attribute(node, "keepdims")?;
    bool_attribute(node, "noop_with_empty_axes")
}

/// `Swish`/`ThresholdedRelu`: single float input activations (f32/f16/bf16).
fn float_activation(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 1, 1, 1)?;
    require_one_of(
        input_dtypes,
        0,
        &[DataType::Float16, DataType::Float32, DataType::BFloat16],
        "X",
    )
}

/// `Sum`/`Mean`: variadic float inputs (f32/f16/bf16), all sharing one dtype.
fn variadic_float(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    if node.inputs().is_empty()
        || node.outputs().len() != 1
        || node.inputs().iter().any(Option::is_none)
    {
        return Err(format!(
            "requires 1+ present inputs and 1 output, got {} inputs and {} outputs",
            node.inputs().len(),
            node.outputs().len()
        ));
    }
    metadata_arity(node, input_dtypes)?;
    for index in 0..input_dtypes.len() {
        require_one_of(
            input_dtypes,
            index,
            &[DataType::Float16, DataType::Float32, DataType::BFloat16],
            "input",
        )?;
        if input_dtypes[index] != input_dtypes[0] {
            return Err(format!(
                "input {index} dtype {:?} must match input 0 dtype {:?}",
                input_dtypes[index], input_dtypes[0]
            ));
        }
    }
    Ok(())
}

fn mod_op(node: &Node, opset: u64, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 2, 1, 1)?;
    require_dtype(input_dtypes, 1, input_dtypes[0], "B")?;
    super::mod_op::entry_for(input_dtypes[0], opset, ModMode::parse(node)?)?;
    Ok(())
}

fn legacy_mod(node: &Node, input_dtypes: &[DataType]) -> Result<(), String> {
    required_arity(node, input_dtypes, 2, 1, 1)?;
    require_one_of(input_dtypes, 0, super::mod_op::LEGACY_DTYPES, "A")?;
    require_dtype(input_dtypes, 1, input_dtypes[0], "B")?;
    let mode = ModMode::parse(node).map_err(|_| "attribute 'fmod' must be 0 or 1")?;
    if input_dtypes[0] == DataType::Float32 && mode == ModMode::Floor {
        return Err("Float32 Mod requires fmod=1".into());
    }
    Ok(())
}

#[cfg(test)]
mod linear_quantization_tests {
    use super::super::conv_transpose::Contract::{OrtPlugin, Standalone};
    use super::*;
    use onnx_runtime_ir::{Dim, NodeId, ValueId};

    fn node(op: &str, zp: Option<ValueId>) -> Node {
        Node::new(
            NodeId(0),
            op,
            vec![Some(ValueId(0)), Some(ValueId(1)), zp],
            vec![ValueId(3)],
        )
    }

    #[test]
    fn int16_codes_are_admitted_for_standalone_revision_compatible_forms() {
        for code in [DataType::Int16, DataType::Uint16] {
            for (op, dtypes) in [
                (
                    "QuantizeLinear",
                    [DataType::Float32, DataType::Float32, code],
                ),
                ("DequantizeLinear", [code, DataType::Float32, code]),
            ] {
                let node = node(op, Some(ValueId(2)));
                let shapes = [vec![Dim::Static(2)], vec![], vec![]];
                for opset in [10, 13, 19, 20, 21] {
                    assert!(
                        unsupported_reason_at_opset(&node, opset, &shapes, &dtypes, Standalone)
                            .is_none()
                    );
                    assert!(
                        unsupported_reason_at_opset(&node, opset, &shapes, &dtypes, OrtPlugin)
                            .is_some()
                    );
                }
                let per_axis = vec![vec![Dim::Static(2)]; 3];
                assert!(
                    unsupported_reason_at_opset(&node, 10, &per_axis, &dtypes, Standalone)
                        .is_some_and(|reason| reason.contains("requires a scalar scale"))
                );
                let mut half_types = dtypes;
                half_types[1] = DataType::Float16;
                if op == "QuantizeLinear" {
                    half_types[0] = DataType::Float16;
                }
                assert!(
                    unsupported_reason_at_opset(&node, 13, &shapes, &half_types, Standalone)
                        .is_some_and(|reason| reason.contains("FLOAT scale"))
                );
                assert!(
                    unsupported_reason_at_opset(&node, 19, &shapes, &half_types, Standalone)
                        .is_none()
                );
                let mut newer = node;
                let attr = if op == "QuantizeLinear" {
                    "precision"
                } else {
                    "output_dtype"
                };
                newer
                    .attributes
                    .insert(attr.into(), Attribute::Int(DataType::Float16 as i64));
                assert!(
                    unsupported_reason_at_opset(&newer, 21, &shapes, &dtypes, Standalone)
                        .is_some_and(|reason| reason
                            == format!("{op}: {attr} requires opset 23 or later (got 21)"))
                );
                assert!(
                    unsupported_reason_at_opset(&newer, 23, &shapes, &dtypes, Standalone).is_none()
                );
            }

            // Legacy placement does not inspect the Q output attribute; its
            // shipped descriptor rejects that output at the ABI boundary.
            let mut q = Node::new(
                NodeId(0),
                "QuantizeLinear",
                vec![Some(ValueId(0)), Some(ValueId(1))],
                vec![ValueId(3)],
            );
            q.attributes
                .insert("output_dtype".into(), Attribute::Int(code as i64));
            let shapes = [vec![Dim::Static(2)], vec![Dim::Static(2)]];
            let dtypes = [DataType::Float32, DataType::Float32];
            assert!(unsupported_reason_at_opset(&q, 21, &shapes, &dtypes, Standalone).is_none());
            assert!(
                unsupported_reason_at_opset(&q, 20, &shapes, &dtypes, Standalone)
                    .is_some_and(|reason| reason.contains("output_dtype requires opset 21"))
            );
            assert_eq!(
                unsupported_reason_at_opset(&q, 21, &shapes, &dtypes, OrtPlugin).as_deref(),
                Some("QuantizeLinear CUDA coverage requires a scalar scale")
            );
            assert!(
                !super::super::cuda_supported_dtypes_for_op("QuantizeLinear", "").contains(&code)
            );
            assert!(
                !super::super::cuda_supported_dtypes_for_op("DequantizeLinear", "").contains(&code)
            );
        }
    }

    #[test]
    fn legacy_qdq_preserves_scalar_and_blocked_claims_and_rejections() {
        let q = node("QuantizeLinear", Some(ValueId(2)));
        let q_types = [DataType::Float32, DataType::Float32, DataType::Uint8];
        let scalar = [vec![Dim::Static(2)], vec![], vec![]];
        let axis = [
            vec![Dim::Static(2)],
            vec![Dim::Static(2)],
            vec![Dim::Static(2)],
        ];
        let mut dq = node("DequantizeLinear", None);
        dq.attributes.insert("block_size".into(), Attribute::Int(2));
        let blocked = [vec![Dim::Static(4)], vec![Dim::Static(2)]];
        let dq_types = [DataType::Int4, DataType::Float32];
        for native in [OrtPlugin, Standalone] {
            assert!(unsupported_reason_at_opset(&q, 21, &scalar, &q_types, native).is_none());
            assert_eq!(
                unsupported_reason_at_opset(&q, 21, &axis, &q_types, native).as_deref(),
                Some("QuantizeLinear CUDA coverage requires a scalar scale")
            );
            assert!(unsupported_reason_at_opset(&dq, 21, &blocked, &dq_types, native).is_none());
            let mut half_output = dq.clone();
            half_output
                .attributes
                .insert("output_dtype".into(), Attribute::Int(10));
            assert_eq!(
                unsupported_reason_at_opset(&half_output, 23, &blocked, &dq_types, native)
                    .as_deref(),
                Some("DequantizeLinear CUDA supports Float32 scale and output")
            );
        }
    }

    #[test]
    fn hamming_window_enforces_opset17_vs_opset29_alpha_beta_contract() {
        let mut h = Node::new(
            NodeId(0),
            "HammingWindow",
            vec![Some(ValueId(0))],
            vec![ValueId(1)],
        );
        let dtypes = [DataType::Int64];
        let shapes = [vec![]];
        assert!(unsupported_reason_at_opset(&h, 17, &shapes, &dtypes, Standalone).is_none());
        assert!(unsupported_reason_at_opset(&h, 28, &shapes, &dtypes, Standalone).is_none());
        assert!(unsupported_reason_at_opset(&h, 29, &shapes, &dtypes, Standalone).is_none());

        h.attributes.insert("alpha".into(), Attribute::Float(0.54));
        h.attributes.insert("beta".into(), Attribute::Float(0.46));
        let reason_old = unsupported_reason_at_opset(&h, 28, &shapes, &dtypes, Standalone)
            .expect("opset < 29 must reject HammingWindow alpha/beta");
        assert!(reason_old.contains("opset 29"), "{reason_old}");
        assert!(
            !reason_old.starts_with("HammingWindow: HammingWindow:"),
            "{reason_old}"
        );
        assert!(
            unsupported_reason_at_opset(&h, 29, &shapes, &dtypes, Standalone).is_none(),
            "opset 29 must admit float alpha/beta"
        );

        h.attributes.insert("alpha".into(), Attribute::Int(1));
        let reason_bad_type = unsupported_reason_at_opset(&h, 29, &shapes, &dtypes, Standalone)
            .expect("opset 29 must reject non-float alpha");
        assert!(reason_bad_type.contains("float"), "{reason_bad_type}");
    }
}
