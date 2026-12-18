//! Shared frozen `pkg.nxrt._private::IndexShare` v1 contract for selected-token attention.

use std::borrow::Cow;

use nxrt_ep_api::EpError;
use nxrt_ir::{DataType, Node, Shape};

pub const OP: &str = "IndexShare";
pub const INPUT_NAMES: [&str; 7] = [
    "query",
    "key",
    "value",
    "past_key",
    "past_value",
    "selected_indices",
    "attention_bias",
];

#[derive(Clone, Copy)]
pub struct Attributes {
    pub num_heads: usize,
    pub kv_num_heads: usize,
    pub scale: Option<f32>,
}

/// Check the frozen v1 contract against the positional input metadata.
pub fn unsupported_reason(
    node: &Node,
    shapes: &[Shape],
    input_dtypes: &[DataType],
) -> Option<Cow<'static, str>> {
    parse_frozen_attributes(node)
        .and_then(|attrs| validate_claim_metadata(node, shapes, input_dtypes, attrs))
        .err()
        .map(|reason| Cow::Owned(EpError::KernelFailed(format!("{OP}: {reason}")).to_string()))
}

/// Validate the full frozen v1 attribute set, then resolve execution defaults.
pub fn parse_frozen_attributes(node: &Node) -> Result<Attributes, String> {
    for name in node.attributes.keys() {
        if !matches!(name.as_str(), "num_heads" | "kv_num_heads" | "scale") {
            return Err(format!(
                "attribute '{name}' is not part of the frozen v1 ABI"
            ));
        }
    }
    parse_attributes(node)
}

/// Resolve the attributes consumed by the kernel without checking the node's other attributes.
pub fn parse_attributes(node: &Node) -> Result<Attributes, String> {
    let num_heads = required_positive_int(node, "num_heads")?;
    let kv_num_heads = optional_positive_int(node, "kv_num_heads")?.unwrap_or(num_heads);
    if num_heads % kv_num_heads != 0 {
        return Err(format!(
            "num_heads {num_heads} must be a multiple of kv_num_heads {kv_num_heads}"
        ));
    }
    let scale = node
        .attr("scale")
        .map(|attribute| {
            attribute
                .as_float()
                .ok_or("attribute 'scale' must be a float")
        })
        .transpose()?;
    if scale.is_some_and(|scale| !scale.is_finite() || scale <= 0.0) {
        return Err("attribute 'scale' must be finite and > 0".into());
    }
    Ok(Attributes {
        num_heads,
        kv_num_heads,
        scale,
    })
}

fn validate_claim_metadata(
    node: &Node,
    shapes: &[Shape],
    dtypes: &[DataType],
    attrs: Attributes,
) -> std::result::Result<(), String> {
    if !(6..=7).contains(&node.inputs().len()) {
        return Err(format!(
            "expected 6 or 7 positional inputs, got {}",
            node.inputs().len()
        ));
    }
    if !matches!(node.outputs().len(), 1 | 3) {
        return Err(format!(
            "expected 1 output or 3 outputs, got {}",
            node.outputs().len()
        ));
    }
    if shapes.len() != node.inputs().len() || dtypes.len() != node.inputs().len() {
        return Err(format!(
            "claim metadata must cover all {} positional inputs",
            node.inputs().len()
        ));
    }
    for &index in &[0, 1, 2, 5] {
        if node.inputs()[index].is_none() {
            return Err(format!(
                "required input {index} ('{}') is omitted",
                INPUT_NAMES[index]
            ));
        }
    }
    if node.inputs()[3].is_some() != node.inputs()[4].is_some() {
        return Err("past_key and past_value must be provided together".into());
    }
    for index in 0..node.inputs().len() {
        if node.inputs()[index].is_none() {
            if dtypes[index] != DataType::Undefined {
                return Err(format!(
                    "omitted input {index} ('{}') must use dtype Undefined",
                    INPUT_NAMES[index]
                ));
            }
            continue;
        }
        let valid = if index == 5 {
            matches!(dtypes[index], DataType::Int32 | DataType::Int64)
        } else {
            is_supported_float(dtypes[index])
        };
        if !valid {
            return Err(format!(
                "input {index} ('{}') dtype {:?} unsupported",
                INPUT_NAMES[index], dtypes[index]
            ));
        }
    }
    for &index in &[0, 1, 2, 5] {
        if shapes[index].len() != 4 {
            return Err(format!(
                "input {index} ('{}') rank {} unsupported; expected 4",
                INPUT_NAMES[index],
                shapes[index].len()
            ));
        }
    }
    for index in [3, 4] {
        if node.inputs()[index].is_some() && shapes[index].len() != 4 {
            return Err(format!(
                "input {index} ('{}') rank {} unsupported; expected 4",
                INPUT_NAMES[index],
                shapes[index].len()
            ));
        }
    }
    if node.inputs().get(6).is_some_and(Option::is_some) && shapes[6].len() > 4 {
        return Err(format!(
            "input 6 ('attention_bias') rank {} unsupported; expected at most 4",
            shapes[6].len()
        ));
    }
    check_static_dim(&shapes[0], 1, attrs.num_heads, "query num_heads")?;
    check_static_dim(&shapes[1], 1, attrs.kv_num_heads, "key kv_num_heads")?;
    check_static_dim(&shapes[2], 1, attrs.kv_num_heads, "value kv_num_heads")?;
    require_same_static(&shapes[0], 0, &shapes[1], 0, "query/key batch")?;
    require_same_static(&shapes[0], 0, &shapes[2], 0, "query/value batch")?;
    require_same_static(&shapes[1], 2, &shapes[2], 2, "key/value sequence")?;
    require_same_static(&shapes[0], 3, &shapes[1], 3, "query/key head size")?;
    require_same_static(&shapes[0], 3, &shapes[2], 3, "query/value head size")?;
    require_same_static(&shapes[0], 0, &shapes[5], 0, "query/index batch")?;
    require_same_static(&shapes[0], 2, &shapes[5], 2, "query/index sequence")?;
    if let Some(index_heads) = shapes[5][1].as_static()
        && index_heads != 1
        && index_heads != attrs.num_heads
    {
        return Err(format!(
            "selected_indices head dimension must be 1 or {}, got {index_heads}",
            attrs.num_heads
        ));
    }
    if shapes[5][3].as_static() == Some(0) {
        return Err("selected_indices K dimension must be nonzero".into());
    }
    if node.inputs()[3].is_some() {
        for index in [3, 4] {
            check_static_dim(&shapes[index], 1, attrs.kv_num_heads, "past kv_num_heads")?;
            require_same_static(&shapes[0], 0, &shapes[index], 0, "query/past batch")?;
            require_same_static(&shapes[0], 3, &shapes[index], 3, "query/past head size")?;
        }
        require_same_static(&shapes[3], 2, &shapes[4], 2, "past key/value sequence")?;
    }
    if node.inputs().get(6).is_some_and(Option::is_some) {
        validate_static_bias_shape(
            &shapes[6],
            &shapes[0],
            &shapes[1],
            node.inputs()[3].is_some().then_some(&shapes[3]),
        )?;
    }
    Ok(())
}

fn validate_static_bias_shape(
    bias: &Shape,
    query: &Shape,
    key: &Shape,
    past: Option<&Shape>,
) -> std::result::Result<(), String> {
    for (axis, dim) in bias.iter().enumerate() {
        let Some(actual) = dim.as_static() else {
            continue;
        };
        if actual == 1 {
            continue;
        }
        let target_axis = 4 - bias.len() + axis;
        let expected = match target_axis {
            0 => query[0].as_static(),
            1 => query[1].as_static(),
            2 => query[2].as_static(),
            3 => match (past, key[2].as_static()) {
                (None, current) => current,
                (Some(past), Some(current)) => past[2]
                    .as_static()
                    .and_then(|past| past.checked_add(current)),
                _ => None,
            },
            _ => unreachable!("target rank is four"),
        };
        if let Some(expected) = expected
            && actual != expected
        {
            return Err(format!(
                "attention_bias dimension {actual} is not broadcastable to target axis {target_axis} size {expected}"
            ));
        }
    }
    Ok(())
}

fn check_static_dim(
    shape: &Shape,
    axis: usize,
    expected: usize,
    name: &str,
) -> std::result::Result<(), String> {
    if let Some(actual) = shape[axis].as_static()
        && actual != expected
    {
        return Err(format!("{name} must be {expected}, got {actual}"));
    }
    Ok(())
}

fn require_same_static(
    left: &Shape,
    left_axis: usize,
    right: &Shape,
    right_axis: usize,
    name: &str,
) -> std::result::Result<(), String> {
    if let (Some(left), Some(right)) = (left[left_axis].as_static(), right[right_axis].as_static())
        && left != right
    {
        return Err(format!("{name} dimensions differ: {left} vs {right}"));
    }
    Ok(())
}

fn required_positive_int(node: &Node, name: &str) -> Result<usize, String> {
    optional_positive_int(node, name)?
        .ok_or_else(|| format!("missing required integer attribute '{name}'"))
}

fn optional_positive_int(node: &Node, name: &str) -> Result<Option<usize>, String> {
    node.attr(name)
        .map(|attribute| {
            let value = attribute
                .as_int()
                .ok_or_else(|| format!("attribute '{name}' must be an integer"))?;
            usize::try_from(value)
                .ok()
                .filter(|&value| value > 0)
                .ok_or_else(|| format!("attribute '{name}' must be > 0"))
        })
        .transpose()
}

/// Storage dtypes for float operands; kernels compute in f32.
pub fn is_supported_float(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    )
}
