//! Shared frozen `pkg.nxrt._private::DsaIndexSelect` v1 contract for sparse index selection.

use std::borrow::Cow;

use nxrt_ep_api::EpError;
use nxrt_ir::{DataType, Node, Shape};

pub const OP: &str = "DsaIndexSelect";
pub const INPUT_NAMES: [&str; 4] = ["query", "key", "weights", "attention_bias"];

#[derive(Clone, Copy)]
pub struct Attributes {
    pub top_k: usize,
    pub scale: f32,
    pub weights_scale: f32,
}

/// Check the frozen v1 contract against the positional input metadata.
pub fn unsupported_reason(
    node: &Node,
    shapes: &[Shape],
    input_dtypes: &[DataType],
) -> Option<Cow<'static, str>> {
    validate_attribute_names(node)
        .and_then(|()| parse_attributes(node))
        .and_then(|_| validate_claim_metadata(node, shapes, input_dtypes))
        .err()
        .map(|reason| Cow::Owned(EpError::KernelFailed(format!("{OP}: {reason}")).to_string()))
}

/// Reject attributes outside the frozen v1 ABI.
pub fn validate_attribute_names(node: &Node) -> Result<(), String> {
    for name in node.attributes.keys() {
        if !matches!(name.as_str(), "top_k" | "scale" | "weights_scale") {
            return Err(format!(
                "attribute '{name}' is not part of the frozen v1 ABI"
            ));
        }
    }
    Ok(())
}

/// Parse the attributes consumed by the kernel and their defaults.
pub fn parse_attributes(node: &Node) -> Result<Attributes, String> {
    let top_k = required_positive_int(node, "top_k")?;
    let scale = required_finite_positive_float(node, "scale")?;
    let weights_scale = match node.attr("weights_scale") {
        Some(attribute) => {
            let value = attribute
                .as_float()
                .ok_or("attribute 'weights_scale' must be a float")?;
            if !value.is_finite() || value <= 0.0 {
                return Err("attribute 'weights_scale' must be finite and > 0".into());
            }
            value
        }
        None => 1.0,
    };
    Ok(Attributes {
        top_k,
        scale,
        weights_scale,
    })
}

fn validate_claim_metadata(
    node: &Node,
    shapes: &[Shape],
    dtypes: &[DataType],
) -> std::result::Result<(), String> {
    if node.inputs().len() != 4 {
        return Err(format!(
            "expected 4 positional inputs, got {}",
            node.inputs().len()
        ));
    }
    if node.outputs().len() != 1 {
        return Err(format!("expected 1 output, got {}", node.outputs().len()));
    }
    if shapes.len() != node.inputs().len() || dtypes.len() != node.inputs().len() {
        return Err(format!(
            "claim metadata must cover all {} positional inputs",
            node.inputs().len()
        ));
    }
    for (index, name) in INPUT_NAMES.iter().enumerate() {
        if node.inputs()[index].is_none() {
            return Err(format!("required input {index} ('{name}') is omitted"));
        }
        if !is_supported_float(dtypes[index]) {
            return Err(format!(
                "input {index} ('{name}') dtype {:?} unsupported; expected Float32, Float16, or BFloat16",
                dtypes[index]
            ));
        }
    }
    for index in [1, 2] {
        if dtypes[index] != dtypes[0] {
            return Err(format!(
                "input {index} ('{}') dtype {:?} must match query dtype {:?}",
                INPUT_NAMES[index], dtypes[index], dtypes[0]
            ));
        }
    }
    if dtypes[3] != DataType::Float32 {
        return Err(format!(
            "input 3 ('attention_bias') dtype {:?} unsupported; expected Float32",
            dtypes[3]
        ));
    }
    let expected_ranks = [4usize, 3, 3, 4];
    for (index, &rank) in expected_ranks.iter().enumerate() {
        if shapes[index].len() != rank {
            return Err(format!(
                "input {index} ('{}') rank {} unsupported; expected {rank}",
                INPUT_NAMES[index],
                shapes[index].len()
            ));
        }
    }
    // Static cross-input consistency (dynamic dims defer to run-time checks).
    require_same_static(&shapes[0], 0, &shapes[1], 0, "query/key batch")?;
    require_same_static(&shapes[0], 0, &shapes[2], 0, "query/weights batch")?;
    require_same_static(&shapes[0], 0, &shapes[3], 0, "query/bias batch")?;
    require_same_static(&shapes[0], 1, &shapes[2], 1, "query/weights seq")?;
    require_same_static(&shapes[0], 2, &shapes[2], 2, "query/weights heads")?;
    require_same_static(&shapes[0], 3, &shapes[1], 2, "query/key head_dim")?;
    require_same_static(&shapes[0], 1, &shapes[3], 2, "query/bias seq")?;
    require_same_static(&shapes[1], 1, &shapes[3], 3, "key/bias seq")?;
    check_static_dim(&shapes[3], 1, 1, "attention_bias head-broadcast")?;
    // Output shape/dtype are not part of claim metadata (inputs only), so the
    // Int64 + `[B,1,S,top_k]` output contract is enforced at execute time (see
    // `execute`), matching the sibling `IndexShare` claim gate.
    Ok(())
}

fn required_positive_int(node: &Node, name: &str) -> Result<usize, String> {
    let value = node
        .attr(name)
        .ok_or_else(|| format!("missing required integer attribute '{name}'"))?
        .as_int()
        .ok_or_else(|| format!("attribute '{name}' must be an integer"))?;
    usize::try_from(value)
        .ok()
        .filter(|&value| value > 0)
        .ok_or_else(|| format!("attribute '{name}' must be > 0"))
}

fn required_finite_positive_float(node: &Node, name: &str) -> Result<f32, String> {
    let value = node
        .attr(name)
        .ok_or_else(|| format!("missing required float attribute '{name}'"))?
        .as_float()
        .ok_or_else(|| format!("attribute '{name}' must be a float"))?;
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("attribute '{name}' must be finite and > 0"));
    }
    Ok(value)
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

/// Storage dtypes for query, key and weights; attention bias must be f32.
pub fn is_supported_float(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    )
}
