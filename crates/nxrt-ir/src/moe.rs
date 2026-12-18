//! Shared MoE activation geometry and attribute validation.

use crate::Node;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Relu,
    Gelu,
    Silu,
    Swiglu,
    Identity,
}

impl Activation {
    pub fn from_kernel_id(id: i32) -> Option<Self> {
        match id {
            0 => Some(Self::Relu),
            1 => Some(Self::Gelu),
            2 => Some(Self::Silu),
            3 => Some(Self::Swiglu),
            4 => Some(Self::Identity),
            _ => None,
        }
    }

    pub fn kernel_id(self) -> i32 {
        match self {
            Self::Relu => 0,
            Self::Gelu => 1,
            Self::Silu => 2,
            Self::Swiglu => 3,
            Self::Identity => 4,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Relu => "relu",
            Self::Gelu => "gelu",
            Self::Silu => "silu",
            Self::Swiglu => "swiglu",
            Self::Identity => "identity",
        }
    }
}

/// Finite default that is numerically equivalent to an unclipped SwiGLU for
/// every finite `f32` input while preserving the fail-closed attribute contract.
pub const DEFAULT_SWIGLU_LIMIT: f32 = f32::MAX;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeActivationAttributes {
    pub activation: Activation,
    pub swiglu_fusion: usize,
    pub activation_alpha: f32,
    pub activation_beta: f32,
    pub swiglu_limit: f32,
}

impl MoeActivationAttributes {
    /// Resolve activation defaults from a MoE node before validating its attributes.
    pub fn from_node(node: &Node) -> Result<Self, String> {
        let name = match node.attr("activation_type") {
            Some(value) => value
                .as_str()
                .ok_or("attribute activation_type must be a string")?,
            None => "relu",
        };
        let fusion = match node.attr("swiglu_fusion") {
            Some(value) => value
                .as_int()
                .ok_or("attribute swiglu_fusion must be an integer")?,
            None => 0,
        };
        let float_attr = |name, default| match node.attr(name) {
            Some(value) => value
                .as_float()
                .ok_or_else(|| format!("attribute {name} must be a float")),
            None => Ok(default),
        };
        validate_moe_activation_attributes(
            name,
            fusion,
            float_attr("activation_alpha", 1.0)?,
            float_attr("activation_beta", 0.0)?,
            float_attr("swiglu_limit", DEFAULT_SWIGLU_LIMIT)?,
        )
    }
}

/// Single validation authority shared by CPU MoE/QMoE and GPU execution providers.
pub fn validate_moe_activation_attributes(
    activation_name: &str,
    swiglu_fusion: i64,
    activation_alpha: f32,
    activation_beta: f32,
    swiglu_limit: f32,
) -> std::result::Result<MoeActivationAttributes, String> {
    let activation = match activation_name {
        "relu" => Activation::Relu,
        "gelu" => Activation::Gelu,
        "silu" => Activation::Silu,
        "swiglu" => Activation::Swiglu,
        "identity" => Activation::Identity,
        other => {
            return Err(format!(
                "unsupported activation_type '{other}' (supported: relu, gelu, silu, swiglu, identity)"
            ));
        }
    };
    if !(0..=2).contains(&swiglu_fusion) {
        return Err(format!(
            "swiglu_fusion must be 0, 1, or 2, got {swiglu_fusion}"
        ));
    }
    if activation != Activation::Swiglu && swiglu_fusion != 0 {
        return Err("swiglu_fusion is only valid when activation_type='swiglu'".into());
    }
    for (name, value) in [
        ("activation_alpha", activation_alpha),
        ("activation_beta", activation_beta),
    ] {
        if !value.is_finite() {
            return Err(format!("attribute {name} must be finite, got {value}"));
        }
    }
    if !swiglu_limit.is_finite() || swiglu_limit <= 0.0 {
        return Err(format!(
            "attribute swiglu_limit must be positive and finite, got {swiglu_limit}"
        ));
    }
    Ok(MoeActivationAttributes {
        activation,
        swiglu_fusion: swiglu_fusion as usize,
        activation_alpha,
        activation_beta,
        swiglu_limit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Attribute, NodeId};

    #[test]
    fn node_activation_defaults_and_explicit_overrides_share_validation() {
        let mut node = Node::new(NodeId(0), "MoE", vec![], vec![]);
        let defaults = MoeActivationAttributes::from_node(&node).unwrap();
        assert_eq!(defaults.activation, Activation::Relu);
        assert_eq!(defaults.swiglu_limit, DEFAULT_SWIGLU_LIMIT);

        node.attributes
            .insert("activation_type".into(), Attribute::String("swiglu".into()));
        node.attributes
            .insert("swiglu_fusion".into(), Attribute::Int(2));
        node.attributes
            .insert("activation_alpha".into(), Attribute::Float(1.5));
        let attrs = MoeActivationAttributes::from_node(&node).unwrap();
        assert_eq!(attrs.swiglu_fusion, 2);
        assert_eq!(attrs.activation_alpha, 1.5);
        assert_eq!(attrs.activation_beta, 0.0);

        node.attributes
            .insert("activation_beta".into(), Attribute::Int(0));
        let error = MoeActivationAttributes::from_node(&node).unwrap_err();
        assert_eq!(error, "attribute activation_beta must be a float");
    }
}
