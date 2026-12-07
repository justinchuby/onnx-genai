//! Shared MoE activation geometry and attribute validation.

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
