//! Shared attribute and feature geometry for ONNX-ML LinearRegressor.

use crate::{Attribute, Node};

pub const DOMAIN: &str = "ai.onnx.ml";
pub const OP: &str = "LinearRegressor";

#[derive(Clone, Copy)]
#[repr(i32)]
pub enum Transform {
    None = 0,
    Logistic = 1,
    Softmax = 2,
    SoftmaxZero = 3,
    Probit = 4,
}

pub struct Attributes<'a> {
    pub coefficients: &'a [f32],
    pub intercepts: Option<&'a [f32]>,
    pub targets: usize,
    pub features: usize,
    pub transform: Transform,
}

impl<'a> Attributes<'a> {
    pub fn parse(node: &'a Node) -> Result<Self, String> {
        if node.domain != DOMAIN
            || node.op_type != OP
            || !matches!(node.inputs.as_slice(), [Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
        {
            return Err("bind exactly one input and output for ai.onnx.ml LinearRegressor".into());
        }
        let mut coefficients = None;
        let mut intercepts = None;
        let mut targets = 1;
        let mut transform = Transform::None;
        for (name, value) in &node.attributes {
            match (name.as_str(), value) {
                ("coefficients", Attribute::Floats(values)) => {
                    coefficients = Some(values.as_slice())
                }
                ("intercepts", Attribute::Floats(values)) => intercepts = Some(values.as_slice()),
                ("targets", Attribute::Int(count)) if *count > 0 => {
                    targets = usize::try_from(*count)
                        .map_err(|_| format!("targets={count} exceeds host index capacity"))?;
                }
                ("post_transform", Attribute::String(_)) => {
                    transform = parse_transform(value)?;
                }
                _ => return Err(format!("invalid attribute {name}={value:?}")),
            }
        }
        let coefficients = coefficients.ok_or("coefficients must be provided as FLOATS")?;
        if coefficients.len() % targets != 0 {
            return Err(format!(
                "{} coefficients must be evenly split among {targets} targets",
                coefficients.len()
            ));
        }
        if intercepts.is_some_and(|values| !values.is_empty() && values.len() != targets) {
            return Err(format!(
                "intercepts must be omitted or contain exactly {targets} values"
            ));
        }
        Ok(Self {
            coefficients,
            intercepts: intercepts.filter(|values| !values.is_empty()),
            targets,
            features: coefficients.len() / targets,
            transform,
        })
    }
}

pub(crate) fn parse_transform(value: &Attribute) -> Result<Transform, String> {
    match value.as_str() {
        Some("NONE") => Ok(Transform::None),
        Some("LOGISTIC") => Ok(Transform::Logistic),
        Some("SOFTMAX") => Ok(Transform::Softmax),
        Some("SOFTMAX_ZERO") => Ok(Transform::SoftmaxZero),
        Some("PROBIT") => Ok(Transform::Probit),
        _ => Err(format!("invalid post_transform {value:?}")),
    }
}
