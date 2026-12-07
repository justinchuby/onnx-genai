//! Shared ONNX-ML SVMRegressor kernel and weight metadata.

use crate::{
    Attribute, Node,
    linear_regressor::{Transform, parse_transform},
};

pub const OP: &str = "SVMRegressor";

#[derive(Clone, Copy)]
#[repr(i32)]
pub enum KernelKind {
    Linear = 0,
    Polynomial = 1,
    Rbf = 2,
    Sigmoid = 3,
}

pub struct Attributes<'a> {
    pub coefficients: &'a [f32],
    pub rho: f32,
    pub support_vectors: &'a [f32],
    pub supports: usize,
    pub features: usize,
    pub kind: KernelKind,
    pub parameters: [f32; 3],
    pub one_class: bool,
    pub transform: Transform,
}

impl<'a> Attributes<'a> {
    pub fn parse(node: &'a Node) -> Result<Self, String> {
        if node.domain != "ai.onnx.ml"
            || node.op_type != OP
            || !matches!(node.inputs.as_slice(), [Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
        {
            return Err("SVMRegressor requires exactly one input and output".into());
        }
        let mut coefficients = None;
        let mut rho = None;
        let mut vectors = None;
        let mut supports = 0;
        let mut kind = KernelKind::Linear;
        let mut parameters = None;
        let mut one_class = false;
        let mut transform = Transform::None;
        for (name, value) in &node.attributes {
            match (name.as_str(), value) {
                ("coefficients", Attribute::Floats(vals)) => coefficients = Some(vals.as_slice()),
                ("rho", Attribute::Floats(vals)) => rho = vals.first().copied(),
                ("support_vectors", Attribute::Floats(vals)) => vectors = Some(vals.as_slice()),
                ("n_supports", Attribute::Int(value)) if *value >= 0 => {
                    supports =
                        usize::try_from(*value).map_err(|_| "n_supports exceeds host capacity")?;
                }
                ("one_class", Attribute::Int(0 | 1)) => one_class = value.as_int() == Some(1),
                ("kernel_params", Attribute::Floats(vals)) => parameters = Some(vals.as_slice()),
                ("kernel_type", _) => {
                    kind = parse_kernel(value)?;
                }
                ("post_transform", _) => transform = parse_transform(value)?,
                _ => return Err(format!("invalid SVMRegressor attribute {name}={value:?}")),
            }
        }
        let coefficients = coefficients.ok_or("coefficients must be provided as FLOATS")?;
        let rho = rho.ok_or("rho must contain a FLOAT bias")?;
        let parameters = if matches!(kind, KernelKind::Linear) {
            [0.0; 3]
        } else {
            parameters.and_then(|values| values.try_into().ok()).ok_or(
                "nonlinear SVMRegressor kernel_params must contain gamma, coef0 and degree",
            )?
        };
        let (features, support_vectors) = if supports == 0 {
            (coefficients.len(), &[][..])
        } else {
            let vectors =
                vectors.ok_or("support_vectors is required when n_supports is positive")?;
            if coefficients.len() != supports || vectors.len() % supports != 0 {
                return Err(format!(
                    "n_supports={supports} requires one coefficient per support and an evenly divided support_vectors array"
                ));
            }
            (vectors.len() / supports, vectors)
        };
        Ok(Self {
            coefficients,
            rho,
            support_vectors,
            supports,
            features,
            kind,
            parameters,
            one_class,
            transform,
        })
    }
}

pub(super) fn parse_kernel(value: &Attribute) -> Result<KernelKind, String> {
    match value.as_str() {
        Some("LINEAR") => Ok(KernelKind::Linear),
        Some("POLY") => Ok(KernelKind::Polynomial),
        Some("RBF") => Ok(KernelKind::Rbf),
        Some("SIGMOID") => Ok(KernelKind::Sigmoid),
        _ => Err(format!("invalid SVM kernel_type {value:?}")),
    }
}
