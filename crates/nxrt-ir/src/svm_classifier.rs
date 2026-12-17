//! Shared ONNX-ML SVMClassifier pairwise geometry and numeric model attributes.

use crate::{
    Attribute, Node,
    linear_classifier::Labels,
    linear_regressor::{Transform, parse_transform},
    svm_regressor::{KernelKind, parse_kernel},
};

pub const OP: &str = "SVMClassifier";

pub struct Attributes<'a> {
    pub labels: Labels<'a>,
    pub coefficients: &'a [f32],
    pub rho: &'a [f32],
    pub support_vectors: &'a [f32],
    pub vectors_per_class: &'a [i64],
    pub supports: usize,
    pub features: usize,
    pub kind: KernelKind,
    pub parameters: [f32; 3],
    pub probability: Option<[f32; 2]>,
    pub transform: Transform,
    pub score_count: usize,
}

impl<'a> Attributes<'a> {
    pub fn parse(node: &'a Node) -> Result<Self, String> {
        if node.domain != "ai.onnx.ml"
            || node.op_type != OP
            || !matches!(node.inputs.as_slice(), [Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_), Some(_)])
        {
            return Err("SVMClassifier requires one input and two outputs".into());
        }
        let mut labels = None;
        let mut coefficients = None;
        let mut rho = None;
        let mut vectors = None;
        let mut counts: &[i64] = &[];
        let mut kind = KernelKind::Linear;
        let mut parameters = None;
        let (mut prob_a, mut prob_b) = (None, None);
        let mut transform = Transform::None;
        for (name, value) in &node.attributes {
            match (name.as_str(), value) {
                ("classlabels_ints", Attribute::Ints(values)) if labels.is_none() => {
                    labels = Some(Labels::Ints(values))
                }
                ("classlabels_strings", Attribute::Strings(values)) if labels.is_none() => {
                    labels = Some(Labels::Strings(values.len()))
                }
                ("coefficients", Attribute::Floats(values)) => {
                    coefficients = Some(values.as_slice())
                }
                ("rho", Attribute::Floats(values)) => rho = Some(values.as_slice()),
                ("support_vectors", Attribute::Floats(values)) => vectors = Some(values.as_slice()),
                ("vectors_per_class", Attribute::Ints(values)) => counts = values,
                ("kernel_type", _) => kind = parse_kernel(value)?,
                ("kernel_params", Attribute::Floats(values)) => {
                    parameters = Some(values.as_slice())
                }
                ("prob_a", Attribute::Floats(values)) => prob_a = Some(values.as_slice()),
                ("prob_b", Attribute::Floats(values)) => prob_b = Some(values.as_slice()),
                ("post_transform", _) => transform = parse_transform(value)?,
                _ => return Err(format!("invalid SVMClassifier attribute {name}={value:?}")),
            }
        }
        let labels = labels.ok_or("provide one class label list")?;
        let classes = labels.count();
        if classes < 2 {
            return Err("provide at least two class labels".into());
        }
        let coefficients = coefficients.ok_or("coefficients must be FLOATS")?;
        let rho = rho
            .filter(|values| !values.is_empty())
            .ok_or("rho must supply model biases")?;
        let supports = counts
            .iter()
            .try_fold(0usize, |sum, &count| {
                sum.checked_add(usize::try_from(count).ok()?)
            })
            .ok_or("vectors_per_class contains a negative count or overflows")?;
        let probability =
            match (prob_a, prob_b) {
                (None, None) | (Some([]), Some([])) => None,
                (Some(&[a]), Some(&[b])) if classes == 2 => Some([a, b]),
                _ => return Err(
                    "probability calibration requires a binary model and one prob_a/prob_b pair"
                        .into(),
                ),
            };
        let parameters = if matches!(kind, KernelKind::Linear) || supports == 0 {
            [0.0; 3]
        } else {
            parameters
                .and_then(|values| values.try_into().ok())
                .ok_or("nonlinear kernel_params must contain gamma, coef0 and degree")?
        };
        let (features, support_vectors, score_count) = if supports == 0 {
            if coefficients.len() % classes != 0 {
                return Err("direct coefficients must be evenly divided among classes".into());
            }
            (coefficients.len() / classes, &[][..], classes)
        } else {
            let pairs = classes
                .checked_mul(classes - 1)
                .and_then(|n| n.checked_div(2))
                .ok_or("pairwise class count overflows host indices")?;
            let vectors =
                vectors.ok_or("support_vectors must be supplied for the support-vector model")?;
            if counts.len() != classes
                || coefficients.len()
                    != (classes - 1)
                        .checked_mul(supports)
                        .ok_or("coefficient size overflows")?
                || rho.len() != pairs
                || vectors.len() % supports != 0
            {
                return Err(
                    "support-vector, coefficient, rho and class dimensions disagree".into(),
                );
            }
            (
                vectors.len() / supports,
                vectors,
                if classes == 2 { 2 } else { pairs },
            )
        };
        Ok(Self {
            labels,
            coefficients,
            rho,
            support_vectors,
            vectors_per_class: counts,
            supports,
            features,
            kind,
            parameters,
            probability,
            transform,
            score_count,
        })
    }
}
