//! Shared ONNX-ML LinearClassifier label and projection metadata.

use crate::{
    Attribute, DataType, Node,
    linear_regressor::{Transform, parse_transform},
};

pub const DOMAIN: &str = "ai.onnx.ml";
pub const OP: &str = "LinearClassifier";

pub enum Labels<'a> {
    Ints(&'a [i64]),
    Strings(usize),
}

impl Labels<'_> {
    pub(crate) fn count(&self) -> usize {
        match self {
            Self::Ints(values) => values.len(),
            Self::Strings(count) => *count,
        }
    }

    pub fn dtype(&self) -> DataType {
        match self {
            Self::Ints(_) => DataType::Int64,
            Self::Strings(_) => DataType::String,
        }
    }
}

pub struct Attributes<'a> {
    pub coefficients: &'a [f32],
    pub intercepts: Option<&'a [f32]>,
    pub features: Option<usize>,
    pub labels: Labels<'a>,
    pub transform: Transform,
}

impl<'a> Attributes<'a> {
    pub fn parse(node: &'a Node) -> Result<Self, String> {
        if node.domain != DOMAIN
            || node.op_type != OP
            || !matches!(node.inputs.as_slice(), [Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_), Some(_)])
        {
            return Err("bind one input and two outputs for ai.onnx.ml LinearClassifier".into());
        }
        let mut coefficients = None;
        let mut intercepts = None;
        let mut labels = None;
        let mut transform = Transform::None;
        for (name, value) in &node.attributes {
            match (name.as_str(), value) {
                ("coefficients", Attribute::Floats(values)) => {
                    coefficients = Some(values.as_slice())
                }
                ("intercepts", Attribute::Floats(values)) => intercepts = Some(values.as_slice()),
                ("classlabels_ints", Attribute::Ints(values)) if labels.is_none() => {
                    labels = Some(Labels::Ints(values));
                }
                ("classlabels_strings", Attribute::Strings(values)) if labels.is_none() => {
                    labels = Some(Labels::Strings(values.len()));
                }
                ("post_transform", _) => transform = parse_transform(value)?,
                ("multi_class", Attribute::Int(0 | 1)) => {}
                _ => {
                    return Err(format!(
                        "invalid attribute {name}={value:?}; supply exactly one class label list"
                    ));
                }
            }
        }
        let coefficients = coefficients.ok_or("coefficients must be provided as FLOATS")?;
        let intercepts = intercepts.filter(|values| !values.is_empty());
        let labels = labels.ok_or("classlabels_ints or classlabels_strings is required")?;
        let classes = labels.count();
        if classes < 2 {
            return Err("at least two class labels are required".into());
        }
        let scores = intercepts
            .map(<[f32]>::len)
            .or_else(|| (classes > 2).then_some(classes));
        if let Some(scores) = scores {
            if classes != scores.max(2) || coefficients.len() % scores != 0 {
                return Err(format!(
                    "{scores} scored classes require {} labels and an evenly divided coefficient array",
                    scores.max(2)
                ));
            }
        }
        Ok(Self {
            coefficients,
            intercepts,
            features: scores.map(|count| coefficients.len() / count),
            labels,
            transform,
        })
    }

    pub fn classes(&self) -> usize {
        self.labels.count()
    }
}
