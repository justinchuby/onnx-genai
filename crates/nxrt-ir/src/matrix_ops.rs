//! Attribute and arity contracts for the Microsoft matrix contrib operators.

use crate::Node;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixOp {
    CDist { euclidean: bool },
    Inverse,
}

impl MatrixOp {
    pub fn from_node(node: &Node) -> Result<Self, &'static str> {
        if node.domain != "com.microsoft" {
            return Err("expected a com.microsoft matrix operator");
        }
        match node.op_type.as_str() {
            "CDist" => {
                if !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
                    || !matches!(node.outputs.as_slice(), [Some(_)])
                    || node.attributes.keys().any(|name| name != "metric")
                {
                    return Err("requires two inputs, one output and only the metric attribute");
                }
                let euclidean = match node.attr("metric") {
                    None => false,
                    Some(metric) => match metric.as_str() {
                        Some("sqeuclidean") => false,
                        Some("euclidean") => true,
                        _ => return Err("metric must be sqeuclidean or euclidean"),
                    },
                };
                Ok(Self::CDist { euclidean })
            }
            "Inverse" => {
                if !matches!(node.inputs.as_slice(), [Some(_)])
                    || !matches!(node.outputs.as_slice(), [Some(_)])
                    || !node.attributes.is_empty()
                {
                    return Err("requires one input and one output, with no attributes");
                }
                Ok(Self::Inverse)
            }
            _ => Err("expected CDist or Inverse"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::CDist { .. } => "CDist",
            Self::Inverse => "Inverse",
        }
    }
}
