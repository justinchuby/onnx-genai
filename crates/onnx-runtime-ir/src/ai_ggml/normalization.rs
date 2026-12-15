use super::arithmetic;
use crate::{Attribute, DataType, Graph, Node, RUNTIME_DOMAIN};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Norm,
    RmsNorm,
    RmsNormMul,
    RmsNormBack,
    GroupNorm,
    L2Norm,
}

impl Kind {
    pub const ALL: [Self; 6] = [
        Self::Norm,
        Self::RmsNorm,
        Self::RmsNormMul,
        Self::RmsNormBack,
        Self::GroupNorm,
        Self::L2Norm,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Norm => "Norm",
            Self::RmsNorm => "RmsNorm",
            Self::RmsNormMul => "RmsNormMul",
            Self::RmsNormBack => "RmsNormBack",
            Self::GroupNorm => "GroupNorm",
            Self::L2Norm => "L2Norm",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }
}

pub struct Normalization {
    pub kind: Kind,
    pub epsilon: f32,
    pub groups: usize,
}

impl Normalization {
    pub fn from_node(node: &Node) -> Result<Self, String> {
        let kind = Kind::parse(&node.op_type).ok_or("use a registered ggml normalization")?;
        let epsilon = node
            .attr("epsilon")
            .and_then(Attribute::as_float)
            .filter(|&eps| eps.is_finite() && eps >= 0.0)
            .ok_or_else(|| {
                format!(
                    "{} requires a finite nonnegative FLOAT epsilon",
                    kind.name()
                )
            })?;
        let groups = if kind == Kind::GroupNorm {
            node.attr("groups")
                .and_then(Attribute::as_int)
                .filter(|&n| (1..=i32::MAX as i64).contains(&n) && node.attributes.len() == 2)
                .ok_or("GroupNorm requires positive INT32 groups and FLOAT epsilon")?
                as usize
        } else {
            if node.attributes.len() != 1 {
                return Err(format!(
                    "{} accepts only the epsilon attribute",
                    kind.name()
                ));
            }
            1
        };
        Ok(Self {
            kind,
            epsilon,
            groups,
        })
    }

    pub fn validate_input(&self, dtype: DataType, dims: &[usize]) -> Result<(), String> {
        if !(dtype == DataType::Float32
            || (self.kind == Kind::RmsNorm && dtype == DataType::BFloat16))
        {
            return Err(format!(
                "{} requires FLOAT X, or BFLOAT16 for unfused RmsNorm",
                self.kind.name()
            ));
        }
        arithmetic::validate_shape(dims.to_vec(), "normalization X")?;
        Ok(())
    }

    pub fn validate_backward_input(
        &self,
        dtype: DataType,
        dims: &[usize],
        gradient_shape: &[usize],
    ) -> Result<(), String> {
        if dtype != DataType::Float32 || dims != gradient_shape {
            return Err(format!(
                "RmsNormBack requires FLOAT X matching DY shape {gradient_shape:?}, got {dtype:?} {dims:?}"
            ));
        }
        Ok(())
    }

    pub fn validate_weight(
        &self,
        dims: &[usize],
        dtype: DataType,
        weight: &[usize],
    ) -> Result<(), String> {
        arithmetic::validate_shape(weight.to_vec(), "RmsNormMul W")?;
        if dtype != DataType::Float32
            || weight.len() > dims.len()
            || weight.last() != dims.last()
            || dims
                .iter()
                .rev()
                .zip(weight.iter().rev())
                .any(|(&n, &w)| n % w != 0)
        {
            return Err(format!(
                "RmsNormMul W must be FLOAT, match X row width and repeat whole right-aligned axes of {dims:?}; got {weight:?}"
            ));
        }
        Ok(())
    }
}

pub(super) fn lower(graph: &Graph, node: &Node) -> Result<Node, String> {
    let spec = Normalization::from_node(node)?;
    let [Some(output)] = node.outputs.as_slice() else {
        return Err(format!("declare one {} output", spec.kind.name()));
    };
    let (first, second) = match (spec.kind, node.inputs.as_slice()) {
        (Kind::RmsNormBack | Kind::RmsNormMul, [Some(first), Some(second)]) => {
            (*first, Some(*second))
        }
        (Kind::RmsNormBack, _) => return Err("bind RmsNormBack inputs DY and X".into()),
        (Kind::RmsNormMul, _) => return Err("bind RmsNormMul inputs X and W".into()),
        (_, [Some(x)]) => (*x, None),
        _ => return Err(format!("bind one X input for {}", spec.kind.name())),
    };
    let dtype = graph.value(first).dtype();
    let dims = arithmetic::shape(graph, first, "normalization first input")?;
    spec.validate_input(dtype, &dims)?;
    if let Some(second) = second {
        let shape = arithmetic::shape(graph, second, "normalization second input")?;
        let dtype = graph.value(second).dtype();
        if spec.kind == Kind::RmsNormBack {
            spec.validate_backward_input(dtype, &shape, &dims)?;
        } else {
            spec.validate_weight(&dims, dtype, &shape)?;
        }
    }
    arithmetic::validate_output(graph, *output, spec.kind.name(), dtype, &dims)?;
    let mut lower = node.clone();
    lower.domain = RUNTIME_DOMAIN.into();
    lower.version = Some(1);
    Ok(lower)
}
