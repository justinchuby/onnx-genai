use super::arithmetic;
use crate::{Attribute, DataType, Graph, Node, RUNTIME_DOMAIN};

macro_rules! unary_kinds {
    ($($kind:ident),+ $(,)?) => {
        #[derive(Clone, Copy, PartialEq, Eq)]
        pub enum Kind { $($kind),+ }

        impl Kind {
            pub const ALL: &[Self] = &[$(Self::$kind),+];

            pub const fn name(self) -> &'static str {
                match self { $(Self::$kind => stringify!($kind)),+ }
            }

            pub fn parse(name: &str) -> Option<Self> {
                match name { $(stringify!($kind) => Some(Self::$kind)),+, _ => None }
            }
        }
    };
}

unary_kinds!(
    Abs,
    Sgn,
    Neg,
    Step,
    Tanh,
    Elu,
    Relu,
    Sigmoid,
    Gelu,
    GeluQuick,
    Silu,
    HardSwish,
    HardSigmoid,
    Exp,
    Expm1,
    Softplus,
    GeluErf,
    Xielu,
    Floor,
    Ceil,
    Round,
    Trunc,
);

impl Kind {
    pub const fn direct(self) -> bool {
        matches!(
            self,
            Self::Abs | Self::Neg | Self::Tanh | Self::Exp | Self::Floor | Self::Ceil
        )
    }
}

pub struct Unary {
    pub kind: Kind,
    pub xielu: Option<[f32; 4]>,
}

impl Unary {
    pub fn from_node(node: &Node) -> Result<Self, String> {
        let kind = Kind::parse(&node.op_type).ok_or("use a registered ggml unary operation")?;
        let xielu = if kind == Kind::Xielu {
            let params = ["alpha_n", "alpha_p", "beta", "epsilon"].map(|name| {
                node.attr(name)
                    .and_then(Attribute::as_float)
                    .filter(|x| x.is_finite())
            });
            let [Some(n), Some(p), Some(beta), Some(eps)] = params else {
                return Err(
                    "Xielu requires finite FLOAT alpha_n, alpha_p, beta and epsilon".into(),
                );
            };
            if node.attributes.len() != 4 {
                return Err("Xielu accepts only alpha_n, alpha_p, beta and epsilon".into());
            }
            Some([n, p, beta, eps])
        } else {
            if !node.attributes.is_empty() {
                return Err(format!("{} takes no attributes", kind.name()));
            }
            None
        };
        Ok(Self { kind, xielu })
    }
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let spec = Unary::from_node(node)?;
    if spec.kind.direct() {
        return arithmetic::lower_scalar(graph, node);
    }
    let ([Some(input)], [Some(out)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err(format!(
            "provide {} one input and one output",
            spec.kind.name()
        ));
    };
    let dtype = graph.value(*input).dtype();
    if !matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        return Err(format!(
            "{} requires FLOAT, FLOAT16 or BFLOAT16 X",
            spec.kind.name()
        ));
    }
    let dims = arithmetic::shape(graph, *input, "unary X")?;
    arithmetic::validate_output(graph, *out, spec.kind.name(), dtype, &dims)?;
    let mut lowered = node.clone();
    lowered.domain = RUNTIME_DOMAIN.into();
    lowered.version = Some(1);
    Ok(lowered)
}
