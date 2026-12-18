//! Attribute and arity contracts for the `pkg.torch.aten` linear-algebra
//! inverse, decomposition, and triangular/LU solve operators.

use crate::{Attribute, DataType, Node};

/// Domain for ATen-aligned linear-algebra operators with optional model-local
/// `FunctionProto` fallbacks.
pub const TORCH_ATEN_DOMAIN: &str = "pkg.torch.aten";

/// Opset version for the `pkg.torch.aten` linear-algebra operators.
pub const OPSET: u64 = 1;

/// Floating-point element types supported by real (`complex=0`) `pkg.torch.aten`
/// linear-algebra operators (`linalg_inv`, `linalg_cholesky_ex`,
/// `linalg_solve_triangular`, `linalg_lu_factor_ex`, `linalg_lu_solve`,
/// `linalg_qr`, `linalg_svd`, `linalg_eigh`).
pub const FLOAT_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float64,
    DataType::Float16,
    DataType::BFloat16,
];

/// Underlying floating-point storage types supported for packed complex
/// (`complex=1`, trailing dimension `2` = `[real, imag]`) linear-algebra ops
/// (`Float32` for `complex64`, `Float64` for `complex128`).
pub const COMPLEX_FLOAT_DTYPES: &[DataType] = &[DataType::Float32, DataType::Float64];

/// Operator names governed by [`LinalgOp`].
pub const OPS: &[&str] = &[
    "linalg_inv",
    "linalg_cholesky_ex",
    "linalg_solve_triangular",
    "linalg_lu_factor_ex",
    "linalg_lu_solve",
    "linalg_qr",
    "linalg_svd",
    "linalg_eigh",
];

/// Whether `dtype` is one of the floating-point dtypes supported by real linear-algebra ops.
pub const fn is_supported_float(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float32 | DataType::Float64 | DataType::Float16 | DataType::BFloat16
    )
}

/// Whether `dtype` is one of the storage dtypes supported by packed complex (`complex=1`)
/// linear-algebra ops (`Float32` for `complex64`, `Float64` for `complex128`).
pub const fn is_supported_complex_float(dtype: DataType) -> bool {
    matches!(dtype, DataType::Float32 | DataType::Float64)
}

/// Whether `dtype` is supported for the given `complex` mode.
pub const fn is_supported_dtype(dtype: DataType, complex: bool) -> bool {
    if complex {
        is_supported_complex_float(dtype)
    } else {
        is_supported_float(dtype)
    }
}

/// Output mode for `pkg.torch.aten::linalg_qr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QrMode {
    /// `Q[..., M, K]`, `R[..., K, N]` where `K = min(M, N)`.
    Reduced,
    /// `Q[..., M, M]`, `R[..., M, N]`.
    Complete,
    /// `Q[..., 0, 0]` (empty), `R[..., K, N]` where `K = min(M, N)`.
    R,
}

/// Triangular half selector for symmetric operators such as `pkg.torch.aten::linalg_eigh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Triangle {
    /// Read the lower triangle (including the diagonal).
    Lower,
    /// Read the upper triangle (including the diagonal).
    Upper,
}

/// Validated attributes and identity for a `pkg.torch.aten` linear-algebra node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinalgOp {
    Inv {
        complex: bool,
    },
    Cholesky {
        upper: bool,
        complex: bool,
    },
    TriangularSolve {
        upper: bool,
        left: bool,
        unitriangular: bool,
        complex: bool,
    },
    LuFactor {
        pivot: bool,
        complex: bool,
    },
    LuSolve {
        left: bool,
        adjoint: bool,
        complex: bool,
    },
    Qr {
        mode: QrMode,
        complex: bool,
    },
    Svd {
        full_matrices: bool,
        compute_uv: bool,
        complex: bool,
    },
    Eigh {
        uplo: Triangle,
        complex: bool,
    },
}

fn check_allowed_attrs(node: &Node, allowed: &[&str]) -> Result<(), String> {
    for name in node.attributes.keys() {
        if !allowed.contains(&name.as_str()) {
            let expected = if allowed.is_empty() {
                "none".to_string()
            } else {
                allowed.join(", ")
            };
            return Err(format!(
                "unexpected attribute `{name}`; allowed attributes are: {expected}"
            ));
        }
    }
    Ok(())
}

fn parse_bool_int_attr(node: &Node, name: &str, default: bool) -> Result<bool, String> {
    match node.attr(name) {
        None => Ok(default),
        Some(Attribute::Int(0)) => Ok(false),
        Some(Attribute::Int(1)) => Ok(true),
        Some(other) => Err(format!(
            "attribute `{name}` must be integer 0 or 1, got {other:?}"
        )),
    }
}

impl LinalgOp {
    /// Parse and validate domain, op type, input/output arity, and attributes.
    pub fn from_node(node: &Node) -> Result<Self, String> {
        if node.domain != TORCH_ATEN_DOMAIN {
            return Err(format!(
                "expected domain `{TORCH_ATEN_DOMAIN}`, got `{}`",
                node.domain
            ));
        }
        match node.op_type.as_str() {
            "linalg_inv" => {
                if !matches!(node.inputs.as_slice(), [Some(_)]) {
                    return Err("requires exactly one input A[..., N, N]".into());
                }
                if !matches!(node.outputs.as_slice(), [Some(_)]) {
                    return Err("requires exactly one output X[..., N, N]".into());
                }
                check_allowed_attrs(node, &["complex"])?;
                let complex = parse_bool_int_attr(node, "complex", false)?;
                Ok(Self::Inv { complex })
            }
            "linalg_cholesky_ex" => {
                if !matches!(node.inputs.as_slice(), [Some(_)]) {
                    return Err("requires exactly one input A[..., N, N]".into());
                }
                if !matches!(node.outputs.as_slice(), [Some(_)] | [Some(_), _]) {
                    return Err(
                        "requires one output L[..., N, N] and an optional second output info[...]"
                            .into(),
                    );
                }
                check_allowed_attrs(node, &["upper", "complex"])?;
                let upper = parse_bool_int_attr(node, "upper", false)?;
                let complex = parse_bool_int_attr(node, "complex", false)?;
                Ok(Self::Cholesky { upper, complex })
            }
            "linalg_solve_triangular" => {
                if !matches!(node.inputs.as_slice(), [Some(_), Some(_)]) {
                    return Err("requires two inputs A[..., N, N] and B".into());
                }
                if !matches!(node.outputs.as_slice(), [Some(_)]) {
                    return Err("requires exactly one output X".into());
                }
                check_allowed_attrs(node, &["upper", "left", "unitriangular", "complex"])?;
                let upper = parse_bool_int_attr(node, "upper", false)?;
                let left = parse_bool_int_attr(node, "left", true)?;
                let unitriangular = parse_bool_int_attr(node, "unitriangular", false)?;
                let complex = parse_bool_int_attr(node, "complex", false)?;
                Ok(Self::TriangularSolve {
                    upper,
                    left,
                    unitriangular,
                    complex,
                })
            }
            "linalg_lu_factor_ex" => {
                if !matches!(node.inputs.as_slice(), [Some(_)]) {
                    return Err("requires exactly one input A[..., M, N]".into());
                }
                if !matches!(
                    node.outputs.as_slice(),
                    [Some(_), Some(_)] | [Some(_), Some(_), _]
                ) {
                    return Err(
                        "requires outputs (LU, pivots) and an optional third output info".into(),
                    );
                }
                check_allowed_attrs(node, &["pivot", "complex"])?;
                let pivot = parse_bool_int_attr(node, "pivot", true)?;
                let complex = parse_bool_int_attr(node, "complex", false)?;
                Ok(Self::LuFactor { pivot, complex })
            }
            "linalg_lu_solve" => {
                if !matches!(node.inputs.as_slice(), [Some(_), Some(_), Some(_)]) {
                    return Err("requires three inputs (LU, pivots, B)".into());
                }
                if !matches!(node.outputs.as_slice(), [Some(_)]) {
                    return Err("requires exactly one output X".into());
                }
                check_allowed_attrs(node, &["left", "adjoint", "complex"])?;
                let left = parse_bool_int_attr(node, "left", true)?;
                let adjoint = parse_bool_int_attr(node, "adjoint", false)?;
                let complex = parse_bool_int_attr(node, "complex", false)?;
                Ok(Self::LuSolve {
                    left,
                    adjoint,
                    complex,
                })
            }
            "linalg_qr" => {
                if !matches!(node.inputs.as_slice(), [Some(_)]) {
                    return Err("requires exactly one input A[..., M, N]".into());
                }
                check_allowed_attrs(node, &["mode", "complex"])?;
                let mode = match node.attr("mode") {
                    None => QrMode::Reduced,
                    Some(attr) => match attr.as_str() {
                        Some("reduced") => QrMode::Reduced,
                        Some("complete") => QrMode::Complete,
                        Some("r") => QrMode::R,
                        _ => {
                            return Err(format!(
                                "attribute `mode` must be \"reduced\", \"complete\", or \"r\", got {attr:?}"
                            ));
                        }
                    },
                };
                let complex = parse_bool_int_attr(node, "complex", false)?;
                let valid_outputs = match mode {
                    QrMode::R => matches!(node.outputs.as_slice(), [_, Some(_)]),
                    QrMode::Reduced | QrMode::Complete => {
                        matches!(
                            node.outputs.as_slice(),
                            [Some(_), Some(_)] | [Some(_), None] | [None, Some(_)]
                        )
                    }
                };
                if !valid_outputs {
                    return Err(
                        "requires two output slots (Q, R); for mode=\"r\" output R must be bound"
                            .into(),
                    );
                }
                Ok(Self::Qr { mode, complex })
            }
            "linalg_svd" => {
                if !matches!(node.inputs.as_slice(), [Some(_)]) {
                    return Err("requires exactly one input A[..., M, N]".into());
                }
                check_allowed_attrs(node, &["full_matrices", "compute_uv", "complex"])?;
                let full_matrices = parse_bool_int_attr(node, "full_matrices", true)?;
                let compute_uv = parse_bool_int_attr(node, "compute_uv", true)?;
                let complex = parse_bool_int_attr(node, "complex", false)?;
                let valid_outputs = if compute_uv {
                    node.outputs.len() == 3 && node.outputs.iter().any(Option::is_some)
                } else {
                    matches!(node.outputs.as_slice(), [Some(_)] | [_, Some(_), _])
                };
                if !valid_outputs {
                    return Err(if compute_uv {
                        "with compute_uv=1, requires three output slots (U, S, Vh) with at least one bound"
                            .into()
                    } else {
                        "with compute_uv=0, requires either one output (S) or three output slots (U, S, Vh) with S bound"
                            .into()
                    });
                }
                Ok(Self::Svd {
                    full_matrices,
                    compute_uv,
                    complex,
                })
            }
            "linalg_eigh" => {
                if !matches!(node.inputs.as_slice(), [Some(_)]) {
                    return Err("requires exactly one input A[..., N, N]".into());
                }
                if !matches!(node.outputs.as_slice(), [Some(_)] | [Some(_), _]) {
                    return Err(
                        "requires output eigenvalues[..., N] and an optional second output eigenvectors[..., N, N]"
                            .into(),
                    );
                }
                check_allowed_attrs(node, &["uplo", "complex"])?;
                let uplo = match node.attr("uplo") {
                    None => Triangle::Lower,
                    Some(attr) => match attr.as_str() {
                        Some("L") => Triangle::Lower,
                        Some("U") => Triangle::Upper,
                        _ => {
                            return Err(format!(
                                "attribute `uplo` must be \"L\" or \"U\", got {attr:?}"
                            ));
                        }
                    },
                };
                let complex = parse_bool_int_attr(node, "complex", false)?;
                Ok(Self::Eigh { uplo, complex })
            }
            other => Err(format!(
                "unknown {TORCH_ATEN_DOMAIN} linear-algebra operator `{other}`; expected one of: {}",
                OPS.join(", ")
            )),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Inv { .. } => "linalg_inv",
            Self::Cholesky { .. } => "linalg_cholesky_ex",
            Self::TriangularSolve { .. } => "linalg_solve_triangular",
            Self::LuFactor { .. } => "linalg_lu_factor_ex",
            Self::LuSolve { .. } => "linalg_lu_solve",
            Self::Qr { .. } => "linalg_qr",
            Self::Svd { .. } => "linalg_svd",
            Self::Eigh { .. } => "linalg_eigh",
        }
    }

    pub const fn is_complex(self) -> bool {
        match self {
            Self::Inv { complex }
            | Self::Cholesky { complex, .. }
            | Self::TriangularSolve { complex, .. }
            | Self::LuFactor { complex, .. }
            | Self::LuSolve { complex, .. }
            | Self::Qr { complex, .. }
            | Self::Svd { complex, .. }
            | Self::Eigh { complex, .. } => complex,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NodeId, ValueId};

    fn linalg_node(op: &str, inputs: usize, outputs: Vec<Option<ValueId>>) -> Node {
        let ins = (0..inputs).map(|i| Some(ValueId(i as u32))).collect();
        let mut node = Node::new_with_output_slots(NodeId(0), op, ins, outputs);
        node.set_domain(TORCH_ATEN_DOMAIN);
        node
    }

    #[test]
    fn parses_defaults_and_explicit_attributes() {
        let n = linalg_node("linalg_inv", 1, vec![Some(ValueId(10))]);
        assert_eq!(
            LinalgOp::from_node(&n).unwrap(),
            LinalgOp::Inv { complex: false }
        );
        let mut n = linalg_node("linalg_inv", 1, vec![Some(ValueId(10))]);
        n.attributes.insert("complex".into(), Attribute::Int(1));
        assert_eq!(
            LinalgOp::from_node(&n).unwrap(),
            LinalgOp::Inv { complex: true }
        );
        assert!(LinalgOp::from_node(&n).unwrap().is_complex());

        let n = linalg_node("linalg_cholesky_ex", 1, vec![Some(ValueId(10))]);
        assert_eq!(
            LinalgOp::from_node(&n).unwrap(),
            LinalgOp::Cholesky {
                upper: false,
                complex: false,
            }
        );

        let mut n = linalg_node(
            "linalg_cholesky_ex",
            1,
            vec![Some(ValueId(10)), Some(ValueId(11))],
        );
        n.attributes.insert("upper".into(), Attribute::Int(1));
        n.attributes.insert("complex".into(), Attribute::Int(1));
        assert_eq!(
            LinalgOp::from_node(&n).unwrap(),
            LinalgOp::Cholesky {
                upper: true,
                complex: true,
            }
        );

        let mut n = linalg_node("linalg_solve_triangular", 2, vec![Some(ValueId(10))]);
        assert_eq!(
            LinalgOp::from_node(&n).unwrap(),
            LinalgOp::TriangularSolve {
                upper: false,
                left: true,
                unitriangular: false,
                complex: false,
            }
        );
        n.attributes.insert("left".into(), Attribute::Int(0));
        n.attributes.insert("upper".into(), Attribute::Int(1));
        n.attributes
            .insert("unitriangular".into(), Attribute::Int(1));
        n.attributes.insert("complex".into(), Attribute::Int(1));
        assert_eq!(
            LinalgOp::from_node(&n).unwrap(),
            LinalgOp::TriangularSolve {
                upper: true,
                left: false,
                unitriangular: true,
                complex: true,
            }
        );

        let mut n = linalg_node(
            "linalg_lu_factor_ex",
            1,
            vec![Some(ValueId(10)), Some(ValueId(11)), Some(ValueId(12))],
        );
        assert_eq!(
            LinalgOp::from_node(&n).unwrap(),
            LinalgOp::LuFactor {
                pivot: true,
                complex: false,
            }
        );
        n.attributes.insert("complex".into(), Attribute::Int(1));
        assert_eq!(
            LinalgOp::from_node(&n).unwrap(),
            LinalgOp::LuFactor {
                pivot: true,
                complex: true,
            }
        );

        let mut n = linalg_node("linalg_lu_solve", 3, vec![Some(ValueId(10))]);
        assert_eq!(
            LinalgOp::from_node(&n).unwrap(),
            LinalgOp::LuSolve {
                left: true,
                adjoint: false,
                complex: false,
            }
        );
        n.attributes.insert("adjoint".into(), Attribute::Int(1));
        n.attributes.insert("complex".into(), Attribute::Int(1));
        assert_eq!(
            LinalgOp::from_node(&n).unwrap(),
            LinalgOp::LuSolve {
                left: true,
                adjoint: true,
                complex: true,
            }
        );

        let mut n = linalg_node("linalg_qr", 1, vec![None, Some(ValueId(11))]);
        n.attributes
            .insert("mode".into(), Attribute::String("r".into()));
        n.attributes.insert("complex".into(), Attribute::Int(1));
        assert_eq!(
            LinalgOp::from_node(&n).unwrap(),
            LinalgOp::Qr {
                mode: QrMode::R,
                complex: true,
            }
        );

        let mut n = linalg_node("linalg_svd", 1, vec![Some(ValueId(10))]);
        n.attributes.insert("compute_uv".into(), Attribute::Int(0));
        n.attributes.insert("complex".into(), Attribute::Int(1));
        assert_eq!(
            LinalgOp::from_node(&n).unwrap(),
            LinalgOp::Svd {
                full_matrices: true,
                compute_uv: false,
                complex: true,
            }
        );

        let mut n = linalg_node("linalg_eigh", 1, vec![Some(ValueId(10)), Some(ValueId(11))]);
        n.attributes
            .insert("uplo".into(), Attribute::String("U".into()));
        n.attributes.insert("complex".into(), Attribute::Int(1));
        assert_eq!(
            LinalgOp::from_node(&n).unwrap(),
            LinalgOp::Eigh {
                uplo: Triangle::Upper,
                complex: true,
            }
        );
    }

    #[test]
    fn rejects_invalid_attributes_and_arity() {
        let mut n = linalg_node("linalg_inv", 1, vec![Some(ValueId(10))]);
        n.attributes.insert("extra".into(), Attribute::Int(0));
        assert!(LinalgOp::from_node(&n).unwrap_err().contains("unexpected"));

        let mut n = linalg_node("linalg_inv", 1, vec![Some(ValueId(10))]);
        n.attributes.insert("complex".into(), Attribute::Int(2));
        assert!(LinalgOp::from_node(&n).unwrap_err().contains("0 or 1"));

        let mut n = linalg_node("linalg_cholesky_ex", 1, vec![Some(ValueId(10))]);
        n.attributes.insert("upper".into(), Attribute::Int(2));
        assert!(LinalgOp::from_node(&n).unwrap_err().contains("0 or 1"));

        let mut n = linalg_node("linalg_qr", 1, vec![Some(ValueId(10)), Some(ValueId(11))]);
        n.attributes
            .insert("mode".into(), Attribute::String("invalid".into()));
        assert!(LinalgOp::from_node(&n).unwrap_err().contains("mode"));

        let mut n = linalg_node("linalg_eigh", 1, vec![Some(ValueId(10)), Some(ValueId(11))]);
        n.attributes
            .insert("uplo".into(), Attribute::String("lower".into()));
        assert!(LinalgOp::from_node(&n).unwrap_err().contains("uplo"));

        let mut n = linalg_node("linalg_svd", 1, vec![Some(ValueId(10))]);
        assert!(
            LinalgOp::from_node(&n)
                .unwrap_err()
                .contains("compute_uv=1")
        );
        n.attributes.insert("extra".into(), Attribute::Int(0));
        assert!(LinalgOp::from_node(&n).unwrap_err().contains("unexpected"));
    }
}
