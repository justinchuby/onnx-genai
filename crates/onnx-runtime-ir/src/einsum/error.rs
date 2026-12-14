//! Error types for ONNX `Einsum` equation parsing, validation, and planning.

use std::fmt;

use super::{EinsumAxis, EinsumAxisRef, EinsumLabel, EinsumSchema};
use crate::DataType;

/// Which checked static product overflowed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EinsumOverflowTarget {
    /// Full element count for an input.
    Input(usize),
    /// Full output element count.
    Output,
    /// Flattened BMM batch product.
    GemmBatch,
    /// Flattened GEMM `M`.
    GemmM,
    /// Flattened GEMM `K`.
    GemmK,
    /// Flattened GEMM `N`.
    GemmN,
}

impl fmt::Display for EinsumOverflowTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(input) => write!(f, "input #{input} element count"),
            Self::Output => f.write_str("output element count"),
            Self::GemmBatch => f.write_str("flattened GEMM batch"),
            Self::GemmM => f.write_str("flattened GEMM M"),
            Self::GemmK => f.write_str("flattened GEMM K"),
            Self::GemmN => f.write_str("flattened GEMM N"),
        }
    }
}

/// Side of the normalized equation containing a syntax error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EinsumEquationSide {
    /// A left-hand-side input term.
    Input(usize),
    /// The explicit output term.
    Output,
}

impl fmt::Display for EinsumEquationSide {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(input) => write!(f, "input term #{input}"),
            Self::Output => f.write_str("output term"),
        }
    }
}

/// Structured cause of a planning failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EinsumPlanErrorKind {
    /// Einsum requires at least one input.
    NoInputs,
    /// Equation term count does not match node input count.
    InputCount {
        /// Terms in the equation.
        equation_terms: usize,
        /// Inputs supplied by the caller.
        inputs: usize,
    },
    /// More than one explicit-output arrow was present.
    MultipleOutputArrows,
    /// A term contained a character outside ASCII letters and one `...`.
    InvalidCharacter {
        /// Input or output term.
        side: EinsumEquationSide,
        /// Byte offset in the normalized term.
        offset: usize,
        /// Rejected character.
        found: char,
    },
    /// A term contained multiple ellipses.
    MultipleEllipses {
        /// Input or output term.
        side: EinsumEquationSide,
    },
    /// An input has no dtype metadata.
    MissingInputDtype {
        /// Input index.
        input: usize,
    },
    /// An input has no shape/rank metadata.
    MissingInputShape {
        /// Input index.
        input: usize,
    },
    /// An input uses a dtype outside the Einsum type constraint.
    UnsupportedInputDtype {
        /// Input index.
        input: usize,
        /// Rejected dtype.
        dtype: DataType,
    },
    /// Inputs do not share the single variadic type parameter `T`.
    InputDtypeMismatch {
        /// Input index.
        input: usize,
        /// Dtype established by the first available input type.
        expected: DataType,
        /// Rejected dtype.
        actual: DataType,
    },
    /// A term's named labels cannot describe its input rank.
    InputRankMismatch {
        /// Input index.
        input: usize,
        /// Actual rank.
        rank: usize,
        /// Number of named labels.
        named_labels: usize,
        /// Whether the term contains an ellipsis.
        has_ellipsis: bool,
    },
    /// Two explicit ellipses expand to different numbers of dimensions.
    EllipsisRankMismatch {
        /// First input term containing an ellipsis.
        first_input: usize,
        /// Expansion rank established by the first ellipsis.
        first_rank: usize,
        /// Later input term containing an incompatible ellipsis.
        input: usize,
        /// Expansion rank of the incompatible ellipsis.
        rank: usize,
    },
    /// Concrete shapes supplied to an existing plan have the wrong count.
    ResolvedInputCountMismatch {
        /// Count used to build the plan.
        expected: usize,
        /// Count supplied for execution.
        found: usize,
    },
    /// A concrete execution shape has the wrong rank.
    ResolvedInputRankMismatch {
        /// Input index.
        input: usize,
        /// Rank used to build the plan.
        expected: usize,
        /// Rank supplied for execution.
        found: usize,
    },
    /// A concrete execution shape disagrees with a statically admitted axis.
    ResolvedInputDimensionMismatch {
        /// Input index.
        input: usize,
        /// Physical input axis.
        axis: usize,
        /// Extent used to build the plan.
        expected: usize,
        /// Extent supplied for execution.
        found: usize,
    },
    /// A named label's occurrence counter overflowed.
    LabelMultiplicityOverflow {
        /// Label being counted.
        label: EinsumLabel,
    },
    /// The explicit output repeats a label.
    DuplicateOutputLabel {
        /// Repeated label.
        label: EinsumLabel,
    },
    /// The explicit output names a label absent from all inputs.
    OutputLabelMissingFromInputs {
        /// Missing label.
        label: EinsumLabel,
    },
    /// Equal-label dimensions are statically incompatible.
    LabelDimensionMismatch {
        /// Repeated/shared label.
        label: EinsumLabel,
        /// First conflicting physical axis.
        first: EinsumAxisRef,
        /// First extent.
        first_size: usize,
        /// Second conflicting physical axis.
        second: EinsumAxisRef,
        /// Second extent.
        second_size: usize,
    },
    /// Ellipsis dimensions are statically broadcast-incompatible.
    EllipsisDimensionMismatch {
        /// Canonical left-to-right ellipsis axis.
        axis: usize,
        /// First conflicting physical axis.
        first: EinsumAxisRef,
        /// First extent.
        first_size: usize,
        /// Second conflicting physical axis.
        second: EinsumAxisRef,
        /// Second extent.
        second_size: usize,
    },
    /// A fully static geometry product exceeded `usize`.
    GeometryOverflow {
        /// Product that overflowed.
        target: EinsumOverflowTarget,
    },
}

/// An actionable Einsum planning error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumPlanError {
    equation: String,
    kind: EinsumPlanErrorKind,
    schema: Option<EinsumSchema>,
}

impl EinsumPlanError {
    pub(super) fn new(equation: &str, kind: EinsumPlanErrorKind) -> Self {
        Self {
            equation: equation.to_owned(),
            kind,
            schema: None,
        }
    }

    pub(super) fn new_for_schema(
        equation: &str,
        kind: EinsumPlanErrorKind,
        schema: EinsumSchema,
    ) -> Self {
        Self {
            equation: equation.to_owned(),
            kind,
            schema: Some(schema),
        }
    }

    /// The normalized equation that failed.
    pub fn equation(&self) -> &str {
        &self.equation
    }

    /// The structured failure cause.
    pub const fn kind(&self) -> &EinsumPlanErrorKind {
        &self.kind
    }

    /// Resolved schema associated with this failure, when schema-specific.
    pub const fn schema(&self) -> Option<EinsumSchema> {
        self.schema
    }

    /// Whether this error represents incomplete graph metadata rather than a
    /// malformed or incompatible einsum.
    pub const fn is_incomplete_metadata(&self) -> bool {
        matches!(
            self.kind,
            EinsumPlanErrorKind::MissingInputDtype { .. }
                | EinsumPlanErrorKind::MissingInputShape { .. }
        )
    }
}

impl fmt::Display for EinsumPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Einsum equation `{}`: ", self.equation)?;
        match &self.kind {
            EinsumPlanErrorKind::NoInputs => f.write_str("expected at least one input, found none"),
            EinsumPlanErrorKind::InputCount {
                equation_terms,
                inputs,
            } => write!(
                f,
                "equation has {equation_terms} input terms but the node has {inputs} inputs"
            ),
            EinsumPlanErrorKind::MultipleOutputArrows => {
                f.write_str("contains more than one `->` output separator")
            }
            EinsumPlanErrorKind::InvalidCharacter {
                side,
                offset,
                found,
            } => write!(
                f,
                "{side} has invalid character `{found}` at normalized byte offset {offset}; expected case-sensitive ASCII letters or one `...`"
            ),
            EinsumPlanErrorKind::MultipleEllipses { side } => {
                write!(f, "{side} contains more than one ellipsis")
            }
            EinsumPlanErrorKind::MissingInputDtype { input } => {
                write!(f, "input #{input} has no available tensor dtype")
            }
            EinsumPlanErrorKind::MissingInputShape { input } => {
                write!(f, "input #{input} has no available tensor shape/rank")
            }
            EinsumPlanErrorKind::UnsupportedInputDtype { input, dtype } => {
                let schema = self.schema.unwrap_or(EinsumSchema::V12);
                write!(
                    f,
                    "input #{input} has dtype {dtype:?}, which is not admitted by {schema}; expected \
                     Uint8, Uint16, Uint32, Uint64, Int8, Int16, Int32, Int64, Float16, Float32, or \
                     Float64{}. HOW: cast every operand to a schema-supported homogeneous dtype or \
                     import ai.onnx opset 28+ when BFloat16 is required",
                    if schema == EinsumSchema::V28 {
                        ", or BFloat16"
                    } else {
                        ""
                    }
                )
            }
            EinsumPlanErrorKind::InputDtypeMismatch {
                input,
                expected,
                actual,
            } => write!(
                f,
                "input #{input} has dtype {actual:?}, but another known input established homogeneous dtype {expected:?}"
            ),
            EinsumPlanErrorKind::InputRankMismatch {
                input,
                rank,
                named_labels,
                has_ellipsis,
            } => {
                if *has_ellipsis {
                    write!(
                        f,
                        "input #{input} rank {rank} is smaller than its {named_labels} named labels, so `...` cannot expand"
                    )
                } else {
                    write!(
                        f,
                        "input #{input} rank {rank} does not match its {named_labels} equation labels"
                    )
                }
            }
            EinsumPlanErrorKind::EllipsisRankMismatch {
                first_input,
                first_rank,
                input,
                rank,
            } => write!(
                f,
                "input term #{input} explicit ellipsis has expansion rank {rank}, but input term #{first_input} explicit ellipsis has expansion rank {first_rank}; ONNX Einsum requires every explicit ellipsis to represent the same number of dimensions"
            ),
            EinsumPlanErrorKind::ResolvedInputCountMismatch { expected, found } => write!(
                f,
                "plan was built for {expected} inputs, but execution supplied {found}"
            ),
            EinsumPlanErrorKind::ResolvedInputRankMismatch {
                input,
                expected,
                found,
            } => write!(
                f,
                "plan was built for input #{input} rank {expected}, but execution supplied rank {found}"
            ),
            EinsumPlanErrorKind::ResolvedInputDimensionMismatch {
                input,
                axis,
                expected,
                found,
            } => write!(
                f,
                "plan fixed input #{input} axis {axis} at {expected}, but execution supplied {found}"
            ),
            EinsumPlanErrorKind::LabelMultiplicityOverflow { label } => {
                write!(f, "occurrence count for label `{label}` overflowed")
            }
            EinsumPlanErrorKind::DuplicateOutputLabel { label } => {
                write!(f, "output label `{label}` appears more than once")
            }
            EinsumPlanErrorKind::OutputLabelMissingFromInputs { label } => {
                write!(f, "output label `{label}` does not appear in any input")
            }
            EinsumPlanErrorKind::LabelDimensionMismatch {
                label,
                first,
                first_size,
                second,
                second_size,
            } => write!(
                f,
                "label `{label}` requires equal dimensions, but input #{} axis {} is {first_size} and input #{} axis {} is {second_size}",
                first.input, first.axis, second.input, second.axis
            ),
            EinsumPlanErrorKind::EllipsisDimensionMismatch {
                axis,
                first,
                first_size,
                second,
                second_size,
            } => write!(
                f,
                "ellipsis axis #{axis} cannot broadcast input #{} axis {} ({first_size}) with input #{} axis {} ({second_size})",
                first.input, first.axis, second.input, second.axis
            ),
            EinsumPlanErrorKind::GeometryOverflow { target } => {
                write!(f, "{target} overflows `usize`; use smaller dimensions")
            }
        }
    }
}

impl std::error::Error for EinsumPlanError {}

/// Failure while resolving the schema and building an Einsum plan for an
/// imported opset.
///
/// This separate new error keeps the pre-existing exhaustive
/// [`EinsumPlanErrorKind`] variant set source-compatible.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EinsumOpsetPlanError {
    /// The effective imported `ai.onnx` opset predates `Einsum-12`.
    UnsupportedOpset {
        /// Normalized equation being planned.
        equation: String,
        /// Effective imported opset.
        imported_opset: u64,
    },
    /// The resolved schema accepted the opset, but equation planning failed.
    Planning(EinsumPlanError),
}

impl EinsumOpsetPlanError {
    /// The underlying equation-planning error, when schema resolution passed.
    pub const fn plan_error(&self) -> Option<&EinsumPlanError> {
        match self {
            Self::Planning(error) => Some(error),
            Self::UnsupportedOpset { .. } => None,
        }
    }

    /// Whether this error represents incomplete graph metadata.
    pub const fn is_incomplete_metadata(&self) -> bool {
        match self {
            Self::Planning(error) => error.is_incomplete_metadata(),
            Self::UnsupportedOpset { .. } => false,
        }
    }
}

impl fmt::Display for EinsumOpsetPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedOpset {
                equation,
                imported_opset,
            } => write!(
                f,
                "Einsum equation `{equation}`: effective ai.onnx opset {imported_opset} predates Einsum-12; HOW: export this node with ai.onnx opset >= 12"
            ),
            Self::Planning(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for EinsumOpsetPlanError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Planning(error) => Some(error),
            Self::UnsupportedOpset { .. } => None,
        }
    }
}

/// Failure while resolving a shape-only contraction tree with a caller-owned
/// intermediate element width.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EinsumConcretePlanError {
    /// Runtime tree re-scoring requires a non-zero fixed-width element size.
    InvalidElementSize {
        /// Normalized equation being resolved.
        equation: String,
        /// Rejected byte width.
        element_size: usize,
    },
    /// Concrete input shapes violate the validated plan.
    Planning(EinsumPlanError),
}

impl EinsumConcretePlanError {
    /// The underlying concrete-shape planning error, when present.
    pub const fn plan_error(&self) -> Option<&EinsumPlanError> {
        match self {
            Self::Planning(error) => Some(error),
            Self::InvalidElementSize { .. } => None,
        }
    }
}

impl fmt::Display for EinsumConcretePlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidElementSize {
                equation,
                element_size,
            } => write!(
                f,
                "Einsum equation `{equation}`: runtime contraction-tree re-score received element size {element_size}; provide a non-zero fixed-width dtype byte size"
            ),
            Self::Planning(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for EinsumConcretePlanError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Planning(error) => Some(error),
            Self::InvalidElementSize { .. } => None,
        }
    }
}

/// Failure while resolving a plan's output shape with caller-owned symbolic
/// dimensions.
#[derive(Debug, PartialEq, Eq)]
pub enum EinsumResolveError<E> {
    /// The caller did not provide the same number of shapes used to build the
    /// plan.
    InputCount {
        /// Expected shape count.
        expected: usize,
        /// Supplied shape count.
        found: usize,
    },
    /// A supplied rank differs from the rank used to build the plan.
    InputRank {
        /// Input index.
        input: usize,
        /// Planned rank.
        expected: usize,
        /// Supplied rank.
        found: usize,
    },
    /// The caller's symbolic broadcast resolver rejected an ellipsis axis.
    Broadcast {
        /// Logical ellipsis axis.
        axis: EinsumAxis,
        /// Resolver-specific cause.
        source: E,
    },
}
