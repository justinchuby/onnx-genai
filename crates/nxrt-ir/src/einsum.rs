//! Canonical, execution-provider-neutral planning for ONNX `Einsum`.
//!
//! [`EinsumPlan`] is the typed, parsed, and validated representation used by
//! shape inference and typed execution-provider admission. [`EinsumShapePlan`]
//! carries the same structural contract for factories that receive shapes but
//! no dtype. Both carry an explicit resolved schema proof, record logical axes,
//! diagonal groups, equality/broadcast constraints, output order, reductions,
//! a universal generic index program, and bounded contraction-planner output.
//! Consumers never need to reparse an equation, infer schema from a dtype, or
//! treat GEMM compatibility as the semantic boundary.

use std::collections::BTreeMap;
use std::fmt;

use crate::{DataType, Dim};

mod classify;
mod error;
mod plan;
#[cfg(test)]
mod tests;
mod tree;

pub use error::{
    EinsumConcretePlanError, EinsumEquationSide, EinsumOpsetPlanError, EinsumOverflowTarget,
    EinsumPlanError, EinsumPlanErrorKind, EinsumResolveError,
};
use plan::{
    InputMeta, ParsedEquation, build_shape_plan, checked_usize_product, concrete_axis_product,
    display_axes, is_base_numeric_dtype, normalize_equation, validate_inputs,
    validate_partial_input_shapes,
};

pub use tree::{
    EinsumBinaryContractionPlan, EinsumBinaryLowering, EinsumConcreteContractionTreeCandidate,
    EinsumConcreteContractionTreePlan, EinsumContractionCost, EinsumContractionTreeCandidate,
    EinsumContractionTreeCandidateId, EinsumContractionTreeCandidatePlan,
    EinsumContractionTreeCandidateUnsupportedReason, EinsumContractionTreePlan,
    EinsumContractionTreeStep, EinsumCostBound, EinsumCostMetric, EinsumPlannerBudget,
    EinsumPlannerFallbackReason, EinsumPlannerQuality, EinsumPlannerUsage,
    EinsumResolvedContractionCost, EinsumSupportedContractionTreeCandidate,
    EinsumTemporaryStoragePolicy, EinsumTemporaryValuePlan, EinsumUnaryReductionPlan,
    EinsumValueId,
};

/// The ONNX `Einsum` schema selected by the imported `ai.onnx` opset.
///
/// This is a proof value: model-facing code resolves it from the effective
/// imported opset once, then passes it through validation, shape inference, and
/// execution-provider planning. Dtype legality is never inferred from the
/// dtype itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EinsumSchema {
    /// `Einsum-12`, selected by imported opsets 12 through 27.
    V12,
    /// `Einsum-28`, selected by imported opset 28 and later.
    V28,
}

impl EinsumSchema {
    /// Resolve the applicable schema from the effective imported `ai.onnx`
    /// opset.
    pub fn resolve(imported_opset: u64) -> Result<Self, EinsumSchemaError> {
        match imported_opset {
            0..=11 => Err(EinsumSchemaError { imported_opset }),
            12..=27 => Ok(Self::V12),
            28.. => Ok(Self::V28),
        }
    }

    /// The schema's ONNX `since_version`.
    pub const fn since_version(self) -> u64 {
        match self {
            Self::V12 => 12,
            Self::V28 => 28,
        }
    }

    /// Whether `dtype` is admitted by this schema's `T` constraint.
    pub const fn supports_dtype(self, dtype: DataType) -> bool {
        is_base_numeric_dtype(dtype) || matches!((self, dtype), (Self::V28, DataType::BFloat16))
    }

    /// Whether the standalone native runtime can execute `dtype` under this
    /// schema revision without changing the node's resolved opset.
    ///
    /// BFloat16 was added to the authoritative type constraint in Einsum-28,
    /// but the operator semantics are unchanged from Einsum-12. Schema-facing
    /// validation and plugin contracts continue to use [`Self::supports_dtype`].
    pub const fn supports_native_dtype(self, dtype: DataType) -> bool {
        self.supports_dtype(dtype) || matches!(dtype, DataType::BFloat16)
    }
}

impl fmt::Display for EinsumSchema {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Einsum-{}", self.since_version())
    }
}

/// An imported opset that cannot select an ONNX `Einsum` schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EinsumSchemaError {
    imported_opset: u64,
}

impl EinsumSchemaError {
    /// Rejected effective `ai.onnx` opset.
    pub const fn imported_opset(self) -> u64 {
        self.imported_opset
    }
}

impl fmt::Display for EinsumSchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ai.onnx opset {} cannot select Einsum: the operator was introduced in opset 12",
            self.imported_opset
        )
    }
}

impl std::error::Error for EinsumSchemaError {}

/// A dimension value that can expose a statically known extent to the planner.
///
/// Dynamic/symbolic dimensions return `None`. The plan preserves their runtime
/// equality or broadcast requirements as [`EinsumLogicalAxis`] constraints.
pub trait EinsumDimensionValue {
    /// Return the non-negative static extent, when known.
    fn einsum_static_size(&self) -> Option<usize>;
}

impl EinsumDimensionValue for usize {
    fn einsum_static_size(&self) -> Option<usize> {
        Some(*self)
    }
}

impl EinsumDimensionValue for Dim {
    fn einsum_static_size(&self) -> Option<usize> {
        self.as_static()
    }
}

/// One input supplied to [`EinsumPlan::build`].
///
/// Optional dtype/shape fields let callers faithfully represent incomplete
/// graph metadata. The planner rejects either absence explicitly; permissive
/// shape inference may then choose to leave its output unresolved.
#[derive(Clone, Copy, Debug)]
pub struct EinsumInput<'a, D> {
    dtype: Option<DataType>,
    shape: Option<&'a [D]>,
}

impl<'a, D> EinsumInput<'a, D> {
    /// An input whose dtype and shape are both available.
    pub const fn new(dtype: DataType, shape: &'a [D]) -> Self {
        Self {
            dtype: Some(dtype),
            shape: Some(shape),
        }
    }

    /// An input assembled from possibly incomplete graph metadata.
    pub const fn from_optional(dtype: Option<DataType>, shape: Option<&'a [D]>) -> Self {
        Self { dtype, shape }
    }

    /// The input dtype, when available.
    pub const fn dtype(self) -> Option<DataType> {
        self.dtype
    }

    /// The input shape, when available.
    pub const fn shape(self) -> Option<&'a [D]> {
        self.shape
    }
}

/// A normalized ASCII einsum label.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EinsumLabel(u8);

impl EinsumLabel {
    /// The label as an ASCII character.
    pub const fn as_char(self) -> char {
        self.0 as char
    }
}

impl fmt::Display for EinsumLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.as_char().to_string())
    }
}

/// A canonical logical axis in an einsum expression.
///
/// Ellipsis axes are numbered left-to-right after expanding every explicit
/// ellipsis to the common rank required by the ONNX Einsum schema. Operands without an
/// ellipsis simply do not contain those axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EinsumAxis {
    /// A broadcast axis expanded from `...`.
    Ellipsis(usize),
    /// A named equation label.
    Label(EinsumLabel),
}

impl fmt::Display for EinsumAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ellipsis(index) => write!(f, "ellipsis axis #{index}"),
            Self::Label(label) => write!(f, "label `{label}`"),
        }
    }
}

/// One physical input axis participating in a logical einsum axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EinsumAxisRef {
    input: usize,
    axis: usize,
}

impl EinsumAxisRef {
    /// The zero-based input index.
    pub const fn input(self) -> usize {
        self.input
    }

    /// The zero-based physical axis in that input.
    pub const fn axis(self) -> usize {
        self.axis
    }
}

/// The statically known portion of an einsum extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EinsumDimension {
    /// A concrete extent.
    Static(usize),
    /// A symbolic or otherwise unknown extent.
    Dynamic,
}

impl EinsumDimension {
    /// The concrete extent, when statically known.
    pub const fn as_static(self) -> Option<usize> {
        match self {
            Self::Static(value) => Some(value),
            Self::Dynamic => None,
        }
    }
}

/// The compatibility rule for all occurrences of a logical axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EinsumDimensionRule {
    /// Named labels must have exactly equal extents.
    Equal,
    /// Right-aligned ellipsis dimensions follow NumPy broadcast rules.
    Broadcast,
}

/// The canonical description of one logical axis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumLogicalAxis {
    axis: EinsumAxis,
    occurrences: Vec<EinsumAxisRef>,
    dimension: EinsumDimension,
    rule: EinsumDimensionRule,
    requires_runtime_check: bool,
    representative: EinsumAxisRef,
    output_position: Option<usize>,
}

impl EinsumLogicalAxis {
    /// The logical label or expanded ellipsis axis.
    pub const fn axis(&self) -> EinsumAxis {
        self.axis
    }

    /// All physical axes governed by this logical axis.
    pub fn occurrences(&self) -> &[EinsumAxisRef] {
        &self.occurrences
    }

    /// The statically resolved extent, or [`EinsumDimension::Dynamic`].
    pub const fn dimension(&self) -> EinsumDimension {
        self.dimension
    }

    /// Equality for labels, broadcasting for ellipsis axes.
    pub const fn rule(&self) -> EinsumDimensionRule {
        self.rule
    }

    /// Whether concrete execution must re-check this dynamic constraint.
    pub const fn requires_runtime_check(&self) -> bool {
        self.requires_runtime_check
    }

    /// The physical dimension selected for a named output label.
    ///
    /// A concrete occurrence wins over a dynamic one; otherwise the last
    /// occurrence wins, matching the prior shape-inference representative
    /// behavior.
    pub const fn representative(&self) -> EinsumAxisRef {
        self.representative
    }

    /// This axis's position in the output, or `None` when it is reduced.
    pub const fn output_position(&self) -> Option<usize> {
        self.output_position
    }
}

/// A unique logical axis in one operand, after repeated-label axes are folded
/// into a diagonal view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumOperandAxis {
    axis: EinsumAxis,
    input_axes: Vec<usize>,
    dimension: EinsumDimension,
}

impl EinsumOperandAxis {
    /// The logical axis.
    pub const fn axis(&self) -> EinsumAxis {
        self.axis
    }

    /// Physical axes combined into this axis. More than one means diagonal
    /// extraction; a strided view uses the sum of those axes' strides.
    pub fn input_axes(&self) -> &[usize] {
        &self.input_axes
    }

    /// The statically resolved extent within this operand.
    pub const fn dimension(&self) -> EinsumDimension {
        self.dimension
    }
}

/// The canonical mapping for one input operand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumOperandPlan {
    input: usize,
    rank: usize,
    has_ellipsis: bool,
    ellipsis_rank: usize,
    shape: Vec<EinsumDimension>,
    axes: Vec<EinsumAxis>,
    unique_axes: Vec<EinsumOperandAxis>,
    diagonal_axis_indices: Vec<usize>,
    static_numel: Option<usize>,
}

impl EinsumOperandPlan {
    /// The input index.
    pub const fn input(&self) -> usize {
        self.input
    }

    /// The original input rank.
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Whether the source term contained `...`, including a zero-rank
    /// ellipsis in a scalar/fully-named input.
    pub const fn has_ellipsis(&self) -> bool {
        self.has_ellipsis
    }

    /// Number of physical axes consumed by this operand's ellipsis.
    pub const fn ellipsis_rank(&self) -> usize {
        self.ellipsis_rank
    }

    /// Static/dynamic shape summary used to admit this operand.
    pub fn shape(&self) -> &[EinsumDimension] {
        &self.shape
    }

    /// Logical axis for every physical input axis.
    pub fn axes(&self) -> &[EinsumAxis] {
        &self.axes
    }

    /// Unique logical axes in first-physical-occurrence order.
    pub fn unique_axes(&self) -> &[EinsumOperandAxis] {
        &self.unique_axes
    }

    /// Indices into [`Self::unique_axes`] whose physical-axis list extracts a
    /// diagonal.
    pub fn diagonal_axis_indices(&self) -> &[usize] {
        &self.diagonal_axis_indices
    }

    /// Static element count when every dimension is known.
    pub const fn static_numel(&self) -> Option<usize> {
        self.static_numel
    }
}

/// A pure view/permutation of one input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumPermutationPlan {
    input: usize,
    output_to_operand_axis: Vec<usize>,
}

impl EinsumPermutationPlan {
    /// The source input.
    pub const fn input(&self) -> usize {
        self.input
    }

    /// For each output axis, the source index in
    /// [`EinsumOperandPlan::unique_axes`].
    pub fn output_to_operand_axis(&self) -> &[usize] {
        &self.output_to_operand_axis
    }

    /// Whether no axis reorder is required.
    pub fn is_identity(&self) -> bool {
        self.output_to_operand_axis
            .iter()
            .copied()
            .eq(0..self.output_to_operand_axis.len())
    }
}

/// An elementwise product and/or reduction lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumReductionPlan {
    iteration_axes: Vec<EinsumAxis>,
    output_rank: usize,
    operand_axis_mappings: Vec<Vec<usize>>,
}

impl EinsumReductionPlan {
    /// Iteration order: output axes first, followed by reduction axes.
    pub fn iteration_axes(&self) -> &[EinsumAxis] {
        &self.iteration_axes
    }

    /// The number of leading iteration axes retained in the output.
    pub const fn output_rank(&self) -> usize {
        self.output_rank
    }

    /// Per input, map each unique operand axis to an iteration-axis index.
    pub fn operand_axis_mappings(&self) -> &[Vec<usize>] {
        &self.operand_axis_mappings
    }
}

/// Overflow semantics for integer Einsum arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EinsumIntegerOverflowSemantics {
    /// Every multiply/add is defined modulo `2^width`, matching the homogeneous
    /// fixed-width tensor dtype without invoking host-language signed-overflow
    /// undefined behavior.
    WrappingModuloPowerOfTwo,
}

/// Backend-neutral accumulation and intermediate-storage policy.
///
/// Fast-path selection is intentionally absent. An EP may choose scalar,
/// vector, GEMM, or tiled execution, but it must preserve these precision and
/// final-rounding boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EinsumPrecisionPolicy {
    input_output_dtype: DataType,
    accumulator_dtype: DataType,
    intermediate_dtype: DataType,
    narrow_once_at_output: bool,
    integer_overflow: Option<EinsumIntegerOverflowSemantics>,
}

impl EinsumPrecisionPolicy {
    fn for_dtype(dtype: DataType) -> Self {
        match dtype {
            DataType::Float16 | DataType::BFloat16 => Self {
                input_output_dtype: dtype,
                accumulator_dtype: DataType::Float32,
                intermediate_dtype: DataType::Float32,
                narrow_once_at_output: true,
                integer_overflow: None,
            },
            DataType::Float32 | DataType::Float64 => Self {
                input_output_dtype: dtype,
                accumulator_dtype: dtype,
                intermediate_dtype: dtype,
                narrow_once_at_output: false,
                integer_overflow: None,
            },
            DataType::Uint8
            | DataType::Uint16
            | DataType::Uint32
            | DataType::Uint64
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64 => Self {
                input_output_dtype: dtype,
                accumulator_dtype: dtype,
                intermediate_dtype: dtype,
                narrow_once_at_output: false,
                integer_overflow: Some(EinsumIntegerOverflowSemantics::WrappingModuloPowerOfTwo),
            },
            _ => unreachable!("schema validation admits only Einsum numeric dtypes"),
        }
    }

    /// Resolve the precision contract for a dtype admitted by `schema`.
    ///
    /// Shape-only execution-provider factories can use this at runtime without
    /// reparsing the equation or reconstructing the schema/type table.
    pub fn for_schema(schema: EinsumSchema, dtype: DataType) -> Option<Self> {
        if schema.supports_dtype(dtype) {
            Some(Self::for_dtype(dtype))
        } else {
            None
        }
    }

    /// Native-runtime precision policy for an already-resolved schema.
    pub fn for_native_schema(schema: EinsumSchema, dtype: DataType) -> Option<Self> {
        if schema.supports_native_dtype(dtype) {
            Some(Self::for_dtype(dtype))
        } else {
            None
        }
    }

    /// Homogeneous ONNX input/output dtype.
    pub const fn input_output_dtype(self) -> DataType {
        self.input_output_dtype
    }

    /// Dtype used for multiplication and accumulation.
    pub const fn accumulator_dtype(self) -> DataType {
        self.accumulator_dtype
    }

    /// Dtype used for every non-final materialized intermediate.
    pub const fn intermediate_dtype(self) -> DataType {
        self.intermediate_dtype
    }

    /// Whether the accumulator/intermediate is narrowed exactly once, when the
    /// final output tensor is written.
    pub const fn narrow_once_at_output(self) -> bool {
        self.narrow_once_at_output
    }

    /// Defined fixed-width integer overflow behavior, when applicable.
    pub const fn integer_overflow(self) -> Option<EinsumIntegerOverflowSemantics> {
        self.integer_overflow
    }

    /// Fixed byte width charged for materialized intermediates.
    pub fn intermediate_element_size(self) -> usize {
        self.intermediate_dtype.byte_size()
    }
}

/// Index mapping for one source operand in the universal generic program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumOperandIndexProgram {
    input: usize,
    physical_axis_to_iteration_axis: Vec<usize>,
    physical_axis_broadcasts_when_one: Vec<bool>,
}

impl EinsumOperandIndexProgram {
    /// Source operand index.
    pub const fn input(&self) -> usize {
        self.input
    }

    /// For every physical source axis, the generic iteration-axis index.
    ///
    /// Repeated labels map multiple physical axes to the same index, which is
    /// the diagonal constraint. Missing axes are implicit broadcast axes.
    pub fn physical_axis_to_iteration_axis(&self) -> &[usize] {
        &self.physical_axis_to_iteration_axis
    }

    /// Per physical axis, whether extent `1` means use source index zero while
    /// the logical ellipsis iteration axis expands to a larger extent.
    pub fn physical_axis_broadcasts_when_one(&self) -> &[bool] {
        &self.physical_axis_broadcasts_when_one
    }
}

/// Universal, backend-neutral loop/index program for a legal equation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumIndexProgram {
    iteration_axes: Vec<EinsumAxis>,
    output_rank: usize,
    operands: Vec<EinsumOperandIndexProgram>,
}

impl EinsumIndexProgram {
    /// Iteration order: requested output axes first, followed by every reduced
    /// axis in canonical order.
    pub fn iteration_axes(&self) -> &[EinsumAxis] {
        &self.iteration_axes
    }

    /// Number of leading iteration axes retained in the output.
    pub const fn output_rank(&self) -> usize {
        self.output_rank
    }

    /// Physical-to-logical index maps for every operand.
    pub fn operands(&self) -> &[EinsumOperandIndexProgram] {
        &self.operands
    }
}

/// Mandatory generic-native fallback for every schema-valid equation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumGenericNativePlan {
    index_program: EinsumIndexProgram,
}

impl EinsumGenericNativePlan {
    /// Generic loop/index program. EPs may tile it to obey a memory ceiling.
    pub const fn index_program(&self) -> &EinsumIndexProgram {
        &self.index_program
    }
}

/// Complete semantic plan independent of any one fast-path family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumSemanticPlan {
    generic_native: EinsumGenericNativePlan,
    contraction_tree: Option<EinsumContractionTreePlan>,
}

impl EinsumSemanticPlan {
    /// Universal fallback that exists for every legal equation.
    pub const fn generic_native(&self) -> &EinsumGenericNativePlan {
        &self.generic_native
    }

    /// Bounded binary contraction plan for multi-operand equations.
    ///
    /// This is available even when a simpler classification (for example an
    /// outer product) is also present, so GEMM is an optimization subtype
    /// rather than the semantic boundary.
    pub const fn contraction_tree(&self) -> Option<&EinsumContractionTreePlan> {
        self.contraction_tree.as_ref()
    }
}

/// Memory-aware semantic execution choice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EinsumExecutionSelection {
    /// Execute the named bounded contraction-tree candidate.
    ContractionTree(EinsumContractionTreeCandidateId),
    /// Execute/tile the mandatory universal index program.
    GenericNative,
}

/// Flattened GEMM/BMM geometry known at planning time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumGemmGeometry {
    batch_shape: Vec<EinsumDimension>,
    batch: EinsumDimension,
    m: EinsumDimension,
    k: EinsumDimension,
    n: EinsumDimension,
}

/// Fully concrete checked GEMM/BMM geometry resolved from a canonical plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumConcreteGemmGeometry {
    batch_shape: Vec<usize>,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
}

impl EinsumConcreteGemmGeometry {
    /// Concrete broadcast batch shape.
    pub fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    /// Product of batch dimensions.
    pub const fn batch(&self) -> usize {
        self.batch
    }

    /// Flattened GEMM `M`.
    pub const fn m(&self) -> usize {
        self.m
    }

    /// Flattened GEMM `K`.
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Flattened GEMM `N`.
    pub const fn n(&self) -> usize {
        self.n
    }
}

impl EinsumGemmGeometry {
    /// Canonical broadcast batch shape.
    pub fn batch_shape(&self) -> &[EinsumDimension] {
        &self.batch_shape
    }

    /// Product of the batch extents.
    pub const fn batch(&self) -> EinsumDimension {
        self.batch
    }

    /// Product of left-free extents, or `1` for a vector/dot-product side.
    pub const fn m(&self) -> EinsumDimension {
        self.m
    }

    /// Product of contracted extents.
    pub const fn k(&self) -> EinsumDimension {
        self.k
    }

    /// Product of right-free extents, or `1` for a vector/dot-product side.
    pub const fn n(&self) -> EinsumDimension {
        self.n
    }
}

/// A binary contraction directly lowerable to GEMM/BMM after diagonal views,
/// singleton insertion, permutation, and flattening.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumContractionPlan {
    batch_axes: Vec<EinsumAxis>,
    left_free_axes: Vec<EinsumAxis>,
    contract_axes: Vec<EinsumAxis>,
    right_free_axes: Vec<EinsumAxis>,
    left_axis_order: Vec<Option<usize>>,
    right_axis_order: Vec<Option<usize>>,
    output_permutation: Vec<usize>,
    geometry: EinsumGemmGeometry,
}

impl EinsumContractionPlan {
    /// Canonical B/BMM batch axes. Named axes are equal; ellipsis axes may
    /// broadcast and may be absent (`1`) on either operand.
    pub fn batch_axes(&self) -> &[EinsumAxis] {
        &self.batch_axes
    }

    /// Axes flattened into GEMM `M`.
    pub fn left_free_axes(&self) -> &[EinsumAxis] {
        &self.left_free_axes
    }

    /// Axes flattened into GEMM `K`.
    pub fn contract_axes(&self) -> &[EinsumAxis] {
        &self.contract_axes
    }

    /// Axes flattened into GEMM `N`.
    pub fn right_free_axes(&self) -> &[EinsumAxis] {
        &self.right_free_axes
    }

    /// Target left layout `[batch..., M..., K...]`. Each entry is an index into
    /// input 0's unique axes; `None` inserts a broadcast singleton.
    pub fn left_axis_order(&self) -> &[Option<usize>] {
        &self.left_axis_order
    }

    /// Target right layout `[batch..., K..., N...]`. Each entry is an index into
    /// input 1's unique axes; `None` inserts a broadcast singleton.
    pub fn right_axis_order(&self) -> &[Option<usize>] {
        &self.right_axis_order
    }

    /// For every requested output axis, its index in the canonical GEMM result
    /// `[batch..., M..., N...]`.
    pub fn output_permutation(&self) -> &[usize] {
        &self.output_permutation
    }

    /// Statically known flattened geometry.
    pub const fn geometry(&self) -> &EinsumGemmGeometry {
        &self.geometry
    }
}

/// Why a legal einsum was not one of the native lowering classes implemented
/// by the original shared foundation.
///
/// This type remains public for source compatibility. New planning code uses
/// [`EinsumPlanningClassification`] and the universal semantic plan instead of
/// producing these reasons.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EinsumUnsupportedReason {
    /// A reduced label couples three or more operands.
    NaryContraction {
        /// Number of inputs.
        input_count: usize,
        /// Shared reduced axes.
        axes: Vec<EinsumAxis>,
    },
    /// A binary GEMM contraction also requires operand-local pre-reductions.
    MixedContractionAndOperandReduction {
        /// Shared GEMM contraction axes.
        contract_axes: Vec<EinsumAxis>,
        /// Additional input-local reduction axes.
        local_reduction_axes: Vec<EinsumAxis>,
    },
    /// Expanded ellipsis axes are reduced instead of retained as BMM batch
    /// axes, requiring a general broadcast contraction.
    ReducedEllipsis {
        /// Reduced ellipsis axes.
        axes: Vec<EinsumAxis>,
    },
}

impl fmt::Display for EinsumUnsupportedReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NaryContraction { input_count, axes } => {
                write!(
                    f,
                    "{input_count}-input contraction over {} is not a binary GEMM/BMM lowering",
                    display_axes(axes)
                )
            }
            Self::MixedContractionAndOperandReduction {
                contract_axes,
                local_reduction_axes,
            } => write!(
                f,
                "binary contraction over {} also requires operand-local reduction over {}",
                display_axes(contract_axes),
                display_axes(local_reduction_axes)
            ),
            Self::ReducedEllipsis { axes } => write!(
                f,
                "broadcast {} is reduced instead of retained as batch output",
                display_axes(axes)
            ),
        }
    }
}

/// Source-compatible legacy classification of a validated equation.
///
/// Existing exhaustive matches keep the original variant set. New code should
/// use [`EinsumPlan::planning_classification`] or
/// [`EinsumShapePlan::planning_classification`] to distinguish contraction
/// trees. General legal contractions are represented here by their universal
/// [`EinsumClassification::ReductionOrElementwise`] product/reduction program,
/// never by [`EinsumClassification::Unsupported`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EinsumClassification {
    /// One-input permutation/identity with no arithmetic.
    ViewOnlyPermutation(EinsumPermutationPlan),
    /// One-input diagonal extraction, optionally followed by a permutation.
    DiagonalView(EinsumPermutationPlan),
    /// Universal elementwise-product and reduction semantics.
    ReductionOrElementwise(EinsumReductionPlan),
    /// Binary GEMM/BMM-compatible contraction.
    Gemm(EinsumContractionPlan),
    /// Compatibility-only value constructed by older downstream code.
    ///
    /// Canonical planning never returns this variant for a legal equation.
    Unsupported(EinsumUnsupportedReason),
}

/// Current optimization classification of a validated equation.
///
/// Unlike the source-compatible [`EinsumClassification`], this new API can
/// evolve independently and exposes bounded contraction-tree planning.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EinsumPlanningClassification {
    /// One-input permutation/identity with no arithmetic.
    ViewOnlyPermutation(EinsumPermutationPlan),
    /// One-input diagonal extraction, optionally followed by a permutation.
    DiagonalView(EinsumPermutationPlan),
    /// Elementwise product and/or reduction without a coupled contraction.
    ReductionOrElementwise(EinsumReductionPlan),
    /// Binary GEMM/BMM-compatible contraction.
    Gemm(EinsumContractionPlan),
    /// Bounded ordered binary-tree planning for a general coupled contraction.
    ContractionTree(EinsumContractionTreePlan),
}

/// A normalized, validated, immutable typed Einsum plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumPlan {
    dtype: DataType,
    precision: EinsumPrecisionPolicy,
    shape: EinsumShapePlan,
}

impl EinsumPlan {
    /// Parse and validate using the `Einsum-12` contract.
    ///
    /// This source-compatible entry point remains explicitly v12-compatible.
    /// Model-facing paths must resolve the imported opset and call
    /// [`Self::build_for_schema`] or [`Self::build_for_opset`] instead.
    pub fn build<D: EinsumDimensionValue>(
        equation: &str,
        inputs: &[EinsumInput<'_, D>],
    ) -> Result<Self, EinsumPlanError> {
        Self::build_for_schema(equation, inputs, EinsumSchema::V12)
    }

    /// Resolve the applicable schema from `imported_opset`, then build.
    pub fn build_for_opset<D: EinsumDimensionValue>(
        equation: &str,
        inputs: &[EinsumInput<'_, D>],
        imported_opset: u64,
    ) -> Result<Self, EinsumOpsetPlanError> {
        let schema = EinsumSchema::resolve(imported_opset).map_err(|_| {
            EinsumOpsetPlanError::UnsupportedOpset {
                equation: normalize_equation(equation),
                imported_opset,
            }
        })?;
        Self::build_for_schema(equation, inputs, schema).map_err(EinsumOpsetPlanError::Planning)
    }

    /// Resolve the applicable schema and build for standalone native execution.
    ///
    /// This preserves the resolved schema revision and all of its structural
    /// semantics while applying the native executable-dtype policy.
    pub fn build_for_native_opset<D: EinsumDimensionValue>(
        equation: &str,
        inputs: &[EinsumInput<'_, D>],
        imported_opset: u64,
    ) -> Result<Self, EinsumOpsetPlanError> {
        let schema = EinsumSchema::resolve(imported_opset).map_err(|_| {
            EinsumOpsetPlanError::UnsupportedOpset {
                equation: normalize_equation(equation),
                imported_opset,
            }
        })?;
        Self::build_for_native_schema(equation, inputs, schema)
            .map_err(EinsumOpsetPlanError::Planning)
    }

    /// Parse and validate against an already-resolved schema proof.
    pub fn build_for_schema<D: EinsumDimensionValue>(
        equation: &str,
        inputs: &[EinsumInput<'_, D>],
        schema: EinsumSchema,
    ) -> Result<Self, EinsumPlanError> {
        Self::build_for_schema_with_budget(equation, inputs, schema, EinsumPlannerBudget::default())
    }

    /// Parse and validate for standalone native execution under a resolved
    /// schema revision.
    pub fn build_for_native_schema<D: EinsumDimensionValue>(
        equation: &str,
        inputs: &[EinsumInput<'_, D>],
        schema: EinsumSchema,
    ) -> Result<Self, EinsumPlanError> {
        Self::build_for_schema_with_budget_and_dtype_policy(
            equation,
            inputs,
            schema,
            EinsumPlannerBudget::default(),
            true,
        )
    }

    /// Build with explicit bounded-planner budgets.
    pub fn build_for_schema_with_budget<D: EinsumDimensionValue>(
        equation: &str,
        inputs: &[EinsumInput<'_, D>],
        schema: EinsumSchema,
        planner_budget: EinsumPlannerBudget,
    ) -> Result<Self, EinsumPlanError> {
        Self::build_for_schema_with_budget_and_dtype_policy(
            equation,
            inputs,
            schema,
            planner_budget,
            false,
        )
    }

    fn build_for_schema_with_budget_and_dtype_policy<D: EinsumDimensionValue>(
        equation: &str,
        inputs: &[EinsumInput<'_, D>],
        schema: EinsumSchema,
        planner_budget: EinsumPlannerBudget,
        native_runtime: bool,
    ) -> Result<Self, EinsumPlanError> {
        let normalized = normalize_equation(equation);
        let parsed = ParsedEquation::parse(&normalized, inputs.len())?;
        if inputs.iter().any(|input| input.shape.is_none()) {
            validate_partial_input_shapes(&normalized, &parsed, inputs, schema, planner_budget)?;
        }
        let (dtype, input_meta) = validate_inputs(&normalized, inputs, schema, native_runtime)?;
        let precision = EinsumPrecisionPolicy::for_dtype(dtype);
        let shape = build_shape_plan(normalized, parsed, input_meta, schema, planner_budget)?;
        Ok(Self {
            dtype,
            precision,
            shape,
        })
    }

    /// Shared input/output dtype.
    pub const fn dtype(&self) -> DataType {
        self.dtype
    }

    /// Resolved ONNX schema proof.
    pub const fn schema(&self) -> EinsumSchema {
        self.shape.schema()
    }

    /// Explicit accumulator/intermediate/final-rounding policy.
    pub const fn precision_policy(&self) -> EinsumPrecisionPolicy {
        self.precision
    }

    /// Complete semantic plan, including the mandatory generic fallback.
    pub const fn semantic_plan(&self) -> &EinsumSemanticPlan {
        self.shape.semantic_plan()
    }

    /// Mandatory generic-native fallback.
    pub const fn generic_native(&self) -> &EinsumGenericNativePlan {
        self.shape.generic_native()
    }

    /// The structural plan, which carries no dtype claim.
    pub const fn shape_plan(&self) -> &EinsumShapePlan {
        &self.shape
    }

    /// Whitespace-free canonical equation.
    pub fn equation(&self) -> &str {
        self.shape.equation()
    }

    /// Whether the source equation supplied an explicit `->` output.
    pub const fn has_explicit_output(&self) -> bool {
        self.shape.has_explicit_output()
    }

    /// Canonical operand mappings.
    pub fn operands(&self) -> &[EinsumOperandPlan] {
        self.shape.operands()
    }

    /// Canonical logical axes, in ellipsis-then-ASCII-label order.
    pub fn logical_axes(&self) -> &[EinsumLogicalAxis] {
        self.shape.logical_axes()
    }

    /// Requested output axes in exact output order.
    pub fn output_axes(&self) -> &[EinsumAxis] {
        self.shape.output_axes()
    }

    /// Statically known output extents.
    pub fn output_shape(&self) -> &[EinsumDimension] {
        self.shape.output_shape()
    }

    /// Logical axes summed out by the equation.
    pub fn reduction_axes(&self) -> &[EinsumAxis] {
        self.shape.reduction_axes()
    }

    /// Source-compatible legacy classification and axis mappings.
    pub const fn classification(&self) -> &EinsumClassification {
        self.shape.classification()
    }

    /// Current optimization classification and complete axis mappings.
    pub const fn planning_classification(&self) -> &EinsumPlanningClassification {
        self.shape.planning_classification()
    }

    /// Static output element count when every output dimension is known.
    pub const fn static_output_numel(&self) -> Option<usize> {
        self.shape.static_output_numel()
    }

    /// Resolve the output using the exact symbolic dimensions from which this
    /// plan was built.
    pub fn resolve_output_shape<D: Clone, E>(
        &self,
        input_shapes: &[&[D]],
        broadcast: impl FnMut(&D, &D) -> Result<D, E>,
    ) -> Result<Vec<D>, EinsumResolveError<E>> {
        self.shape.resolve_output_shape(input_shapes, broadcast)
    }

    /// Validate concrete runtime shapes against this already-parsed plan and
    /// return the exact output shape without reparsing the equation.
    pub fn resolve_concrete_output_shape(
        &self,
        input_shapes: &[&[usize]],
    ) -> Result<Vec<usize>, EinsumPlanError> {
        self.shape.resolve_concrete_output_shape(input_shapes)
    }

    /// Resolve checked concrete B/M/K/N geometry for a GEMM/BMM-classified
    /// plan. Returns `Ok(None)` for every other classification.
    pub fn resolve_concrete_gemm_geometry(
        &self,
        input_shapes: &[&[usize]],
    ) -> Result<Option<EinsumConcreteGemmGeometry>, EinsumPlanError> {
        self.shape.resolve_concrete_gemm_geometry(input_shapes)
    }

    /// Re-score/replan bounded contraction-tree candidates for concrete
    /// runtime shapes using the semantic intermediate dtype.
    pub fn resolve_concrete_contraction_tree(
        &self,
        input_shapes: &[&[usize]],
    ) -> Result<Option<EinsumConcreteContractionTreePlan>, EinsumPlanError> {
        match self.shape.resolve_concrete_contraction_tree(
            input_shapes,
            self.precision.intermediate_element_size(),
        ) {
            Ok(tree) => Ok(tree),
            Err(EinsumConcretePlanError::Planning(error)) => Err(error),
            Err(EinsumConcretePlanError::InvalidElementSize { .. }) => {
                unreachable!("typed Einsum precision always has a non-zero element width")
            }
        }
    }

    /// Select a concrete contraction tree under `memory_ceiling_bytes`, or the
    /// mandatory generic/tiled program when no candidate fits.
    pub fn select_concrete_execution(
        &self,
        input_shapes: &[&[usize]],
        memory_ceiling_bytes: u128,
    ) -> Result<EinsumExecutionSelection, EinsumPlanError> {
        let Some(tree) = self.resolve_concrete_contraction_tree(input_shapes)? else {
            return Ok(EinsumExecutionSelection::GenericNative);
        };
        Ok(tree
            .preferred_candidate_with_memory_ceiling(memory_ceiling_bytes)
            .map(|candidate| EinsumExecutionSelection::ContractionTree(candidate.id().clone()))
            .unwrap_or(EinsumExecutionSelection::GenericNative))
    }
}

/// A normalized, validated, immutable Einsum equation/shape plan with no dtype.
///
/// This representation is for consumers whose construction API receives
/// shapes but not tensor dtypes. It cannot be mistaken for a typed
/// [`EinsumPlan`] and therefore cannot claim a fabricated runtime dtype.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumShapePlan {
    schema: EinsumSchema,
    equation: String,
    explicit_output: bool,
    operands: Vec<EinsumOperandPlan>,
    logical_axes: Vec<EinsumLogicalAxis>,
    output_axes: Vec<EinsumAxis>,
    output_shape: Vec<EinsumDimension>,
    reduction_axes: Vec<EinsumAxis>,
    classification: EinsumClassification,
    planning_classification: EinsumPlanningClassification,
    semantic: EinsumSemanticPlan,
    static_output_numel: Option<usize>,
}

impl EinsumShapePlan {
    /// Parse and validate shapes using the `Einsum-12` contract.
    ///
    /// This entry point intentionally performs no dtype validation. It is for
    /// kernel factories whose API receives concrete shapes but not tensor
    /// dtypes; their provider capability gate and runtime kernel must validate
    /// the real dtype separately. Using a fabricated dtype here would let a
    /// direct factory call bypass the canonical ONNX type contract.
    pub fn build<D: EinsumDimensionValue>(
        equation: &str,
        input_shapes: &[&[D]],
    ) -> Result<Self, EinsumPlanError> {
        Self::build_for_schema(equation, input_shapes, EinsumSchema::V12)
    }

    /// Resolve the applicable schema from `imported_opset`, then build.
    pub fn build_for_opset<D: EinsumDimensionValue>(
        equation: &str,
        input_shapes: &[&[D]],
        imported_opset: u64,
    ) -> Result<Self, EinsumOpsetPlanError> {
        let schema = EinsumSchema::resolve(imported_opset).map_err(|_| {
            EinsumOpsetPlanError::UnsupportedOpset {
                equation: normalize_equation(equation),
                imported_opset,
            }
        })?;
        Self::build_for_schema(equation, input_shapes, schema)
            .map_err(EinsumOpsetPlanError::Planning)
    }

    /// Parse and validate shapes against an already-resolved schema proof.
    pub fn build_for_schema<D: EinsumDimensionValue>(
        equation: &str,
        input_shapes: &[&[D]],
        schema: EinsumSchema,
    ) -> Result<Self, EinsumPlanError> {
        Self::build_for_schema_with_budget(
            equation,
            input_shapes,
            schema,
            EinsumPlannerBudget::default(),
        )
    }

    /// Shape-only build with explicit bounded-planner budgets.
    pub fn build_for_schema_with_budget<D: EinsumDimensionValue>(
        equation: &str,
        input_shapes: &[&[D]],
        schema: EinsumSchema,
        planner_budget: EinsumPlannerBudget,
    ) -> Result<Self, EinsumPlanError> {
        let normalized = normalize_equation(equation);
        let parsed = ParsedEquation::parse(&normalized, input_shapes.len())?;
        let input_meta = input_shapes
            .iter()
            .map(|shape| InputMeta {
                shape: shape
                    .iter()
                    .map(|dimension| {
                        dimension
                            .einsum_static_size()
                            .map_or(EinsumDimension::Dynamic, EinsumDimension::Static)
                    })
                    .collect(),
            })
            .collect();
        build_shape_plan(normalized, parsed, input_meta, schema, planner_budget)
    }

    /// Resolved ONNX schema proof.
    pub const fn schema(&self) -> EinsumSchema {
        self.schema
    }

    /// Complete semantic plan, including the mandatory generic fallback.
    pub const fn semantic_plan(&self) -> &EinsumSemanticPlan {
        &self.semantic
    }

    /// Mandatory generic-native fallback.
    pub const fn generic_native(&self) -> &EinsumGenericNativePlan {
        self.semantic.generic_native()
    }

    /// Whitespace-free canonical equation.
    pub fn equation(&self) -> &str {
        &self.equation
    }

    /// Whether the source equation supplied an explicit `->` output.
    pub const fn has_explicit_output(&self) -> bool {
        self.explicit_output
    }

    /// Canonical operand mappings.
    pub fn operands(&self) -> &[EinsumOperandPlan] {
        &self.operands
    }

    /// Canonical logical axes, in ellipsis-then-ASCII-label order.
    pub fn logical_axes(&self) -> &[EinsumLogicalAxis] {
        &self.logical_axes
    }

    /// Requested output axes in exact output order.
    pub fn output_axes(&self) -> &[EinsumAxis] {
        &self.output_axes
    }

    /// Statically known output extents.
    pub fn output_shape(&self) -> &[EinsumDimension] {
        &self.output_shape
    }

    /// Logical axes summed out by the equation.
    pub fn reduction_axes(&self) -> &[EinsumAxis] {
        &self.reduction_axes
    }

    /// Source-compatible legacy classification and axis mappings.
    pub const fn classification(&self) -> &EinsumClassification {
        &self.classification
    }

    /// Current optimization classification and complete axis mappings.
    pub const fn planning_classification(&self) -> &EinsumPlanningClassification {
        &self.planning_classification
    }

    /// Static output element count when every output dimension is known.
    pub const fn static_output_numel(&self) -> Option<usize> {
        self.static_output_numel
    }

    /// Resolve the output using the exact symbolic dimensions from which this
    /// plan was built.
    ///
    /// Named axes select the plan's validated representative. Expanded
    /// ellipsis axes are folded in input order through `broadcast`, allowing
    /// shape inference to preserve its symbol-unification lineage.
    pub fn resolve_output_shape<D: Clone, E>(
        &self,
        input_shapes: &[&[D]],
        mut broadcast: impl FnMut(&D, &D) -> Result<D, E>,
    ) -> Result<Vec<D>, EinsumResolveError<E>> {
        if input_shapes.len() != self.operands.len() {
            return Err(EinsumResolveError::InputCount {
                expected: self.operands.len(),
                found: input_shapes.len(),
            });
        }
        for (input, (shape, operand)) in input_shapes.iter().zip(&self.operands).enumerate() {
            if shape.len() != operand.rank {
                return Err(EinsumResolveError::InputRank {
                    input,
                    expected: operand.rank,
                    found: shape.len(),
                });
            }
        }

        let by_axis: BTreeMap<_, _> = self
            .logical_axes
            .iter()
            .map(|logical| (logical.axis, logical))
            .collect();
        // Reproduce the shape-inference handler's historical input-by-input
        // broadcast order exactly. This is observable for symbolic dimensions:
        // each callback may mint a representative and record lineage.
        let mut resolved_ellipsis: Option<Vec<D>> = None;
        for (shape, operand) in input_shapes.iter().zip(&self.operands) {
            if !operand.has_ellipsis {
                continue;
            }
            let current: Vec<_> = operand
                .axes
                .iter()
                .enumerate()
                .filter(|(_, logical)| matches!(logical, EinsumAxis::Ellipsis(_)))
                .map(|(axis, _)| shape[axis].clone())
                .collect();
            resolved_ellipsis = Some(match resolved_ellipsis {
                None => current,
                Some(existing) => {
                    debug_assert_eq!(
                        existing.len(),
                        current.len(),
                        "validated explicit ellipses have one common expansion rank"
                    );
                    let mut result = Vec::with_capacity(existing.len());
                    for (axis, (left, right)) in
                        existing.into_iter().zip(current.iter()).enumerate()
                    {
                        result.push(broadcast(&left, right).map_err(|source| {
                            EinsumResolveError::Broadcast {
                                axis: EinsumAxis::Ellipsis(axis),
                                source,
                            }
                        })?);
                    }
                    result
                }
            });
        }
        let resolved_ellipsis = resolved_ellipsis.unwrap_or_default();
        let mut output = Vec::with_capacity(self.output_axes.len());
        for axis in &self.output_axes {
            let logical = by_axis[axis];
            let resolved = match logical.rule {
                EinsumDimensionRule::Equal => {
                    let representative = logical.representative;
                    input_shapes[representative.input][representative.axis].clone()
                }
                EinsumDimensionRule::Broadcast => resolved_ellipsis[match axis {
                    EinsumAxis::Ellipsis(index) => *index,
                    EinsumAxis::Label(_) => unreachable!("broadcast rule belongs to ellipsis"),
                }]
                .clone(),
            };
            output.push(resolved);
        }
        Ok(output)
    }

    /// Validate concrete runtime shapes against this already-parsed plan and
    /// return the exact output shape without reparsing the equation.
    pub fn resolve_concrete_output_shape(
        &self,
        input_shapes: &[&[usize]],
    ) -> Result<Vec<usize>, EinsumPlanError> {
        let dimensions = self.resolve_concrete_axes(input_shapes)?;
        let output: Vec<_> = self
            .output_axes
            .iter()
            .map(|axis| dimensions[axis])
            .collect();
        checked_usize_product(&output).ok_or_else(|| {
            EinsumPlanError::new(
                &self.equation,
                EinsumPlanErrorKind::GeometryOverflow {
                    target: EinsumOverflowTarget::Output,
                },
            )
        })?;
        Ok(output)
    }

    /// Resolve checked concrete B/M/K/N geometry for a GEMM/BMM-classified
    /// plan. Returns `Ok(None)` for every other classification.
    pub fn resolve_concrete_gemm_geometry(
        &self,
        input_shapes: &[&[usize]],
    ) -> Result<Option<EinsumConcreteGemmGeometry>, EinsumPlanError> {
        let EinsumPlanningClassification::Gemm(gemm) = &self.planning_classification else {
            return Ok(None);
        };
        let dimensions = self.resolve_concrete_axes(input_shapes)?;
        let output: Vec<_> = self
            .output_axes
            .iter()
            .map(|axis| dimensions[axis])
            .collect();
        checked_usize_product(&output).ok_or_else(|| {
            EinsumPlanError::new(
                &self.equation,
                EinsumPlanErrorKind::GeometryOverflow {
                    target: EinsumOverflowTarget::Output,
                },
            )
        })?;
        let batch_shape: Vec<_> = gemm
            .batch_axes
            .iter()
            .map(|axis| dimensions[axis])
            .collect();
        Ok(Some(EinsumConcreteGemmGeometry {
            batch: concrete_axis_product(
                &self.equation,
                &gemm.batch_axes,
                &dimensions,
                EinsumOverflowTarget::GemmBatch,
            )?,
            m: concrete_axis_product(
                &self.equation,
                &gemm.left_free_axes,
                &dimensions,
                EinsumOverflowTarget::GemmM,
            )?,
            k: concrete_axis_product(
                &self.equation,
                &gemm.contract_axes,
                &dimensions,
                EinsumOverflowTarget::GemmK,
            )?,
            n: concrete_axis_product(
                &self.equation,
                &gemm.right_free_axes,
                &dimensions,
                EinsumOverflowTarget::GemmN,
            )?,
            batch_shape,
        }))
    }

    /// Re-score/replan the semantic contraction tree for concrete runtime
    /// shapes and a caller-supplied intermediate-storage element width.
    ///
    /// Shape-only consumers must pass the width required by their typed
    /// precision policy (for example 4 for f16/bf16 f32 intermediates); this
    /// API never fabricates one.
    pub fn resolve_concrete_contraction_tree(
        &self,
        input_shapes: &[&[usize]],
        element_size: usize,
    ) -> Result<Option<EinsumConcreteContractionTreePlan>, EinsumConcretePlanError> {
        let Some(tree) = self.semantic.contraction_tree() else {
            return Ok(None);
        };
        if element_size == 0 {
            return Err(EinsumConcretePlanError::InvalidElementSize {
                equation: self.equation.clone(),
                element_size,
            });
        }
        let dimensions = self
            .resolve_concrete_axes(input_shapes)
            .map_err(EinsumConcretePlanError::Planning)?;
        Ok(Some(tree.resolve(
            &dimensions,
            input_shapes,
            &self.operands,
            element_size,
        )))
    }

    fn resolve_concrete_axes(
        &self,
        input_shapes: &[&[usize]],
    ) -> Result<BTreeMap<EinsumAxis, usize>, EinsumPlanError> {
        if input_shapes.len() != self.operands.len() {
            return Err(EinsumPlanError::new(
                &self.equation,
                EinsumPlanErrorKind::ResolvedInputCountMismatch {
                    expected: self.operands.len(),
                    found: input_shapes.len(),
                },
            ));
        }
        for (input, (shape, operand)) in input_shapes.iter().zip(&self.operands).enumerate() {
            if shape.len() != operand.rank {
                return Err(EinsumPlanError::new(
                    &self.equation,
                    EinsumPlanErrorKind::ResolvedInputRankMismatch {
                        input,
                        expected: operand.rank,
                        found: shape.len(),
                    },
                ));
            }
            for (axis, (planned, &found)) in operand.shape.iter().zip(*shape).enumerate() {
                if let EinsumDimension::Static(expected) = planned
                    && *expected != found
                {
                    return Err(EinsumPlanError::new(
                        &self.equation,
                        EinsumPlanErrorKind::ResolvedInputDimensionMismatch {
                            input,
                            axis,
                            expected: *expected,
                            found,
                        },
                    ));
                }
            }
            checked_usize_product(shape).ok_or_else(|| {
                EinsumPlanError::new(
                    &self.equation,
                    EinsumPlanErrorKind::GeometryOverflow {
                        target: EinsumOverflowTarget::Input(input),
                    },
                )
            })?;
        }

        let mut dimensions = BTreeMap::new();
        for logical in &self.logical_axes {
            let first = logical.occurrences[0];
            let mut size = input_shapes[first.input][first.axis];
            let mut representative = first;
            for occurrence in logical.occurrences.iter().copied().skip(1) {
                let candidate = input_shapes[occurrence.input][occurrence.axis];
                match logical.rule {
                    EinsumDimensionRule::Equal => {
                        if size != candidate {
                            let EinsumAxis::Label(label) = logical.axis else {
                                unreachable!("equal rule belongs to a named label")
                            };
                            return Err(EinsumPlanError::new(
                                &self.equation,
                                EinsumPlanErrorKind::LabelDimensionMismatch {
                                    label,
                                    first: representative,
                                    first_size: size,
                                    second: occurrence,
                                    second_size: candidate,
                                },
                            ));
                        }
                    }
                    EinsumDimensionRule::Broadcast => {
                        if size == candidate || candidate == 1 {
                            continue;
                        }
                        if size == 1 {
                            size = candidate;
                            representative = occurrence;
                            continue;
                        }
                        let EinsumAxis::Ellipsis(axis) = logical.axis else {
                            unreachable!("broadcast rule belongs to ellipsis")
                        };
                        return Err(EinsumPlanError::new(
                            &self.equation,
                            EinsumPlanErrorKind::EllipsisDimensionMismatch {
                                axis,
                                first: representative,
                                first_size: size,
                                second: occurrence,
                                second_size: candidate,
                            },
                        ));
                    }
                }
            }
            dimensions.insert(logical.axis, size);
        }
        Ok(dimensions)
    }
}
