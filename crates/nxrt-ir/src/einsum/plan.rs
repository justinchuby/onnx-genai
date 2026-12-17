//! Equation parsing, input validation, and shape-plan construction for ONNX `Einsum`.

use std::collections::{BTreeMap, BTreeSet};

use super::classify::classify;
use super::*;

#[derive(Clone, Debug)]
pub(super) struct ParsedTerm {
    before: Vec<EinsumLabel>,
    has_ellipsis: bool,
    after: Vec<EinsumLabel>,
}

impl ParsedTerm {
    fn named_count(&self) -> Option<usize> {
        self.before.len().checked_add(self.after.len())
    }

    fn labels(&self) -> impl Iterator<Item = EinsumLabel> + '_ {
        self.before.iter().chain(&self.after).copied()
    }

    pub(super) fn parse(
        equation: &str,
        term: &str,
        side: EinsumEquationSide,
    ) -> Result<Self, EinsumPlanError> {
        let bytes = term.as_bytes();
        let mut before = Vec::new();
        let mut after = Vec::new();
        let mut has_ellipsis = false;
        let mut offset = 0;
        while offset < bytes.len() {
            let byte = bytes[offset];
            if byte.is_ascii_alphabetic() {
                let label = EinsumLabel(byte);
                if has_ellipsis {
                    after.push(label);
                } else {
                    before.push(label);
                }
                offset += 1;
                continue;
            }
            if bytes[offset..].starts_with(b"...") {
                if has_ellipsis {
                    return Err(EinsumPlanError::new(
                        equation,
                        EinsumPlanErrorKind::MultipleEllipses { side },
                    ));
                }
                has_ellipsis = true;
                offset += 3;
                continue;
            }
            let found = term[offset..].chars().next().unwrap_or('\0');
            return Err(EinsumPlanError::new(
                equation,
                EinsumPlanErrorKind::InvalidCharacter {
                    side,
                    offset,
                    found,
                },
            ));
        }
        Ok(Self {
            before,
            has_ellipsis,
            after,
        })
    }
}

#[derive(Clone, Debug)]
pub(super) struct ParsedEquation {
    inputs: Vec<ParsedTerm>,
    output: Option<ParsedTerm>,
}

impl ParsedEquation {
    pub(super) fn parse(equation: &str, input_count: usize) -> Result<Self, EinsumPlanError> {
        if input_count == 0 {
            return Err(EinsumPlanError::new(
                equation,
                EinsumPlanErrorKind::NoInputs,
            ));
        }
        let mut arrows = equation.match_indices("->");
        let arrow = arrows.next().map(|(index, _)| index);
        if arrows.next().is_some() {
            return Err(EinsumPlanError::new(
                equation,
                EinsumPlanErrorKind::MultipleOutputArrows,
            ));
        }
        let (left, right) = match arrow {
            Some(index) => (&equation[..index], Some(&equation[index + 2..])),
            None => (equation, None),
        };
        let input_terms: Vec<_> = left.split(',').collect();
        if input_terms.len() != input_count {
            return Err(EinsumPlanError::new(
                equation,
                EinsumPlanErrorKind::InputCount {
                    equation_terms: input_terms.len(),
                    inputs: input_count,
                },
            ));
        }
        let inputs = input_terms
            .into_iter()
            .enumerate()
            .map(|(input, term)| {
                ParsedTerm::parse(equation, term, EinsumEquationSide::Input(input))
            })
            .collect::<Result<_, _>>()?;
        let output = right
            .map(|term| ParsedTerm::parse(equation, term, EinsumEquationSide::Output))
            .transpose()?;
        Ok(Self { inputs, output })
    }
}

#[derive(Clone, Debug)]
pub(super) struct InputMeta {
    pub(super) shape: Vec<EinsumDimension>,
}

pub(super) fn validate_partial_input_shapes<D: EinsumDimensionValue>(
    equation: &str,
    parsed: &ParsedEquation,
    inputs: &[EinsumInput<'_, D>],
    schema: EinsumSchema,
    planner_budget: EinsumPlannerBudget,
) -> Result<(), EinsumPlanError> {
    let mut known_ellipsis_rank = None;
    for (input, (term, metadata)) in parsed.inputs.iter().zip(inputs).enumerate() {
        let Some(shape) = metadata.shape else {
            continue;
        };
        let named_labels = term.named_count().ok_or_else(|| {
            EinsumPlanError::new(
                equation,
                EinsumPlanErrorKind::GeometryOverflow {
                    target: EinsumOverflowTarget::Input(input),
                },
            )
        })?;
        let rank = shape.len();
        let ellipsis_rank = if term.has_ellipsis {
            rank.checked_sub(named_labels)
        } else if rank == named_labels {
            Some(0)
        } else {
            None
        }
        .ok_or_else(|| {
            EinsumPlanError::new(
                equation,
                EinsumPlanErrorKind::InputRankMismatch {
                    input,
                    rank,
                    named_labels,
                    has_ellipsis: term.has_ellipsis,
                },
            )
        })?;
        if term.has_ellipsis {
            if let Some((first_input, first_rank)) = known_ellipsis_rank {
                if ellipsis_rank != first_rank {
                    return Err(EinsumPlanError::new(
                        equation,
                        EinsumPlanErrorKind::EllipsisRankMismatch {
                            first_input,
                            first_rank,
                            input,
                            rank: ellipsis_rank,
                        },
                    ));
                }
            } else {
                known_ellipsis_rank = Some((input, ellipsis_rank));
            }
        }
    }

    let assumed_ellipsis_rank = known_ellipsis_rank.map_or(0, |(_, rank)| rank);
    let input_meta = parsed
        .inputs
        .iter()
        .zip(inputs)
        .enumerate()
        .map(|(input, (term, metadata))| {
            if let Some(shape) = metadata.shape {
                return Ok(InputMeta {
                    shape: shape
                        .iter()
                        .map(|dimension| {
                            dimension
                                .einsum_static_size()
                                .map_or(EinsumDimension::Dynamic, EinsumDimension::Static)
                        })
                        .collect(),
                });
            }
            let named_labels = term.named_count().ok_or_else(|| {
                EinsumPlanError::new(
                    equation,
                    EinsumPlanErrorKind::GeometryOverflow {
                        target: EinsumOverflowTarget::Input(input),
                    },
                )
            })?;
            let rank = named_labels
                .checked_add(if term.has_ellipsis {
                    assumed_ellipsis_rank
                } else {
                    0
                })
                .ok_or_else(|| {
                    EinsumPlanError::new(
                        equation,
                        EinsumPlanErrorKind::GeometryOverflow {
                            target: EinsumOverflowTarget::Input(input),
                        },
                    )
                })?;
            Ok(InputMeta {
                shape: vec![EinsumDimension::Dynamic; rank],
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    build_shape_plan(
        equation.to_owned(),
        parsed.clone(),
        input_meta,
        schema,
        planner_budget,
    )
    .map(drop)
}

pub(super) fn validate_inputs<D: EinsumDimensionValue>(
    equation: &str,
    inputs: &[EinsumInput<'_, D>],
    schema: EinsumSchema,
    native_runtime: bool,
) -> Result<(DataType, Vec<InputMeta>), EinsumPlanError> {
    let mut expected_dtype = None;
    let mut missing_dtype = None;
    for (input, metadata) in inputs.iter().enumerate() {
        let Some(dtype) = metadata.dtype else {
            missing_dtype.get_or_insert(input);
            continue;
        };
        let supported = if native_runtime {
            schema.supports_native_dtype(dtype)
        } else {
            schema.supports_dtype(dtype)
        };
        if !supported {
            return Err(EinsumPlanError::new_for_schema(
                equation,
                EinsumPlanErrorKind::UnsupportedInputDtype { input, dtype },
                schema,
            ));
        }
        if let Some(expected) = expected_dtype {
            if dtype != expected {
                return Err(EinsumPlanError::new(
                    equation,
                    EinsumPlanErrorKind::InputDtypeMismatch {
                        input,
                        expected,
                        actual: dtype,
                    },
                ));
            }
        } else {
            expected_dtype = Some(dtype);
        }
    }
    if let Some(input) = missing_dtype {
        return Err(EinsumPlanError::new(
            equation,
            EinsumPlanErrorKind::MissingInputDtype { input },
        ));
    }

    let mut result = Vec::with_capacity(inputs.len());
    for (input, metadata) in inputs.iter().enumerate() {
        let shape = metadata.shape.ok_or_else(|| {
            EinsumPlanError::new(equation, EinsumPlanErrorKind::MissingInputShape { input })
        })?;
        result.push(InputMeta {
            shape: shape
                .iter()
                .map(|dimension| {
                    dimension
                        .einsum_static_size()
                        .map_or(EinsumDimension::Dynamic, EinsumDimension::Static)
                })
                .collect(),
        });
    }
    let dtype = expected_dtype
        .ok_or_else(|| EinsumPlanError::new(equation, EinsumPlanErrorKind::NoInputs))?;
    Ok((dtype, result))
}

pub(super) fn normalize_equation(equation: &str) -> String {
    equation
        .chars()
        .filter(|&character| character != ' ')
        .collect()
}

pub(super) fn display_axes(axes: &[EinsumAxis]) -> String {
    axes.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

pub(super) const fn is_base_numeric_dtype(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Uint8
            | DataType::Uint16
            | DataType::Uint32
            | DataType::Uint64
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::Float16
            | DataType::Float32
            | DataType::Float64
    )
}

pub(super) fn build_shape_plan(
    equation: String,
    parsed: ParsedEquation,
    input_meta: Vec<InputMeta>,
    schema: EinsumSchema,
    planner_budget: EinsumPlannerBudget,
) -> Result<EinsumShapePlan, EinsumPlanError> {
    let mut ellipsis_ranks = Vec::with_capacity(input_meta.len());
    let mut explicit_ellipsis = None;
    for (input, (term, metadata)) in parsed.inputs.iter().zip(&input_meta).enumerate() {
        let named_labels = term.named_count().ok_or_else(|| {
            EinsumPlanError::new(
                &equation,
                EinsumPlanErrorKind::GeometryOverflow {
                    target: EinsumOverflowTarget::Input(input),
                },
            )
        })?;
        let rank = metadata.shape.len();
        let ellipsis_rank = if term.has_ellipsis {
            rank.checked_sub(named_labels)
        } else if rank == named_labels {
            Some(0)
        } else {
            None
        }
        .ok_or_else(|| {
            EinsumPlanError::new(
                &equation,
                EinsumPlanErrorKind::InputRankMismatch {
                    input,
                    rank,
                    named_labels,
                    has_ellipsis: term.has_ellipsis,
                },
            )
        })?;
        if term.has_ellipsis {
            if let Some((first_input, first_rank)) = explicit_ellipsis {
                if ellipsis_rank != first_rank {
                    return Err(EinsumPlanError::new(
                        &equation,
                        EinsumPlanErrorKind::EllipsisRankMismatch {
                            first_input,
                            first_rank,
                            input,
                            rank: ellipsis_rank,
                        },
                    ));
                }
            } else {
                explicit_ellipsis = Some((input, ellipsis_rank));
            }
        }
        ellipsis_ranks.push(ellipsis_rank);
    }
    let ellipsis_rank = explicit_ellipsis.map_or(0, |(_, rank)| rank);

    let mut occurrences: BTreeMap<EinsumAxis, Vec<EinsumAxisRef>> = BTreeMap::new();
    let mut operand_axes = Vec::with_capacity(input_meta.len());
    for (input, ((term, metadata), input_ellipsis_rank)) in parsed
        .inputs
        .iter()
        .zip(&input_meta)
        .zip(ellipsis_ranks.iter().copied())
        .enumerate()
    {
        let rank = metadata.shape.len();
        let mut axes = Vec::with_capacity(rank);
        axes.extend(term.before.iter().copied().map(EinsumAxis::Label));
        let ellipsis_start = ellipsis_rank - input_ellipsis_rank;
        axes.extend(
            (ellipsis_start..ellipsis_rank)
                .map(EinsumAxis::Ellipsis)
                .take(input_ellipsis_rank),
        );
        axes.extend(term.after.iter().copied().map(EinsumAxis::Label));
        debug_assert_eq!(axes.len(), rank);

        for (axis, logical) in axes.iter().copied().enumerate() {
            let list = occurrences.entry(logical).or_default();
            if let EinsumAxis::Label(label) = logical
                && list.len().checked_add(1).is_none()
            {
                return Err(EinsumPlanError::new(
                    &equation,
                    EinsumPlanErrorKind::LabelMultiplicityOverflow { label },
                ));
            }
            list.push(EinsumAxisRef { input, axis });
        }

        let static_numel = checked_dimension_product(&metadata.shape).ok_or_else(|| {
            EinsumPlanError::new(
                &equation,
                EinsumPlanErrorKind::GeometryOverflow {
                    target: EinsumOverflowTarget::Input(input),
                },
            )
        })?;
        let mut unique_axes = Vec::<EinsumOperandAxis>::new();
        let mut unique_indices = BTreeMap::<EinsumAxis, usize>::new();
        for (axis, logical) in axes.iter().copied().enumerate() {
            if let Some(index) = unique_indices.get(&logical).copied() {
                unique_axes[index].input_axes.push(axis);
                unique_axes[index].dimension =
                    merge_equal_dimension(unique_axes[index].dimension, metadata.shape[axis]);
            } else {
                unique_indices.insert(logical, unique_axes.len());
                unique_axes.push(EinsumOperandAxis {
                    axis: logical,
                    input_axes: vec![axis],
                    dimension: metadata.shape[axis],
                });
            }
        }
        let diagonal_axis_indices = unique_axes
            .iter()
            .enumerate()
            .filter_map(|(index, axis)| (axis.input_axes.len() > 1).then_some(index))
            .collect();
        operand_axes.push(EinsumOperandPlan {
            input,
            rank,
            has_ellipsis: term.has_ellipsis,
            ellipsis_rank: input_ellipsis_rank,
            shape: metadata.shape.clone(),
            axes,
            unique_axes,
            diagonal_axis_indices,
            static_numel,
        });
    }

    let mut label_counts = BTreeMap::<EinsumLabel, usize>::new();
    for term in &parsed.inputs {
        for label in term.labels() {
            let count = label_counts.entry(label).or_default();
            *count = count.checked_add(1).ok_or_else(|| {
                EinsumPlanError::new(
                    &equation,
                    EinsumPlanErrorKind::LabelMultiplicityOverflow { label },
                )
            })?;
        }
    }

    let explicit_output = parsed.output.is_some();
    let output_axes = if let Some(output) = &parsed.output {
        let mut seen = BTreeSet::new();
        let mut axes = Vec::new();
        for label in &output.before {
            validate_output_label(&equation, *label, &occurrences, &mut seen)?;
            axes.push(EinsumAxis::Label(*label));
        }
        if output.has_ellipsis {
            axes.extend((0..ellipsis_rank).map(EinsumAxis::Ellipsis));
        }
        for label in &output.after {
            validate_output_label(&equation, *label, &occurrences, &mut seen)?;
            axes.push(EinsumAxis::Label(*label));
        }
        axes
    } else {
        let mut axes: Vec<_> = (0..ellipsis_rank).map(EinsumAxis::Ellipsis).collect();
        axes.extend(
            label_counts
                .iter()
                .filter_map(|(&label, &count)| (count == 1).then_some(EinsumAxis::Label(label))),
        );
        axes
    };
    let output_positions: BTreeMap<_, _> = output_axes
        .iter()
        .copied()
        .enumerate()
        .map(|(position, axis)| (axis, position))
        .collect();

    let mut logical_axes = Vec::with_capacity(occurrences.len());
    for (axis, axis_occurrences) in &occurrences {
        let (dimension, representative, requires_runtime_check, rule) = match axis {
            EinsumAxis::Label(label) => {
                let summary =
                    summarize_equal_axis(&equation, *label, axis_occurrences, &input_meta)?;
                (
                    summary.dimension,
                    summary.representative,
                    summary.requires_runtime_check,
                    EinsumDimensionRule::Equal,
                )
            }
            EinsumAxis::Ellipsis(index) => {
                let summary =
                    summarize_broadcast_axis(&equation, *index, axis_occurrences, &input_meta)?;
                (
                    summary.dimension,
                    summary.representative,
                    summary.requires_runtime_check,
                    EinsumDimensionRule::Broadcast,
                )
            }
        };
        logical_axes.push(EinsumLogicalAxis {
            axis: *axis,
            occurrences: axis_occurrences.clone(),
            dimension,
            rule,
            requires_runtime_check,
            representative,
            output_position: output_positions.get(axis).copied(),
        });
    }
    let logical_by_axis: BTreeMap<_, _> = logical_axes
        .iter()
        .map(|logical| (logical.axis, logical))
        .collect();
    let output_shape: Vec<_> = output_axes
        .iter()
        .map(|axis| logical_by_axis[axis].dimension)
        .collect();
    let static_output_numel = checked_dimension_product(&output_shape).ok_or_else(|| {
        EinsumPlanError::new(
            &equation,
            EinsumPlanErrorKind::GeometryOverflow {
                target: EinsumOverflowTarget::Output,
            },
        )
    })?;
    let reduction_axes: Vec<_> = logical_axes
        .iter()
        .filter_map(|logical| logical.output_position.is_none().then_some(logical.axis))
        .collect();
    let contraction_tree = (operand_axes.len() > 1).then(|| {
        tree::build_contraction_tree(
            &operand_axes,
            &logical_axes,
            &output_axes,
            &reduction_axes,
            planner_budget,
        )
    });
    let classifications = classify(
        &equation,
        &operand_axes,
        &logical_axes,
        &output_axes,
        &reduction_axes,
        contraction_tree.as_ref(),
    )?;
    let mut iteration_axes = output_axes.clone();
    iteration_axes.extend_from_slice(&reduction_axes);
    let iteration_positions: BTreeMap<_, _> = iteration_axes
        .iter()
        .copied()
        .enumerate()
        .map(|(index, axis)| (axis, index))
        .collect();
    let generic_native = EinsumGenericNativePlan {
        index_program: EinsumIndexProgram {
            iteration_axes,
            output_rank: output_axes.len(),
            operands: operand_axes
                .iter()
                .map(|operand| EinsumOperandIndexProgram {
                    input: operand.input,
                    physical_axis_to_iteration_axis: operand
                        .axes
                        .iter()
                        .map(|axis| iteration_positions[axis])
                        .collect(),
                    physical_axis_broadcasts_when_one: operand
                        .axes
                        .iter()
                        .map(|axis| matches!(axis, EinsumAxis::Ellipsis(_)))
                        .collect(),
                })
                .collect(),
        },
    };

    Ok(EinsumShapePlan {
        schema,
        equation,
        explicit_output,
        operands: operand_axes,
        logical_axes,
        output_axes,
        output_shape,
        reduction_axes,
        classification: classifications.legacy,
        planning_classification: classifications.planning,
        semantic: EinsumSemanticPlan {
            generic_native,
            contraction_tree,
        },
        static_output_numel,
    })
}

fn validate_output_label(
    equation: &str,
    label: EinsumLabel,
    occurrences: &BTreeMap<EinsumAxis, Vec<EinsumAxisRef>>,
    seen: &mut BTreeSet<EinsumLabel>,
) -> Result<(), EinsumPlanError> {
    if !seen.insert(label) {
        return Err(EinsumPlanError::new(
            equation,
            EinsumPlanErrorKind::DuplicateOutputLabel { label },
        ));
    }
    if !occurrences.contains_key(&EinsumAxis::Label(label)) {
        return Err(EinsumPlanError::new(
            equation,
            EinsumPlanErrorKind::OutputLabelMissingFromInputs { label },
        ));
    }
    Ok(())
}

struct AxisSummary {
    dimension: EinsumDimension,
    representative: EinsumAxisRef,
    requires_runtime_check: bool,
}

fn summarize_equal_axis(
    equation: &str,
    label: EinsumLabel,
    occurrences: &[EinsumAxisRef],
    inputs: &[InputMeta],
) -> Result<AxisSummary, EinsumPlanError> {
    let mut representative = occurrences[0];
    let mut dimension = input_dimension(inputs, representative);
    let mut first_static = dimension.as_static().map(|size| (representative, size));
    let mut has_dynamic = matches!(dimension, EinsumDimension::Dynamic);
    for occurrence in occurrences.iter().copied().skip(1) {
        let candidate = input_dimension(inputs, occurrence);
        has_dynamic |= matches!(candidate, EinsumDimension::Dynamic);
        if let Some(size) = candidate.as_static() {
            if let Some((first, first_size)) = first_static {
                if size != first_size {
                    return Err(EinsumPlanError::new(
                        equation,
                        EinsumPlanErrorKind::LabelDimensionMismatch {
                            label,
                            first,
                            first_size,
                            second: occurrence,
                            second_size: size,
                        },
                    ));
                }
            } else {
                first_static = Some((occurrence, size));
            }
        }
        if dimension.as_static().is_none() {
            representative = occurrence;
            dimension = candidate;
        }
    }
    if let Some((static_ref, size)) = first_static {
        representative = static_ref;
        dimension = EinsumDimension::Static(size);
    }
    Ok(AxisSummary {
        dimension,
        representative,
        requires_runtime_check: occurrences.len() > 1 && has_dynamic,
    })
}

fn summarize_broadcast_axis(
    equation: &str,
    axis: usize,
    occurrences: &[EinsumAxisRef],
    inputs: &[InputMeta],
) -> Result<AxisSummary, EinsumPlanError> {
    let mut representative = occurrences[0];
    let mut dimension = input_dimension(inputs, representative);
    let mut requires_runtime_check = false;
    for occurrence in occurrences.iter().copied().skip(1) {
        let candidate = input_dimension(inputs, occurrence);
        match (dimension, candidate) {
            (EinsumDimension::Static(left), EinsumDimension::Static(right)) => {
                if left == right || right == 1 {
                    continue;
                }
                if left == 1 {
                    representative = occurrence;
                    dimension = candidate;
                    continue;
                }
                return Err(EinsumPlanError::new(
                    equation,
                    EinsumPlanErrorKind::EllipsisDimensionMismatch {
                        axis,
                        first: representative,
                        first_size: left,
                        second: occurrence,
                        second_size: right,
                    },
                ));
            }
            (EinsumDimension::Static(1), EinsumDimension::Dynamic) => {
                representative = occurrence;
                dimension = EinsumDimension::Dynamic;
            }
            (EinsumDimension::Dynamic, EinsumDimension::Static(1)) => {}
            (EinsumDimension::Static(_), EinsumDimension::Dynamic) => {
                requires_runtime_check = true;
            }
            (EinsumDimension::Dynamic, EinsumDimension::Static(right)) => {
                if right != 1 {
                    representative = occurrence;
                    dimension = candidate;
                    requires_runtime_check = true;
                }
            }
            (EinsumDimension::Dynamic, EinsumDimension::Dynamic) => {
                requires_runtime_check = true;
            }
        }
    }
    Ok(AxisSummary {
        dimension,
        representative,
        requires_runtime_check,
    })
}

fn input_dimension(inputs: &[InputMeta], reference: EinsumAxisRef) -> EinsumDimension {
    inputs[reference.input].shape[reference.axis]
}

fn merge_equal_dimension(current: EinsumDimension, candidate: EinsumDimension) -> EinsumDimension {
    match (current, candidate) {
        (static_dimension @ EinsumDimension::Static(_), _) => static_dimension,
        (_, static_dimension @ EinsumDimension::Static(_)) => static_dimension,
        _ => candidate,
    }
}

pub(super) fn checked_dimension_product(dimensions: &[EinsumDimension]) -> Option<Option<usize>> {
    if dimensions.contains(&EinsumDimension::Static(0)) {
        return Some(Some(0));
    }
    let mut product = 1usize;
    for dimension in dimensions {
        let EinsumDimension::Static(value) = dimension else {
            return Some(None);
        };
        product = product.checked_mul(*value)?;
    }
    Some(Some(product))
}

pub(super) fn checked_usize_product(dimensions: &[usize]) -> Option<usize> {
    if dimensions.contains(&0) {
        return Some(0);
    }
    dimensions
        .iter()
        .try_fold(1usize, |product, dimension| product.checked_mul(*dimension))
}

pub(super) fn concrete_axis_product(
    equation: &str,
    axes: &[EinsumAxis],
    dimensions: &BTreeMap<EinsumAxis, usize>,
    target: EinsumOverflowTarget,
) -> Result<usize, EinsumPlanError> {
    let values: Vec<_> = axes.iter().map(|axis| dimensions[axis]).collect();
    checked_usize_product(&values).ok_or_else(|| {
        EinsumPlanError::new(equation, EinsumPlanErrorKind::GeometryOverflow { target })
    })
}

pub(super) fn product_for_axes(
    equation: &str,
    axes: &[EinsumAxis],
    logical: &BTreeMap<EinsumAxis, &EinsumLogicalAxis>,
    target: EinsumOverflowTarget,
) -> Result<EinsumDimension, EinsumPlanError> {
    let dimensions: Vec<_> = axes.iter().map(|axis| logical[axis].dimension).collect();
    match checked_dimension_product(&dimensions) {
        Some(Some(value)) => Ok(EinsumDimension::Static(value)),
        Some(None) => Ok(EinsumDimension::Dynamic),
        None => Err(EinsumPlanError::new(
            equation,
            EinsumPlanErrorKind::GeometryOverflow { target },
        )),
    }
}
