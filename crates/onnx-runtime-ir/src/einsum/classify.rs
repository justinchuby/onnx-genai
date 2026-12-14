//! Execution classification and contraction/reduction/permutation lowering for ONNX `Einsum`.

use std::collections::{BTreeMap, BTreeSet};

use super::plan::product_for_axes;
use super::*;

pub(super) struct EinsumClassifications {
    pub(super) legacy: EinsumClassification,
    pub(super) planning: EinsumPlanningClassification,
}

pub(super) fn classify(
    equation: &str,
    operands: &[EinsumOperandPlan],
    logical_axes: &[EinsumLogicalAxis],
    output_axes: &[EinsumAxis],
    reduction_axes: &[EinsumAxis],
    contraction_tree: Option<&EinsumContractionTreePlan>,
) -> Result<EinsumClassifications, EinsumPlanError> {
    if operands.len() == 1 && reduction_axes.is_empty() {
        let permutation = permutation_plan(&operands[0], output_axes);
        return Ok(if operands[0].diagonal_axis_indices.is_empty() {
            EinsumClassifications {
                legacy: EinsumClassification::ViewOnlyPermutation(permutation.clone()),
                planning: EinsumPlanningClassification::ViewOnlyPermutation(permutation),
            }
        } else {
            EinsumClassifications {
                legacy: EinsumClassification::DiagonalView(permutation.clone()),
                planning: EinsumPlanningClassification::DiagonalView(permutation),
            }
        });
    }

    let distinct_input_count = |axis: EinsumAxis| {
        logical_axes
            .iter()
            .find(|logical| logical.axis == axis)
            .map(|logical| {
                logical
                    .occurrences
                    .iter()
                    .map(|reference| reference.input)
                    .collect::<BTreeSet<_>>()
                    .len()
            })
            .unwrap_or(0)
    };
    let cross_reduction_axes: Vec<_> = reduction_axes
        .iter()
        .copied()
        .filter(|axis| distinct_input_count(*axis) > 1)
        .collect();
    let generic_reduction = reduction_plan(operands, output_axes, reduction_axes);

    if cross_reduction_axes.is_empty() {
        return Ok(EinsumClassifications {
            legacy: EinsumClassification::ReductionOrElementwise(generic_reduction.clone()),
            planning: EinsumPlanningClassification::ReductionOrElementwise(generic_reduction),
        });
    }

    if operands.len() == 2 {
        let local_reduction_axes: Vec<_> = reduction_axes
            .iter()
            .copied()
            .filter(|axis| distinct_input_count(*axis) == 1)
            .collect();
        let reduced_ellipsis = cross_reduction_axes
            .iter()
            .any(|axis| matches!(axis, EinsumAxis::Ellipsis(_)));
        if !local_reduction_axes.is_empty() || reduced_ellipsis {
            return Ok(EinsumClassifications {
                legacy: EinsumClassification::ReductionOrElementwise(generic_reduction),
                planning: EinsumPlanningClassification::ContractionTree(
                    contraction_tree
                        .expect("multi-operand semantic plans always include a tree")
                        .clone(),
                ),
            });
        }
        let contraction = build_contraction(
            equation,
            operands,
            logical_axes,
            output_axes,
            cross_reduction_axes,
        )?;
        return Ok(EinsumClassifications {
            legacy: EinsumClassification::Gemm(contraction.clone()),
            planning: EinsumPlanningClassification::Gemm(contraction),
        });
    }

    Ok(EinsumClassifications {
        legacy: EinsumClassification::ReductionOrElementwise(generic_reduction),
        planning: EinsumPlanningClassification::ContractionTree(
            contraction_tree
                .expect("multi-operand semantic plans always include a tree")
                .clone(),
        ),
    })
}

fn reduction_plan(
    operands: &[EinsumOperandPlan],
    output_axes: &[EinsumAxis],
    reduction_axes: &[EinsumAxis],
) -> EinsumReductionPlan {
    let mut iteration_axes = output_axes.to_vec();
    iteration_axes.extend_from_slice(reduction_axes);
    let operand_axis_mappings = operands
        .iter()
        .map(|operand| {
            operand
                .unique_axes
                .iter()
                .map(|axis| {
                    iteration_axes
                        .iter()
                        .position(|candidate| *candidate == axis.axis)
                        .expect("every logical operand axis is retained or reduced")
                })
                .collect()
        })
        .collect();
    EinsumReductionPlan {
        iteration_axes,
        output_rank: output_axes.len(),
        operand_axis_mappings,
    }
}

fn permutation_plan(
    operand: &EinsumOperandPlan,
    output_axes: &[EinsumAxis],
) -> EinsumPermutationPlan {
    EinsumPermutationPlan {
        input: operand.input,
        output_to_operand_axis: output_axes
            .iter()
            .map(|axis| {
                operand
                    .unique_axes
                    .iter()
                    .position(|candidate| candidate.axis == *axis)
                    .expect("view output retains every unique operand axis")
            })
            .collect(),
    }
}

fn build_contraction(
    equation: &str,
    operands: &[EinsumOperandPlan],
    logical_axes: &[EinsumLogicalAxis],
    output_axes: &[EinsumAxis],
    contract_axes: Vec<EinsumAxis>,
) -> Result<EinsumContractionPlan, EinsumPlanError> {
    let logical: BTreeMap<_, _> = logical_axes.iter().map(|axis| (axis.axis, axis)).collect();
    let present_in = |axis: EinsumAxis, input: usize| {
        logical[&axis]
            .occurrences
            .iter()
            .any(|reference| reference.input == input)
    };
    let batch_axes: Vec<_> = output_axes
        .iter()
        .copied()
        .filter(|axis| {
            matches!(axis, EinsumAxis::Ellipsis(_))
                || (present_in(*axis, 0) && present_in(*axis, 1))
        })
        .collect();
    let left_free_axes: Vec<_> = output_axes
        .iter()
        .copied()
        .filter(|axis| !batch_axes.contains(axis) && present_in(*axis, 0) && !present_in(*axis, 1))
        .collect();
    let right_free_axes: Vec<_> = output_axes
        .iter()
        .copied()
        .filter(|axis| !batch_axes.contains(axis) && present_in(*axis, 1) && !present_in(*axis, 0))
        .collect();

    let operand_axis_index = |input: usize, axis: EinsumAxis| {
        operands[input]
            .unique_axes
            .iter()
            .position(|candidate| candidate.axis == axis)
    };
    let left_axis_order = batch_axes
        .iter()
        .chain(&left_free_axes)
        .chain(&contract_axes)
        .map(|axis| operand_axis_index(0, *axis))
        .collect();
    let right_axis_order = batch_axes
        .iter()
        .chain(&contract_axes)
        .chain(&right_free_axes)
        .map(|axis| operand_axis_index(1, *axis))
        .collect();

    let mut canonical_output = batch_axes.clone();
    canonical_output.extend_from_slice(&left_free_axes);
    canonical_output.extend_from_slice(&right_free_axes);
    let output_permutation = output_axes
        .iter()
        .map(|axis| {
            canonical_output
                .iter()
                .position(|candidate| candidate == axis)
                .expect("GEMM output axis belongs to batch, M, or N")
        })
        .collect();

    let batch_shape = batch_axes
        .iter()
        .map(|axis| logical[axis].dimension)
        .collect::<Vec<_>>();
    let geometry = EinsumGemmGeometry {
        batch: product_for_axes(
            equation,
            &batch_axes,
            &logical,
            EinsumOverflowTarget::GemmBatch,
        )?,
        m: product_for_axes(
            equation,
            &left_free_axes,
            &logical,
            EinsumOverflowTarget::GemmM,
        )?,
        k: product_for_axes(
            equation,
            &contract_axes,
            &logical,
            EinsumOverflowTarget::GemmK,
        )?,
        n: product_for_axes(
            equation,
            &right_free_axes,
            &logical,
            EinsumOverflowTarget::GemmN,
        )?,
        batch_shape,
    };

    Ok(EinsumContractionPlan {
        batch_axes,
        left_free_axes,
        contract_axes,
        right_free_axes,
        left_axis_order,
        right_axis_order,
        output_permutation,
        geometry,
    })
}
