use super::*;
use crate::SymbolId;

fn plan(equation: &str, shapes: &[&[usize]]) -> EinsumPlan {
    let inputs: Vec<_> = shapes
        .iter()
        .map(|shape| EinsumInput::new(DataType::Float32, shape))
        .collect();
    EinsumPlan::build(equation, &inputs).unwrap()
}

fn axis_label(axis: EinsumAxis) -> char {
    match axis {
        EinsumAxis::Label(label) => label.as_char(),
        EinsumAxis::Ellipsis(_) => '.',
    }
}

fn output_labels(plan: &EinsumPlan) -> String {
    plan.output_axes().iter().copied().map(axis_label).collect()
}

fn static_shape(plan: &EinsumPlan) -> Vec<Option<usize>> {
    plan.output_shape()
        .iter()
        .map(|dimension| dimension.as_static())
        .collect()
}

fn error_kind<D: EinsumDimensionValue>(
    equation: &str,
    inputs: &[EinsumInput<'_, D>],
) -> EinsumPlanErrorKind {
    EinsumPlan::build(equation, inputs)
        .unwrap_err()
        .kind()
        .clone()
}

fn assert_ellipsis_rank_mismatch(
    equation: &str,
    left: &[usize],
    right: &[usize],
    first_rank: usize,
    rank: usize,
) {
    let inputs = [
        EinsumInput::new(DataType::Float32, left),
        EinsumInput::new(DataType::Float32, right),
    ];
    let error = EinsumPlan::build(equation, &inputs).unwrap_err();
    assert!(matches!(
        error.kind(),
        EinsumPlanErrorKind::EllipsisRankMismatch {
            first_input: 0,
            first_rank: actual_first_rank,
            input: 1,
            rank: actual_rank,
        } if *actual_first_rank == first_rank && *actual_rank == rank
    ));
    assert!(
        error
            .to_string()
            .contains("ONNX Einsum requires every explicit ellipsis")
    );
}

#[test]
fn explicit_and_implicit_equations_normalize_and_order_output() {
    let explicit = plan("  i k , k j  ->  j i ", &[&[2, 3], &[3, 4]]);
    assert_eq!(explicit.equation(), "ik,kj->ji");
    assert!(explicit.has_explicit_output());
    assert_eq!(output_labels(&explicit), "ji");
    assert_eq!(static_shape(&explicit), vec![Some(4), Some(2)]);

    let implicit = plan("za,ay", &[&[2, 3], &[3, 5]]);
    assert!(!implicit.has_explicit_output());
    assert_eq!(output_labels(&implicit), "yz");
    assert_eq!(static_shape(&implicit), vec![Some(5), Some(2)]);
}

#[test]
fn mixed_case_labels_are_distinct_and_implicitly_sorted_by_ascii() {
    let implicit = plan("Za,aB", &[&[2, 3], &[3, 4]]);
    assert_eq!(output_labels(&implicit), "BZ");
    assert_eq!(static_shape(&implicit), vec![Some(4), Some(2)]);

    let explicit = plan("aA->Aa", &[&[2, 3]]);
    assert_eq!(output_labels(&explicit), "Aa");
    assert_eq!(static_shape(&explicit), vec![Some(3), Some(2)]);
    assert_eq!(
        explicit
            .logical_axes()
            .iter()
            .filter(|axis| matches!(axis.axis(), EinsumAxis::Label(_)))
            .count(),
        2,
        "upper- and lower-case labels are different logical axes"
    );
}

#[test]
fn only_ascii_space_is_ignored() {
    let spaced = plan(" i k , k j -> j i ", &[&[2, 3], &[3, 4]]);
    assert_eq!(spaced.equation(), "ik,kj->ji");

    for invalid in ['\t', '\n', '\u{00a0}', '\u{2003}', '\u{2028}'] {
        let equation = format!("i{invalid}->i");
        let shape = [7usize];
        let inputs = [EinsumInput::new(DataType::Float32, &shape)];
        let error = EinsumPlan::build(&equation, &inputs).unwrap_err();
        assert_eq!(error.equation(), equation);
        assert!(matches!(
            error.kind(),
            EinsumPlanErrorKind::InvalidCharacter {
                side: EinsumEquationSide::Input(0),
                offset: 1,
                found,
            } if *found == invalid
        ));
    }
}

#[test]
fn scalar_rank_one_and_zero_dimensions_are_preserved() {
    for equation in ["", "->", "   ->   "] {
        let scalar = plan(equation, &[&[]]);
        assert!(scalar.output_axes().is_empty());
        assert_eq!(scalar.static_output_numel(), Some(1));
        assert!(matches!(
            scalar.classification(),
            EinsumClassification::ViewOnlyPermutation(view) if view.is_identity()
        ));
    }

    let rank_one = plan("i->i", &[&[7]]);
    assert_eq!(static_shape(&rank_one), vec![Some(7)]);
    let zero = plan("ij->ji", &[&[0, usize::MAX]]);
    assert_eq!(static_shape(&zero), vec![Some(usize::MAX), Some(0)]);
    assert_eq!(zero.static_output_numel(), Some(0));
}

#[test]
fn explicit_ellipses_expand_to_one_fixed_rank() {
    let plan = plan("...ij,j...k->...ik", &[&[6, 5, 2, 3], &[3, 6, 5, 4]]);
    assert_eq!(
        static_shape(&plan),
        vec![Some(6), Some(5), Some(2), Some(4)]
    );
    assert_eq!(
        plan.output_axes(),
        &[
            EinsumAxis::Ellipsis(0),
            EinsumAxis::Ellipsis(1),
            EinsumAxis::Label(EinsumLabel(b'i')),
            EinsumAxis::Label(EinsumLabel(b'k')),
        ]
    );
    assert_eq!(
        plan.operands()[0].axes(),
        &[
            EinsumAxis::Ellipsis(0),
            EinsumAxis::Ellipsis(1),
            EinsumAxis::Label(EinsumLabel(b'i')),
            EinsumAxis::Label(EinsumLabel(b'j')),
        ]
    );
    assert_eq!(
        plan.operands()[1].axes(),
        &[
            EinsumAxis::Label(EinsumLabel(b'j')),
            EinsumAxis::Ellipsis(0),
            EinsumAxis::Ellipsis(1),
            EinsumAxis::Label(EinsumLabel(b'k')),
        ]
    );
}

#[test]
fn unequal_explicit_ellipsis_ranks_are_rejected() {
    assert_ellipsis_rank_mismatch("...ij,j...k->...ik", &[5, 2, 3], &[3, 6, 5, 4], 1, 2);
    assert_ellipsis_rank_mismatch("...ij,...jk->...ik", &[2, 3], &[6, 5, 3, 4], 0, 2);
}

#[test]
fn terms_without_ellipsis_do_not_acquire_broadcast_axes() {
    let explicit = plan("ij,...jk->...ik", &[&[2, 3], &[6, 5, 3, 4]]);
    assert_eq!(
        static_shape(&explicit),
        vec![Some(6), Some(5), Some(2), Some(4)]
    );
    assert!(!explicit.operands()[0].has_ellipsis());
    assert_eq!(explicit.operands()[0].ellipsis_rank(), 0);
    assert_eq!(explicit.operands()[0].axes().len(), 2);

    let implicit = plan("ij,...jk", &[&[2, 3], &[6, 5, 3, 4]]);
    assert_eq!(
        static_shape(&implicit),
        vec![Some(6), Some(5), Some(2), Some(4)]
    );

    let zero_rank = plan("...ij,...jk->...ik", &[&[2, 3], &[3, 4]]);
    assert_eq!(static_shape(&zero_rank), vec![Some(2), Some(4)]);
    assert!(
        zero_rank
            .operands()
            .iter()
            .all(EinsumOperandPlan::has_ellipsis)
    );
    assert!(
        zero_rank
            .operands()
            .iter()
            .all(|operand| operand.ellipsis_rank() == 0)
    );
    assert!(
        zero_rank
            .output_axes()
            .iter()
            .all(|axis| !matches!(axis, EinsumAxis::Ellipsis(_)))
    );
}

#[test]
fn symbolic_ellipsis_retains_runtime_broadcast_constraints() {
    let left = [Dim::Symbolic(SymbolId(1)), Dim::Static(2), Dim::Static(3)];
    let right = [Dim::Static(6), Dim::Static(3), Dim::Static(4)];
    let inputs = [
        EinsumInput::new(DataType::Float32, &left),
        EinsumInput::new(DataType::Float32, &right),
    ];
    let plan = EinsumPlan::build("...ij,...jk->...ik", &inputs).unwrap();
    assert_eq!(static_shape(&plan), vec![Some(6), Some(2), Some(4)]);
    let batch = plan
        .logical_axes()
        .iter()
        .find(|logical| logical.axis() == EinsumAxis::Ellipsis(0))
        .unwrap();
    assert_eq!(batch.rule(), EinsumDimensionRule::Broadcast);
    assert!(batch.requires_runtime_check());
    assert_eq!(batch.occurrences().len(), 2);
}

#[test]
fn repeated_labels_form_diagonal_views() {
    let diagonal = plan("...iii->...i", &[&[2, 5, 5, 5]]);
    let EinsumClassification::DiagonalView(view) = diagonal.classification() else {
        panic!("expected diagonal view");
    };
    assert!(view.is_identity());
    let operand = &diagonal.operands()[0];
    assert_eq!(operand.diagonal_axis_indices(), &[1]);
    assert_eq!(operand.unique_axes()[1].input_axes(), &[1, 2, 3]);
    assert_eq!(static_shape(&diagonal), vec![Some(2), Some(5)]);

    let reduced = plan("ii", &[&[4, 4]]);
    assert!(matches!(
        reduced.classification(),
        EinsumClassification::ReductionOrElementwise(_)
    ));
    assert_eq!(reduced.reduction_axes().len(), 1);
}

#[test]
fn every_rank_three_output_permutation_is_a_view() {
    let cases = [
        ("abc->abc", [0, 1, 2]),
        ("abc->acb", [0, 2, 1]),
        ("abc->bac", [1, 0, 2]),
        ("abc->bca", [1, 2, 0]),
        ("abc->cab", [2, 0, 1]),
        ("abc->cba", [2, 1, 0]),
    ];
    for (equation, expected) in cases {
        let plan = plan(equation, &[&[2, 3, 4]]);
        let EinsumClassification::ViewOnlyPermutation(view) = plan.classification() else {
            panic!("{equation} was not a view");
        };
        assert_eq!(view.output_to_operand_axis(), expected);
    }
}

#[test]
fn elementwise_outer_product_and_nary_local_reduction_share_one_class() {
    for (equation, shapes, output) in [
        ("ij,ij->ij", vec![&[2, 3][..], &[2, 3][..]], "ij"),
        ("i,j->ij", vec![&[2][..], &[3][..]], "ij"),
        ("ij,i,i->i", vec![&[2, 3][..], &[2][..], &[2][..]], "i"),
    ] {
        let plan = plan(equation, &shapes);
        let EinsumClassification::ReductionOrElementwise(reduction) = plan.classification() else {
            panic!("{equation} was not reduction/elementwise");
        };
        assert_eq!(output_labels(&plan), output);
        assert_eq!(reduction.output_rank(), output.len());
        assert_eq!(reduction.operand_axis_mappings().len(), shapes.len());
    }
}

#[test]
fn matrix_contraction_carries_complete_gemm_layout() {
    let plan = plan("ik,kj->ij", &[&[2, 3], &[3, 4]]);
    let EinsumClassification::Gemm(gemm) = plan.classification() else {
        panic!("expected GEMM");
    };
    assert!(gemm.batch_axes().is_empty());
    assert_eq!(
        gemm.left_free_axes()
            .iter()
            .map(|axis| axis_label(*axis))
            .collect::<String>(),
        "i"
    );
    assert_eq!(
        gemm.contract_axes()
            .iter()
            .map(|axis| axis_label(*axis))
            .collect::<String>(),
        "k"
    );
    assert_eq!(
        gemm.right_free_axes()
            .iter()
            .map(|axis| axis_label(*axis))
            .collect::<String>(),
        "j"
    );
    assert_eq!(gemm.left_axis_order(), &[Some(0), Some(1)]);
    assert_eq!(gemm.right_axis_order(), &[Some(0), Some(1)]);
    assert_eq!(gemm.output_permutation(), &[0, 1]);
    assert_eq!(gemm.geometry().batch(), EinsumDimension::Static(1));
    assert_eq!(gemm.geometry().m(), EinsumDimension::Static(2));
    assert_eq!(gemm.geometry().k(), EinsumDimension::Static(3));
    assert_eq!(gemm.geometry().n(), EinsumDimension::Static(4));
}

#[test]
fn bmm_layout_inserts_missing_batch_axes_and_records_output_permutation() {
    let plan = plan("mk,...kn->n...m", &[&[2, 3], &[6, 5, 3, 4]]);
    let EinsumClassification::Gemm(gemm) = plan.classification() else {
        panic!("expected BMM");
    };
    assert_eq!(gemm.left_axis_order(), &[None, None, Some(0), Some(1)]);
    assert_eq!(
        gemm.right_axis_order(),
        &[Some(0), Some(1), Some(2), Some(3)]
    );
    assert_eq!(gemm.output_permutation(), &[3, 0, 1, 2]);
    assert_eq!(
        gemm.geometry().batch_shape(),
        &[EinsumDimension::Static(6), EinsumDimension::Static(5)]
    );
    assert_eq!(gemm.geometry().batch(), EinsumDimension::Static(30));
}

#[test]
fn vector_and_multi_axis_contractions_flatten_without_shape_dispatch() {
    let dot = plan("i,i->", &[&[8], &[8]]);
    let EinsumClassification::Gemm(dot) = dot.classification() else {
        panic!("expected dot-product GEMM");
    };
    assert_eq!(dot.geometry().m(), EinsumDimension::Static(1));
    assert_eq!(dot.geometry().k(), EinsumDimension::Static(8));
    assert_eq!(dot.geometry().n(), EinsumDimension::Static(1));

    let multi = plan("abxy,xycd->dcab", &[&[2, 3, 5, 7], &[5, 7, 11, 13]]);
    let EinsumClassification::Gemm(multi) = multi.classification() else {
        panic!("expected flattened GEMM");
    };
    assert_eq!(multi.geometry().m(), EinsumDimension::Static(6));
    assert_eq!(multi.geometry().k(), EinsumDimension::Static(35));
    assert_eq!(multi.geometry().n(), EinsumDimension::Static(143));
    assert_eq!(multi.output_permutation(), &[2, 3, 0, 1]);
}

#[test]
fn general_contractions_and_reduced_ellipsis_have_bounded_trees() {
    let nary = plan("ij,jk,kl->il", &[&[2, 3], &[3, 4], &[4, 5]]);
    assert!(matches!(
        nary.planning_classification(),
        EinsumPlanningClassification::ContractionTree(tree)
            if tree.arity() == 3 && tree.candidates().len() == 12
    ));

    let mixed = plan("aik,kj->ij", &[&[7, 2, 3], &[3, 4]]);
    assert!(matches!(
        mixed.planning_classification(),
        EinsumPlanningClassification::ContractionTree(tree)
            if tree.arity() == 2 && tree.candidates().len() == 2
    ));

    let ellipsis = plan("...i,...i->i", &[&[5, 3], &[1, 3]]);
    assert!(matches!(
        ellipsis.planning_classification(),
        EinsumPlanningClassification::ContractionTree(tree)
            if tree.arity() == 2 && tree.preferred_candidate().is_some()
    ));
    assert!(ellipsis.generic_native().index_program().output_rank() == 1);
}

#[test]
fn parser_rejects_bad_counts_characters_arrows_and_ellipses() {
    let shape = [2usize];
    let one = [EinsumInput::new(DataType::Float32, &shape)];
    let none: [EinsumInput<'_, usize>; 0] = [];
    assert!(matches!(
        error_kind("i", &none),
        EinsumPlanErrorKind::NoInputs
    ));
    assert!(matches!(
        error_kind("i,j", &one),
        EinsumPlanErrorKind::InputCount {
            equation_terms: 2,
            inputs: 1
        }
    ));
    assert!(matches!(
        error_kind("i->i->i", &one),
        EinsumPlanErrorKind::MultipleOutputArrows
    ));
    assert!(matches!(
        error_kind("i$", &one),
        EinsumPlanErrorKind::InvalidCharacter {
            side: EinsumEquationSide::Input(0),
            found: '$',
            ..
        }
    ));
    assert!(matches!(
        error_kind("......i", &one),
        EinsumPlanErrorKind::MultipleEllipses {
            side: EinsumEquationSide::Input(0)
        }
    ));
}

#[test]
fn output_and_rank_legality_is_validated() {
    let matrix = [2usize, 3];
    let input = [EinsumInput::new(DataType::Float32, &matrix)];
    assert!(matches!(
        error_kind("i->i", &input),
        EinsumPlanErrorKind::InputRankMismatch {
            input: 0,
            rank: 2,
            named_labels: 1,
            has_ellipsis: false
        }
    ));
    assert!(matches!(
        error_kind("ij->ii", &input),
        EinsumPlanErrorKind::DuplicateOutputLabel { label }
            if label.as_char() == 'i'
    ));
    assert!(matches!(
        error_kind("ij->ik", &input),
        EinsumPlanErrorKind::OutputLabelMissingFromInputs { label }
            if label.as_char() == 'k'
    ));
    assert!(matches!(
        error_kind("ijk", &input),
        EinsumPlanErrorKind::InputRankMismatch {
            has_ellipsis: false,
            ..
        }
    ));
}

#[test]
fn label_and_ellipsis_dimension_conflicts_name_inputs_axes_and_labels() {
    let left = [2usize, 3];
    let wrong_label = [4usize, 5];
    let inputs = [
        EinsumInput::new(DataType::Float32, &left),
        EinsumInput::new(DataType::Float32, &wrong_label),
    ];
    let error = EinsumPlan::build("ij,ik->jk", &inputs).unwrap_err();
    assert!(matches!(
        error.kind(),
        EinsumPlanErrorKind::LabelDimensionMismatch {
            label,
            first_size: 2,
            second_size: 4,
            ..
        } if label.as_char() == 'i'
    ));
    assert!(error.to_string().contains("input #0 axis 0"));
    assert!(error.to_string().contains("input #1 axis 0"));

    let left = [2usize, 3, 4];
    let right = [5usize, 4, 6];
    let inputs = [
        EinsumInput::new(DataType::Float32, &left),
        EinsumInput::new(DataType::Float32, &right),
    ];
    let error = EinsumPlan::build("...ij,...jk->...ik", &inputs).unwrap_err();
    assert!(matches!(
        error.kind(),
        EinsumPlanErrorKind::EllipsisDimensionMismatch {
            axis: 0,
            first_size: 2,
            second_size: 5,
            ..
        }
    ));
}

#[test]
fn dtype_and_metadata_validation_is_explicit() {
    let shape = [2usize];
    let missing_dtype = [EinsumInput::from_optional(None, Some(&shape))];
    let error = EinsumPlan::build("i->i", &missing_dtype).unwrap_err();
    assert!(error.is_incomplete_metadata());
    assert!(matches!(
        error.kind(),
        EinsumPlanErrorKind::MissingInputDtype { input: 0 }
    ));

    let missing_shape = [EinsumInput::<usize>::from_optional(
        Some(DataType::Float32),
        None,
    )];
    assert!(matches!(
        error_kind("i->i", &missing_shape),
        EinsumPlanErrorKind::MissingInputShape { input: 0 }
    ));

    let known_invalid_after_unknown = [
        EinsumInput::<usize>::from_optional(None, None),
        EinsumInput::<usize>::from_optional(Some(DataType::Bool), None),
    ];
    assert!(matches!(
        error_kind("i,i->i", &known_invalid_after_unknown),
        EinsumPlanErrorKind::UnsupportedInputDtype {
            input: 1,
            dtype: DataType::Bool,
            ..
        }
    ));

    let invalid_known_shape_before_unknown = [
        EinsumInput::from_optional(Some(DataType::Float32), Some(&[2usize, 3][..])),
        EinsumInput::<usize>::from_optional(Some(DataType::Float32), None),
    ];
    assert!(matches!(
        error_kind("i,j->ij", &invalid_known_shape_before_unknown),
        EinsumPlanErrorKind::InputRankMismatch {
            input: 0,
            rank: 2,
            named_labels: 1,
            ..
        }
    ));

    let unsupported = [EinsumInput::new(DataType::Bool, &shape)];
    assert!(matches!(
        error_kind("i->i", &unsupported),
        EinsumPlanErrorKind::UnsupportedInputDtype {
            input: 0,
            dtype: DataType::Bool,
        }
    ));

    let bfloat16 = [EinsumInput::new(DataType::BFloat16, &shape)];
    let error = EinsumPlan::build("i->i", &bfloat16).unwrap_err();
    assert!(matches!(
        error.kind(),
        EinsumPlanErrorKind::UnsupportedInputDtype {
            input: 0,
            dtype: DataType::BFloat16,
        }
    ));
    assert_eq!(error.schema(), Some(EinsumSchema::V12));
    assert!(error.to_string().contains("not admitted by Einsum-12"));
    assert!(EinsumPlan::build_for_schema("i->i", &bfloat16, EinsumSchema::V28).is_ok());

    let integer = [3usize];
    let mismatch = [
        EinsumInput::new(DataType::Float32, &shape),
        EinsumInput::new(DataType::Int32, &integer),
    ];
    assert!(matches!(
        error_kind("i,i->i", &mismatch),
        EinsumPlanErrorKind::InputDtypeMismatch {
            input: 1,
            expected: DataType::Float32,
            actual: DataType::Int32
        }
    ));
}

#[test]
fn shape_only_planning_does_not_fabricate_a_dtype() {
    let left = [2usize, 3];
    let right = [3usize, 4];
    let plan = EinsumShapePlan::build("ik,kj->ij", &[&left, &right]).unwrap();
    assert!(matches!(
        plan.classification(),
        EinsumClassification::Gemm(_)
    ));
    assert_eq!(
        plan.output_shape()
            .iter()
            .map(|dimension| dimension.as_static())
            .collect::<Vec<_>>(),
        [Some(2), Some(4)]
    );
}

#[test]
fn checked_geometry_reports_input_output_and_gemm_group_overflow() {
    let overflow = [usize::MAX, 2];
    let input = [EinsumInput::new(DataType::Float32, &overflow)];
    assert!(matches!(
        error_kind("ij->ij", &input),
        EinsumPlanErrorKind::GeometryOverflow {
            target: EinsumOverflowTarget::Input(0)
        }
    ));

    let output_overflow = [usize::MAX, 2, 0];
    let input = [EinsumInput::new(DataType::Float32, &output_overflow)];
    assert!(matches!(
        error_kind("abc->ab", &input),
        EinsumPlanErrorKind::GeometryOverflow {
            target: EinsumOverflowTarget::Output
        }
    ));

    let left = [usize::MAX, 2, 0];
    let right = [0usize, 0];
    let inputs = [
        EinsumInput::new(DataType::Float32, &left),
        EinsumInput::new(DataType::Float32, &right),
    ];
    assert!(matches!(
        error_kind("abk,kn->abn", &inputs),
        EinsumPlanErrorKind::GeometryOverflow {
            target: EinsumOverflowTarget::GemmM
        }
    ));

    let left = [0usize, usize::MAX, 2];
    let right = [usize::MAX, 2, 0];
    let inputs = [
        EinsumInput::new(DataType::Float32, &left),
        EinsumInput::new(DataType::Float32, &right),
    ];
    assert!(matches!(
        error_kind("mab,abn->mn", &inputs),
        EinsumPlanErrorKind::GeometryOverflow {
            target: EinsumOverflowTarget::GemmK
        }
    ));

    let left = [usize::MAX, 2, 0, 1];
    let right = [usize::MAX, 2, 1, 0];
    let inputs = [
        EinsumInput::new(DataType::Float32, &left),
        EinsumInput::new(DataType::Float32, &right),
    ];
    assert!(matches!(
        error_kind("abmk,abkn->abmn", &inputs),
        EinsumPlanErrorKind::GeometryOverflow {
            target: EinsumOverflowTarget::GemmBatch
        }
    ));
}

#[test]
fn output_resolution_uses_the_planned_representative_and_broadcast_order() {
    let left = [1usize, 2, 3];
    let right = [6usize, 3, 4];
    let inputs = [
        EinsumInput::new(DataType::Float32, &left),
        EinsumInput::new(DataType::Float32, &right),
    ];
    let plan = EinsumPlan::build("...ij,...jk->...ik", &inputs).unwrap();
    let shapes: [&[usize]; 2] = [&left, &right];
    let mut calls = 0;
    let output = plan
        .resolve_output_shape(&shapes, |left, right| {
            calls += 1;
            if *left == 1 {
                Ok::<_, ()>(*right)
            } else if *right == 1 || left == right {
                Ok(*left)
            } else {
                Err(())
            }
        })
        .unwrap();
    assert_eq!(output, vec![6, 2, 4]);
    assert_eq!(calls, 1);

    assert!(matches!(
        plan.resolve_output_shape(&shapes[..1], |left, _| Ok::<_, ()>(*left)),
        Err(EinsumResolveError::InputCount {
            expected: 2,
            found: 1
        })
    ));
    let short = [1usize, 2];
    let wrong_shapes: [&[usize]; 2] = [&short, &right];
    assert!(matches!(
        plan.resolve_output_shape(&wrong_shapes, |left, _| Ok::<_, ()>(*left)),
        Err(EinsumResolveError::InputRank {
            input: 0,
            expected: 3,
            found: 2
        })
    ));
}

#[test]
fn symbolic_plan_validates_concrete_shapes_and_resolves_gemm_geometry() {
    let left = [
        Dim::Symbolic(SymbolId(1)),
        Dim::Static(2),
        Dim::Symbolic(SymbolId(2)),
    ];
    let right = [
        Dim::Symbolic(SymbolId(3)),
        Dim::Symbolic(SymbolId(2)),
        Dim::Static(4),
    ];
    let inputs = [
        EinsumInput::new(DataType::Float32, &left),
        EinsumInput::new(DataType::Float32, &right),
    ];
    let plan = EinsumPlan::build("...mk,...kn->...mn", &inputs).unwrap();
    let concrete_left = [1usize, 2, 3];
    let concrete_right = [6usize, 3, 4];
    let concrete: [&[usize]; 2] = [&concrete_left, &concrete_right];
    assert_eq!(
        plan.resolve_concrete_output_shape(&concrete).unwrap(),
        vec![6, 2, 4]
    );
    let geometry = plan
        .resolve_concrete_gemm_geometry(&concrete)
        .unwrap()
        .unwrap();
    assert_eq!(geometry.batch_shape(), &[6]);
    assert_eq!(geometry.batch(), 6);
    assert_eq!(geometry.m(), 2);
    assert_eq!(geometry.k(), 3);
    assert_eq!(geometry.n(), 4);

    let wrong_contract = [6usize, 5, 4];
    let wrong: [&[usize]; 2] = [&concrete_left, &wrong_contract];
    assert!(matches!(
        plan.resolve_concrete_output_shape(&wrong).unwrap_err().kind(),
        EinsumPlanErrorKind::LabelDimensionMismatch {
            label,
            first_size: 3,
            second_size: 5,
            ..
        } if label.as_char() == 'k'
    ));

    let wrong_static = [1usize, 7, 3];
    let wrong: [&[usize]; 2] = [&wrong_static, &concrete_right];
    assert!(matches!(
        plan.resolve_concrete_output_shape(&wrong)
            .unwrap_err()
            .kind(),
        EinsumPlanErrorKind::ResolvedInputDimensionMismatch {
            input: 0,
            axis: 1,
            expected: 2,
            found: 7
        }
    ));
}
