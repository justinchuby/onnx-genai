use super::*;
use crate::kernels::testutil::Owned;
use onnx_runtime_ep_api::{
    DevicePtrMut, routed_execution::RoutedOperation, routed_experts::ExpertGroupIndex,
};
use std::cell::Cell;

type ExpectedRows = [[(usize, f32); 2]; 4];
fn config() -> RoutedMoe<SoftmaxFirst> {
    RoutedMoe {
        k: 2,
        semantics: SoftmaxFirst,
        first: BankFormat::Affine { block: 1, zero: 7 },
        down: BankFormat::Affine { block: 1, zero: 7 },
    }
}
fn fixture(probabilities: [[f32; 3]; 4]) -> [Owned; 8] {
    let mut scales = Vec::new();
    for expert in 0..3 {
        for row in 0..8 {
            scales.extend_from_slice(&[expert as f32 + if row < 4 { 0.25 } else { 1.5 }, 1.]);
        }
    }
    [
        Owned::f32(&[4, 2], &[1., 0., 1., 0., 1., 0., 1., 0.]),
        Owned::f32(
            &[4, 3],
            &probabilities.into_iter().flatten().collect::<Vec<_>>(),
        ),
        Owned::u8(&[3, 8, 1], &[0x78; 24]),
        Owned::f32(&[3, 8, 2], &scales),
        Owned::u8(&[0], &[]),
        Owned::u8(&[3, 2, 2], &[0x88; 12]),
        Owned::f32(&[3, 2, 4], &[1.; 24]),
        Owned::u8(&[0], &[]),
    ]
}
fn run(
    kernel: &RoutedMoe<SoftmaxFirst>,
    inputs: &[Owned; 8],
    output: &mut Owned,
    driver: &mut dyn RoutedDriver,
) -> Result<()> {
    let mut inputs = inputs.iter().map(Owned::view).collect::<Vec<_>>();
    inputs[4] = TensorView::absent(DataType::Uint8);
    inputs[7] = TensorView::absent(DataType::Uint8);
    let mut output = output.view_mut();
    let metadata = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
        .collect::<Vec<_>>();
    let requirement = kernel
        .workspace_requirement_for_execution(
            &inputs,
            std::slice::from_ref(&output),
            &metadata,
            &[OutputMetadata::from_view(&output)],
            None,
        )?
        .require_ready()?;
    let bytes = requirement.capacity.minimum() as usize;
    let mut storage = vec![0u64; bytes.div_ceil(8)];
    kernel
        .routed_program()
        .expect("native SoftmaxFirst must expose its consumed snapshot")
        .execute_routed(
            &inputs,
            std::slice::from_mut(&mut output),
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                (bytes != 0)
                    .then(|| WorkspaceView::new(DevicePtrMut(storage.as_mut_ptr().cast()), bytes)),
                None,
            ),
            driver,
        )
}
// Literal bank values make both projections independent of a routing/body
// implementation: X=[1,0], each gate=e+.25, up=e+1.5, down coefficients=1.
// The source has one 32-element Exp tensor, not per-expert 16-element tensors.
fn expected(rows: &ExpectedRows) -> Vec<f32> {
    let mut negative = Vec::new();
    for row in rows {
        for &(expert, _) in row {
            negative.extend_from_slice(&[-(expert as f32 + 0.25); 4]);
        }
    }
    let mut exponential = vec![0.; negative.len()];
    crate::kernels::simd_activations::exp_f32_slice(&negative, &mut exponential);
    let mut result = Vec::new();
    for (row, routes) in rows.iter().enumerate() {
        let mut sum = 0.;
        for (rank, &(expert, probability)) in routes.iter().enumerate() {
            let mut projection = 0.;
            for col in 0..4 {
                let slot = (row * 2 + rank) * 4 + col;
                projection += (-negative[slot] / (1. + exponential[slot])) * (expert as f32 + 1.5);
            }
            sum += projection * probability;
        }
        result.extend_from_slice(&[sum; 2]);
    }
    result
}
struct Inspect<'a> {
    expected: &'a ExpectedRows,
    reverse: bool,
    calls: usize,
}
impl RoutedDriver for Inspect<'_> {
    fn execute(&mut self, operation: RoutedOperation<'_>) -> Result<()> {
        self.calls += 1;
        assert_eq!(operation.routes().route_count(), 8);
        for (row, expected) in self.expected.iter().enumerate() {
            let actual = operation
                .routes()
                .row_selections(row)?
                .map(|(expert, weight)| (expert, weight.to_bits()))
                .collect::<Vec<_>>();
            assert_eq!(
                actual,
                expected.map(|(expert, weight)| (expert, weight.to_bits()))
            );
        }
        for group in operation.routes().groups() {
            let expected = self
                .expected
                .iter()
                .flatten()
                .enumerate()
                .filter_map(|(slot, &(expert, _))| (expert == group.expert()).then_some(slot))
                .collect::<Vec<_>>();
            assert_eq!(group.slots(), expected);
            assert_eq!(
                group.iter().map(|task| task.slot).collect::<Vec<_>>(),
                expected
            );
        }
        if self.reverse {
            let groups = operation.routes().selected_experts().len();
            let first = [ExpertGroupIndex::new(groups - 1)];
            let rest = (0..groups - 1)
                .map(ExpertGroupIndex::new)
                .collect::<Vec<_>>();
            operation.run_partitions(&[&first, &[], &rest])
        } else {
            operation.run()
        }
    }
}
#[test]
fn consumed_routes_change_once_and_reverse_partitions_preserve_global_exp_and_slot_order() {
    let kernel = config();
    let cases: [([[f32; 3]; 4], ExpectedRows); 2] = [
        ([[0.1, 0.7, 0.2]; 4], [[(1, 0.7), (2, 0.2)]; 4]),
        (
            [
                [0.8, 0.1, 0.1],
                [0.05, 0.9, 0.05],
                [0.1, 0.2, 0.7],
                [0.8, 0.1, 0.1],
            ],
            [
                [(0, 0.8), (1, 0.1)],
                [(1, 0.9), (0, 0.05)],
                [(2, 0.7), (1, 0.2)],
                [(0, 0.8), (1, 0.1)],
            ],
        ),
    ];
    for (probabilities, selected) in cases {
        let inputs = fixture(probabilities);
        let expected = expected(&selected)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        for reverse in [false, true] {
            let mut output = Owned::f32(&[4, 2], &[123.; 8]);
            let mut driver = Inspect {
                expected: &selected,
                reverse,
                calls: 0,
            };
            run(&kernel, &inputs, &mut output, &mut driver).unwrap();
            assert_eq!(driver.calls, 1);
            assert_eq!(
                output
                    .to_f32()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }
}
#[test]
fn skip_failure_unwind_and_invalid_last_partition_cannot_publish_y() {
    struct Driver<'a> {
        mode: usize,
        live: &'a Cell<bool>,
    }
    impl RoutedDriver for Driver<'_> {
        fn execute(&mut self, operation: RoutedOperation<'_>) -> Result<()> {
            struct Guard<'a>(&'a Cell<bool>);
            impl Drop for Guard<'_> {
                fn drop(&mut self) {
                    self.0.set(false);
                }
            }
            self.live.set(true);
            let _guard = Guard(self.live);
            match self.mode {
                0 => Ok(()),
                1 => Err(error_for(OP, "injected pre-body driver refusal")),
                2 => {
                    operation.run()?;
                    Err(error_for(OP, "injected post-body driver refusal"))
                }
                3 => panic!("injected driver unwind"),
                _ => operation
                    .run_partitions(&[&[ExpertGroupIndex::new(0)], &[ExpertGroupIndex::new(2)]]),
            }
        }
    }
    let inputs = fixture([[0.1, 0.7, 0.2]; 4]);
    for mode in 0..5 {
        let live = Cell::new(false);
        let mut driver = Driver { mode, live: &live };
        let mut output = Owned::f32(&[4, 2], &[123.; 8]);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run(&config(), &inputs, &mut output, &mut driver)
        }));
        if mode == 3 {
            assert!(result.is_err());
        } else {
            assert!(result.unwrap().is_err());
        }
        assert!(!live.get());
        assert_eq!(output.to_f32(), [123.; 8]);
    }
}
#[test]
fn zero_nan_and_signed_zero_probabilities_are_not_activity_masks() {
    struct InspectWeights;
    impl RoutedDriver for InspectWeights {
        fn execute(&mut self, operation: RoutedOperation<'_>) -> Result<()> {
            assert_eq!(operation.routes().route_count(), 12);
            assert_eq!(operation.routes().selected_experts(), &[0, 1, 2]);
            for group in operation.routes().groups() {
                for task in group.iter() {
                    let expected = [f32::NAN, 0., -0.][group.expert()];
                    if expected.is_nan() {
                        assert!(task.weight.is_nan());
                    } else {
                        assert_eq!(task.weight.to_bits(), expected.to_bits());
                    }
                }
            }
            operation.run()
        }
    }
    let mut kernel = config();
    kernel.k = 3;
    let mut inputs = fixture([[f32::NAN, 0., -0.]; 4]);
    inputs[0] = Owned::f32(&[4, 2], &[f32::NAN; 8]);
    let mut output = Owned::f32(&[4, 2], &[123.; 8]);
    run(&kernel, &inputs, &mut output, &mut InspectWeights).unwrap();
    assert!(output.to_f32().iter().all(|v| v.is_nan()));
}
#[test]
fn empty_snapshot_dispatches_once_without_workspace_but_validates_scales() {
    struct Empty(usize);
    impl RoutedDriver for Empty {
        fn execute(&mut self, operation: RoutedOperation<'_>) -> Result<()> {
            self.0 += 1;
            assert!(operation.routes().is_empty());
            operation.run()
        }
    }
    let mut inputs = fixture([[0.1, 0.7, 0.2]; 4]);
    inputs[0] = Owned::f32(&[0, 2], &[]);
    inputs[1] = Owned::f32(&[0, 3], &[]);
    let mut output = Owned::zeros_f32(&[0, 2]);
    let mut driver = Empty(0);
    run(&config(), &inputs, &mut output, &mut driver).unwrap();
    assert_eq!(driver.0, 1);
    inputs[3] = Owned::f32(&[3, 8, 2], &[0.; 48]);
    assert!(run(&config(), &inputs, &mut output, &mut driver).is_err());
    assert_eq!(
        driver.0, 1,
        "invalid empty input scales must refuse before driver entry"
    );
}
