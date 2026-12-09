//! Verify and optimize the region program before sending it to the Drift builder.

use std::ffi::c_void;
use std::ptr::NonNull;

use onnx_runtime_ep_api::{EpError, Result};

use super::{
    Backend, COMPARE_SELECT_CODE, CONCAT, MATMUL, RMS, RegionInput, RegionNode, SMALL_ATTENTION,
    SUB_CODE, diagnostic, rewrites,
};
use super::{FP32_REGION_INPUT, I64_CAST_REGION_INPUT};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum ValuePlan {
    Unused = 0,
    Live = 1,
    PackedProjection = 2,
}

#[derive(Clone, Copy)]
enum Operands {
    One,
    Two,
    Four,
}

impl Operands {
    fn source(op: u32) -> Option<Self> {
        Some(match op {
            0..=3 | MATMUL | CONCAT | SUB_CODE | 40..=42 | 46..=49 | 52 | 56 => Self::Two,
            COMPARE_SELECT_CODE => Self::Four,
            4..=8 | 10..=14 | 16 | 20..=28 | 30..=39 | 43..=45 | 50..=51 | 53..=55 | 57..=70 => {
                Self::One
            }
            _ => return None,
        })
    }

    fn all(self, instruction: &RegionNode) -> [Option<u32>; 4] {
        let node = &instruction.node;
        match self {
            Self::One => [Some(node.left), None, None, None],
            Self::Two => [Some(node.left), Some(node.right), None, None],
            // Casting a negative geometry slot yields a value outside every
            // valid earlier SSA range, so it is rejected as an invalid operand.
            Self::Four => [
                Some(node.left),
                Some(node.right),
                Some(instruction.geometry[0] as u32),
                Some(instruction.geometry[1] as u32),
            ],
        }
    }
}

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift region: {detail}"))
}

pub(super) fn elements(shape: [i32; 4]) -> Option<i32> {
    shape.into_iter().try_fold(1i32, |product, dim| {
        if dim <= 0 {
            return None;
        }
        product.checked_mul(dim).filter(|&n| n <= i32::MAX - 3)
    })
}

struct Plan {
    instructions: Vec<RegionNode>,
    values: Vec<ValuePlan>,
}

impl Plan {
    fn new(
        inputs: &[RegionInput],
        constants: &[Option<NonNull<f32>>],
        instructions: &[RegionNode],
        results: &[u32],
    ) -> Result<Self> {
        let value_count = inputs
            .len()
            .checked_add(instructions.len())
            .filter(|&count| u32::try_from(count).is_ok())
            .ok_or_else(|| invalid("too many SSA values; split the region into smaller graphs"))?;
        if inputs.is_empty()
            || instructions.is_empty()
            || results.is_empty()
            || constants.len() != inputs.len()
            || constants.iter().all(Option::is_some)
        {
            return Err(invalid(
                "bind one initializer slot per input, at least one runtime input, one instruction and one output",
            ));
        }
        for (index, (input, constant)) in inputs.iter().zip(constants).enumerate() {
            let count = elements(input.shape).ok_or_else(|| {
                invalid(format!(
                    "input {index} has invalid shape {:?}; use positive BHWC dimensions with a representable element count",
                    input.shape
                ))
            })?;
            match input.storage {
                FP32_REGION_INPUT => {}
                I64_CAST_REGION_INPUT if constant.is_none() && count <= (i32::MAX - 3) / 4 => {}
                I64_CAST_REGION_INPUT => {
                    return Err(invalid(format!(
                        "input {index} has invalid INT64 storage; bind it at runtime with at most {} elements",
                        (i32::MAX - 3) / 4
                    )));
                }
                _ => {
                    return Err(invalid(format!(
                        "input {index} uses unknown storage {}; use FP32 or an INT64 cast import",
                        input.storage
                    )));
                }
            }
        }
        for (index, instruction) in instructions.iter().enumerate() {
            let op = instruction.node.op;
            let operands = Operands::source(op).ok_or_else(|| {
                invalid(format!(
                    "instruction {index} has unsupported opcode {op}; select a supported Drift operation"
                ))
            })?;
            let earlier = inputs.len() + index;
            for operand in operands.all(instruction).into_iter().flatten() {
                if operand as usize >= earlier {
                    return Err(invalid(format!(
                        "instruction {index} (opcode {op}) reads value {operand}; refer to a region input or an earlier instruction"
                    )));
                }
            }
            if elements(instruction.output).is_none() {
                return Err(invalid(format!(
                    "instruction {index} has invalid output shape {:?}; use positive BHWC dimensions with a representable element count",
                    instruction.output
                )));
            }
        }
        let mut values = vec![ValuePlan::Unused; value_count];
        for (index, &result) in results.iter().enumerate() {
            let slot = result as usize;
            if !(inputs.len()..value_count).contains(&slot) {
                return Err(invalid(format!(
                    "output {index} names value {result}; return a computed instruction result"
                )));
            }
            values[slot] = ValuePlan::Live;
        }
        Ok(Self {
            instructions: instructions.to_vec(),
            values,
        })
    }

    fn optimize(
        &mut self,
        inputs: &[RegionInput],
        constants: &[Option<NonNull<f32>>],
        scalar_constants: &[Option<f32>],
        results: &[u32],
    ) {
        rewrites::rewrite(inputs, scalar_constants, &mut self.instructions, results);
        for (index, instruction) in self.instructions.iter().enumerate().rev() {
            let result = inputs.len() + index;
            if self.values[result] == ValuePlan::Unused {
                continue;
            }
            let node = &instruction.node;
            let operands = match node.op {
                RMS => Operands::One,
                SMALL_ATTENTION => Operands::Four,
                // Prepack shared immutable MatMul weights in the Drift builder.
                // Such a weight only needs a tensor upload if another operation reads it.
                MATMUL
                    if instruction.geometry[1] == 1
                        && constants
                            .get(node.right as usize)
                            .is_some_and(Option::is_some) =>
                {
                    self.values[result] = ValuePlan::PackedProjection;
                    Operands::One
                }
                op => Operands::source(op).expect("validated or rewritten region instruction"),
            };
            for operand in operands.all(instruction).into_iter().flatten() {
                self.values[operand as usize] = ValuePlan::Live;
            }
        }
    }
}

/// # Safety
/// Non-null constant pointers must be aligned and refer to the full FP32 input
/// extent for this call. The native compiler copies all constants it consumes.
pub(super) unsafe fn compile(
    backend: &Backend,
    inputs: &[RegionInput],
    constant_data: &[*const f32],
    instructions: &[RegionNode],
    results: &[u32],
    action: &str,
) -> Result<NonNull<c_void>> {
    let constants: Vec<_> = constant_data
        .iter()
        .map(|ptr| NonNull::new(ptr.cast_mut()))
        .collect();
    let mut plan = Plan::new(inputs, &constants, instructions, results)?;
    let scalar_constants: Vec<_> = inputs
        .iter()
        .zip(&constants)
        .map(|(input, ptr)| {
            if input.shape == [1; 4] {
                // SAFETY: the caller keeps each validated FP32 constant live.
                ptr.map(|ptr| unsafe { ptr.as_ptr().read() })
            } else {
                None
            }
        })
        .collect();
    plan.optimize(inputs, &constants, &scalar_constants, results);
    if let Some(commands) =
        super::builder::Commands::resolve(inputs, &plan.instructions, &plan.values)
    {
        // SAFETY: this forwards the validated constant extent contract above.
        return unsafe {
            commands.compile(
                &backend.builder_api,
                inputs,
                &constants,
                &plan.instructions,
                &plan.values,
                results,
            )
        };
    }

    let mut error = [0; 1024];
    // SAFETY: plan validation establishes descriptor and array extents. All
    // pointers and the lowering callback remain live until compilation returns.
    let handle = unsafe {
        (backend.compile_region)(
            inputs.as_ptr(),
            inputs.len(),
            constant_data.as_ptr(),
            plan.instructions.as_ptr(),
            plan.instructions.len(),
            plan.values.as_ptr().cast(),
            results.as_ptr(),
            results.len(),
            super::super::lowering_binary::lower_region_binary,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    NonNull::new(handle).ok_or_else(|| diagnostic(action, &error))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DriftNode;

    fn instruction(op: u32, left: u32, right: u32) -> RegionNode {
        RegionNode {
            node: DriftNode { op, left, right },
            output: [1; 4],
            geometry: [0; 8],
        }
    }

    #[test]
    fn marks_shared_projection_weights_only_when_a_tensor_consumer_needs_them() {
        let inputs = [RegionInput::float([1; 4]), RegionInput::float([1; 4])];
        let mut projection = instruction(MATMUL, 0, 1);
        projection.geometry[..5].fill(1);
        let program = [projection, instruction(0, 1, 2)];
        let weight = 2.0;
        let constants = [None, Some(NonNull::from(&weight))];
        let scalars = [None, Some(weight)];
        let mut plan = Plan::new(&inputs, &constants, &program, &[2]).unwrap();
        plan.optimize(&inputs, &constants, &scalars, &[2]);
        use ValuePlan::{Live, PackedProjection, Unused};
        assert_eq!(plan.values, [Live, Unused, PackedProjection, Unused]);

        let mut plan = Plan::new(&inputs, &constants, &program, &[3]).unwrap();
        plan.optimize(&inputs, &constants, &scalars, &[3]);
        assert_eq!(plan.values, [Live, Live, PackedProjection, Live]);
    }

    #[test]
    fn compare_select_keeps_both_branch_operands_and_rejects_bad_geometry_slots() {
        let inputs = std::array::from_fn::<_, 4, _>(|_| RegionInput::float([1; 4]));
        let constants = [None; 4];
        let mut node = instruction(COMPARE_SELECT_CODE, 0, 1);
        node.geometry[..2].copy_from_slice(&[2, 3]);
        let mut plan = Plan::new(&inputs, &constants, &[node], &[4]).unwrap();
        plan.optimize(&inputs, &constants, &[None; 4], &[4]);
        assert_eq!(plan.values, [ValuePlan::Live; 5]);

        for operand in [-1, 4] {
            node.geometry[1] = operand;
            let error = Plan::new(&inputs, &constants, &[node], &[4])
                .err()
                .expect("invalid branch operand");
            assert!(error.to_string().contains("earlier instruction"));
        }
    }

    #[test]
    fn validates_unreachable_instructions_and_rejects_implicit_output_aliases() {
        let inputs = [RegionInput::float([1; 4])];
        let mut malformed = instruction(0, 0, 0);
        malformed.output = [1, 1, i32::MAX, 2];
        let error = Plan::new(&inputs, &[None], &[instruction(0, 0, 0), malformed], &[1])
            .err()
            .expect("overflowing shape");
        assert!(
            error
                .to_string()
                .contains("instruction 1 has invalid output shape")
        );
        let error = Plan::new(&inputs, &[None], &[instruction(RMS, 0, 0)], &[1])
            .err()
            .expect("internally rewritten opcode cannot be supplied");
        assert!(error.to_string().contains("unsupported opcode"));
        let error = Plan::new(&inputs, &[None], &[instruction(0, 0, 0)], &[0])
            .err()
            .expect("outputs must be computed values");
        assert!(
            error
                .to_string()
                .contains("return a computed instruction result")
        );
    }
}
