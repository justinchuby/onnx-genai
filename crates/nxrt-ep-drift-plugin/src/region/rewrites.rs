//! Match backend region instructions whose existing SSA operands permit a fused lowering.
use super::{
    ADD_CODE, COMPARE_SELECT_CODE, DriftNode, FP32_REGION_INPUT, MATMUL, MEAN, RMS, RegionInput,
    RegionNode, SMALL_ATTENTION, SOFTMAX,
};

const MUL: u32 = 1;
const DIV: u32 = 2;
const POW: u32 = 3;
const SQRT: u32 = 8;

// The direct kernel keeps per-key scores in a fixed local array and
// recomputes them for each output channel slice.
const MAX_ATTENTION_KEYS: i32 = 16;
const MAX_ATTENTION_QUERIES: i32 = 4;
const MAX_ATTENTION_WIDTH: i32 = 128;

/// Rewrite validated region instructions in SSA order, retaining each slot so
/// any original result can still be emitted if another instruction uses it.
pub(super) fn rewrite(
    inputs: &[RegionInput],
    scalar_constants: &[Option<f32>],
    program: &mut [RegionNode],
    outputs: &[u32],
) {
    let mut uses = vec![0; inputs.len() + program.len()];
    for instruction in program.iter() {
        // Keep right-slot counts conservative even for instructions that do
        // not read a right operand.
        for id in [instruction.node.left, instruction.node.right] {
            if let Some(count) = uses.get_mut(id as usize) {
                *count += 1;
            }
        }
        if instruction.node.op == COMPARE_SELECT_CODE {
            for id in &instruction.geometry[..2] {
                uses[*id as usize] += 1;
            }
        }
    }
    for &id in outputs {
        uses[id as usize] += 1;
    }

    for index in 0..program.len() {
        let (prefix, remaining) = program.split_at_mut(index);
        let values = Values {
            inputs,
            scalar_constants,
            prefix,
        };
        let instruction = &mut remaining[0];
        if let Some((source, epsilon)) = values.rms(instruction, &uses) {
            instruction.node = DriftNode {
                op: RMS,
                left: source,
                right: 0,
            };
            instruction.geometry[0] = i32::from_ne_bytes(epsilon.to_ne_bytes());
        }
    }

    for index in 0..program.len() {
        let (prefix, remaining) = program.split_at_mut(index);
        let values = Values {
            inputs,
            scalar_constants,
            prefix,
        };
        let instruction = &mut remaining[0];
        if let Some((query, key, mask)) = values.small_attention(instruction) {
            instruction.node.op = SMALL_ATTENTION;
            instruction.node.left = query;
            instruction.geometry[..2].copy_from_slice(&[key, mask]);
        }
    }
}

struct Values<'a> {
    inputs: &'a [RegionInput],
    scalar_constants: &'a [Option<f32>],
    prefix: &'a [RegionNode],
}

impl Values<'_> {
    fn computed(&self, id: u32) -> Option<&RegionNode> {
        let index = (id as usize).checked_sub(self.inputs.len())?;
        self.prefix.get(index)
    }

    fn producer(&self, id: u32, op: u32) -> Option<&RegionNode> {
        self.computed(id)
            .filter(|instruction| instruction.node.op == op)
    }

    fn binary_producer(&self, node: &DriftNode, op: u32) -> Option<(u32, u32, &RegionNode)> {
        self.producer(node.left, op)
            .map(|producer| (node.left, node.right, producer))
            .or_else(|| {
                self.producer(node.right, op)
                    .map(|producer| (node.right, node.left, producer))
            })
    }

    fn shape(&self, id: u32) -> [i32; 4] {
        let index = id as usize;
        match self.inputs.get(index) {
            Some(input) => input.shape,
            None => self.prefix[index - self.inputs.len()].output,
        }
    }

    fn scalar(&self, id: u32) -> Option<f32> {
        let index = id as usize;
        let input = self.inputs.get(index)?;
        if input.shape == [1; 4] && input.storage == FP32_REGION_INPUT {
            self.scalar_constants[index]
        } else {
            None
        }
    }

    fn rms(&self, instruction: &RegionNode, uses: &[usize]) -> Option<(u32, f32)> {
        if instruction.node.op != MUL {
            return None;
        }
        // An exposed reciprocal must come from the same arithmetic as Y.
        // The old matcher prefers the right operand when both are divides.
        let (reciprocal, source, divide) = self
            .producer(instruction.node.right, DIV)
            .map(|divide| (instruction.node.right, instruction.node.left, divide))
            .or_else(|| {
                self.producer(instruction.node.left, DIV)
                    .map(|divide| (instruction.node.left, instruction.node.right, divide))
            })?;
        if uses[reciprocal as usize] != 1 || self.scalar(divide.node.left) != Some(1.0) {
            return None;
        }
        let sqrt = self.producer(divide.node.right, SQRT)?;
        let add = self.producer(sqrt.node.left, ADD_CODE)?;
        let (_, epsilon_id, mean) = self.binary_producer(&add.node, MEAN)?;
        let epsilon = self.scalar(epsilon_id)?;
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return None;
        }
        let square = self.computed(mean.node.left)?;
        let square_matches = square.node.left == source
            && match square.node.op {
                MUL => square.node.right == source,
                POW => self.scalar(square.node.right) == Some(2.0),
                _ => false,
            };
        let source_shape = self.shape(source);
        let reduced = [source_shape[0], source_shape[1], source_shape[2], 1];
        (square_matches
            && square.output == source_shape
            && mean.output == reduced
            && add.output == reduced
            && sqrt.output == reduced
            && divide.output == reduced
            && instruction.output == source_shape)
            .then_some((source, epsilon))
    }

    fn small_attention(&self, instruction: &RegionNode) -> Option<(u32, i32, i32)> {
        if instruction.node.op != MATMUL {
            return None;
        }
        let softmax = self.producer(instruction.node.left, SOFTMAX)?;
        let add = self.producer(softmax.node.left, ADD_CODE)?;
        let (_, mask_id, scores) = self.binary_producer(&add.node, MATMUL)?;
        let [batch, key_batch, rows, width, keys, ..] = scores.geometry;
        let [
            result_batch,
            value_batch,
            result_rows,
            result_keys,
            value_width,
            ..,
        ] = instruction.geometry;
        if !(1..=MAX_ATTENTION_KEYS).contains(&keys)
            || !(1..=MAX_ATTENTION_QUERIES).contains(&rows)
            || !(1..=MAX_ATTENTION_WIDTH).contains(&width)
            || value_width > MAX_ATTENTION_WIDTH
        {
            return None;
        }

        let q = self.shape(scores.node.left);
        let k = self.shape(scores.node.right);
        let v = self.shape(instruction.node.right);
        let mask = self.shape(mask_id);
        let attention = [1, batch, rows, keys];
        if scores.output != attention
            || add.output != attention
            || softmax.output != attention
            || q != [1, batch, rows, width]
            || k != [1, key_batch, width, keys]
            || v != [1, value_batch, keys, value_width]
            || instruction.output != [1, batch, rows, value_width]
            || (k[1] != 1 && k[1] != batch)
            || (v[1] != 1 && v[1] != batch)
            || mask[0] != 1
            || (mask[1] != 1 && mask[1] != batch)
            || (mask[2] != 1 && mask[2] != rows)
            || (mask[3] != 1 && mask[3] != keys)
            || [result_batch, result_rows, result_keys] != [batch, rows, keys]
        {
            return None;
        }
        Some((
            scores.node.left,
            i32::try_from(scores.node.right).ok()?,
            i32::try_from(mask_id).ok()?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(op: u32, left: u32, right: u32, output: [i32; 4]) -> RegionNode {
        RegionNode {
            node: DriftNode { op, left, right },
            output,
            geometry: [0; 8],
        }
    }

    fn rms_program() -> ([RegionInput; 4], [Option<f32>; 4], [RegionNode; 6]) {
        let source = [1, 1, 2, 4];
        let reduced = [1, 1, 2, 1];
        (
            [
                RegionInput::float(source),
                RegionInput::float([1; 4]),
                RegionInput::float([1; 4]),
                RegionInput::float([1; 4]),
            ],
            [None, Some(1.0), Some(1e-5), Some(2.0)],
            [
                node(POW, 0, 3, source),
                node(MEAN, 4, 0, reduced),
                node(ADD_CODE, 2, 5, reduced),
                node(SQRT, 6, 0, reduced),
                node(DIV, 1, 7, reduced),
                node(MUL, 0, 8, source),
            ],
        )
    }

    #[test]
    fn fuses_private_rms_and_preserves_epsilon_bits() {
        let (inputs, constants, mut program) = rms_program();
        rewrite(&inputs, &constants, &mut program, &[9]);
        assert_eq!(program[5].node.op, RMS);
        assert_eq!(program[5].node.left, 0);
        assert_eq!(
            program[5].geometry[0].to_ne_bytes(),
            constants[2].unwrap().to_ne_bytes()
        );
    }

    #[test]
    fn keeps_rms_unfused_when_the_reciprocal_is_exposed() {
        let (inputs, constants, mut program) = rms_program();
        rewrite(&inputs, &constants, &mut program, &[8, 9]);
        assert_eq!(program[5].node.op, MUL);

        let mut program = Vec::from(program);
        let mut select = node(COMPARE_SELECT_CODE, 0, 2, [1, 1, 2, 4]);
        select.geometry[..2].copy_from_slice(&[8, 0]);
        program.push(select);
        rewrite(&inputs, &constants, &mut program, &[9, 10]);
        assert_eq!(program[5].node.op, MUL);
    }

    fn attention_program(keys: i32) -> ([RegionInput; 4], [RegionNode; 4]) {
        let attention = [1, 2, 3, keys];
        let inputs = [
            RegionInput::float([1, 2, 3, 4]),
            RegionInput::float([1, 1, 4, keys]),
            RegionInput::float([1, 1, keys, 7]),
            RegionInput::float([1, 2, 1, keys]),
        ];
        let mut scores = node(MATMUL, 0, 1, attention);
        scores.geometry[..5].copy_from_slice(&[2, 1, 3, 4, keys]);
        let mut output = node(MATMUL, 6, 2, [1, 2, 3, 7]);
        output.geometry[..5].copy_from_slice(&[2, 1, 3, keys, 7]);
        (
            inputs,
            [
                scores,
                node(ADD_CODE, 3, 4, attention),
                node(SOFTMAX, 5, 0, attention),
                output,
            ],
        )
    }

    #[test]
    fn fuses_small_attention_without_overwriting_exposed_scores() {
        let (inputs, mut program) = attention_program(MAX_ATTENTION_KEYS);
        rewrite(&inputs, &[None; 4], &mut program, &[4, 7]);
        assert_eq!(program[0].node.op, MATMUL);
        assert_eq!(program[3].node.op, SMALL_ATTENTION);
        assert_eq!(program[3].node.left, 0);
        assert_eq!(program[3].node.right, 2);
        assert_eq!(&program[3].geometry[..2], &[1, 3]);

        let (inputs, mut program) = attention_program(MAX_ATTENTION_KEYS + 1);
        rewrite(&inputs, &[None; 4], &mut program, &[7]);
        assert_eq!(program[3].node.op, MATMUL);
    }
}
