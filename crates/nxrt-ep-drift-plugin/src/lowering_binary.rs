//! Binary operation and broadcasting rules shared by Drift's Rust graph builders.

use super::{ADD_CODE, SUB_CODE, binary_shader::BinaryShader};

#[derive(Clone, Copy)]
#[repr(u32)]
pub(super) enum ElementwiseOperation {
    Add = 0,
    Mul = 1,
    Div = 2,
    Sub = 3,
}

pub(super) enum Operation {
    Elementwise(ElementwiseOperation),
    Shader(BinaryShader),
}

impl Operation {
    pub(super) fn from_opcode(opcode: u32) -> Result<Self, String> {
        use BinaryShader as S;
        use ElementwiseOperation as E;
        Ok(match opcode {
            ADD_CODE => Self::Elementwise(E::Add),
            1 => Self::Elementwise(E::Mul),
            2 => Self::Elementwise(E::Div),
            3 => Self::Shader(S::Pow),
            SUB_CODE => Self::Elementwise(E::Sub),
            40 => Self::Shader(S::Maximum),
            41 => Self::Shader(S::Minimum),
            46 => Self::Shader(S::LeakyRelu),
            47 => Self::Shader(S::Elu),
            48 => Self::Shader(S::Celu),
            49 => Self::Shader(S::ThresholdRelu),
            _ => {
                return Err(format!(
                    "unsupported FP32 binary opcode {opcode}; compile a supported operation or rebuild matching Drift libraries"
                ));
            }
        })
    }
}

type Shape = [i32; 4];

pub(super) fn broadcast_output(left: Shape, right: Shape) -> Result<Shape, usize> {
    let mut output = [1; 4];
    for (axis, result) in output.iter_mut().enumerate() {
        let (a, b) = (left[axis], right[axis]);
        if a <= 0 || b <= 0 || (a != b && a != 1 && b != 1) {
            return Err(axis);
        }
        *result = a.max(b);
    }
    Ok(output)
}

pub(super) fn expand_left(left: Shape, right: Shape, output: Shape) -> Result<bool, String> {
    let actual = broadcast_output(left, right).map_err(|axis| {
        format!(
            "operands {left:?} and {right:?} cannot broadcast to {output:?} at axis {axis}; use positive, compatible dimensions"
        )
    })?;
    if actual != output {
        return Err(format!(
            "operands {left:?} and {right:?} cannot broadcast to {output:?}; use their exact broadcast shape {actual:?}"
        ));
    }
    Ok(left != output)
}

#[cfg(test)]
mod tests {
    use std::ffi::c_char;

    use super::*;

    #[test]
    fn checks_broadcast_geometry() {
        let left = [1, 1, 2, 1];
        let right = [1, 1, 1, 3];
        let output = [1, 1, 2, 3];
        assert_eq!(expand_left(left, right, output), Ok(true));
        assert_eq!(expand_left(output, right, output), Ok(false));
        assert!(
            expand_left([1, 1, 2, 2], right, output)
                .unwrap_err()
                .contains("axis 3")
        );
        assert!(
            expand_left(left, right, [1, 1, 2, 4])
                .unwrap_err()
                .contains("exact broadcast shape")
        );
    }

    #[test]
    fn native_diagnostic_is_bounded_by_its_buffer() {
        assert_eq!(super::super::native_detail(&[b'X' as c_char; 4]), "XXXX");
        assert!(super::super::native_detail(&[]).contains("no diagnostic"));
    }
}
