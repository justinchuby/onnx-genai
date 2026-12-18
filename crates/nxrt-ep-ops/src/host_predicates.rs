//! Portable Host predicates and selection over fixed-width broadcast views.

use nxrt_ep_api::tensor::host::{
    checked_dense_byte_len, elem_offset, elem_size, next_index, to_dense_bytes,
    validate_host_output, write_dense_bytes,
};
use nxrt_ep_api::{EpError, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, broadcast_shapes};

use crate::arithmetic::broadcast_effective_strides;

/// Scalar boolean semantics shared with provider-specialized implementations.
#[derive(Clone, Copy)]
pub enum BoolBinOp {
    And,
    Or,
    Xor,
    Eq,
}

impl BoolBinOp {
    #[inline]
    pub fn apply(self, lhs: bool, rhs: bool) -> bool {
        match self {
            Self::And => lhs && rhs,
            Self::Or => lhs || rhs,
            Self::Xor => lhs ^ rhs,
            Self::Eq => lhs == rhs,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::And => "And",
            Self::Or => "Or",
            Self::Xor => "Xor",
            Self::Eq => "Equal",
        }
    }
}

/// Ordinary equality and ordered comparisons, including IEEE NaN behavior.
#[derive(Clone, Copy)]
pub enum CmpOp {
    Eq,
    Gt,
    Ge,
    Lt,
    Le,
}

impl CmpOp {
    #[inline]
    pub fn apply<T: PartialOrd>(self, lhs: T, rhs: T) -> bool {
        match self {
            Self::Eq => lhs == rhs,
            Self::Gt => lhs > rhs,
            Self::Ge => lhs >= rhs,
            Self::Lt => lhs < rhs,
            Self::Le => lhs <= rhs,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Eq => "Equal",
            Self::Gt => "Greater",
            Self::Ge => "GreaterOrEqual",
            Self::Lt => "Less",
            Self::Le => "LessOrEqual",
        }
    }
}

/// Portable comparison and selection over Host metadata tensors.
#[derive(Clone, Copy)]
pub enum HostPredicate {
    Compare(CmpOp),
    Bool(BoolBinOp),
    Not,
    IsNan,
    IsInf { positive: bool, negative: bool },
    Where,
}

impl HostPredicate {
    fn name(self) -> &'static str {
        match self {
            Self::Compare(op) => op.name(),
            Self::Bool(op) => op.name(),
            Self::Not => "Not",
            Self::IsNan => "IsNaN",
            Self::IsInf { .. } => "IsInf",
            Self::Where => "Where",
        }
    }

    fn output_dtype(self, inputs: &[TensorView<'_>]) -> Option<DataType> {
        match (self, inputs) {
            (Self::Compare(_), [left, right])
                if left.dtype == right.dtype
                    && matches!(
                        left.dtype,
                        DataType::Float32 | DataType::Int32 | DataType::Int64
                    ) =>
            {
                Some(DataType::Bool)
            }
            (Self::Bool(_), [left, right])
                if left.dtype == DataType::Bool && right.dtype == DataType::Bool =>
            {
                Some(DataType::Bool)
            }
            (Self::Not, [input]) if input.dtype == DataType::Bool => Some(DataType::Bool),
            (Self::IsNan | Self::IsInf { .. }, [input]) if input.dtype == DataType::Float32 => {
                Some(DataType::Bool)
            }
            (Self::Where, [condition, yes, no])
                if condition.dtype == DataType::Bool && yes.dtype == no.dtype =>
            {
                Some(yes.dtype)
            }
            _ => None,
        }
    }

    /// Evaluate into a caller-provided Host output of the exact broadcast
    /// shape. Snapshots permit overlapping and strided views.
    pub fn execute(self, inputs: &[TensorView<'_>], output: &mut TensorMut<'_>) -> Result<()> {
        let op = self.name();
        let dtype = self.output_dtype(inputs).ok_or_else(|| {
            let types = inputs.iter().map(|input| input.dtype).collect::<Vec<_>>();
            EpError::KernelFailed(format!(
                "{op}: unsupported Host input types {types:?}; bind matching fixed-width operands and Bool predicates"
            ))
        })?;
        let shape = inputs
            .iter()
            .try_fold(Vec::new(), |shape, input| {
                broadcast_shapes(&shape, input.shape)
            })
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "{op}: {error}; bind broadcast-compatible Host operands"
                ))
            })?;
        if inputs.iter().any(TensorView::is_absent)
            || output.is_absent()
            || output.dtype != dtype
            || output.shape != shape
        {
            return Err(EpError::KernelFailed(format!(
                "{op}: expected all inputs and output {dtype:?} {shape:?}, got output {:?} {:?}; bind all operands and the exact broadcast result",
                output.dtype, output.shape
            )));
        }
        validate_host_output(op, output)?;
        let (_, bytes) = checked_dense_byte_len(&shape, elem_size(dtype)?)?;
        if bytes == 0 {
            return Ok(());
        }

        let operands = inputs
            .iter()
            .enumerate()
            .map(|(slot, input)| {
                let width = elem_size(input.dtype)?;
                let strides = broadcast_effective_strides(input.shape, &shape)?;
                let bytes = to_dense_bytes(input).map_err(|error| {
                    EpError::KernelFailed(format!("{op}: cannot read Host input {slot}: {error}"))
                })?;
                Ok((width, strides, bytes))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut result = Vec::new();
        result.try_reserve_exact(bytes).map_err(|error| {
            EpError::KernelFailed(format!(
                "{op}: cannot stage {bytes} Host bytes for output shape {shape:?}: {error}; reduce the output shape"
            ))
        })?;
        let mut index = vec![0; shape.len()];
        loop {
            let mut lanes = [&[][..]; 3];
            for (lane, (width, strides, bytes)) in lanes.iter_mut().zip(&operands) {
                let offset = elem_offset(strides, &index) as usize * *width;
                *lane = &bytes[offset..offset + *width];
            }
            if matches!(self, Self::Where) {
                result.extend_from_slice(if lanes[0][0] != 0 { lanes[1] } else { lanes[2] });
            } else {
                result.push(u8::from(self.predicate(inputs[0].dtype, lanes)));
            }
            if !next_index(&shape, &mut index) {
                break;
            }
        }
        write_dense_bytes(output, &result)
    }

    fn predicate(self, dtype: DataType, [left, right, _]: [&[u8]; 3]) -> bool {
        fn word<const N: usize>(bytes: &[u8]) -> [u8; N] {
            bytes
                .try_into()
                .expect("checked fixed-width broadcast lane")
        }
        match self {
            Self::Compare(cmp) => match dtype {
                DataType::Float32 => cmp.apply(
                    f32::from_ne_bytes(word(left)),
                    f32::from_ne_bytes(word(right)),
                ),
                DataType::Int32 => cmp.apply(
                    i32::from_ne_bytes(word(left)),
                    i32::from_ne_bytes(word(right)),
                ),
                DataType::Int64 => cmp.apply(
                    i64::from_ne_bytes(word(left)),
                    i64::from_ne_bytes(word(right)),
                ),
                _ => unreachable!("admitted comparison dtype"),
            },
            Self::Bool(op) => op.apply(left[0] != 0, right[0] != 0),
            Self::Not => left[0] == 0,
            Self::IsNan => f32::from_ne_bytes(word(left)).is_nan(),
            Self::IsInf { positive, negative } => {
                let value = f32::from_ne_bytes(word(left));
                (positive && value == f32::INFINITY) || (negative && value == f32::NEG_INFINITY)
            }
            Self::Where => unreachable!("selection writes the chosen lane"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

    #[test]
    fn host_where_snapshots_shifted_inputs_before_broadcasting() {
        let device = DeviceId::cpu();
        let mut bytes = [i64::MIN, i64::MAX, -99, -99, -99, -99];
        let ptr = bytes.as_mut_ptr();
        let condition = [0u8, 7];
        let fallback = [-1i64, 0];
        let inputs = [
            TensorView::new(
                DevicePtr(condition.as_ptr().cast()),
                DataType::Bool,
                &[2],
                &[1],
                device,
            ),
            TensorView::new(
                DevicePtr(ptr.cast()),
                DataType::Int64,
                &[2, 1],
                &[1, 1],
                device,
            ),
            TensorView::new(
                DevicePtr(fallback.as_ptr().cast()),
                DataType::Int64,
                &[1, 2],
                &[2, 1],
                device,
            ),
        ];
        let mut output = TensorMut::new(
            DevicePtrMut(ptr.cast()),
            DataType::Int64,
            &[2, 2],
            &[2, 1],
            device,
        )
        .with_byte_offset(size_of::<i64>());
        HostPredicate::Where.execute(&inputs, &mut output).unwrap();
        assert_eq!(bytes, [i64::MIN, -1, i64::MIN, -1, i64::MAX, -99]);
    }

    #[test]
    fn scalar_broadcast_produces_canonical_boolean_lanes() {
        let device = DeviceId::cpu();
        let logical = [7u8, 0, 255];
        let truth = 2u8;
        let floats = [0.0f32, f32::NAN, f32::NEG_INFINITY];
        let zero = 0.0f32;
        let mut bytes = [0xffu8; 3];
        let mut run = |operator: HostPredicate, inputs: [TensorView<'_>; 2]| {
            let mut output = TensorMut::new(
                DevicePtrMut(bytes.as_mut_ptr().cast()),
                DataType::Bool,
                &[3],
                &[1],
                device,
            );
            operator.execute(&inputs, &mut output).unwrap();
            bytes
        };
        assert_eq!(
            run(
                HostPredicate::Bool(BoolBinOp::Xor),
                [
                    TensorView::new(
                        DevicePtr(logical.as_ptr().cast()),
                        DataType::Bool,
                        &[3],
                        &[1],
                        device,
                    ),
                    TensorView::new(
                        DevicePtr((&raw const truth).cast()),
                        DataType::Bool,
                        &[],
                        &[],
                        device,
                    ),
                ],
            ),
            [0, 1, 0]
        );
        assert_eq!(
            run(
                HostPredicate::Compare(CmpOp::Lt),
                [
                    TensorView::new(
                        DevicePtr(floats.as_ptr().cast()),
                        DataType::Float32,
                        &[3],
                        &[1],
                        device,
                    ),
                    TensorView::new(
                        DevicePtr((&raw const zero).cast()),
                        DataType::Float32,
                        &[],
                        &[],
                        device,
                    ),
                ],
            ),
            [0, 0, 1]
        );
    }
}
