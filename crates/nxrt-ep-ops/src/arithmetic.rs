//! Portable scalar arithmetic and broadcast indexing shared by execution providers.

use nxrt_ep_api::tensor::host::{
    checked_dense_byte_len, elem_offset, next_index, to_dense_i64, validate_host_output,
    write_dense_bytes,
};
use nxrt_ep_api::{EpError, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, IrError, broadcast_shapes, compute_contiguous_strides};

/// The arithmetic domain after widening a stored element, if needed.
pub trait ComputeDomain: Copy + Default {
    fn c_add(self, o: Self) -> Self;
    fn c_sub(self, o: Self) -> Self;
    fn c_mul(self, o: Self) -> Self;
    fn c_div(self, o: Self) -> Self;
    fn c_pow(self, o: Self) -> Self;
    fn c_div_usize(self, divisor: usize) -> Self;
    /// ONNX/numpy `Min`: NaN-propagating for floats, `Ord::min` for integers.
    fn c_min(self, o: Self) -> Self;
    /// ONNX/numpy `Max`: NaN-propagating for floats, `Ord::max` for integers.
    fn c_max(self, o: Self) -> Self;
}

macro_rules! impl_float_compute {
    ($($t:ty),*) => {$(
        impl ComputeDomain for $t {
            #[inline] fn c_add(self, o: Self) -> Self { self + o }
            #[inline] fn c_sub(self, o: Self) -> Self { self - o }
            #[inline] fn c_mul(self, o: Self) -> Self { self * o }
            #[inline] fn c_div(self, o: Self) -> Self { self / o }
            #[inline] fn c_pow(self, o: Self) -> Self { self.powf(o) }
            #[inline] fn c_div_usize(self, divisor: usize) -> Self { self / divisor as $t }
            // Rust min/max suppress NaNs; ONNX propagates them.
            #[inline] fn c_min(self, o: Self) -> Self {
                if self.is_nan() || o.is_nan() { <$t>::NAN } else { self.min(o) }
            }
            #[inline] fn c_max(self, o: Self) -> Self {
                if self.is_nan() || o.is_nan() { <$t>::NAN } else { self.max(o) }
            }
        }
    )*};
}
impl_float_compute!(f32, f64);

macro_rules! impl_int_compute {
    ($($t:ty),*) => {$(
        impl ComputeDomain for $t {
            #[inline] fn c_add(self, o: Self) -> Self { self.wrapping_add(o) }
            #[inline] fn c_sub(self, o: Self) -> Self { self.wrapping_sub(o) }
            #[inline] fn c_mul(self, o: Self) -> Self { self.wrapping_mul(o) }
            // Divide by zero is undefined in ONNX. Return zero rather than
            // panicking; wrapping_div also handles INT_MIN / -1.
            #[inline] fn c_div(self, o: Self) -> Self {
                if o == 0 { 0 } else { self.wrapping_div(o) }
            }
            #[inline] fn c_pow(self, o: Self) -> Self { (self as f64).powf(o as f64) as $t }
            #[inline] fn c_div_usize(self, divisor: usize) -> Self {
                ((self as i128) / divisor as i128) as $t
            }
            #[inline] fn c_min(self, o: Self) -> Self { core::cmp::min(self, o) }
            #[inline] fn c_max(self, o: Self) -> Self { core::cmp::max(self, o) }
        }
    )*};
}
impl_int_compute!(i8, i16, i32, i64, u8, u16, u32, u64);

/// Effective row-major strides into a dense operand when it is broadcast to
/// an admitted output shape. Missing and expanded axes have stride zero.
pub fn broadcast_effective_strides(src_shape: &[usize], out_shape: &[usize]) -> Result<Vec<i64>> {
    let out_rank = out_shape.len();
    let src_strides = compute_contiguous_strides(src_shape)?;
    let mut eff = vec![0; out_rank];
    for (axis, step) in eff.iter_mut().enumerate() {
        let src_axis = axis as isize - (out_rank as isize - src_shape.len() as isize);
        if src_axis < 0 {
            continue;
        }
        let src_axis = src_axis as usize;
        let src_dim = src_shape[src_axis];
        if src_dim == out_shape[axis] {
            *step = src_strides[src_axis];
        } else if src_dim != 1 {
            return Err(EpError::Ir(IrError::BroadcastIncompatible {
                a: src_shape.to_vec(),
                b: out_shape.to_vec(),
            }));
        }
    }
    Ok(eff)
}

/// Signed, fixed-width arithmetic with two broadcastable operands.
#[derive(Clone, Copy)]
pub enum Int64Binary {
    Add,
    Sub,
    Mul,
    Min,
    Max,
    Div,
}

impl Int64Binary {
    fn name(self) -> &'static str {
        match self {
            Self::Add => "Add",
            Self::Sub => "Sub",
            Self::Mul => "Mul",
            Self::Min => "Min",
            Self::Max => "Max",
            Self::Div => "Div",
        }
    }

    fn apply(self, left: i64, right: i64) -> i64 {
        match self {
            Self::Add => left.c_add(right),
            Self::Sub => left.c_sub(right),
            Self::Mul => left.c_mul(right),
            Self::Min => left.c_min(right),
            Self::Max => left.c_max(right),
            Self::Div => left.c_div(right),
        }
    }

    /// Evaluate a Host pair into an existing output. Inputs are snapshotted
    /// before writes so shifted aliasing and strided views are supported.
    pub fn execute_host(
        self,
        left: &TensorView<'_>,
        right: &TensorView<'_>,
        output: &mut TensorMut<'_>,
    ) -> Result<()> {
        let op = self.name();
        let shape = broadcast_shapes(left.shape, right.shape).map_err(|error| {
            EpError::KernelFailed(format!(
                "{op}: {error}; bind broadcast-compatible INT64 operand shapes"
            ))
        })?;
        if left.is_absent()
            || right.is_absent()
            || output.is_absent()
            || left.dtype != DataType::Int64
            || right.dtype != DataType::Int64
            || output.dtype != DataType::Int64
            || output.shape != shape
        {
            return Err(EpError::KernelFailed(format!(
                "{op}: expected INT64 operands and INT64 output shape {shape:?}, got {:?} {:?}, {:?} {:?} and {:?} {:?}; bind all operands and the exact broadcast result",
                left.dtype, left.shape, right.dtype, right.shape, output.dtype, output.shape
            )));
        }
        validate_host_output(op, output)?;
        let (_, bytes) = checked_dense_byte_len(&shape, size_of::<i64>())?;
        if bytes == 0 {
            return Ok(());
        }

        let left_steps = broadcast_effective_strides(left.shape, &shape)?;
        let right_steps = broadcast_effective_strides(right.shape, &shape)?;
        let read = |operand, view: &TensorView<'_>| {
            to_dense_i64(view).map_err(|source| EpError::Backend {
                operation: op,
                source: Box::new(EpError::Backend {
                    operation: operand,
                    source: Box::new(source),
                }),
            })
        };
        let left = read("read INT64 left operand", left)?;
        let right = read("read INT64 right operand", right)?;
        let mut result = Vec::new();
        result.try_reserve_exact(bytes).map_err(|error| {
            EpError::KernelFailed(format!(
                "{op}: cannot stage {bytes} Host bytes for INT64 output shape {shape:?}: {error}; reduce the output shape"
            ))
        })?;
        let mut index = vec![0; shape.len()];
        loop {
            let a = left[elem_offset(&left_steps, &index) as usize];
            let b = right[elem_offset(&right_steps, &index) as usize];
            result.extend_from_slice(&self.apply(a, b).to_ne_bytes());
            if !next_index(&shape, &mut index) {
                break;
            }
        }
        write_dense_bytes(output, &result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

    #[test]
    fn int64_broadcast_division_preserves_wrapping_and_shifted_aliases() {
        let mut storage = [i64::MIN, 19, 101, 102, 103, 104];
        let ptr = storage.as_mut_ptr();
        let divisors = [-1_i64, 0];
        let left = TensorView::new(
            DevicePtr(ptr.cast()),
            DataType::Int64,
            &[2, 1],
            &[1, 1],
            DeviceId::cpu(),
        );
        let right = TensorView::new(
            DevicePtr(divisors.as_ptr().cast()),
            DataType::Int64,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        let mut out = TensorMut::new(
            DevicePtrMut(ptr.cast()),
            DataType::Int64,
            &[2, 2],
            &[2, 1],
            DeviceId::cpu(),
        )
        .with_byte_offset(size_of::<i64>());
        Int64Binary::Div
            .execute_host(&left, &right, &mut out)
            .unwrap();
        assert_eq!(storage, [i64::MIN, i64::MIN, 0, -19, 0, 104]);
    }

    #[test]
    fn int64_broadcast_checks_the_result_shape_before_writing_strided_output() {
        let values = [i64::MAX, -8, 9];
        let one = 1_i64;
        let left = TensorView::new(
            DevicePtr(values.as_ptr().cast()),
            DataType::Int64,
            &[3],
            &[-1],
            DeviceId::cpu(),
        )
        .with_byte_offset(2 * size_of::<i64>());
        let right = TensorView::new(
            DevicePtr((&raw const one).cast()),
            DataType::Int64,
            &[],
            &[],
            DeviceId::cpu(),
        );
        let mut storage = [-99_i64; 7];
        let mut bad = TensorMut::new(
            DevicePtrMut(storage.as_mut_ptr().cast()),
            DataType::Int64,
            &[4],
            &[2],
            DeviceId::cpu(),
        );
        let error = Int64Binary::Add
            .execute_host(&left, &right, &mut bad)
            .unwrap_err();
        assert!(error.to_string().contains("output shape [3]"));
        assert_eq!(storage, [-99; 7]);

        let output = |ptr: *mut i64| {
            TensorMut::new(
                DevicePtrMut(ptr.cast()),
                DataType::Int64,
                &[3],
                &[2],
                DeviceId::cpu(),
            )
        };
        let mut device_right = right;
        device_right.device = DeviceId::cuda(0);
        let error = Int64Binary::Add
            .execute_host(&left, &device_right, &mut output(storage.as_mut_ptr()))
            .unwrap_err()
            .to_string();
        assert!(error.contains("operation Add"), "{error}");
        assert!(error.contains("read INT64 right operand"), "{error}");
        assert!(error.contains("Host-accessible"), "{error}");
        assert_eq!(storage, [-99; 7]);

        let wrong_extent = [1_i64, 2];
        let incompatible = TensorView::new(
            DevicePtr(wrong_extent.as_ptr().cast()),
            DataType::Int64,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        let error = Int64Binary::Add
            .execute_host(&left, &incompatible, &mut output(storage.as_mut_ptr()))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Add:") && error.contains("bind broadcast-compatible"),
            "{error}"
        );
        assert_eq!(storage, [-99; 7]);

        let mut out = output(storage.as_mut_ptr());
        Int64Binary::Add
            .execute_host(&left, &right, &mut out)
            .unwrap();
        assert_eq!(storage, [10, -99, -7, -99, i64::MIN, -99, -99]);
    }
}
