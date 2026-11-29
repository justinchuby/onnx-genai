//! Validated quantization descriptors, read only after complete operation admission.
//! Sources stay on the serial refill boundary; parallel epilogues borrow slices.
use super::{QuantAxis, is_axis_shape, is_scalar_shape};
use crate::dtype::NumericElem;
use crate::strided::{HostStorageGeometry, validate_host_storage};
use onnx_runtime_ep_api::{EpError, Result, TensorView};
use onnx_runtime_ir::DataType;
use std::{marker::PhantomData, mem::MaybeUninit};

struct TypedSource<'a, T> {
    view: TensorView<'a>,
    geometry: HostStorageGeometry,
    contiguous: bool,
    element: PhantomData<T>,
}

impl<'a, T: NumericElem> TypedSource<'a, T> {
    fn new(name: &'static str, view: &TensorView<'a>) -> Result<Self> {
        let storage = validate_host_storage::<T>("QLinearMatMul", name, view)?;
        Ok(Self {
            view: *view,
            geometry: storage,
            contiguous: view.is_contiguous(),
            element: PhantomData,
        })
    }

    // Construction proves the complete typed Host span. The batch range is
    // checked once before refill, rather than in the K or output-element loop.
    fn get(&self, mut index: usize) -> T {
        debug_assert!(index < self.geometry.elements());
        let offset = if self.contiguous {
            index as isize
        } else {
            let mut offset = 0i128;
            for (&extent, &stride) in self.view.shape.iter().zip(self.view.strides).rev() {
                let coordinate = index % extent;
                index /= extent;
                offset += coordinate as i128 * i128::from(stride);
            }
            // Full-span validation proves every reachable typed offset fits isize.
            offset as isize
        };
        // SAFETY: the serial caller retains immutable live source backing;
        // validation proves dtype/span and this checked logical range. TensorView
        // permits unaligned base pointers, so no typed source reference is formed.
        unsafe { self.view.data_ptr::<T>().offset(offset).read_unaligned() }
    }
}

enum ScaleSource<'a> {
    F32(TypedSource<'a, f32>),
    F16(TypedSource<'a, half::f16>),
    BF16(TypedSource<'a, half::bf16>),
}
impl<'a> ScaleSource<'a> {
    fn new(name: &'static str, view: &TensorView<'a>) -> Result<Self> {
        Ok(match view.dtype {
            DataType::Float32 => Self::F32(TypedSource::new(name, view)?),
            DataType::Float16 => Self::F16(TypedSource::new(name, view)?),
            DataType::BFloat16 => Self::BF16(TypedSource::new(name, view)?),
            dtype => {
                return Err(EpError::KernelFailed(format!(
                    "QLinearMatMul: {name} requires Float32, Float16 or BFloat16, got {dtype:?}; bind a supported floating scale"
                )));
            }
        })
    }
    fn geometry(&self) -> HostStorageGeometry {
        match self {
            Self::F32(s) => s.geometry,
            Self::F16(s) => s.geometry,
            Self::BF16(s) => s.geometry,
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.geometry.elements(),
            Self::F16(s) => s.geometry.elements(),
            Self::BF16(s) => s.geometry.elements(),
        }
    }
    fn get(&self, index: usize) -> f32 {
        match self {
            Self::F32(s) => s.get(index),
            Self::F16(s) => s.get(index).to_f32(),
            Self::BF16(s) => s.get(index).to_f32(),
        }
    }
    fn validate_values(&self, name: &str) -> Result<()> {
        for index in 0..self.len() {
            let value = self.get(index);
            if value <= 0.0 || !value.is_finite() {
                return Err(EpError::KernelFailed(format!(
                    "QLinearMatMul: scales must be finite and positive; {name} logical element {index} is {value}; bind finite positive scale values"
                )));
            }
        }
        Ok(())
    }
}

enum ZeroSource<'a> {
    I8(TypedSource<'a, i8>),
    U8(TypedSource<'a, u8>),
}
impl<'a> ZeroSource<'a> {
    fn new(name: &'static str, view: &TensorView<'a>) -> Result<Self> {
        Ok(match view.dtype {
            DataType::Int8 => Self::I8(TypedSource::new(name, view)?),
            DataType::Uint8 => Self::U8(TypedSource::new(name, view)?),
            dtype => {
                return Err(EpError::KernelFailed(format!(
                    "QLinearMatMul: {name} requires Int8 or Uint8, got {dtype:?}; bind matching quantized zero-point storage"
                )));
            }
        })
    }
    fn geometry(&self) -> HostStorageGeometry {
        match self {
            Self::I8(s) => s.geometry,
            Self::U8(s) => s.geometry,
        }
    }
    fn get(&self, index: usize) -> i32 {
        match self {
            Self::I8(s) => i32::from(s.get(index)),
            Self::U8(s) => i32::from(s.get(index)),
        }
    }
}

enum ParameterLayout {
    Scalar,
    PerAxis(usize),
}

/// Only descriptor facts: construction performs no source payload reads.
pub(super) struct QuantSource<'a> {
    scales: ScaleSource<'a>,
    zero_points: ZeroSource<'a>,
    layout: ParameterLayout,
    axis: QuantAxis,
}
impl<'a> QuantSource<'a> {
    pub(super) fn new(
        scale: &TensorView<'a>,
        zero_point: &TensorView<'a>,
        operand_shape: &[usize],
        axis: QuantAxis,
    ) -> Result<Self> {
        let name = axis.input_name();
        let (scale_name, zero_name) = axis.parameter_names();
        if scale.shape != zero_point.shape {
            return Err(EpError::KernelFailed(format!(
                "QLinearMatMul: {name}_scale and {name}_zero_point shapes must match; bind the same parameter shape"
            )));
        }
        let layout = if is_scalar_shape(scale.shape) {
            ParameterLayout::Scalar
        } else if is_axis_shape(scale.shape, operand_shape, axis) {
            // Only non-scalar axes need a source batch width. Scalar refill
            // takes its width from the admitted target, so vector promotion
            // stays exclusively in Geometry rather than being guessed here.
            ParameterLayout::PerAxis(match axis {
                QuantAxis::Row => operand_shape[operand_shape.len() - 2],
                QuantAxis::Column => *operand_shape.last().unwrap(),
            })
        } else {
            return Err(EpError::KernelFailed(format!(
                "QLinearMatMul: invalid {name} scale/zero-point shape {:?} for operand {:?}; bind scalar or the supported quantization axis shape",
                scale.shape, operand_shape
            )));
        };
        Ok(Self {
            scales: ScaleSource::new(scale_name, scale)?,
            zero_points: ZeroSource::new(zero_name, zero_point)?,
            layout,
            axis,
        })
    }

    /// Validate every original scale, including values in empty/unused batches,
    /// before any direct output publication can occur.
    pub(super) fn validate_values(&self) -> Result<()> {
        self.scales.validate_values(self.axis.parameter_names().0)
    }

    pub(super) fn spans(&self) -> [HostStorageGeometry; 2] {
        [self.scales.geometry(), self.zero_points.geometry()]
    }

    pub(super) fn is_per_axis(&self) -> bool {
        matches!(self.layout, ParameterLayout::PerAxis(_))
    }

    #[cfg(feature = "mlas")]
    pub(super) fn scalar_zero_point(&self) -> i32 {
        debug_assert!(!self.is_per_axis());
        self.zero_points.get(0)
    }

    pub(super) fn scale_lanes(&self) -> usize {
        match self.layout {
            ParameterLayout::Scalar => 1,
            ParameterLayout::PerAxis(width) => width,
        }
    }

    /// Refill one bounded batch. The complete operation layout was admitted
    /// before this method. Short target/range refusal precedes all source reads.
    pub(super) fn fill_batch<'b>(
        &self,
        batch: usize,
        scales: &'b mut [MaybeUninit<f32>],
        zeros: &'b mut [MaybeUninit<i32>],
    ) -> Result<BatchQuantization<'b>> {
        let width = zeros.len();
        let valid = match self.layout {
            ParameterLayout::Scalar => width != 0 && [1, width].contains(&scales.len()),
            ParameterLayout::PerAxis(axis) => axis != 0 && width == axis && scales.len() == axis,
        };
        if !valid {
            return Err(EpError::KernelFailed(format!(
                "QLinearMatMul: {} batch has incompatible admitted scale/zero lanes ({}, {}); prepare matching row/column lanes with scalar splats or the complete per-axis extent",
                self.axis.input_name(),
                scales.len(),
                zeros.len()
            )));
        }
        let per_axis = self.is_per_axis();
        let base = match self.layout {
            ParameterLayout::Scalar => Some(0),
            ParameterLayout::PerAxis(axis) => batch.checked_mul(axis).filter(|&base| base.checked_add(axis).is_some_and(|end| end <= self.scales.len())),
        }.ok_or_else(|| EpError::KernelFailed(format!(
            "QLinearMatMul: {} source batch {batch} exceeds its validated parameter shape; bind matching operand batch metadata", self.axis.input_name()
        )))?;
        if per_axis {
            for (index, target) in scales.iter_mut().enumerate() {
                target.write(self.scales.get(base + index));
            }
            for (index, target) in zeros.iter_mut().enumerate() {
                target.write(self.zero_points.get(base + index));
            }
        } else {
            let scale = self.scales.get(0);
            let zero = self.zero_points.get(0);
            scales.fill(MaybeUninit::new(scale));
            zeros.fill(MaybeUninit::new(zero));
        }
        // SAFETY: all exact-prefix elements were initialized above. The short
        // shared borrows prohibit any refill while parallel consumers use them.
        Ok(BatchQuantization {
            scales: unsafe { std::slice::from_raw_parts(scales.as_ptr().cast(), scales.len()) },
            zero_points: unsafe { std::slice::from_raw_parts(zeros.as_ptr().cast(), zeros.len()) },
            per_axis,
        })
    }
}

/// Pure arithmetic consumes only this current-batch, immutable typed loan.
/// It contains no raw pointers, owner, allocation policy or source-batch index.
pub(super) struct BatchQuantization<'a> {
    pub(super) scales: &'a [f32],
    pub(super) zero_points: &'a [i32],
    pub(super) per_axis: bool,
}
impl BatchQuantization<'_> {
    pub(super) fn at(&self, axis_index: usize) -> (f32, i32) {
        let index = if self.per_axis { axis_index } else { 0 };
        (self.scales[index], self.zero_points[index])
    }
}

pub(super) struct OutputQuantization<'a> {
    scales: ScaleSource<'a>,
    zero_point: ZeroSource<'a>,
}
impl<'a> OutputQuantization<'a> {
    pub(super) fn new(scale: &TensorView<'a>, zero_point: &TensorView<'a>) -> Result<Self> {
        if scale.shape != zero_point.shape || !is_scalar_shape(scale.shape) {
            return Err(EpError::KernelFailed(
                "QLinearMatMul: y_scale and y_zero_point shapes must match and be scalar; bind scalar output quantization parameters".into()
            ));
        }
        Ok(Self {
            scales: ScaleSource::new("y_scale", scale)?,
            zero_point: ZeroSource::new("y_zero_point", zero_point)?,
        })
    }
    pub(super) fn spans(&self) -> [HostStorageGeometry; 2] {
        [self.scales.geometry(), self.zero_point.geometry()]
    }
    pub(super) fn read(&self) -> Result<(f32, i32)> {
        self.scales.validate_values("y_scale")?;
        Ok((self.scales.get(0), self.zero_point.get(0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::{Owned, Repacked};
    use onnx_runtime_ep_api::{DevicePtr, TensorView};
    use onnx_runtime_ir::DeviceId;

    fn signed_zeros(shape: &[usize], values: &[i8]) -> Owned {
        let mut data = Owned::u8(shape, &values.iter().map(|&x| x as u8).collect::<Vec<_>>());
        data.dtype = DataType::Int8;
        data
    }

    #[test]
    fn scalar_refill_uses_the_admitted_axis_including_promoted_vectors_and_zero_k() {
        let scale = Owned::f32(&[], &[0.25]);
        let zero = signed_zeros(&[], &[-3]);
        for (shape, width) in [(&[7][..], 1), (&[0][..], 1), (&[7, 5][..], 5)] {
            let source =
                QuantSource::new(&scale.view(), &zero.view(), shape, QuantAxis::Column).unwrap();
            source.validate_values().unwrap();
            assert!(!source.is_per_axis());
            let mut scales = vec![MaybeUninit::uninit(); width];
            let mut zeros = vec![MaybeUninit::uninit(); width];
            let batch = source.fill_batch(0, &mut scales, &mut zeros).unwrap();
            assert_eq!(batch.scales, vec![0.25; width]);
            assert_eq!(batch.zero_points, vec![-3; width]);
        }
    }

    #[test]
    fn all_scale_dtypes_refill_dirty_batches_from_reversed_offset_and_unaligned_sources() {
        let shape = [2, 3, 1];
        let operand = [2, 3, 7];
        let expected = [0.25f32, 1., 2., 4., 8., 16.];
        let zero = signed_zeros(&shape, &[-3, -2, -1, 0, 1, 2]);
        for make_scale in [
            Owned::f32 as fn(&[usize], &[f32]) -> Owned,
            Owned::f16,
            Owned::bf16,
        ] {
            let scale = make_scale(&shape, &expected);
            for mode in [0, 1, 2, 3, 4, 5] {
                let scale = Repacked::new(&scale, mode);
                let zero = Repacked::new(&zero, mode);
                let source =
                    QuantSource::new(&scale.view(), &zero.view(), &operand, QuantAxis::Row)
                        .unwrap();
                source.validate_values().unwrap();
                assert!(source.is_per_axis());
                let mut scales = [MaybeUninit::new(f32::NAN); 4];
                let mut zeros = [MaybeUninit::new(i32::MIN); 4];
                for batch_index in [1, 0, 1, 1, 0] {
                    let batch = source
                        .fill_batch(batch_index, &mut scales[..3], &mut zeros[..3])
                        .unwrap();
                    assert_eq!(
                        batch.scales,
                        &expected[batch_index * 3..batch_index * 3 + 3]
                    );
                    assert_eq!(
                        batch.zero_points,
                        &(0..3)
                            .map(|i| (batch_index * 3 + i) as i32 - 3)
                            .collect::<Vec<_>>()
                    );
                    // Initialized sentinels outside the exact lanes stay untouched.
                    assert!(unsafe { scales[3].assume_init() }.is_nan());
                    assert_eq!(unsafe { zeros[3].assume_init() }, i32::MIN);
                }
            }
        }
    }

    #[test]
    fn short_lanes_and_invalid_source_batch_refuse_before_payload_reads_or_writes() {
        let shape = [2, 3, 1];
        let scale = TensorView::new(
            DevicePtr(0x1000usize as *const _),
            DataType::Float32,
            &shape,
            &[3, 1, 1],
            DeviceId::cpu(),
        );
        let zero = TensorView::new(
            DevicePtr(0x2000usize as *const _),
            DataType::Int8,
            &shape,
            &[3, 1, 1],
            DeviceId::cpu(),
        );
        let source = QuantSource::new(&scale, &zero, &[2, 3, 7], QuantAxis::Row).unwrap();
        let mut scales = [MaybeUninit::new(7.25f32); 3];
        let mut zeros = [MaybeUninit::new(-17i32); 3];
        for (batch, scale_len) in [(0, 2), (2, 3), (usize::MAX, 3)] {
            let error = source
                .fill_batch(batch, &mut scales[..scale_len], &mut zeros)
                .err()
                .expect("short/range error before dereferencing the synthetic source")
                .to_string();
            assert!(
                error.contains("QLinearMatMul")
                    && error.contains("a ")
                    && (error.contains("lanes") || error.contains("source batch")),
                "{error}"
            );
            assert!(scales.iter().all(|s| unsafe { s.assume_init() } == 7.25));
            assert!(zeros.iter().all(|s| unsafe { s.assume_init() } == -17));
        }
    }

    #[test]
    fn unchanged_descriptors_read_new_parameter_values_at_the_same_addresses() {
        let shape = [3];
        let mut scales = [1f32, 2., 3.];
        let mut zeros = [0u8, 1, 2];
        let scale = TensorView::new(
            DevicePtr(scales.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let zero = TensorView::new(
            DevicePtr(zeros.as_ptr().cast()),
            DataType::Uint8,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let source = QuantSource::new(&scale, &zero, &[3, 7], QuantAxis::Row).unwrap();
        let mut scale_lane = [MaybeUninit::uninit(); 3];
        let mut zero_lane = [MaybeUninit::uninit(); 3];
        for values in [[1f32, 2., 3.], [0.5, 8., 16.], [4., 0.25, 2.]] {
            scales.copy_from_slice(&values);
            zeros.rotate_left(1);
            source.validate_values().unwrap();
            let batch = source
                .fill_batch(0, &mut scale_lane, &mut zero_lane)
                .unwrap();
            assert_eq!(batch.scales, values);
            assert_eq!(batch.zero_points, zeros.map(i32::from));
        }
        scales[2] = f32::INFINITY;
        std::hint::black_box(&scales);
        let error = source.validate_values().unwrap_err().to_string();
        assert!(
            error.contains("a_scale")
                && error.contains("element 2")
                && error.contains("finite and positive"),
            "{error}"
        );
    }
}
