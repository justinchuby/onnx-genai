use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::Arc,
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, matmul::Geometry};

use super::{Backend, DeviceGraph, affine_quantization::code_lanes, checked_dims, diagnostic};

pub(super) type Compile =
    unsafe extern "C" fn(*const i32, *const i32, *mut c_char, usize) -> *mut c_void;

#[derive(Clone, Copy)]
#[repr(i32)]
enum ZeroMode {
    Scalar = 0,
    SharedVector = 1,
    BatchedVector = 2,
}

pub(super) struct MatMulInteger<'a> {
    shapes: &'a [Vec<usize>],
    geometry: Geometry<'a>,
    zero: [bool; 2],
    dimensions: [i32; 8],
}

impl<'a> MatMulInteger<'a> {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &'a [Vec<usize>]) -> Option<Self> {
        if node.op_type != "MatMulInteger"
            || !node.is_default_domain()
            || opset < 10
            || !node.attributes.is_empty()
            || !matches!(node.outputs.as_slice(), [Some(_)])
        {
            return None;
        }
        let [Some(_), Some(_), optional @ ..] = node.inputs.as_slice() else {
            return None;
        };
        let [left, right, ..] = shapes else {
            return None;
        };
        if optional.len() > 2 {
            return None;
        }
        let zero = [
            optional.first().is_some_and(Option::is_some),
            optional.get(1).is_some_and(Option::is_some),
        ];
        let geometry = Geometry::new(left, right).ok()?;
        checked_dims(left)?;
        checked_dims(right)?;
        checked_dims(&geometry.output_shape())?;
        let output_batches = geometry.batch.iter().product::<usize>();
        checked_dims(&[output_batches, 2])?;
        let left_mode = zero_mode(
            zero[0],
            shapes.get(2),
            geometry.left_batch,
            geometry.rows,
            true,
        )?;
        let right_mode = zero_mode(
            zero[1],
            shapes.get(3),
            geometry.right_batch,
            geometry.columns,
            false,
        )?;
        let dimensions = [
            geometry.left_batch.iter().product::<usize>() as i32,
            geometry.right_batch.iter().product::<usize>() as i32,
            output_batches as i32,
            geometry.rows as i32,
            geometry.inner as i32,
            geometry.columns as i32,
            left_mode as i32,
            right_mode as i32,
        ];
        Some(Self {
            shapes,
            geometry,
            zero,
            dimensions,
        })
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        let [left, right, ..] = dtypes else {
            return false;
        };
        matches!(left, DataType::Int8 | DataType::Uint8)
            && matches!(right, DataType::Int8 | DataType::Uint8)
            && (!self.zero[0] || dtypes.get(2) == Some(left))
            && (!self.zero[1] || dtypes.get(3) == Some(right))
    }

    pub(super) fn compile(self, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        let mut batches = Vec::with_capacity(self.dimensions[2] as usize * 2);
        let mut coordinates = vec![0; self.geometry.batch.len()];
        for _ in 0..self.dimensions[2] {
            batches.push(batch_index(self.geometry.left_batch, &coordinates));
            batches.push(batch_index(self.geometry.right_batch, &coordinates));
            for (coordinate, extent) in coordinates.iter_mut().zip(&self.geometry.batch).rev() {
                *coordinate += 1;
                if *coordinate < *extent {
                    break;
                }
                *coordinate = 0;
            }
        }
        let mut error = [0; 1024];
        // SAFETY: dimensions has eight entries and batches has two entries per output batch.
        let handle = unsafe {
            (backend.compile_matmul_integer)(
                self.dimensions.as_ptr(),
                batches.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        Ok(Box::new(IntegerKernel {
            graph: DeviceGraph {
                handle: NonNull::new(handle)
                    .ok_or_else(|| diagnostic("compile MatMulInteger", &error))?,
                backend,
            },
            batches,
            shapes: self.shapes.to_vec(),
            output: self.geometry.output_shape(),
            zero: self.zero,
        }))
    }
}

fn batch_index(prefix: &[usize], coordinates: &[usize]) -> i32 {
    let offset = coordinates.len() - prefix.len();
    prefix
        .iter()
        .zip(&coordinates[offset..])
        .fold(0, |index, (&extent, &coordinate)| {
            index * extent + if extent == 1 { 0 } else { coordinate }
        }) as i32
}

fn zero_mode(
    present: bool,
    shape: Option<&Vec<usize>>,
    batch: &[usize],
    extent: usize,
    left: bool,
) -> Option<ZeroMode> {
    if !present {
        return Some(ZeroMode::Scalar);
    }
    let shape = shape?.as_slice();
    checked_dims(shape)?;
    if shape.iter().all(|&dim| dim == 1) {
        return Some(ZeroMode::Scalar);
    }
    if shape == [extent] {
        return Some(ZeroMode::SharedVector);
    }
    let [prefix @ .., rows, columns] = shape else {
        return None;
    };
    if (*rows, *columns) != (if left { (extent, 1) } else { (1, extent) }) {
        return None;
    }
    if prefix == batch {
        Some(ZeroMode::BatchedVector)
    } else if prefix.len() <= batch.len() && prefix.iter().all(|&dim| dim == 1) {
        Some(ZeroMode::SharedVector)
    } else {
        None
    }
}

struct IntegerKernel {
    graph: DeviceGraph,
    batches: Vec<i32>,
    shapes: Vec<Vec<usize>>,
    output: Vec<usize>,
    zero: [bool; 2],
}

impl Kernel for IntegerKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
            "ML Drift MatMulInteger requires dense host INT8 or UINT8 operands, matching optional zero points and an INT32 output".into()
        )
        };
        let ([left, right, ..], [output]) = (inputs, outputs) else {
            return Err(invalid());
        };
        let read = |view: &TensorView, index: usize, dtype| {
            if view.shape != self.shapes.get(index)?.as_slice()
                || view.dtype != dtype
                || !view.is_contiguous()
                || !view.device.is_host_accessible()
                || view.is_absent()
                || !matches!(dtype, DataType::Int8 | DataType::Uint8)
            {
                return None;
            }
            code_lanes(view, view.shape.iter().product())
        };
        let left_codes = read(left, 0, left.dtype).ok_or_else(invalid)?;
        let right_codes = read(right, 1, right.dtype).ok_or_else(invalid)?;
        let read_zero = |index: usize, dtype| {
            if self.zero[index - 2] {
                read(inputs.get(index)?, index, dtype)
            } else if inputs.get(index).is_none_or(TensorView::is_absent) {
                Some(vec![0])
            } else {
                None
            }
        };
        let az = read_zero(2, left.dtype).ok_or_else(invalid)?;
        let bz = read_zero(3, right.dtype).ok_or_else(invalid)?;
        let destination = output.data_ptr_mut::<i32>();
        if output.shape != self.output
            || output.dtype != DataType::Int32
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
            || output.is_absent()
            || destination.is_null()
            || !destination.is_aligned()
        {
            return Err(invalid());
        }
        let sources = [
            left_codes.as_ptr().cast(),
            right_codes.as_ptr().cast(),
            az.as_ptr().cast(),
            bz.as_ptr().cast(),
            self.batches.as_ptr().cast(),
        ];
        let mut error = [0; 1024];
        // SAFETY: all six buffers are live and match the compiled dense INT32 wire ports.
        let status = unsafe {
            (self.graph.backend.run)(
                self.graph.handle.as_ptr(),
                sources.as_ptr(),
                [destination.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute MatMulInteger", &error));
        }
        Ok(())
    }
}
