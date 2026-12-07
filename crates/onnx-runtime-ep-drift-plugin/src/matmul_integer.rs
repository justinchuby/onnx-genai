use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, matmul::Geometry};

use super::{
    Backend, DeviceGraph,
    affine_quantization::{code_lanes, write_codes},
    checked_dims, diagnostic,
};

pub(super) type Compile =
    unsafe extern "C" fn(*const i32, *const i32, i32, i32, *mut c_char, usize) -> *mut c_void;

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
    requantize: bool,
    dimensions: [i32; 8],
}

impl<'a> MatMulInteger<'a> {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &'a [Vec<usize>]) -> Option<Self> {
        let requantize = match node.op_type.as_str() {
            "MatMulInteger" => false,
            "QLinearMatMul" => true,
            _ => return None,
        };
        if !node.is_default_domain()
            || opset < 10
            || !node.attributes.is_empty()
            || !matches!(node.outputs.as_slice(), [Some(_)])
        {
            return None;
        }
        let (left, right, zero, az, bz) = if requantize {
            let [left, a_scale, az, right, b_scale, bz, y_scale, yz] = shapes else {
                return None;
            };
            if node.inputs.len() != 8
                || node.inputs.iter().any(Option::is_none)
                || a_scale != az
                || b_scale != bz
                || y_scale != yz
                || y_scale.iter().any(|&extent| extent != 1)
            {
                return None;
            }
            (left, right, [true; 2], Some(az), Some(bz))
        } else {
            let [Some(_), Some(_), optional @ ..] = node.inputs.as_slice() else {
                return None;
            };
            let [left, right, ..] = shapes else {
                return None;
            };
            if optional.len() > 2 {
                return None;
            }
            (
                left,
                right,
                [
                    optional.first().is_some_and(Option::is_some),
                    optional.get(1).is_some_and(Option::is_some),
                ],
                shapes.get(2),
                shapes.get(3),
            )
        };
        let geometry = Geometry::new(left, right).ok()?;
        checked_dims(left)?;
        checked_dims(right)?;
        checked_dims(&geometry.output_shape())?;
        let output_batches = geometry.batch.iter().product::<usize>();
        checked_dims(&[output_batches, 2])?;
        let left_mode = zero_mode(zero[0], az, geometry.left_batch, geometry.rows, true)?;
        let right_mode = zero_mode(zero[1], bz, geometry.right_batch, geometry.columns, false)?;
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
            requantize,
            dimensions,
        })
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        if self.requantize {
            matches!(dtypes,
                [left, DataType::Float32, az, right, DataType::Float32, bz, DataType::Float32, output]
                if code_dtype(*left) && code_dtype(*right) && code_dtype(*output)
                    && left == az && right == bz)
        } else {
            let [left, right, ..] = dtypes else {
                return false;
            };
            code_dtype(*left)
                && code_dtype(*right)
                && (!self.zero[0] || dtypes.get(2) == Some(left))
                && (!self.zero[1] || dtypes.get(3) == Some(right))
        }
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
        let graph = if self.requantize {
            None
        } else {
            Some(compile_graph(
                &backend,
                &self.dimensions,
                &batches,
                (0, 0),
                "MatMulInteger",
            )?)
        };
        Ok(Box::new(IntegerKernel {
            graph: Mutex::new(graph),
            backend,
            batches,
            shapes: self.shapes.to_vec(),
            output: self.geometry.output_shape(),
            zero: self.zero,
            dimensions: self.dimensions,
            requantize: self.requantize,
        }))
    }
}

fn compile_graph(
    backend: &Arc<Backend>,
    dimensions: &[i32; 8],
    batches: &[i32],
    bounds: (i32, i32),
    name: &str,
) -> Result<DeviceGraph> {
    let mut error = [0; 1024];
    // SAFETY: dimensions has eight entries and batches has two entries per output batch.
    let handle = unsafe {
        (backend.compile_matmul_integer)(
            dimensions.as_ptr(),
            batches.as_ptr(),
            bounds.0,
            bounds.1,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    Ok(DeviceGraph {
        handle: NonNull::new(handle).ok_or_else(|| diagnostic(name, &error))?,
        backend: Arc::clone(backend),
    })
}

fn code_dtype(dtype: DataType) -> bool {
    matches!(dtype, DataType::Int8 | DataType::Uint8)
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
    graph: Mutex<Option<DeviceGraph>>,
    backend: Arc<Backend>,
    batches: Vec<i32>,
    shapes: Vec<Vec<usize>>,
    output: Vec<usize>,
    zero: [bool; 2],
    dimensions: [i32; 8],
    requantize: bool,
}

impl Kernel for IntegerKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let name = if self.requantize {
            "QLinearMatMul"
        } else {
            "MatMulInteger"
        };
        let invalid = || {
            EpError::KernelFailed(format!(
                "ML Drift {name} requires dense host integer operands and matching quantization parameters and output"
            ))
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        let (right_index, az_index, bz_index) = if self.requantize {
            (3, 2, 5)
        } else {
            (1, 2, 3)
        };
        let left = inputs.first().ok_or_else(invalid)?;
        let right = inputs.get(right_index).ok_or_else(invalid)?;
        let valid = |view: &TensorView, index| {
            self.shapes
                .get(index)
                .is_some_and(|shape| view.shape == shape)
                && view.is_contiguous()
                && view.device.is_host_accessible()
                && !view.is_absent()
        };
        let read = |index: usize, dtype| {
            let view = inputs.get(index)?;
            if !valid(view, index) || view.dtype != dtype || !code_dtype(dtype) {
                return None;
            }
            code_lanes(view, view.shape.iter().product())
        };
        let left_codes = read(0, left.dtype).ok_or_else(invalid)?;
        let right_codes = read(right_index, right.dtype).ok_or_else(invalid)?;
        let read_zero = |input: usize, side: usize, dtype| {
            if self.zero[side] {
                read(input, dtype)
            } else if inputs.get(input).is_none_or(TensorView::is_absent) {
                Some(vec![0])
            } else {
                None
            }
        };
        let az = read_zero(az_index, 0, left.dtype).ok_or_else(invalid)?;
        let bz = read_zero(bz_index, 1, right.dtype).ok_or_else(invalid)?;
        let mut sources = vec![
            left_codes.as_ptr().cast(),
            right_codes.as_ptr().cast(),
            az.as_ptr().cast(),
            bz.as_ptr().cast(),
            self.batches.as_ptr().cast(),
        ];
        let output_ptr = output.data_ptr_mut::<u8>();
        if output.shape != self.output
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
            || output.is_absent()
            || output_ptr.is_null()
        {
            return Err(invalid());
        }

        let output_zero;
        let mut output_codes = Vec::<i32>::new();
        let (destination, bounds) = if self.requantize {
            output_zero = read(7, output.dtype).ok_or_else(invalid)?;
            for index in [1, 4, 6] {
                let scale = inputs
                    .get(index)
                    .filter(|view| valid(view, index) && view.dtype == DataType::Float32)
                    .ok_or_else(invalid)?;
                let pointer = scale.data_ptr::<f32>();
                if pointer.is_null() || !pointer.is_aligned() {
                    return Err(invalid());
                }
                // SAFETY: the validated dense host scale has one FP32 value per element.
                let values =
                    unsafe { std::slice::from_raw_parts(pointer, scale.shape.iter().product()) };
                if values
                    .iter()
                    .any(|&value| !value.is_finite() || value <= 0.)
                {
                    return Err(EpError::KernelFailed(
                        "ML Drift QLinearMatMul scales must be finite and positive".into(),
                    ));
                }
                sources.push(pointer.cast());
            }
            sources.push(output_zero.as_ptr().cast());
            output_codes.resize(self.output.iter().product(), 0);
            let bounds = if output.dtype == DataType::Int8 {
                (-128, 127)
            } else {
                (0, 255)
            };
            (output_codes.as_mut_ptr().cast(), bounds)
        } else {
            if output.dtype != DataType::Int32 || !output_ptr.cast::<i32>().is_aligned() {
                return Err(invalid());
            }
            (output_ptr.cast(), (0, 0))
        };
        let mut compiled = self.graph.lock().map_err(|_| {
            EpError::KernelFailed(format!("ML Drift {name} compiled graph lock is poisoned"))
        })?;
        if compiled.is_none() {
            *compiled = Some(compile_graph(
                &self.backend,
                &self.dimensions,
                &self.batches,
                bounds,
                name,
            )?);
        }
        let graph = compiled.as_ref().ok_or_else(invalid)?;
        let mut error = [0; 1024];
        // SAFETY: all source and destination buffers are live and match the compiled wire ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                sources.as_ptr(),
                [destination].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic(name, &error));
        }
        if self.requantize {
            // SAFETY: the validated dense INT8/UINT8 output has one byte per integer code.
            unsafe { write_codes(output_ptr, output.dtype, &output_codes) };
        }
        Ok(())
    }
}
