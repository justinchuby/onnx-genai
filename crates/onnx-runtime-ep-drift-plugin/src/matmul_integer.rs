use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, matmul::Geometry};

use super::{
    Backend, DeviceGraph,
    affine_quantization::{code_lanes, requantize_source, write_codes},
    checked_dims, diagnostic,
    region::builder::Builder,
};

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
    let [
        left_batch,
        right_batch,
        output_batch,
        rows,
        inner,
        columns,
        az_mode,
        bz_mode,
    ] = *dimensions;
    if batches.len() != output_batch as usize * 2
        || batches
            .chunks_exact(2)
            .any(|pair| !(0..left_batch).contains(&pair[0]) || !(0..right_batch).contains(&pair[1]))
    {
        return Err(EpError::KernelFailed(format!(
            "ML Drift {name} batch map exceeds its operand"
        )));
    }
    let az_shape = [
        1,
        if az_mode == 2 { left_batch } else { 1 },
        1,
        if az_mode == 0 { 1 } else { rows },
    ];
    let bz_shape = [
        1,
        if bz_mode == 2 { right_batch } else { 1 },
        1,
        if bz_mode == 0 { 1 } else { columns },
    ];
    let mut builder = Builder::new(&backend.builder_api)?;
    let mut inputs = vec![
        (c"left", builder.word_input([1, left_batch, rows, inner])?),
        (
            c"right",
            builder.word_input([1, right_batch, inner, columns])?,
        ),
        (c"az", builder.word_input(az_shape)?),
        (c"bz", builder.word_input(bz_shape)?),
        (c"map", builder.word_input([1, 1, output_batch, 2])?),
    ];
    let mut source = START.to_owned();
    if bounds.0 < bounds.1 {
        let scalar = [1, 1, 1, 1];
        inputs.push((c"a_scale", builder.float_input(az_shape)?));
        inputs.push((c"b_scale", builder.float_input(bz_shape)?));
        inputs.push((c"ys", builder.float_input(scalar)?));
        inputs.push((c"yz", builder.word_input(scalar)?));
        source.push_str(SCALES);
        source.push_str(&requantize_source(bounds, "result[lane]"));
    } else {
        source.push_str(ACCUMULATE);
    }
    source.push_str(END);
    let result =
        builder.named_word_shader(&inputs, [1, output_batch, rows, columns], None, &source)?;
    let handle = builder.finish(&[result])?;
    Ok(DeviceGraph {
        handle,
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

const START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int batch = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || batch >= args.output.Height() ||
      s >= args.output.Slices()) return;
  args.map::type ids = args.map.Read(batch, 0, 0, 0);
  int az_row = row;
  int az_batch = ids.x;
  int bz_batch = ids.y;
  if (args.az.Channels() == 1) { az_row = 0; }
  if (args.az.Height() == 1) { az_batch = 0; }
  if (args.bz.Height() == 1) { bz_batch = 0; }
  args.az::type az = args.az.Read(0, az_batch, az_row / 4, 0);
  int a_zero = az[az_row % 4];
  int bz_slice = s;
  if (args.bz.Channels() == 1) { bz_slice = 0; }
  args.bz::type bz = args.bz.Read(0, bz_batch, bz_slice, 0);
  if (args.bz.Channels() == 1) {
    bz.y = bz.x;
    bz.z = bz.x;
    bz.w = bz.x;
  }
  uint4 acc = ucl::Init<uint4>(0u);
  for (int k = 0; k < args.left.Channels(); ++k) {
    args.left::type a = args.left.Read(row, ids.x, k / 4, 0);
    args.right::type b = args.right.Read(k, ids.y, s, 0);
    int lhs = a[k % 4] - a_zero;
    for (int lane = 0; lane < 4; ++lane) {
      int product = lhs * (b[lane] - bz[lane]);
      acc[lane] += ucl::Reinterpret<int, uint>(product);
    }
  }
  args.output::type result;
"#;

const SCALES: &str = r#"
  float4 a_scales = args.a_scale.Read(0, az_batch, az_row / 4, 0);
  float4 b_scales = args.b_scale.Read(0, bz_batch, bz_slice, 0);
  float4 y_scales = args.ys.Read(0, 0, 0, 0);
  args.yz::type output_zeros = args.yz.Read(0, 0, 0, 0);
  int offset = output_zeros.x;
  for (int lane = 0; lane < 4; ++lane) {
    int b_lane = lane;
    if (args.b_scale.Channels() == 1) { b_lane = 0; }
    float ratio = (a_scales[az_row % 4] * b_scales[b_lane]) / y_scales.x;
    float quotient = ucl::Convert<float>(ucl::Reinterpret<uint, int>(acc[lane])) * ratio;
"#;

const ACCUMULATE: &str = r#"
  for (int lane = 0; lane < 4; ++lane) {
    result[lane] = ucl::Reinterpret<uint, int>(acc[lane]);
"#;

const END: &str = r#"
  }
  args.output.Write(result, row, batch, s, 0);
}
"#;
