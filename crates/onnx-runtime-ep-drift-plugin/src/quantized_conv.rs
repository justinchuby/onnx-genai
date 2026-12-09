use std::{
    ptr,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{
    Backend, DeviceGraph,
    affine_quantization::{code_lanes, requantize_source, write_codes},
    checked_dims, diagnostic,
    region::builder::Builder,
};

struct Geometry {
    output: Vec<usize>,
    dimensions: [i32; 9],
    axes: Vec<i32>,
}

impl Geometry {
    fn parse(node: &Node, x: &[usize], w: &[usize], weight_parameters: usize) -> Option<Self> {
        let [batch, channels, input @ ..] = x else {
            return None;
        };
        let [filters, group_channels, kernel @ ..] = w else {
            return None;
        };
        let rank = input.len();
        if rank == 0 || rank != kernel.len() {
            return None;
        }
        checked_dims(x)?;
        checked_dims(w)?;
        let mut auto_pad = "NOTSET";
        let mut groups = 1;
        let mut pads = None;
        let mut strides = vec![1; rank];
        let mut dilations = vec![1; rank];
        for (key, attr) in &node.attributes {
            let read = |length, minimum| -> Option<Vec<usize>> {
                let values = attr.as_ints()?;
                if values.len() != length {
                    return None;
                }
                values
                    .iter()
                    .map(|&value| {
                        (minimum..=i64::from(i32::MAX))
                            .contains(&value)
                            .then_some(value as usize)
                    })
                    .collect()
            };
            match key.as_str() {
                "auto_pad" => auto_pad = attr.as_str()?,
                "group" => groups = usize::try_from(attr.as_int()?).ok()?,
                "kernel_shape" if read(rank, 1)?.as_slice() == kernel => {}
                "pads" => pads = Some(read(rank * 2, 0)?),
                "strides" => strides = read(rank, 1)?,
                "dilations" => dilations = read(rank, 1)?,
                _ => return None,
            }
        }
        if groups == 0
            || group_channels.checked_mul(groups)? != *channels
            || filters % groups != 0
            || (auto_pad != "NOTSET" && pads.is_some())
        {
            return None;
        }
        let pads = pads.unwrap_or_else(|| vec![0; rank * 2]);
        let mut axes = Vec::with_capacity(rank * 6);
        let mut output = vec![*batch, *filters];
        for axis in 0..rank {
            let extent = input[axis];
            let window = kernel[axis];
            let stride = strides[axis];
            let dilation = dilations[axis];
            let effective = (window - 1).checked_mul(dilation)?.checked_add(1)?;
            let (before, out) = match auto_pad {
                "NOTSET" | "VALID" => {
                    let before = pads[axis];
                    let padded = extent.checked_add(before)?.checked_add(pads[axis + rank])?;
                    (before, padded.checked_sub(effective)? / stride + 1)
                }
                "SAME_UPPER" | "SAME_LOWER" => {
                    let out = extent.div_ceil(stride);
                    let covered = (out - 1).checked_mul(stride)?.checked_add(effective)?;
                    let total = covered.saturating_sub(extent);
                    let before = if auto_pad == "SAME_LOWER" {
                        total.div_ceil(2)
                    } else {
                        total / 2
                    };
                    (before, out)
                }
                _ => return None,
            };
            // The largest coordinate before subtracting leading padding fits shader int.
            i32::try_from((out - 1).checked_mul(stride)?.checked_add(effective - 1)?).ok()?;
            for value in [extent, window, out, stride, dilation, before] {
                axes.push(i32::try_from(value).ok()?);
            }
            output.push(out);
        }
        checked_dims(&output)?;
        let dimensions = [
            (*batch * *channels) as i32,
            (*filters * *group_channels) as i32,
            (*batch * *filters) as i32,
            *channels as i32,
            *filters as i32,
            *group_channels as i32,
            (*filters / groups) as i32,
            weight_parameters as i32,
            rank as i32,
        ];
        Some(Self {
            output,
            dimensions,
            axes,
        })
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Integer { x_zero: bool, w_zero: bool },
    Linear { bias: bool },
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Integer { .. } => "ConvInteger",
            Self::Linear { .. } => "QLinearConv",
        }
    }

    fn positions(self) -> (usize, usize, usize) {
        match self {
            Self::Integer { .. } => (1, 2, 3),
            Self::Linear { .. } => (3, 2, 5),
        }
    }
}

pub(super) struct QuantizedConv {
    geometry: Geometry,
    mode: Mode,
    shapes: Vec<Vec<usize>>,
}

fn scalar(shape: &[usize]) -> bool {
    matches!(shape, [] | [1])
}

fn code(dtype: DataType) -> bool {
    matches!(dtype, DataType::Int8 | DataType::Uint8)
}

impl QuantizedConv {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || opset < 10
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node.inputs.len() != shapes.len()
        {
            return None;
        }
        let inputs = &node.inputs;
        let present = |index| inputs.get(index).is_some_and(Option::is_some);
        let mode = match node.op_type.as_str() {
            "ConvInteger" if (2..=4).contains(&inputs.len()) && present(0) && present(1) => {
                Mode::Integer {
                    x_zero: present(2),
                    w_zero: present(3),
                }
            }
            "QLinearConv" if (8..=9).contains(&inputs.len()) && (0..8).all(present) => {
                Mode::Linear { bias: present(8) }
            }
            _ => return None,
        };
        let (w_index, xz, wz) = mode.positions();
        let x = &shapes[0];
        let w = &shapes[w_index];
        let filters = *w.first()?;
        if present(xz) && !scalar(&shapes[xz]) {
            return None;
        }
        let weight_parameters = if present(wz) {
            match shapes[wz].as_slice() {
                [] | [1] => 1,
                [channels] if *channels == filters => filters,
                _ => return None,
            }
        } else {
            1
        };
        if let Mode::Linear { bias } = mode
            && (shapes[1] != shapes[xz]
                || shapes[4] != shapes[wz]
                || shapes[6] != shapes[7]
                || !scalar(&shapes[6])
                || (bias && shapes[8] != [filters]))
        {
            return None;
        }
        Some(Self {
            geometry: Geometry::parse(node, x, w, weight_parameters)?,
            mode,
            shapes: shapes.to_vec(),
        })
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        let (w_index, xz, wz) = self.mode.positions();
        let (Some(&x), Some(&w)) = (dtypes.first(), dtypes.get(w_index)) else {
            return false;
        };
        code(x)
            && code(w)
            && match self.mode {
                Mode::Integer { x_zero, w_zero } => {
                    (!x_zero || dtypes.get(xz) == Some(&x))
                        && (!w_zero || dtypes.get(wz) == Some(&w))
                }
                Mode::Linear { bias } => {
                    dtypes.get(xz) == Some(&x)
                        && dtypes.get(wz) == Some(&w)
                        && [1, 4, 6]
                            .iter()
                            .all(|&index| dtypes.get(index) == Some(&DataType::Float32))
                        && dtypes.get(7).is_some_and(|&dtype| code(dtype))
                        && (!bias || dtypes.get(8) == Some(&DataType::Int32))
                }
            }
    }

    pub(super) fn compile(self, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(QuantizedConvKernel {
            spec: self,
            backend,
            graph: Mutex::new(None),
        }))
    }
}

struct QuantizedConvKernel {
    spec: QuantizedConv,
    backend: Arc<Backend>,
    graph: Mutex<Option<(DataType, DeviceGraph)>>,
}

impl Kernel for QuantizedConvKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let name = self.spec.mode.name();
        let invalid = || {
            EpError::KernelFailed(format!(
                "ML Drift {name} expected dense host tensors with the compiled input shapes, quantization types, and output shape {:?}",
                self.spec.geometry.output,
            ))
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        if output.shape != self.spec.geometry.output
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
            || output.is_absent()
        {
            return Err(invalid());
        }
        let (w_index, xz, wz) = self.spec.mode.positions();
        let view = |index: usize, dtype: DataType| {
            inputs.get(index).filter(|view| {
                self.spec.shapes.get(index).map(Vec::as_slice) == Some(view.shape)
                    && view.dtype == dtype
                    && view.is_contiguous()
                    && view.device.is_host_accessible()
                    && !view.is_absent()
            })
        };
        let read_codes = |index, dtype| {
            let view = view(index, dtype)?;
            code_lanes(view, view.shape.iter().product())
        };
        let x_type = inputs.first().ok_or_else(invalid)?.dtype;
        let w_type = inputs.get(w_index).ok_or_else(invalid)?.dtype;
        let x = read_codes(0, x_type).ok_or_else(invalid)?;
        let w = read_codes(w_index, w_type).ok_or_else(invalid)?;
        let read_zero = |index, dtype, present| {
            if present {
                read_codes(index, dtype)
            } else {
                Some(vec![0])
            }
        };
        let (has_xz, has_wz) = match self.spec.mode {
            Mode::Integer { x_zero, w_zero } => (x_zero, w_zero),
            Mode::Linear { .. } => (true, true),
        };
        let x_zero = read_zero(xz, x_type, has_xz).ok_or_else(invalid)?;
        let w_zero = read_zero(wz, w_type, has_wz).ok_or_else(invalid)?;
        let mut sources = vec![
            x.as_ptr().cast(),
            w.as_ptr().cast(),
            x_zero.as_ptr().cast(),
            w_zero.as_ptr().cast(),
        ];
        let mut output_codes = Vec::<i32>::new();
        let output_zero;
        let (destination, bounds) = match self.spec.mode {
            Mode::Integer { .. } if output.dtype == DataType::Int32 => {
                let pointer = output.data_ptr_mut::<i32>();
                if pointer.is_null() || !pointer.is_aligned() {
                    return Err(invalid());
                }
                (pointer.cast(), (0, 0))
            }
            Mode::Linear { bias } if code(output.dtype) => {
                for index in [1, 4, 6] {
                    let scale = view(index, DataType::Float32).ok_or_else(invalid)?;
                    let pointer = scale.data_ptr::<f32>();
                    if pointer.is_null() || !pointer.is_aligned() {
                        return Err(invalid());
                    }
                    // SAFETY: the checked contiguous FP32 tensor has one value per element.
                    let values = unsafe {
                        std::slice::from_raw_parts(pointer, scale.shape.iter().product())
                    };
                    if values
                        .iter()
                        .any(|&scale| !scale.is_finite() || scale <= 0.0)
                    {
                        return Err(EpError::KernelFailed(format!(
                            "ML Drift QLinearConv input {index} requires finite positive scales"
                        )));
                    }
                    sources.push(pointer.cast());
                }
                output_zero = read_codes(7, output.dtype).ok_or_else(invalid)?;
                sources.push(output_zero.as_ptr().cast());
                if bias {
                    let values = view(8, DataType::Int32)
                        .ok_or_else(invalid)?
                        .data_ptr::<i32>();
                    if values.is_null() || !values.is_aligned() {
                        return Err(invalid());
                    }
                    sources.push(values.cast());
                }
                if output.data_ptr_mut::<u8>().is_null() {
                    return Err(invalid());
                }
                output_codes.resize(self.spec.geometry.output.iter().product(), 0);
                let bounds = if output.dtype == DataType::Int8 {
                    (-128, 127)
                } else {
                    (0, 255)
                };
                (output_codes.as_mut_ptr().cast(), bounds)
            }
            _ => return Err(invalid()),
        };
        let mut graph = self.graph.lock().map_err(|_| {
            EpError::KernelFailed(format!("ML Drift {name} compiled graph lock is poisoned"))
        })?;
        let mut error = [0; 1024];
        if graph
            .as_ref()
            .is_none_or(|(dtype, _)| *dtype != output.dtype)
        {
            let handle = compile_graph(
                &self.backend,
                &self.spec.geometry,
                matches!(self.spec.mode, Mode::Linear { bias: true }),
                bounds,
            )?;
            *graph = Some((
                output.dtype,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = graph.as_ref().ok_or_else(invalid)?;
        // SAFETY: all validated host buffers match the open graph's input and output ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                sources.as_ptr(),
                ptr::from_ref(&destination),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic(name, &error));
        }
        if matches!(self.spec.mode, Mode::Linear { .. }) {
            // SAFETY: the checked dense output has one byte per code.
            unsafe { write_codes(output.data_ptr_mut::<u8>(), output.dtype, &output_codes) };
        }
        Ok(())
    }
}

fn compile_graph(
    backend: &Backend,
    geometry: &Geometry,
    bias: bool,
    bounds: (i32, i32),
) -> Result<std::ptr::NonNull<crate::NxrtDriftExecutable>> {
    use std::fmt::Write;
    let [
        x_rows,
        w_rows,
        y_rows,
        channels,
        filters,
        group_channels,
        group_filters,
        params,
        _,
    ] = geometry.dimensions;
    let axes = geometry.axes.as_chunks::<6>().0;
    let spatial = |index| {
        axes.iter()
            .try_fold(1i32, |product, axis| product.checked_mul(axis[index]))
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "ML Drift quantized convolution exceeds spatial indexing capacity".into(),
                )
            })
    };
    let [input_spatial, weight_spatial, output_spatial] = [spatial(0)?, spatial(1)?, spatial(2)?];
    let scalar = [1, 1, 1, 1];
    let parameter_shape = [1, 1, params, 1];
    let mut builder = Builder::new(&backend.builder_api)?;
    let mut inputs = vec![
        (c"input", builder.word_input([1, x_rows, input_spatial, 1])?),
        (
            c"weights",
            builder.word_input([1, w_rows, weight_spatial, 1])?,
        ),
        (c"xz", builder.word_input(scalar)?),
        (c"wz", builder.word_input(parameter_shape)?),
    ];
    let mut code = START.to_owned();
    writeln!(code, "  int out_channel = row % {filters};").unwrap();
    writeln!(code, "  int input_row = (row / {filters}) * {channels} + (out_channel / {group_filters}) * {group_channels};").unwrap();
    let parameter = if params == 1 { "0" } else { "out_channel" };
    writeln!(code, "  int param = {parameter};").unwrap();
    code.push_str(INITIALIZE);
    for (axis, &[_, _, extent, ..]) in axes.iter().enumerate().rev() {
        writeln!(code, "  int out{axis} = remaining_output % {extent};").unwrap();
        writeln!(code, "  remaining_output /= {extent};").unwrap();
    }
    writeln!(
        code,
        "  for (int window = 0; window < {weight_spatial}; ++window) {{"
    )
    .unwrap();
    code.push_str("    int remaining_window = window;\n");
    for (axis, &[input, window, _, stride, dilation, pad]) in axes.iter().enumerate().rev() {
        writeln!(code, "    int coord{axis} = out{axis} * {stride} + (remaining_window % {window}) * {dilation} - {pad};").unwrap();
        writeln!(
            code,
            "    if (coord{axis} < 0 || coord{axis} >= {input}) continue;"
        )
        .unwrap();
        writeln!(code, "    remaining_window /= {window};").unwrap();
    }
    code.push_str("    int spatial_index = 0;\n");
    for (axis, &[input, ..]) in axes.iter().enumerate() {
        writeln!(
            code,
            "    spatial_index = spatial_index * {input} + coord{axis};"
        )
        .unwrap();
    }
    writeln!(
        code,
        "    for (int channel = 0; channel < {group_channels}; ++channel) {{"
    )
    .unwrap();
    writeln!(
        code,
        "      int weight_row = out_channel * {group_channels} + channel;"
    )
    .unwrap();
    code.push_str(ACCUMULATE);
    if bounds.0 < bounds.1 {
        inputs.push((c"xs", builder.float_input(scalar)?));
        inputs.push((c"ws", builder.float_input(parameter_shape)?));
        inputs.push((c"ys", builder.float_input(scalar)?));
        inputs.push((c"yz", builder.word_input(scalar)?));
        if bias {
            inputs.push((c"bias", builder.word_input([1, 1, filters, 1])?));
            code.push_str(
                "  acc += ucl::Reinterpret<int, uint>(args.bias.Read(out_channel, 0, 0, 0).x);\n",
            );
        }
        code.push_str(SCALES);
        code.push_str(&requantize_source(bounds, "result"));
    } else {
        code.push_str("  int result = ucl::Reinterpret<uint, int>(acc);\n");
    }
    code.push_str(END);
    let output = builder.named_word_shader(&inputs, [1, y_rows, output_spatial, 1], None, &code)?;
    builder.finish(&[output])
}

const START: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int row = ucl::GetGlobalId<1>();
  if (x >= args.output.Width() || row >= args.output.Height()) return;
"#;

const INITIALIZE: &str = r#"
  int x_zero = args.xz.Read(0, 0, 0, 0).x;
  int w_zero = args.wz.Read(param, 0, 0, 0).x;
  uint acc = 0u;
  int remaining_output = x;
"#;

const ACCUMULATE: &str = r#"
      int a = args.input.Read(spatial_index, input_row + channel, 0, 0).x - x_zero;
      int b = args.weights.Read(window, weight_row, 0, 0).x - w_zero;
      acc += ucl::Reinterpret<int, uint>(a * b);
    }
  }
"#;

const SCALES: &str = r#"
  float ratio = (args.xs.Read(0, 0, 0, 0).x * args.ws.Read(param, 0, 0, 0).x) /
                args.ys.Read(0, 0, 0, 0).x;
  float quotient = ucl::Convert<float>(ucl::Reinterpret<uint, int>(acc)) * ratio;
  int offset = args.yz.Read(0, 0, 0, 0).x;
  int result;
"#;

const END: &str = r#"
  args.output::type out_lane = ucl::Init<int4>(0);
  out_lane.x = result;
  args.output.Write(out_lane, x, row, 0, 0);
}
"#;
