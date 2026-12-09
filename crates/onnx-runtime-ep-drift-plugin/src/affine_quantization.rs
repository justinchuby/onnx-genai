use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, squeeze::normalize_axes};

use super::{Backend, DeviceGraph, bhwc, diagnostic, region::builder::Builder};

pub(super) struct AffineQuantization {
    opset: u64,
    data: Vec<usize>,
    scale: Vec<usize>,
    scale_wire: [i32; 4],
    axis: i32,
    block: i32,
    zero: bool,
    quantize: bool,
    output_dtype: Option<DataType>,
}

impl AffineQuantization {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let quantize = match node.op_type.as_str() {
            "QuantizeLinear" => true,
            "DequantizeLinear" => false,
            _ => return None,
        };
        if !node.is_default_domain() || opset < 10 {
            return None;
        }
        let zero = match node.inputs.as_slice() {
            [Some(_), Some(_)] | [Some(_), Some(_), None] => false,
            [Some(_), Some(_), Some(_)] => true,
            _ => return None,
        };
        if !matches!(node.outputs.as_slice(), [Some(_)]) {
            return None;
        }
        let [data, scale, tail @ ..] = shapes else {
            return None;
        };
        bhwc(data)?;
        if (zero && !matches!(tail, [shape] if shape == scale)) || (!zero && tail.len() > 1) {
            return None;
        }
        onnx_runtime_ir::int16_quantization::validate_revision(node, opset, Some(scale.len()))
            .ok()?;
        let mut axis = 1;
        let mut block = 0;
        let mut output_dtype = None;
        for (name, value) in &node.attributes {
            let value = value.as_int()?;
            match name.as_str() {
                "axis" => axis = value,
                "block_size" => block = i32::try_from(value).ok().filter(|&n| n >= 0)?,
                "output_dtype" if quantize && value != 0 => {
                    output_dtype = Some(DataType::from_onnx(i32::try_from(value).ok()?)?);
                }
                "output_dtype" if value == 0 || (!quantize && value == 1) => {}
                "precision" if quantize && matches!(value, 0 | 1) => {}
                "saturate" if quantize && matches!(value, 0 | 1) => {}
                _ => return None,
            }
        }
        let (scale_wire, axis_wire, block) = if scale.is_empty() && block == 0 {
            ([1; 4], 0, 1)
        } else {
            let axis = normalize_axes(&[axis], data.len()).ok()?[0];
            let axis_wire = 4 - data.len() + axis;
            if block == 0 {
                if scale != &[data[axis]] {
                    return None;
                }
                let mut wire = [1; 4];
                wire[axis_wire] = i32::try_from(data[axis]).ok()?;
                (wire, axis_wire as i32, 1)
            } else {
                let mut expected = data.clone();
                expected[axis] = expected[axis].div_ceil(block as usize);
                if scale != &expected {
                    return None;
                }
                (bhwc(scale)?, axis_wire as i32, block)
            }
        };
        Some(Self {
            opset,
            data: data.clone(),
            scale: scale.clone(),
            scale_wire,
            axis: axis_wire,
            block,
            zero,
            quantize,
            output_dtype,
        })
    }

    fn code_dtype(&self, dtype: DataType) -> bool {
        match dtype {
            DataType::Int8 | DataType::Uint8 | DataType::Int32 => true,
            DataType::Int16 | DataType::Uint16 | DataType::Int4 | DataType::Uint4 => {
                self.opset >= 21
            }
            _ => false,
        }
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        let (data, zero) = match dtypes {
            [data, DataType::Float32] | [data, DataType::Float32, DataType::Undefined]
                if !self.zero =>
            {
                (*data, None)
            }
            [data, DataType::Float32, zero] if self.zero => (*data, Some(*zero)),
            _ => return false,
        };
        if self.quantize {
            let dtype = zero.or(self.output_dtype).unwrap_or(DataType::Uint8);
            data == DataType::Float32
                && self.code_dtype(dtype)
                && quantized_bounds(dtype).is_some()
                && self.output_dtype.is_none_or(|declared| declared == dtype)
        } else {
            self.code_dtype(data) && zero.is_none_or(|dtype| dtype == data)
        }
    }

    pub(super) fn compile(self, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        let graph = if self.quantize {
            None
        } else {
            Some(self.compile_graph(&backend, (0, 0))?)
        };
        Ok(Box::new(AffineKernel {
            spec: self,
            graph: Mutex::new(graph),
            backend,
        }))
    }

    fn name(&self) -> &'static str {
        if self.quantize {
            "QuantizeLinear"
        } else {
            "DequantizeLinear"
        }
    }

    fn compile_graph(&self, backend: &Arc<Backend>, bounds: (i32, i32)) -> Result<DeviceGraph> {
        let input = bhwc(&self.data).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift {} input dimensions exceed backend capacity",
                self.name()
            ))
        })?;
        let mut builder = Builder::new(&backend.builder_api)?;
        let code = if self.quantize {
            builder.float_input(input)?
        } else {
            builder.word_input(input)?
        };
        let scale = builder.float_input(self.scale_wire)?;
        let mut inputs = vec![(c"code", code), (c"scale", scale)];
        if self.zero {
            inputs.push((c"zero", builder.word_input(self.scale_wire)?));
        }
        let mut chunks = vec![START];
        if self.zero {
            chunks.push(ZERO_POINT);
        }
        let quantize;
        if self.quantize {
            quantize = requantize_source(bounds, "result[lane]");
            chunks.extend([
                "    float quotient = codes[lane] / scales[sc % 4];\n",
                &quantize,
            ]);
        } else {
            chunks.push(DEQUANTIZE);
        }
        chunks.push(END);
        let source = chunks
            .concat()
            .replace("args.axis", &self.axis.to_string())
            .replace("args.block", &self.block.to_string());
        let result = if self.quantize {
            builder.named_word_shader(&inputs, input, None, &source)?
        } else {
            builder.named_shader(&inputs, input, &source)?
        };
        let handle = builder.finish(&[result])?;
        Ok(DeviceGraph {
            handle,
            backend: Arc::clone(backend),
        })
    }
}

struct AffineKernel {
    spec: AffineQuantization,
    graph: Mutex<Option<DeviceGraph>>,
    backend: Arc<Backend>,
}

fn quantized_bounds(dtype: DataType) -> Option<(i32, i32)> {
    match dtype {
        DataType::Int4 => Some((-8, 7)),
        DataType::Uint4 => Some((0, 15)),
        DataType::Int8 => Some((-128, 127)),
        DataType::Uint8 => Some((0, 255)),
        DataType::Int16 => Some((-32768, 32767)),
        DataType::Uint16 => Some((0, 65535)),
        _ => None,
    }
}

pub(super) fn code_lanes(view: &TensorView, count: usize) -> Option<Vec<i32>> {
    let source = view.data_ptr::<u8>();
    if source.is_null() {
        return None;
    }
    // SAFETY: the caller validates a dense, host-accessible tensor with count elements.
    Some(unsafe {
        match view.dtype {
            DataType::Int8 => (0..count)
                .map(|i| i32::from(source.cast::<i8>().add(i).read()))
                .collect(),
            DataType::Uint8 => (0..count)
                .map(|i| i32::from(source.add(i).read()))
                .collect(),
            DataType::Int16 => (0..count)
                .map(|i| i32::from(source.cast::<i16>().add(i).read_unaligned()))
                .collect(),
            DataType::Uint16 => (0..count)
                .map(|i| i32::from(source.cast::<u16>().add(i).read_unaligned()))
                .collect(),
            DataType::Int32 => (0..count)
                .map(|i| source.cast::<i32>().add(i).read_unaligned())
                .collect(),
            DataType::Int4 | DataType::Uint4 => (0..count)
                .map(|i| {
                    let value = (source.add(i / 2).read() >> ((i % 2) * 4)) & 15;
                    if view.dtype == DataType::Int4 {
                        i32::from((value << 4) as i8 >> 4)
                    } else {
                        i32::from(value)
                    }
                })
                .collect(),
            _ => return None,
        }
    })
}

impl Kernel for AffineKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(format!(
                "ML Drift {} requires matching dense host data, FP32 scales and optional zero points",
                self.spec.name()
            ))
        };
        let ([data, scale, tail @ ..], [output]) = (inputs, outputs) else {
            return Err(invalid());
        };
        let dense = |view: &TensorView| {
            view.device.is_host_accessible() && view.is_contiguous() && !view.is_absent()
        };
        let zero = match tail {
            [zero] if self.spec.zero && dense(zero) && zero.shape == scale.shape => Some(zero),
            [] if !self.spec.zero => None,
            [zero] if !self.spec.zero && zero.is_absent() => None,
            _ => return Err(invalid()),
        };
        let resolved_code = zero
            .map(|view| view.dtype)
            .or(self.spec.output_dtype)
            .unwrap_or(DataType::Uint8);
        let (data_dtype, output_dtype, bounds) = if self.spec.quantize {
            if !self.spec.code_dtype(resolved_code)
                || self
                    .spec
                    .output_dtype
                    .is_some_and(|dtype| dtype != resolved_code)
            {
                return Err(invalid());
            }
            let bounds = quantized_bounds(resolved_code).ok_or_else(invalid)?;
            (DataType::Float32, resolved_code, bounds)
        } else {
            if !self.spec.code_dtype(data.dtype) || zero.is_some_and(|z| z.dtype != data.dtype) {
                return Err(invalid());
            }
            (data.dtype, DataType::Float32, (0, 0))
        };
        let scale_ptr = scale.data_ptr::<f32>();
        let output_ptr = output.data_ptr_mut::<u8>();
        if data.dtype != data_dtype
            || output.dtype != output_dtype
            || scale.dtype != DataType::Float32
            || data.shape != self.spec.data
            || scale.shape != self.spec.scale
            || output.shape != self.spec.data
            || !dense(data)
            || !dense(scale)
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
            || scale_ptr.is_null()
            || !scale_ptr.is_aligned()
            || output_ptr.is_null()
        {
            return Err(invalid());
        }
        let scale_len = scale.shape.iter().product();
        // SAFETY: the validated dense scale view has scale_len FP32 elements.
        let scales = unsafe { std::slice::from_raw_parts(scale_ptr, scale_len) };
        if scales
            .iter()
            .any(|&value| !value.is_finite() || value <= 0.)
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {} scales must be positive and finite",
                self.spec.name()
            )));
        }
        let zeros = zero
            .map(|z| code_lanes(z, scale_len).ok_or_else(invalid))
            .transpose()?;
        if data.dtype == DataType::Int32
            && zeros
                .as_ref()
                .is_some_and(|z| z.iter().any(|&value| value != 0))
        {
            return Err(EpError::KernelFailed(
                "ML Drift DequantizeLinear INT32 zero point must contain only zeros".into(),
            ));
        }
        let count = data.shape.iter().product();
        let codes;
        let mut quantized;
        let (source_ptr, destination) = if self.spec.quantize {
            let source = data.data_ptr::<f32>();
            if source.is_null() || !source.is_aligned() {
                return Err(invalid());
            }
            quantized = vec![0i32; count];
            (source.cast(), quantized.as_mut_ptr().cast())
        } else {
            if !output_ptr.cast::<f32>().is_aligned() {
                return Err(invalid());
            }
            codes = code_lanes(data, count).ok_or_else(invalid)?;
            quantized = Vec::new();
            (codes.as_ptr().cast(), output_ptr.cast())
        };
        let mut source = vec![source_ptr, scale_ptr.cast()];
        if let Some(zero) = &zeros {
            source.push(zero.as_ptr().cast());
        }

        let mut compiled = self.graph.lock().map_err(|_| {
            EpError::KernelFailed(format!(
                "ML Drift {} compiled graph lock is poisoned",
                self.spec.name()
            ))
        })?;
        if compiled.is_none() {
            *compiled = Some(self.spec.compile_graph(&self.backend, bounds)?);
        }
        let graph = compiled.as_ref().ok_or_else(invalid)?;
        let mut error = [0; 1024];
        // SAFETY: pointers refer to validated live buffers matching the compiled wire ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                source.as_ptr(),
                [destination].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic(self.spec.name(), &error));
        }
        if self.spec.quantize {
            // SAFETY: the validated output storage matches the declared dtype and count.
            unsafe { write_codes(output_ptr, output_dtype, &quantized) };
        }
        Ok(())
    }
}

pub(super) unsafe fn write_codes(output: *mut u8, dtype: DataType, codes: &[i32]) {
    // SAFETY: the caller supplies a dense output with the storage required by dtype.
    unsafe {
        match dtype {
            DataType::Int4 | DataType::Uint4 => {
                for (index, pair) in codes.chunks(2).enumerate() {
                    let low = pair[0] as u8 & 15;
                    let high = pair.get(1).copied().unwrap_or(0) as u8 & 15;
                    output.add(index).write(low | (high << 4));
                }
            }
            DataType::Int8 | DataType::Uint8 => {
                for (index, &code) in codes.iter().enumerate() {
                    output.add(index).write(code as u8);
                }
            }
            DataType::Int16 | DataType::Uint16 => {
                for (index, &code) in codes.iter().enumerate() {
                    output.cast::<u16>().add(index).write_unaligned(code as u16);
                }
            }
            _ => unreachable!("validated quantized output dtype"),
        }
    }
}

pub(super) struct DynamicQuantize {
    input: Vec<usize>,
    wire: [i32; 4],
}

impl DynamicQuantize {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "DynamicQuantizeLinear"
            || !node.is_default_domain()
            || opset < 11
            || !node.attributes.is_empty()
            || !matches!(node.inputs.as_slice(), [Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_), Some(_), Some(_)])
        {
            return None;
        }
        let [input] = shapes else { return None };
        Some(Self {
            wire: bhwc(input)?,
            input: input.clone(),
        })
    }

    pub(super) fn compile(self, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        use super::region::builder::ReductionPrimitive as Reduce;
        use mldrift_sys::v3 as ffi;

        let mut builder = Builder::new(&backend.builder_api)?;
        let input = builder.float_input(self.wire)?;
        let clean = builder.named_shader([(c"input", input)], self.wire, CLEAN_NAN)?;
        let minimum = builder.reduce(clean, Reduce::Minimum, 15)?;
        let maximum = builder.reduce(clean, Reduce::Maximum, 15)?;
        let descriptor = |name: &'static std::ffi::CStr, scalar| ffi::NxrtDriftShaderOutputV1 {
            name: name.as_ptr(),
            tensor: ffi::NxrtDriftTensorDesc {
                bhwc: [1; 4],
                scalar,
            },
        };
        let parameters = [
            descriptor(c"scale", ffi::NXRT_DRIFT_FFI_F32),
            descriptor(c"zero", ffi::NXRT_DRIFT_FFI_I32),
        ];
        let code = [
            DYNAMIC_PARAMS,
            &requantize_source((0, 255), "offset"),
            DYNAMIC_PARAMS_END,
        ]
        .concat();
        let params = builder.shader(
            &[(c"minimum", minimum), (c"maximum", maximum)],
            &parameters,
            Some([1; 3]),
            [0; 3],
            &code,
        )?;
        let [scale, zero] = params.as_slice() else {
            return Err(EpError::KernelFailed(
                "ML Drift DynamicQuantizeLinear requires two shader parameter outputs".into(),
            ));
        };
        let quantize = requantize_source((0, 255), "result[lane]")
            .replace("quotient = 0.0f", "quotient = ucl::Convert<float>(-offset)");
        let shader = [
            START,
            ZERO_POINT,
            "float quotient = codes[lane] / scales[sc % 4];
",
            &quantize,
            END,
        ]
        .concat()
        .replace("args.axis", "0")
        .replace("args.block", "1");
        let values = builder.named_word_shader(
            [(c"code", input), (c"scale", *scale), (c"zero", *zero)],
            self.wire,
            None,
            &shader,
        )?;
        let handle = builder.finish(&[values, *scale, *zero])?;
        Ok(Box::new(DynamicQuantizeKernel {
            input: self.input,
            graph: DeviceGraph { handle, backend },
        }))
    }
}

struct DynamicQuantizeKernel {
    input: Vec<usize>,
    graph: DeviceGraph,
}

impl Kernel for DynamicQuantizeKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
            "ML Drift DynamicQuantizeLinear requires dense host FP32 input, UINT8 codes, scalar FP32 scale and scalar UINT8 zero point".into()
        )
        };
        let ([input], [codes, scale, zero]) = (inputs, outputs) else {
            return Err(invalid());
        };
        let dense = |output: &TensorMut, shape: &[usize], dtype| {
            output.shape == shape
                && output.dtype == dtype
                && output.device.is_host_accessible()
                && output.is_contiguous()
                && !output.is_absent()
        };
        if input.dtype != DataType::Float32
            || input.shape != self.input
            || !input.device.is_host_accessible()
            || !input.is_contiguous()
            || input.is_absent()
            || !dense(codes, &self.input, DataType::Uint8)
            || !dense(scale, &[], DataType::Float32)
            || !dense(zero, &[], DataType::Uint8)
        {
            return Err(invalid());
        }
        let source = input.data_ptr::<f32>();
        let code_ptr = codes.data_ptr_mut::<u8>();
        let scale_ptr = scale.data_ptr_mut::<f32>();
        let zero_ptr = zero.data_ptr_mut::<u8>();
        if source.is_null()
            || !source.is_aligned()
            || code_ptr.is_null()
            || scale_ptr.is_null()
            || !scale_ptr.is_aligned()
            || zero_ptr.is_null()
        {
            return Err(invalid());
        }
        let mut wire_codes = vec![0i32; self.input.iter().product()];
        let mut wire_zero = 0i32;
        let mut error = [0; 1024];
        // SAFETY: the live buffers match the compiled input and three output ports.
        let status = unsafe {
            (self.graph.backend.run)(
                self.graph.handle.as_ptr(),
                [source.cast()].as_ptr(),
                [
                    wire_codes.as_mut_ptr().cast(),
                    scale_ptr.cast(),
                    (&raw mut wire_zero).cast(),
                ]
                .as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute DynamicQuantizeLinear", &error));
        }
        // SAFETY: both validated UINT8 outputs have the required writable storage.
        unsafe {
            write_codes(code_ptr, DataType::Uint8, &wire_codes);
            zero_ptr.write(wire_zero as u8);
        }
        Ok(())
    }
}

const START: &str = r#"
MAIN_FUNCTION($0) {
int linear = ucl::GetGlobalId<0>();
int b = linear % args.output.Batch();
int x = linear / args.output.Batch();
int y = ucl::GetGlobalId<1>();
int s = ucl::GetGlobalId<2>();
if (x >= args.output.Width() || y >= args.output.Height() ||
    s >= args.output.Slices()) return;
int sb = b;
int sx = x;
int sy = y;
if (args.axis == 0) { sb = sb / args.block; }
if (args.axis == 1) { sy = sy / args.block; }
if (args.axis == 2) { sx = sx / args.block; }
if (args.scale.Batch() == 1) { sb = 0; }
if (args.scale.Height() == 1) { sy = 0; }
if (args.scale.Width() == 1) { sx = 0; }
args.code::type codes = args.code.Read(x, y, s, b);
args.output::type result = args.output::zero_value;
for (int lane = 0; lane < 4; ++lane) {
  int channel = s * 4 + lane;
  if (channel < args.output.Channels()) {
    int sc = channel;
    if (args.axis == 3) { sc = sc / args.block; }
    if (args.scale.Channels() == 1) { sc = 0; }
    float4 scales = args.scale.Read(sx, sy, sc / 4, sb);
    int offset = 0;
"#;

const ZERO_POINT: &str = r#"
    args.zero::type zero = args.zero.Read(sx, sy, sc / 4, sb);
    offset = zero[sc % 4];
"#;

// Round ties to even after clamping the quotient to the representable output range.
pub(super) fn requantize_source((lower, upper): (i32, i32), result: &str) -> String {
    r#"
    uint magnitude = ucl::Reinterpret<float, uint>(quotient) & 0x7fffffffu;
    if (magnitude > 0x7f800000u) { quotient = 0.0f; }
    float bounded = clamp(quotient, ucl::Convert<float>(LOWER_BOUND - offset),
                          ucl::Convert<float>(UPPER_BOUND - offset));
    float integral = floor(bounded);
    float fraction = bounded - integral;
    bool odd = (ucl::Convert<int>(integral) & 1) != 0;
    if (fraction > 0.5f || (fraction == 0.5f && odd)) { integral += 1.0f; }
    OUTPUT_LANE = ucl::Convert<int>(integral) + offset;
"#
    .replace("LOWER_BOUND", &format!("({lower})"))
    .replace("UPPER_BOUND", &format!("({upper})"))
    .replace("OUTPUT_LANE", result)
}

const DEQUANTIZE: &str = r#"
    result[lane] = ucl::Convert<float>(codes[lane] - offset) * scales[sc % 4];
"#;

const END: &str = r#"
  }
}
args.output.Write(result, x, y, s, b);
}
"#;

const CLEAN_NAN: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() || s >= args.output.Slices()) return;
  float4 values = args.input.Read(x, y, s, b);
  for (int lane = 0; lane < 4; ++lane) {
    uint magnitude = ucl::Reinterpret<float, uint>(values[lane]) & 0x7fffffffu;
    if (magnitude > 0x7f800000u) values[lane] = 0.0f;
  }
  args.output.Write(values, x, y, s, b);
}
"#;

const DYNAMIC_PARAMS: &str = r#"
MAIN_FUNCTION($0) {
  if (ucl::GetGlobalId<0>() != 0 || ucl::GetGlobalId<1>() != 0 ||
      ucl::GetGlobalId<2>() != 0) return;
  float low = min(args.minimum.Read(0, 0, 0, 0).x, 0.0f);
  float high = max(args.maximum.Read(0, 0, 0, 0).x, 0.0f);
  float step = (high - low) / 255.0f;
  if (step == 0.0f) step = 1.0f;
  float quotient = -low / step;
  int offset = 0;
"#;

const DYNAMIC_PARAMS_END: &str = r#"
  float4 scales = args.scale::zero_value;
  int4 zero = args.zero::zero_value;
  scales.x = step;
  zero.x = offset;
  args.scale.Write(scales, 0, 0, 0, 0);
  args.zero.Write(zero, 0, 0, 0, 0);
}
"#;
