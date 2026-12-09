use std::{
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape};

use super::{
    Backend, DeviceGraph, diagnostic,
    region::builder::{Api, Builder},
    word_buffer::{WordInput, with_word_output},
};

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == "ai.onnx.ml" && opset >= 1 && node.op_type == "FeatureVectorizer"
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift FeatureVectorizer: {reason}"))
}

const LIMIT: usize = (i32::MAX - 3) as usize;

struct Widths {
    capacities: Vec<i32>,
    output: usize,
}

impl Widths {
    fn read(node: &Node) -> Result<Self> {
        if node.inputs.is_empty()
            || node.inputs.iter().any(Option::is_none)
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node.attributes.len() != 1
        {
            return Err(failure(
                "requires one or more inputs, one output and the inputdimensions attribute",
            ));
        }
        let raw = node
            .attr("inputdimensions")
            .and_then(|value| value.as_ints())
            .filter(|values| values.len() == node.inputs.len())
            .ok_or_else(|| failure("inputdimensions must be one positive width per input"))?;
        let capacities = raw
            .iter()
            .enumerate()
            .map(|(slot, &width)| {
                i32::try_from(width)
                    .ok()
                    .filter(|&width| width > 0)
                    .ok_or_else(|| {
                        failure(format_args!(
                            "inputdimensions[{slot}]={width} is outside the GPU feature range"
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let output = capacities
            .iter()
            .try_fold(0usize, |sum, &width| sum.checked_add(width as usize))
            .filter(|&width| width <= LIMIT)
            .ok_or_else(|| failure("total feature width exceeds the GPU limit"))?;
        Ok(Self { capacities, output })
    }
}

fn storage(dtype: DataType) -> Result<i32> {
    match dtype {
        DataType::Float32 => Ok(0),
        DataType::Int32 => Ok(1),
        DataType::Int64 if cfg!(target_endian = "little") => Ok(2),
        _ => Err(failure(format_args!(
            "requires FP32, INT32 or INT64 inputs, got {dtype:?}"
        ))),
    }
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    Widths::read(node)?;
    let dtype = *dtypes
        .first()
        .ok_or_else(|| failure("input element type is missing"))?;
    storage(dtype)?;
    if shapes.len() != node.inputs.len()
        || dtypes.len() != shapes.len()
        || dtypes.iter().any(|&d| d != dtype)
    {
        return Err(failure("all input tensors must share a known element type"));
    }
    let mut rows = None;
    for shape in shapes {
        let (batch, width) = match shape.as_slice() {
            [width] => (Some(1), width),
            [batch, width] => (batch.as_static(), width),
            _ => return Err(failure("input tensors must have rank 1 or 2")),
        };
        if width.as_static() == Some(0) {
            return Err(failure("input tensors require a nonempty feature axis"));
        }
        if let Some(batch) = batch {
            if rows.is_some_and(|rows| rows != batch) {
                return Err(failure("input tensors must have the same row count"));
            }
            rows = Some(batch);
        }
    }
    Ok(())
}

#[derive(PartialEq, Eq)]
struct Geometry {
    rows: i32,
    storage: i32,
    widths: Vec<i32>,
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(Vectorizer {
        widths: Widths::read(node)?,
        backend,
        cache: Mutex::new(None),
    }))
}

struct Vectorizer {
    widths: Widths,
    backend: Arc<Backend>,
    cache: Mutex<Option<(Geometry, DeviceGraph)>>,
}

impl Kernel for Vectorizer {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([first, ..], [output]) = (inputs, outputs) else {
            return Err(failure("requires input tensors and one output"));
        };
        let code = storage(first.dtype)?;
        let mut rows = None;
        let mut widths = Vec::with_capacity(inputs.len());
        if inputs.len() != self.widths.capacities.len() {
            return Err(failure("input count does not match inputdimensions"));
        }
        for (slot, view) in inputs.iter().enumerate() {
            let (batch, width) = match view.shape {
                [width] => (1, *width),
                [batch, width] => (*batch, *width),
                _ => return Err(failure(format_args!("input {slot} must have rank 1 or 2"))),
            };
            let limit = LIMIT / if code == 2 { 4 } else { 1 };
            if view.is_absent()
                || !view.is_contiguous()
                || !view.device.is_host_accessible()
                || view.dtype != first.dtype
                || width == 0
                || width > limit
                || batch.checked_mul(width).is_none_or(|count| count > limit)
                || rows.is_some_and(|rows| rows != batch)
            {
                return Err(failure(format_args!(
                    "input {slot} must be dense host storage with matching row count and representable feature width"
                )));
            }
            view.validate()?;
            rows = Some(batch);
            widths.push(width as i32);
        }
        let rows = rows.unwrap_or_default();
        if output.is_absent()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
            || output.dtype != DataType::Float32
            || output.shape != [rows, self.widths.output]
            || rows
                .checked_mul(self.widths.output)
                .is_none_or(|count| count > LIMIT)
        {
            return Err(failure(format_args!(
                "output must be dense FP32 [{rows}, {}] within GPU limits",
                self.widths.output
            )));
        }
        output.validate()?;
        if rows == 0 {
            return Ok(());
        }
        let geometry = Geometry {
            rows: rows as i32,
            storage: code,
            widths,
        };
        let mut error = [0; 1024];
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| failure("compiled graph cache lock was poisoned"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if cached == &geometry => graph,
            _ => {
                let handle = compile(&self.backend.builder_api, &geometry, &self.widths)?;
                &cache
                    .insert((
                        geometry,
                        DeviceGraph {
                            backend: Arc::clone(&self.backend),
                            handle,
                        },
                    ))
                    .1
            }
        };
        let staged = inputs
            .iter()
            .map(|view| {
                // SAFETY: every buffer is validated, dense, nonempty, and host-accessible.
                let bytes =
                    unsafe { std::slice::from_raw_parts(view.data_ptr::<u8>(), view.byte_size()) };
                WordInput::new(bytes)
            })
            .collect::<Vec<_>>();
        let pointers = staged
            .iter()
            .map(|view| view.as_ptr().cast())
            .collect::<Vec<_>>();
        // SAFETY: validated output storage remains live and disjoint through synchronous dispatch.
        unsafe {
            with_word_output(output.data_ptr_mut::<u8>(), output.byte_size(), |dst| {
                let status = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    pointers.as_ptr(),
                    [dst.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if status != 0 {
                    Err(diagnostic("execute FeatureVectorizer", &error))
                } else {
                    Ok(())
                }
            })
        }
    }
}

fn compile(
    api: &Api,
    geometry: &Geometry,
    widths: &Widths,
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let mut builder = Builder::new(api)?;
    let mut parts = Vec::with_capacity(geometry.widths.len());
    let rows = geometry.rows;
    for (&width, &capacity) in geometry.widths.iter().zip(&widths.capacities) {
        let shape = [1, 1, rows, width];
        let (input, read) = match geometry.storage {
            0 => (builder.float_input(shape)?, READ_FLOAT),
            1 => (builder.word_input(shape)?, READ_INT),
            _ => (builder.word_input([1, 1, rows * width, 2])?, READ_WIDE_INT),
        };
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 value = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {width} || column >= args.output.Channels()) continue;
    {read}
  }}
  args.output.Write(value, row, 0, slice);
}}
"#
        );
        parts.push(builder.named_shader([(c"source", input)], [1, 1, rows, capacity], &source)?);
    }
    let output = match parts.as_slice() {
        [only] => *only,
        _ => builder.concat(&parts, [1, 1, rows, widths.output as i32], 3)?,
    };
    builder.finish(&[output])
}

const READ_FLOAT: &str = "value[lane] = args.source.Read(row, 0, slice)[lane];";
const READ_INT: &str = "value[lane] = ucl::Convert<float>(args.source.Read(row, 0, slice)[lane]);";

// Reduce the two-word magnitude to a 24-bit significand with ties-to-even.
const READ_WIDE_INT: &str = r#"
    int4 words = args.source.Read(row * (args.source.Width() / args.output.Width()) + column, 0, 0);
    bool negative = words.y < 0;
    uint low = ucl::Reinterpret<int, uint>(words.x);
    uint high = ucl::Reinterpret<int, uint>(words.y);
    if (negative) {
      low = ~low + 1u;
      high = ~high;
      if (low == 0u) high += 1u;
    }
    uint guard_bit = 0u;
    uint sticky = 0u;
    float scale = 1.0f;
    while (high != 0u || low >= 16777216u) {
      sticky |= guard_bit;
      guard_bit = low & 1u;
      low = (low >> 1u) | (high << 31u);
      high >>= 1u;
      scale *= 2.0f;
    }
    low += guard_bit & (sticky | (low & 1u));
    float magnitude = ucl::Convert<float>(low) * scale;
    value[lane] = negative ? -magnitude : magnitude;
"#;
