use std::{
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node, Shape};

use super::{
    Backend, DeviceGraph, as_static_shape, diagnostic,
    lowering_binary::ElementwiseOperation as Binary,
    region::builder::{Api, Builder, ReductionPrimitive as Reduce, UnaryPrimitive as Unary, Value},
    word_buffer::with_word_buffers,
};

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == "ai.onnx.ml"
        && opset >= 1
        && matches!(
            node.op_type.as_str(),
            "Binarizer" | "Normalizer" | "Scaler" | "Imputer"
        )
}

#[repr(i32)]
#[derive(Clone, Copy)]
enum Norm {
    Max = 1,
    L1,
    L2,
}

enum Operation {
    Binarizer(f32),
    Normalizer(Norm),
    Scaler { offset: Vec<f32>, scale: Vec<f32> },
    Imputer(Imputation),
}

enum Imputation {
    Float { sentinel: f32, values: Vec<f32> },
    Integer { sentinel: i64, values: Vec<i64> },
}

impl Imputation {
    fn count(&self) -> usize {
        match self {
            Self::Float { values, .. } => values.len(),
            Self::Integer { values, .. } => values.len(),
        }
    }

    fn words(&self, storage: i32) -> Vec<i32> {
        match self {
            Self::Float { values, .. } => {
                values.iter().map(|value| value.to_bits() as i32).collect()
            }
            Self::Integer { values, .. } if storage == 2 => values
                .iter()
                .flat_map(|&value| [value as i32, (value >> 32) as i32])
                .collect(),
            Self::Integer { values, .. } => values.iter().map(|&value| value as i32).collect(),
        }
    }
}

fn failure(op: &str, reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {op}: {reason}"))
}

impl Operation {
    fn parse(node: &Node) -> Result<Self> {
        let op = node.op_type.as_str();
        let err = |reason| failure(op, reason);
        if !matches!(node.inputs.as_slice(), [Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
        {
            return Err(err("expected exactly one input and one output"));
        }
        let known = match op {
            "Binarizer" => &["threshold"][..],
            "Normalizer" => &["norm"][..],
            "Imputer" => &[
                "imputed_value_floats",
                "imputed_value_int64s",
                "replaced_value_float",
                "replaced_value_int64",
            ][..],
            _ => &["offset", "scale"][..],
        };
        if let Some(name) = node
            .attributes
            .keys()
            .find(|name| !known.contains(&name.as_str()))
        {
            return Err(failure(op, format_args!("unknown attribute {name}")));
        }

        match op {
            "Binarizer" => match node.attr("threshold") {
                None => Ok(Self::Binarizer(0.0)),
                Some(Attribute::Float(value)) => Ok(Self::Binarizer(*value)),
                _ => Err(err("threshold must be a float")),
            },
            "Normalizer" => {
                let norm = match node.attr("norm") {
                    None => "MAX",
                    Some(value) => value.as_str().ok_or_else(|| err("norm must be a string"))?,
                };
                Ok(Self::Normalizer(match norm {
                    "MAX" => Norm::Max,
                    "L1" => Norm::L1,
                    "L2" => Norm::L2,
                    _ => {
                        return Err(failure(
                            op,
                            format_args!("unsupported norm {norm:?}; expected MAX, L1 or L2"),
                        ));
                    }
                }))
            }
            "Imputer" => {
                let missing_float = node.attr("replaced_value_float");
                let missing_int = node.attr("replaced_value_int64");
                let imputation = match (
                    node.attr("imputed_value_floats"),
                    node.attr("imputed_value_int64s"),
                ) {
                    (Some(Attribute::Floats(values)), None)
                        if !values.is_empty() && missing_int.is_none() =>
                    {
                        let sentinel = match missing_float {
                            None => 0.0,
                            Some(Attribute::Float(value)) => *value,
                            _ => return Err(err("replaced_value_float must be a float")),
                        };
                        Imputation::Float {
                            sentinel,
                            values: values.clone(),
                        }
                    }
                    (None, Some(Attribute::Ints(values)))
                        if !values.is_empty() && missing_float.is_none() =>
                    {
                        let sentinel = match missing_int {
                            None => 0,
                            Some(Attribute::Int(value)) => *value,
                            _ => return Err(err("replaced_value_int64 must be an integer")),
                        };
                        Imputation::Integer {
                            sentinel,
                            values: values.clone(),
                        }
                    }
                    _ => {
                        return Err(err(
                            "specify one nonempty imputed value list and a matching optional replaced value",
                        ));
                    }
                };
                Ok(Self::Imputer(imputation))
            }
            _ => {
                let list = |name, default| match node.attr(name) {
                    None => Ok(vec![default]),
                    Some(Attribute::Floats(values)) if !values.is_empty() => Ok(values.clone()),
                    _ => Err(failure(
                        op,
                        format_args!("{name} must be a nonempty float list"),
                    )),
                };
                Ok(Self::Scaler {
                    offset: list("offset", 0.0)?,
                    scale: list("scale", 1.0)?,
                })
            }
        }
    }

    fn geometry(&self, op: &str, dtype: DataType, shape: &[usize]) -> Result<Option<[i32; 9]>> {
        let dtype_code = match dtype {
            DataType::Float32 => 0,
            DataType::Int32 => 1,
            DataType::Int64 if cfg!(target_endian = "little") => 2,
            _ => {
                return Err(failure(
                    op,
                    format_args!("expected FP32, INT32 or INT64 input, got {dtype:?}"),
                ));
            }
        };
        let mut descriptor = [0; 9];
        descriptor[1] = dtype_code;
        descriptor[0] = match self {
            Self::Binarizer(threshold) => {
                if dtype_code == 0 {
                    descriptor[5] = threshold.to_bits() as i32;
                } else {
                    if !threshold.is_finite() || threshold.fract() != 0.0 {
                        return Err(failure(
                            op,
                            "integer input requires a finite integral threshold",
                        ));
                    }
                    // Compare against exact integers, including thresholds outside the input range.
                    let exclusive_max = if dtype_code == 1 {
                        2147483648.0
                    } else {
                        9223372036854775808.0
                    };
                    descriptor[4] = if *threshold >= exclusive_max {
                        -1
                    } else if *threshold < -exclusive_max {
                        1
                    } else {
                        let threshold = *threshold as i64;
                        descriptor[5] = threshold as i32;
                        descriptor[6] = (threshold >> 32) as i32;
                        0
                    };
                }
                0
            }
            Self::Normalizer(norm) => {
                if !(1..=2).contains(&shape.len()) {
                    return Err(failure(
                        op,
                        format_args!("expects rank 1 or 2, got {shape:?}"),
                    ));
                }
                *norm as i32
            }
            Self::Imputer(imputation) => {
                let features = match shape {
                    [features] | [_, features] => *features,
                    _ => return Err(failure(op, "requires a rank-1 or rank-2 input")),
                };
                let count = imputation.count();
                if count != 1 && count != features {
                    return Err(failure(
                        op,
                        format_args!("expected one or {features} imputed values, got {count}"),
                    ));
                }
                match (imputation, dtype_code) {
                    (Imputation::Float { sentinel, .. }, 0) => {
                        descriptor[5] = sentinel.to_bits() as i32
                    }
                    (Imputation::Integer { sentinel, values }, 1 | 2) => {
                        if dtype_code == 1
                            && (i32::try_from(*sentinel).is_err()
                                || values.iter().any(|&value| i32::try_from(value).is_err()))
                        {
                            return Err(failure(
                                op,
                                "imputed and replaced values must fit the INT32 input",
                            ));
                        }
                        descriptor[5] = *sentinel as i32;
                        descriptor[6] = (*sentinel >> 32) as i32;
                    }
                    _ => {
                        return Err(failure(
                            op,
                            "impute attributes must match the input element type",
                        ));
                    }
                }
                descriptor[7] = i32::try_from(count)
                    .map_err(|_| failure(op, "feature attribute is too large"))?;
                5
            }
            Self::Scaler { offset, scale } => {
                let Some(&features) = shape.last() else {
                    return Err(failure(
                        op,
                        "requires an input with a trailing feature axis",
                    ));
                };
                for (slot, name, values) in [(7, "offset", offset), (8, "scale", scale)] {
                    if values.len() != 1 && values.len() != features {
                        return Err(failure(
                            op,
                            format_args!(
                                "{name} requires one or {features} values, got {}",
                                values.len()
                            ),
                        ));
                    }
                    descriptor[slot] = i32::try_from(values.len())
                        .map_err(|_| failure(op, "feature attribute is too large"))?;
                }
                4
            }
        };
        if shape.contains(&0) {
            return Ok(None);
        }
        let max_elements = (i32::MAX - 3) as usize / if dtype_code == 2 { 4 } else { 1 };
        let elements = shape
            .iter()
            .try_fold(1usize, |count, dim| count.checked_mul(*dim))
            .filter(|&count| count <= max_elements)
            .ok_or_else(|| {
                failure(
                    op,
                    format_args!("shape {shape:?} exceeds the GPU element count limit"),
                )
            })?;
        let features = if matches!(self, Self::Binarizer(_)) {
            elements
        } else {
            shape[shape.len() - 1]
        };
        descriptor[2] = (elements / features) as i32;
        descriptor[3] = features as i32;
        Ok(Some(descriptor))
    }
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let operation = Operation::parse(node)?;
    let op = node.op_type.as_str();
    let ([shape], [dtype]) = (shapes, dtypes) else {
        return Err(failure(op, "requires a known input rank and numeric dtype"));
    };
    let dims = as_static_shape(shape);
    // Known ranks and trailing feature widths are checked before claiming a
    // symbolic node. Runtime checks the resolved dimensions again.
    let rank_shape = || {
        shape
            .iter()
            .map(|dimension| dimension.as_static().unwrap_or(1))
            .collect::<Vec<_>>()
    };
    let mut probe = dims.unwrap_or_else(rank_shape);
    if shape.last().is_some_and(|dim| dim.as_static().is_none()) {
        let feature_count = match &operation {
            Operation::Scaler { offset, scale } => offset.len().max(scale.len()),
            Operation::Imputer(imputation) => imputation.count(),
            _ => 1,
        };
        if let Some(last) = probe.last_mut() {
            *last = feature_count;
        }
    }
    operation.geometry(op, *dtype, &probe)?;
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(PreprocessKernel {
        op: node.op_type.clone(),
        operation: Operation::parse(node)?,
        backend,
        cached: Mutex::new(None),
    }))
}

struct PreprocessKernel {
    op: String,
    operation: Operation,
    backend: Arc<Backend>,
    cached: Mutex<Option<([i32; 9], DeviceGraph)>>,
}

impl Kernel for PreprocessKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(failure(&self.op, "expected one input and one output"));
        };
        let dtype = if matches!(
            &self.operation,
            Operation::Binarizer(_) | Operation::Imputer(_)
        ) {
            input.dtype
        } else {
            DataType::Float32
        };
        if input.is_absent()
            || output.is_absent()
            || output.dtype != dtype
            || output.shape != input.shape
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                &self.op,
                format_args!(
                    "expected dense host tensors of shape {:?} with output type {dtype:?}",
                    input.shape
                ),
            ));
        }
        input.validate()?;
        output.validate()?;
        let Some(desc) = self
            .operation
            .geometry(&self.op, input.dtype, input.shape)?
        else {
            return Ok(());
        };

        let mut error = [0; 1024];
        let mut cached = self
            .cached
            .lock()
            .map_err(|_| failure(&self.op, "compiled graph cache lock was poisoned"))?;
        let graph = match cached.as_ref() {
            Some((entry, graph)) if entry == &desc => graph,
            _ => {
                let handle = self.operation.compile(&self.backend.builder_api, desc)?;
                &cached
                    .insert((
                        desc,
                        DeviceGraph {
                            backend: Arc::clone(&self.backend),
                            handle,
                        },
                    ))
                    .1
            }
        };
        // SAFETY: input validation proved the nonempty dense host buffer owns these bytes.
        let bytes =
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) };
        let run = |source: *const u32, destination: *mut u32| {
            // SAFETY: buffers match the compiled ports and remain live through synchronous dispatch.
            let status = unsafe {
                (graph.backend.run)(
                    graph.handle.as_ptr(),
                    [source.cast()].as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            if status != 0 {
                Err(diagnostic(&format!("execute {}", self.op), &error))
            } else {
                Ok(())
            }
        };
        // SAFETY: the checked dense host buffers are readable and writable.
        unsafe { with_word_buffers(bytes, output.data_ptr_mut::<u8>(), output.byte_size(), run) }
    }
}

const BINARY_START: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || slice >= args.output.Slices()) return;
  args.source::type values = args.source.Read(x, 0, slice);
  args.output::type result = args.output::zero_value;
"#;

const BINARY_WIDE: &str = r#"
  uint value = ucl::Reinterpret<int, uint>(values.x);
  uint threshold = ucl::Reinterpret<int, uint>(args.low);
  bool greater = values.y > args.high || (values.y == args.high && value > threshold);
  result.x = args.mode > 0 || (args.mode == 0 && greater) ? 1 : 0;
"#;

const BINARY_WORD: &str = r#"
  for (int lane = 0; lane < 4; ++lane) {
    result[lane] = args.mode > 0 || (args.mode == 0 && values[lane] > args.low) ? 1 : 0;
  }
"#;

const BINARY_FLOAT: &str = r#"
  float threshold = ucl::Reinterpret<int, float>(args.low);
  for (int lane = 0; lane < 4; ++lane) {
    result[lane] = values[lane] > threshold ? 1.0f : 0.0f;
  }
"#;

const BINARY_END: &str = r#"
  args.output.Write(result, x, 0, slice);
}
"#;

const IMPUTE_START: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || slice >= args.output.Slices()) return;
  int4 result = args.source.Read(x, 0, slice, 0);
"#;

const IMPUTE_WIDE: &str = r#"
  if (result.x == args.sentinel_low && result.y == args.sentinel_high) {
    int feature = args.scalar != 0 ? 0 : x % args.features;
    result = args.values.Read(feature, 0, 0, 0);
  }
"#;

const IMPUTE_WORD: &str = r#"
  int feature_slice = args.scalar != 0 ? 0 : slice;
  int4 replacement = args.values.Read(0, 0, feature_slice, 0);
  for (int lane = 0; lane < 4; ++lane) {
    bool replace = result[lane] == args.sentinel_low;
"#;

const IMPUTE_FLOAT: &str = r#"
    uint bits = ucl::Reinterpret<int, uint>(result[lane]) & 0x7fffffffu;
    uint sentinel = ucl::Reinterpret<int, uint>(args.sentinel_low) & 0x7fffffffu;
    if (sentinel == 0u) {
      replace = bits == 0u;
    } else if (sentinel > 0x7f800000u) {
      replace = bits > 0x7f800000u;
    }
"#;

const IMPUTE_REPLACE: &str = r#"
    if (replace) {
      int index = args.scalar != 0 ? 0 : lane;
      result[lane] = replacement[index];
    }
  }
"#;

const IMPUTE_END: &str = r#"
  args.output.Write(result, x, 0, slice, 0);
}
"#;

pub(super) fn feature_input(
    builder: &mut Builder<'_>,
    rows: i32,
    features: i32,
    storage: i32,
) -> Result<Value> {
    let shape = [1, 1, rows, features];
    match storage {
        2 => builder.i64_import(shape),
        1 => {
            let input = builder.word_input(shape)?;
            builder.named_shader([(c"source", input)], shape, CAST_I32)
        }
        _ => builder.float_input(shape),
    }
}

impl Operation {
    fn compile(
        &self,
        api: &Api,
        geometry: [i32; 9],
    ) -> Result<NonNull<crate::NxrtDriftExecutable>> {
        let [_, storage, rows, features, mode, low, high, count, _] = geometry;
        let mut builder = Builder::new(api)?;
        let matrix = [1, 1, rows, features];
        let wire = if storage == 2 {
            [1, 1, rows * features, 2]
        } else {
            matrix
        };
        let word = |bits: i32| format!("ucl::Reinterpret<uint, int>(0x{:08x}u)", bits as u32);
        let output = match self {
            Self::Binarizer(_) => {
                let body = match storage {
                    2 => BINARY_WIDE,
                    1 => BINARY_WORD,
                    _ => BINARY_FLOAT,
                };
                let code = [BINARY_START, body, BINARY_END]
                    .concat()
                    .replace("args.low", &word(low))
                    .replace("args.high", &word(high))
                    .replace("args.mode", &mode.to_string());
                if storage == 0 {
                    let input = builder.float_input(wire)?;
                    builder.named_shader([(c"source", input)], wire, &code)?
                } else {
                    let input = builder.word_input(wire)?;
                    builder.named_word_shader([(c"source", input)], wire, None, &code)?
                }
            }
            Self::Imputer(imputation) => {
                let input = builder.word_input(wire)?;
                let replacement_shape = if storage == 2 {
                    [1, 1, count, 2]
                } else {
                    [1, 1, 1, count]
                };
                let replacement =
                    builder.word_constant(replacement_shape, &imputation.words(storage))?;
                let mut parts = vec![IMPUTE_START];
                if storage == 2 {
                    parts.push(IMPUTE_WIDE);
                } else {
                    parts.push(IMPUTE_WORD);
                    if storage == 0 {
                        parts.push(IMPUTE_FLOAT);
                    }
                    parts.push(IMPUTE_REPLACE);
                }
                parts.push(IMPUTE_END);
                let shader = parts
                    .concat()
                    .replace("args.sentinel_low", &word(low))
                    .replace("args.sentinel_high", &word(high))
                    .replace("args.features", &features.to_string())
                    .replace("args.scalar", &i32::from(count == 1).to_string());
                builder.named_word_shader(
                    [(c"source", input), (c"values", replacement)],
                    wire,
                    None,
                    &shader,
                )?
            }
            Self::Scaler { offset, scale } => {
                let input = feature_input(&mut builder, rows, features, storage)?;
                let offset = builder.float_constant([1, 1, 1, offset.len() as i32], offset)?;
                let scale = builder.float_constant([1, 1, 1, scale.len() as i32], scale)?;
                let offset = builder.tile(offset, matrix)?;
                let scale = builder.tile(scale, matrix)?;
                let centered = builder.elementwise(Binary::Sub, input, offset, matrix)?;
                builder.elementwise(Binary::Mul, centered, scale, matrix)?
            }
            Self::Normalizer(norm) => {
                let input = feature_input(&mut builder, rows, features, storage)?;
                let result = match norm {
                    Norm::Max => builder.reduce(input, Reduce::Maximum, 8)?,
                    Norm::L1 => {
                        let abs = builder.unary(input, Unary::Abs)?;
                        builder.reduce(abs, Reduce::Sum, 8)?
                    }
                    Norm::L2 => {
                        let square = builder.unary(input, Unary::Square)?;
                        let sum = builder.reduce(square, Reduce::Sum, 8)?;
                        builder.unary(sum, Unary::Sqrt)?
                    }
                };
                builder.named_shader([(c"source", input), (c"norm", result)], matrix, NORMALIZE)?
            }
        };
        builder.finish(&[output])
    }
}

const CAST_I32: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int4 input = args.source.Read(row, 0, slice);
  float4 result = ucl::Convert<float4>(input);
  args.output.Write(result, row, 0, slice);
}
"#;

const NORMALIZE: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 input = args.source.Read(row, 0, slice);
  float norm = args.norm.Read(row, 0, 0).x;
  args.output.Write(norm == 0.0f ? input : input / norm, row, 0, slice);
}
"#;
