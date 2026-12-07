use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node, Shape};

use super::{Backend, DeviceGraph, as_static_shape, diagnostic, word_buffer::with_word_buffers};

pub(super) type Compile = unsafe extern "C" fn(
    *const i32,
    *const f32,
    *const f32,
    *const i32,
    *mut c_char,
    usize,
) -> *mut c_void;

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
                let (offset, scale) = match &self.operation {
                    Operation::Scaler { offset, scale } => (offset.as_ptr(), scale.as_ptr()),
                    _ => (std::ptr::null(), std::ptr::null()),
                };
                let imputation = match &self.operation {
                    Operation::Imputer(imputation) => imputation.words(desc[1]),
                    _ => Vec::new(),
                };
                // SAFETY: immutable model metadata and the diagnostic buffer stay live through compilation.
                let handle = unsafe {
                    (self.backend.compile_ml_preprocess)(
                        desc.as_ptr(),
                        offset,
                        scale,
                        imputation.as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cached
                    .insert((
                        desc,
                        DeviceGraph {
                            backend: Arc::clone(&self.backend),
                            handle: NonNull::new(handle).ok_or_else(|| {
                                diagnostic(&format!("compile {}", self.op), &error)
                            })?,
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
