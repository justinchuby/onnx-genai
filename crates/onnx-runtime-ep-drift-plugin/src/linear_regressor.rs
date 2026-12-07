use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape, linear_regressor as rules};

use super::{
    Backend, DeviceGraph, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type Compile = unsafe extern "C" fn(
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    *const f32,
    *mut c_char,
    usize,
) -> *mut c_void;

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == rules::DOMAIN && node.op_type == rules::OP && opset >= 1
}

fn error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift LinearRegressor: {detail}"))
}

fn storage(dtype: DataType) -> Result<i32> {
    match dtype {
        DataType::Float32 => Ok(0),
        DataType::Int32 => Ok(1),
        DataType::Int64 if cfg!(target_endian = "little") => Ok(2),
        _ => Err(error(format_args!(
            "requires FP32, INT32, or INT64 input, got {dtype:?}"
        ))),
    }
}

const LIMIT: usize = (i32::MAX - 3) as usize;

fn bounded(attrs: &rules::Attributes) -> Result<()> {
    if attrs.targets > LIMIT || attrs.coefficients.len() > LIMIT {
        return Err(error(
            "model coefficients or target count exceed GPU indexing capacity",
        ));
    }
    Ok(())
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let attrs = rules::Attributes::parse(node).map_err(error)?;
    bounded(&attrs)?;
    let ([shape], [dtype]) = (shapes, dtypes) else {
        return Err(error("requires one numeric input"));
    };
    let code = storage(*dtype)?;
    let (rows, features) = match shape.as_slice() {
        [features] => (Some(1), features),
        [rows, features] => (rows.as_static(), features),
        _ => {
            return Err(error(
                "requires rank-one [features] or rank-two [batch,features] input",
            ));
        }
    };
    if features.as_static().is_some_and(|n| n != attrs.features) {
        return Err(error(format_args!(
            "model requires {} feature values per row",
            attrs.features
        )));
    }
    if let Some(rows) = rows {
        validate_geometry(rows, attrs.features, attrs.targets, code)?;
    }
    Ok(())
}

fn validate_geometry(rows: usize, features: usize, targets: usize, storage: i32) -> Result<()> {
    let input_limit = if storage == 2 { LIMIT / 4 } else { LIMIT };
    if rows.checked_mul(features).is_none_or(|n| n > input_limit)
        || rows.checked_mul(targets).is_none_or(|n| n > LIMIT)
    {
        return Err(error(
            "input or output exceeds GPU indexing capacity; reduce batch size",
        ));
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let attrs = rules::Attributes::parse(node).map_err(error)?;
    bounded(&attrs)?;
    Ok(Box::new(Regressor {
        coefficients: attrs.coefficients.to_vec(),
        intercepts: attrs.intercepts.map(<[f32]>::to_vec),
        features: attrs.features,
        targets: attrs.targets,
        transform: attrs.transform as i32,
        backend,
        cache: Mutex::new(None),
    }))
}

struct Regressor {
    coefficients: Vec<f32>,
    intercepts: Option<Vec<f32>>,
    features: usize,
    targets: usize,
    transform: i32,
    backend: Arc<Backend>,
    cache: Mutex<Option<((i32, i32), DeviceGraph)>>,
}

impl Kernel for Regressor {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(error("requires one numeric input and one FP32 output"));
        };
        let code = storage(input.dtype)?;
        let (rows, features) = match *input.shape {
            [features] => (1, features),
            [rows, features] => (rows, features),
            _ => {
                return Err(error(
                    "requires rank-one [features] or rank-two [batch,features] input",
                ));
            }
        };
        if features != self.features
            || output.shape != [rows, self.targets]
            || output.dtype != DataType::Float32
            || input.is_absent()
            || output.is_absent()
            || !input.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(error(format_args!(
                "bind a dense host input with {} feature values per row and FP32 output [{rows},{}]",
                self.features, self.targets,
            )));
        }
        let count = input.validate()?;
        output.validate()?;
        validate_geometry(rows, features, self.targets, code)?;
        if rows == 0 {
            return Ok(());
        }
        let bytes = if count == 0 {
            &[]
        } else {
            // SAFETY: validation established the full host byte extent.
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) }
        };
        let source = WordInput::new(bytes);
        let key = (rows as i32, code);
        let mut error_buffer = [0; 1024];
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| error("compiled graph lock was poisoned"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                // SAFETY: dimensions and attribute arrays meet the native ABI.
                let handle = unsafe {
                    (self.backend.compile_linear_regressor)(
                        key.0,
                        self.features as i32,
                        self.targets as i32,
                        key.1,
                        self.transform,
                        self.coefficients.as_ptr(),
                        self.intercepts
                            .as_ref()
                            .map_or(std::ptr::null(), |values| values.as_ptr()),
                        error_buffer.as_mut_ptr(),
                        error_buffer.len(),
                    )
                };
                &cache
                    .insert((
                        key,
                        DeviceGraph {
                            handle: NonNull::new(handle).ok_or_else(|| {
                                diagnostic("compile LinearRegressor", &error_buffer)
                            })?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let output_bytes = output.byte_size();
        // SAFETY: the validated output and source pointers cover their compiled ports.
        unsafe {
            with_word_output(output.data_ptr_mut::<u8>(), output_bytes, |destination| {
                let status = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    [source.as_ptr().cast()].as_ptr(),
                    [destination.cast()].as_ptr(),
                    error_buffer.as_mut_ptr(),
                    error_buffer.len(),
                );
                if status == 0 {
                    Ok(())
                } else {
                    Err(diagnostic("execute LinearRegressor", &error_buffer))
                }
            })
        }
    }
}
