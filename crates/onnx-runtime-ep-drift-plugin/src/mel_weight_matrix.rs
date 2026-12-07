//! Prepare mel-band edges on the host and generate their dense filterbank on GPU.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile = unsafe extern "C" fn(i32, i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn matches(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> bool {
    node.is_default_domain()
        && node.op_type == "MelWeightMatrix"
        && opset >= 17
        && matches!(
            node.inputs.as_slice(),
            [Some(_), Some(_), Some(_), Some(_), Some(_)]
        )
        && matches!(node.outputs.as_slice(), [Some(_)])
        && shapes.len() == 5
        && shapes.iter().all(Vec::is_empty)
        && node.attributes.iter().all(|(key, value)| {
            key == "output_datatype"
                && value.as_int() == Some(i64::from(DataType::Float32.to_onnx()))
        })
}

pub(super) fn supports(dtypes: &[DataType]) -> bool {
    matches!(
        dtypes,
        [bins @ (DataType::Int32 | DataType::Int64), dft, rate,
         lower @ (DataType::Float32 | DataType::Float64), upper]
        if bins == dft && bins == rate && lower == upper
    )
}

pub(super) fn prepare(backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(MelKernel {
        backend,
        graph: Mutex::new(None),
    })
}

type Geometry = [i32; 2];

struct MelKernel {
    backend: Arc<Backend>,
    graph: Mutex<Option<(Geometry, DeviceGraph)>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift MelWeightMatrix: {reason}"))
}

impl Kernel for MelKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([bins, dft, rate, lower, upper], [output]) = (inputs, outputs) else {
            return Err(failure(
                "expected five scalar inputs and a single filterbank output",
            ));
        };
        if !supports(&[bins.dtype, dft.dtype, rate.dtype, lower.dtype, upper.dtype])
            || inputs.iter().any(|input| {
                !input.shape.is_empty() || !input.device.is_host_accessible() || input.is_absent()
            })
            || output.dtype != DataType::Float32
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(failure(
                "expected host INT32/INT64 geometry, FP32/FP64 frequency scalars and a dense FP32 output",
            ));
        }
        for input in inputs {
            input.validate()?;
        }
        output.validate()?;
        let integer = |input: &TensorView| {
            // SAFETY: the validated scalar has the checked integer representation.
            unsafe {
                if input.dtype == DataType::Int64 {
                    input.data_ptr::<i64>().read_unaligned()
                } else {
                    i64::from(input.data_ptr::<i32>().read_unaligned())
                }
            }
        };
        let frequency = |input: &TensorView| {
            // SAFETY: the validated scalar has the checked floating representation.
            unsafe {
                if input.dtype == DataType::Float64 {
                    input.data_ptr::<f64>().read_unaligned()
                } else {
                    f64::from(input.data_ptr::<f32>().read_unaligned())
                }
            }
        };
        let (bins, dft, rate) = (integer(bins), integer(dft), integer(rate));
        let (lower, upper) = (frequency(lower), frequency(upper));
        if bins <= 0 || dft <= 0 || rate <= 0 {
            return Err(failure(format_args!(
                "num_mel_bins={bins}, dft_length={dft}, and sample_rate={rate} must be positive"
            )));
        }
        if !lower.is_finite() || !upper.is_finite() || lower < 0.0 || upper <= lower {
            return Err(failure(format_args!(
                "frequency edges must satisfy 0 <= lower < upper, both finite; got {lower} and {upper} Hz"
            )));
        }
        let rows = dft / 2 + 1;
        let elements = rows
            .checked_mul(bins)
            .filter(|&count| count <= i64::from(i32::MAX - 5))
            .ok_or_else(|| failure("filterbank exceeds GPU index limits"))?
            as usize;
        if output.shape != [rows as usize, bins as usize] {
            return Err(failure(
                "output shape does not match dft_length and num_mel_bins",
            ));
        }
        let edge_count = bins + 2;
        let mel = |hz: f64| 2595.0 * (hz / 700.0).ln_1p() / std::f64::consts::LN_10;
        let low_mel = mel(lower);
        let interval = (mel(upper) - low_mel) / edge_count as f64;
        let mut edges = Vec::with_capacity(edge_count as usize);
        for index in 0..edge_count {
            let hz = 700.0
                * (((low_mel + index as f64 * interval) / 2595.0) * std::f64::consts::LN_10)
                    .exp_m1();
            let bin = (((dft as f64 + 1.0) * hz) / rate as f64).floor();
            if !bin.is_finite() || bin < 0.0 || bin > f64::from(i32::MAX) {
                return Err(failure("mel edges exceed the GPU bin range"));
            }
            edges.push(bin as i32);
        }

        let geometry = [rows as i32, bins as i32];
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == geometry => graph,
            _ => {
                // SAFETY: checked dimensions and live diagnostic buffer satisfy the C ABI.
                let handle = unsafe {
                    (self.backend.compile_mel_weight_matrix)(
                        geometry[0],
                        geometry[1],
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        geometry,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile MelWeightMatrix", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let destination = output.data_ptr_mut::<f32>();
        let mut staging = Vec::<f32>::new();
        let pointer = if destination.is_aligned() {
            destination
        } else {
            staging.resize(elements, 0.0);
            staging.as_mut_ptr()
        };
        // SAFETY: the edge table and output cover the two compiled ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [edges.as_ptr().cast()].as_ptr(),
                [pointer.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute MelWeightMatrix", &error));
        }
        if !staging.is_empty() {
            // SAFETY: staging and the validated output have the same logical length.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    staging.as_ptr().cast::<u8>(),
                    destination.cast(),
                    elements * size_of::<f32>(),
                );
            }
        }
        Ok(())
    }
}
