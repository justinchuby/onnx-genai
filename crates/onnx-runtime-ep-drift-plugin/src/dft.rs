//! FP32 real and complex transforms with GPU radix-2 FFT and Bluestein convolution.

use std::{
    f64::consts::{PI, TAU},
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    dft::{self, DftMode},
};
use rustfft::{FftPlanner, num_complex::Complex64};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile = unsafe extern "C" fn(
    *const i32,
    i32,
    i32,
    *const f32,
    *const f32,
    *const f32,
    *mut c_char,
    usize,
) -> *mut c_void;

pub(super) struct Dft {
    mode: DftMode,
    default_axis: i64,
}

impl Dft {
    pub(super) fn parse(node: &Node, opset: u64, rank: usize) -> Option<Self> {
        let max_inputs = if opset >= 20 { 3 } else { 2 };
        if !node.is_default_domain()
            || node.op_type != "DFT"
            || opset < 17
            || rank < 2
            || !(1..=max_inputs).contains(&node.inputs.len())
            || !matches!(node.inputs.first(), Some(Some(_)))
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node
                .attributes
                .iter()
                .any(|(name, value)| match name.as_str() {
                    "inverse" | "onesided" => false,
                    "axis" if opset < 20 => value.as_int().is_none(),
                    _ => true,
                })
        {
            return None;
        }
        Some(Self {
            mode: DftMode::parse(node).ok()?,
            default_axis: dft::default_axis(node, opset),
        })
    }

    pub(super) fn supports(node: &Node, dtypes: &[DataType]) -> bool {
        dtypes.first() == Some(&DataType::Float32)
            && node.inputs.len() == dtypes.len()
            && node
                .inputs
                .iter()
                .zip(dtypes)
                .enumerate()
                .skip(1)
                .all(|(index, (slot, &dtype))| {
                    slot.is_none()
                        || if index == 1 {
                            dft::is_length_dtype(dtype)
                        } else {
                            dtype == DataType::Int64
                        }
                })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(DftKernel {
            spec: self,
            backend,
            compiled: Mutex::new(None),
        })
    }
}

struct DftKernel {
    spec: Dft,
    backend: Arc<Backend>,
    compiled: Mutex<Option<([i32; 8], DeviceGraph)>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift DFT: {reason}"))
}

fn scalar(view: Option<&TensorView>, name: &str, allow_i32: bool) -> Result<Option<i64>> {
    let Some(view) = view.filter(|view| !view.is_absent()) else {
        return Ok(None);
    };
    if !view.shape.is_empty()
        || !(view.dtype == DataType::Int64 || (allow_i32 && view.dtype == DataType::Int32))
    {
        return Err(failure(format_args!(
            "{name} must be a supported integer scalar"
        )));
    }
    // SAFETY: the validated host scalar has the checked integer dtype.
    Ok(Some(unsafe {
        if view.dtype == DataType::Int32 {
            i64::from(view.data_ptr::<i32>().read_unaligned())
        } else {
            view.data_ptr::<i64>().read_unaligned()
        }
    }))
}

fn checked_elements(extents: &[usize]) -> Result<usize> {
    if extents.contains(&0) {
        return Ok(0);
    }
    extents
        .iter()
        .try_fold(1usize, |count, &extent| count.checked_mul(extent))
        .filter(|&count| count <= (i32::MAX - 3) as usize)
        .ok_or_else(|| failure("tensor geometry exceeds GPU index limits"))
}

#[derive(Default)]
struct BluesteinTables {
    chirp: Vec<[f32; 2]>,
    spectrum: Vec<[f32; 2]>,
}

fn bluestein(length: usize, fft_len: usize, inverse: bool) -> BluesteinTables {
    let mut chirp = Vec::with_capacity(length);
    let mut spectrum = vec![Complex64::default(); fft_len];
    let sign = if inverse { 1.0 } else { -1.0 };
    for j in 0..length {
        // Reduce the argument before converting to float to retain precision for long signals.
        let phase = ((j as u64 * j as u64) % (2 * length as u64)) as f64;
        let (sin, cos) = (sign * PI * phase / length as f64).sin_cos();
        chirp.push([cos as f32, sin as f32]);
        let value = Complex64::new(cos, -sin);
        spectrum[j] = value;
        if j != 0 {
            spectrum[fft_len - j] = value;
        }
    }
    FftPlanner::new()
        .plan_fft_forward(fft_len)
        .process(&mut spectrum);
    BluesteinTables {
        chirp,
        spectrum: spectrum
            .into_iter()
            .map(|v| [v.re as f32, v.im as f32])
            .collect(),
    }
}

impl Kernel for DftKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([signal, controls @ ..], [output]) = (inputs, outputs) else {
            return Err(failure(
                "expected signal, optional scalar controls and one output",
            ));
        };
        if controls.len() > 2
            || signal.dtype != DataType::Float32
            || signal.is_absent()
            || inputs
                .iter()
                .filter(|input| !input.is_absent())
                .any(|input| !input.is_contiguous() || !input.device.is_host_accessible())
            || output.dtype != DataType::Float32
            || output.is_absent()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "expected dense host FP32 signal/output and host integer controls",
            ));
        }
        for input in inputs.iter().filter(|input| !input.is_absent()) {
            input.validate()?;
        }
        output.validate()?;
        let Some((&components, signal_shape)) = signal.shape.split_last() else {
            return Err(failure(
                "expected a signal axis and trailing real/imag dimension",
            ));
        };
        let mode = self.spec.mode;
        mode.validate_components(components)
            .map_err(EpError::KernelFailed)?;
        let axis = scalar(controls.get(1), "axis", false)?.unwrap_or(self.spec.default_axis);
        let axis = dft::normalize_axis(axis, signal.shape.len()).map_err(EpError::KernelFailed)?;
        let signal_length = signal_shape[axis];
        let length = match scalar(controls.first(), "dft_length", true)? {
            Some(length) => dft::explicit_length(length),
            None => mode.default_length(signal_length),
        }
        .map_err(EpError::KernelFailed)?;
        let mut expected = signal.shape.to_vec();
        expected[axis] = mode.output_length(length);
        *expected.last_mut().expect("trailing component dimension") = mode.output_components();
        if output.shape != expected {
            return Err(failure(format_args!(
                "output shape {:?}, expected {expected:?}",
                output.shape
            )));
        }
        if expected.contains(&0) {
            return Ok(());
        }
        checked_elements(signal.shape)?;
        checked_elements(output.shape)?;
        let outer = checked_elements(&signal_shape[..axis])?;
        let inner = checked_elements(&signal_shape[axis + 1..])?;
        let fft_len = if length.is_power_of_two() {
            length
        } else {
            length
                .checked_mul(2)
                .and_then(|n| (n - 1).checked_next_power_of_two())
                .ok_or_else(|| {
                    failure("Bluestein convolution length exceeds addressable storage")
                })?
        };
        checked_elements(&[outer, inner, fft_len, 2])?;
        let key = [
            outer,
            inner,
            signal_length,
            components,
            length,
            mode.output_length(length),
            mode.output_components(),
            fft_len,
        ]
        .map(|n| n as i32);
        let mut error = [0; 1024];
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                let twiddles: Vec<_> = (0..(fft_len / 2).max(1))
                    .map(|k| {
                        let (sin, cos) = (TAU * k as f64 / fft_len as f64).sin_cos();
                        [cos as f32, sin as f32]
                    })
                    .collect();
                let tables = if fft_len == length {
                    BluesteinTables::default()
                } else {
                    bluestein(length, fft_len, mode.inverse())
                };
                // SAFETY: dimensions fit the checked geometry and the table buffers live through compilation.
                let handle = unsafe {
                    (self.backend.compile_dft)(
                        key.as_ptr(),
                        i32::from(mode.inverse()),
                        i32::from(mode == DftMode::RealInverse),
                        twiddles.as_ptr().cast(),
                        tables.chirp.as_ptr().cast(),
                        tables.spectrum.as_ptr().cast(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        key,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile DFT", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let zero = 0.0f32;
        let source = if signal_length == 0 {
            &raw const zero
        } else {
            signal.data_ptr::<f32>()
        };
        let destination = output.data_ptr_mut::<f32>();
        if !source.is_aligned() || !destination.is_aligned() {
            return Err(failure("FP32 signal and output must be naturally aligned"));
        }
        // SAFETY: both buffers span the compiled ports for the synchronous device call.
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
            return Err(diagnostic("execute DFT", &error));
        }
        Ok(())
    }
}
