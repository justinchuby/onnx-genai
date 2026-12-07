//! Shared Drift plan cache and coefficient tables for DFT and STFT.

use std::{
    f64::consts::{PI, TAU},
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Result, TensorMut, TensorView};
use onnx_runtime_ir::dft::DftMode;
use rustfft::{FftPlanner, num_complex::Complex64};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile = unsafe extern "C" fn(
    *const i32,
    *const i32,
    i32,
    i32,
    *const f32,
    *const f32,
    *const f32,
    *mut c_char,
    usize,
) -> *mut c_void;

pub(super) struct Transform {
    pub outer: usize,
    pub inner: usize,
    pub signal_length: usize,
    pub components: usize,
    pub length: usize,
}

pub(super) struct Framing {
    pub frames: usize,
    pub step: usize,
}

type WorkspaceKey = ([i32; 8], [i32; 3]);

pub(super) struct Fourier {
    mode: DftMode,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(WorkspaceKey, DeviceGraph)>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift Fourier transform: {reason}"))
}

pub(super) fn checked_elements(extents: &[usize]) -> Result<usize> {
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

impl Fourier {
    pub(super) fn new(mode: DftMode, backend: Arc<Backend>) -> Self {
        Self {
            mode,
            backend,
            compiled: Mutex::new(None),
        }
    }

    pub(super) fn run(
        &self,
        transform: Transform,
        framing: Option<Framing>,
        signal: &TensorView,
        window: Option<&TensorView>,
        output: &mut TensorMut,
    ) -> Result<()> {
        let Transform {
            outer,
            inner,
            signal_length,
            components,
            length,
        } = transform;
        let mode = self.mode;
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
        let framing_key = framing.map_or([0; 3], |framing| {
            [
                framing.frames as i32,
                if framing.frames == 1 {
                    1
                } else {
                    framing.step as i32
                },
                i32::from(window.is_some()),
            ]
        });
        let cache_key = (key, framing_key);
        let mut error = [0; 1024];
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == cache_key => graph,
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
                    (self.backend.compile_fourier)(
                        key.as_ptr(),
                        framing_key.as_ptr(),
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
                        cache_key,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile Fourier transform", &error))?,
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
        let sources = [
            source.cast(),
            window.map_or(std::ptr::null(), |w| w.data_ptr::<f32>().cast()),
        ];
        if window.is_some_and(|w| !w.data_ptr::<f32>().is_aligned()) {
            return Err(failure("FP32 window must be naturally aligned"));
        }
        // SAFETY: the present source buffers and output span the compiled ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                sources.as_ptr(),
                [destination.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute Fourier transform", &error));
        }
        Ok(())
    }
}
