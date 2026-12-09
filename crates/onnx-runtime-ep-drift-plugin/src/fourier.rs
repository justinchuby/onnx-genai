//! Shared Drift plan cache and coefficient tables for DFT and STFT.

use std::{
    f64::consts::{PI, TAU},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Result, TensorMut, TensorView};
use onnx_runtime_ir::dft::DftMode;
use rustfft::{FftPlanner, num_complex::Complex64};

use super::{
    Backend, DeviceGraph, diagnostic,
    packed_codecs::flat_program,
    region::builder::{Api, Builder, Value, word_grid},
};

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
                let handle = compile(
                    &self.backend.builder_api,
                    cache_key,
                    mode,
                    &twiddles,
                    &tables,
                )?;
                &cache
                    .insert((
                        cache_key,
                        DeviceGraph {
                            handle,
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

const LOAD: &str = r#"
  for (int lane = 0; lane < 4; lane += 2) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) continue;
    int complex_index = word / 2;
    int batch = complex_index / args.fft_len;
    int bits = complex_index % args.fft_len;
    int j = 0;
    for (int stage = 0; stage < args.stages; ++stage) {
      j = j * 2 + bits % 2;
      bits /= 2;
    }
    if (j >= args.length) continue;
    int k = j;
    float conjugate = 1.0f;
    if (args.real_inverse != 0 && j > args.length / 2) {
      k = args.length - j;
      conjugate = -1.0f;
    }
    if (k >= args.signal_len) continue;
"#;

const FRAME: &str = r#"
    int source = (batch / args.frames * args.signal_len +
                  (batch % args.frames) * args.frame_step + k) * args.components;
"#;

const INDEX: &str = r#"
    int source = ((batch / args.inner * args.signal_len + k) * args.inner +
                  batch % args.inner) * args.components;
"#;

const READ: &str = r#"
    float4 data = args.signal.Read(0, 0, source / 4);
    float re = data[source % 4];
    float im = 0.0f;
    if (args.components == 2) {
      im = data[source % 4 + 1] * conjugate;
      if (args.real_inverse != 0 && (k == 0 || k * 2 == args.length)) im = 0.0f;
    }
"#;

const WINDOW: &str = r#"
    float weight = args.window.Read(0, 0, j / 4)[j % 4];
    re *= weight;
    im *= weight;
"#;

const PRECHIRP: &str = r#"
    float4 phase = args.chirp.Read(0, 0, j / 2);
    float c = phase[(j % 2) * 2];
    float s = phase[(j % 2) * 2 + 1];
    result[lane] = re * c - im * s;
    result[lane + 1] = re * s + im * c;
"#;

const BUTTERFLY: &str = r#"
  for (int lane = 0; lane < 4; lane += 2) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) continue;
    int index = word / 2;
    int local_index = index % args.half_span;
    int a = index / (2 * args.half_span) * (2 * args.half_span) + local_index;
    int b = a + args.half_span;
    int k = local_index * args.step;
    float4 x = args.input.Read(0, 0, a / 2);
    float4 y = args.input.Read(0, 0, b / 2);
    float4 tw = args.twiddle.Read(0, 0, k / 2);
    float c = tw[(k % 2) * 2];
    float s = tw[(k % 2) * 2 + 1] * args.sign;
    float br = y[(b % 2) * 2];
    float bi = y[(b % 2) * 2 + 1];
    float direction = 1.0f;
    if (index % (2 * args.half_span) >= args.half_span) direction = -1.0f;
    result[lane] = x[(a % 2) * 2] + direction * (br * c - bi * s);
    result[lane + 1] = x[(a % 2) * 2 + 1] + direction * (br * s + bi * c);
  }
"#;

const MULTIPLY: &str = r#"
  for (int lane = 0; lane < 4; lane += 2) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) continue;
    int index = word / 2;
    int bits = index % args.fft_len;
    int k = 0;
    for (int stage = 0; stage < args.stages; ++stage) {
      k = k * 2 + bits % 2;
      bits /= 2;
    }
    int source = index / args.fft_len * args.fft_len + k;
    float4 data = args.input.Read(0, 0, source / 2);
    float4 weights = args.spectrum.Read(0, 0, k / 2);
    float re = data[(source % 2) * 2];
    float im = data[(source % 2) * 2 + 1];
    float c = weights[(k % 2) * 2];
    float s = weights[(k % 2) * 2 + 1];
    result[lane] = re * c - im * s;
    result[lane + 1] = re * s + im * c;
  }
"#;

const STORE: &str = r#"
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) continue;
    int element = word / args.output_components;
    int k = (element / args.inner) % args.output_len;
    int batch = (element / args.inner / args.output_len) * args.inner + element % args.inner;
    int source = batch * args.fft_len + k;
    float4 data = args.input.Read(0, 0, source / 2);
    int part = word % args.output_components;
"#;

const POSTCHIRP: &str = r#"
    float4 phase = args.chirp.Read(0, 0, k / 2);
    float c = phase[(k % 2) * 2];
    float s = phase[(k % 2) * 2 + 1];
    float re = data[(source % 2) * 2];
    float im = data[(source % 2) * 2 + 1];
    float value = re * c - im * s;
    if (part != 0) value = re * s + im * c;
    result[lane] = value * args.scale;
"#;

fn compile(
    api: &Api,
    (geometry, framing): WorkspaceKey,
    mode: DftMode,
    twiddles: &[[f32; 2]],
    tables: &BluesteinTables,
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let [
        outer,
        inner,
        signal_len,
        components,
        length,
        output_len,
        output_components,
        fft_len,
    ] = geometry;
    let [frames, step, windowed] = framing;
    let convolution = fft_len != length;
    let signal_outer = if frames == 0 { outer } else { outer / frames };
    let signal_count = (signal_outer * inner * signal_len * components).max(1);
    let workspace = outer * inner * fft_len * 2;
    let output_count = outer * inner * output_len * output_components;
    let mut builder = Builder::new(api)?;
    let signal = builder.float_input(flat(signal_count))?;
    let mut load_inputs = vec![(c"signal", signal)];
    let mut load = vec![LOAD, if frames == 0 { INDEX } else { FRAME }, READ];
    if windowed != 0 {
        load_inputs.push((c"window", builder.float_input(flat(length))?));
        load.push(WINDOW);
    }
    let chirp = if convolution {
        let chirp = builder.float_constant(flat(2 * length), tables.chirp.as_flattened())?;
        load_inputs.push((c"chirp", chirp));
        load.push(PRECHIRP);
        Some(chirp)
    } else {
        load.push("result[lane] = re; result[lane + 1] = im;\n");
        None
    };
    load.push("}\n");
    let stages = fft_len.trailing_zeros() as i32;
    let params = [
        ("frames", frames),
        ("frame_step", step),
        ("inner", inner),
        ("signal_len", signal_len),
        ("components", components),
        ("length", length),
        ("fft_len", fft_len),
        ("stages", stages),
        ("real_inverse", i32::from(mode == DftMode::RealInverse)),
    ];
    let mut work = stage(&mut builder, &load_inputs, workspace, &load, &params)?;
    let twiddle = builder.float_constant(flat(fft_len.max(2)), twiddles.as_flattened())?;
    let transform = |builder: &mut Builder<'_>, mut input, backward| {
        let butterfly = BUTTERFLY.replace("args.sign", if backward { "1.0f" } else { "-1.0f" });
        for level in 0..stages {
            let half = 1 << level;
            input = stage(
                builder,
                &[(c"input", input), (c"twiddle", twiddle)],
                workspace,
                &[&butterfly],
                &[("half_span", half), ("step", fft_len / (2 * half))],
            )?;
        }
        Ok::<_, EpError>(input)
    };
    work = transform(&mut builder, work, !convolution && mode.inverse())?;
    if convolution {
        let spectrum = builder.float_constant(flat(2 * fft_len), tables.spectrum.as_flattened())?;
        work = stage(
            &mut builder,
            &[(c"input", work), (c"spectrum", spectrum)],
            workspace,
            &[MULTIPLY],
            &[("fft_len", fft_len), ("stages", stages)],
        )?;
        work = transform(&mut builder, work, true)?;
    }
    let divisor = (if convolution { f64::from(fft_len) } else { 1.0 })
        * (if mode.inverse() {
            f64::from(length)
        } else {
            1.0
        });
    let scale = (1.0 / divisor) as f32;
    let scale = format!("ucl::Reinterpret<uint, float>(0x{:08x}u)", scale.to_bits());
    let mut inputs = vec![(c"input", work)];
    let tail = if let Some(chirp) = chirp {
        inputs.push((c"chirp", chirp));
        POSTCHIRP
    } else {
        "result[lane] = data[(source % 2) * 2 + part] * args.scale;\n"
    };
    let store = [STORE, tail, "}\n"].concat().replace("args.scale", &scale);
    let output = stage(
        &mut builder,
        &inputs,
        output_count,
        &[&store],
        &[
            ("inner", inner),
            ("output_len", output_len),
            ("output_components", output_components),
            ("fft_len", fft_len),
        ],
    )?;
    builder.finish(&[output])
}

fn flat(count: i32) -> [i32; 4] {
    [1, 1, 1, count]
}

fn stage(
    builder: &mut Builder<'_>,
    inputs: &[(&std::ffi::CStr, Value)],
    count: i32,
    parts: &[&str],
    params: &[(&str, i32)],
) -> Result<Value> {
    let grid = word_grid(count as usize);
    let mut source = flat_program(grid, &["float4 result = ucl::Init<float4>(0.0f);\n"]);
    for part in parts {
        source.push_str(part);
    }
    source.push_str("args.output.Write(result, 0, 0, slice);\n}\n");
    for &(name, value) in params {
        source = source.replace(&format!("args.{name}"), &value.to_string());
    }
    builder.named_shader_grid(inputs, flat(count), Some(grid), &source)
}
