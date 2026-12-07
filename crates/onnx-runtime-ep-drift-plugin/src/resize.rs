//! Resolve ONNX sampling geometry on the host and sample dense float tensors on GPU.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{DevicePtr, EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ep_cpu::{ResizeFactory, ResizeKernel, ResizeSamplingTables};
use onnx_runtime_ir::{Attribute, DataType, DeviceId, Node};

use super::{Backend, DeviceGraph, diagnostic, word_buffer::with_word_buffers};

pub(super) type Compile =
    unsafe extern "C" fn(i32, i32, i32, i32, i32, f32, *mut c_char, usize) -> *mut c_void;

pub(super) struct Sampling {
    resize: ResizeKernel,
    attribute_scales: Option<Vec<f32>>,
    upsample: bool,
}

pub(super) fn is_sampling(node: &Node) -> bool {
    node.is_default_domain() && matches!(node.op_type.as_str(), "Resize" | "Upsample")
}

pub(super) fn parse(node: &Node, opset: u64, rank: usize) -> Option<Sampling> {
    if !node.is_default_domain()
        || !(1..=4).contains(&rank)
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || !matches!(node.inputs.first(), Some(Some(_)))
        || node
            .attr("antialias")
            .is_some_and(|value| value.as_int() != Some(0))
    {
        return None;
    }
    if node.op_type == "Upsample" {
        let mut normalized = node.clone();
        let mode = match node.attr("mode") {
            None => "nearest",
            Some(mode) => mode.as_str()?,
        };
        let (mode, attribute_scales, allowed) = match opset {
            1..=6 if node.inputs.len() == 1 && rank == 4 => {
                let height = node.attr("height_scale")?.as_float()?;
                let width = node.attr("width_scale")?.as_float()?;
                let mode = match mode {
                    "bilinear" => "linear",
                    "nearest" => "nearest",
                    _ => return None,
                };
                (
                    mode,
                    Some(vec![1.0, 1.0, height, width]),
                    &["height_scale", "width_scale"][..],
                )
            }
            7..=8 if node.inputs.len() == 1 => {
                let Attribute::Floats(scales) = node.attr("scales")? else {
                    return None;
                };
                (mode, Some(scales.clone()), &["scales"][..])
            }
            9 if matches!(node.inputs.as_slice(), [Some(_), Some(_)]) => (mode, None, &[][..]),
            _ => return None,
        };
        if !matches!(mode, "nearest" | "linear")
            || node
                .attributes
                .keys()
                .any(|name| name != "mode" && !allowed.contains(&name.as_str()))
            || attribute_scales.as_ref().is_some_and(|scales| {
                scales.len() != rank
                    || scales
                        .iter()
                        .any(|scale| !scale.is_finite() || *scale < 1.0)
            })
        {
            return None;
        }
        normalized.attributes.clear();
        normalized
            .attributes
            .insert("mode".into(), Attribute::String(mode.into()));
        return Some(Sampling {
            resize: ResizeFactory { since_version: 10 }
                .parse(&normalized)
                .ok()?,
            attribute_scales,
            upsample: true,
        });
    }
    let version = match opset {
        0..=9 => return None,
        10 if matches!(node.inputs.as_slice(), [Some(_), Some(_)]) => 10,
        10 => return None,
        _ if (3..=4).contains(&node.inputs.len()) => 11,
        _ => return None,
    };
    let resize = ResizeFactory {
        since_version: version,
    }
    .parse(node)
    .ok()?;
    Some(Sampling {
        resize,
        attribute_scales: None,
        upsample: false,
    })
}

pub(super) fn supports(node: &Node, dtypes: &[DataType], opset: u64) -> bool {
    if dtypes.first().copied().and_then(storage_mode).is_none() || dtypes.len() != node.inputs.len()
    {
        return false;
    }
    dtypes.iter().enumerate().skip(1).all(|(slot, &dtype)| {
        node.inputs[slot].is_none()
            || dtype
                == if opset >= 11 && slot == 3 {
                    DataType::Int64
                } else {
                    DataType::Float32
                }
    })
}

fn storage_mode(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

pub(super) fn prepare(plan: Sampling, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(DriftResize {
        plan,
        backend,
        compiled: Mutex::new(None),
    })
}

struct DriftResize {
    plan: Sampling,
    backend: Arc<Backend>,
    compiled: Mutex<Option<([i32; 5], DeviceGraph)>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift Resize: {reason}"))
}

fn gpu_count(values: &[usize]) -> Result<i32> {
    values
        .iter()
        .try_fold(1usize, |count, &n| count.checked_mul(n))
        .filter(|&n| n <= (i32::MAX - 3) as usize)
        .map(|n| n as i32)
        .ok_or_else(|| failure("tensor exceeds GPU index limits"))
}

fn pack_tables(
    plan: &ResizeSamplingTables,
    source: &[usize],
    destination: &[usize],
) -> Result<Vec<i32>> {
    let rank = source.len();
    let mut words = vec![0; rank * 4];
    let mut stride = 1;
    for axis in (0..rank).rev() {
        let entries = &plan.sample_maps[axis];
        let outside = &plan.outside_maps[axis];
        let identity = source[axis] == destination[axis]
            && !outside.iter().any(|&value| value)
            && entries
                .iter()
                .enumerate()
                .all(|(index, map)| map.as_slice() == [(index, 1.0)]);
        let base = (words.len() / 4) as i32;
        words[axis * 4..axis * 4 + 4].copy_from_slice(&[
            destination[axis] as i32,
            stride,
            base,
            i32::from(identity),
        ]);
        stride *= source[axis] as i32;
        if identity {
            continue;
        }
        // Three int4 words per destination coordinate: count, four source offsets,
        // then four IEEE FP32 weights. A zero count selects extrapolation.
        if entries.len() > (i32::MAX as usize - 3 - words.len()) / 12 {
            return Err(failure("sampling metadata exceeds GPU index limits"));
        }
        for (samples, &outside) in entries.iter().zip(outside) {
            let mut record = [0i32; 12];
            if !outside {
                record[0] = samples.len() as i32;
                for (tap, &(index, weight)) in samples.iter().enumerate() {
                    record[tap + 1] = index as i32;
                    record[tap + 8] = (weight as f32).to_bits() as i32;
                }
            }
            words.extend_from_slice(&record);
        }
    }
    Ok(words)
}

impl Kernel for DriftResize {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let (Some(data), [output]) = (inputs.first(), outputs) else {
            return Err(failure("expected X, Resize geometry and one output"));
        };
        let storage = storage_mode(data.dtype)
            .ok_or_else(|| failure("X must be a supported FP32, FP16 or BF16 tensor"))?;
        if output.dtype != data.dtype
            || data.is_absent()
            || output.is_absent()
            || inputs
                .iter()
                .filter(|input| !input.is_absent())
                .any(|input| !input.device.is_host_accessible() || !input.is_contiguous())
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
        {
            return Err(failure(
                "expected dense host input/output with matching dtype and host shape controls",
            ));
        }
        if !(1..=4).contains(&data.shape.len()) {
            return Err(failure("X must have rank 1 through 4"));
        }
        for input in inputs.iter().filter(|input| !input.is_absent()) {
            input.validate()?;
        }
        output.validate()?;
        let input_count = gpu_count(data.shape)?;
        // Validate the output product before allocating the per-axis host tables.
        let output_count = gpu_count(output.shape)?;
        let controls = [self.plan.attribute_scales.as_ref().map_or(0, Vec::len)];
        let with_attributes;
        let inputs = if let Some(scales) = &self.plan.attribute_scales {
            with_attributes = [
                *data,
                TensorView::new(
                    DevicePtr(scales.as_ptr().cast()),
                    DataType::Float32,
                    &controls,
                    &[1],
                    DeviceId::cpu(),
                ),
            ];
            &with_attributes[..]
        } else {
            inputs
        };
        if self.plan.upsample {
            let Some(scales) = inputs.get(1) else {
                return Err(failure("Upsample requires its scales input"));
            };
            if scales.is_absent()
                || scales.dtype != DataType::Float32
                || scales.shape != [data.shape.len()]
            {
                return Err(failure("Upsample requires one FP32 scale per input axis"));
            }
            // The views above have been validated and are densely host-accessible.
            let values = (0..scales.shape[0])
                .map(|index| unsafe { scales.data_ptr::<f32>().add(index).read_unaligned() });
            if let Some(scale) = values
                .into_iter()
                .find(|scale| !scale.is_finite() || *scale < 1.0)
            {
                return Err(failure(format!(
                    "Upsample scale must be finite and at least 1, got {scale}"
                )));
            }
        }
        let plan = self.plan.resize.sampling_tables(inputs, output.shape)?;
        if output_count == 0 {
            return Ok(());
        }
        let words = pack_tables(&plan, data.shape, output.shape)?;
        let extrapolation_bits = match data.dtype {
            DataType::Float16 if plan.nearest => half::f16::from_f32(plan.extrapolation).to_bits(),
            DataType::BFloat16 if plan.nearest => {
                half::bf16::from_f32(plan.extrapolation).to_bits()
            }
            _ => 0,
        };
        let flags =
            i32::from(plan.nearest) | (storage << 1) | (i32::from(extrapolation_bits) << 16);
        let key = [
            input_count,
            output_count,
            words.len() as i32,
            data.shape.len() as i32,
            flags,
        ];
        let mut error = [0; 1024];
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                // SAFETY: geometry fits the ABI and the diagnostic buffer is live.
                let handle = unsafe {
                    (self.backend.compile_resize)(
                        key[0],
                        key[1],
                        key[2],
                        key[3],
                        key[4],
                        plan.extrapolation,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &compiled
                    .insert((
                        key,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile Resize", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: X has a validated nonempty dense host allocation. The output
        // has a separate validated writable allocation for the synchronous call.
        unsafe {
            let source = std::slice::from_raw_parts(data.data_ptr::<u8>(), data.byte_size());
            with_word_buffers(
                source,
                output.data_ptr_mut::<u8>(),
                output.byte_size(),
                |src, dst| {
                    let status = (graph.backend.run)(
                        graph.handle.as_ptr(),
                        [src.cast(), words.as_ptr().cast()].as_ptr(),
                        [dst.cast()].as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    );
                    if status != 0 {
                        return Err(diagnostic("execute Resize", &error));
                    }
                    Ok(())
                },
            )
        }
    }
}
