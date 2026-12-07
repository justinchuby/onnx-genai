//! Resolve ONNX sampling geometry on the host and interpolate dense FP32 tensors on GPU.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ep_cpu::{ResizeFactory, ResizeKernel, ResizeSamplingTables};
use onnx_runtime_ir::{DataType, Node};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile =
    unsafe extern "C" fn(i32, i32, i32, i32, i32, f32, *mut c_char, usize) -> *mut c_void;

pub(super) fn parse(node: &Node, opset: u64, rank: usize) -> Option<ResizeKernel> {
    if !node.is_default_domain()
        || node.op_type != "Resize"
        || !(1..=4).contains(&rank)
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || !matches!(node.inputs.first(), Some(Some(_)))
        || node
            .attr("antialias")
            .is_some_and(|value| value.as_int() != Some(0))
    {
        return None;
    }
    let version = match opset {
        0..=9 => return None,
        10 if matches!(node.inputs.as_slice(), [Some(_), Some(_)]) => 10,
        10 => return None,
        _ if (3..=4).contains(&node.inputs.len()) => 11,
        _ => return None,
    };
    ResizeFactory {
        since_version: version,
    }
    .parse(node)
    .ok()
}

pub(super) fn supports(node: &Node, dtypes: &[DataType], opset: u64) -> bool {
    if dtypes.first() != Some(&DataType::Float32) || dtypes.len() != node.inputs.len() {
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

pub(super) fn prepare(plan: ResizeKernel, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(DriftResize {
        plan,
        backend,
        compiled: Mutex::new(None),
    })
}

struct DriftResize {
    plan: ResizeKernel,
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
        if data.dtype != DataType::Float32
            || output.dtype != DataType::Float32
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
                "expected dense host FP32 input/output and host shape controls",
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
        let plan = self.plan.sampling_tables(inputs, output.shape)?;
        if output_count == 0 {
            return Ok(());
        }
        let words = pack_tables(&plan, data.shape, output.shape)?;
        let key = [
            input_count,
            output_count,
            words.len() as i32,
            data.shape.len() as i32,
            i32::from(plan.nearest),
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
        let source = data.data_ptr::<f32>();
        let destination = output.data_ptr_mut::<f32>();
        if !source.is_aligned() || !destination.is_aligned() {
            return Err(failure(
                "FP32 input/output buffers must be naturally aligned",
            ));
        }
        // SAFETY: checked buffers span the compiled ports for the synchronous call.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [source.cast(), words.as_ptr().cast()].as_ptr(),
                [destination.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute Resize", &error));
        }
        Ok(())
    }
}
