use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{
    EpError, Kernel, Result, TensorMut, TensorView,
    rnn::{self, CellKind, Config, Geometry},
};
use onnx_runtime_ir::{DataType, Node, Shape};

use super::{Backend, DeviceGraph, as_static_shape, diagnostic};

#[repr(C)]
#[derive(Clone, Copy)]
struct Activation {
    kind: i32,
    alpha: f32,
    beta: f32,
}

#[repr(C)]
pub(super) struct Descriptor {
    cell: i32,
    time: i32,
    batch: i32,
    input: i32,
    hidden: i32,
    directions: i32,
    batch_first: i32,
    reverse_first: i32,
    linear_before_reset: i32,
    input_forget: i32,
    clip: f32,
    inputs: u32,
    outputs: u32,
    activations: [[Activation; 3]; 2],
}

pub(super) type Compile =
    unsafe extern "C" fn(*const Descriptor, *mut c_char, usize) -> *mut c_void;

fn failure(cell: CellKind, reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {}: {reason}", cell.name()))
}

fn plan(config: &Config, g: &Geometry, inputs: u32, outputs: u32) -> Result<Descriptor> {
    let gate_cols = g.hidden.checked_mul(config.cell.gates());
    let limit = (i32::MAX - 3) as usize;
    let checked = |shape: &[usize]| {
        shape.iter().try_fold(1usize, |product, &dim| {
            product.checked_mul(dim).filter(|&value| value <= limit)
        })
    };
    let dimensions_fit = [g.time, g.batch, g.input, g.hidden]
        .into_iter()
        .all(|dim| dim <= limit);
    let inputs_fit = config
        .input_shapes(g)?
        .iter()
        .enumerate()
        .filter(|&(slot, _)| inputs & (1 << slot) != 0)
        .all(|(_, shape)| checked(shape).is_some());
    if !dimensions_fit
        || !inputs_fit
        || (outputs & 1 != 0 && checked(&g.sequence_shape()).is_none())
        || checked(&g.state_shape()).is_none()
        || gate_cols.is_none_or(|cols| checked(&[g.time, g.batch, cols]).is_none())
    {
        return Err(failure(
            config.cell,
            "dimensions exceed GPU addressing limits; reduce sequence, batch, or hidden size",
        ));
    }
    Ok(Descriptor {
        cell: config.cell as i32,
        time: g.time as i32,
        batch: g.batch as i32,
        input: g.input as i32,
        hidden: g.hidden as i32,
        directions: g.directions as i32,
        batch_first: i32::from(g.batch_first),
        reverse_first: i32::from(config.reverse_first),
        linear_before_reset: i32::from(config.linear_before_reset),
        input_forget: i32::from(config.input_forget),
        clip: config.clip.unwrap_or(-1.0),
        inputs,
        outputs,
        activations: std::array::from_fn(|direction| {
            std::array::from_fn(|slot| {
                let activation = config.activation(direction, slot);
                Activation {
                    kind: activation.kind as i32,
                    alpha: activation.alpha,
                    beta: activation.beta,
                }
            })
        }),
    })
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType], opset: u64) -> Result<()> {
    let config = Config::parse(node)?;
    // Revision 14 added the layout attribute without changing the recurrence.
    if opset < 7 || dtypes.first() != Some(&DataType::Float32) {
        return Err(failure(
            config.cell,
            "requires opset 7 or later and FP32 operands",
        ));
    }
    if opset < 14 && (node.attr("layout").is_some() || node.attr("hidden_size").is_none()) {
        return Err(failure(
            config.cell,
            "opsets 7–13 require hidden_size and use implicit time-first layout; remove the layout attribute or use opset 14 or later",
        ));
    }
    config.validate_types(dtypes.iter().copied())?;
    if shapes.len() != node.inputs.len() || dtypes.len() != node.inputs.len() {
        return Err(failure(
            config.cell,
            "input metadata must describe every ONNX input slot",
        ));
    }
    if node.outputs.len() > config.cell.outputs() || !node.outputs.iter().any(Option::is_some) {
        return Err(failure(
            config.cell,
            "requires a valid requested sequence or state output",
        ));
    }
    if let Some(concrete) = shapes
        .iter()
        .map(|shape| as_static_shape(shape))
        .collect::<Option<Vec<_>>>()
    {
        let geometry = config.geometry(&concrete[0], &concrete[2])?;
        let expected = config.input_shapes(&geometry)?;
        for (slot, (input, actual)) in node.inputs.iter().zip(&concrete).enumerate() {
            if input.is_some() && *actual != expected[slot] {
                return Err(failure(
                    config.cell,
                    format_args!(
                        "input {slot} has shape {actual:?}; expected {:?}",
                        expected[slot]
                    ),
                ));
            }
        }
        let inputs = mask(node.inputs.iter().map(Option::is_some));
        let outputs = mask(node.outputs.iter().map(Option::is_some));
        plan(&config, &geometry, inputs, outputs)?;
    }
    Ok(())
}

fn mask(presence: impl IntoIterator<Item = bool>) -> u32 {
    presence
        .into_iter()
        .enumerate()
        .fold(0, |mask, (slot, present)| {
            mask | (u32::from(present) << slot)
        })
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(RecurrentKernel {
        config: Config::parse(node)?,
        backend,
        compiled: Mutex::new(None),
    }))
}

struct RecurrentKernel {
    config: Config,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Descriptor, DeviceGraph)>>,
}

impl Kernel for RecurrentKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let geometry = self.config.validate(inputs, outputs)?;
        let cell = self.config.cell;
        if inputs[0].dtype != DataType::Float32 {
            return Err(failure(cell, "requires FP32 floating-point operands"));
        }
        for (slot, input) in inputs
            .iter()
            .enumerate()
            .filter(|(_, input)| !input.is_absent())
        {
            if !input.device.is_host_accessible() || !input.is_contiguous() {
                return Err(failure(
                    cell,
                    format_args!("input {slot} must be contiguous host-accessible storage"),
                ));
            }
            input.validate()?;
            if !input.shape.contains(&0) && !input.data_ptr::<u32>().is_aligned() {
                return Err(failure(
                    cell,
                    format_args!("input {slot} is not naturally aligned"),
                ));
            }
        }
        if let Some(lengths) = inputs.get(4).filter(|lengths| !lengths.is_absent()) {
            for batch in 0..geometry.batch {
                // SAFETY: validation established a naturally aligned dense [batch] INT32 array.
                let length = unsafe { *lengths.data_ptr::<i32>().add(batch) };
                rnn::sequence_length(geometry.time, batch, length).map_err(|_| {
                    failure(
                        cell,
                        format_args!(
                            "sequence_lens[{batch}] is {length}; expected 0..={}",
                            geometry.time
                        ),
                    )
                })?;
            }
        }

        let mut destinations = Vec::new();
        let mut output_slots = 0u32;
        for (slot, output) in outputs
            .iter_mut()
            .enumerate()
            .filter(|(_, output)| !output.is_absent())
        {
            if !output.device.is_host_accessible() || !output.is_contiguous() {
                return Err(failure(
                    cell,
                    format_args!("output {slot} must be contiguous host-accessible storage"),
                ));
            }
            output.validate()?;
            if !output.shape.contains(&0) {
                let pointer = output.data_ptr_mut::<f32>();
                if !pointer.is_aligned() {
                    return Err(failure(
                        cell,
                        format_args!("output {slot} is not naturally aligned"),
                    ));
                }
                output_slots |= 1 << slot;
                destinations.push(pointer.cast());
            }
        }
        if output_slots == 0 {
            return Ok(());
        }

        let mut input_slots = 0u32;
        let mut sources = Vec::new();
        if geometry.time != 0 {
            for (slot, input) in inputs
                .iter()
                .enumerate()
                .filter(|(_, input)| !input.is_absent() && !input.shape.contains(&0))
            {
                input_slots |= 1 << slot;
                sources.push(input.data_ptr::<u32>().cast());
            }
        }
        let dummy = 0i32;
        if sources.is_empty() {
            sources.push((&raw const dummy).cast());
        }

        let descriptor = plan(&self.config, &geometry, input_slots, output_slots)?;
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| failure(cell, "compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match compiled.as_ref() {
            Some((previous, graph))
                if previous.time == descriptor.time
                    && previous.batch == descriptor.batch
                    && previous.input == descriptor.input
                    && previous.hidden == descriptor.hidden
                    && previous.inputs == descriptor.inputs
                    && previous.outputs == descriptor.outputs =>
            {
                graph
            }
            _ => {
                // SAFETY: descriptor has checked tensor geometry and remains live during compilation.
                let handle = unsafe {
                    (self.backend.compile_recurrent)(&descriptor, error.as_mut_ptr(), error.len())
                };
                &compiled
                    .insert((
                        descriptor,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile recurrent graph", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: validated dense I/O stays live and matches the compiled ports.
        let result = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                sources.as_ptr(),
                destinations.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if result != 0 {
            return Err(diagnostic("execute recurrent graph", &error));
        }
        Ok(())
    }
}
