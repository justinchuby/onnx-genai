//! GPU deformable convolution over ONNX NCHW tensors.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, Shape,
    deform_conv::{self, Attributes, Geometry, INPUTS},
};

use super::{
    Backend, DeviceGraph, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type Compile =
    unsafe extern "C" fn(*const Descriptor, *mut c_char, usize) -> *mut c_void;

#[repr(C)]
#[derive(PartialEq, Eq)]
pub(super) struct Descriptor {
    batch: i32,
    input_channels: i32,
    output_channels: i32,
    groups: i32,
    offset_groups: i32,
    input: [i32; 2],
    output: [i32; 2],
    kernel: [i32; 2],
    strides: [i32; 2],
    dilations: [i32; 2],
    pads: [i32; 2],
    has_bias: i32,
    has_mask: i32,
    storage: i32,
}

pub(super) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "DeformConv"
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift DeformConv: {reason}"))
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

pub(super) fn validate(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    dtypes: &[DataType],
) -> Result<()> {
    if opset < 19 || !matches!(node.outputs.as_slice(), [Some(_)]) {
        return Err(failure(
            "provide DeformConv opset 19 or newer with one output",
        ));
    }
    if node.attributes.keys().any(|key| {
        !matches!(
            key.as_str(),
            "group" | "offset_group" | "kernel_shape" | "strides" | "dilations" | "pads"
        )
    }) {
        return Err(failure(
            "remove attributes outside the standard DeformConv schema",
        ));
    }
    for (i, slot) in node.inputs.iter().enumerate() {
        if slot.is_none() {
            continue;
        }
        let rank = if i == 3 { 1 } else { 4 };
        if dtypes.get(i).copied().and_then(storage).is_none()
            || shapes.get(i).is_none_or(|shape| shape.len() != rank)
        {
            return Err(failure(format_args!(
                "bind {} as a rank-{rank} FP32, FP16, or BF16 tensor",
                INPUTS.get(i).unwrap_or(&"unexpected input")
            )));
        }
    }
    deform_conv::validate_claim(node, opset, shapes, dtypes).map_err(failure)
}

pub(super) fn prepare(node: &Node, opset: u64, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(DeformConv {
        attrs: Attributes::parse(node).map_err(failure)?,
        opset,
        backend,
        graph: Mutex::new(None),
    }))
}

struct DeformConv {
    attrs: Attributes,
    opset: u64,
    backend: Arc<Backend>,
    graph: Mutex<Option<(Descriptor, DeviceGraph)>>,
}

impl DeformConv {
    fn descriptor(
        &self,
        g: &Geometry,
        has_bias: bool,
        has_mask: bool,
        storage: i32,
    ) -> Result<Descriptor> {
        let [y, x] = g.axes.as_slice() else {
            return Err(failure("bind rank-4 NCHW inputs for 2-D interpolation"));
        };
        let index = |value: usize| {
            i32::try_from(value).map_err(|_| failure("geometry exceeds signed GPU indexing limits"))
        };
        let pair = |y, x| Ok::<_, EpError>([index(y)?, index(x)?]);
        Ok(Descriptor {
            batch: index(g.output[0])?,
            input_channels: index(g.input_channels)?,
            output_channels: index(g.output[1])?,
            groups: index(self.attrs.group)?,
            offset_groups: index(self.attrs.offset_group)?,
            input: pair(y.input, x.input)?,
            output: pair(y.output, x.output)?,
            kernel: pair(y.kernel, x.kernel)?,
            strides: pair(y.stride, x.stride)?,
            dilations: pair(y.dilation, x.dilation)?,
            pads: pair(y.pad, x.pad)?,
            has_bias: i32::from(has_bias),
            has_mask: i32::from(has_mask),
            storage,
        })
    }
}

impl Kernel for DeformConv {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [output] = outputs else {
            return Err(failure("bind one output tensor"));
        };
        let slots = std::array::from_fn(|i| inputs.get(i).filter(|input| !input.is_absent()));
        let storage = storage(output.dtype)
            .ok_or_else(|| failure("bind matching FP32, FP16, or BF16 input and output tensors"))?;
        deform_conv::validate_types(
            self.opset,
            slots.map(|input| input.map(|input| input.dtype)),
            Some(output.dtype),
        )
        .map_err(failure)?;
        let g = self
            .attrs
            .resolve(slots.map(|input| input.map(|input| input.shape)))
            .map_err(failure)?;
        if g.axes.len() != 2
            || output.shape != g.output
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || output.is_absent()
        {
            return Err(failure(format_args!(
                "bind a dense host {:?} output of shape {:?} for a 2-D convolution",
                output.dtype, g.output
            )));
        }
        let elements = output.validate()?;
        if elements == 0 {
            return Ok(());
        }
        if elements > (i32::MAX - 3) as usize {
            return Err(failure("output exceeds signed GPU indexing limits"));
        }
        let mut source = Vec::with_capacity(inputs.len());
        for (slot, input) in slots.into_iter().enumerate() {
            let Some(input) = input else { continue };
            if !input.is_contiguous() || !input.device.device_type.is_host_accessible() {
                return Err(failure(format_args!(
                    "bind {} as a dense host tensor",
                    INPUTS[slot]
                )));
            }
            let elements = input.validate()?;
            if elements > (i32::MAX - 3) as usize {
                return Err(failure(format_args!(
                    "{} exceeds signed GPU indexing limits",
                    INPUTS[slot]
                )));
            }
            let bytes = if elements == 0 {
                &[]
            } else {
                // SAFETY: the validated host view covers these dense bytes.
                unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) }
            };
            source.push(WordInput::new(bytes));
        }
        let pointers: Vec<_> = source.iter().map(|buffer| buffer.as_ptr().cast()).collect();
        let descriptor = self.descriptor(&g, slots[3].is_some(), slots[4].is_some(), storage)?;
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| failure("compiled graph lock was poisoned; recreate the session"))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == descriptor => graph,
            _ => {
                // SAFETY: the descriptor and diagnostic storage are valid during this call.
                let handle = unsafe {
                    (self.backend.compile_deform_conv)(&descriptor, error.as_mut_ptr(), error.len())
                };
                &cache
                    .insert((
                        descriptor,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile DeformConv", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let output_bytes = output.byte_size();
        // SAFETY: each word buffer covers the graph's validated port, and the
        // output view gives this synchronous call separate writable storage.
        unsafe {
            with_word_output(output.data_ptr_mut::<u8>(), output_bytes, |destination| {
                let status = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    pointers.as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if status != 0 {
                    return Err(diagnostic("execute DeformConv", &error));
                }
                Ok(())
            })
        }
    }
}
