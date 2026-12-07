//! Routed GPU projections over the original group weight bank.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{
    EpError, Kernel, Result, TensorMut, TensorView,
    packed_routed::{GroupLayout, fail, group_layout, validate},
};
use onnx_runtime_ir::{DataType, Node, Shape, packed_routed::Op};

use super::{
    Backend, DeviceGraph, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type Compile = unsafe extern "C" fn(*const i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "GroupedMatMul"
}

fn operation(node: &Node, opset: u64) -> Result<Op> {
    if opset < 29
        || !matches!(
            node.inputs.as_slice(),
            [Some(_), Some(_), Some(_)] | [Some(_), Some(_), Some(_), _]
        )
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || node.attributes.keys().any(|key| key != "transB")
    {
        return Err(EpError::KernelFailed(
            "ML Drift GroupedMatMul: use opset 29 or later, with X, weights, group_indices, optional bias and one output".into()
        ));
    }
    Op::from_node(node).map_err(EpError::KernelFailed)
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

pub(super) fn admit(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let op = operation(node, opset)?;
    op.validate_dtypes(dtypes).map_err(EpError::KernelFailed)?;
    if dtypes.first().copied().and_then(storage).is_none() {
        return Err(fail(
            op,
            "bind FP32, FP16 or BF16 inputs for the Drift GPU projection",
        ));
    }
    for (index, (name, rank)) in [("X", 2), ("weights", 3), ("group_indices", 2), ("bias", 2)]
        .into_iter()
        .enumerate()
    {
        if node.inputs.get(index).is_some_and(Option::is_some)
            && shapes.get(index).is_none_or(|shape| shape.len() != rank)
        {
            return Err(fail(op, format_args!("{name} must have rank {rank}")));
        }
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, opset: u64, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(GroupedMatMul {
        op: operation(node, opset)?,
        backend,
        compiled: Mutex::new(None),
    }))
}

const MAX_ELEMENTS: usize = (i32::MAX - 3) as usize;

struct GroupedMatMul {
    op: Op,
    backend: Arc<Backend>,
    compiled: Mutex<Option<([i32; 8], DeviceGraph)>>,
}

impl GroupedMatMul {
    fn input_bytes<'a>(&self, input: &'a TensorView, name: &str) -> Result<&'a [u8]> {
        if !input.is_contiguous() || !input.device.is_host_accessible() {
            return Err(fail(
                self.op,
                format_args!("bind {name} as a dense host-accessible tensor"),
            ));
        }
        let count = input.validate()?;
        if count == 0 {
            return Ok(&[]);
        }
        if count > MAX_ELEMENTS || input.byte_size() > isize::MAX as usize {
            return Err(fail(
                self.op,
                format_args!("{name} exceeds signed GPU indexing limits"),
            ));
        }
        // SAFETY: tensor validation and the dense host layout cover all the borrowed bytes.
        Ok(unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) })
    }

    fn routes(&self, input: &TensorView, layout: GroupLayout) -> Result<Vec<i32>> {
        let bytes = self.input_bytes(input, "group_indices")?;
        let mut routes = Vec::new();
        if layout.lanes != 0 {
            routes.try_reserve_exact(layout.routes).map_err(|error| {
                fail(
                    self.op,
                    format_args!("cannot allocate group index buffer: {error}"),
                )
            })?;
        }
        for (index, word) in bytes.chunks_exact(input.dtype.byte_size()).enumerate() {
            let route = match input.dtype {
                DataType::Int32 => {
                    i64::from(i32::from_ne_bytes(word.try_into().expect("one INT32")))
                }
                DataType::Int64 => i64::from_ne_bytes(word.try_into().expect("one INT64")),
                _ => return Err(fail(self.op, "group_indices must be INT32 or INT64")),
            };
            let valid = usize::try_from(route)
                .ok()
                .filter(|&route| route < layout.groups)
                .ok_or_else(|| {
                    fail(
                        self.op,
                        format_args!(
                            "group_indices[{index}] is {route}; select a group in [0, {})",
                            layout.groups,
                        ),
                    )
                })?;
            if layout.lanes != 0 {
                // The descriptor checks that all admissible groups fit i32.
                routes.push(valid as i32);
            }
        }
        Ok(routes)
    }

    fn geometry(&self, layout: GroupLayout, storage: i32) -> Result<[i32; 8]> {
        let geometry = [
            layout.k,
            layout.n,
            layout.groups,
            layout.selections,
            layout.routes,
        ];
        if layout.lanes > MAX_ELEMENTS || geometry.iter().any(|&dim| dim > MAX_ELEMENTS) {
            return Err(fail(
                self.op,
                "projection dimensions exceed signed GPU indexing limits",
            ));
        }
        Ok([
            layout.k as i32,
            layout.n as i32,
            layout.groups as i32,
            layout.selections as i32,
            layout.routes as i32,
            i32::from(layout.transposed),
            i32::from(layout.bias),
            storage,
        ])
    }
}

impl Kernel for GroupedMatMul {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        validate(self.op, inputs, outputs)?;
        let [output] = outputs else {
            return Err(fail(self.op, "bind one output"));
        };
        let layout = group_layout(self.op, inputs, output)?;
        if layout.lanes == 0 {
            // Even an empty projection can have nonempty routing indices.
            self.routes(&inputs[2], layout)?;
            return Ok(());
        }
        let storage = storage(inputs[0].dtype)
            .ok_or_else(|| fail(self.op, "use FP32, FP16 or BF16 for Drift GPU execution"))?;
        let descriptor = self.geometry(layout, storage)?;
        let routes = self.routes(&inputs[2], layout)?;
        if !output.is_contiguous() || !output.device.is_host_accessible() {
            return Err(fail(self.op, "bind a dense host-accessible output"));
        }
        output.validate()?;
        let mut sources = Vec::with_capacity(3);
        if layout.k != 0 {
            sources.push(WordInput::new(self.input_bytes(&inputs[0], "X")?));
            sources.push(WordInput::new(self.input_bytes(&inputs[1], "weights")?));
        }
        if layout.bias {
            sources.push(WordInput::new(self.input_bytes(&inputs[3], "bias")?));
        }
        let pointers: Vec<_> = std::iter::once(routes.as_ptr().cast())
            .chain(sources.iter().map(|input| input.as_ptr().cast()))
            .collect();
        let mut error = [0; 1024];
        let mut cache = self.compiled.lock().map_err(|_| {
            fail(
                self.op,
                "compiled GPU graph lock is poisoned; recreate the Session",
            )
        })?;
        let graph = match cache.as_ref() {
            Some((key, graph)) if *key == descriptor => graph,
            _ => {
                // SAFETY: descriptor and diagnostics remain valid through native compilation.
                let handle = unsafe {
                    (self.backend.compile_grouped_matmul)(
                        descriptor.as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        descriptor,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile GroupedMatMul", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: source buffers span the compiled ports and output is exclusively writable.
        unsafe {
            with_word_output(
                output.data_ptr_mut::<u8>(),
                output.byte_size(),
                |destination| {
                    let status = (graph.backend.run)(
                        graph.handle.as_ptr(),
                        pointers.as_ptr(),
                        [destination.cast()].as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    );
                    if status != 0 {
                        return Err(diagnostic("execute GroupedMatMul", &error));
                    }
                    Ok(())
                },
            )
        }
    }
}
