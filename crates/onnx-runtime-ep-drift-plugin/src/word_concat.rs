//! Bit-preserving Concat of fixed-width tensor elements.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::Arc,
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Graph, Node};

use super::{
    Backend, DeviceGraph, Lowering, as_static_shape, concat_output_shape, concat_shape, diagnostic,
    opcode, validate_disjoint_buffers,
    word_buffer::{WordInput, with_word_output},
    word_expand_width,
};

pub(super) type Compile =
    unsafe extern "C" fn(*const i32, usize, i32, i32, *mut c_char, usize) -> *mut c_void;

struct Plan {
    dtype: DataType,
    width: usize,
    inputs: Vec<Vec<usize>>,
    output: Vec<usize>,
    dimensions: Vec<[i32; 4]>,
    axis: i32,
}

fn plan(node: &Node, graph: &Graph, opset: u64) -> Option<Plan> {
    if !matches!(opcode(node, opset), Some(Lowering::Concat)) {
        return None;
    }
    let [Some(output)] = node.outputs.as_slice() else {
        return None;
    };
    let output = graph.try_value(*output)?;
    let width = word_expand_width(output.dtype)?;
    let inputs = node
        .inputs
        .iter()
        .map(|id| {
            let input = graph.try_value((*id)?)?;
            (input.dtype == output.dtype)
                .then(|| as_static_shape(&input.shape))
                .flatten()
        })
        .collect::<Option<Vec<_>>>()?;
    let output_shape = as_static_shape(&output.shape)?;
    let (expected_output, axis) = concat_output_shape(node, &inputs)?;
    if expected_output != output_shape {
        return None;
    }
    let dimensions = if output_shape.contains(&0) {
        Vec::new()
    } else {
        concat_shape(node, &inputs)?.inputs
    };
    for shape in inputs.iter().chain(std::iter::once(&output_shape)) {
        let count = if shape.contains(&0) {
            0
        } else {
            shape
                .iter()
                .try_fold(1usize, |n, &dim| n.checked_mul(dim))?
        };
        if count > (i32::MAX - 3) as usize
            || count.checked_mul(width)?.div_ceil(4) > (i32::MAX - 3) as usize
        {
            return None;
        }
    }
    Some(Plan {
        dtype: output.dtype,
        width,
        inputs,
        axis: (4 - output_shape.len() + axis) as i32,
        output: output_shape,
        dimensions,
    })
}

pub(super) fn claims(node: &Node, graph: &Graph, opset: u64) -> bool {
    plan(node, graph, opset).is_some()
}

pub(super) fn prepare(
    node: &Node,
    graph: &Graph,
    backend: Arc<Backend>,
) -> Result<Box<dyn Kernel>> {
    let opset = graph.effective_opset(node).unwrap_or(0);
    let plan = plan(node, graph, opset).ok_or_else(|| {
        EpError::KernelFailed(
            "ML Drift word Concat requires matching fixed-width inputs and statically known compatible shapes; provide supported tensor metadata".into(),
        )
    })?;
    let compiled = if plan.output.contains(&0) {
        None
    } else {
        let mut error = [0; 1024];
        // SAFETY: each descriptor has four checked positive dimensions and lives through compilation.
        let handle = unsafe {
            (backend.compile_word_concat)(
                plan.dimensions.as_ptr().cast(),
                plan.dimensions.len(),
                plan.axis,
                plan.width as i32,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        Some(DeviceGraph {
            handle: NonNull::new(handle)
                .ok_or_else(|| diagnostic("compile word Concat", &error))?,
            backend,
        })
    };
    Ok(Box::new(WordConcat { plan, compiled }))
}

struct WordConcat {
    plan: Plan,
    compiled: Option<DeviceGraph>,
}

impl Kernel for WordConcat {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "ML Drift word Concat requires one output; provide a matching tensor".into(),
            ));
        };
        if inputs.len() != self.plan.inputs.len()
            || inputs.iter().zip(&self.plan.inputs).any(|(input, shape)| {
                input.is_absent()
                    || input.dtype != self.plan.dtype
                    || input.shape != shape
                    || !input.is_contiguous()
                    || !input.device.is_host_accessible()
            })
            || output.is_absent()
            || output.dtype != self.plan.dtype
            || output.shape != self.plan.output
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift word Concat needs dense host-accessible {:?} inputs {:?} and output {:?}; provide matching tensor views",
                self.plan.dtype, self.plan.inputs, self.plan.output
            )));
        }
        output.validate()?;
        let destination = output.data_ptr_mut::<u8>();
        for input in inputs {
            input.validate()?;
            validate_disjoint_buffers(
                "Concat",
                input.data_ptr::<u8>(),
                input.byte_size(),
                destination,
                output.byte_size(),
            )?;
        }
        let Some(graph) = &self.compiled else {
            return Ok(());
        };
        let words = inputs
            .iter()
            .filter(|input| input.byte_size() != 0)
            .map(|input| {
                // SAFETY: a nonempty dense input was validated above and lives through the run.
                let bytes = unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
                };
                WordInput::new(bytes)
            })
            .collect::<Vec<_>>();
        let sources = words
            .iter()
            .map(|input| input.as_ptr().cast())
            .collect::<Vec<_>>();
        let mut error = [0; 1024];
        // SAFETY: the dense output is disjoint from all validated inputs and the run is synchronous.
        unsafe {
            with_word_output(destination, output.byte_size(), |destination| {
                let status = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    sources.as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if status != 0 {
                    return Err(diagnostic("execute word Concat", &error));
                }
                Ok(())
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
    use onnx_runtime_ir::{Attribute, Dim, NodeId, static_shape};

    use super::*;

    fn model(dtype: DataType) -> Graph {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 18);
        let a = graph.create_named_value("a", dtype, static_shape([1]));
        let b = graph.create_named_value("b", dtype, static_shape([1]));
        let y = graph.create_named_value("y", dtype, static_shape([2]));
        let mut node = Node::new(NodeId(0), "Concat", vec![Some(a), Some(b)], vec![y]);
        node.attributes.insert("axis".into(), Attribute::Int(0));
        graph.insert_node(node);
        graph
    }

    #[test]
    fn word_concat_claim_requires_fixed_width_static_shapes() {
        let graph = model(DataType::Float16);
        assert_eq!(
            claims(graph.node(NodeId(0)), &graph, 18),
            cfg!(target_endian = "little")
        );
        let graph = model(DataType::Float32);
        assert!(!claims(graph.node(NodeId(0)), &graph, 18));
        let mut graph = model(DataType::Float16);
        let output = graph.node(NodeId(0)).outputs[0].unwrap();
        let dynamic = Dim::Symbolic(graph.intern_symbol("n"));
        graph.value_mut(output).shape[0] = dynamic;
        assert!(!claims(graph.node(NodeId(0)), &graph, 18));
        let mut graph = model(DataType::Float16);
        let input = graph.node(NodeId(0)).inputs[1].unwrap();
        graph.value_mut(input).dtype = DataType::Int16;
        assert!(!claims(graph.node(NodeId(0)), &graph, 18));
        let mut graph = model(DataType::Float16);
        let output = graph.node(NodeId(0)).outputs[0].unwrap();
        graph.value_mut(output).shape = static_shape([3]);
        assert!(!claims(graph.node(NodeId(0)), &graph, 18));
    }

    #[test]
    #[ignore = "requires a built Drift GPU backend library"]
    fn word_concat_rejects_overlapping_output()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let backend_path = std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .ok_or("set NXRT_ML_DRIFT_BACKEND_LIBRARY to a built Drift GPU backend")?;
        let graph = model(DataType::Float16);
        let kernel = prepare(
            graph.node(NodeId(0)),
            &graph,
            Arc::new(Backend::load(Path::new(&backend_path))?),
        )?;
        let mut a = [0x3c00_u16, 0];
        let mut b = [0x4000_u16, 0];
        let input_shape = [1];
        let output_shape = [2];
        let strides = [1];
        for overlap_a in [true, false] {
            let inputs = [
                TensorView::new(
                    DevicePtr(a.as_ptr().cast()),
                    DataType::Float16,
                    &input_shape,
                    &strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(b.as_ptr().cast()),
                    DataType::Float16,
                    &input_shape,
                    &strides,
                    DeviceId::cpu(),
                ),
            ];
            let output = if overlap_a {
                a.as_mut_ptr()
            } else {
                b.as_mut_ptr()
            };
            let mut outputs = [TensorMut::new(
                DevicePtrMut(output.cast()),
                DataType::Float16,
                &output_shape,
                &strides,
                DeviceId::cpu(),
            )];
            let error = kernel
                .execute(&inputs, &mut outputs)
                .unwrap_err()
                .to_string();
            assert!(error.contains("overlap") && error.contains("separate valid buffers"));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a built Drift GPU backend library"]
    fn word_concat_stages_unaligned_buffers() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        let backend_path = std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .ok_or("set NXRT_ML_DRIFT_BACKEND_LIBRARY to a built Drift GPU backend")?;
        let mut graph = model(DataType::Float16);
        let input = graph.node(NodeId(0)).inputs[0].unwrap();
        let output = graph.node(NodeId(0)).outputs[0].unwrap();
        graph.value_mut(input).shape = static_shape([3]);
        graph.value_mut(output).shape = static_shape([4]);
        let kernel = prepare(
            graph.node(NodeId(0)),
            &graph,
            Arc::new(Backend::load(Path::new(&backend_path))?),
        )?;
        let unaligned = |bytes: &[u8]| {
            let mut storage = vec![0xa5; bytes.len() + 4];
            let offset = (0..4)
                .find(|&offset| {
                    !storage
                        .as_ptr()
                        .wrapping_add(offset)
                        .cast::<u32>()
                        .is_aligned()
                })
                .expect("one of four consecutive addresses must be unaligned");
            storage[offset..offset + bytes.len()].copy_from_slice(bytes);
            (storage, offset)
        };
        let (a, a_offset) = unaligned(&[0x00, 0x80, 0x01, 0x7d, 0x00, 0x3c]);
        let (b, b_offset) = unaligned(&[0x02, 0x7e]);
        let (mut output, output_offset) = unaligned(&[0; 8]);
        let shapes = [[3], [1], [4]];
        let strides = [1];
        let inputs = [
            TensorView::new(
                DevicePtr(a.as_ptr().wrapping_add(a_offset).cast()),
                DataType::Float16,
                &shapes[0],
                &strides,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(b.as_ptr().wrapping_add(b_offset).cast()),
                DataType::Float16,
                &shapes[1],
                &strides,
                DeviceId::cpu(),
            ),
        ];
        let mut outputs = [TensorMut::new(
            DevicePtrMut(output.as_mut_ptr().wrapping_add(output_offset).cast()),
            DataType::Float16,
            &shapes[2],
            &strides,
            DeviceId::cpu(),
        )];
        kernel.execute(&inputs, &mut outputs)?;
        assert_eq!(
            &output[output_offset..output_offset + 8],
            &[0x00, 0x80, 0x01, 0x7d, 0x00, 0x3c, 0x02, 0x7e]
        );
        assert!(output[..output_offset].iter().all(|&byte| byte == 0xa5));
        assert!(output[output_offset + 8..].iter().all(|&byte| byte == 0xa5));
        Ok(())
    }
}
