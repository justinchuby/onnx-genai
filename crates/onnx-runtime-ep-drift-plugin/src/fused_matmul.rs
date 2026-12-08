use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, Shape,
    matmul::{Geometry, fused_operand_axes},
};

use super::{
    Backend, DeviceGraph, Lowering, as_static_shape, diagnostic,
    einsum::{Map, Mapping},
    opcode, validate_disjoint_buffers,
    word_buffer::{WordInput, with_word_output},
};

const MAX_ELEMENTS: usize = (i32::MAX - 3) as usize;

#[repr(C)]
pub(super) struct Descriptor {
    input_elements: [i32; 2],
    output_elements: i32,
    batch: i32,
    rows: i32,
    inner: i32,
    columns: i32,
    storage: i32,
    alpha: f32,
    left: Map,
    right: Map,
}

pub(super) type Compile =
    unsafe extern "C" fn(*const Descriptor, *mut c_char, usize) -> *mut c_void;

fn failure(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift MatMul/FusedMatMul: {detail}"))
}

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == "com.microsoft" && node.op_type == "FusedMatMul" && opset == 1
}

pub(super) fn claims_fp16_matmul(node: &Node, graph: &Graph, opset: u64) -> bool {
    if !cfg!(target_endian = "little") || !matches!(opcode(node, opset), Some(Lowering::MatMul)) {
        return false;
    }
    let ([Some(a), Some(b)], [Some(y)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return false;
    };
    let (Some(a), Some(b), Some(y)) = (
        graph.try_value(*a),
        graph.try_value(*b),
        graph.try_value(*y),
    ) else {
        return false;
    };
    a.dtype == DataType::Float16
        && b.dtype == a.dtype
        && y.dtype == a.dtype
        && as_static_shape(&y.shape).is_some()
        && admit(
            node,
            &[a.shape.clone(), b.shape.clone()],
            &[a.dtype, b.dtype],
        )
        .is_ok()
}

struct Spec {
    transpose: [bool; 2],
    transpose_batch: [bool; 2],
    alpha: f32,
}

impl Spec {
    fn parse(node: &Node) -> Result<Self> {
        if !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
        {
            return Err(failure("expected two present inputs and one output"));
        }
        let flag = |name| match node.attr(name) {
            None => Ok(false),
            Some(Attribute::Int(value)) => Ok(*value != 0),
            _ => Err(failure(format_args!("{name} must be INT"))),
        };
        let alpha = match node.attr("alpha") {
            None => 1.0,
            Some(Attribute::Float(value)) => *value,
            _ => return Err(failure("alpha must be FLOAT")),
        };
        Ok(Self {
            transpose: [flag("transA")?, flag("transB")?],
            transpose_batch: [flag("transBatchA")?, flag("transBatchB")?],
            alpha,
        })
    }

    fn validate_ranks(&self, ranks: [usize; 2]) -> Result<()> {
        if ranks.contains(&0) {
            return Err(failure("both operands must have rank at least one"));
        }
        if self.transpose_batch.contains(&true) && (ranks[0] < 3 || ranks[0] != ranks[1]) {
            return Err(failure(
                "batch transpose requires equal operand ranks of at least three",
            ));
        }
        Ok(())
    }
}

fn storage(dtype: DataType) -> Result<i32> {
    match dtype {
        DataType::Float32 => Ok(0),
        DataType::Float16 => Ok(1),
        DataType::BFloat16 => Ok(2),
        _ => Err(failure("expected matching FP32, FP16 or BF16 operands")),
    }
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let ([a, b], [left, right]) = (shapes, dtypes) else {
        return Err(failure("expected two input shapes and dtypes"));
    };
    storage(*left)?;
    if left != right {
        return Err(failure("operand dtypes must match"));
    }
    let spec = Spec::parse(node)?;
    spec.validate_ranks([a.len(), b.len()])?;
    if let (Some(a), Some(b)) = (as_static_shape(a), as_static_shape(b)) {
        Plan::new(&spec, [&a, &b], *left)?;
    }
    Ok(())
}

fn bounded_product(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |size, &extent| {
        size.checked_mul(extent)
            .filter(|&value| value <= MAX_ELEMENTS)
            .ok_or_else(|| failure("matrix geometry exceeds signed GPU indexing limits"))
    })
}

fn mapping(
    raw: &[usize],
    axes: &[usize],
    batch: &[usize],
    matrix: [usize; 2],
    left: bool,
) -> Mapping {
    let mut stride = 1;
    let mut raw_strides = vec![0; raw.len()];
    for (&extent, slot) in raw.iter().zip(&mut raw_strides).rev() {
        if extent > 1 {
            *slot = stride as i32;
        }
        stride *= extent;
    }
    let mut strides = vec![0; batch.len() + 2];
    if raw.len() == 1 {
        // Vector promotion contributes one trailing contraction axis.
        strides[batch.len() + usize::from(left)] = raw_strides[0];
    } else {
        let start = strides.len() - axes.len();
        for (&axis, slot) in axes.iter().zip(&mut strides[start..]) {
            *slot = raw_strides[axis];
        }
    }
    Mapping {
        dimensions: batch
            .iter()
            .copied()
            .chain(matrix)
            .map(|x| x as i32)
            .collect(),
        strides,
    }
}

struct Plan {
    shape: Vec<usize>,
    input_elements: [i32; 2],
    output_elements: i32,
    matrix: [i32; 4],
    storage: i32,
    alpha: f32,
    left: Mapping,
    right: Mapping,
}

impl Plan {
    fn new(spec: &Spec, raw: [&[usize]; 2], dtype: DataType) -> Result<Self> {
        spec.validate_ranks(raw.map(<[usize]>::len))?;
        let axes = [0, 1].map(|index| {
            fused_operand_axes(
                raw[index].len(),
                spec.transpose[index],
                spec.transpose_batch[index],
            )
        });
        let effective = [0, 1].map(|index| {
            axes[index]
                .iter()
                .map(|&axis| raw[index][axis])
                .collect::<Vec<_>>()
        });
        let g = Geometry::new(&effective[0], &effective[1]).map_err(failure)?;
        let shape = g.output_shape();
        let mut plan = Self {
            shape,
            input_elements: [0; 2],
            output_elements: 0,
            matrix: [0; 4],
            storage: storage(dtype)?,
            alpha: match dtype {
                DataType::Float16 => half::f16::from_f32(spec.alpha).to_f32(),
                DataType::BFloat16 => half::bf16::from_f32(spec.alpha).to_f32(),
                _ => spec.alpha,
            },
            left: Mapping {
                dimensions: vec![],
                strides: vec![],
            },
            right: Mapping {
                dimensions: vec![],
                strides: vec![],
            },
        };
        if plan.shape.contains(&0) {
            return Ok(plan);
        }
        plan.output_elements = bounded_product(&plan.shape)? as i32;
        if g.inner == 0 {
            return Ok(plan);
        }
        let batch = bounded_product(&g.batch)?;
        for (index, raw) in raw.into_iter().enumerate() {
            plan.input_elements[index] = bounded_product(raw)? as i32;
        }
        // The GPU materializes broadcast batches before using its batched matrix kernel.
        bounded_product(&[batch, g.rows, g.inner])?;
        bounded_product(&[batch, g.inner, g.columns])?;
        plan.matrix = [batch, g.rows, g.inner, g.columns].map(|extent| extent as i32);
        plan.left = mapping(raw[0], &axes[0], &g.batch, [g.rows, g.inner], true);
        plan.right = mapping(raw[1], &axes[1], &g.batch, [g.inner, g.columns], false);
        Ok(plan)
    }

    fn descriptor(&self) -> Descriptor {
        let [batch, rows, inner, columns] = self.matrix;
        Descriptor {
            input_elements: self.input_elements,
            output_elements: self.output_elements,
            batch,
            rows,
            inner,
            columns,
            storage: self.storage,
            alpha: self.alpha,
            left: self.left.descriptor(),
            right: self.right.descriptor(),
        }
    }
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(FusedMatMul {
        spec: Spec::parse(node)?,
        backend,
        compiled: Mutex::new(None),
    }))
}

struct Specialization {
    inputs: [Vec<usize>; 2],
    output: Vec<usize>,
    dtype: DataType,
    graph: Option<DeviceGraph>,
}

struct FusedMatMul {
    spec: Spec,
    backend: Arc<Backend>,
    compiled: Mutex<Option<Specialization>>,
}

impl Kernel for FusedMatMul {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([a, b], [y]) = (inputs, outputs) else {
            return Err(failure("expected two inputs and one output"));
        };
        let dtype = a.dtype;
        if inputs.iter().any(|input| {
            input.is_absent()
                || input.dtype != dtype
                || !input.is_contiguous()
                || !input.device.is_host_accessible()
        }) || y.is_absent()
            || y.dtype != dtype
            || !y.is_contiguous()
            || !y.device.is_host_accessible()
        {
            return Err(failure(
                "expected dense host inputs and output with matching dtype",
            ));
        }
        a.validate()?;
        b.validate()?;
        y.validate()?;
        let destination = y.data_ptr_mut::<u8>();
        for input in [a, b] {
            validate_disjoint_buffers(
                "MatMul/FusedMatMul",
                input.data_ptr::<u8>(),
                input.byte_size(),
                destination,
                y.byte_size(),
            )?;
        }
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned; recreate the Session"))?;
        let mut error = [0; 1024];
        if compiled.as_ref().is_none_or(|cached| {
            cached.dtype != dtype || cached.inputs[0] != a.shape || cached.inputs[1] != b.shape
        }) {
            let plan = Plan::new(&self.spec, [a.shape, b.shape], dtype)?;
            if y.shape != plan.shape {
                return Err(failure(format_args!(
                    "output has shape {:?}; expected {:?}",
                    y.shape, plan.shape
                )));
            }
            let graph = if plan.output_elements == 0 {
                None
            } else {
                // SAFETY: the descriptor and both maps live through synchronous compilation.
                let handle = unsafe {
                    (self.backend.compile_fused_matmul)(
                        &plan.descriptor(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                let handle = NonNull::new(handle)
                    .ok_or_else(|| diagnostic("compile MatMul/FusedMatMul", &error))?;
                Some(DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                })
            };
            *compiled = Some(Specialization {
                inputs: [a.shape.to_vec(), b.shape.to_vec()],
                output: plan.shape,
                dtype,
                graph,
            });
        }
        let cached = compiled
            .as_ref()
            .ok_or_else(|| failure("missing compiled shape"))?;
        if y.shape != cached.output {
            return Err(failure(format_args!(
                "output has shape {:?}; expected {:?}",
                y.shape, cached.output
            )));
        }
        let Some(graph) = &cached.graph else {
            return Ok(());
        };
        let words = [a, b].map(|input| {
            let byte_size = input.byte_size();
            if byte_size == 0 {
                return WordInput::new(&[]);
            }
            // SAFETY: a nonempty dense input was validated above.
            let bytes = unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), byte_size) };
            WordInput::new(bytes)
        });
        let sources = words.each_ref().map(|input| input.as_ptr().cast());
        // SAFETY: the dense output is exclusively borrowed for the synchronous backend call.
        unsafe {
            with_word_output(destination, y.byte_size(), |destination| {
                let status = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    sources.as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if status != 0 {
                    return Err(diagnostic("execute MatMul/FusedMatMul", &error));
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
    use onnx_runtime_ir::{Attribute, NodeId, static_shape};

    use super::*;

    fn model(dtypes: [DataType; 3], right_inner: usize) -> Graph {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 18);
        let a = graph.create_named_value("a", dtypes[0], static_shape([2, 3]));
        let b = graph.create_named_value("b", dtypes[1], static_shape([right_inner, 4]));
        let y = graph.create_named_value("y", dtypes[2], static_shape([2, 4]));
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(a), Some(b)],
            vec![y],
        ));
        graph
    }

    #[test]
    fn standard_matmul_claim_requires_fp16_and_compatible_shapes() {
        let fp16 = DataType::Float16;
        let graph = model([fp16; 3], 3);
        assert_eq!(
            claims_fp16_matmul(graph.node(NodeId(0)), &graph, 18),
            cfg!(target_endian = "little")
        );
        for dtypes in [
            [DataType::Float32; 3],
            [DataType::BFloat16; 3],
            [fp16, DataType::Float32, fp16],
            [fp16, fp16, DataType::Float32],
        ] {
            let graph = model(dtypes, 3);
            assert!(!claims_fp16_matmul(graph.node(NodeId(0)), &graph, 18));
        }
        let graph = model([fp16; 3], 4);
        assert!(!claims_fp16_matmul(graph.node(NodeId(0)), &graph, 18));
        let mut graph = model([fp16; 3], 3);
        let output = graph.node(NodeId(0)).outputs[0].unwrap();
        let dynamic = onnx_runtime_ir::Dim::Symbolic(graph.intern_symbol("n"));
        graph.value_mut(output).shape[1] = dynamic;
        assert!(!claims_fp16_matmul(graph.node(NodeId(0)), &graph, 18));
        let mut graph = model([fp16; 3], 3);
        graph
            .node_mut(NodeId(0))
            .attributes
            .insert("alpha".into(), Attribute::Float(1.0));
        assert!(!claims_fp16_matmul(graph.node(NodeId(0)), &graph, 18));
    }

    #[test]
    #[ignore = "requires a built Drift GPU backend library"]
    fn narrow_matmul_rejects_overlapping_output()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let backend_path = std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .ok_or("set NXRT_ML_DRIFT_BACKEND_LIBRARY to a built Drift GPU backend")?;
        let graph = model([DataType::Float16; 3], 3);
        let kernel = prepare(
            graph.node(NodeId(0)),
            Arc::new(Backend::load(Path::new(&backend_path))?),
        )?;
        let shape = [1, 1];
        let strides = [1, 1];
        let mut a = [0x3c00_u16];
        let mut b = [0x4000_u16];
        for overlap_a in [true, false] {
            let inputs = [
                TensorView::new(
                    DevicePtr(a.as_ptr().cast()),
                    DataType::Float16,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(b.as_ptr().cast()),
                    DataType::Float16,
                    &shape,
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
                &shape,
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
}
