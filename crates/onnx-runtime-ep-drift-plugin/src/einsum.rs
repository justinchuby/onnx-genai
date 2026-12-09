//! ONNX Einsum addressing is derived from the shared IR plan.

use std::{
    ffi::{c_char, c_void},
    ptr::{NonNull, null},
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    Attribute, DataType, EinsumDimensionValue, EinsumInput, EinsumPlan,
    EinsumPlanningClassification, Node, Shape,
};

use super::{Backend, DeviceGraph, as_static_shape, diagnostic};

const LIMIT: usize = (i32::MAX - 3) as usize;

#[repr(C)]
pub(super) struct Map {
    dimensions: *const i32,
    strides: *const i32,
    rank: usize,
}

#[repr(C)]
struct Gemm {
    batch: i32,
    rows: i32,
    inner: i32,
    columns: i32,
    left: Map,
    right: Map,
    output: Map,
}

#[repr(C)]
pub(super) struct Descriptor {
    elements: *const i32,
    operand_count: usize,
    dimensions: *const i32,
    rank: usize,
    output_rank: usize,
    strides: *const i32,
    output_elements: i32,
    reduction_elements: i32,
    gemm: *const Gemm,
}

pub(super) type Compile =
    unsafe extern "C" fn(*const Descriptor, *mut c_char, usize) -> *mut c_void;

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift Einsum: {reason}"))
}

fn plan<D: EinsumDimensionValue>(node: &Node, shapes: &[Vec<D>], opset: u64) -> Result<EinsumPlan> {
    if node.inputs.len() != shapes.len()
        || node.inputs.iter().any(Option::is_none)
        || node.outputs.len() != 1
    {
        return Err(failure(
            "requires one tensor per equation operand and exactly one output",
        ));
    }
    let Some(Attribute::String(equation)) = node.attr("equation") else {
        return Err(failure(
            "requires a STRING equation attribute, such as ik,kj->ij",
        ));
    };
    let equation = std::str::from_utf8(equation)
        .map_err(|err| failure(format_args!("equation must be ASCII: {err}")))?;
    let inputs: Vec<_> = shapes
        .iter()
        .map(|shape| EinsumInput::new(DataType::Float32, shape))
        .collect();
    EinsumPlan::build_for_opset(equation, &inputs, opset).map_err(failure)
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType], opset: u64) -> Result<()> {
    if dtypes.len() != shapes.len() || dtypes.iter().any(|&dtype| dtype != DataType::Float32) {
        return Err(failure("all operands must have FP32 dtype"));
    }
    if let Some(shapes) = shapes
        .iter()
        .map(|shape| as_static_shape(shape))
        .collect::<Option<Vec<_>>>()
    {
        let plan = plan(node, &shapes, opset)?;
        Geometry::new(&plan, &shapes)?;
    } else {
        plan(node, shapes, opset)?;
    }
    Ok(())
}

fn bounded_product(extents: impl IntoIterator<Item = usize>) -> Result<usize> {
    extents
        .into_iter()
        .try_fold(1usize, |size, extent| {
            size.checked_mul(extent).filter(|&product| product <= LIMIT)
        })
        .ok_or_else(|| failure("shape exceeds signed GPU indexing limits; reduce operand or contraction dimensions"))
}

fn dense_strides(shape: &[usize]) -> Vec<i32> {
    let mut stride = 1;
    let mut result = vec![0; shape.len()];
    for (axis, &extent) in shape.iter().enumerate().rev() {
        result[axis] = stride;
        stride *= extent as i32;
    }
    result
}

pub(super) struct Mapping {
    pub(super) dimensions: Vec<i32>,
    pub(super) strides: Vec<i32>,
}

impl Mapping {
    pub(super) fn remap(
        &self,
        builder: &mut super::region::builder::Builder<'_>,
        input: super::region::builder::Value,
        target: [i32; 4],
    ) -> Result<super::region::builder::Value> {
        use super::{packed_codecs::flat_program, region::builder::word_grid};
        use std::fmt::Write;

        let count = target.iter().product::<i32>();
        let source_count = input.shape().iter().product::<i32>();
        let mut dense_stride = 1;
        let mut identity = source_count == count;
        for (&extent, &stride) in self.dimensions.iter().zip(&self.strides).rev() {
            identity &= extent == 1 || stride == dense_stride;
            dense_stride *= extent;
        }
        if identity {
            return builder.reshape(input, target);
        }
        let grid = word_grid(count as usize);
        let mut code = flat_program(
            grid,
            &[r#"
  float4 values = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = 4 * slice + lane;
    if (index >= args.output.Channels()) continue;
    int offset = 0;
"#],
        );
        for (&extent, &stride) in self.dimensions.iter().zip(&self.strides).rev() {
            if stride != 0 {
                writeln!(code, "    offset += (index % {extent}) * {stride};").unwrap();
            }
            writeln!(code, "    index /= {extent};").unwrap();
        }
        code.push_str(
            r#"
    values[lane] = args.input.Read(0, 0, offset / 4)[offset % 4];
  }
  args.output.Write(values, 0, 0, slice);
}
"#,
        );
        let flat =
            builder.named_shader_grid([(c"input", input)], [1, 1, 1, count], Some(grid), &code)?;
        builder.reshape(flat, target)
    }

    pub(super) fn descriptor(&self) -> Map {
        Map {
            dimensions: self.dimensions.as_ptr(),
            strides: self.strides.as_ptr(),
            rank: self.dimensions.len(),
        }
    }
}

struct MatMul {
    geometry: [i32; 4],
    left: Mapping,
    right: Mapping,
    output: Mapping,
}

impl MatMul {
    fn descriptor(&self) -> Gemm {
        let [batch, rows, inner, columns] = self.geometry;
        Gemm {
            batch,
            rows,
            inner,
            columns,
            left: self.left.descriptor(),
            right: self.right.descriptor(),
            output: self.output.descriptor(),
        }
    }
}

struct Geometry {
    output_shape: Vec<usize>,
    dimensions: Vec<i32>,
    strides: Vec<i32>,
    elements: Vec<i32>,
    output_elements: i32,
    reduction_elements: i32,
    gemm: Option<MatMul>,
}

impl Geometry {
    fn new(plan: &EinsumPlan, shapes: &[Vec<usize>]) -> Result<Self> {
        let shape_refs: Vec<_> = shapes.iter().map(Vec::as_slice).collect();
        let output_shape = plan
            .resolve_concrete_output_shape(&shape_refs)
            .map_err(failure)?;
        let mut geometry = Self {
            output_shape,
            dimensions: vec![],
            strides: vec![],
            elements: vec![],
            output_elements: 0,
            reduction_elements: 0,
            gemm: None,
        };
        if geometry.output_shape.contains(&0) {
            return Ok(geometry);
        }
        geometry.output_elements = bounded_product(geometry.output_shape.iter().copied())? as i32;
        if shapes.iter().any(|shape| shape.contains(&0)) {
            // A nonempty output and an empty input imply a zero reduction extent.
            // The backend binds one dummy word for the GPU fill.
            return Ok(geometry);
        }

        let program = plan.generic_native().index_program();
        let extent = |axis| {
            plan.logical_axes()
                .iter()
                .find(|logical| logical.axis() == axis)
                .and_then(|logical| logical.dimension().as_static())
                .expect("concrete Einsum plan resolves every logical extent")
        };
        geometry.reduction_elements = bounded_product(
            program.iteration_axes()[program.output_rank()..]
                .iter()
                .map(|&axis| extent(axis)),
        )? as i32;

        for operand in program.operands() {
            let shape = &shapes[operand.input()];
            geometry
                .elements
                .push(bounded_product(shape.iter().copied())? as i32);
            let mut strides = vec![0; program.iteration_axes().len()];
            for (index, stride) in dense_strides(shape).into_iter().enumerate() {
                if shape[index] != 1 {
                    strides[operand.physical_axis_to_iteration_axis()[index]] += stride;
                }
            }
            geometry.strides.extend(strides);
        }
        geometry.dimensions = program
            .iteration_axes()
            .iter()
            .map(|&axis| extent(axis) as i32)
            .collect();
        if let EinsumPlanningClassification::Gemm(contraction) = plan.planning_classification()
            && let Some(gemm) = plan
                .resolve_concrete_gemm_geometry(&shape_refs)
                .map_err(failure)?
        {
            // Packing an ellipsis broadcast into GEMM can amplify both operands.
            // Use the general index program when the expanded buffers do not fit.
            if bounded_product([gemm.batch(), gemm.m(), gemm.k()]).is_ok()
                && bounded_product([gemm.batch(), gemm.k(), gemm.n()]).is_ok()
            {
                let mapping = |target_axes: Vec<_>, order: &[Option<usize>], input: usize| {
                    let shape: &[usize] = shape_refs[input];
                    let operand = &plan.operands()[input];
                    let physical = dense_strides(shape);
                    Mapping {
                        dimensions: target_axes
                            .into_iter()
                            .map(|axis| extent(axis) as i32)
                            .collect(),
                        strides: order
                            .iter()
                            .map(|&index| {
                                index.map_or(0, |index| {
                                    operand.unique_axes()[index]
                                        .input_axes()
                                        .iter()
                                        .filter(|&&axis| shape[axis] != 1)
                                        .map(|&axis| physical[axis])
                                        .sum()
                                })
                            })
                            .collect(),
                    }
                };
                let left_axes: Vec<_> = contraction
                    .batch_axes()
                    .iter()
                    .chain(contraction.left_free_axes())
                    .chain(contraction.contract_axes())
                    .copied()
                    .collect();
                let right_axes: Vec<_> = contraction
                    .batch_axes()
                    .iter()
                    .chain(contraction.contract_axes())
                    .chain(contraction.right_free_axes())
                    .copied()
                    .collect();
                let canonical_shape: Vec<_> = contraction
                    .batch_axes()
                    .iter()
                    .chain(contraction.left_free_axes())
                    .chain(contraction.right_free_axes())
                    .map(|&axis| extent(axis))
                    .collect();
                let canonical_strides = dense_strides(&canonical_shape);
                geometry.gemm = Some(MatMul {
                    geometry: [
                        gemm.batch() as i32,
                        gemm.m() as i32,
                        gemm.k() as i32,
                        gemm.n() as i32,
                    ],
                    left: mapping(left_axes, contraction.left_axis_order(), 0),
                    right: mapping(right_axes, contraction.right_axis_order(), 1),
                    output: Mapping {
                        dimensions: geometry
                            .output_shape
                            .iter()
                            .map(|&size| size as i32)
                            .collect(),
                        strides: contraction
                            .output_permutation()
                            .iter()
                            .map(|&axis| canonical_strides[axis])
                            .collect(),
                    },
                });
            }
        }
        if geometry.gemm.is_none()
            && geometry.elements.len() > 2
            && geometry
                .elements
                .iter()
                .map(|&size| i64::from(size))
                .sum::<i64>()
                > LIMIT as i64
        {
            return Err(failure(
                "packed GPU operand buffer exceeds addressing limits; reduce total operand size",
            ));
        }
        Ok(geometry)
    }
}

pub(super) fn prepare(node: &Node, opset: u64, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(EinsumKernel {
        node: node.clone(),
        opset,
        backend,
        compiled: Mutex::new(None),
    })
}

struct Specialization {
    shapes: Vec<Vec<usize>>,
    geometry: Geometry,
    graph: Option<DeviceGraph>,
}

impl Specialization {
    fn new(node: &Node, shapes: Vec<Vec<usize>>, opset: u64) -> Result<Self> {
        let plan = plan(node, &shapes, opset)?;
        Ok(Self {
            geometry: Geometry::new(&plan, &shapes)?,
            shapes,
            graph: None,
        })
    }
}

struct EinsumKernel {
    node: Node,
    opset: u64,
    backend: Arc<Backend>,
    compiled: Mutex<Option<Specialization>>,
}

impl Kernel for EinsumKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [output] = outputs else {
            return Err(failure("requires one output"));
        };
        if inputs.len() != self.node.inputs.len() {
            return Err(failure(format_args!(
                "expected {} operands, got {}",
                self.node.inputs.len(),
                inputs.len()
            )));
        }
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        if compiled.as_ref().is_none_or(|cached| {
            cached
                .shapes
                .iter()
                .zip(inputs)
                .any(|(shape, input)| shape != input.shape)
        }) {
            let shapes = inputs.iter().map(|input| input.shape.to_vec()).collect();
            compiled.replace(Specialization::new(&self.node, shapes, self.opset)?);
        }
        let specialization = compiled
            .as_mut()
            .expect("runtime shape specialization was prepared");
        let geometry = &specialization.geometry;
        if output.shape != geometry.output_shape
            || output.is_absent()
            || output.dtype != DataType::Float32
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(failure(format_args!(
                "requires a dense host FP32 output with shape {:?}, got {:?}",
                geometry.output_shape, output.shape
            )));
        }
        output.validate()?;
        let mut sources = Vec::with_capacity(inputs.len());
        for (index, input) in inputs.iter().enumerate() {
            if input.is_absent()
                || input.dtype != DataType::Float32
                || !input.is_contiguous()
                || !input.device.is_host_accessible()
            {
                return Err(failure(format_args!(
                    "operand {index} must be dense host FP32, got {:?} with shape {:?}",
                    input.dtype, input.shape
                )));
            }
            input.validate()?;
            if geometry.reduction_elements != 0 {
                let pointer = input.data_ptr::<f32>();
                if !pointer.is_aligned() {
                    return Err(failure(format_args!(
                        "operand {index} is not naturally aligned"
                    )));
                }
                sources.push(pointer.cast());
            }
        }
        if geometry.output_elements == 0 {
            return Ok(());
        }
        let dummy = 0i32;
        if geometry.reduction_elements == 0 {
            sources.push((&raw const dummy).cast());
        }
        let destination = output.data_ptr_mut::<f32>();
        if !destination.is_aligned() {
            return Err(failure("output is not naturally aligned"));
        }
        let mut error = [0; 1024];
        let graph = match specialization.graph.as_ref() {
            Some(graph) => graph,
            None => {
                let gemm = geometry.gemm.as_ref().map(MatMul::descriptor);
                let descriptor = Descriptor {
                    elements: geometry.elements.as_ptr(),
                    operand_count: geometry.elements.len(),
                    dimensions: geometry.dimensions.as_ptr(),
                    rank: geometry.dimensions.len(),
                    output_rank: geometry.output_shape.len(),
                    strides: geometry.strides.as_ptr(),
                    output_elements: geometry.output_elements,
                    reduction_elements: geometry.reduction_elements,
                    gemm: gemm.as_ref().map_or(null(), std::ptr::from_ref),
                };
                // SAFETY: the descriptor and its checked arrays stay live through compilation.
                let handle = unsafe {
                    (self.backend.compile_einsum)(&descriptor, error.as_mut_ptr(), error.len())
                };
                specialization.graph.insert(DeviceGraph {
                    handle: NonNull::new(handle)
                        .ok_or_else(|| diagnostic("compile Einsum", &error))?,
                    backend: Arc::clone(&self.backend),
                })
            }
        };
        // SAFETY: the live contiguous views and optional fill word match the synchronous graph ports.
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
            return Err(diagnostic("execute Einsum", &error));
        }
        Ok(())
    }
}
