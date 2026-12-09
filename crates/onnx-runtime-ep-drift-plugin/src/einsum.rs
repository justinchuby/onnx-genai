//! ONNX Einsum addressing is derived from the shared IR plan.

use std::{
    ffi::{CStr, CString},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    Attribute, DataType, EinsumDimensionValue, EinsumInput, EinsumPlan,
    EinsumPlanningClassification, Node, Shape,
};

use super::{
    Backend, DeviceGraph, as_static_shape, diagnostic,
    packed_codecs::flat_program,
    region::builder::{Api, Builder, Value, word_grid},
};

const LIMIT: usize = (i32::MAX - 3) as usize;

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
        builder: &mut Builder<'_>,
        input: Value,
        target: [i32; 4],
    ) -> Result<Value> {
        self.remap_typed(builder, input, target, false)
    }

    fn remap_typed(
        &self,
        builder: &mut Builder<'_>,
        input: Value,
        target: [i32; 4],
        words: bool,
    ) -> Result<Value> {
        use std::fmt::Write;

        let count = target.iter().product::<i32>();
        let source_count = input.shape().iter().product::<i32>();
        let mut dense_stride = 1;
        let mut identity = source_count == count;
        for (&extent, &stride) in self.dimensions.iter().zip(&self.strides).rev() {
            identity &= extent == 1 || stride == dense_stride;
            dense_stride *= extent;
        }
        if identity && !words {
            return builder.reshape(input, target);
        }
        let grid = word_grid(count as usize);
        let mut code = flat_program(
            grid,
            &[r#"
  VECTOR values = ucl::Init<VECTOR>(0);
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
        let shape = [1, 1, 1, count];
        let operands = [(c"input", input)];
        let flat = if words {
            builder.named_word_shader(
                operands,
                shape,
                Some(grid),
                &code.replace("VECTOR", "int4"),
            )?
        } else {
            builder.named_shader_grid(
                operands,
                shape,
                Some(grid),
                &code.replace("VECTOR", "float4"),
            )?
        };
        builder.reshape(flat, target)
    }
}

struct MatMul {
    geometry: [i32; 4],
    left: Mapping,
    right: Mapping,
    output: Mapping,
}

impl MatMul {
    fn compile(&self, builder: &mut Builder<'_>, inputs: &[Value], output: i32) -> Result<Value> {
        let [batch, rows, inner, columns] = self.geometry;
        let left = self
            .left
            .remap(builder, inputs[0], [1, batch, rows, inner])?;
        let right = self
            .right
            .remap(builder, inputs[1], [1, batch, inner, columns])?;
        let product = builder.batched_matmul(left, right, [1, batch, rows, columns])?;
        let product = builder.reshape(product, [1, 1, 1, output])?;
        self.output.remap(builder, product, [1, 1, 1, output])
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
                let handle = geometry.compile(&self.backend.builder_api)?;
                specialization.graph.insert(DeviceGraph {
                    handle,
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

impl Geometry {
    fn compile(&self, api: &Api) -> Result<NonNull<crate::NxrtDriftExecutable>> {
        let mut builder = Builder::new(api)?;
        let shape = [1, 1, 1, self.output_elements];
        let output = if self.reduction_elements == 0 {
            let dummy = builder.word_input([1, 1, 1, 1])?;
            let grid = word_grid(self.output_elements as usize);
            let source = flat_program(
                grid,
                &[r#"
  args.output.Write(args.dummy.Read(0, 0, 0), 0, 0, slice);
}
"#],
            );
            builder.named_word_shader([(c"dummy", dummy)], shape, Some(grid), &source)?
        } else if self.gemm.is_none() && self.elements.len() == 1 && self.reduction_elements == 1 {
            let input = builder.word_input([1, 1, 1, self.elements[0]])?;
            let rank = self.output_shape.len();
            let map = Mapping {
                dimensions: self.dimensions[..rank].to_vec(),
                strides: self.strides[..rank].to_vec(),
            };
            map.remap_typed(&mut builder, input, shape, true)?
        } else {
            let inputs = self
                .elements
                .iter()
                .map(|&elements| builder.float_input([1, 1, 1, elements]))
                .collect::<Result<Vec<_>>>()?;
            if let Some(gemm) = &self.gemm {
                gemm.compile(&mut builder, &inputs, self.output_elements)?
            } else {
                self.contraction(&mut builder, inputs, shape)?
            }
        };
        builder.finish(&[output])
    }

    fn contraction(
        &self,
        builder: &mut Builder<'_>,
        mut inputs: Vec<Value>,
        shape: [i32; 4],
    ) -> Result<Value> {
        use std::fmt::Write;
        let packed = inputs.len() > 2;
        if packed {
            // A balanced concatenation bounds the number of shader arguments
            // without copying the complete prefix for each operand.
            while inputs.len() > 1 {
                let mut next = Vec::with_capacity(inputs.len().div_ceil(2));
                for pair in inputs.chunks(2) {
                    let value = if let [left, right] = pair {
                        let elements = left.shape()[3]
                            .checked_add(right.shape()[3])
                            .filter(|&count| count as usize <= LIMIT)
                            .ok_or_else(|| failure("packed operands exceed GPU index limits"))?;
                        builder.concat(pair, [1, 1, 1, elements], 3)?
                    } else {
                        pair[0]
                    };
                    next.push(value);
                }
                inputs = next;
            }
        }
        let grid = word_grid(self.output_elements as usize);
        let mut source = flat_program(
            grid,
            &[r#"
  float4 values = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int dst_index = 4 * slice + lane;
    if (dst_index >= args.output.Channels()) continue;
"#],
        );
        let rank = self.dimensions.len();
        let output_rank = self.output_shape.len();
        self.coordinates(&mut source, "dst_index", 0, output_rank);
        writeln!(
            source,
            "    float sum = 0.0f;\n    for (int term = 0; term < {}; ++term) {{",
            self.reduction_elements
        )
        .unwrap();
        self.coordinates(&mut source, "term", output_rank, rank);

        let mut offset = 0;
        let mut reads = Vec::with_capacity(self.elements.len());
        for (index, &elements) in self.elements.iter().enumerate() {
            let mut address = offset.to_string();
            for (axis, &stride) in self.strides[index * rank..][..rank].iter().enumerate() {
                if stride != 0 {
                    write!(address, " + coordinate{axis} * {stride}").unwrap();
                }
            }
            writeln!(source, "      int index{index} = {address};").unwrap();
            let port = if packed { 0 } else { index };
            reads.push(format!(
                "args.src{port}.Read(0, 0, index{index} / 4)[index{index} % 4]"
            ));
            if packed {
                offset += elements;
            }
        }
        let assign = if self.reduction_elements == 1 {
            "="
        } else {
            "+="
        };
        writeln!(source, "      sum {assign} {};", reads.join(" * ")).unwrap();
        source.push_str(
            r#"
    }
    values[lane] = sum;
  }
  args.output.Write(values, 0, 0, slice);
}
"#,
        );
        let names: Vec<_> = (0..inputs.len())
            .map(|index| CString::new(format!("src{index}")).expect("numeric shader identifier"))
            .collect();
        let operands: Vec<(&CStr, Value)> = names
            .iter()
            .map(|name| name.as_c_str())
            .zip(inputs)
            .collect();
        builder.named_shader_grid(&operands, shape, Some(grid), &source)
    }

    fn coordinates(&self, source: &mut String, index: &str, start: usize, end: usize) {
        use std::fmt::Write;
        if start == end {
            return;
        }
        writeln!(source, "    int remaining = {index};").unwrap();
        for axis in (start..end).rev() {
            let extent = self.dimensions[axis];
            writeln!(source, "    int coordinate{axis} = remaining % {extent};").unwrap();
            if axis != start {
                writeln!(source, "    remaining /= {extent};").unwrap();
            }
        }
    }
}
