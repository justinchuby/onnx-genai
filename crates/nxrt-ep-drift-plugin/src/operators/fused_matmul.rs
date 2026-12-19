use std::{
    fmt::Write as _,
    sync::{Arc, Mutex},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMetadata, TensorMut, TensorView};
use nxrt_ir::{
    Attribute, DataType, Graph, Node, Shape,
    matmul::{Geometry, fused_operand_axes},
};

use super::{
    Backend, DeviceGraph, as_static_shape, diagnostic,
    einsum::Mapping,
    lowering_binary::ElementwiseOperation,
    packed_codecs::flat_program,
    region::builder::{Api, Builder, Value, WordFormat, word_grid},
    word_buffer::{WordInput, with_word_output},
};

const MAX_ELEMENTS: usize = (i32::MAX - 3) as usize;
const MAX_BROADCAST_STAGING_BYTES: usize = 64 << 20;
pub(super) const OP: &str = "FusedMatMul";

fn failure(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift matrix product: {detail}"))
}

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain() == "com.microsoft" && node.op_type == OP && opset == 1
}

pub(super) fn is_private(node: &Node, opset: u64) -> bool {
    opset == 1
        && crate::drift::rewrite::is_drift_op(node, OP)
        && node.attributes.len() == 1
        && node.attr("transB").and_then(Attribute::as_int) == Some(1)
}

pub(super) fn claims_private(graph: &Graph, node: &Node) -> bool {
    if !is_private(node, graph.effective_opset(node).unwrap_or(0)) {
        return false;
    }
    let ([Some(a), Some(b)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return false;
    };
    let (a, b, y) = (graph.value(*a), graph.value(*b), graph.value(*y));
    let (Some(left), Some(right)) = (a.tensor_shape(), b.tensor_shape()) else {
        return false;
    };
    let dtype = y.dtype();
    dtype == DataType::Float32
        && a.dtype() == dtype
        && b.dtype() == dtype
        && left.len() >= 2
        && right.len() >= 2
        && Spec::parse(node)
            .and_then(|spec| admit_spec(&spec, [left, right], [dtype; 2]))
            .is_ok()
}

struct Spec {
    transpose: [bool; 2],
    transpose_batch: [bool; 2],
    alpha: f32,
}

impl Spec {
    const ONNX: Self = Self {
        transpose: [false; 2],
        transpose_batch: [false; 2],
        alpha: 1.0,
    };

    fn parse(node: &Node) -> Result<Self> {
        if !matches!(node.inputs(), [Some(_), Some(_)]) || !matches!(node.outputs(), [Some(_)]) {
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
    admit_spec(&Spec::parse(node)?, [a, b], [*left, *right])
}

fn admit_spec(spec: &Spec, [a, b]: [&Shape; 2], [left, right]: [DataType; 2]) -> Result<()> {
    storage(left)?;
    if left != right {
        return Err(failure("operand dtypes must match"));
    }
    spec.validate_ranks([a.len(), b.len()])?;
    if let (Some(a), Some(b)) = (as_static_shape(a), as_static_shape(b)) {
        Plan::new(spec, [&a, &b], left)?;
    }
    Ok(())
}

pub(super) fn supports_dynamic_fp32(left: &Shape, right: &Shape) -> bool {
    let [prefix @ .., _, inner] = left.as_slice() else {
        return false;
    };
    let [right_prefix @ .., right_inner, _] = right.as_slice() else {
        return false;
    };
    (prefix == right_prefix
        || (right_prefix.len() <= prefix.len()
            && right_prefix.iter().all(|dim| dim.as_static() == Some(1))))
        && inner == right_inner
        && inner.as_static().is_some_and(|k| k > 0)
}

pub(super) fn claims_onnx_matrix_product(graph: &Graph, node: &Node) -> bool {
    if !node.is_default_domain()
        || node.op_type != "MatMul"
        || graph
            .effective_opset(node)
            .is_none_or(|version| version < 1)
        || !node.attributes.is_empty()
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
    {
        return false;
    }
    let ([Some(a), Some(b)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return false;
    };
    let (a, b, y) = (graph.value(*a), graph.value(*b), graph.value(*y));
    let dtype = y.dtype();
    let (Some(left), Some(right)) = (a.tensor_shape(), b.tensor_shape()) else {
        return false;
    };
    if a.dtype() != dtype || b.dtype() != dtype {
        return false;
    }
    if dtype == DataType::Float32 {
        let primitive = match (as_static_shape(left), as_static_shape(right)) {
            (Some(left), Some(right)) => {
                let shapes = [left, right];
                super::matmul_shape(&shapes).is_some()
                    || super::matmul::admits_empty_output(&shapes, &[dtype; 2])
            }
            _ => supports_dynamic_fp32(left, right),
        };
        if primitive {
            return false;
        }
    }
    admit_spec(&Spec::ONNX, [left, right], [dtype; 2]).is_ok()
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
    right_batch: i32,
    direct_broadcast: bool,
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
            right_batch: 0,
            direct_broadcast: false,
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
        // The backend can reuse a singleton RHS across all batches. Other
        // broadcasts require remapping; bound only their extra staging.
        let right_shape = if g.right_batch.iter().all(|&n| n == 1) {
            g.right_batch
        } else {
            &g.batch
        };
        let right_batch = bounded_product(right_shape)?;
        let expanded_left = batch as u64 * g.rows as u64 * g.inner as u64;
        let expanded_right = right_batch as u64 * g.inner as u64 * g.columns as u64;
        // Each actual operand and the output already satisfy the device index
        // bound. Expanded views need not fit when read through original strides.
        let extra = expanded_left.saturating_sub(plan.input_elements[0] as u64)
            + expanded_right.saturating_sub(plan.input_elements[1] as u64);
        plan.direct_broadcast = extra > (MAX_BROADCAST_STAGING_BYTES / size_of::<f32>()) as u64
            || expanded_left > MAX_ELEMENTS as u64
            || expanded_right > MAX_ELEMENTS as u64;
        plan.matrix = [batch, g.rows, g.inner, g.columns].map(|extent| extent as i32);
        plan.right_batch = right_batch as i32;
        plan.left = mapping(raw[0], &axes[0], &g.batch, [g.rows, g.inner], true);
        plan.right = mapping(raw[1], &axes[1], right_shape, [g.inner, g.columns], false);
        Ok(plan)
    }

    fn transposed_rhs_decode(&self, spec: &Spec, raw: [&[usize]; 2]) -> Option<i32> {
        let [batch, rows, inner, _] = self.matrix;
        if self.storage != 0
            || rows != 1
            || inner == 0
            || spec.alpha != 1.0
            || spec.transpose != [false, true]
            || spec.transpose_batch != [false, false]
        {
            return None;
        }
        let [prefix @ .., _, _] = raw[0] else {
            return None;
        };
        let [rhs_prefix @ .., _, _] = raw[1] else {
            return None;
        };
        if rhs_prefix.len() <= prefix.len() && rhs_prefix.iter().all(|&dim| dim == 1) {
            Some(1)
        } else if rhs_prefix == prefix {
            Some(batch)
        } else {
            None
        }
    }

    fn compile_broadcast(
        &self,
        builder: &mut Builder<'_>,
        left: Value,
        right: Value,
    ) -> Result<Value> {
        let [_, rows, inner, cols] = self.matrix;
        let [left_batch @ .., left_row, left_k] = self.left.strides.as_slice() else {
            return Err(failure("cannot project the left broadcast strides"));
        };
        let [right_batch @ .., right_k, right_col] = self.right.strides.as_slice() else {
            return Err(failure("cannot project the right broadcast strides"));
        };
        let grid = word_grid(self.output_elements as usize);
        let header = format!(
            r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int index = 4 * slice + lane;
    if (index >= args.output.Channels()) continue;
    int row = (index / {cols}) % {rows};
    int batch = index / {cols} / {rows};
    int a = row * {left_row};
    int b = (index % {cols}) * {right_col};
"#
        );
        let mut source = flat_program(grid, &[&header]);
        for (axis, &extent) in self.left.dimensions[..left_batch.len()]
            .iter()
            .enumerate()
            .rev()
        {
            if extent == 1 {
                continue;
            }
            let a_stride = left_batch[axis];
            let b_stride = if self.right_batch == 1 {
                0
            } else {
                right_batch[axis]
            };
            writeln!(
                source,
                "    int idx{axis} = batch % {extent};\n    a += idx{axis} * {a_stride};\n    b += idx{axis} * {b_stride};\n    batch /= {extent};",
            )
            .unwrap();
        }
        write!(
            source,
            r#"
    float sum = 0.0f;
    for (int k = 0; k < {inner}; ++k) {{
      int ai = a + k * {left_k};
      int bi = b + k * {right_k};
      sum += args.left.Read(0, 0, ai / 4)[ai % 4] * args.right.Read(0, 0, bi / 4)[bi % 4];
    }}
    result[lane] = sum;
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#
        )
        .unwrap();
        builder.named_shader_grid(
            [(c"left", left), (c"right", right)],
            [1, 1, 1, self.output_elements],
            Some(grid),
            &source,
        )
    }

    fn compile(&self, api: &Api) -> Result<crate::drift::HostExecutable> {
        let mut builder = Builder::new(api)?;
        let format = match self.storage {
            1 => Some(WordFormat::Float16),
            2 => Some(WordFormat::BFloat16),
            _ => None,
        };
        let [batch, rows, inner, columns] = self.matrix;
        let flat = [1, 1, 1, self.output_elements];
        if inner == 0 {
            // WordInput supplies a single zero word for an empty operand.
            let packed = format.is_some();
            let dummy_shape = [1, 1, 1, 1];
            let mut output_shape = flat;
            if packed {
                output_shape[3] = (self.output_elements + 1) / 2;
            }
            let grid = word_grid(output_shape[3] as usize);
            let source = flat_program(grid, &[FILL]);
            let output = if packed {
                let dummy = builder.word_input(dummy_shape)?;
                builder.named_word_shader([(c"dummy", dummy)], output_shape, Some(grid), &source)?
            } else {
                let dummy = builder.float_input(dummy_shape)?;
                builder.named_shader_grid([(c"dummy", dummy)], output_shape, Some(grid), &source)?
            };
            return builder.finish(&[output]);
        }
        let left = builder.flat_float_input(self.input_elements[0], format)?;
        let right = builder.flat_float_input(self.input_elements[1], format)?;
        let product = if self.direct_broadcast {
            self.compile_broadcast(&mut builder, left, right)?
        } else {
            let left = self
                .left
                .remap(&mut builder, left, [1, batch, rows, inner])?;
            let right =
                self.right
                    .remap(&mut builder, right, [1, self.right_batch, inner, columns])?;
            builder.dynamic_matmul(left, right, [1, batch, rows, columns])?
        };
        let mut result = builder.reshape(product, flat)?;
        if self.alpha != 1.0 {
            let alpha = builder.float_constant([1, 1, 1, 1], &[self.alpha])?;
            result = builder.elementwise(ElementwiseOperation::Mul, result, alpha, flat)?;
        }
        builder.finish_flat_float(result, self.output_elements, format)
    }
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(prepare_matrix(Spec::parse(node)?, backend))
}

pub(super) fn prepare_onnx(backend: Arc<Backend>) -> Box<dyn Kernel> {
    prepare_matrix(Spec::ONNX, backend)
}

fn prepare_matrix(spec: Spec, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(MatrixProduct {
        spec,
        backend,
        compiled: Mutex::new(None),
    })
}

struct Specialization {
    inputs: [Vec<usize>; 2],
    output: Vec<usize>,
    dtype: DataType,
    graph: Option<DeviceGraph>,
}

struct MatrixProduct {
    spec: Spec,
    backend: Arc<Backend>,
    compiled: Mutex<Option<Specialization>>,
}

impl Kernel for MatrixProduct {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        match inputs {
            [a, b] if a.present && b.present && a.dtype == b.dtype => {
                let plan = Plan::new(&self.spec, [a.shape, b.shape], a.dtype)?;
                Ok(Some(vec![plan.shape]))
            }
            _ => Err(failure(
                "bind two present matrix operands with the same dtype",
            )),
        }
    }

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
                let api = &self.backend.builder_api;
                let handle = if api.supports_subgroup()
                    && let Some(rhs_batch) =
                        plan.transposed_rhs_decode(&self.spec, [a.shape, b.shape])
                {
                    let [batch, _, inner, columns] = plan.matrix;
                    super::region::builder::transposed_rhs_decode(
                        api, batch, rhs_batch, inner, columns,
                    )?
                } else {
                    plan.compile(api)?
                };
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
        // An empty contraction compiles a single dummy input for its fill shader.
        let input_count = if a.byte_size() == 0 { 1 } else { 2 };
        // SAFETY: the dense output is exclusively borrowed for the synchronous backend call.
        unsafe {
            with_word_output(y.data_ptr_mut::<u8>(), y.byte_size(), |destination| {
                let status =
                    graph
                        .handle
                        .run(&sources[..input_count], &[destination.cast()], &mut error);
                if status != 0 {
                    return Err(diagnostic("execute matrix product", &error));
                }
                Ok(())
            })
        }
    }
}

const FILL: &str = r#"
  args.output.Write(args.dummy.Read(0, 0, 0), 0, 0, slice);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;

    #[test]
    fn matrix_plan_keeps_shared_weights_and_avoids_oversized_broadcast() {
        let dtype = DataType::Float16;
        let plan = Plan::new(&Spec::ONNX, [&[512, 1, 1024], &[1, 1024, 2048]], dtype).unwrap();
        assert_eq!(plan.right_batch, 1);
        assert_eq!(plan.right.dimensions, [1, 1024, 2048]);
        assert_eq!(plan.shape, [512, 1, 2048]);
        assert!(!plan.direct_broadcast);
        let plan = Plan::new(
            &Spec::ONNX,
            [&[128, 1, 1, 1024], &[1, 2, 1024, 2048]],
            dtype,
        )
        .unwrap();
        assert!(plan.direct_broadcast);
    }

    #[test]
    #[ignore = "requires the native Drift Metal backend"]
    fn metal_matrix_broadcast_reads_original_strides() -> anyhow::Result<()> {
        let path = std::env::var_os(crate::BACKEND_PATH)
            .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
        let backend = Arc::new(Backend::load(std::path::Path::new(&path))?);
        let kernel = prepare_matrix(Spec::ONNX, backend);
        let [batch, rows, inner] = [18, 1024, 1024];
        let left = (0..rows)
            .flat_map(|row| std::iter::repeat_n(1.0_f32 + (row % 2) as f32, inner))
            .collect::<Vec<_>>();
        let right = (0..batch)
            .flat_map(|batch| std::iter::repeat_n((batch + 1) as f32, inner))
            .collect::<Vec<_>>();
        let cpu = DeviceId::cpu();
        let mut output = vec![f32::NAN; batch * rows];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(left.as_ptr().cast()),
                    DataType::Float32,
                    &[1, rows, inner],
                    &[(rows * inner) as i64, inner as i64, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(right.as_ptr().cast()),
                    DataType::Float32,
                    &[batch, inner, 1],
                    &[inner as i64, 1, 1],
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(output.as_mut_ptr().cast()),
                DataType::Float32,
                &[batch, rows, 1],
                &[rows as i64, 1, 1],
                cpu,
            )],
        )?;
        for (index, result) in output.into_iter().enumerate() {
            let expected = (1 + index / rows) * (1 + index % rows % 2) * inner;
            assert_eq!(result, expected as f32, "output lane {index}");
        }
        Ok(())
    }
}
