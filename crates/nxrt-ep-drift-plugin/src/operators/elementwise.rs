//! Shape-specialized Rust lowering for Drift elementwise operations.

use std::collections::HashSet;
use std::sync::{Arc, LazyLock, Mutex};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMetadata, TensorMut, TensorView};
use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
use nxrt_ir::pattern::MatchSession;
use nxrt_ir::{Attribute, DataType, Dim, Graph, Node, Shape};
use nxrt_optimizer::RecognitionRule;
use nxrt_optimizer::recognition::{capture_node, capture_value};

use super::lowering_binary::{ElementwiseOperation, Operation};
use super::region::builder::{Builder, WordFormat};
use super::word_buffer::{WordInput, with_word_output};
use super::{
    Backend, BroadcastShape, DeviceGraph, DriftKernel, broadcast_shape, drift_shape, region,
    unary_shader,
};

pub(super) fn supports(arity: usize, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    shapes.len() == arity
        && dtypes.len() == arity
        && dtypes.iter().all(|&dtype| dtype == DataType::Float32)
        && match shapes {
            [left, right] => compatible_broadcast(left, right),
            _ => true,
        }
}

fn compatible_broadcast(left: &[Dim], right: &[Dim]) -> bool {
    if left.len().max(right.len()) > 4 {
        return left == right;
    }
    left.iter()
        .rev()
        .zip(right.iter().rev())
        .all(|(left, right)| {
            left.as_static()
                .zip(right.as_static())
                .is_none_or(|(left, right)| left == right || left == 1 || right == 1)
        })
}

pub(super) fn narrow_add_format(dtype: DataType) -> Option<WordFormat> {
    match dtype {
        DataType::Float16 if cfg!(target_endian = "little") => Some(WordFormat::Float16),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(WordFormat::BFloat16),
        _ => None,
    }
}

pub(super) fn narrow_add_ports<'g>(
    node: &Node,
    graph: &'g Graph,
    opset: u64,
) -> Option<[&'g nxrt_ir::Value; 3]> {
    if node.has_runtime_artifact()
        || !node.overload.is_empty()
        || !matches!(
            super::opcode(node, opset),
            Some(super::Lowering::Elementwise {
                code: super::ADD_CODE,
                ..
            })
        )
    {
        return None;
    }
    let ([Some(left), Some(right)], [Some(output)]) = (node.inputs(), node.outputs()) else {
        return None;
    };
    let [left, right, output] = [*left, *right, *output].map(|id| graph.value(id));
    let dtype = output.dtype();
    narrow_add_format(dtype)?;
    (left.dtype() == dtype && right.dtype() == dtype).then_some([left, right, output])
}

pub(super) fn claims_narrow_add(node: &Node, graph: &Graph, opset: u64) -> bool {
    let Some([left, right, output]) = narrow_add_ports(node, graph, opset) else {
        return false;
    };
    let (Some(left), Some(right), Some(output)) = (
        left.tensor_shape(),
        right.tensor_shape(),
        output.tensor_shape(),
    ) else {
        return false;
    };
    // Native can allocate a caller-sized plugin output from bound symbols
    // before Compute. Without a static bound those symbols prove no GPU limit.
    let bounded = output.contains(&Dim::Static(0))
        || nxrt_ir::as_static_shape(output)
            .is_some_and(|shape| super::checked_dims(&shape).is_some());
    bounded && supports_narrow_add(left, right)
}

fn supports_narrow_add(left: &[Dim], right: &[Dim]) -> bool {
    match (
        nxrt_ir::as_static_shape(left),
        nxrt_ir::as_static_shape(right),
    ) {
        (Some(left), Some(right)) => NarrowAddGeometry::checked(&left, &right).is_ok(),
        _ => compatible_broadcast(left, right),
    }
}

pub(super) enum NarrowAddGeometry {
    Empty(Vec<usize>),
    Dense(BroadcastShape),
}

impl NarrowAddGeometry {
    pub(super) fn checked(left: &[usize], right: &[usize]) -> Result<Self> {
        if (left.len().max(right.len()) <= 4 || left == right)
            && (left.contains(&0) || right.contains(&0))
        {
            return nxrt_ir::broadcast_shapes(left, right)
                .map(Self::Empty)
                .map_err(|error| EpError::KernelFailed(format!("ML Drift narrow Add: {error}")));
        }
        broadcast_shape(&[left, right])
            .map(Self::Dense)
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift narrow Add cannot broadcast inputs {left:?} and {right:?}; use compatible shapes within GPU indexing limits (rank at most four for unequal shapes)"
                ))
            })
    }

    fn output(&self) -> &[usize] {
        match self {
            Self::Empty(shape) => shape,
            Self::Dense(geometry) => &geometry.output,
        }
    }
}

pub(super) fn compile(
    backend: &Backend,
    name: &str,
    code: u32,
    arity: usize,
    shapes: &[Vec<usize>],
) -> Result<DriftKernel> {
    if arity == 2 {
        let shape = broadcast_shape(shapes).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift cannot broadcast {name} inputs {shapes:?}"
            ))
        })?;
        let handle = region::builder::broadcast(
            &backend.builder_api,
            code,
            shape.left,
            shape.right,
            shape.output_bhwc,
        )?;
        return Ok(DriftKernel {
            handle,
            output_shapes: vec![Some(shape.output)],
            input_shapes: shapes.to_vec(),
        });
    }
    let shape = drift_shape(shapes).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "ML Drift {name} requires equal nonempty inputs, got {shapes:?}"
        ))
    })?;
    let channels = shape.iter().product();
    let handle = unary_shader::compile(&backend.builder_api, channels, code)?;
    Ok(DriftKernel {
        handle,
        output_shapes: vec![Some(shapes[0].clone())],
        input_shapes: shapes.to_vec(),
    })
}

pub(super) fn prepare(
    backend: Arc<Backend>,
    name: String,
    code: u32,
    arity: usize,
) -> Box<dyn Kernel> {
    from_parts(backend, name, Program::Pointwise(code), arity, None)
}

pub(super) fn prepare_word_arithmetic(
    backend: Arc<Backend>,
    name: String,
    float: u32,
    integer: u32,
    host: Option<Box<dyn Kernel>>,
) -> Box<dyn Kernel> {
    let arithmetic = super::bitwise::prepare_arithmetic(integer, Arc::clone(&backend), host);
    from_parts(
        backend,
        name,
        Program::Pointwise(float),
        2,
        Some(Mutex::new(arithmetic)),
    )
}

pub(super) fn prepare_softmax(backend: Arc<Backend>) -> Box<dyn Kernel> {
    from_parts(backend, "Softmax".into(), Program::Softmax, 1, None)
}

pub(super) fn swish_alpha(node: &Node, opset: u64) -> Option<f32> {
    if !node.is_default_domain()
        || node.op_type != "Swish"
        || opset < 24
        || !matches!(node.inputs(), [Some(_)])
        || !matches!(node.outputs(), [Some(_)])
    {
        return None;
    }
    match node.attributes.len() {
        0 => Some(1.),
        1 => node.attr("alpha")?.as_float(),
        _ => None,
    }
}

pub(super) fn prepare_swish(backend: Arc<Backend>, alpha: f32) -> Box<dyn Kernel> {
    from_parts(backend, "Swish".into(), Program::Swish(alpha), 1, None)
}

use crate::drift::DRIFT_DOMAIN as DOMAIN;

pub(super) const SIGMOID_MUL: &str = "SigmoidMul";

pub(super) fn sigmoid_mul_slot(node: &Node, opset: u64) -> Option<usize> {
    if node.domain() != DOMAIN
        || node.op_type != SIGMOID_MUL
        || opset != 1
        || !matches!(node.inputs(), [Some(_), Some(_)])
        || !matches!(node.outputs(), [Some(_)])
        || node.attributes.len() != 1
    {
        return None;
    }
    match node.attr("sigmoid_slot")?.as_int()? {
        slot @ 0..=1 => Some(slot as usize),
        _ => None,
    }
}

pub(super) fn claims_sigmoid_mul(node: &Node, graph: &Graph) -> bool {
    let opset = graph.effective_opset(node).unwrap_or(0);
    if sigmoid_mul_slot(node, opset).is_none() {
        return false;
    }
    let [Some(left_id), Some(right_id)] = node.inputs() else {
        return false;
    };
    let (left, right) = (graph.value(*left_id), graph.value(*right_id));
    let (Some(left_shape), Some(right_shape)) = (left.tensor_shape(), right.tensor_shape()) else {
        return false;
    };
    supports(
        2,
        &[left_shape.clone(), right_shape.clone()],
        &[left.dtype(), right.dtype()],
    )
}

pub(super) fn prepare_sigmoid_mul(backend: Arc<Backend>, slot: usize) -> Box<dyn Kernel> {
    from_parts(
        backend,
        SIGMOID_MUL.into(),
        Program::SigmoidMul(slot),
        2,
        None,
    )
}

static SIGMOID_MUL_RULE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "ML Drift SigmoidMul",
        "(a, b) => {
            sig = Sigmoid(a)
            out = Mul(sig, b) | Mul(b, sig)
            return out
        }",
        "out",
    )
    .expect("built-in SigmoidMul pattern must compile; fix its textual definition")
});

pub(super) struct FuseSigmoidMul;

impl OptimizationPass for FuseSigmoidMul {
    fn name(&self) -> &str {
        "MLDriftFuseSigmoidMul"
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        let standard = |node: &Node, name: &str, since: u64| {
            node.is_default_domain()
                && node.op_type == name
                && node.overload.is_empty()
                && node.attributes.is_empty()
                && !node.has_runtime_artifact()
                && graph
                    .effective_opset(node)
                    .is_some_and(|opset| opset >= since)
        };
        let session = MatchSession::new(graph)?;
        let mut claimed = HashSet::new();
        let mut groups = Vec::new();
        for (_, matched) in SIGMOID_MUL_RULE.candidates(&session)? {
            let sig_id = capture_node(&matched, "sig")?;
            let mul_id = capture_node(&matched, "out")?;
            if claimed.contains(&sig_id) || claimed.contains(&mul_id) {
                continue;
            }
            let sigmoid = graph.node(sig_id);
            let mul = graph.node(mul_id);
            if !standard(mul, "Mul", 7) || !standard(sigmoid, "Sigmoid", 6) {
                continue;
            }
            let input = capture_value(&matched, "a")?;
            let other = capture_value(&matched, "b")?;
            let intermediate = capture_value(&matched, "sig")?;
            let output = capture_value(&matched, "out")?;
            if other == intermediate
                || graph.value(intermediate).dtype() != DataType::Float32
                || graph.value(output).dtype() != DataType::Float32
            {
                continue;
            }
            let slot = usize::from(mul.inputs()[1] == Some(intermediate));
            let operands = if slot == 0 {
                [input, other]
            } else {
                [other, input]
            };
            let [left, right] = operands.map(|id| graph.value(id));
            let (Some(left_shape), Some(right_shape)) = (left.tensor_shape(), right.tensor_shape())
            else {
                continue;
            };
            if !supports(
                2,
                &[left_shape.clone(), right_shape.clone()],
                &[left.dtype(), right.dtype()],
            ) {
                continue;
            }
            let mut fused = Node::new(
                mul.id(),
                SIGMOID_MUL,
                operands.into_iter().map(Some).collect(),
                vec![output],
            );
            fused.set_domain(DOMAIN);
            fused.version = Some(1);
            fused.name.clone_from(&mul.name);
            fused
                .attributes
                .insert("sigmoid_slot".into(), Attribute::Int(slot as i64));
            claimed.insert(sig_id);
            claimed.insert(mul_id);
            groups.push((vec![sig_id, mul_id], fused));
        }
        if !groups.is_empty() {
            graph.ensure_opset_import(DOMAIN, 1);
        }
        let outputs = graph.outputs().iter().copied().collect();
        graph.replace_node_groups(groups, &outputs);
        Ok(())
    }
}

enum Program {
    Pointwise(u32),
    Swish(f32),
    SigmoidMul(usize),
    Softmax,
}

impl Program {
    fn narrow_format(&self, dtype: DataType) -> Option<WordFormat> {
        match self {
            Self::Pointwise(super::ADD_CODE) => narrow_add_format(dtype),
            _ => None,
        }
    }

    fn resolve_output_shape(
        &self,
        name: &str,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Vec<usize>> {
        match inputs {
            [input] => Ok(input.shape.to_vec()),
            [left, right]
                if self.narrow_format(left.dtype).is_some()
                    || self.narrow_format(right.dtype).is_some() =>
            {
                if left.dtype != right.dtype {
                    return Err(EpError::KernelFailed(format!(
                        "ML Drift narrow Add requires matching operand dtypes, got {:?} and {:?}",
                        left.dtype, right.dtype
                    )));
                }
                Ok(match NarrowAddGeometry::checked(left.shape, right.shape)? {
                    NarrowAddGeometry::Empty(shape) => shape,
                    NarrowAddGeometry::Dense(geometry) => geometry.output,
                })
            }
            [left, right] => nxrt_ir::broadcast_shapes(left.shape, right.shape)
                .map_err(|error| EpError::KernelFailed(format!("ML Drift {name}: {error}"))),
            _ => Err(EpError::KernelFailed(format!(
                "ML Drift {name} has invalid arity"
            ))),
        }
    }
}

fn from_parts(
    backend: Arc<Backend>,
    name: String,
    program: Program,
    arity: usize,
    integer: Option<Mutex<Box<dyn Kernel>>>,
) -> Box<dyn Kernel> {
    Box::new(Elementwise {
        backend,
        name,
        program,
        arity,
        compiled: Mutex::new(None),
        integer,
    })
}

struct Elementwise {
    backend: Arc<Backend>,
    name: String,
    program: Program,
    arity: usize,
    compiled: Mutex<Option<Compiled>>,
    integer: Option<Mutex<Box<dyn Kernel>>>,
}

enum Compiled {
    Float(DriftKernel),
    Narrow(NarrowAdd),
}

struct NarrowAdd {
    graph: DeviceGraph,
    input_shapes: [Vec<usize>; 2],
    format: WordFormat,
}

impl NarrowAdd {
    fn compile(
        backend: &Arc<Backend>,
        input_shapes: [Vec<usize>; 2],
        format: WordFormat,
        geometry: BroadcastShape,
    ) -> Result<Self> {
        let mut builder = Builder::new(&backend.builder_api)?;
        let left = builder.flat_float_input(geometry.left.iter().product(), Some(format))?;
        let left = builder.reshape(left, geometry.left)?;
        let right = builder.flat_float_input(geometry.right.iter().product(), Some(format))?;
        let right = builder.reshape(right, geometry.right)?;
        let result = builder.broadcast_binary(
            Operation::Elementwise(ElementwiseOperation::Add),
            left,
            right,
            geometry.output_bhwc,
        )?;
        let count = geometry.output_bhwc.iter().product();
        let result = builder.reshape(result, [1, 1, 1, count])?;
        // Store the rounded result at each ONNX Add boundary.
        let handle = builder.finish_flat_float(result, count, Some(format))?;
        Ok(Self {
            graph: DeviceGraph {
                handle,
                backend: Arc::clone(backend),
            },
            input_shapes,
            format,
        })
    }
}

impl Kernel for Elementwise {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if inputs.len() != self.arity || inputs.iter().any(|input| !input.present) {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {} requires {} present operands",
                self.name, self.arity
            )));
        }
        Ok(Some(vec![
            self.program.resolve_output_shape(&self.name, inputs)?,
        ]))
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        if let Some(integer) = &self.integer
            && inputs
                .first()
                .is_some_and(|input| input.dtype == DataType::Int64)
        {
            return integer
                .lock()
                .map_err(|_| {
                    EpError::KernelFailed(format!(
                        "ML Drift {} integer dispatch lock is poisoned",
                        self.name
                    ))
                })?
                .execute(inputs, outputs);
        }
        let [output] = outputs else {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {} requires one output",
                self.name
            )));
        };
        let narrow = inputs.first().and_then(|input| {
            self.program
                .narrow_format(input.dtype)
                .map(|format| (input.dtype, format))
        });
        let dtype = narrow.map_or(DataType::Float32, |(dtype, _)| dtype);
        if inputs.len() != self.arity
            || inputs
                .iter()
                .any(|input| input.is_absent() || input.dtype != dtype || !input.is_contiguous())
            || output.is_absent()
            || output.dtype != dtype
            || !output.is_contiguous()
        {
            let expected = if narrow.is_some() {
                format!("{dtype:?}")
            } else {
                "FP32".into()
            };
            return Err(EpError::KernelFailed(format!(
                "ML Drift {} requires dense {expected} operands",
                self.name
            )));
        }
        if let Some((_, format)) = narrow {
            return self.execute_narrow_add(inputs, output, format);
        }
        let expected = match inputs {
            [input] => input.shape.to_vec(),
            [left, right] => {
                nxrt_ir::broadcast_shapes(left.shape, right.shape).map_err(|error| {
                    EpError::KernelFailed(format!("ML Drift {}: {error}", self.name))
                })?
            }
            _ => {
                return Err(EpError::KernelFailed(format!(
                    "ML Drift {} has invalid arity",
                    self.name
                )));
            }
        };
        if output.shape != expected {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {} expected output shape {expected:?}, got {:?}",
                self.name, output.shape
            )));
        }
        if expected.contains(&0) {
            return Ok(());
        }
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(format!("ML Drift {} graph cache is poisoned", self.name))
        })?;
        if let Some(Compiled::Float(kernel)) = compiled.as_ref()
            && kernel
                .input_shapes
                .iter()
                .map(Vec::as_slice)
                .eq(inputs.iter().map(|input| input.shape))
        {
            return kernel.execute(inputs, outputs);
        }
        let shapes = inputs
            .iter()
            .map(|input| input.shape.to_vec())
            .collect::<Vec<_>>();
        let kernel = match self.program {
            Program::Pointwise(code) => {
                compile(&self.backend, &self.name, code, self.arity, &shapes)?
            }
            Program::SigmoidMul(slot) => {
                let geometry = broadcast_shape(&shapes).ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "ML Drift SigmoidMul cannot broadcast {shapes:?}"
                    ))
                })?;
                let mut builder = region::builder::Builder::new(&self.backend.builder_api)?;
                let left = builder.float_input(geometry.left)?;
                let right = builder.float_input(geometry.right)?;
                let shader = super::binary_shader::BinaryShader::SigmoidMul(slot).source(
                    geometry.left,
                    geometry.right,
                    geometry.output_bhwc,
                );
                let output = builder.named_shader(
                    [(c"left", left), (c"right", right)],
                    geometry.output_bhwc,
                    &shader,
                )?;
                DriftKernel {
                    handle: builder.finish(&[output])?,
                    input_shapes: shapes,
                    output_shapes: vec![Some(geometry.output)],
                }
            }
            Program::Swish(alpha) => {
                // Single-pass 3D-grid fused Swish: avoids allocating an extra
                // full-size intermediate tensor and avoids 1D Z-grid stalls on
                // large 5D video VAE tensors (e.g. 94 MB `1x256x9x160x256`).
                let wire = drift_shape(&shapes).ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "ML Drift Swish exceeds GPU limits for {expected:?}"
                    ))
                })?;
                let channels: i32 = wire.iter().product();
                let slices = (channels + 3) / 4;
                let neg_alpha = (-alpha).to_bits();
                let shader = format!(
                    r#"
MAIN_FUNCTION($0) {{
  int slice = ucl::GetGlobalId<0>();
  if (slice >= args.output.Slices()) return;
  float4 v = args.input.Read(0, 0, slice);
  float k = ucl::Reinterpret<uint, float>({neg_alpha}u);
  float4 y_out = v / (ucl::Init<float4>(1.0f) + exp(v * k));
  args.output.Write(y_out, 0, 0, slice);
}}
"#
                );
                let mut builder = region::builder::Builder::new(&self.backend.builder_api)?;
                let x = builder.float_input([1, 1, 1, channels])?;
                let wg_x = if slices >= 64 { 64 } else { 32 };
                let out = builder.named_shader_workgroup(
                    [(c"input", x)],
                    [1, 1, 1, channels],
                    [slices, 1, 1],
                    [wg_x, 1, 1],
                    &shader,
                )?;
                let handle = builder.finish(&[out])?;
                DriftKernel {
                    handle,
                    input_shapes: shapes,
                    output_shapes: vec![Some(expected)],
                }
            }
            Program::Softmax => {
                let shape = super::bhwc(&shapes[0]).ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "ML Drift Softmax cannot bind shape {:?}",
                        shapes[0]
                    ))
                })?;
                let handle = region::builder::layout(
                    &self.backend.builder_api,
                    shape,
                    region::builder::LayoutPrimitive::Softmax,
                )?;
                DriftKernel {
                    handle,
                    input_shapes: shapes,
                    output_shapes: vec![Some(expected)],
                }
            }
        };
        let Compiled::Float(kernel) = compiled.insert(Compiled::Float(kernel)) else {
            unreachable!("just installed the FP32 executable")
        };
        kernel.execute(inputs, outputs)
    }
}

impl Elementwise {
    fn execute_narrow_add(
        &self,
        inputs: &[TensorView<'_>],
        output: &mut TensorMut<'_>,
        format: WordFormat,
    ) -> Result<()> {
        let [left, right] = inputs else {
            return Err(EpError::KernelFailed(
                "ML Drift narrow Add requires two inputs".into(),
            ));
        };
        let inputs = [left, right];
        let geometry = NarrowAddGeometry::checked(left.shape, right.shape)?;
        if output.shape != geometry.output() {
            return Err(EpError::KernelFailed(format!(
                "ML Drift narrow Add expected output shape {:?}, got {:?}",
                geometry.output(),
                output.shape
            )));
        }
        if !output.device.is_host_accessible()
            || inputs
                .iter()
                .any(|input| !input.device.is_host_accessible())
        {
            return Err(EpError::KernelFailed(
                "ML Drift narrow Add requires host-accessible FP16 or BF16 buffers".into(),
            ));
        }
        for input in inputs {
            input.validate()?;
        }
        output.validate()?;
        let NarrowAddGeometry::Dense(geometry) = geometry else {
            return Ok(());
        };
        let mut cache = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift narrow Add graph cache is poisoned; recreate the Session".into(),
            )
        })?;
        if let Some(Compiled::Narrow(kernel)) = cache.as_ref()
            && kernel.format == format
            && kernel.input_shapes.each_ref().map(Vec::as_slice) == inputs.map(|input| input.shape)
        {
            return kernel.run(inputs, output);
        }
        let kernel = NarrowAdd::compile(
            &self.backend,
            inputs.map(|input| input.shape.to_vec()),
            format,
            geometry,
        )?;
        let Compiled::Narrow(kernel) = cache.insert(Compiled::Narrow(kernel)) else {
            unreachable!("just installed the narrow Add executable")
        };
        kernel.run(inputs, output)
    }
}

impl NarrowAdd {
    fn run(&self, inputs: [&TensorView<'_>; 2], output: &mut TensorMut<'_>) -> Result<()> {
        let sources = inputs.map(|input| {
            // SAFETY: the validated nonempty input spans its logical dense bytes.
            WordInput::new(unsafe {
                std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
            })
        });
        let pointers = sources.each_ref().map(|input| input.as_ptr().cast());
        let mut error = [0; 1024];
        // SAFETY: the validated dense destination is borrowed until synchronous completion.
        unsafe {
            with_word_output(
                output.data_ptr_mut::<u8>(),
                output.byte_size(),
                |destination| {
                    let status =
                        self.graph
                            .handle
                            .run(&pointers, &[destination.cast()], &mut error);
                    if status != 0 {
                        return Err(super::diagnostic("execute narrow Add", &error));
                    }
                    Ok(())
                },
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{NodeId, static_shape};

    #[test]
    fn narrow_add_rejects_broadcast_output_beyond_gpu_indexing() {
        assert!(!supports_narrow_add(
            &static_shape([65_536, 1]),
            &static_shape([1, 65_536])
        ));
        let inputs = [
            TensorMetadata::new(DataType::Float16, &[65_536, 1], true),
            TensorMetadata::new(DataType::Float16, &[1, 65_536], true),
        ];
        let error = Program::Pointwise(super::super::ADD_CODE)
            .resolve_output_shape("Add", &inputs)
            .expect_err("oversized broadcast must fail before output allocation");
        assert!(error.to_string().contains("GPU indexing limits"), "{error}");
    }

    #[test]
    fn sigmoid_mul_fusion_keeps_operand_order_and_preserves_observable_sigmoid() {
        for sigmoid_slot in [0, 1] {
            for exposed in [false, true] {
                let mut graph = Graph::new();
                graph.set_opset_import(String::new(), 18);
                let rows = Dim::Symbolic(graph.intern_symbol("rows"));
                let x =
                    graph.create_named_value("x", DataType::Float32, vec![rows, Dim::Static(1)]);
                let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 3]));
                let gate =
                    graph.create_named_value("gate", DataType::Float32, vec![rows, Dim::Static(1)]);
                let output = graph.create_named_value(
                    "output",
                    DataType::Float32,
                    vec![rows, Dim::Static(3)],
                );
                graph.add_input(x);
                graph.add_input(y);
                graph.add_output(output);
                if exposed {
                    graph.add_output(gate);
                }
                graph.insert_node(Node::new(NodeId(0), "Sigmoid", vec![Some(x)], vec![gate]));
                let mut args = vec![Some(y); 2];
                args[sigmoid_slot] = Some(gate);
                graph.insert_node(Node::new(NodeId(1), "Mul", args, vec![output]));
                FuseSigmoidMul.run(&mut graph, &PassContext::new()).unwrap();
                graph.validate().unwrap();
                if exposed {
                    assert_eq!(graph.nodes().len(), 2);
                } else {
                    assert_eq!(graph.nodes().len(), 1);
                    let fused = graph.nodes().values().next().unwrap();
                    assert_eq!(fused.domain(), crate::drift::DRIFT_DOMAIN);
                    assert_eq!(
                        graph.opset_imports().get(crate::drift::DRIFT_DOMAIN),
                        Some(&1)
                    );
                    assert!(claims_sigmoid_mul(fused, &graph));
                    assert_eq!(sigmoid_mul_slot(fused, 1), Some(sigmoid_slot));
                    assert_eq!(fused.inputs()[sigmoid_slot], Some(x));
                    assert_eq!(fused.inputs()[1 - sigmoid_slot], Some(y));
                }
            }
        }
    }
}
