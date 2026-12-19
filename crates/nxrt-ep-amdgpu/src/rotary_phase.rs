use std::{
    collections::HashSet,
    ffi::c_void,
    sync::{Arc, LazyLock},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMetadata, TensorMut, TensorView};
use nxrt_ir::graph_rewrite::{self, ClosedReplacement, OptimizationPass, PassContext};
use nxrt_ir::pattern::{
    BoundaryPolicy, Match, MatchBudgetScope, MatchOptions, MatchSession, Pattern,
};
use nxrt_ir::{Attribute, DataType, DeviceId, Dim, Graph, Node, Value, ValueId, WeightRef};

use crate::hip::{HipKernel, overlaps, ptr_arg};

const DOMAIN: &str = "pkg.nxrt._private.amdgpu";
const OP: &str = "RotaryPhase";
const VERSION: u64 = 1;
const THREADS: u32 = 128;
const FLOAT: DataType = DataType::Float32;
const POSITIONS: DataType = DataType::Int64;

static PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(
        r"
        (positions, axes, frequency) => {
            cast = Cast(positions)
            column = Unsqueeze(cast, axes)
            phase = Mul(column, frequency) | Mul(frequency, column)
            cosine = Cos(phase)
            sine = Sin(phase)
            return cosine, sine
        }",
    )
    .expect("AMD rotary-phase pattern must compile")
});

pub(crate) struct Fuse;

struct PhaseProof {
    inputs: [ValueId; 2],
    outputs: [ValueId; 2],
}

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "amdgpu-fuse-rotary-phase"
    }

    fn run(&self, _: &mut Graph, _: &PassContext) -> graph_rewrite::Result<()> {
        // The strict Device adapter proves and binds this region. A direct
        // session has no corresponding source-region admission contract.
        Ok(())
    }

    fn closed_replacements(&self, graph: &Graph) -> graph_rewrite::Result<Vec<ClosedReplacement>> {
        if graph.opset_import("") != Some(crate::ONNX_OPSET) {
            return Ok(Vec::new());
        }
        let session = MatchSession::new(graph)?;
        let mut claimed = HashSet::new();
        let mut replacements = Vec::new();
        for matched in session.find_matches(
            &PATTERN,
            MatchOptions {
                boundary: BoundaryPolicy::OrtBoundary,
                budget_scope: MatchBudgetScope::Root,
                ..Default::default()
            },
        )? {
            if matched.nodes().iter().any(|id| claimed.contains(id)) {
                continue;
            }
            if let Some(replacement) = prove(graph, &matched)? {
                claimed.extend(matched.nodes().iter().copied());
                replacements.push(ClosedReplacement {
                    source_nodes: matched.nodes().to_vec(),
                    replacement,
                });
            }
        }
        Ok(replacements)
    }
}

fn prove(graph: &Graph, matched: &Match<'_>) -> graph_rewrite::Result<Option<Node>> {
    for &id in matched.nodes() {
        let node = graph.node(id);
        let attrs = &node.attributes;
        if !node.overload.is_empty()
            || node.has_runtime_artifact()
            || graph.effective_opset(node) != Some(crate::ONNX_OPSET)
            || match node.op_type.as_str() {
                "Cast" => {
                    attrs.get("to").and_then(Attribute::as_int) != Some(i64::from(FLOAT.to_onnx()))
                        || attrs.iter().any(|(name, attr)| {
                            name != "to" && !(name == "saturate" && attr.as_int() == Some(1))
                        })
                }
                _ => !attrs.is_empty(),
            }
        {
            return Ok(None);
        }
    }
    let capture = |name| {
        matched.value(name).map(|value| {
            value
                .expect("fixed AMD rotary pattern binds each value")
                .id()
        })
    };
    let positions = capture("positions")?;
    let axes = capture("axes")?;
    let frequency = capture("frequency")?;
    let cosine = capture("cosine")?;
    let sine = capture("sine")?;
    if [cosine, sine]
        .into_iter()
        .any(|id| !graph.value(id).is_graph_output() && graph.uses(id).is_empty())
    {
        return Ok(None);
    }
    let Some(WeightRef::Inline(axes_data)) = graph
        .initializer(axes)
        .filter(|_| graph.is_constant_initializer(axes))
    else {
        return Ok(None);
    };
    let Ok(bytes) = <[u8; 8]>::try_from(axes_data.data.as_ref()) else {
        return Ok(None);
    };
    if axes_data.dtype != POSITIONS
        || axes_data.dims != [1]
        || graph.value(axes).dtype() != POSITIONS
        || graph.value(axes).tensor_shape().map(Vec::as_slice) != Some(&[Dim::Static(1)])
        || nxrt_ir::try_resolve_axis(i64::from_le_bytes(bytes), 3) != Some(2)
    {
        return Ok(None);
    }
    let Some(shape) = phase_shape(graph.value(positions), graph.value(frequency)) else {
        return Ok(None);
    };
    let mut column = shape;
    column[2] = Dim::Static(1);
    for (name, expected) in [
        ("cast", &shape[..2]),
        ("column", &column[..]),
        ("phase", &shape[..]),
        ("cosine", &shape[..]),
        ("sine", &shape[..]),
    ] {
        let value = graph.value(capture(name)?);
        if value.dtype() != FLOAT
            || value.tensor_shape().map(Vec::as_slice) != Some(expected)
            || !dense(value)
        {
            return Ok(None);
        }
    }
    let mut node = Node::new(
        graph
            .value(cosine)
            .producer()
            .expect("defined pattern output"),
        OP,
        vec![Some(positions), Some(frequency)],
        vec![cosine, sine],
    );
    node.set_domain(DOMAIN);
    node.version = Some(VERSION as i64);
    node.set_required_runtime_artifact(Arc::new(PhaseProof {
        inputs: [positions, frequency],
        outputs: [cosine, sine],
    }));
    Ok(Some(node))
}

fn dense(value: &Value) -> bool {
    value.layout.strides.is_none()
        || nxrt_ir::as_static_shape(value.shape())
            .is_some_and(|shape| value.layout.is_contiguous(&shape))
}

fn phase_shape(positions: &Value, frequency: &Value) -> Option<[Dim; 3]> {
    let [batch, seq] = positions.tensor_shape()?.as_slice() else {
        return None;
    };
    let [Dim::Static(width)] = frequency.tensor_shape()?.as_slice() else {
        return None;
    };
    (positions.dtype() == POSITIONS
        && frequency.dtype() == FLOAT
        && *width > 0
        && dense(positions)
        && dense(frequency))
    .then_some([*batch, *seq, Dim::Static(*width)])
}

pub(crate) fn matches(node: &Node) -> bool {
    node.domain() == DOMAIN && node.op_type == OP
}

pub(crate) fn check_node(graph: &Graph, node: &Node, opset: u64) -> Result<()> {
    let ([Some(positions), Some(frequency)], [Some(cosine), Some(sine)]) =
        (node.inputs(), node.outputs())
    else {
        return Err(unavailable("bind positions, frequency, cosine and sine"));
    };
    if !matches(node)
        || opset != VERSION
        || !node.overload.is_empty()
        || !node.attributes.is_empty()
    {
        return Err(unavailable("use the version-1 AMD rotary-phase rewrite"));
    }
    if !graph.owns_required_runtime_artifact(node)
        || node.runtime_artifact::<PhaseProof>().is_none_or(|proof| {
            proof.inputs != [*positions, *frequency] || proof.outputs != [*cosine, *sine]
        })
    {
        return Err(unavailable(
            "missing graph-owned proof for these ordered operands and results; compile the closed standard ONNX rotary region instead of authoring or transplanting a private node",
        ));
    }
    let expected = phase_shape(graph.value(*positions), graph.value(*frequency)).ok_or_else(|| {
        unavailable("bind dense INT64 [batch, sequence] positions and a known nonempty FP32 frequency vector")
    })?;
    if [cosine, sine].iter().any(|&&id| {
        let result = graph.value(id);
        result.dtype() != FLOAT
            || result.tensor_shape().map(Vec::as_slice) != Some(&expected)
            || !dense(result)
    }) {
        return Err(unavailable(
            "bind both dense FP32 results with shape [batch, sequence, frequency width]",
        ));
    }
    Ok(())
}

fn unavailable(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU rotary phase: {reason}"))
}

fn geometry(inputs: &[TensorMetadata<'_>]) -> Result<([usize; 3], usize, u32)> {
    let [positions, frequency] = inputs else {
        return Err(unavailable("bind positions and frequency"));
    };
    let (&[batch, seq], &[width]) = (positions.shape, frequency.shape) else {
        return Err(unavailable(format!(
            "expected rank-2 positions and rank-1 frequency, got {:?} and {:?}",
            positions.shape, frequency.shape
        )));
    };
    if !positions.present
        || !frequency.present
        || positions.dtype != POSITIONS
        || frequency.dtype != FLOAT
        || width == 0
    {
        return Err(unavailable(format!(
            "bind present INT64 positions and nonempty FP32 frequency, got {positions:?} and {frequency:?}"
        )));
    }
    let output = [batch, seq, width];
    let limit = isize::MAX as usize;
    let count = nxrt_ir::checked_numel(&output)
        .filter(|&n| n <= limit / size_of::<f32>())
        .filter(|_| width <= limit / size_of::<f32>())
        .filter(|&n| n / width <= limit / size_of::<i64>())
        .and_then(|n| Some((n, u32::try_from(n.div_ceil(THREADS as usize)).ok()?)))
        .filter(|&(_, blocks)| blocks.checked_mul(THREADS).is_some())
        .ok_or_else(|| unavailable(format!(
            "shape {output:?} exceeds HIP grid or addressable storage limits; split batch or sequence"
        )))?;
    Ok((output, count.0, count.1))
}

pub(crate) struct RotaryPhase {
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
}

impl Kernel for RotaryPhase {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let (output, _, _) = geometry(inputs)?;
        Ok(Some(vec![output.to_vec(), output.to_vec()]))
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([positions, frequency], [cosine, sine]) = (inputs, outputs) else {
            return Err(unavailable("bind positions, frequency, cosine and sine"));
        };
        let (shape, count, blocks) = geometry(&[
            TensorMetadata::new(positions.dtype, positions.shape, !positions.is_absent()),
            TensorMetadata::new(frequency.dtype, frequency.shape, !frequency.is_absent()),
        ])?;
        for input in inputs {
            input.validate()?;
            if input.device != self.device || !input.is_contiguous() {
                return Err(unavailable(format!(
                    "bind dense positions and frequency on {:?}",
                    self.device
                )));
            }
        }
        for output in [&*cosine, &*sine] {
            output.validate()?;
            if output.device != self.device
                || !output.is_contiguous()
                || output.is_absent()
                || output.dtype != FLOAT
                || output.shape != shape
            {
                return Err(unavailable(format!(
                    "bind both outputs as dense FP32 {shape:?} on {:?}; got {:?} on {:?}",
                    self.device, output.shape, output.device
                )));
            }
        }
        if count == 0 {
            return Ok(());
        }

        let mut pos = positions.data_ptr::<c_void>();
        let mut freq = frequency.data_ptr::<c_void>();
        let mut cos = cosine.data_ptr_mut::<c_void>();
        let mut sin = sine.data_ptr_mut::<c_void>();
        let bytes = count * size_of::<f32>();
        if !pos.addr().is_multiple_of(align_of::<i64>())
            || [freq.addr(), cos.addr(), sin.addr()]
                .into_iter()
                .any(|addr| !addr.is_multiple_of(align_of::<f32>()))
        {
            return Err(unavailable(
                "bind naturally aligned device operands and results",
            ));
        }
        if overlaps(cos.addr(), bytes, sin.addr(), bytes)
            || [cos.addr(), sin.addr()].into_iter().any(|out| {
                overlaps(out, bytes, pos.addr(), positions.byte_size())
                    || overlaps(out, bytes, freq.addr(), frequency.byte_size())
            })
        {
            return Err(unavailable(
                "bind disjoint writable cosine and sine storage outside both inputs",
            ));
        }
        let mut count = count as u64;
        let mut width = shape[2] as u64;
        let mut args = [
            ptr_arg(&mut pos),
            ptr_arg(&mut freq),
            ptr_arg(&mut cos),
            ptr_arg(&mut sin),
            ptr_arg(&mut count),
            ptr_arg(&mut width),
        ];
        // SAFETY: ABI, device, extent, alignment and disjointness were checked;
        // launch synchronizes before the device borrows end.
        unsafe { self.kernel.launch(blocks, THREADS, &mut args) }
    }
}

#[cfg(test)]
#[path = "rotary_phase_tests.rs"]
mod tests;
