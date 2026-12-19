use std::{
    collections::HashSet,
    ffi::c_void,
    sync::{Arc, LazyLock},
};

use nxrt_ep_api::{Kernel, Result, TensorMetadata, TensorMut, TensorView};
use nxrt_ir::{
    DataType, DeviceId, Graph, Node, ValueId,
    graph_rewrite::{self, ClosedReplacement, OptimizationPass, PassContext},
    pattern::{BoundaryPolicy, MatchBudgetScope, MatchOptions, MatchSession, Pattern},
};

use crate::{
    add, fp32_pair,
    hip::{HipKernel, overlaps, ptr_arg},
    rms_norm,
};

const DOMAIN: &str = "pkg.nxrt._private.amdgpu";
pub(crate) const OP: &str = "ResidualRms";

static PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(
        r"
    (lhs, rhs, scale) => {
        residual = Add(lhs, rhs)
        normalized = RMSNormalization(residual, scale)
        return residual, normalized
    }",
    )
    .expect("AMD residual RMS pattern must compile")
});

#[derive(Clone, Copy, PartialEq, Eq)]
struct Slots {
    inputs: [ValueId; 3],
    outputs: [ValueId; 2],
}

pub(crate) struct Fuse;
impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "amdgpu-fuse-residual-rms"
    }
    fn run(&self, _: &mut Graph, _: &PassContext) -> graph_rewrite::Result<()> {
        // Only the strict adapter can admit and bind the closed replacement.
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
            if matched
                .nodes()
                .iter()
                .any(|id| claimed.contains(id) || graph.node(*id).has_runtime_artifact())
            {
                continue;
            }
            let capture = |name| {
                matched.value(name).map(|v| {
                    v.expect("fixed ResidualRms pattern captures every slot")
                        .id()
                })
            };
            let inputs = [capture("lhs")?, capture("rhs")?, capture("scale")?];
            let outputs = [capture("residual")?, capture("normalized")?];
            let add = graph.node(
                graph
                    .value(outputs[0])
                    .producer()
                    .expect("pattern Add producer"),
            );
            let norm = graph.node(
                graph
                    .value(outputs[1])
                    .producer()
                    .expect("pattern RMS producer"),
            );
            if add::check_operator(add, graph.effective_opset(add).unwrap_or(0)).is_err()
                || !observed(graph, outputs[0], Some(norm.id()))
                || !observed(graph, outputs[1], None)
            {
                continue;
            }
            let Ok(spec) = rms_norm::Spec::parse(norm, graph.effective_opset(norm).unwrap_or(0))
            else {
                continue;
            };
            if check_values(graph, Slots { inputs, outputs }, &spec).is_err() {
                continue;
            }
            let mut replacement =
                Node::new(norm.id(), OP, inputs.map(Some).to_vec(), outputs.to_vec());
            replacement.set_domain(DOMAIN);
            replacement.version = Some(1);
            replacement.set_required_runtime_artifact(Arc::new(Proof {
                slots: Slots { inputs, outputs },
                spec,
            }));
            claimed.extend(matched.nodes().iter().copied());
            replacements.push(ClosedReplacement {
                source_nodes: matched.nodes().to_vec(),
                replacement,
            });
        }
        Ok(replacements)
    }
}

fn observed(graph: &Graph, value: ValueId, internal: Option<nxrt_ir::NodeId>) -> bool {
    graph.value(value).is_graph_output()
        || graph
            .uses(value)
            .iter()
            .any(|&(user, _)| Some(user) != internal)
}

struct Proof {
    slots: Slots,
    spec: rms_norm::Spec,
}

pub(crate) fn matches(node: &Node) -> bool {
    node.domain() == DOMAIN && node.op_type == OP
}

fn unsupported(reason: impl std::fmt::Display) -> nxrt_ep_api::EpError {
    fp32_pair::unsupported(OP, reason)
}

fn check_values(graph: &Graph, slots: Slots, spec: &rms_norm::Spec) -> Result<()> {
    let [lhs, rhs, scale] = slots.inputs.map(|id| graph.value(id));
    for other in [
        rhs,
        graph.value(slots.outputs[0]),
        graph.value(slots.outputs[1]),
    ] {
        fp32_pair::check_values(OP, lhs, other)?;
    }
    spec.check_inputs(
        &[lhs.shape().to_vec(), scale.shape().to_vec()],
        &[lhs.dtype(), scale.dtype()],
        &[lhs.layout.clone(), scale.layout.clone()],
    )
}

pub(crate) fn check_node(graph: &Graph, node: &Node, opset: u64) -> Result<rms_norm::Spec> {
    let ([Some(lhs), Some(rhs), Some(scale)], [Some(residual), Some(normalized)]) =
        (node.inputs(), node.outputs())
    else {
        return Err(unsupported(
            "compile the original Add/RMSNormalization graph with three inputs and two outputs",
        ));
    };
    let slots = Slots {
        inputs: [*lhs, *rhs, *scale],
        outputs: [*residual, *normalized],
    };
    let Some(proof) = node
        .runtime_artifact::<Proof>()
        .filter(|proof| proof.slots == slots)
        .filter(|_| {
            matches(node)
                && opset == 1
                && node.overload.is_empty()
                && node.attributes.is_empty()
                && graph.owns_required_runtime_artifact(node)
        })
    else {
        return Err(unsupported(
            "missing graph-owned proof for these ordered slots; compile the original Add/RMSNormalization graph",
        ));
    };
    check_values(graph, slots, &proof.spec)?;
    Ok(proof.spec)
}

pub(crate) struct ResidualRms {
    pub(crate) spec: rms_norm::Spec,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
}

impl Kernel for ResidualRms {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let [lhs, rhs, scale] = inputs else {
            return Err(unsupported("bind two residual inputs and one scale"));
        };
        if inputs
            .iter()
            .any(|v| !v.present || v.dtype != DataType::Float32)
            || lhs.shape != rhs.shape
        {
            return Err(unsupported(format!(
                "bind equal FP32 residual operands and FP32 scale; got {inputs:?}"
            )));
        }
        self.spec.geometry(lhs.shape, scale.shape)?;
        Ok(Some(vec![lhs.shape.to_vec(), lhs.shape.to_vec()]))
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([lhs, rhs, scale], [residual, normalized]) = (inputs, outputs) else {
            return Err(unsupported(
                "bind lhs, rhs, scale, residual output and normalized output",
            ));
        };
        let (width, blocks) = self.spec.geometry(lhs.shape, scale.shape)?;
        let shape = lhs.shape;
        if rhs.shape != shape || residual.shape != shape || normalized.shape != shape {
            return Err(unsupported(format!(
                "bind both operands and both outputs with shape {shape:?}"
            )));
        }
        for (i, v) in inputs.iter().enumerate() {
            v.validate()?;
            if v.dtype != DataType::Float32
                || v.device != self.device
                || !v.is_contiguous()
                || (v.is_absent() && (blocks != 0 || i == 2))
            {
                return Err(unsupported(format!(
                    "bind contiguous FP32 inputs on {:?}",
                    self.device
                )));
            }
        }
        for v in [&*residual, &*normalized] {
            v.validate()?;
            if v.dtype != DataType::Float32
                || v.device != self.device
                || !v.is_contiguous()
                || v.is_absent()
            {
                return Err(unsupported(format!(
                    "bind contiguous FP32 writable outputs on {:?}",
                    self.device
                )));
            }
        }
        if blocks == 0 {
            return Ok(());
        }
        let mut a = lhs.data_ptr::<c_void>();
        let mut b = rhs.data_ptr::<c_void>();
        let mut w = scale.data_ptr::<c_void>();
        let mut r = residual.data_ptr_mut::<c_void>();
        let mut y = normalized.data_ptr_mut::<c_void>();
        if [a.addr(), b.addr(), w.addr(), r.addr(), y.addr()]
            .iter()
            .any(|p| !p.is_multiple_of(align_of::<f32>()))
        {
            return Err(unsupported("bind naturally aligned FP32 buffers"));
        }
        let bytes = residual.byte_size();
        let reads = [
            (a.addr(), lhs.byte_size()),
            (b.addr(), rhs.byte_size()),
            (w.addr(), scale.byte_size()),
        ];
        if overlaps(r.addr(), bytes, y.addr(), bytes)
            || [r.addr(), y.addr()].into_iter().any(|out| {
                reads
                    .iter()
                    .any(|&(src, len)| overlaps(src, len, out, bytes))
            })
        {
            return Err(unsupported(
                "bind disjoint outputs outside every input buffer",
            ));
        }
        let mut width = width as u64;
        let mut epsilon = self.spec.epsilon;
        let mut args = [
            ptr_arg(&mut a),
            ptr_arg(&mut b),
            ptr_arg(&mut w),
            ptr_arg(&mut r),
            ptr_arg(&mut y),
            ptr_arg(&mut width),
            ptr_arg(&mut epsilon),
        ];
        // SAFETY: All buffers were checked for shape, device, extent, alignment and aliasing.
        unsafe {
            self.kernel.launch_with_shared(
                blocks,
                rms_norm::THREADS,
                rms_norm::THREADS * size_of::<f32>() as u32,
                &mut args,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, Dim, NodeId, static_shape};

    #[test]
    fn preserves_both_live_slots_with_proof_and_declines_unproved_metadata() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let s = Dim::Symbolic(graph.intern_symbol("s"));
        let shape = vec![1.into(), s, 17.into()];
        let [a, b, r, y] =
            std::array::from_fn(|_| graph.create_value(DataType::Float32, shape.clone()));
        let scale = graph.create_value(DataType::Float32, static_shape([17]));
        graph.set_inputs(vec![a, b, scale]);
        graph.set_outputs(vec![y, r]);
        let add = graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(a), Some(b)], vec![r]));
        let mut norm = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(r), Some(scale)],
            vec![y],
        );
        norm.attributes
            .insert("epsilon".into(), Attribute::Float(1e-4));
        let norm = graph.insert_node(norm);
        let [proposal] = Fuse
            .closed_replacements(&graph)
            .unwrap()
            .try_into()
            .ok()
            .unwrap();
        assert_eq!(
            proposal.replacement.inputs(),
            [Some(a), Some(b), Some(scale)]
        );
        assert_eq!(proposal.replacement.outputs(), [Some(r), Some(y)]);
        assert!(check_node(&graph, &proposal.replacement, 1).is_err());
        graph.set_outputs(vec![y]);
        assert!(Fuse.closed_replacements(&graph).unwrap().is_empty());
        graph.set_outputs(vec![y, r]);
        let mut invalid = graph.clone();
        invalid
            .node_mut(norm)
            .attributes_mut()
            .insert("axis".into(), Attribute::Int(0));
        assert!(Fuse.closed_replacements(&invalid).unwrap().is_empty());
        invalid = graph.clone();
        invalid.value_mut(b).set_shape(static_shape([17]));
        assert!(Fuse.closed_replacements(&invalid).unwrap().is_empty());
        graph.ensure_opset_import(DOMAIN, 1);
        graph.replace_node(norm, proposal.replacement);
        graph.remove_node(add);
        graph.validate().unwrap();
        assert_eq!(graph.outputs(), [y, r]);
        assert_eq!(
            check_node(&graph, graph.node(norm), 1).unwrap().epsilon,
            1e-4
        );
    }
}
