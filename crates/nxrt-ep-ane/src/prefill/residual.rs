//! Consume a private projection result directly from its synchronous output
//! surface. The residual is always the left operand of an equal-shape Add.
use super::*;
use nxrt_ir::graph_rewrite::{PassContext, Result as PassResult};

pub(super) const OP: &str = "BlockQuantizedSwiGLUResidual";
pub(super) const LINEAR: &str = "BlockQuantizedMatMulResidual";

/// The final input supplies the residual or normalization scale.
pub(super) fn projection_inputs(n: &Node) -> Option<usize> {
    if n.domain() != nxrt_ir::RUNTIME_DOMAIN {
        return None;
    }
    let count = match n.op_type.as_str() {
        OP | norm::OP => 4,
        LINEAR => 2,
        norm::MULTI => {
            let count = n.inputs().len().checked_sub(1)?;
            if !multi::supports_arity(count, n.outputs().len()) {
                return None;
            }
            count
        }
        _ => return None,
    };
    (n.inputs().len() == count + 1).then_some(count)
}

pub(super) struct Fuse {
    pub profile: Profile,
    pub packed: Option<PackedTarget>,
    pub direct_normalization: bool,
}

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "FusePackedProjectionBoundaries"
    }

    fn run(&self, g: &mut Graph, _: &PassContext) -> PassResult<()> {
        // Leave lexical captures alone, including unresolved outer names.
        if !g.subgraphs().is_empty()
            || g.model_functions
                .values()
                .any(|f| !f.body.required_outer_names().is_empty())
        {
            return Ok(());
        }
        let ids: Vec<_> = g
            .nodes()
            .iter()
            .filter_map(|(id, n)| {
                ((n.op_type == "BlockQuantizedSwiGLU" && candidate(g, n))
                    || (self.profile.linear_prefill && packed::candidate(g, n))
                    || (self.direct_normalization
                        && self.profile.linear_prefill
                        && multi::candidate(g, n)
                        && self.profile.can_accelerate_group(g, n)))
                .then_some(id)
            })
            .collect();
        for id in ids {
            let n = g.node(id);
            if n.op_type == multi::OP {
                if let Some((normalized, producer)) = norm::fold(g, n) {
                    let old = n.inputs()[0];
                    g.replace_node(id, normalized);
                    g.remove_node(producer);
                    if let Some(y) = old {
                        g.gc_value_if_orphan(y);
                    }
                }
                continue;
            }
            let Some(y) = n.outputs()[0] else { continue };
            let [consumer] = g.consumers(y)[..] else {
                continue;
            };
            let add = g.node(consumer);
            let ([Some(skip), Some(rhs)], [Some(sum)]) = (add.inputs(), add.outputs()) else {
                continue;
            };
            if *rhs != y
                || *skip == y
                || g.outputs().contains(&y)
                || !add.is_default_domain()
                || add.op_type != "Add"
                || !add.attributes.is_empty()
                || !add.overload.is_empty()
                || g.effective_opset(add).is_none_or(|v| v < 7)
                || g.value(*skip).dtype() != DataType::Float32
                || g.value(*sum).dtype() != DataType::Float32
                || g.value(y).shape().is_empty()
                || g.value(*skip).shape() != g.value(y).shape()
                || n.inputs().len() > 7
                || n.attr("has_down").is_some_and(|a| a.as_int() != Some(1))
                || !n.overload.is_empty()
            {
                continue;
            }
            let mut fused = n.clone();
            let linear = n.op_type == "BlockQuantizedMatMul";
            if linear
                && self
                    .packed
                    .as_ref()
                    .is_some_and(|peer| peer.preserve_boundary(g, n))
            {
                continue;
            }
            fused.op_type = if linear { LINEAR } else { OP }.into();
            let mut inputs = n.inputs()[..if linear { 2 } else { 4 }].to_vec();
            inputs.push(Some(*skip));
            fused.set_inputs(inputs);
            fused.set_outputs(vec![Some(*sum)]);
            // Disconnect the old producer while keeping even dead outputs live.
            g.set_node_outputs(consumer, vec![]);
            g.remove_node(consumer);
            if !linear
                && self.direct_normalization
                && let Some((normalized, producer)) = norm::fold(g, &fused)
            {
                g.replace_node(id, normalized);
                g.remove_node(producer);
            } else {
                g.replace_node(id, fused);
            }
            g.gc_value_if_orphan(y);
        }
        g.validate()?;
        Ok(())
    }
}

// The residual addition has no persistent state or constant operands.
// Ask the host about the projection it will actually compile.
pub(super) fn host_node(n: &Node) -> std::borrow::Cow<'_, Node> {
    if projection_inputs(n).is_some() {
        std::borrow::Cow::Owned(plain(n))
    } else {
        std::borrow::Cow::Borrowed(n)
    }
}

pub(super) fn plain(n: &Node) -> Node {
    let mut node = n.clone();
    if matches!(node.op_type.as_str(), norm::OP | norm::MULTI) {
        node.attributes.remove(norm::EPS);
    }
    node.op_type = match n.op_type.as_str() {
        LINEAR => "BlockQuantizedMatMul",
        norm::MULTI => multi::OP,
        _ => "BlockQuantizedSwiGLU",
    }
    .into();
    node.set_inputs(n.inputs()[..n.inputs().len() - 1].to_vec());
    node
}

pub(super) fn skip<'a>(x: &'a TensorView<'_>, y: &TensorMut<'_>) -> Result<&'a [f32]> {
    host::validate_host_output("projection residual", y)?;
    if x.shape != y.shape || y.dtype != DataType::Float32 || !y.is_contiguous() {
        return Err(error(format!(
            "projection residual requires matching contiguous F32 tensors, got {:?} and {:?}",
            x.shape, y.shape
        )));
    }
    let values = host::contiguous_f32_slice(x)?;
    let src = values.as_ptr() as usize;
    let dst = (y.data.0 as usize).wrapping_add(y.byte_offset);
    if src.abs_diff(dst) < std::mem::size_of_val(values) {
        return Err(error(
            "projection residual output overlaps its input. Bind a distinct output",
        ));
    }
    Ok(values)
}

// The host branch already initialized y. On ANE, read the tile directly
// from the surface instead. Neither branch may alias the skip input.
pub(super) fn add(
    y: &mut TensorMut<'_>,
    skip: &[f32],
    tile: Option<(usize, &[f32])>,
) -> Result<()> {
    host::validate_host_output("projection residual", y)?;
    if !y.is_contiguous()
        || y.dtype != DataType::Float32
        || y.numel() != skip.len()
        || tile.is_some_and(|(start, data)| {
            start
                .checked_add(data.len())
                .is_none_or(|end| end > skip.len())
        })
    {
        return Err(error(
            "invalid projection residual tile. Check F32 output and residual extents",
        ));
    }
    let dst = y.data_ptr_mut::<f32>();
    // SAFETY: skip() verified dense output storage with exactly skip.len()
    // elements. The executor gives the kernel exclusive output storage.
    // Only the completed host branch reads y. Allow unaligned byte storage.
    unsafe {
        if let Some((offset, src)) = tile {
            for (i, (&a, &b)) in skip[offset..offset + src.len()].iter().zip(src).enumerate() {
                dst.add(offset + i).write_unaligned(a + b);
            }
        } else {
            for (i, &a) in skip.iter().enumerate() {
                let p = dst.add(i);
                p.write_unaligned(a + p.read_unaligned());
            }
        }
    }
    Ok(())
}

pub(super) struct Host {
    pub projection: Box<dyn Kernel>,
    pub norm: Option<norm::Norm>,
}
fn without_residual<T>(inputs: &[T]) -> &[T] {
    &inputs[..inputs.len().saturating_sub(1)]
}
impl Kernel for Host {
    fn shareable_constant_state(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        self.projection.shareable_constant_state()
    }
    fn adopt_shareable_constant_state(
        &mut self,
        state: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        self.projection.adopt_shareable_constant_state(state)
    }
    fn set_constant_inputs(&mut self, flags: &[bool]) {
        self.projection.set_constant_inputs(without_residual(flags))
    }
    fn workspace_requirement(
        &self,
        inputs: &[ep::TensorMetadata<'_>],
        outputs: &[ep::OutputMetadata<'_>],
    ) -> Result<ep::WorkspacePreparation> {
        if let Some(norm) = &self.norm {
            return norm.host_workspace(self.projection.as_ref(), inputs, outputs);
        }
        self.projection
            .workspace_requirement(without_residual(inputs), outputs)
    }
    // The residual is not a bias. The projection sees the same live inputs
    // throughout planning, host cache admission and execution.
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[ep::TensorMetadata<'_>],
        output_metadata: &[ep::OutputMetadata<'_>],
        cached: Option<ep::WorkspacePreparation>,
    ) -> Result<ep::WorkspaceExecutionPreparation> {
        if self.norm.is_some() {
            return match cached {
                Some(plan) => plan,
                None => self.workspace_requirement(metadata, output_metadata)?,
            }
            .require_ready()
            .map(ep::WorkspaceExecutionPreparation::Ready);
        }
        self.projection.workspace_requirement_for_execution(
            without_residual(inputs),
            outputs,
            without_residual(metadata),
            output_metadata,
            cached,
        )
    }
    fn prepare_host_workspace_admission(
        &self,
        inputs: &[TensorView],
        offer: ep::HostWorkspaceOffer,
        attempt: ep::HostAdmissionAttempt,
    ) -> Result<ep::HostAdmissionDecision> {
        self.projection
            .prepare_host_workspace_admission(without_residual(inputs), offer, attempt)
    }
    fn discard_host_workspace_admission(&self) {
        self.projection.discard_host_workspace_admission();
    }
    fn workspace_requirement_for_bound_execution(
        &self,
        workspace: Option<ep::WorkspaceView>,
    ) -> Result<ep::WorkspaceRequirement> {
        self.projection
            .workspace_requirement_for_bound_execution(workspace)
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            ep::resources::KernelExecutionContext::new(None, None),
        )
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        ctx: ep::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        if let Some(norm) = &self.norm {
            return norm.run_host(self.projection.as_ref(), inputs, outputs, ctx);
        }
        let ([args @ .., residual], [out]) = (inputs, outputs) else {
            return Err(error(
                "projection residual expects a skip input and one output",
            ));
        };
        let vals = skip(residual, out)?;
        self.projection
            .execute_in_context(args, std::slice::from_mut(out), ctx)?;
        add(out, vals, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{NodeId, TensorData, WeightRef, static_shape};
    #[test]
    fn only_fold_private_equal_shape_residuals() {
        for linear in [false, true] {
            for (exposed, extra, broadcast) in [
                (true, false, false),
                (false, true, false),
                (false, false, true),
                (false, false, false),
            ] {
                let mut g = Graph::new();
                g.set_opset_import("", 23);
                g.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
                let x = g.create_value(DataType::Float32, static_shape([2, 32]));
                g.add_input(x);
                let skip = g.create_value(
                    DataType::Float32,
                    static_shape([if broadcast { 1 } else { 2 }, 32]),
                );
                g.add_input(skip);
                let w = g.create_value(DataType::Uint8, static_shape([32, 1, 18]));
                g.set_initializer(
                    w,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Uint8,
                        vec![32, 1, 18],
                        vec![0; 32 * 18],
                    ))),
                );
                let y = g.create_value(DataType::Float32, static_shape([2, 32]));
                let id = g.insert_node(
                    Node::new(
                        NodeId(0),
                        if linear {
                            "BlockQuantizedMatMul"
                        } else {
                            "BlockQuantizedSwiGLU"
                        },
                        if linear {
                            vec![Some(x), Some(w)]
                        } else {
                            vec![Some(x), Some(w), Some(w), Some(w)]
                        },
                        vec![y],
                    )
                    .with_domain(nxrt_ir::RUNTIME_DOMAIN),
                );
                if exposed {
                    g.add_output(y);
                }
                for _ in 0..=usize::from(extra) {
                    let z = g.create_value(DataType::Float32, static_shape([2, 32]));
                    g.insert_node(Node::new(
                        NodeId(0),
                        "Add",
                        vec![Some(skip), Some(y)],
                        vec![z],
                    ));
                    g.add_output(z);
                }
                Fuse {
                    profile: Profile {
                        linear_prefill: linear,
                        ..super::super::tests::profile()
                    },
                    packed: None,
                    direct_normalization: true,
                }
                .run(&mut g, &PassContext::new())
                .unwrap();
                let fused = !(exposed || extra || broadcast);
                assert_eq!(
                    g.node(id).op_type == if linear { LINEAR } else { OP },
                    fused
                );
                if fused {
                    assert_eq!(g.node(id).inputs()[if linear { 2 } else { 4 }], Some(skip));
                    assert_eq!(g.node(id).outputs(), [Some(g.outputs()[0])]);
                    assert!(g.try_value(y).is_none());
                }
            }
        }
    }
    #[test]
    fn single_row_host_projection_refines_deferred_workspace_without_residual_bias() -> Result<()> {
        use nxrt_ir::ValueId;
        let cpu = nxrt_ep_cpu::CpuExecutionProvider::new().unwrap();
        let mut n = Node::new(
            NodeId(0),
            LINEAR,
            (0..3).map(|i| Some(ValueId(i))).collect(),
            vec![ValueId(3)],
        )
        .with_domain(nxrt_ir::RUNTIME_DOMAIN);
        n.attributes.insert("K".into(), Attribute::Int(64));
        n.attributes.insert("N".into(), Attribute::Int(32));
        n.attributes
            .insert("format".into(), Attribute::String(b"gguf:q4_0".to_vec()));
        let projection = cpu.get_kernel(&plain(&n), &[vec![1, 64], vec![32, 2, 18]], 1)?;
        let mut host = Host {
            projection,
            norm: None,
        };
        host.set_constant_inputs(&[false, true, false]);
        let x = [0f32; 64];
        let w = [0u8; 32 * 2 * 18];
        let skip = [1f32; 32];
        let mut y = [0f32; 32];
        let inputs = [
            TensorView::new(
                ep::DevicePtr(x.as_ptr().cast()),
                DataType::Float32,
                &[1, 64],
                &[64, 1],
                DeviceId::cpu(),
            ),
            TensorView::new(
                ep::DevicePtr(w.as_ptr().cast()),
                DataType::Uint8,
                &[32, 2, 18],
                &[36, 18, 1],
                DeviceId::cpu(),
            ),
            TensorView::new(
                ep::DevicePtr(skip.as_ptr().cast()),
                DataType::Float32,
                &[1, 32],
                &[32, 1],
                DeviceId::cpu(),
            ),
        ];
        let outputs = [TensorMut::new(
            ep::DevicePtrMut(y.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, 32],
            &[32, 1],
            DeviceId::cpu(),
        )];
        let metadata = inputs.map(|v| ep::TensorMetadata::new(v.dtype, v.shape, true));
        let out = [ep::OutputMetadata::from_view(&outputs[0])];
        let cached = host.workspace_requirement(&metadata, &out)?;
        assert!(matches!(cached, ep::WorkspacePreparation::Deferred));
        host.workspace_requirement_for_execution(&inputs, &outputs, &metadata, &out, Some(cached))?;
        host.discard_host_workspace_admission();
        Ok(())
    }

    #[test]
    fn tiled_publication_respects_offsets_and_rejects_aliases() -> Result<()> {
        let mut data = [-10.0f32, 1., 2., 3., 4., -10.];
        let shape = [2, 2];
        let strides = [2, 1];
        let ptr = data.as_mut_ptr().cast();
        let mut y = TensorMut::new(
            ep::DevicePtrMut(ptr),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_byte_offset(4);
        let x = TensorView::new(
            ep::DevicePtr(ptr),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        assert!(skip(&x, &y).is_err());
        let residual = [1., 2., 3., 4.];
        assert!(add(&mut y, &residual, Some((3, &[8., 9.]))).is_err());
        add(&mut y, &residual, Some((2, &[8., 9.])))?;
        assert_eq!(data, [-10., 1., 2., 11., 13., -10.]);
        add(&mut y, &residual, None)?;
        assert_eq!(data, [-10., 2., 4., 14., 17., -10.]);
        Ok(())
    }
}
