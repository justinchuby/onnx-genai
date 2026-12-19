//! Consume a private projection result directly from its synchronous output
//! surface. The residual is always the left operand of an equal-shape Add.
use super::*;
use nxrt_ir::graph_rewrite::{PassContext, Result as PassResult};

pub(super) const OP: &str = "BlockQuantizedSwiGLUResidual";
pub(super) const LINEAR: &str = "BlockQuantizedMatMulResidual";

/// Projection arguments precede any rotation caches, residual or input
/// scale, and optional output RMS scale.
pub(super) fn projection_inputs(n: &Node) -> Option<usize> {
    if n.domain() != nxrt_ir::RUNTIME_DOMAIN {
        return None;
    }
    let caches = rotary::cache_inputs(n);
    let count = match n.op_type.as_str() {
        OP | norm::OP | norm::SWIGLU => 4,
        LINEAR | norm::LINEAR => 2,
        norm::MULTI => {
            let count = n.inputs().len().checked_sub(1 + caches)?;
            if !multi::supports_arity(count, n.outputs().len()) {
                return None;
            }
            count
        }
        _ => return None,
    };
    let post = n.attr(norm::POST).is_some();
    if let Some(gate) = n.attr(heads::GATE) {
        return (n.op_type == LINEAR
            && gate.as_int() == Some(1)
            && n.attr(heads::HEADS).is_some()
            && n.attr(context::OPSET).is_none()
            && n.inputs().len() == 4 + usize::from(post))
        .then_some(2);
    }
    if n.attr(context::OPSET).is_some() {
        return (n.op_type == LINEAR
            && !post
            && n.attr(heads::HEADS).is_some()
            && n.inputs().len() == 6)
            .then_some(2);
    }
    if post && !matches!(n.op_type.as_str(), OP | LINEAR | norm::OP) {
        return None;
    }
    (n.inputs().len() == count + 1 + caches + usize::from(post)).then_some(count)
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
                        && multi::candidate(g, n)))
                .then_some(id)
            })
            .collect();
        for id in ids {
            let n = g.node(id);
            let linear = n.op_type == "BlockQuantizedMatMul";
            if linear
                && self
                    .packed
                    .as_ref()
                    .is_some_and(|peer| peer.preserve_boundary(g, n))
            {
                continue;
            }
            let mut post = None;
            if n.op_type != multi::OP
                && let Some(raw) = n.outputs()[0]
            {
                let normalized = self
                    .direct_normalization
                    .then(|| norm::after(g, n, raw))
                    .flatten();
                let y = normalized.as_ref().map_or(raw, |(y, _)| *y);
                if let Some((fused, consumer)) = with_residual(g, n, linear, y)
                    && (normalized.is_none() || self.profile.can_accelerate_group(g, &fused))
                {
                    g.set_node_outputs(consumer, vec![]);
                    g.remove_node(consumer);
                    if let Some((_, pattern)) = normalized {
                        g.remove_node(pattern.id);
                        post = Some(pattern);
                    }
                    g.replace_node(id, fused);
                    g.gc_value_if_orphan(y);
                    if raw != y {
                        g.gc_value_if_orphan(raw);
                    }
                }
            }
            let n = g.node(id);
            if self.direct_normalization
                && let Some((normalized, producer)) = norm::fold(g, n)
                && (n.op_type == OP || self.profile.can_accelerate_group(g, &normalized))
            {
                let old = n.inputs()[0];
                g.replace_node(id, normalized);
                g.remove_node(producer);
                if let Some(y) = old {
                    g.gc_value_if_orphan(y);
                }
            }
            if self.direct_normalization && linear {
                heads::fold(g, id, self.profile, post.is_none());
            }
            if g.node(id).op_type == norm::MULTI {
                output_heads::fold(g, id);
            }
            if let Some(pattern) = post {
                let mut fused = g.node(id).clone();
                fused.extend_inputs([Some(pattern.scale)]);
                fused
                    .attributes
                    .insert(norm::POST.into(), Attribute::Float(pattern.epsilon));
                g.replace_node(id, fused);
            }
        }
        g.validate()?;
        Ok(())
    }
}

fn with_residual(
    g: &Graph,
    n: &Node,
    linear: bool,
    y: nxrt_ir::ValueId,
) -> Option<(Node, nxrt_ir::NodeId)> {
    let [consumer] = g.consumers(y)[..] else {
        return None;
    };
    let add = g.node(consumer);
    let ([Some(skip), Some(rhs)], [Some(sum)]) = (add.inputs(), add.outputs()) else {
        return None;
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
        return None;
    }
    let mut fused = n.clone();
    fused.op_type = if linear { LINEAR } else { OP }.into();
    let mut inputs = n.inputs()[..if linear { 2 } else { 4 }].to_vec();
    inputs.push(Some(*skip));
    fused.set_inputs(inputs);
    fused.set_outputs(vec![Some(*sum)]);
    Some((fused, consumer))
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
    if matches!(
        node.op_type.as_str(),
        norm::OP | norm::MULTI | norm::LINEAR | norm::SWIGLU
    ) {
        node.attributes.remove(norm::EPS);
    }
    node.op_type = match n.op_type.as_str() {
        LINEAR | norm::LINEAR => "BlockQuantizedMatMul",
        norm::MULTI => multi::OP,
        _ => "BlockQuantizedSwiGLU",
    }
    .into();
    node.attributes.remove(norm::POST);
    node.attributes.remove(heads::HEADS);
    node.attributes.remove(heads::GATE);
    node.attributes.remove(context::OPSET);
    node.attributes.remove(output_heads::ATTR);
    node.attributes.remove(rotary::ATTR);
    let count = projection_inputs(n).expect("validated projection boundary");
    node.set_inputs(n.inputs()[..count].to_vec());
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
    pub transform: Option<HostInput>,
    pub layouts: output_heads::Layouts,
    pub post: Option<norm::Post>,
}
impl Host {
    fn args<'a, T>(&self, inputs: &'a [T]) -> &'a [T] {
        if matches!(
            self.transform,
            Some(HostInput::Attention(_) | HostInput::Heads(_))
        ) {
            return &inputs[..inputs.len().min(2)];
        }
        &inputs[..inputs
            .len()
            .saturating_sub(1 + self.layouts.cache_inputs() + usize::from(self.post.is_some()))]
    }
    fn include(&self, req: ep::WorkspaceRequirement) -> ep::WorkspaceRequirement {
        self.post.as_ref().map_or(req, |p| p.include(req))
    }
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
        self.projection.set_constant_inputs(self.args(flags))
    }
    fn workspace_requirement(
        &self,
        inputs: &[ep::TensorMetadata<'_>],
        outputs: &[ep::OutputMetadata<'_>],
    ) -> Result<ep::WorkspacePreparation> {
        use ep::WorkspacePreparation as Plan;
        let plan = if let Some(transform) = &self.transform {
            transform.host_workspace(self.projection.as_ref(), self.args(inputs), outputs)?
        } else {
            self.projection
                .workspace_requirement(self.args(inputs), outputs)?
        };
        Ok(match plan {
            Plan::Ready(req) => Plan::Ready(self.include(req)),
            Plan::Deferred => Plan::Deferred,
        })
    }
    // The trailing residual or scale is not a projection bias. Only
    // projection inputs participate in workspace and weight admission.
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[ep::TensorMetadata<'_>],
        output_metadata: &[ep::OutputMetadata<'_>],
        cached: Option<ep::WorkspacePreparation>,
    ) -> Result<ep::WorkspaceExecutionPreparation> {
        use ep::WorkspaceExecutionPreparation as Plan;
        if self.transform.as_ref().is_some_and(|n| !n.linear()) {
            return match cached {
                Some(plan) => plan,
                None => self.workspace_requirement(metadata, output_metadata)?,
            }
            .require_ready()
            .map(Plan::Ready);
        }
        if self.transform.is_some() {
            // Live planning sees the original packed bank and dense geometry.
            let x = inputs
                .first()
                .ok_or_else(|| error("missing projection activation. Bind the first input"))?;
            host::contiguous_f32_slice(x)?;
        }
        let plain = self.transform.is_none() && self.post.is_none();
        let plan = self.projection.workspace_requirement_for_execution(
            self.args(inputs),
            outputs,
            self.args(metadata),
            output_metadata,
            if plain { cached } else { None },
        )?;
        if plain {
            return Ok(plan);
        }
        let combined = |req| -> Result<_> {
            Ok(self.include(if let Some(transform) = &self.transform {
                transform.combined(req)?
            } else {
                req
            }))
        };
        match plan {
            Plan::Ready(req) => combined(req).map(Plan::Ready),
            Plan::HostAdmission(req) => {
                let result =
                    combined(req.requirement()).and_then(ep::HostAdmissionRequirement::new);
                if result.is_err() {
                    self.projection.discard_host_workspace_admission();
                }
                result.map(Plan::HostAdmission)
            }
            Plan::Bind(_) => Err(error(
                "normalized projection requires address-independent host scratch. Disable direct normalization",
            )),
        }
    }
    fn prepare_host_workspace_admission(
        &self,
        inputs: &[TensorView],
        offer: ep::HostWorkspaceOffer,
        attempt: ep::HostAdmissionAttempt,
    ) -> Result<ep::HostAdmissionDecision> {
        let decision =
            self.projection
                .prepare_host_workspace_admission(self.args(inputs), offer, attempt)?;
        if let ep::HostAdmissionDecision::ReadyWithPreference(req) = decision {
            let mut req = req.requirement();
            if let Some(transform) = &self.transform {
                req = transform.combined(req)?;
            }
            return Ok(ep::HostAdmissionDecision::ReadyWithPreference(
                ep::HostAdmissionRequirement::new(self.include(req))?,
            ));
        }
        Ok(decision)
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
        let (inputs, post) = norm::split(self.post.as_ref(), inputs)?;
        let residual = match &self.transform {
            Some(HostInput::Rms(rms)) if rms.kind == norm::Kind::Residual => inputs.first(),
            Some(transform @ HostInput::Rms(_)) => {
                return transform.run_host(
                    self.projection.as_ref(),
                    inputs,
                    outputs,
                    ctx,
                    &self.layouts,
                );
            }
            Some(HostInput::Attention(_) | HostInput::Heads(_)) => inputs.get(2),
            _ => inputs.last(),
        };
        let (Some(residual), [out]) = (residual, outputs) else {
            return Err(error(
                "projection residual expects a skip input and one output",
            ));
        };
        let vals = skip(residual, out)?;
        let child = ctx.for_workspace(ctx.workspace());
        if let Some(transform) = &self.transform {
            transform.run_host(
                self.projection.as_ref(),
                inputs,
                std::slice::from_mut(out),
                child,
                &self.layouts,
            )?;
        } else {
            self.projection.execute_in_context(
                &inputs[..inputs.len() - 1],
                std::slice::from_mut(out),
                child,
            )?;
        }
        norm::publish(post, out, vals, None, ctx)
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
    fn single_row_host_projection_excludes_boundary_inputs_from_bias_planning() -> Result<()> {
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
            transform: None,
            layouts: Default::default(),
            post: None,
        };
        host.set_constant_inputs(&[false, true, false]);
        let x = [2f32; 64];
        let mut w = [0x99u8; 32 * 2 * 18];
        for block in w.chunks_exact_mut(18) {
            block[..2].copy_from_slice(&f16::ONE.to_le_bytes());
        }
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

        // Reuse the same packed projection with a scale instead of a skip.
        n.op_type = norm::LINEAR.into();
        n.attributes.insert(norm::EPS.into(), Attribute::Float(0.));
        host.transform =
            norm::Norm::compile(&cpu, &n, &[vec![1, 64], vec![32, 2, 18], vec![64]], None)?
                .map(HostInput::Rms);
        let scale = [3f32; 64];
        let inputs = [
            inputs[0],
            inputs[1],
            TensorView::new(
                ep::DevicePtr(scale.as_ptr().cast()),
                DataType::Float32,
                &[64],
                &[1],
                DeviceId::cpu(),
            ),
        ];
        let metadata = inputs.map(|v| ep::TensorMetadata::new(v.dtype, v.shape, true));
        let mut outputs = outputs;
        let cached = host.workspace_requirement(&metadata, &out)?;
        assert!(matches!(cached, ep::WorkspacePreparation::Deferred));
        let prep = host.workspace_requirement_for_execution(
            &inputs,
            &outputs,
            &metadata,
            &out,
            Some(cached),
        )?;
        let mut storage = Vec::<u8>::new();
        let resolved = prep.resolve_execution(
            &host,
            &inputs,
            cpu.synchronous_host_workspace()
                .map(|s| s.execution_proof()),
            ep::WorkspaceTightFloor::Unresolved,
            |request| -> Result<_> {
                let req = match request {
                    ep::WorkspaceAdmissionRequest::Fit(req) => req,
                    ep::WorkspaceAdmissionRequest::Upgrade { minimum, .. } => minimum.requirement(),
                    ep::WorkspaceAdmissionRequest::Tight(_) => unreachable!(),
                };
                let bytes = req.capacity.minimum() as usize;
                assert!(bytes >= 64 * 4);
                storage.resize(bytes + req.alignment, 0);
                let ptr = storage.as_mut_ptr();
                Ok(Some(ep::WorkspaceView::new(
                    ep::DevicePtrMut(ptr.wrapping_add(ptr.align_offset(req.alignment)).cast()),
                    bytes,
                )))
            },
        )?;
        host.execute_in_context(
            &inputs,
            &mut outputs,
            ep::resources::KernelExecutionContext::new(resolved.view(), None),
        )?;
        assert_eq!(y, [192.; 32]);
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
