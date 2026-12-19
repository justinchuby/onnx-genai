//! Consume a private SwiGLU result directly from its synchronous output
//! surface. The residual is always the left operand of an equal-shape Add.
use super::*;
use nxrt_ir::graph_rewrite::{PassContext, Result as PassResult};

pub(super) const OP: &str = "BlockQuantizedSwiGLUResidual";
pub(super) struct Fuse {
    pub direct_normalization: bool,
}

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "FuseSwiGLUResidual"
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
                (n.op_type == "BlockQuantizedSwiGLU" && candidate(g, n)).then_some(id)
            })
            .collect();
        for id in ids {
            let n = g.node(id);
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
            fused.op_type = OP.into();
            let mut inputs = n.inputs()[..4].to_vec();
            inputs.push(Some(*skip));
            fused.set_inputs(inputs);
            fused.set_outputs(vec![Some(*sum)]);
            // Disconnect the old producer while keeping even dead outputs live.
            g.set_node_outputs(consumer, vec![]);
            g.remove_node(consumer);
            if self.direct_normalization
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
    if n.domain() == nxrt_ir::RUNTIME_DOMAIN
        && matches!(n.op_type.as_str(), OP | norm::OP)
        && n.inputs().len() == 5
    {
        std::borrow::Cow::Owned(plain(n))
    } else {
        std::borrow::Cow::Borrowed(n)
    }
}

pub(super) fn plain(n: &Node) -> Node {
    let mut node = n.clone();
    if node.op_type == norm::OP {
        node.attributes.remove(norm::EPS);
    }
    node.op_type = "BlockQuantizedSwiGLU".into();
    node.set_inputs(n.inputs()[..4].to_vec());
    node
}

pub(super) fn skip<'a>(x: &'a TensorView<'_>, y: &TensorMut<'_>) -> Result<&'a [f32]> {
    host::validate_host_output("SwiGLU residual", y)?;
    if x.shape != y.shape || y.dtype != DataType::Float32 || !y.is_contiguous() {
        return Err(error(format!(
            "SwiGLU residual requires matching contiguous F32 tensors, got {:?} and {:?}",
            x.shape, y.shape
        )));
    }
    let values = host::contiguous_f32_slice(x)?;
    let src = values.as_ptr() as usize;
    let dst = (y.data.0 as usize).wrapping_add(y.byte_offset);
    if src.abs_diff(dst) < std::mem::size_of_val(values) {
        return Err(error(
            "SwiGLU residual output overlaps its input. Bind a distinct output",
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
    host::validate_host_output("SwiGLU residual", y)?;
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
            "invalid SwiGLU residual tile. Check F32 output and residual extents",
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
        self.projection
            .set_constant_inputs(&flags[..flags.len().min(4)])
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
            .workspace_requirement(&inputs[..inputs.len().min(4)], outputs)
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
        let ([_, _, _, _, residual], [out]) = (inputs, outputs) else {
            return Err(error("SwiGLU residual expects five inputs and one output"));
        };
        let vals = skip(residual, out)?;
        self.projection
            .execute_in_context(&inputs[..4], std::slice::from_mut(out), ctx)?;
        add(out, vals, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{NodeId, TensorData, WeightRef, static_shape};
    #[test]
    fn only_fold_private_equal_shape_residuals() {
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
                    "BlockQuantizedSwiGLU",
                    vec![Some(x), Some(w), Some(w), Some(w)],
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
                direct_normalization: true,
            }
            .run(&mut g, &PassContext::new())
            .unwrap();
            let fused = !(exposed || extra || broadcast);
            assert_eq!(g.node(id).op_type == OP, fused);
            if fused {
                assert_eq!(g.node(id).inputs()[4], Some(skip));
                assert_eq!(g.node(id).outputs(), [Some(g.outputs()[0])]);
                assert!(g.try_value(y).is_none());
            }
        }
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
