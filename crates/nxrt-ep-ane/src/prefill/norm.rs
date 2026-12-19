//! Keep the supplied host's F32 normalization arithmetic. Only the destination
//! changes: a locked input surface or a temporary from the host workspace.
use super::*;
use ep::{
    OutputMetadata, TensorMetadata, WorkspaceLayout, WorkspacePreparation, WorkspaceRequirement,
    resources::KernelExecutionContext,
};
use std::alloc::Layout;

pub(super) const OP: &str = "RmsNormalizedBlockQuantizedSwiGLUResidual";
pub(super) const MULTI: &str = "RmsNormalizedBlockQuantizedMultiMatMul";
pub(super) const EPS: &str = "rms_epsilon";

pub(super) fn fold(g: &Graph, n: &Node) -> Option<(Node, nxrt_ir::NodeId)> {
    let Some(y) = n.inputs().first()? else {
        return None;
    };
    let skip = match n.op_type.as_str() {
        residual::OP if n.inputs().len() == 5 => Some(n.inputs()[4]?),
        multi::OP => None,
        _ => return None,
    };
    let id = g.value(*y).producer()?;
    let norm = g.node(id);
    let [Some(x), Some(scale)] = norm.inputs() else {
        return None;
    };
    let shape = g.value(*x).shape();
    let k = shape.last()?.as_static()?;
    if skip.is_some_and(|id| id != *x || n.attr("N").and_then(Attribute::as_int) != Some(k as i64))
        || g.value(*x).dtype() != DataType::Float32
        || g.value(*y).dtype() != DataType::Float32
        || !norm.is_default_domain()
        || norm.op_type != "RMSNormalization"
        || !norm.overload.is_empty()
        || g.effective_opset(norm)? < 23
        || norm.outputs() != [Some(*y)]
        || g.num_uses(*y) != 1
        || g.outputs().contains(y)
        || shape != g.value(*y).shape()
        || k == 0
        || n.attr("K")?.as_int()? != k as i64
        || g.value(*scale).shape() != [nxrt_ir::Dim::Static(k)]
        || g.value(*scale).dtype() != DataType::Float32
        || !g.is_constant_initializer(*scale)
        || norm
            .attributes
            .keys()
            .any(|k| !matches!(k.as_str(), "axis" | "epsilon" | "stash_type"))
        || norm.attr("axis").is_some_and(
            |a| !matches!(a.as_int(),Some(axis) if axis == -1 || axis == shape.len() as i64 - 1),
        )
        || norm
            .attr("stash_type")
            .is_some_and(|a| a.as_int() != Some(1))
    {
        return None;
    }
    let epsilon = match norm.attr("epsilon") {
        Some(a) => a.as_float()?,
        None => 1e-5,
    };
    let mut fused = n.clone();
    fused.set_input(0, Some(*x));
    if skip.is_some() {
        fused.op_type = OP.into();
        fused.set_input(4, Some(*scale));
    } else {
        fused.op_type = MULTI.into();
        fused.extend_inputs([Some(*scale)]);
    }
    fused
        .attributes
        .insert(EPS.into(), Attribute::Float(epsilon));
    Some((fused, id))
}

pub(super) struct Norm {
    kernel: Box<dyn Kernel>,
    residual: bool,
    width: usize,
    rows: usize,
}
impl Norm {
    pub(super) fn compile(
        host: &dyn ExecutionProvider,
        n: &Node,
        shapes: &[Vec<usize>],
        tile: Option<usize>,
    ) -> Result<Option<Self>> {
        if !matches!(n.op_type.as_str(), OP | MULTI) {
            return Ok(None);
        }
        let ([x, .., scale], [Some(input), .., Some(weight)]) = (shapes, n.inputs()) else {
            return Err(error(
                "normalized projection requires an activation, banks and a scale",
            ));
        };
        let Some((&width, prefix)) = x.split_last() else {
            return Err(error("normalized projection requires a final axis"));
        };
        let total = nxrt_ir::checked_numel(prefix)
            .ok_or_else(|| error("normalized projection row count overflow"))?;
        if scale.as_slice() != [width] || width == 0 || total == 0 || width > i64::MAX as usize {
            return Err(error(format!(
                "normalized projection requires nonempty rows and scale [{width}], got {x:?} and {scale:?}"
            )));
        }
        // Keep normalization local while holding the surface lock. Bound
        // per-call output and scratch instead of waking a pool per tile.
        const STRIP_BYTES: usize = 48 * 1024;
        let rows = tile.map_or(total, |tile| {
            total
                .min(tile)
                .min((STRIP_BYTES / size_of::<f32>() / width).max(1))
        });
        let mut rms = Node::new(
            n.id(),
            "RMSNormalization",
            vec![Some(*input), Some(*weight)],
            n.output_values().take(1).collect(),
        );
        let epsilon = n
            .attr(EPS)
            .and_then(Attribute::as_float)
            .ok_or_else(|| error("normalized projection requires rms_epsilon"))?;
        rms.attributes
            .insert("epsilon".into(), Attribute::Float(epsilon));
        let kernel = host.get_kernel(&rms, &[vec![rows, width], vec![width]], 23)?;
        Ok(Some(Self {
            kernel,
            residual: n.op_type == OP,
            width,
            rows,
        }))
    }

    pub(super) fn requirement(&self) -> Result<WorkspaceRequirement> {
        let shape = [self.rows, self.width];
        self.kernel
            .workspace_requirement(
                &[
                    TensorMetadata::new(DataType::Float32, &shape, true),
                    TensorMetadata::new(DataType::Float32, &[self.width], true),
                ],
                &[OutputMetadata::tensor(DataType::Float32, &shape)],
            )?
            .require_ready()
    }

    pub(super) fn write_surface(
        &self,
        src: &[f32],
        scale: TensorView<'_>,
        dst: &mut [f32],
        ctx: KernelExecutionContext<'_>,
    ) -> Result<()> {
        if src.len() != dst.len() {
            return Err(error("RMS tile must cover exactly the valid surface rows"));
        }
        let strip = self.rows * self.width;
        for (input, output) in src.chunks(strip).zip(dst.chunks_mut(strip)) {
            self.run(
                input,
                scale,
                ep::DevicePtrMut(output.as_mut_ptr().cast()),
                ctx.for_workspace(ctx.workspace()),
            )?;
        }
        Ok(())
    }

    fn run(
        &self,
        src: &[f32],
        scale: TensorView<'_>,
        dst: ep::DevicePtrMut,
        ctx: KernelExecutionContext<'_>,
    ) -> Result<()> {
        let k = self.width;
        if src.is_empty()
            || !src.len().is_multiple_of(k)
            || src.len() / k > self.rows
            || scale.shape != [k]
            || scale.dtype != DataType::Float32
        {
            return Err(error(
                "invalid normalized projection tile. Check the F32 activation width and scale",
            ));
        }
        let shape = [src.len() / k, k];
        let strides = [k as i64, 1];
        let x = TensorView::new(
            ep::DevicePtr(src.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let y = TensorMut::new(dst, DataType::Float32, &shape, &strides, DeviceId::cpu());
        self.kernel.execute_in_context(&[x, scale], &mut [y], ctx)
    }
}

// The CPU fallback retains the normalized tensor while running the projection.
// The two kernels execute sequentially and can use the same scratch region.
impl Norm {
    fn layout(
        &self,
        projection: &dyn Kernel,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspaceLayout<2>> {
        let a = self.requirement()?;
        let (_, args) = inputs
            .split_last()
            .ok_or_else(|| error("missing normalization scale"))?;
        let b = projection
            .workspace_requirement(args, outputs)?
            .require_ready()?;
        let bytes = usize::try_from(a.capacity.preferred().max(b.capacity.preferred()))
            .map_err(|_| error("host projection scratch overflow"))?;
        let scratch =
            Layout::from_size_align(bytes, a.alignment.max(b.alignment)).map_err(error)?;
        let count = self
            .rows
            .checked_mul(self.width)
            .ok_or_else(|| error("host projection activation size overflow"))?;
        WorkspaceLayout::new([Layout::array::<f32>(count).map_err(error)?, scratch])
    }
    pub(super) fn host_workspace(
        &self,
        projection: &dyn Kernel,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let layout = self.layout(projection, inputs, outputs)?;
        Ok(WorkspacePreparation::Ready(WorkspaceRequirement {
            capacity: ep::CapacityRange::exact(layout.bytes() as u64),
            alignment: layout.alignment(),
            ..WorkspaceRequirement::NONE
        }))
    }
    pub(super) fn run_host(
        &self,
        projection: &dyn Kernel,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        ctx: KernelExecutionContext<'_>,
    ) -> Result<()> {
        // The packed multi-matmul schema admits at most eight banks, each
        // with an optional bias. Keep view descriptors on the stack.
        const BANKS: usize = multi::MAX_BANKS;
        const PORTS: usize = 1 + 2 * BANKS;
        let Some((scale, args @ [x, ..])) = inputs.split_last() else {
            return Err(error(
                "normalized host projection requires activation and scale",
            ));
        };
        let valid = if self.residual {
            args.len() == 4 && outputs.len() == 1
        } else {
            multi::supports_arity(args.len(), outputs.len())
        };
        if !valid {
            return Err(error(
                "invalid normalized projection arity; check weight and bias slots",
            ));
        }
        let src = if self.residual {
            residual::skip(x, &outputs[0])?
        } else {
            host::contiguous_f32_slice(x)?
        };
        let mut meta = [TensorMetadata::new(DataType::Float32, &[], false); PORTS + 1];
        for (slot, v) in meta.iter_mut().zip(inputs) {
            *slot = TensorMetadata::new(v.dtype, v.shape, !v.is_absent());
        }
        let mut out = [const { OutputMetadata::Absent }; BANKS];
        for (slot, v) in out.iter_mut().zip(outputs.iter()) {
            *slot = OutputMetadata::from_view(v);
        }
        let [tmp, scratch] = self
            .layout(projection, &meta[..inputs.len()], &out[..outputs.len()])?
            .bind(ctx.workspace())?;
        if std::mem::size_of_val(src) != tmp.bytes() || x.shape.last() != Some(&self.width) {
            return Err(error(
                "normalized host projection input differs from its prepared shape",
            ));
        }
        self.run(src, *scale, tmp.ptr(), ctx.for_workspace(Some(scratch)))?;
        let mut views = [*x; PORTS];
        let views = &mut views[..args.len()];
        views.copy_from_slice(args);
        views[0] = TensorView::new(
            ep::DevicePtr(tmp.ptr().0),
            DataType::Float32,
            x.shape,
            x.strides,
            DeviceId::cpu(),
        );
        projection.execute_in_context(views, outputs, ctx.for_workspace(Some(scratch)))?;
        if self.residual {
            residual::add(&mut outputs[0], src, None)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{NodeId, TensorData, WeightRef, static_shape};
    #[test]
    fn writes_whole_rows_directly_with_bounded_scratch_and_a_partial_strip() -> Result<()> {
        const WIDTH: usize = 512;
        const ROWS: usize = 55;
        let cpu = nxrt_ep_cpu::CpuExecutionProvider::new().unwrap();
        let mut n = Node::new(
            NodeId(0),
            OP,
            (0..5).map(|i| Some(nxrt_ir::ValueId(i))).collect(),
            vec![nxrt_ir::ValueId(5)],
        );
        n.attributes.insert(EPS.into(), Attribute::Float(0.25));
        let shapes = [vec![ROWS, WIDTH], vec![], vec![], vec![], vec![WIDTH]];
        let norm = Norm::compile(&cpu, &n, &shapes, Some(ROWS))?.unwrap();
        let bytes = norm.requirement()?.capacity.preferred() as usize;
        assert!(bytes < ROWS * WIDTH * 4 && !ROWS.is_multiple_of(norm.rows));
        let mut scratch = vec![0xA5A5A5A5u32; bytes.div_ceil(4)];
        let workspace =
            ep::WorkspaceView::new(ep::DevicePtrMut(scratch.as_mut_ptr().cast()), bytes);
        let src: Vec<_> = (0..ROWS * WIDTH)
            .map(|i| ((i / WIDTH) % 5) as f32)
            .collect();
        let weights: Vec<_> = (0..WIDTH).map(|i| (i % 7) as f32).collect();
        let scale = TensorView::new(
            ep::DevicePtr(weights.as_ptr().cast()),
            DataType::Float32,
            &[WIDTH],
            &[1],
            DeviceId::cpu(),
        );
        let mut dst = vec![f32::NAN; src.len() + 1];
        assert!(
            norm.write_surface(
                &src,
                scale,
                &mut dst[..src.len()],
                KernelExecutionContext::new(None, None)
            )
            .is_err()
        );
        assert!(dst.iter().all(|v| v.is_nan()));
        norm.write_surface(
            &src,
            scale,
            &mut dst[..src.len()],
            KernelExecutionContext::new(Some(workspace), None),
        )?;
        for (i, &x) in src.iter().enumerate() {
            let expected = x * (1. / (x * x + 0.25).sqrt()) * weights[i % WIDTH];
            assert!((dst[i] - expected).abs() < 1e-5);
        }
        assert!(dst[src.len()].is_nan());
        assert!(scratch.iter().all(|&w| w == 0xA5A5A5A5));
        Ok(())
    }

    #[test]
    fn normalized_residual_requires_private_last_axis_and_matching_skip() {
        let mut g = Graph::new();
        g.set_opset_import("", 23);
        let x = g.create_value(DataType::Float32, static_shape([2, 32]));
        let scale = g.create_value(DataType::Float32, static_shape([32]));
        g.set_initializer(
            scale,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![32],
                vec![0; 128],
            ))),
        );
        let y = g.create_value(DataType::Float32, static_shape([2, 32]));
        let z = g.create_value(DataType::Float32, static_shape([2, 32]));
        let mut rms = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(x), Some(scale)],
            vec![y],
        );
        rms.attributes
            .insert("epsilon".into(), Attribute::Float(0.125));
        let id = g.insert_node(rms);
        let mut n = Node::new(
            NodeId(0),
            residual::OP,
            vec![Some(y), None, None, None, Some(x)],
            vec![z],
        )
        .with_domain(nxrt_ir::RUNTIME_DOMAIN);
        for name in ["K", "N"] {
            n.attributes.insert(name.into(), Attribute::Int(32));
        }
        g.insert_node(n.clone());
        let (fused, producer) = fold(&g, &n).unwrap();
        assert_eq!(producer, id);
        assert_eq!(fused.inputs()[0], Some(x));
        assert_eq!(fused.inputs()[4], Some(scale));
        assert_eq!(fused.attr(EPS).unwrap().as_float(), Some(0.125));
        assert!(residual::plain(&fused).attr(EPS).is_none());
        n.set_input(4, Some(z));
        assert!(fold(&g, &n).is_none());
        n.set_input(4, Some(x));
        for (key, value) in [("axis", 0), ("stash_type", 10)] {
            g.node_mut(id)
                .attributes_mut()
                .insert(key.into(), Attribute::Int(value));
            assert!(fold(&g, &n).is_none());
            g.node_mut(id).attributes_mut().remove(key);
        }
        g.add_output(y);
        assert!(fold(&g, &n).is_none());
    }
}
