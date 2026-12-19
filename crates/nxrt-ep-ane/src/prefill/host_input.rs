//! Prepare a dense activation in host workspace when a fused projection stays on the host.
use super::*;
use ep::{
    OutputMetadata, TensorMetadata, WorkspaceLayout, WorkspacePreparation, WorkspaceRequirement,
    resources::KernelExecutionContext,
};
use norm::{Kind, Norm, activation};
use std::alloc::Layout;

pub(super) enum HostInput {
    Rms(Norm),
    Heads(heads::Heads),
    Attention(context::Attention),
}

impl HostInput {
    pub fn linear(&self) -> bool {
        matches!(
            self,
            Self::Heads(_)
                | Self::Attention(_)
                | Self::Rms(Norm {
                    kind: Kind::Linear,
                    ..
                })
        )
    }

    fn geometry(&self) -> (usize, usize) {
        match self {
            Self::Rms(n) => (n.rows, n.width),
            Self::Heads(h) => (h.rows, h.width),
            Self::Attention(a) => (a.layout.rows, a.layout.width),
        }
    }

    // Put scratch first so even a preferred upgrade can change alignment
    // without moving its origin. RMS and projection run sequentially.
    pub(super) fn combined(
        &self,
        projection: WorkspaceRequirement,
    ) -> Result<WorkspaceRequirement> {
        let rms = match self {
            Self::Rms(n) => n.requirement()?,
            Self::Heads(_) | Self::Attention(_) => WorkspaceRequirement::NONE,
        };
        let bytes = usize::try_from(
            rms.capacity
                .preferred()
                .max(projection.capacity.preferred()),
        )
        .map_err(|_| error("host projection scratch overflow"))?;
        let scratch = Layout::from_size_align(bytes, rms.alignment.max(projection.alignment))
            .map_err(error)?;
        let (rows, width) = self.geometry();
        let layout = WorkspaceLayout::new([scratch, activation(rows, width)?])?;
        Ok(WorkspaceRequirement {
            capacity: ep::CapacityRange::exact(layout.bytes() as u64),
            alignment: layout.alignment(),
            ..projection
        })
    }

    pub(super) fn host_workspace(
        &self,
        projection: &dyn Kernel,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        if self.linear() {
            return Ok(WorkspacePreparation::Deferred);
        }
        let requirement = projection
            .workspace_requirement(inputs, outputs)?
            .require_ready()?;
        Ok(WorkspacePreparation::Ready(self.combined(requirement)?))
    }
    pub(super) fn run_host(
        &self,
        projection: &dyn Kernel,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        ctx: KernelExecutionContext<'_>,
        layouts: &output_heads::Layouts,
    ) -> Result<()> {
        // The packed multi-matmul schema admits at most eight banks, each
        // with an optional bias. Keep view descriptors on the stack.
        const BANKS: usize = multi::MAX_BANKS;
        const PORTS: usize = 1 + 2 * BANKS;
        let (inputs, extra) = context::split(inputs, matches!(self, Self::Attention(_)))?;
        let (inputs, gate) = heads::split_gate(inputs, matches!(self, Self::Heads(h) if h.gated))?;
        let Some((trailing, args @ [x, ..])) = inputs.split_last() else {
            return Err(error(
                "host projection requires an activation and a scale or residual",
            ));
        };
        let (args, cache) = layouts.bind(args)?;
        let valid = if matches!(
            self,
            Self::Rms(Norm {
                kind: Kind::Residual | Kind::SwiGlu,
                ..
            })
        ) {
            args.len() == 4 && outputs.len() == 1
        } else if self.linear() {
            args.len() == 2 && outputs.len() == 1
        } else {
            multi::supports_arity(args.len(), outputs.len())
        };
        if !valid {
            return Err(error(
                "invalid host projection arity; check weight and bias slots",
            ));
        }
        let src = host::contiguous_f32_slice(x)?;
        // An optional host upgrade may have been declined. Use the actual
        // loan, keeping the last whole F32 rows live across both kernels.
        let (rows, width) = self.geometry();
        let tmp = activation(rows, width)?;
        let bytes = ctx.workspace().map_or(0, |w| w.bytes()).checked_sub(tmp.size())
            .ok_or_else(|| error("missing host activation workspace. Prepare the host projection before execution"))?;
        let scratch = Layout::from_size_align(bytes - bytes % tmp.align(), 1).map_err(error)?;
        let [scratch, tmp] = WorkspaceLayout::new([scratch, tmp])?.bind(ctx.workspace())?;
        if std::mem::size_of_val(src) != tmp.bytes() || x.shape.last() != Some(&width) {
            return Err(error(
                "host projection input differs from its prepared shape",
            ));
        }
        match self {
            Self::Rms(n) => n.run(
                ep::DevicePtr(src.as_ptr().cast()),
                src.len(),
                *trailing,
                tmp.ptr(),
                ctx.for_workspace(Some(scratch)),
            )?,
            Self::Attention(a) => a.run(x, extra, tmp.ptr())?,
            Self::Heads(layout) => {
                layout.validate(x.shape)?;
                // SAFETY: the bound scratch is disjoint, F32-aligned, and exactly
                // the size of src. The permutation initializes every element.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        tmp.ptr().0.cast::<std::mem::MaybeUninit<f32>>(),
                        src.len(),
                    )
                };
                if let Some(gate) = gate {
                    layout.write_gated(src, gate, 0, dst, std::mem::MaybeUninit::new)?;
                } else {
                    layout.pack(src, 0, dst.len(), |offset, data| {
                        dst[offset..offset + data.len()].write_copy_of_slice(data);
                    })?;
                }
            }
        }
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
        // The projection has finished reading its activation. Reuse it one
        // bank at a time, without extending the workspace lifetime or size.
        for (layout, y) in layouts.banks.iter().zip(outputs) {
            if let Some(layout) = layout {
                layout.reorder_host(y, tmp, cache)?;
            }
        }
        Ok(())
    }
}
