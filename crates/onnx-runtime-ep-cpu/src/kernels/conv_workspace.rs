//! One coarse lane: live im2col plus optional NN packing, reused by groups.
use super::super::matmul::operation::{BoundOperation, OperationPlan};
use super::*;
use onnx_runtime_ep_api::{CapacityRange, WorkspaceLayout, WorkspaceRequirement, WorkspaceView};
use std::alloc::Layout;

// This bounded per-operation value owns no storage. Keep it inline so sizing
// and dispatch do not introduce a heap allocation for the large GEMM variant.
#[allow(clippy::large_enum_variant)]
pub(super) enum Plan {
    Empty,
    #[cfg(target_arch = "aarch64")]
    Depthwise,
    Gemm {
        matrix: GemmPlan,
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        bnns: BnnsAttempt,
    },
}
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(super) enum BnnsAttempt {
    Eligible,
    PointwiseBypass,
    Ineligible,
}

fn count(shape: &[usize], name: &str) -> Result<usize> {
    let elements = if shape.contains(&0) {
        0
    } else {
        shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Conv {name} shape {shape:?} overflows element count; reduce the dimensions"
                ))
            })?
    };
    Layout::array::<f32>(elements).map_err(|_| {
        EpError::KernelFailed(format!(
            "Conv {name} shape {shape:?} exceeds addressable f32 storage; reduce the dimensions"
        ))
    })?;
    Ok(elements)
}
impl Plan {
    pub(super) fn new(kernel: &ConvKernel) -> Result<Self> {
        match &kernel.geometry {
            ConvGeometry::D2(g) => {
                if count(&g.output, "output")? == 0 {
                    return Ok(Self::Empty);
                }
                #[cfg(target_arch = "aarch64")]
                if kernel.group > 1 && g.w[1] == 1 && kernel.group == g.x[1] && g.w[0] == g.x[1] {
                    return Ok(Self::Depthwise);
                }
                #[cfg(any(target_os = "macos", target_os = "ios"))]
                let bnns = if skip_bnns_for_pointwise_1x1(&g.w, &g.output) {
                    BnnsAttempt::PointwiseBypass
                // A zero contraction is only the bias/ReLU epilogue; keep empty
                // source descriptors out of the fallible backend convolution attempt.
                } else if kernel.group == 1 && g.w[1] != 0 && g.dilations.iter().all(|&d| d == 1) {
                    BnnsAttempt::Eligible
                } else {
                    BnnsAttempt::Ineligible
                };
                Ok(Self::Gemm {
                    matrix: GemmPlan::new(ConvGeometry::D2(*g), kernel.group, kernel.backend)?,
                    #[cfg(any(target_os = "macos", target_os = "ios"))]
                    bnns,
                })
            }
            ConvGeometry::D3(g) => {
                if count(&g.output, "output")? == 0 {
                    return Ok(Self::Empty);
                }
                Ok(Self::Gemm {
                    matrix: GemmPlan::new(ConvGeometry::D3(*g), kernel.group, kernel.backend)?,
                    #[cfg(any(target_os = "macos", target_os = "ios"))]
                    bnns: BnnsAttempt::Ineligible,
                })
            }
        }
    }
    pub(super) fn requirement(&self) -> WorkspaceRequirement {
        match self {
            Self::Gemm { matrix, .. } => matrix.requirement(),
            _ => WorkspaceRequirement::NONE,
        }
    }
}

pub(super) struct GemmPlan {
    pub(super) geometry: ConvGeometry,
    pub(super) group: usize,
    pub(super) input_len: usize,
    pub(super) weight_len: usize,
    pub(super) m: usize,
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) pointwise: bool,
    pub(super) output_len: usize,
    col_len: usize,
    phase: OperationPlan,
    minimum: WorkspaceLayout<2>,
    preferred: WorkspaceLayout<2>,
}
pub(super) struct BoundGemm<'p, 's> {
    plan: &'p GemmPlan,
    col: WorkspaceView,
    phase: BoundOperation<'p, 's>,
}
impl GemmPlan {
    pub(super) fn new(
        geometry: ConvGeometry,
        group: usize,
        backend: crate::backend::CpuBackend,
    ) -> Result<Self> {
        let (input_len, weight_len, output_len, m, k, n, pointwise) = match &geometry {
            ConvGeometry::D2(g) => {
                let input_len = count(&g.x, "input")?;
                let weight_len = count(&g.w, "weights")?;
                let output_len = count(&g.output, "output")?;
                let m = g.w[0] / group;
                let k = count(&[g.w[1], g.w[2], g.w[3]], "contraction matrix")?;
                let n = count(&g.output[2..], "output spatial matrix")?;
                let pointwise = g.w[2..] == [1, 1]
                    && g.strides == [1, 1]
                    && g.dilations == [1, 1]
                    && g.pads == [0, 0, 0, 0];
                (input_len, weight_len, output_len, m, k, n, pointwise)
            }
            ConvGeometry::D3(g) => {
                let input_len = count(&g.x, "input")?;
                let weight_len = count(&g.w, "weights")?;
                let output_len = count(&g.output, "output")?;
                let m = g.w[0] / group;
                let k = count(&[g.w[1], g.w[2], g.w[3], g.w[4]], "contraction matrix")?;
                let n = count(&g.output[2..], "output spatial matrix")?;
                let pointwise = g.w[2..] == [1, 1, 1]
                    && g.strides == [1, 1, 1]
                    && g.dilations == [1, 1, 1]
                    && g.pads == [0, 0, 0, 0, 0, 0];
                (input_len, weight_len, output_len, m, k, n, pointwise)
            }
        };
        let col_len = if pointwise || output_len == 0 {
            0
        } else {
            count(&[k, n], "im2col")?
        };

        let phase = if output_len == 0 {
            OperationPlan::EMPTY
        } else {
            OperationPlan::f32_shapes(&[m, k], &[k, n], backend)?
        };
        let col = Layout::array::<f32>(col_len).map_err(|_| EpError::KernelFailed("Conv im2col exceeds addressable workspace; reduce the spatial/contraction dimensions".into()))?;
        let minimum = WorkspaceLayout::new([col, Layout::new::<()>()])?;
        let req = phase.requirement();
        // Both regions must coexist. Only optional combined capacity overflow
        // disables native packing; the required im2col layout remains usable.
        let preferred = Layout::from_size_align(req.capacity.preferred() as usize, req.alignment)
            .ok()
            .and_then(|region| WorkspaceLayout::new([col, region]).ok())
            .unwrap_or(minimum);
        Ok(Self {
            geometry,
            group,
            input_len,
            weight_len,
            m,
            k,
            n,
            pointwise,
            output_len,
            col_len,
            phase,
            minimum,
            preferred,
        })
    }
    fn layout(&self, workspace: Option<WorkspaceView>) -> WorkspaceLayout<2> {
        if workspace.map_or(0, |v| v.bytes()) >= self.preferred.bytes() {
            self.preferred
        } else {
            self.minimum
        }
    }
    pub(super) fn requirement(&self) -> WorkspaceRequirement {
        WorkspaceRequirement {
            capacity: CapacityRange::new(
                self.minimum.bytes() as u64,
                self.preferred.bytes() as u64,
            )
            .expect("preferred includes required im2col"),
            alignment: self.minimum.alignment().max(self.preferred.alignment()),
            ..WorkspaceRequirement::NONE
        }
    }
    /// # Safety
    /// The complete Host workspace is exclusive and disjoint from all tensor
    /// payloads until every serial group and joined helper has retired.
    pub(super) unsafe fn bind<'p, 's>(
        &'p self,
        workspace: Option<WorkspaceView>,
    ) -> Result<BoundGemm<'p, 's>> {
        let [col, phase] = self.layout(workspace).bind(workspace)?;
        // SAFETY: the checked composite makes the phase disjoint from col.
        let phase = unsafe { self.phase.bind(Some(phase)) }?;
        Ok(BoundGemm {
            plan: self,
            col,
            phase,
        })
    }
    /// # Safety
    /// `col` is this plan's exclusive bound region, live through the returned
    /// borrow; all elements are initialized before constructing f32 references.
    unsafe fn initialize_col<'s>(&self, col: WorkspaceView) -> &'s mut [f32] {
        if self.col_len == 0 {
            return &mut [];
        }
        let p = col.ptr().0.cast::<f32>();
        // SAFETY: checked bind proves the full aligned region, caller lends it.
        unsafe {
            std::ptr::write_bytes(p, 0, self.col_len);
            std::slice::from_raw_parts_mut(p, self.col_len)
        }
    }
}

impl<'p, 's> BoundGemm<'p, 's> {
    pub(super) fn plan(&self) -> &GemmPlan {
        self.plan
    }
    pub(super) fn parts(&mut self) -> (&GemmPlan, &mut [f32], &mut BoundOperation<'p, 's>) {
        // SAFETY: only checked bind constructs this exclusive capability; the
        // two returned mutable borrows cover disjoint composite regions.
        let col = unsafe { self.plan.initialize_col(self.col) };
        (self.plan, col, &mut self.phase)
    }
}
