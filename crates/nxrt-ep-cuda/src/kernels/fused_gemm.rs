//! cuBLASLt fused-epilogue GEMMs for the private CUDA and `com.microsoft`
//! `FusedMatMulBias` and `FusedGemm` operators.
//!
//! Both kernels require a dense per-N bias vector. cuBLASLt sees the row-major
//! output as column-major `Yᵀ[N,M]`, so its bias-vector length is exactly `N`,
//! matching the ONNX output-channel axis without a transpose or materialization.

use std::borrow::Cow;
use std::ffi::c_void;
use std::sync::Arc;

use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, Result, TensorMetadata, TensorMut, TensorView,
    WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::{DataType, Node, Shape};

use crate::blas::{self, GemmDtype, GemmEpilogue, GemmEpilogueKind, GemmEx};
use crate::error::not_implemented;
use crate::runtime::{CudaRuntime, cuptr};

use super::gemm::plan_gemm;

pub struct FusedMatMulBiasFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for FusedMatMulBiasFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        crate::optimizer::StandaloneCudaRewrite::validate(node)?;
        Ok(Box::new(FusedEpilogueKernel {
            runtime: self.runtime.clone(),
            op_name: "FusedMatMulBias",
            private: node.domain() == crate::CUDA_DOMAIN,
            epilogue: GemmEpilogueKind::Bias,
            alpha: 1.0,
            beta: 1.0,
            trans_a: false,
            trans_b: false,
        }))
    }
}

pub struct FusedGemmFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for FusedGemmFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        crate::optimizer::StandaloneCudaRewrite::validate(node)?;
        let activation = match node.attr("activation") {
            Some(attr) => attr.as_str().ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep FusedGemm: activation must be a valid UTF-8 string".into(),
                )
            })?,
            None => "Relu",
        };
        let epilogue = parse_activation(activation)?;
        for attr in ["activation_alpha", "activation_beta", "activation_gamma"] {
            if node.attr(attr).is_some() {
                return Err(not_implemented(format!(
                    "FusedGemm attribute {attr}; cuBLASLt Relu/Gelu epilogues have no \
                     parameterized activation form"
                )));
            }
        }
        Ok(Box::new(FusedEpilogueKernel {
            runtime: self.runtime.clone(),
            op_name: "FusedGemm",
            private: node.domain() == crate::CUDA_DOMAIN,
            epilogue,
            alpha: node
                .attr("alpha")
                .and_then(|attr| attr.as_float())
                .unwrap_or(1.0),
            beta: node
                .attr("beta")
                .and_then(|attr| attr.as_float())
                .unwrap_or(1.0),
            trans_a: node
                .attr("transA")
                .and_then(|attr| attr.as_int())
                .unwrap_or(0)
                != 0,
            trans_b: node
                .attr("transB")
                .and_then(|attr| attr.as_int())
                .unwrap_or(0)
                != 0,
        }))
    }
}

fn parse_activation(activation: &str) -> Result<GemmEpilogueKind> {
    match activation.trim().to_ascii_lowercase().as_str() {
        "" | "none" | "identity" => Ok(GemmEpilogueKind::Bias),
        "relu" => Ok(GemmEpilogueKind::ReluBias),
        "gelu" => Ok(GemmEpilogueKind::GeluBias),
        other => Err(not_implemented(format!(
            "FusedGemm activation {other:?}; supported activations are Relu, Gelu, \
                     and an empty/Identity activation"
        ))),
    }
}

pub(crate) fn unsupported_reason(node: &Node, shapes: &[Shape]) -> Option<Cow<'static, str>> {
    let [a, b, bias] = shapes else {
        return Some(Cow::Owned(format!(
            "{}: CUDA requires exactly 3 input shapes (A, B, bias), got {} — export the fused op with a dense per-output-channel bias",
            node.op_type,
            shapes.len()
        )));
    };
    if a.len() != 2 || b.len() != 2 || bias.len() != 1 {
        return Some(Cow::Owned(format!(
            "{}: CUDA requires rank-2 A/B and rank-1 bias, got ranks {}/{}/{} — reshape inputs or decompose the fused op",
            node.op_type,
            a.len(),
            b.len(),
            bias.len()
        )));
    }

    let (trans_a, trans_b) = if node.op_type == "FusedGemm" {
        (
            node.attr("transA")
                .and_then(|attr| attr.as_int())
                .unwrap_or(0)
                != 0,
            node.attr("transB")
                .and_then(|attr| attr.as_int())
                .unwrap_or(0)
                != 0,
        )
    } else {
        (false, false)
    };
    let a_k = if trans_a { a[0] } else { a[1] };
    let (b_k, n) = if trans_b { (b[1], b[0]) } else { (b[0], b[1]) };

    if a_k != b_k || bias[0] != n {
        return Some(Cow::Owned(format!(
            "{}: CUDA requires matching K dimensions and bias length N, got A.K={a_k:?}, B.K={b_k:?}, bias={:?}, N={n:?} — export compatible dimensions or decompose the fused op",
            node.op_type, bias[0]
        )));
    }
    None
}

struct FusedEpilogueKernel {
    runtime: Arc<CudaRuntime>,
    op_name: &'static str,
    private: bool,
    epilogue: GemmEpilogueKind,
    alpha: f32,
    beta: f32,
    trans_a: bool,
    trans_b: bool,
}

fn gemm_dtype(dtype: DataType, op_name: &str) -> Result<GemmDtype> {
    match dtype {
        DataType::Float32 => Ok(GemmDtype::F32),
        DataType::Float16 => Ok(GemmDtype::F16),
        DataType::BFloat16 => Ok(GemmDtype::Bf16),
        other => Err(not_implemented(format!(
            "{op_name} dtype {other:?}; supported dtypes are f32, f16, and bf16"
        ))),
    }
}

impl FusedEpilogueKernel {
    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        if inputs.len() != 3 || outputs.len() != 1 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {}: expected A, B, per-N bias and one output, got {} inputs and {} outputs",
                self.op_name,
                inputs.len(),
                outputs.len()
            )));
        }
        let (a, b, bias) = (&inputs[0], &inputs[1], &inputs[2]);
        if self.private && a.dtype != DataType::Float32 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {}: recovered GEMM epilogues require Float32, got {:?}; use standard ONNX MatMul and Add for narrow inputs",
                self.op_name, a.dtype
            )));
        }
        let dtype = gemm_dtype(a.dtype, self.op_name)?;
        if b.dtype != a.dtype || bias.dtype != a.dtype || outputs[0].dtype != a.dtype {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {}: mixed dtypes A={:?} B={:?} bias={:?} Y={:?}; all must match",
                self.op_name, a.dtype, b.dtype, bias.dtype, outputs[0].dtype
            )));
        }
        for (name, contiguous) in [
            ("A", a.is_contiguous()),
            ("B", b.is_contiguous()),
            ("bias", bias.is_contiguous()),
            ("Y", outputs[0].is_contiguous()),
        ] {
            if !contiguous {
                return Err(not_implemented(format!(
                    "{} with non-contiguous {name}; materialise it first",
                    self.op_name
                )));
            }
        }

        let plan = plan_gemm(a.shape, b.shape, self.trans_a, self.trans_b)?;
        if outputs[0].shape != [plan.m, plan.n] {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {}: output shape {:?}, expected [{}, {}]",
                self.op_name, outputs[0].shape, plan.m, plan.n
            )));
        }
        if bias.shape != [plan.n] {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {}: bias shape {:?}; cuBLASLt fused bias must be the per-N vector [{}]",
                self.op_name, bias.shape, plan.n
            )));
        }
        if self.beta != 1.0 {
            return Err(not_implemented(format!(
                "{} beta={}; cuBLASLt BIAS_POINTER adds an unscaled bias, so fused execution \
                 currently requires beta=1",
                self.op_name, self.beta
            )));
        }
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let mut flops = (plan.m as u64)
                .saturating_mul(plan.n as u64)
                .saturating_mul(plan.k as u64)
                .saturating_mul(2)
                .saturating_add((plan.m as u64).saturating_mul(plan.n as u64));
            let elements = (plan.m as u64).saturating_mul(plan.n as u64);
            flops = match self.epilogue {
                GemmEpilogueKind::Bias => flops,
                GemmEpilogueKind::ReluBias => flops.saturating_add(elements),
                GemmEpilogueKind::GeluBias => flops.saturating_add(elements.saturating_mul(6)),
            };
            flops
        });

        let a_ptr = cuptr(a.data_ptr::<u8>() as *const c_void);
        let b_ptr = cuptr(b.data_ptr::<u8>() as *const c_void);
        let bias_ptr = cuptr(bias.data_ptr::<u8>() as *const c_void);
        let y_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let params = GemmEx {
            dtype,
            transa: plan.transa,
            transb: plan.transb,
            m: plan.n,
            n: plan.m,
            k: plan.k,
            alpha: self.alpha,
            beta: 0.0,
            a: b_ptr,
            lda: plan.ldb_operand,
            b: a_ptr,
            ldb: plan.lda_operand,
            c: y_ptr,
            ldc: plan.n,
            epilogue: Some(GemmEpilogue {
                kind: self.epilogue,
                bias: bias_ptr,
            }),
        };
        // SAFETY: dense device buffers and the per-N bias were validated above;
        // the row-major/column-major dimensions and leading dimensions come from
        // the shared Gemm plan; workspace and stream are live for the call.
        unsafe {
            blas::governed_gemm_ex(
                self.runtime.blas(),
                self.runtime.stream_ptr(),
                &params,
                workspace,
                self.op_name,
            )
        }
        .and_then(|()| self.runtime.synchronize())
    }

    fn workspace_requirement_for(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<WorkspaceRequirement> {
        let [a, b, bias] = inputs else {
            return Ok(WorkspaceRequirement::NONE);
        };
        let dtype = gemm_dtype(a.dtype, self.op_name)?;
        let plan = plan_gemm(a.shape, b.shape, self.trans_a, self.trans_b)?;
        if bias.shape != [plan.n] {
            return Ok(WorkspaceRequirement::NONE);
        }
        let params = GemmEx {
            dtype,
            transa: plan.transa,
            transb: plan.transb,
            m: plan.n,
            n: plan.m,
            k: plan.k,
            alpha: self.alpha,
            beta: 0.0,
            a: 1,
            lda: plan.ldb_operand,
            b: 1,
            ldb: plan.lda_operand,
            c: 1,
            ldc: plan.n,
            epilogue: Some(GemmEpilogue {
                kind: self.epilogue,
                bias: 0,
            }),
        };
        let bytes = blas::gemm_ex_workspace_bytes(self.runtime.blas(), &params)?;
        Ok(blas::governed_workspace_requirement(bytes))
    }
}

impl Kernel for FusedEpilogueKernel {
    fn supports_metadata_output_shapes(&self) -> bool {
        self.private
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if !self.private {
            return Ok(None);
        }
        let [a, b, bias] = inputs else {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {}: expected A, B and bias to determine the output shape",
                self.op_name
            )));
        };
        let plan = plan_gemm(a.shape, b.shape, self.trans_a, self.trans_b)?;
        if !a.present || !b.present || !bias.present || bias.shape != [plan.n] {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {}: expected present A and B matrices and bias shape [{}], got bias shape {:?}",
                self.op_name, plan.n, bias.shape
            )));
        }
        Ok(Some(vec![vec![plan.m, plan.n]]))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<nxrt_ep_api::WorkspacePreparation> {
        self.workspace_requirement_for(inputs)
            .map(nxrt_ep_api::WorkspacePreparation::Ready)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run(inputs, outputs, workspace)
    }

    fn supports_strided_input(&self, _idx: usize) -> bool {
        false
    }

    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        nxrt_ep_api::CaptureSupport::unsupported(
            "fused GEMM performs a per-call cuBLASLt heuristic query and synchronization",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Dim, NodeId};

    #[test]
    fn activation_mapping_and_rejection() {
        assert_eq!(parse_activation("").unwrap(), GemmEpilogueKind::Bias);
        assert_eq!(
            parse_activation("Relu").unwrap(),
            GemmEpilogueKind::ReluBias
        );
        assert_eq!(
            parse_activation("GELU").unwrap(),
            GemmEpilogueKind::GeluBias
        );
        let error = parse_activation("LeakyRelu").unwrap_err();
        assert!(format!("{error}").contains("supported activations"));
    }

    #[test]
    fn placement_decline_explains_rank_contract() {
        let mut node = Node::new(NodeId(0), "FusedGemm", vec![], vec![]);
        node.set_domain("com.microsoft");
        let reason = unsupported_reason(
            &node,
            &[
                vec![Dim::Static(2), Dim::Static(3), Dim::Static(4)],
                vec![Dim::Static(4), Dim::Static(5)],
                vec![Dim::Static(5)],
            ],
        )
        .expect("rank-3 A must be declined");
        assert!(reason.contains("rank-2 A/B and rank-1 bias"), "{reason}");
        assert!(reason.contains("reshape inputs"), "{reason}");
    }
}
