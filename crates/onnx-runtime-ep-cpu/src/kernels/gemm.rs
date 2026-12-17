//! `Gemm`: general matrix multiply `Y = alpha * A' * B' + beta * C` for floating
//! point tensors (`docs/architecture/ORT2.md` §4.4).
//!
//! Before opset 29, both operands are matrices. From opset 29, A preserves
//! its leading axes, and transA swaps its last two axes (if present).

use onnx_runtime_ep_api::{
    EpError, Kernel, KernelFactory, Result, TensorMetadata, TensorMut, TensorView, WorkspaceLayout,
    WorkspaceRequirement, WorkspaceView,
};
use onnx_runtime_ir::gemm::{GemmGeometry, ND_GEMM_OPSET, checked_elements, validate_bias};
use onnx_runtime_ir::{DataType, Node};

use std::alloc::Layout;

pub(crate) const DTYPES: &[DataType] = super::FLOAT_DTYPES;

use super::add::broadcast_apply;
use super::check_arity;
use super::half_gemm::{self, HalfFormat, MatrixLayout};
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
use super::half_gemv;
use super::matmul::{self, MatMulPrepack};
use crate::dtype::{to_dense_f32_widen, write_dense_f32_narrow};

/// f32 Gemm kernel carrying its scalar/transpose attributes.
pub struct GemmKernel {
    backend: crate::backend::CpuBackend,
    alpha: f32,
    beta: f32,
    trans_a: bool,
    trans_b: bool,
    nd: bool,
    /// Densification and weight-transpose memos for constant (initializer)
    /// operands, shared with `MatMul` so both ops cache a given weight once.
    prepack: MatMulPrepack,
}

/// One live route supplies both fallback capacity and execution dispatch.
/// Optional packed preparation may decline, so it retains the blocked plan.
enum HalfExecution {
    Other,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    Decode(HalfFormat),
    Blocked {
        format: HalfFormat,
        plan: half_gemm::Plan,
    },
}
impl HalfExecution {
    fn blocked(&self) -> Option<(HalfFormat, &half_gemm::Plan)> {
        match self {
            Self::Blocked { format, plan } => Some((*format, plan)),

            _ => None,
        }
    }
}
struct GemmWorkspacePlan {
    layout: WorkspaceLayout<4>,
    half: HalfExecution,
    dense: Option<matmul::dense_workspace::Plan>,
    preferred_layout: WorkspaceLayout<4>,
}

impl GemmWorkspacePlan {
    fn requirement(&self) -> WorkspaceRequirement {
        WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::new(
                self.layout.bytes() as u64,
                self.preferred_layout.bytes() as u64,
            )
            .expect("preferred GEMM capacity contains the executable minimum"),
            alignment: self.layout.alignment(),
            ..WorkspaceRequirement::NONE
        }
    }
    fn bind(&self, offer: Option<WorkspaceView>) -> Result<[WorkspaceView; 4]> {
        if offer.map_or(0, |view| view.bytes()) >= self.preferred_layout.bytes()
            && let Ok(regions) = self.preferred_layout.bind(offer)
        {
            return Ok(regions);
        }
        self.layout.bind(offer).map_err(|source| EpError::Backend {
            operation: "bind complete Gemm result, transpose and packing workspace",
            source: Box::new(source),
        })
    }
    fn run_dense(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        geometry: GemmGeometry,
        phase: WorkspaceView,
    ) -> Result<()> {
        if let Some(plan) = self
            .dense
            .as_ref()
            .filter(|plan| plan.region().size() <= phase.bytes())
        {
            // SAFETY: the caller's complete operation bind proved this region
            // disjoint from transposes, matrices and output until compute joins.
            let [mut scratch] = unsafe {
                super::decoded_projection::ProjectionScratch::bind_layout(
                    "Gemm NN phase",
                    WorkspaceLayout::new([Layout::array::<f32>(phase.bytes() / 4)
                        .expect("bound GEMM phase is addressable f32 storage")])?,
                    Some(phase),
                )
            }?;
            plan.run(a, b, out, &mut scratch)
        } else {
            // Explicit low-capacity tier: never redispatch to owning SIMD NN.
            matmul::gemm_with_backend(
                crate::backend::CpuBackend::Generic,
                a,
                b,
                out,
                geometry.rows,
                geometry.k,
                geometry.n,
            )
        }
    }
}

/// Factory reading `alpha`/`beta` (default 1.0) and `transA`/`transB`
/// (default 0).
pub struct GemmFactory {
    backend: crate::backend::CpuBackend,
    resources: crate::CpuMemoryResources,
}
impl GemmFactory {
    pub fn new(resources: crate::CpuMemoryResources, backend: crate::backend::CpuBackend) -> Self {
        Self { backend, resources }
    }
}
impl Default for GemmFactory {
    fn default() -> Self {
        Self::new(
            crate::CpuMemoryResources::default(),
            crate::backend::CpuBackend::detect(),
        )
    }
}

impl KernelFactory for GemmFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[onnx_runtime_ir::Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        onnx_runtime_ep_api::gemm::unsupported_reason(node, opset, shapes, input_dtypes, DTYPES)
    }

    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let alpha = node.attr("alpha").and_then(|a| a.as_float()).unwrap_or(1.0);
        let beta = node.attr("beta").and_then(|a| a.as_float()).unwrap_or(1.0);
        let trans_a = node.attr("transA").and_then(|a| a.as_int()).unwrap_or(0) != 0;
        let trans_b = node.attr("transB").and_then(|a| a.as_int()).unwrap_or(0) != 0;
        Ok(Box::new(GemmKernel {
            backend: self.backend,
            alpha,
            beta,
            trans_a,
            trans_b,
            nd: node
                .local_opset()
                .is_some_and(|version| version >= ND_GEMM_OPSET),
            prepack: MatMulPrepack::new(self.resources.clone()),
        }))
    }
}

impl GemmKernel {
    /// Existing nontransposed preparation is unchanged. Retained B transposes
    /// use node-owned weights; other transposes borrow execution scratch.
    /// A-transpose preparation
    /// is currently scratch even for constants (there is no retained A cache).
    fn retains_transpose(&self, index: usize) -> bool {
        index == 1 && self.prepack.retains_constant(index)
    }

    fn half_execution(
        &self,
        views: Option<&[TensorView<'_>]>,
        geometry: GemmGeometry,
    ) -> Result<HalfExecution> {
        let Some([a, b, ..]) = views else {
            return Ok(HalfExecution::Other);
        };
        let Some(format) = matmul::half_storage_format(a.dtype, b.dtype) else {
            return Ok(HalfExecution::Other);
        };
        if geometry.elements == 0 || geometry.k == 0 {
            return Ok(HalfExecution::Other);
        }
        crate::dtype::validate_f32_widen_input("Gemm half A", a)?;
        crate::dtype::validate_f32_widen_input("Gemm half B", b)?;
        // Raw half slices require aligned origins. Legal unaligned Host views
        // retain the scalar widening route, which uses unaligned reads.
        if !a.data_ptr::<u16>().is_aligned() || !b.data_ptr::<u16>().is_aligned() {
            return Ok(HalfExecution::Other);
        }
        let trans_a = Self::transpose_a(geometry, a.shape.len());
        let (m, k, n) = (geometry.rows, geometry.k, geometry.n);
        // This is the original decode predicate, resolved once for planning
        // and execution. Dense A has exactly K values by validated geometry.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
        if !trans_a
            && m == 1
            && b.is_contiguous()
            && b.numel() == k.saturating_mul(n)
            && half_gemv::simd_available(format)
            && {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    matmul::half_decode_gemv_enabled()
                }
                #[cfg(target_arch = "aarch64")]
                {
                    true
                }
            }
        {
            return Ok(HalfExecution::Decode(format));
        }
        if !a.is_contiguous() || !b.is_contiguous() {
            return Ok(HalfExecution::Other);
        }
        let plan = half_gemm::Plan::new(if trans_a { geometry.m } else { m }, k, n)?;

        Ok(HalfExecution::Blocked { format, plan })
    }

    fn layout_plan(
        &self,
        metadata: &[TensorMetadata<'_>],
        views: Option<&[TensorView<'_>]>,
    ) -> Result<GemmWorkspacePlan> {
        let [a, b, ..] = metadata else {
            return Err(EpError::KernelFailed(
                "Gemm requires A and B metadata; provide both operands before planning workspace"
                    .into(),
            ));
        };
        if !a.present || !b.present {
            return Err(EpError::KernelFailed(
                "Gemm requires present A and B; supply both operands".into(),
            ));
        }
        let geometry = self.geometry(a.shape, b.shape)?;
        let output = Layout::array::<f32>(geometry.elements).map_err(|_| EpError::KernelFailed(format!("Gemm output staging of {} f32 values exceeds addressable workspace; reduce matrix dimensions", geometry.elements)))?;
        if geometry.elements == 0 || geometry.k == 0 {
            let layout = WorkspaceLayout::new([
                Layout::new::<[f32; 0]>(),
                Layout::new::<[f32; 0]>(),
                Layout::new::<[f32; 0]>(),
                output,
            ])?;
            return Ok(GemmWorkspacePlan {
                layout,
                half: HalfExecution::Other,
                dense: None,
                preferred_layout: layout,
            });
        }
        let half = self.half_execution(views, geometry)?;
        let half_direct = !matches!(half, HalfExecution::Other);
        let mut regions = [Layout::new::<[f32; 0]>(); 4];
        regions[3] = output;
        if let Some((_, plan)) = half.blocked() {
            regions[2] = plan.allocation_layout();
        }
        for (index, transpose) in [Self::transpose_a(geometry, a.shape.len()), self.trans_b]
            .into_iter()
            .enumerate()
        {
            if !transpose || half_direct || self.retains_transpose(index) {
                continue;
            }
            let shape = metadata[index].shape;
            let elements = checked_elements(shape).ok_or_else(|| EpError::KernelFailed(format!("Gemm operand {index} shape {shape:?} overflows element capacity; use addressable matrix dimensions")))?;
            let borrowed = views.is_some_and(|views| {
                views
                    .get(index)
                    .is_some_and(|view| Self::borrowable(view, transpose))
            });
            if !borrowed {
                regions[index] = Layout::array::<f32>(elements).map_err(|_| EpError::KernelFailed(format!("Gemm operand {index} shape {shape:?} exceeds f32 workspace capacity; reduce the matrix dimensions")))?;
            }
        }
        let layout = WorkspaceLayout::new(regions)?;
        let dense_fallback = matches!(&half, HalfExecution::Other);
        let mut dense = if dense_fallback {
            matmul::dense_workspace::Plan::optional(
                self.backend,
                geometry.rows,
                geometry.k,
                geometry.n,
                matmul::dense_workspace::Scheduling::Parallel,
            )?
        } else {
            None
        };
        // Half and dense NN execute mutually exclusive phases. The existing
        // transpose lanes remain live, so only the final phase may be reused.
        let mut preferred_regions = regions;
        if let Some(plan) = &dense {
            preferred_regions[2] = plan.region();
        }
        let preferred_layout = match WorkspaceLayout::new(preferred_regions) {
            Ok(layout) => layout,
            // Every individual region is valid: only aggregate capacity can
            // fail. Preserve baseline execution without optional NN packing.
            Err(_) => {
                dense = None;
                layout
            }
        };
        Ok(GemmWorkspacePlan {
            layout,
            half,
            dense,
            preferred_layout,
        })
    }

    fn borrowable(view: &TensorView<'_>, transpose: bool) -> bool {
        view.dtype == DataType::Float32
            && view.is_contiguous()
            && (!transpose || view.shape.iter().rev().take(2).any(|&dim| dim <= 1))
    }

    fn geometry(&self, a: &[usize], b: &[usize]) -> Result<GemmGeometry> {
        GemmGeometry::new(a, b, self.trans_a, self.trans_b, self.nd).map_err(EpError::KernelFailed)
    }

    fn transpose_a(geometry: GemmGeometry, a_rank: usize) -> bool {
        if a_rank == 2 {
            geometry.axes.trans_a
        } else {
            geometry.transposes_a_storage()
        }
    }

    /// Keep optional decode/packed preparation outside the caller's hot body.
    /// Retain inline(never): the existing transposed prefill study measured
    /// 69.7 -> 78.9 ms when this helper was inlined (12% slower), even though
    /// that route declined the helper. No new latency claim is made here.
    /// The shared route already proved eligibility; packed admission can still
    /// decline and then consumes its pre-bound blocked fallback.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn try_half_fast_path(
        &self,
        route: &HalfExecution,
        a: &TensorView,
        b: &TensorView,
        m: usize,
        k: usize,
        n: usize,
        trans_b: bool,
        output: &mut [f32],
    ) -> Result<bool> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
        if let HalfExecution::Decode(format) = route {
            b.validate()?;
            let a_dense = self.prepack.dense(0, a)?;
            if a_dense.len() != k {
                return Err(EpError::KernelFailed(format!(
                    "Gemm decode A has {} prepared elements, expected K={k}; preserve the validated activation shape",
                    a_dense.len()
                )));
            }
            // SAFETY: the shared route proves half dtype, contiguous B and
            // exactly K*N elements; validate proves the complete live storage.
            let b_bits = unsafe { std::slice::from_raw_parts(b.data_ptr::<u16>(), k * n) };
            if output.len() != n {
                return Err(EpError::KernelFailed(format!(
                    "Gemm half decode needs N={n} staged output values, received {}; bind the complete result",
                    output.len()
                )));
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                count_half_decode_gemv();
                matmul::half_decode_gemv_dispatch(
                    *format,
                    &self.prepack,
                    b,
                    &a_dense,
                    b_bits,
                    output,
                    k,
                    n,
                    trans_b,
                )?;
            }
            #[cfg(target_arch = "aarch64")]
            {
                if trans_b {
                    half_gemv::gemv_half_nk(*format, &a_dense, b_bits, output, k, n);
                } else {
                    half_gemv::gemv_half_kn(*format, &a_dense, b_bits, output, k, n);
                }
            }
            return Ok(true);
        }

        let _ = (route, a, b, m, k, n, trans_b, output);
        Ok(false)
    }
}

impl Kernel for GemmKernel {
    fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        self.prepack.set_constant_inputs(constant_inputs);
    }

    fn shareable_constant_state(&self) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        self.prepack.shareable_constant_state()
    }
    fn adopt_shareable_constant_state(
        &mut self,
        state: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        self.prepack.adopt_shareable_constant_state(state)
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[onnx_runtime_ep_api::OutputMetadata<'_>],
    ) -> Result<onnx_runtime_ep_api::WorkspacePreparation> {
        if matmul::wide::metadata_required(inputs, _outputs)
            || inputs
                .first()
                .zip(inputs.get(1))
                .is_some_and(|(a, b)| matmul::half_storage_format(a.dtype, b.dtype).is_some())
        {
            return Ok(onnx_runtime_ep_api::WorkspacePreparation::Deferred);
        }
        let plan = self.layout_plan(inputs, None)?;
        Ok(onnx_runtime_ep_api::WorkspacePreparation::Ready(
            plan.requirement(),
        ))
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        _output_views: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        _outputs: &[onnx_runtime_ep_api::OutputMetadata<'_>],
        _cached: Option<onnx_runtime_ep_api::WorkspacePreparation>,
    ) -> Result<onnx_runtime_ep_api::WorkspaceExecutionPreparation> {
        if matmul::wide::required(inputs, _output_views) {
            return Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(
                matmul::wide::workspace(inputs, _output_views, self.beta != 0.0)?,
            ));
        }
        let plan = self.layout_plan(metadata, Some(inputs))?;
        Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(
            plan.requirement(),
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run(inputs, outputs, workspace)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

impl GemmKernel {
    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        check_arity("Gemm", inputs, outputs, 2, 3, 1)?;
        let bias = inputs.get(2).filter(|c| !c.is_absent());
        // Older CPU kernels intentionally accept widening into f32 outputs.
        onnx_runtime_ep_api::gemm::validate_dtypes(
            DTYPES,
            self.nd,
            [inputs[0].dtype, inputs[1].dtype, outputs[0].dtype]
                .into_iter()
                .chain(bias.map(|c| c.dtype)),
        )
        .map_err(EpError::KernelFailed)?;
        let a_shape = inputs[0].shape;
        let b_shape = inputs[1].shape;
        let geometry = self.geometry(a_shape, b_shape)?;
        let GemmGeometry {
            rows: m,
            k,
            n,
            elements: output_elements,
            ..
        } = geometry;
        let trans_a = Self::transpose_a(geometry, a_shape.len());
        let y_shape = outputs[0].shape;
        geometry
            .validate_output(a_shape, b_shape, y_shape)
            .map_err(EpError::KernelFailed)?;
        Layout::array::<f32>(output_elements).map_err(|_| EpError::KernelFailed(format!("Gemm output {y_shape:?} exceeds addressable f32 storage; reduce the output dimensions")))?;
        if let Some(c) = bias {
            validate_bias(c.shape, y_shape).map_err(EpError::KernelFailed)?;
        }

        if matmul::wide::required(inputs, outputs) {
            return matmul::wide::execute(
                "Gemm",
                inputs,
                &mut outputs[0],
                matmul::wide::Epilogue {
                    alpha: self.alpha as f64,
                    beta: self.beta as f64,
                    relu: false,
                    transpose_a: geometry.axes.trans_a,
                    transpose_b: self.trans_b,
                },
                workspace,
            );
        }

        crate::trace::record_kernel_metrics(inputs, outputs, || {
            // Conventional roofline estimate: one multiply and one add per GEMM
            // contraction, plus scale-and-add for each optional bias output.
            let mut flops = (m as u64)
                .saturating_mul(n as u64)
                .saturating_mul(k as u64)
                .saturating_mul(2);
            if bias.is_some() && self.beta != 0.0 {
                flops = flops.saturating_add((m as u64).saturating_mul(n as u64).saturating_mul(2));
            }
            flops
        });

        // The complete result remains staged in one operation loan until every
        // operand and epilogue source has been consumed successfully.
        let metadata = std::array::from_fn::<_, 2, _>(|index| {
            TensorMetadata::new(inputs[index].dtype, inputs[index].shape, true)
        });
        let operation_plan = self.layout_plan(&metadata, Some(inputs))?;
        let regions = operation_plan.bind(workspace)?;
        if m == 1
            && !trans_a
            && self.trans_b
            && self.alpha == 1.0
            && bias.is_none()
            && k >= 32
            && output_elements == n
            && n > 0
            && matches!(&operation_plan.half, HalfExecution::Other)
            && inputs[0].dtype == DataType::Float32
            && inputs[1].dtype == DataType::Float32
            && outputs[0].dtype == DataType::Float32
            && inputs[0].is_contiguous()
            && inputs[1].is_contiguous()
            && outputs[0].is_contiguous()
            && inputs[0].device.is_host_accessible()
            && inputs[1].device.is_host_accessible()
            && outputs[0].device.is_host_accessible()
            && inputs[0].validate().is_ok()
            && inputs[1].validate().is_ok()
            && outputs[0].validate().is_ok()
            && inputs[0].numel() == k
            && inputs[1].numel() == k.checked_mul(n).unwrap_or(0)
            && outputs[0].numel() == n
        {
            let a_ptr = inputs[0].data_ptr::<f32>();
            let b_ptr = inputs[1].data_ptr::<f32>();
            let out_ptr = outputs[0].data_ptr_mut::<f32>();
            let disjoint = !a_ptr.is_null()
                && !b_ptr.is_null()
                && !out_ptr.is_null()
                && a_ptr.is_aligned()
                && b_ptr.is_aligned()
                && out_ptr.is_aligned()
                && n.checked_mul(size_of::<f32>())
                    .and_then(|ob| (out_ptr as usize).checked_add(ob))
                    .is_some_and(|out_end| {
                        let out_start = out_ptr as usize;
                        [(a_ptr, k), (b_ptr, n * k)].into_iter().all(|(p, len)| {
                            len.checked_mul(size_of::<f32>())
                                .and_then(|ib| (p as usize).checked_add(ib))
                                .is_some_and(|e| !(out_start < e && (p as usize) < out_end))
                        })
                    });
            if disjoint {
                // SAFETY: validated contiguous aligned non-aliasing Float32 views.
                // Writing through `&mut [MaybeUninit<f32>]` stays sound on
                // uninitialized `HostAllocator` outputs.
                let (a_slice, b_slice, y_slice) = unsafe {
                    (
                        std::slice::from_raw_parts(a_ptr, k),
                        std::slice::from_raw_parts(b_ptr, n * k),
                        std::slice::from_raw_parts_mut(
                            out_ptr.cast::<std::mem::MaybeUninit<f32>>(),
                            n,
                        ),
                    )
                };
                gemv_f32_nk_fast(a_slice, b_slice, y_slice, k, n);
                return Ok(());
            }
        }
        // SAFETY: the complete outer bind proves region 3 exclusive and
        // disjoint from operand transposes and the half/native packing phase.
        let [mut result_scratch] = unsafe {
            super::decoded_projection::ProjectionScratch::bind_layout(
                "Gemm staged result",
                WorkspaceLayout::new([Layout::array::<f32>(output_elements)
                    .expect("Gemm output extent was validated above")])?,
                Some(regions[3]),
            )
        }?;
        let out = result_scratch.zeroed_prefix(output_elements)?;
        let mut half_bound = operation_plan
            .half
            .blocked()
            .map(|(format, plan)| {
                // SAFETY: outer layout proved a complete aligned disjoint region;
                // the executor lends its exclusive operation backing through run.
                unsafe { plan.bind(Some(regions[2])) }.map(|bound| (format, bound))
            })
            .transpose()?;
        let half_fast_path = !matches!(&operation_plan.half, HalfExecution::Other)
            && self.try_half_fast_path(
                &operation_plan.half,
                &inputs[0],
                &inputs[1],
                m,
                k,
                n,
                self.trans_b,
                out,
            )?;
        if output_elements == 0 || k == 0 {
            out.fill(0.0 * self.alpha);
        } else {
            if half_fast_path {
                // The prepared fast path wrote the complete staged result.
            } else if let Some((format, bound)) = &mut half_bound {
                run_half_gemm_batched(
                    *format,
                    &inputs[0],
                    &inputs[1],
                    if trans_a { geometry.m } else { m },
                    k,
                    n,
                    trans_a,
                    self.trans_b,
                    if trans_a { geometry.batch } else { 1 },
                    bound,
                    out,
                )?;
            } else if m == 1
                && !trans_a
                && self.trans_b
                && k >= 32
                && inputs[0].dtype == DataType::Float32
                && inputs[1].dtype == DataType::Float32
                && inputs[0].is_contiguous()
                && inputs[1].is_contiguous()
                && inputs[0].device.is_host_accessible()
                && inputs[1].device.is_host_accessible()
                && inputs[0].validate().is_ok()
                && inputs[1].validate().is_ok()
                && inputs[0].numel() == k
                && inputs[1].numel() == k.checked_mul(n).unwrap_or(0)
                && !inputs[0].data_ptr::<f32>().is_null()
                && !inputs[1].data_ptr::<f32>().is_null()
                && inputs[0].data_ptr::<f32>().is_aligned()
                && inputs[1].data_ptr::<f32>().is_aligned()
            {
                // SAFETY: validated contiguous aligned host Float32 storage with
                // exact extents `k` and `n * k`; `MaybeUninit<f32>` is
                // `repr(transparent)` over `f32` and every element is written.
                let (a_slice, b_slice, out_uninit) = unsafe {
                    (
                        std::slice::from_raw_parts(inputs[0].data_ptr::<f32>(), k),
                        std::slice::from_raw_parts(inputs[1].data_ptr::<f32>(), n * k),
                        std::slice::from_raw_parts_mut(
                            out.as_mut_ptr().cast::<std::mem::MaybeUninit<f32>>(),
                            out.len(),
                        ),
                    )
                };
                gemv_f32_nk_fast(a_slice, b_slice, out_uninit, k, n);
            } else {
                // Each operand owns a distinct region until GEMM completes. Binding
                // checks arithmetic/alignment, not pointer validity: the executor
                // guarantees exclusive, live Host workspace for this synchronous EP.
                let prepare = |index: usize, transpose: bool| -> Result<matmul::DenseOperand<'_>> {
                    let source = &inputs[index];
                    if !transpose || Self::borrowable(source, transpose) {
                        return self.prepack.dense(index, source);
                    }
                    if self.retains_transpose(index) {
                        return self
                            .prepack
                            .required_transposed_b(source, source.shape[0], source.shape[1])
                            .map(matmul::DenseOperand::funded);
                    }
                    let region = regions[index];
                    let values = if region.bytes() == 0 {
                        &mut []
                    } else {
                        // SAFETY: the bound regions are aligned and disjoint. The
                        // executor owns their complete Host backing through this
                        // call; inputs/output do not alias the scratch allocation.
                        unsafe {
                            std::slice::from_raw_parts_mut(
                                region.ptr().as_ptr::<std::mem::MaybeUninit<f32>>(),
                                region.bytes() / 4,
                            )
                        }
                    };
                    if index == 0 && a_shape.len() > 2 {
                        // Pack each trailing transpose once; one tall GEMM then
                        // shares B's packing and thread dispatch across the batch.
                        let dense = self.prepack.dense(index, source)?;
                        let stride = geometry.m * k;
                        for (src, dst) in dense
                            .chunks_exact(stride)
                            .zip(values.chunks_exact_mut(stride))
                        {
                            super::weight_transpose::transpose_map_uninit(
                                k,
                                geometry.m,
                                dst,
                                |i, j| src[i * geometry.m + j],
                            )?;
                        }
                        // SAFETY: the source and scratch cover exactly batch full
                        // matrices, and transpose_map_uninit initialized each one.
                        let initialized = unsafe {
                            std::slice::from_raw_parts(values.as_ptr().cast::<f32>(), values.len())
                        };
                        return Ok(matmul::DenseOperand::borrowed(initialized));
                    }
                    let initialized = if index == 0 && self.prepack.retains_constant(index) {
                        // Preserve the existing immutable A widening memo; a warm
                        // transpose need not reconvert a constant source each call.
                        let dense = self.prepack.dense(index, source)?;
                        let source_values = dense.as_ref();
                        let columns = source.shape[1];
                        super::weight_transpose::transpose_map_uninit(
                            source.shape[0],
                            columns,
                            values,
                            |i, j| source_values[i * columns + j],
                        )?
                    } else {
                        matmul::transpose_source_uninit(
                            source,
                            source.shape[0],
                            source.shape[1],
                            values,
                        )?
                    };
                    Ok(matmul::DenseOperand::borrowed(initialized))
                };
                let a_rm = prepare(0, trans_a)?;
                let b_rm = prepare(1, self.trans_b)?;

                operation_plan.run_dense(&a_rm, &b_rm, out, geometry, regions[2])?;
            }
            if self.alpha != 1.0 {
                out.iter_mut().for_each(|value| *value *= self.alpha);
            }
        }

        if let Some(bias) = bias.filter(|_| self.beta != 0.0 && output_elements != 0) {
            let c = to_dense_f32_widen("Gemm", bias)?;
            let beta = self.beta;
            if c.len() == 1 {
                let bias = beta * c[0];
                out.iter_mut().for_each(|y| *y += bias);
            } else if c.len() == output_elements {
                out.iter_mut()
                    .zip(c.iter())
                    .for_each(|(y, &c)| *y += beta * c);
            } else if c.len() == n && bias.shape.last() == Some(&n) {
                for row in out.chunks_exact_mut(n) {
                    row.iter_mut()
                        .zip(c.iter())
                        .for_each(|(y, &c)| *y += beta * c);
                }
            } else {
                broadcast_apply(&c, bias.shape, y_shape, |idx, v| out[idx] += beta * v)?;
            }
        }

        write_dense_f32_narrow("Gemm", &mut outputs[0], out)
    }
}

/// Decode (`M == 1`, `transB = 1`) F32 GEMV reading `[N, K]` directly without
/// transposing B, dispatched across the shared `task_runtime` pool (honoring
/// explicit Rayon pools in tests).
fn gemv_f32_nk_fast(
    a: &[f32],
    b: &[f32],
    out: &mut [std::mem::MaybeUninit<f32>],
    k: usize,
    n: usize,
) {
    let compute_chunk = |row_start: usize, dst: &mut [std::mem::MaybeUninit<f32>]| {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON detected; row_start + dst.len() <= n and b.len() == n * k.
            unsafe {
                gemv_f32_nk_neon(a, b, row_start, dst, k);
            }
            return;
        }
        for (offset, slot) in dst.iter_mut().enumerate() {
            let row = &b[(row_start + offset) * k..(row_start + offset + 1) * k];
            let mut sum = 0.0f32;
            for (&av, &bv) in a.iter().zip(row) {
                sum = bv.mul_add(av, sum);
            }
            slot.write(sum);
        }
    };
    #[cfg(not(miri))]
    {
        let work = k.saturating_mul(n);
        if work >= 32 * 1024
            && crate::task_runtime::caller_has_standard_fp_mode()
            && !crate::task_runtime::in_task()
        {
            // Keep interior chunks aligned to 4 rows so `gemv_f32_nk_neon`'s
            // 4-row microkernel covers every full group consistently.
            let aligned = (n / 4) * 4;
            let (out_aligned, out_tail) = out.split_at_mut(aligned);
            if !out_aligned.is_empty() {
                if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
                    use rayon::prelude::*;
                    let stripe = n
                        .div_ceil(rayon::current_num_threads().max(1) * 4)
                        .next_multiple_of(4)
                        .clamp(8, 128);
                    out_aligned
                        .par_chunks_mut(stripe)
                        .enumerate()
                        .for_each(|(tile, dst)| compute_chunk(tile * stripe, dst));
                } else {
                    let min_groups = if n <= 512 { 1 } else { 2 };
                    crate::task_runtime::chunk_runs_mut(
                        out_aligned,
                        4,
                        min_groups,
                        |first_group, dst| compute_chunk(first_group * 4, dst),
                    );
                }
            }
            if !out_tail.is_empty() {
                compute_chunk(aligned, out_tail);
            }
            return;
        }
    }
    #[cfg(miri)]
    let _ = n;
    compute_chunk(0, out);
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
unsafe fn gemv_f32_nk_neon(
    a: &[f32],
    b: &[f32],
    row_start: usize,
    dst: &mut [std::mem::MaybeUninit<f32>],
    k: usize,
) {
    use std::arch::aarch64::*;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let full_rows = dst.len() / 4 * 4;
    unsafe {
        for local in (0..full_rows).step_by(4) {
            let r = row_start + local;
            let p0 = bp.add(r * k);
            let p1 = bp.add((r + 1) * k);
            let p2 = bp.add((r + 2) * k);
            let p3 = bp.add((r + 3) * k);
            let mut s0a = vdupq_n_f32(0.0);
            let mut s0b = vdupq_n_f32(0.0);
            let mut s1a = vdupq_n_f32(0.0);
            let mut s1b = vdupq_n_f32(0.0);
            let mut s2a = vdupq_n_f32(0.0);
            let mut s2b = vdupq_n_f32(0.0);
            let mut s3a = vdupq_n_f32(0.0);
            let mut s3b = vdupq_n_f32(0.0);
            let mut i = 0;
            while i + 8 <= k {
                if i + 64 < k {
                    let pf = i + 64;
                    std::arch::asm!(
                        "prfm pldl1strm, [{p0}]",
                        "prfm pldl1strm, [{p1}]",
                        "prfm pldl1strm, [{p2}]",
                        "prfm pldl1strm, [{p3}]",
                        p0 = in(reg) p0.add(pf),
                        p1 = in(reg) p1.add(pf),
                        p2 = in(reg) p2.add(pf),
                        p3 = in(reg) p3.add(pf),
                        options(nostack, readonly, preserves_flags),
                    );
                }
                let xa = vld1q_f32(ap.add(i));
                let xb = vld1q_f32(ap.add(i + 4));
                s0a = vfmaq_f32(s0a, xa, vld1q_f32(p0.add(i)));
                s0b = vfmaq_f32(s0b, xb, vld1q_f32(p0.add(i + 4)));
                s1a = vfmaq_f32(s1a, xa, vld1q_f32(p1.add(i)));
                s1b = vfmaq_f32(s1b, xb, vld1q_f32(p1.add(i + 4)));
                s2a = vfmaq_f32(s2a, xa, vld1q_f32(p2.add(i)));
                s2b = vfmaq_f32(s2b, xb, vld1q_f32(p2.add(i + 4)));
                s3a = vfmaq_f32(s3a, xa, vld1q_f32(p3.add(i)));
                s3b = vfmaq_f32(s3b, xb, vld1q_f32(p3.add(i + 4)));
                i += 8;
            }
            let mut d0 = vaddvq_f32(vaddq_f32(s0a, s0b));
            let mut d1 = vaddvq_f32(vaddq_f32(s1a, s1b));
            let mut d2 = vaddvq_f32(vaddq_f32(s2a, s2b));
            let mut d3 = vaddvq_f32(vaddq_f32(s3a, s3b));
            while i < k {
                let av = *ap.add(i);
                d0 = (*p0.add(i)).mul_add(av, d0);
                d1 = (*p1.add(i)).mul_add(av, d1);
                d2 = (*p2.add(i)).mul_add(av, d2);
                d3 = (*p3.add(i)).mul_add(av, d3);
                i += 1;
            }
            dst[local].write(d0);
            dst[local + 1].write(d1);
            dst[local + 2].write(d2);
            dst[local + 3].write(d3);
        }
        for (offset, slot) in dst[full_rows..].iter_mut().enumerate() {
            let p = bp.add((row_start + full_rows + offset) * k);
            let mut sa = vdupq_n_f32(0.0);
            let mut sb = vdupq_n_f32(0.0);
            let mut i = 0;
            while i + 8 <= k {
                sa = vfmaq_f32(sa, vld1q_f32(ap.add(i)), vld1q_f32(p.add(i)));
                sb = vfmaq_f32(sb, vld1q_f32(ap.add(i + 4)), vld1q_f32(p.add(i + 4)));
                i += 8;
            }
            let mut sum = vaddvq_f32(vaddq_f32(sa, sb));
            while i < k {
                sum = (*p.add(i)).mul_add(*ap.add(i), sum);
                i += 1;
            }
            slot.write(sum);
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn try_half_gemm(
    a: &TensorView,
    b: &TensorView,
    m: usize,
    k: usize,
    n: usize,
    trans_a: bool,
    trans_b: bool,
) -> Result<Option<Vec<f32>>> {
    try_half_gemm_batched(a, b, m, k, n, trans_a, trans_b, 1)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn try_half_gemm_batched(
    a: &TensorView,
    b: &TensorView,
    m: usize,
    k: usize,
    n: usize,
    trans_a: bool,
    trans_b: bool,
    batch: usize,
) -> Result<Option<Vec<f32>>> {
    let format = match (a.dtype, b.dtype) {
        (DataType::Float16, DataType::Float16) => HalfFormat::F16,
        (DataType::BFloat16, DataType::BFloat16) => HalfFormat::Bf16,
        _ => return Ok(None),
    };
    if !a.is_contiguous() || !b.is_contiguous() {
        return Ok(None);
    }
    let plan = half_gemm::Plan::new(m, k, n)?;
    let mut backing =
        vec![std::mem::MaybeUninit::<f32>::uninit(); plan.allocation_layout().size() / 4];
    let region = WorkspaceView::new(
        onnx_runtime_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
        backing.len() * 4,
    );
    // SAFETY: explicit test-owned fixture storage is exclusive through run.
    let mut bound = unsafe { plan.bind(Some(region)) }?;
    let mut output = vec![0.; batch * m * n];
    run_half_gemm_batched(
        format,
        a,
        b,
        m,
        k,
        n,
        trans_a,
        trans_b,
        batch,
        &mut bound,
        &mut output,
    )?;
    Ok(Some(output))
}

#[allow(clippy::too_many_arguments)]
fn run_half_gemm_batched(
    format: HalfFormat,
    a: &TensorView,
    b: &TensorView,
    m: usize,
    k: usize,
    n: usize,
    trans_a: bool,
    trans_b: bool,
    batch: usize,
    bound: &mut half_gemm::BoundPlan<'_, '_>,
    output: &mut [f32],
) -> Result<()> {
    a.validate()?;
    b.validate()?;
    let elements = batch.checked_mul(m).and_then(|x|x.checked_mul(n)).ok_or_else(||EpError::KernelFailed("Gemm half batched output overflows addressable geometry; reduce batch/rows/columns".into()))?;
    if output.len() != elements {
        return Err(EpError::KernelFailed(format!(
            "Gemm half batched output requires {elements} staged f32 values, received {}; bind the complete result",
            output.len()
        )));
    }
    if output.is_empty() || k == 0 {
        output.fill(0.);
        return Ok(());
    }

    // SAFETY: validated contiguous Float16/BFloat16 views contain `numel`
    // two-byte elements, and both half types are transparent over `u16`.
    let a_bits = unsafe { std::slice::from_raw_parts(a.data_ptr::<u16>(), a.numel()) };
    let b_bits = unsafe { std::slice::from_raw_parts(b.data_ptr::<u16>(), b.numel()) };
    let a_layout = if trans_a {
        MatrixLayout::transposed(m)
    } else {
        MatrixLayout::row_major(k)
    };
    let b_layout = if trans_b {
        MatrixLayout::transposed(k)
    } else {
        MatrixLayout::row_major(n)
    };
    for (a_matrix, y_matrix) in a_bits
        .chunks_exact(m * k)
        .zip(output.chunks_exact_mut(m * n))
    {
        bound.run(format, a_matrix, a_layout, b_bits, b_layout, y_matrix)?;
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Test-only count of `m == 1` f16 decodes served by the GEMV, so a test
    /// can assert *which route* ran rather than only that the numbers are
    /// plausible -- every route here agrees to half-precision rounding, so the
    /// numbers alone cannot tell them apart.
    static HALF_DECODE_GEMV_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn count_half_decode_gemv() {
    #[cfg(test)]
    HALF_DECODE_GEMV_CALLS.with(|c| c.set(c.get() + 1));
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
fn half_decode_gemv_calls() -> u64 {
    HALF_DECODE_GEMV_CALLS.with(std::cell::Cell::get)
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
fn reset_half_decode_gemv_calls() {
    HALF_DECODE_GEMV_CALLS.with(|c| c.set(0));
}

#[cfg(test)]
use crate::kernels::testutil::PreparedTestKernel;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ir::{Attribute, Graph, NodeId, TensorData, WeightRef};

    fn staged_kernel(alpha: f32, beta: f32) -> GemmKernel {
        GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha,
            beta,
            trans_a: false,
            trans_b: false,
            nd: false,
            prepack: MatMulPrepack::default(),
        }
    }
    #[test]
    fn half_routes_reject_device_pointers_and_widen_unaligned_host_origins() {
        let kernel = staged_kernel(1., 0.);
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let make = |values: &[f32]| {
                if dtype == DataType::Float16 {
                    Owned::f16(&[2, 2], values)
                } else {
                    Owned::bf16(&[2, 2], values)
                }
            };
            let a = make(&[1., 2., 3., 4.]);
            let b = make(&[1., 0., 0., 1.]);
            for slot in 0..2 {
                let mut views = [a.view(), b.view()];
                views[slot].device = onnx_runtime_ir::DeviceId::cuda(0);
                views[slot].data =
                    onnx_runtime_ep_api::DevicePtr(4usize as *const std::ffi::c_void);
                let geometry = kernel.geometry(views[0].shape, views[1].shape).unwrap();
                let error = kernel
                    .half_execution(Some(&views), geometry)
                    .err()
                    .unwrap()
                    .to_string();
                assert!(error.contains("host-accessible"), "{error}");
            }
            let mut storage = vec![0u16; 5];
            // SAFETY: eight bytes fit after the odd byte offset in live storage.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    a.bytes.as_ptr(),
                    storage.as_mut_ptr().cast::<u8>().add(1),
                    8,
                );
            }
            let mut unaligned = a.view();
            // SAFETY: the origin points into the live allocation after one byte.
            unaligned.data = onnx_runtime_ep_api::DevicePtr(unsafe {
                storage.as_ptr().cast::<u8>().add(1).cast()
            });
            let views = [unaligned, b.view()];
            let geometry = kernel.geometry(views[0].shape, views[1].shape).unwrap();
            assert!(matches!(
                kernel.half_execution(Some(&views), geometry).unwrap(),
                HalfExecution::Other
            ));
            let mut output = Owned::f32(&[2, 2], &[93.; 4]);
            kernel
                .execute_prepared(&views, &mut [output.view_mut()])
                .unwrap();
            assert_eq!(output.to_f32(), vec![1., 2., 3., 4.]);
        }
    }

    #[test]
    fn complete_result_staging_protects_shifted_a_b_and_bias_aliases() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtrMut};
        let kernel = staged_kernel(0.5, 0.25);
        let expected = [4.5f32, 7.5, 12.5, 15.5];
        let make = || {
            [
                Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]),
                Owned::f32(&[3, 2], &[1., 0., 0., 1., 1., 1.]),
                Owned::f32(&[2, 2], &[10., 20., 30., 40.]),
            ]
        };
        let base = make();
        let inputs = base.iter().map(Owned::view).collect::<Vec<_>>();
        let metadata = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
            .collect::<Vec<_>>();
        let plan = kernel.layout_plan(&metadata, Some(&inputs)).unwrap();
        let bytes = plan.requirement().capacity.minimum() as usize;
        assert!(bytes >= 16);
        let mut storage = vec![0x7fc123457fc123457fc123457fc12345u128; bytes.div_ceil(16)];
        for source in 0..3 {
            for offset in [0usize, 4, 8] {
                let mut f = make();
                let original = std::mem::take(&mut f[source].bytes);
                f[source].bytes = vec![0u8; 8];
                f[source].bytes.extend_from_slice(&original);
                f[source]
                    .bytes
                    .resize((8 + original.len()).max(offset + 16), 0);
                let pointer = f[source].bytes.as_mut_ptr();
                let mut inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
                inputs[source].byte_offset = 8;
                let mut output = TensorMut::new(
                    DevicePtrMut(unsafe { pointer.add(offset) }.cast()),
                    DataType::Float32,
                    &[2, 2],
                    &[2, 1],
                    DeviceId::cpu(),
                );
                let lane = WorkspaceView::new(DevicePtrMut(storage.as_mut_ptr().cast()), bytes);
                kernel
                    .execute_in_context(
                        &inputs,
                        std::slice::from_mut(&mut output),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(lane),
                            None,
                        ),
                    )
                    .unwrap();
                let got = f[source].bytes[offset..offset + 16]
                    .chunks_exact(4)
                    .map(|v| f32::from_ne_bytes(v.try_into().unwrap()))
                    .collect::<Vec<_>>();
                assert_eq!(got, expected, "source={source} offset={offset}");
            }
        }
        let mut inputs = base.iter().map(Owned::view).collect::<Vec<_>>();
        for view in &mut inputs {
            view.data = onnx_runtime_ep_api::DevicePtr(4usize as *const std::ffi::c_void);
        }
        let mut output = Owned::f32(&[2, 2], &[93.; 4]);
        let before = storage.clone();
        for offer in [
            None,
            Some(WorkspaceView::new(
                DevicePtrMut(storage.as_mut_ptr().cast()),
                bytes - 1,
            )),
        ] {
            let message = kernel
                .execute_in_context(
                    &inputs,
                    &mut [output.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(offer, None),
                )
                .unwrap_err()
                .to_string();
            assert!(message.contains("Gemm"), "{message}");
            assert_eq!(output.to_f32(), [93.; 4]);
            assert_eq!(storage, before);
        }
    }
    #[test]
    fn zero_k_result_uses_a_loan_and_preserves_alpha_and_bias_ieee_values() {
        for alpha in [-0., f32::INFINITY, f32::NAN, 2.] {
            for beta in [0., 0.5] {
                let kernel = staged_kernel(alpha, beta);
                let a = Owned::f32(&[2, 0], &[]);
                let b = Owned::f32(&[0, 2], &[]);
                let c = Owned::f32(&[2, 2], &[1., -2., -0., f32::INFINITY]);
                let mut inputs = [a.view(), b.view(), c.view()];
                inputs[0].data = onnx_runtime_ep_api::DevicePtr(4usize as *const std::ffi::c_void);
                inputs[1].data = inputs[0].data;
                if beta == 0. {
                    inputs[2].data = inputs[0].data;
                }
                let metadata = inputs
                    .iter()
                    .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
                    .collect::<Vec<_>>();
                let plan = kernel.layout_plan(&metadata, Some(&inputs)).unwrap();
                assert_eq!(plan.requirement().capacity.minimum(), 16);
                let mut output = Owned::f32(&[2, 2], &[91.; 4]);
                let mut storage = [0u128; 1];
                kernel
                    .execute_in_context(
                        &inputs,
                        &mut [output.view_mut()],
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(WorkspaceView::new(
                                onnx_runtime_ep_api::DevicePtrMut(storage.as_mut_ptr().cast()),
                                16,
                            )),
                            None,
                        ),
                    )
                    .unwrap();
                for (got, c) in output
                    .to_f32()
                    .into_iter()
                    .zip([1., -2., -0., f32::INFINITY])
                {
                    let expected = if beta == 0. {
                        0. * alpha
                    } else {
                        0. * alpha + beta * c
                    };
                    assert!(
                        got.to_bits() == expected.to_bits() || got.is_nan() && expected.is_nan(),
                        "alpha={alpha:?} beta={beta:?} got={got:?} expected={expected:?}"
                    );
                }
            }
        }
    }
    #[test]
    fn preferred_packing_alignment_cannot_reject_a_valid_minimum_result_loan() {
        let output = Layout::array::<f32>(4).unwrap();
        let zero = Layout::new::<[f32; 0]>();
        let plan = GemmWorkspacePlan {
            layout: WorkspaceLayout::new([zero, zero, zero, output]).unwrap(),
            preferred_layout: WorkspaceLayout::new([
                zero,
                zero,
                Layout::from_size_align(64, 64).unwrap(),
                output,
            ])
            .unwrap(),
            half: HalfExecution::Other,
            dense: None,
        };
        let mut storage = [0u128; 16];
        let base = storage.as_mut_ptr().cast::<u8>();
        let shift = (64 - (base as usize) % 64) % 64 + 4;
        let pointer = unsafe { base.add(shift) };
        assert_eq!((pointer as usize) % 64, 4);
        let regions = plan
            .bind(Some(WorkspaceView::new(
                onnx_runtime_ep_api::DevicePtrMut(pointer.cast()),
                plan.preferred_layout.bytes(),
            )))
            .unwrap();
        assert_eq!(regions[2].bytes(), 0);
        assert_eq!(regions[3].bytes(), 16);
    }

    #[test]
    fn gemm_29_vector_trans_a_with_explicitly_absent_bias() {
        let mut node = Node::new(NodeId(0), "Gemm", vec![], vec![]);
        node.version = Some(29);
        node.attributes.insert("transA".into(), Attribute::Int(1));
        let a = Owned::f32(&[3], &[1., 2., 3.]);
        let b = Owned::f32(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
        let mut y = Owned::zeros_f32(&[2]);
        let kernel = GemmFactory::default().create(&node, &[]).unwrap();
        kernel
            .execute_prepared(
                &[a.view(), b.view(), TensorView::absent(DataType::Undefined)],
                &mut [y.view_mut()],
            )
            .unwrap();
        assert_eq!(y.to_f32(), [22., 28.]);
        let mixed_b = Owned::f16(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
        assert!(
            kernel
                .execute(&[a.view(), mixed_b.view()], &mut [y.view_mut()])
                .unwrap_err()
                .to_string()
                .contains("share one dtype")
        );
        node.version = Some(28);
        let old = GemmFactory::default().create(&node, &[]).unwrap();
        assert!(
            old.execute(&[a.view(), b.view()], &mut [y.view_mut()])
                .unwrap_err()
                .to_string()
                .contains("rank 2 before opset 29")
        );
    }

    #[test]
    fn gemm_f32_decode_gemv_fast_path_accepts_uninitialized_output_buffer() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        use std::mem::MaybeUninit;

        let (m, k, n) = (1usize, 37usize, 9usize);
        let a_vals: Vec<f32> = (0..k).map(|i| (i as f32 - 18.0) * 0.125).collect();
        let b_vals: Vec<f32> = (0..n * k)
            .map(|i| ((i * 11 % 29) as f32 - 14.0) * 0.0625)
            .collect();
        let mut uninit = vec![MaybeUninit::<f32>::uninit(); n];
        let a_shape = [m, k];
        let a_strides = [k as i64, 1];
        let b_shape = [n, k];
        let b_strides = [k as i64, 1];
        let o_shape = [m, n];
        let o_strides = [n as i64, 1];
        let av = TensorView::new(
            DevicePtr(a_vals.as_ptr().cast()),
            DataType::Float32,
            &a_shape,
            &a_strides,
            DeviceId::cpu(),
        );
        let bv = TensorView::new(
            DevicePtr(b_vals.as_ptr().cast()),
            DataType::Float32,
            &b_shape,
            &b_strides,
            DeviceId::cpu(),
        );
        let ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &o_shape,
            &o_strides,
            DeviceId::cpu(),
        );
        GemmKernel {
            backend: crate::backend::CpuBackend::Generic,
            alpha: 1.0,
            beta: 1.0,
            trans_a: false,
            trans_b: true,
            nd: false,
            prepack: MatMulPrepack::default(),
        }
        .execute_prepared(&[av, bv], &mut [ov])
        .unwrap();
        let got: Vec<f32> = uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        let want = reference(1.0, 1.0, false, true, &a_vals, &b_vals, None, m, k, n);
        for (&g, &w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-4, "got {g}, want {w}");
        }
    }

    #[test]
    fn gemm_decode_trans_b_fast_gemv_matches_scalar_reference() {
        for (n, k, alpha, beta) in [(13, 37, 1.0_f32, 0.0_f32), (257, 515, 0.75_f32, 0.5_f32)] {
            let mut node = Node::new(NodeId(0), "Gemm", vec![], vec![]);
            node.attributes.insert("transB".into(), Attribute::Int(1));
            node.attributes
                .insert("alpha".into(), Attribute::Float(alpha));
            node.attributes
                .insert("beta".into(), Attribute::Float(beta));
            let kernel = GemmFactory::default().create(&node, &[]).unwrap();

            let a_vals: Vec<f32> = (0..k)
                .map(|i| ((i * 13 % 31) as f32 - 15.0) * 0.0625)
                .collect();
            let b_vals: Vec<f32> = (0..n * k)
                .map(|i| ((i * 7 % 29) as f32 - 14.0) * 0.03125)
                .collect();
            let c_vals: Vec<f32> = (0..n).map(|i| (i as f32) * 0.05 - 0.5).collect();
            let a = Owned::f32(&[1, k], &a_vals);
            let b = Owned::f32(&[n, k], &b_vals);
            let c = Owned::f32(&[n], &c_vals);
            let mut y = Owned::zeros_f32(&[1, n]);

            if beta == 0.0 {
                kernel
                    .execute_prepared(&[a.view(), b.view()], &mut [y.view_mut()])
                    .unwrap();
            } else {
                kernel
                    .execute_prepared(&[a.view(), b.view(), c.view()], &mut [y.view_mut()])
                    .unwrap();
            }

            let got = y.to_f32();
            for col in 0..n {
                let mut sum = 0.0f32;
                for i in 0..k {
                    sum += a_vals[i] * b_vals[col * k + i];
                }
                let expected = alpha * sum + if beta == 0.0 { 0.0 } else { beta * c_vals[col] };
                assert!(
                    (got[col] - expected).abs() < 1e-4,
                    "n={n} k={k} col={col}: got={} expected={expected}",
                    got[col]
                );
            }
        }
    }

    #[test]
    fn gemm_29_transposes_each_matrix_for_f32_and_half() {
        let mut node = Node::new(NodeId(0), "Gemm", vec![], vec![]);
        node.version = Some(29);
        for attr in ["transA", "transB"] {
            node.attributes.insert(attr.into(), Attribute::Int(1));
        }
        node.attributes
            .insert("alpha".into(), Attribute::Float(0.25));
        node.attributes.insert("beta".into(), Attribute::Float(0.5));
        let kernel = GemmFactory::default().create(&node, &[]).unwrap();
        for (dtype, tensor, read) in [
            (
                DataType::Float32,
                Owned::f32 as fn(&[usize], &[f32]) -> Owned,
                Owned::to_f32 as fn(&Owned) -> Vec<f32>,
            ),
            (DataType::Float16, Owned::f16, Owned::to_f16_as_f32),
            (DataType::BFloat16, Owned::bf16, Owned::to_bf16_as_f32),
        ] {
            let a = tensor(
                &[2, 1, 3, 2],
                &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
            );
            let b = tensor(&[2, 3], &[1., 0., 1., 0., 1., 0.]);
            let c = tensor(&[2, 1, 1, 2], &[10., 20., 30., 40.]);
            let mut y = Owned::zeros(dtype, &[2, 1, 2, 2]);
            kernel
                .execute_prepared(&[a.view(), b.view(), c.view()], &mut [y.view_mut()])
                .unwrap();
            assert_eq!(
                read(&y),
                [6.5, 10.75, 7., 11., 19.5, 22.25, 20., 22.5],
                "{dtype:?}"
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        alpha: f32,
        beta: f32,
        ta: bool,
        tb: bool,
        a: &Owned,
        b: &Owned,
        c: Option<&Owned>,
        out: &mut Owned,
    ) {
        let k = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha,
            beta,
            trans_a: ta,
            trans_b: tb,
            nd: false,
            prepack: MatMulPrepack::default(),
        };
        let mut ins = vec![a.view(), b.view()];
        if let Some(c) = c {
            ins.push(c.view());
        }
        // Ordinary numerical/performance fixtures exercise the selected backend
        // with its preferred capacity. Explicit budget tests keep minimum offers.
        let metadata: Vec<_> = ins
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
            .collect();
        let mut outputs = [out.view_mut()];
        let req = k
            .workspace_requirement_for_execution(&ins, &outputs, &metadata, &[], None)
            .unwrap()
            .require_ready()
            .unwrap();
        let bytes = req.capacity.preferred() as usize;
        let mut backing = vec![0u128; bytes.div_ceil(16)];
        let workspace = (bytes != 0).then(|| {
            WorkspaceView::new(
                onnx_runtime_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
                bytes,
            )
        });
        k.execute_in_context(
            &ins,
            &mut outputs,
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(workspace, None),
        )
        .unwrap();
    }

    #[test]
    fn governed_layout_workspace_reuses_backing_with_zero_warm_issuer_calls() {
        use crate::kernels::testutil::RecordingGovernor;
        use onnx_runtime_ep_api::ExecutionProvider;
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{
            HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
        };
        use std::sync::Arc;
        let books = Arc::new(RecordingGovernor::new_host(104));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = crate::CpuMemoryResources::new(
            books.weight_memory(HolderId::new(13)),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let provider =
            crate::CpuExecutionProvider::initialized_with_resources(resources.clone()).unwrap();
        let kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.,
            beta: 1.,
            trans_a: true,
            trans_b: true,
            nd: false,
            prepack: MatMulPrepack::new(resources),
        };
        let a = Owned::f32(&[3, 2], &[1.; 6]);
        let b = Owned::f32(&[4, 3], &[1.; 12]);
        let mut out = Owned::zeros_f32(&[2, 4]);
        let metadata = [
            TensorMetadata::new(a.dtype, &a.shape, true),
            TensorMetadata::new(b.dtype, &b.shape, true),
        ];
        let request = kernel
            .workspace_requirement_for_execution(&[a.view(), b.view()], &[], &metadata, &[], None)
            .unwrap()
            .require_ready()
            .unwrap();
        let first = provider
            .allocate_workspace(
                onnx_runtime_ep_api::CapacityRange::exact(
                    (request.capacity.minimum() as usize) as u64,
                ),
                request.alignment,
                request.role(),
            )
            .unwrap();
        let identity = first.managed_owner().unwrap().identity();
        provider.deallocate_workspace(first).unwrap();
        let before_control = (books.claims(), books.releases());
        let zero = books
            .reserve(Tier::Host, 0, request.role(), HolderId::new(99))
            .unwrap();
        assert_eq!(
            books.claims(),
            before_control.0 + 1,
            "zero-byte claim positive control"
        );
        drop(zero);
        books.probe_zero_release();
        assert_eq!(
            books.releases(),
            before_control.1 + 1,
            "zero-byte refund positive control"
        );
        let calls = (books.claims(), books.releases());
        for _ in 0..4096 {
            let mut allocation = provider
                .allocate_workspace(
                    onnx_runtime_ep_api::CapacityRange::exact(
                        (request.capacity.minimum() as usize) as u64,
                    ),
                    request.alignment,
                    request.role(),
                )
                .unwrap();
            assert_eq!(allocation.managed_owner().unwrap().identity(), identity);
            let workspace = WorkspaceView::new(
                onnx_runtime_ep_api::DevicePtrMut(allocation.as_mut_ptr()),
                allocation.len(),
            );
            kernel
                .execute_in_context(
                    &[a.view(), b.view()],
                    &mut [out.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                        Some(workspace),
                        None,
                    ),
                )
                .unwrap();
            provider.deallocate_workspace(allocation).unwrap();
        }
        assert_eq!(out.to_f32(), [3.; 8]);
        assert_eq!(
            (books.claims(), books.releases()),
            calls,
            "observe even zero-byte issuer callbacks"
        );
        assert_eq!(books.used(Tier::Host), 104);
        assert_eq!(manager.process_used(Tier::Host), 104);
        pool.trim_idle(104).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn constant_transposed_a_preserves_its_widening_memo() {
        use crate::kernels::testutil::RecordingGovernor;
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{HolderId, MemoryGovernor};
        let books = RecordingGovernor::new(24);
        let resources = crate::CpuMemoryResources::new(
            books.weight_memory(HolderId::new(13)),
            Default::default(),
        )
        .unwrap();
        let mut kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.,
            beta: 1.,
            trans_a: true,
            trans_b: false,
            nd: false,
            prepack: MatMulPrepack::new(resources),
        };
        kernel.set_constant_inputs(&[true, false]);
        let a = Owned::bf16(&[3, 2], &[0.25; 6]);
        let b = Owned::f32(&[3, 2], &[0.5; 6]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            books.used(Tier::Host),
            24,
            "retain the existing immutable A conversion"
        );
        let calls = (books.claims(), books.releases());
        for _ in 0..64 {
            kernel
                .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
                .unwrap();
            assert_eq!(out.to_f32(), [0.375; 4]);
        }
        assert_eq!((books.claims(), books.releases()), calls);
        drop(kernel);
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn dynamic_layouts_use_disjoint_workspace_and_refill_each_call() {
        // Stored A[3,2] and B[4,3]; both must transpose into disjoint regions.
        let kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.,
            beta: 1.,
            trans_a: true,
            trans_b: true,
            nd: false,
            prepack: MatMulPrepack::default(),
        };
        let mut a = Owned::bf16(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
        let b = Owned::f32(&[4, 3], &[1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1.]);
        let mut out = Owned::zeros_f32(&[2, 4]);
        let metadata = [
            TensorMetadata::new(a.dtype, &a.shape, true),
            TensorMetadata::new(b.dtype, &b.shape, true),
        ];
        let bound = kernel
            .workspace_requirement(&metadata, &[])
            .unwrap()
            .require_ready()
            .unwrap();
        assert_eq!(bound.capacity.minimum(), (6 + 12 + 8) * 4);
        let mut backing = vec![0f32; 26];
        let workspace = WorkspaceView::new(
            onnx_runtime_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
            104,
        );
        for scale in [1., 2.] {
            a = Owned::bf16(
                &[3, 2],
                &(1..=6).map(|v| v as f32 * scale).collect::<Vec<_>>(),
            );
            kernel
                .execute_in_context(
                    &[a.view(), b.view()],
                    &mut [out.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                        Some(workspace),
                        None,
                    ),
                )
                .unwrap();
            assert_eq!(
                out.to_f32(),
                [1., 3., 5., 9., 2., 4., 6., 12.].map(|v| v * scale)
            );
        }
        assert_eq!(
            kernel.prepack.f32_transpose_stats(),
            (0, 0),
            "dynamic layouts create no weight cache"
        );
    }

    #[test]
    fn live_workspace_tracks_half_panels_or_strided_transpose() {
        let kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.,
            beta: 1.,
            trans_a: true,
            trans_b: false,
            nd: false,
            prepack: MatMulPrepack::default(),
        };
        for bf16 in [false, true] {
            let make = |shape: &[usize], values: &[f32]| {
                if bf16 {
                    Owned::bf16(shape, values)
                } else {
                    Owned::f16(shape, values)
                }
            };
            let mut a = make(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
            let b = make(&[3, 2], &[1., 0., 0., 1., 1., 1.]);
            let metadata = [
                TensorMetadata::new(a.dtype, &a.shape, true),
                TensorMetadata::new(b.dtype, &b.shape, true),
            ];
            assert!(matches!(
                kernel.workspace_requirement(&metadata, &[]).unwrap(),
                onnx_runtime_ep_api::WorkspacePreparation::Deferred
            ));
            assert_eq!(
                kernel
                    .workspace_requirement_for_execution(
                        &[a.view(), b.view()],
                        &[],
                        &metadata,
                        &[],
                        None
                    )
                    .unwrap()
                    .require_ready()
                    .unwrap()
                    .capacity
                    .minimum(),
                64
            );
            a.strides = vec![1, 3];
            let metadata = [
                TensorMetadata::new(a.dtype, &a.shape, true),
                TensorMetadata::new(b.dtype, &b.shape, true),
            ];
            assert_eq!(
                kernel
                    .workspace_requirement_for_execution(
                        &[a.view(), b.view()],
                        &[],
                        &metadata,
                        &[],
                        None
                    )
                    .unwrap()
                    .require_ready()
                    .unwrap(),
                WorkspaceRequirement {
                    capacity: {
                        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                        let preferred = if crate::backend::CpuBackend::from_env().unwrap()
                            == crate::backend::CpuBackend::SimdX86
                        {
                            16496
                        } else {
                            40
                        };
                        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                        let preferred = 40;
                        onnx_runtime_ep_api::CapacityRange::new(40, preferred).unwrap()
                    },
                    alignment: 4,
                    ..WorkspaceRequirement::NONE
                }
            );
            let mut out = Owned::zeros_f32(&[2, 2]);
            kernel
                .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
                .unwrap();
            assert_eq!(out.to_f32(), [4., 5., 10., 11.]);
        }
    }

    #[test]
    fn missing_or_short_workspace_fails_before_output_writes() {
        let kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.,
            beta: 1.,
            trans_a: true,
            trans_b: true,
            nd: false,
            prepack: MatMulPrepack::default(),
        };
        let a = Owned::f32(&[3, 2], &[1.; 6]);
        let b = Owned::f32(&[4, 3], &[1.; 12]);
        let mut out = Owned::f32(&[2, 4], &[73.; 8]);
        let error = kernel
            .execute(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("104 bytes") && error.contains("prepare and pass"),
            "{error}"
        );
        let mut short = [0f32; 25];
        let view = WorkspaceView::new(
            onnx_runtime_ep_api::DevicePtrMut(short.as_mut_ptr().cast()),
            100,
        );
        assert!(
            kernel
                .execute_in_context(
                    &[a.view(), b.view()],
                    &mut [out.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(view), None)
                )
                .is_err()
        );
        assert_eq!(out.to_f32(), [73.; 8]);
    }

    #[test]
    fn strided_unit_axis_transpose_still_materializes_original_view() {
        let kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.,
            beta: 1.,
            trans_a: true,
            trans_b: false,
            nd: false,
            prepack: MatMulPrepack::default(),
        };
        let mut a = Owned::f32(&[3, 1], &[1., 99., 2., 99., 3.]);
        let b = Owned::f32(&[3, 2], &[1., 0., 0., 1., 1., 1.]);
        let metadata = [
            TensorMetadata::new(a.dtype, &a.shape, true),
            TensorMetadata::new(b.dtype, &b.shape, true),
        ];
        let bound = kernel
            .workspace_requirement(&metadata, &[])
            .unwrap()
            .require_ready()
            .unwrap();
        assert!(bound.capacity.minimum() >= 20);
        let mut out = Owned::zeros_f32(&[1, 2]);
        for (stride, offset, expected) in [(2, 0, [4., 5.]), (-2, 16, [4., 3.])] {
            a.strides = vec![stride, 1];
            let view = a.view().with_byte_offset(offset);
            let requirement = kernel
                .workspace_requirement_for_execution(&[view, b.view()], &[], &metadata, &[], None)
                .unwrap()
                .require_ready()
                .unwrap();
            assert_eq!(requirement.capacity.minimum(), 20);
            assert!(requirement.capacity.minimum() <= bound.capacity.minimum());
            kernel
                .execute_prepared(
                    &[a.view().with_byte_offset(offset), b.view()],
                    &mut [out.view_mut()],
                )
                .unwrap();
            assert_eq!(out.to_f32(), expected);
        }
    }

    #[test]
    fn zero_contraction_does_not_bypass_output_extent_check() {
        let kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.,
            beta: 1.,
            trans_a: false,
            trans_b: false,
            nd: false,
            prepack: MatMulPrepack::default(),
        };
        let a = Owned::f32(&[usize::MAX, 0], &[]);
        let b = Owned::f32(&[0, 2], &[]);
        let mut out = Owned::f32(&[1], &[73.]);
        let error = kernel
            .execute(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("output") && error.contains("reduce the output dimensions"),
            "{error}"
        );
        assert_eq!(out.to_f32(), [73.]);
    }

    #[test]
    fn contiguous_unit_axis_transpose_borrows_operands_with_result_only_workspace() {
        let kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.,
            beta: 1.,
            trans_a: true,
            trans_b: false,
            nd: false,
            prepack: MatMulPrepack::default(),
        };
        let a = Owned::f32(&[3, 1], &[1., 2., 3.]);
        let b = Owned::f32(&[3, 2], &[1., 0., 0., 1., 1., 1.]);
        let mut out = Owned::zeros_f32(&[1, 2]);
        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), [4., 5.]);
    }

    #[test]
    fn plain_gemm_no_transpose_no_c() {
        // A[2,3] @ B[3,2] = [[58,64],[139,154]]
        let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let b = Owned::f32(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        gemm(1.0, 1.0, false, false, &a, &b, None, &mut out);
        assert_eq!(out.to_f32(), vec![58., 64., 139., 154.]);
    }

    #[test]
    fn gemm_with_bias_and_alpha_beta() {
        // alpha=2, beta=3, C broadcast row [10,20].
        let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let b = Owned::f32(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
        let c = Owned::f32(&[2], &[10., 20.]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        gemm(2.0, 3.0, false, false, &a, &b, Some(&c), &mut out);
        // 2*[[58,64],[139,154]] + 3*[[10,20],[10,20]]
        // = [[116+30, 128+60],[278+30, 308+60]] = [[146,188],[308,368]]
        assert_eq!(out.to_f32(), vec![146., 188., 308., 368.]);
    }

    #[test]
    fn gemm_trans_a() {
        // A stored [3,2] = A_logical^T, so transA gives A_logical [2,3].
        // A_logical = [[1,2,3],[4,5,6]] means stored [K,M]=[3,2] = [[1,4],[2,5],[3,6]]
        let a = Owned::f32(&[3, 2], &[1., 4., 2., 5., 3., 6.]);
        let b = Owned::f32(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        gemm(1.0, 1.0, true, false, &a, &b, None, &mut out);
        assert_eq!(out.to_f32(), vec![58., 64., 139., 154.]);
    }

    #[test]
    fn gemm_trans_b() {
        // B stored [2,3] = B_logical^T; transB gives B_logical [3,2].
        // B_logical = [[7,8],[9,10],[11,12]] -> stored [N,K]=[2,3]=[[7,9,11],[8,10,12]]
        let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let b = Owned::f32(&[2, 3], &[7., 9., 11., 8., 10., 12.]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        gemm(1.0, 1.0, false, true, &a, &b, None, &mut out);
        assert_eq!(out.to_f32(), vec![58., 64., 139., 154.]);
    }

    #[test]
    fn gemm_trans_a_and_b() {
        let a = Owned::f32(&[3, 2], &[1., 4., 2., 5., 3., 6.]); // A^T
        let b = Owned::f32(&[2, 3], &[7., 9., 11., 8., 10., 12.]); // B^T
        let mut out = Owned::zeros_f32(&[2, 2]);
        gemm(1.0, 1.0, true, true, &a, &b, None, &mut out);
        assert_eq!(out.to_f32(), vec![58., 64., 139., 154.]);
    }

    #[test]
    fn gemm_scalar_bias_broadcast() {
        let a = Owned::f32(&[1, 2], &[1., 1.]);
        let b = Owned::f32(&[2, 1], &[2., 3.]);
        let c = Owned::f32(&[], &[100.]); // scalar broadcast
        let mut out = Owned::zeros_f32(&[1, 1]);
        gemm(1.0, 1.0, false, false, &a, &b, Some(&c), &mut out);
        // 1*2 + 1*3 = 5, + 100 = 105
        assert_eq!(out.to_f32(), vec![105.]);
    }

    #[test]
    fn gemm_f16_with_bias() {
        use onnx_runtime_ir::DataType;
        let a = Owned::f16(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let b = Owned::f16(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
        let c = Owned::f16(&[2], &[10., 20.]);
        let mut out = Owned::zeros(DataType::Float16, &[2, 2]);
        GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.0,
            beta: 1.0,
            trans_a: false,
            trans_b: false,
            nd: false,
            prepack: MatMulPrepack::default(),
        }
        .execute_prepared(&[a.view(), b.view(), c.view()], &mut [out.view_mut()])
        .unwrap();
        // [[58,64],[139,154]] + [[10,20],[10,20]]
        assert_eq!(out.to_f16_as_f32(), vec![68., 84., 149., 174.]);
    }

    /// Builds a `Gemm` whose B is a constant weight, runs it, and returns the
    /// output together with whether the packed f16 route served the call.
    fn run_half_gemm(
        m: usize,
        k: usize,
        n: usize,
        a_data: &[f32],
        b_data: &[f32],
        trans_b: bool,
    ) -> Vec<f32> {
        let a = Owned::f16(&[m, k], a_data);
        let b = if trans_b {
            Owned::f16(&[n, k], b_data)
        } else {
            Owned::f16(&[k, n], b_data)
        };
        let mut out = Owned::zeros_f32(&[m, n]);
        let mut kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.0,
            beta: 1.0,
            trans_a: false,
            trans_b,
            nd: false,
            prepack: MatMulPrepack::default(),
        };
        kernel.set_constant_inputs(&[false, true]);
        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();
        out.to_f32()
    }

    /// An f16 `Gemm` decode with `transB = 1` -- the layout every `nn.Linear`
    /// export produces -- takes the `[N, K]` GEMV and agrees with the same
    /// logical matrix stored untransposed.
    ///
    /// Before this route existed, `trans_b` disqualified the f16 fast path
    /// outright and the call fell into the portable blocked half GEMM. That is
    /// not a small difference: at K=N=3584 it measured 32-36 ms against ORT's
    /// 0.24-1.5 ms, and it did not improve with thread count at all.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn half_decode_gemm_takes_the_nk_gemv_when_b_is_transposed() {
        let (m, k, n) = (1usize, 67usize, 41usize);
        let a: Vec<f32> = (0..m * k).map(|i| (i % 13) as f32 * 0.125 - 0.5).collect();
        let kn: Vec<f32> = (0..k * n).map(|i| (i % 17) as f32 * 0.0625 - 0.5).collect();
        let mut nk = vec![0.0f32; n * k];
        for p in 0..k {
            for j in 0..n {
                nk[j * k + p] = kn[p * n + j];
            }
        }

        let before = super::half_gemv::NK_GEMV_CALLS.with(|calls| calls.get());
        let transposed = run_half_gemm(m, k, n, &a, &nk, true);
        let took_the_gemv = super::half_gemv::NK_GEMV_CALLS.with(|calls| calls.get()) == before + 1;
        assert!(
            took_the_gemv || !super::half_gemv::simd_available(HalfFormat::F16),
            "an f16 transB decode must reach the [N, K] GEMV on an f16c host"
        );

        let straight = run_half_gemm(m, k, n, &a, &kn, false);
        for (lhs, rhs) in transposed.iter().zip(&straight) {
            assert!(
                (lhs - rhs).abs() <= 1e-3 * (1.0 + lhs.abs()),
                "transB={lhs} vs transB=0 {rhs}"
            );
        }
    }

    /// Prefill is untouched: `transB = 1` at `M > 1` still declines the f16
    /// fast path, because everything past the GEMV reads B as `[K, N]`.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn half_prefill_gemm_does_not_take_the_nk_gemv() {
        let (m, k, n) = (4usize, 67usize, 41usize);
        let a: Vec<f32> = (0..m * k).map(|i| (i % 13) as f32 * 0.125 - 0.5).collect();
        let nk: Vec<f32> = (0..n * k).map(|i| (i % 17) as f32 * 0.0625 - 0.5).collect();

        let before = super::half_gemv::NK_GEMV_CALLS.with(|calls| calls.get());
        let out = run_half_gemm(m, k, n, &a, &nk, true);
        assert_eq!(
            super::half_gemv::NK_GEMV_CALLS.with(|calls| calls.get()),
            before,
            "the GEMV is a decode kernel and must not claim an M > 1 call"
        );

        let mut want = vec![0.0f32; m * n];
        for row in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += half::f16::from_f32(a[row * k + p]).to_f32()
                        * half::f16::from_f32(nk[j * k + p]).to_f32();
                }
                want[row * n + j] = acc;
            }
        }
        for (got, expected) in out.iter().zip(&want) {
            assert!(
                (got - expected).abs() <= 1e-2 * (1.0 + expected.abs()),
                "{got} vs {expected}"
            );
        }
    }

    fn reference_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for p in 0..k {
                for j in 0..n {
                    c[i * n + j] += a[i * k + p] * b[p * n + j];
                }
            }
        }
        c
    }

    /// `M = 1` takes the in-place f16 GEMV instead: it reads B as 16-bit rather
    /// than widening `K*N` floats for a single row, and must not build a pack.
    #[test]
    fn gemm_f16_decode_takes_the_gemv_not_the_pack() {
        let (k, n) = (37usize, 5usize);
        let a: Vec<f32> = (0..k)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) / 16.0)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i * 13 % 31) as f32 - 15.0) / 16.0)
            .collect();
        let out = run_half_gemm(1, k, n, &a, &b, false);
        for (actual, want) in out.iter().zip(reference_matmul(&a, &b, 1, k, n).iter()) {
            assert!(
                (actual - want).abs() <= 1e-3,
                "f16 Gemm decode disagreed: got {actual}, want {want}"
            );
        }
    }

    /// A transposed B at **`M > 1`** keeps the blocked half GEMM: the decode
    /// GEMV declines anything but a single row, and everything past it reads B
    /// as `[K, N]`, so a transpose would have to be materialised first.
    ///
    /// At `M == 1` this is no longer true -- see
    /// `half_decode_gemm_takes_the_nk_gemv_when_b_is_transposed`, which is why
    /// this test pins `m = 4`.
    #[test]
    fn gemm_f16_transposed_b_keeps_the_blocked_path() {
        let (m, k, n) = (4usize, 6usize, 3usize);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 9) as f32 - 4.0) / 8.0).collect();
        // B^T is [n, k]; build the [k, n] logical view for the reference.
        let bt: Vec<f32> = (0..n * k).map(|i| ((i % 7) as f32 - 3.0) / 8.0).collect();
        let mut b = vec![0.0f32; k * n];
        for row in 0..n {
            for col in 0..k {
                b[col * n + row] = bt[row * k + col];
            }
        }
        let out = run_half_gemm(m, k, n, &a, &bt, true);
        for (actual, want) in out.iter().zip(reference_matmul(&a, &b, m, k, n).iter()) {
            assert!(
                (actual - want).abs() <= 1e-3,
                "transposed f16 Gemm disagreed: got {actual}, want {want}"
            );
        }
    }

    #[test]
    fn gemm_bf16_plain() {
        let a = Owned::bf16(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let b = Owned::bf16(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
        let mut out = Owned::zeros(DataType::BFloat16, &[2, 2]);
        GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.0,
            beta: 1.0,
            trans_a: false,
            trans_b: false,
            nd: false,
            prepack: MatMulPrepack::default(),
        }
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_bf16_as_f32(), vec![58., 64., 139., 154.]);
    }

    #[test]
    fn gemm_half_dispatch_supports_transpose_bias_and_determinism() {
        let (m, k, n) = (5usize, 7usize, 3usize);
        let logical_a: Vec<f32> = (0..m * k)
            .map(|index| ((index as f32 * 0.17).sin()) * 0.5)
            .collect();
        let logical_b: Vec<f32> = (0..k * n)
            .map(|index| ((index as f32 * 0.11 + 0.3).cos()) * 0.5)
            .collect();
        let mut stored_a = vec![0.0; k * m];
        let mut stored_b = vec![0.0; n * k];
        for row in 0..m {
            for depth in 0..k {
                stored_a[depth * m + row] = logical_a[row * k + depth];
            }
        }
        for depth in 0..k {
            for column in 0..n {
                stored_b[column * k + depth] = logical_b[depth * n + column];
            }
        }
        let bias_values = [0.25f32, -0.5, 0.75];
        let kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 0.75,
            beta: -0.5,
            trans_a: true,
            trans_b: true,
            nd: false,
            prepack: MatMulPrepack::default(),
        };

        for dtype in [DataType::Float16, DataType::BFloat16] {
            let round = |value: f32| match dtype {
                DataType::Float16 => half::f16::from_f32(value).to_f32(),
                DataType::BFloat16 => half::bf16::from_f32(value).to_f32(),
                _ => unreachable!(),
            };
            let a = match dtype {
                DataType::Float16 => Owned::f16(&[k, m], &stored_a),
                DataType::BFloat16 => Owned::bf16(&[k, m], &stored_a),
                _ => unreachable!(),
            };
            let b = match dtype {
                DataType::Float16 => Owned::f16(&[n, k], &stored_b),
                DataType::BFloat16 => Owned::bf16(&[n, k], &stored_b),
                _ => unreachable!(),
            };
            let bias = match dtype {
                DataType::Float16 => Owned::f16(&[n], &bias_values),
                DataType::BFloat16 => Owned::bf16(&[n], &bias_values),
                _ => unreachable!(),
            };
            assert!(
                try_half_gemm(&a.view(), &b.view(), m, k, n, true, true)
                    .unwrap()
                    .is_some(),
                "{dtype:?} should select the dedicated half GEMM"
            );

            let logical_a: Vec<f32> = logical_a.iter().copied().map(round).collect();
            let logical_b: Vec<f32> = logical_b.iter().copied().map(round).collect();
            let bias_wide: Vec<f32> = bias_values.iter().copied().map(round).collect();
            let mut expected = vec![0.0; m * n];
            for row in 0..m {
                for column in 0..n {
                    for depth in 0..k {
                        expected[row * n + column] +=
                            logical_a[row * k + depth] * logical_b[depth * n + column];
                    }
                    expected[row * n + column] =
                        round(0.75 * expected[row * n + column] - 0.5 * bias_wide[column]);
                }
            }

            let mut first = Owned::zeros(dtype, &[m, n]);
            let mut second = Owned::zeros(dtype, &[m, n]);
            kernel
                .execute_prepared(&[a.view(), b.view(), bias.view()], &mut [first.view_mut()])
                .unwrap();
            kernel
                .execute_prepared(&[a.view(), b.view(), bias.view()], &mut [second.view_mut()])
                .unwrap();
            let first = match dtype {
                DataType::Float16 => first.to_f16_as_f32(),
                DataType::BFloat16 => first.to_bf16_as_f32(),
                _ => unreachable!(),
            };
            let second = match dtype {
                DataType::Float16 => second.to_f16_as_f32(),
                DataType::BFloat16 => second.to_bf16_as_f32(),
                _ => unreachable!(),
            };
            assert_eq!(first, second, "{dtype:?} Gemm was not deterministic");
            let tolerance = match dtype {
                DataType::Float16 => 2e-3,
                DataType::BFloat16 => 2e-2,
                _ => unreachable!(),
            };
            let max_error = first
                .iter()
                .zip(expected)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_error <= tolerance,
                "{dtype:?} transposed Gemm max error {max_error} exceeds {tolerance}"
            );
        }
    }

    /// Reference `Y = alpha * A' * B' + beta * C`, written the obvious way. The
    /// production path now reshapes both operands and calls the shared GEMM
    /// backend, so this is what proves the reshaping is right for every
    /// transpose combination.
    #[allow(clippy::too_many_arguments)]
    fn reference(
        alpha: f32,
        beta: f32,
        ta: bool,
        tb: bool,
        a: &[f32],
        b: &[f32],
        bias: Option<&[f32]>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    let av = if ta { a[p * m + i] } else { a[i * k + p] };
                    let bv = if tb { b[j * k + p] } else { b[p * n + j] };
                    acc += av * bv;
                }
                out[i * n + j] = alpha * acc;
                if let Some(bias) = bias {
                    out[i * n + j] += beta * bias[j];
                }
            }
        }
        out
    }

    fn pseudo(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (i as f32 * 0.7 + seed).sin() * 1.5)
            .collect()
    }

    /// The reshape-and-dispatch rewrite has to hold for every `transA`/`transB`
    /// combination, for `alpha != 1` (which used to be folded into `A` and is
    /// now applied to the product), for a broadcast bias, and for shapes that
    /// are not multiples of any register tile -- `K = 67` and `N = 33` land in
    /// the microkernel's edge handling, which is exactly where a layout mistake
    /// hides.
    #[test]
    fn gemm_matches_reference_across_transposes_and_odd_shapes() {
        for &(m, k, n) in &[
            (1usize, 67usize, 33usize),
            (5, 64, 32),
            (3, 1, 7),
            (17, 129, 65),
        ] {
            for &ta in &[false, true] {
                for &tb in &[false, true] {
                    for &alpha in &[1.0f32, 0.5] {
                        let a_values = pseudo(m * k, 0.1);
                        let b_values = pseudo(k * n, 0.3);
                        let bias = pseudo(n, 0.9);
                        let a_shape = if ta { [k, m] } else { [m, k] };
                        let b_shape = if tb { [n, k] } else { [k, n] };
                        let a = Owned::f32(&a_shape, &a_values);
                        let b = Owned::f32(&b_shape, &b_values);
                        let c = Owned::f32(&[n], &bias);
                        let mut out = Owned::zeros_f32(&[m, n]);
                        gemm(alpha, 1.0, ta, tb, &a, &b, Some(&c), &mut out);

                        let expected = reference(
                            alpha,
                            1.0,
                            ta,
                            tb,
                            &a_values,
                            &b_values,
                            Some(&bias),
                            m,
                            k,
                            n,
                        );
                        let got = out.to_f32();
                        let max_error = got
                            .iter()
                            .zip(&expected)
                            .map(|(actual, want)| (actual - want).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_error <= 1e-4,
                            "m={m} k={k} n={n} transA={ta} transB={tb} alpha={alpha}: \
                             max error {max_error} against the reference"
                        );
                    }
                }
            }
        }
    }

    /// Repeated execution of one kernel must keep returning the same answer.
    ///
    /// A constant `B` with `transB = 1` is transposed once and memoized in the
    /// process-global weight-transpose cache, keyed by source address and shape.
    /// A stale or mis-keyed entry would show up here as a second call that
    /// disagrees with the first -- the failure mode #845 was filed for.
    #[test]
    fn gemm_constant_transposed_weight_is_stable_across_calls() {
        let (m, k, n) = (2usize, 48usize, 24usize);
        let a_values = pseudo(m * k, 0.2);
        let b_values = pseudo(n * k, 0.6);
        let a = Owned::f32(&[m, k], &a_values);
        let b = Owned::f32(&[n, k], &b_values);

        let mut kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.0,
            beta: 1.0,
            trans_a: false,
            trans_b: true,
            nd: false,
            prepack: MatMulPrepack::default(),
        };
        kernel.set_constant_inputs(&[false, true]);

        let expected = reference(1.0, 1.0, false, true, &a_values, &b_values, None, m, k, n);
        for round in 0..3 {
            let mut out = Owned::zeros_f32(&[m, n]);
            kernel
                .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
                .unwrap();
            let got = out.to_f32();
            let max_error = got
                .iter()
                .zip(&expected)
                .map(|(actual, want)| (actual - want).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_error <= 1e-4,
                "round {round}: cached transposed weight gave max error {max_error}"
            );
        }
    }

    /// Structural proof that `Gemm` delegates to the shared backend, with no
    /// timing involved.
    ///
    /// With `alpha = 1`, no bias and no transposes, `Gemm` is exactly
    /// `matmul::gemm` plus buffer plumbing, so its output must be **bit**
    /// identical to calling that backend directly. A scalar re-implementation
    /// would have to reproduce the blocked, register-tiled, rayon-partitioned
    /// summation order of `gemm_generic`/`x86_sgemm` float-for-float to pass
    /// this, which is precisely the property the removed triple loop lacked:
    /// it accumulated row-at-a-time and rounded differently.
    ///
    /// This runs in CI on every platform, unlike the timing guard below.
    #[test]
    fn gemm_output_is_bit_identical_to_the_shared_backend() {
        let (m, k, n) = (7usize, 96usize, 48usize);
        let a_values = pseudo(m * k, 0.4);
        let b_values = pseudo(k * n, 0.8);

        let mut expected = vec![0.0f32; m * n];
        matmul::gemm_with_backend(
            crate::backend::CpuBackend::from_env().unwrap(),
            &a_values,
            &b_values,
            &mut expected,
            m,
            k,
            n,
        )
        .unwrap();

        let a = Owned::f32(&[m, k], &a_values);
        let b = Owned::f32(&[k, n], &b_values);
        let mut out = Owned::zeros_f32(&[m, n]);
        gemm(1.0, 1.0, false, false, &a, &b, None, &mut out);

        assert_eq!(
            out.to_f32(),
            expected,
            "Gemm is no longer computing its f32 product with matmul::gemm"
        );
    }

    /// Performance regression guard, not a benchmark.
    ///
    /// The defect this file's rewrite fixes was structural: `Gemm` computed its
    /// product with a scalar triple loop while every other f32 matrix multiply
    /// in the EP used the shared, SIMD, multi-threaded backend, which measured
    /// 30x-1053x slower than ORT depending on shape. Reintroducing a scalar loop
    /// would not fail any correctness test, so the guard is a wall-clock ratio
    /// against `matmul::gemm` on the same data: `Gemm` may pay for reshaping its
    /// operands, but it may not be in a different performance class.
    ///
    /// Ignored by default -- timing on a shared CI runner is not a gate -- and
    /// run explicitly with `--ignored`.
    #[test]
    #[ignore = "timing-sensitive; run explicitly with --ignored"]
    fn gemm_stays_within_reach_of_the_shared_backend() {
        use std::time::Instant;

        let (m, k, n) = (64usize, 512usize, 512usize);
        let a_values = pseudo(m * k, 0.2);
        let b_values = pseudo(k * n, 0.6);
        let a = Owned::f32(&[m, k], &a_values);
        let b = Owned::f32(&[k, n], &b_values);

        let mut direct = vec![0.0f32; m * n];
        for _ in 0..3 {
            matmul::gemm_with_backend(
                crate::backend::CpuBackend::from_env().unwrap(),
                &a_values,
                &b_values,
                &mut direct,
                m,
                k,
                n,
            )
            .unwrap();
        }
        let started = Instant::now();
        for _ in 0..10 {
            matmul::gemm_with_backend(
                crate::backend::CpuBackend::from_env().unwrap(),
                &a_values,
                &b_values,
                &mut direct,
                m,
                k,
                n,
            )
            .unwrap();
        }
        let backend = started.elapsed();

        let mut out = Owned::zeros_f32(&[m, n]);
        for _ in 0..3 {
            gemm(1.0, 1.0, false, false, &a, &b, None, &mut out);
        }
        let started = Instant::now();
        for _ in 0..10 {
            gemm(1.0, 1.0, false, false, &a, &b, None, &mut out);
        }
        let kernel = started.elapsed();

        // 8x is deliberately loose: this catches "fell back to a scalar loop"
        // (two to three orders of magnitude) without failing on a noisy runner.
        assert!(
            kernel.as_secs_f64() <= backend.as_secs_f64() * 8.0 + 1e-3,
            "Gemm took {kernel:?} against {backend:?} for the same product; \
             it is no longer using the shared GEMM backend"
        );
    }

    /// Build a single-node `Gemm` graph with a constant `[n, k]` `B` initializer
    /// and `transB = 1`, for driving [`weight_transpose_cache_predicted_bytes`].
    /// The initializer's *bytes* are irrelevant (the predictor reads only its
    /// dims), so they are left zeroed; the executed kernel below uses its own
    /// `Owned` `B` carrying real data.
    fn trans_b_gemm_graph(n: usize, k: usize) -> Graph {
        use onnx_runtime_ir::static_shape;
        let mut graph = Graph::new();
        let a = graph.create_named_value("A", DataType::Float32, static_shape([1, k]));
        let b = graph.create_named_value("B", DataType::Float32, static_shape([n, k]));
        let y = graph.create_named_value("Y", DataType::Float32, static_shape([1, n]));
        graph.add_input(a);
        graph.add_input(b);
        let mut node = Node::new(NodeId(0), "Gemm", vec![Some(a), Some(b)], vec![y]);
        node.attributes.insert("transB".into(), Attribute::Int(1));
        graph.insert_node(node);
        graph.add_output(y);
        graph.set_initializer(
            b,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![n, k], vec![0u8; n * k * 4]).into(),
            ),
        );
        graph
    }

    /// Shape variants share one actual Host-funded transpose per node; this
    /// checks residency before any measuring lookup and reconciles its forecast.
    #[test]
    fn predicted_transpose_bytes_equal_actual_after_gemm_execution() {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
        let (n, k) = (37usize, 91usize);
        let predicted = matmul::weight_transpose_cache_predicted_bytes(&trans_b_gemm_graph(n, k));
        assert_eq!(predicted, (n * k * 4) as u64);
        let books = LedgerGovernor::new(LeaseLedger::new(0, predicted, 0));
        let resources = crate::CpuMemoryResources::new(
            crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap();
        let data: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.013).sin()).collect();
        let b = Owned::f32(&[n, k], &data);
        let run = |m, state: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>| {
            let a = Owned::f32(&[m, k], &vec![0.25; m * k]);
            let mut out = Owned::zeros_f32(&[m, n]);
            let mut kernel = GemmKernel {
                backend: crate::backend::CpuBackend::from_env().unwrap(),
                alpha: 1.,
                beta: 1.,
                trans_a: false,
                trans_b: true,
                nd: false,
                prepack: MatMulPrepack::new(resources.clone()),
            };
            kernel.set_constant_inputs(&[false, true]);
            if let Some(state) = state {
                assert!(kernel.adopt_shareable_constant_state(state).unwrap());
            }
            kernel
                .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
                .unwrap();
            for (j, &value) in out.to_f32().iter().take(n).enumerate() {
                let expected = data[j * k..(j + 1) * k].iter().sum::<f32>() * 0.25;
                assert!((value - expected).abs() < 1e-4, "{value} != {expected}");
            }
            kernel
        };
        let first = run(4, None);
        assert_eq!(first.prepack.f32_transpose_stats(), (1, predicted as usize));
        assert_eq!(books.used(Tier::Host), predicted);
        let next = run(1, first.shareable_constant_state());
        assert_eq!(next.prepack.f32_transpose_stats(), (1, predicted as usize));
        assert_eq!(books.used(Tier::Host), predicted);
        drop(first);
        assert_eq!(books.used(Tier::Host), predicted);
        drop(next);
        assert_eq!(books.used(Tier::Host), 0);
    }

    /// Disabling retention keeps no weight payload between calls. The caller
    /// supplies execution workspace for the required layout instead.
    #[test]
    fn declined_transpose_cache_retains_nothing_and_is_byte_identical() {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
        let (n, k, m) = (29usize, 53usize, 3usize);
        let data: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.019).sin()).collect();
        let b = Owned::f32(&[n, k], &data);
        let a = Owned::f32(&[m, k], &vec![0.25; m * k]);
        let run = |retained| {
            let books = LedgerGovernor::new(LeaseLedger::new(0, (n * k * 4) as u64, 0));
            let resources = crate::CpuMemoryResources::new(
                crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
                Default::default(),
            )
            .unwrap()
            .with_cache_retention(crate::CpuCacheRetention::new(retained));
            let mut kernel = GemmKernel {
                backend: crate::backend::CpuBackend::from_env().unwrap(),
                alpha: 1.,
                beta: 1.,
                trans_a: false,
                trans_b: true,
                nd: false,
                prepack: MatMulPrepack::new(resources),
            };
            kernel.set_constant_inputs(&[false, true]);
            let mut out = Owned::zeros_f32(&[m, n]);
            kernel
                .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
                .unwrap();
            assert_eq!(
                kernel.prepack.f32_transpose_stats(),
                if retained { (1, n * k * 4) } else { (0, 0) }
            );
            assert_eq!(
                books.used(Tier::Host),
                if retained { (n * k * 4) as u64 } else { 0 }
            );
            drop(kernel);
            assert_eq!(books.used(Tier::Host), 0);
            out.to_f32()
        };
        assert_eq!(run(false), run(true), "retention changes no arithmetic");
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod half_decode_route_tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    /// `Gemm` at `m == 1` run through the real kernel. Returns the output and
    /// the number of decode-GEMV calls it made, so a test asserts *which*
    /// kernel ran and not only that the numbers are plausible.
    fn decode_gemm(
        retain_caches: bool,
        k: usize,
        n: usize,
        a: &[f32],
        b: &[f32],
        trans_b: bool,
    ) -> (Vec<f32>, u64) {
        let a_t = Owned::f16(&[1, k], a);
        let b_t = if trans_b {
            Owned::f16(&[n, k], b)
        } else {
            Owned::f16(&[k, n], b)
        };
        let mut out = Owned::zeros_f32(&[1, n]);
        let mut kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.0,
            beta: 1.0,
            trans_a: false,
            trans_b,
            nd: false,
            prepack: MatMulPrepack::new(
                crate::CpuMemoryResources::default()
                    .with_cache_retention(crate::CpuCacheRetention::new(retain_caches)),
            ),
        };
        kernel.set_constant_inputs(&[false, true]);
        super::reset_half_decode_gemv_calls();
        kernel
            .execute_prepared(&[a_t.view(), b_t.view()], &mut [out.view_mut()])
            .unwrap();
        (out.to_f32(), super::half_decode_gemv_calls())
    }

    /// The same logical decode through `MatMul`, for the route-agreement test.
    fn decode_matmul(k: usize, n: usize, a: &[f32], b: &[f32]) -> (Vec<f32>, u64) {
        let a_t = Owned::f16(&[1, k], a);
        let b_t = Owned::f16(&[k, n], b);
        let mut out = Owned::zeros_f32(&[1, n]);
        let mut kernel = matmul::MatMulKernel::default();
        kernel.set_constant_inputs(&[false, true]);
        matmul::reset_half_decode_gemv_calls();
        kernel
            .execute_prepared(&[a_t.view(), b_t.view()], &mut [out.view_mut()])
            .unwrap();
        (out.to_f32(), matmul::half_decode_gemv_calls())
    }

    /// `f64` reference over the *narrowed* operand values, so the only error
    /// the tolerance has to absorb is the kernel's own accumulation order.
    fn reference(k: usize, n: usize, a: &[f32], b: &[f32]) -> Vec<f64> {
        let narrow = |v: &[f32]| -> Vec<f64> {
            v.iter()
                .map(|&x| f64::from(half::f16::from_f32(x).to_f32()))
                .collect()
        };
        let (a, b) = (narrow(a), narrow(b));
        let mut out = vec![0.0f64; n];
        for (p, &av) in a.iter().enumerate().take(k) {
            for j in 0..n {
                out[j] += av * b[p * n + j];
            }
        }
        out
    }

    fn operand(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32) * 0.0137 + seed).sin() * 0.5)
            .collect()
    }

    fn worst_rel(got: &[f32], want: &[f64]) -> f64 {
        got.iter()
            .zip(want)
            .map(|(&got, &want)| (f64::from(got) - want).abs() / (1.0 + want.abs()))
            .fold(0.0f64, f64::max)
    }

    /// #1381, the part that survived: equivalent math must reach the same
    /// *kernel*, not merely the same module.
    ///
    /// Reaching one backend was not enough. `trans_b` still chose between the
    /// `[K, N]` and `[N, K]` GEMVs, which are not interchangeable: measured on
    /// AVX2 at `t = 1` the `[K, N]` kernel is 1.56x-2.98x slower (it strides
    /// `n * 2` bytes between consecutive `p`, so at `n = 6144` every read
    /// crosses a page and the prefetcher cannot run ahead) and 2.7x-9.3x less
    /// accurate (one serial accumulator per column against four combined
    /// pairwise). So the same logical projection was priced -- and rounded --
    /// by how the exporter happened to store the weight.
    ///
    /// With a constant weight transposed once into the prepack cache, all
    /// three spellings run the `[N, K]` kernel over identical values, so they
    /// now agree *bit for bit* rather than to a tolerance. That is the
    /// property worth pinning: a tolerance would pass even if they diverged
    /// again.
    #[test]
    fn every_operator_and_stored_order_decode_bit_identically() {
        // Thread-local admit, the #1056 isolation idiom: this test asserts the
        // *admitted* route, so it must not inherit whatever verdict another
        // test left on the process-global, and must not write that global
        // itself (which would race every concurrent reader).

        for &(k, n) in &[(259usize, 131usize), (512, 512), (777, 333)] {
            let a = operand(k, 0.25);
            let b_kn = operand(k * n, 1.75);
            let mut b_nk = vec![0.0f32; k * n];
            for p in 0..k {
                for j in 0..n {
                    b_nk[j * k + p] = b_kn[p * n + j];
                }
            }

            matmul::reset_half_decode_transposed_calls();
            let (gemm_kn, gemm_kn_calls) = decode_gemm(true, k, n, &a, &b_kn, false);
            let transposed_after_kn = matmul::half_decode_transposed_calls();
            let (gemm_nk, gemm_nk_calls) = decode_gemm(true, k, n, &a, &b_nk, true);
            let (mm_kn, mm_calls) = decode_matmul(k, n, &a, &b_kn);

            assert_eq!(
                (gemm_kn_calls, gemm_nk_calls, mm_calls),
                (1, 1, 1),
                "{k}x{n}: every spelling must be served by the decode GEMV"
            );
            assert_eq!(
                transposed_after_kn, 1,
                "{k}x{n}: a constant [K, N] weight must reach the [N, K] kernel \
                 through the transpose cache, not be read in place"
            );

            for (index, ((&kn, &nk), &mm)) in gemm_kn
                .iter()
                .zip(gemm_nk.iter())
                .zip(mm_kn.iter())
                .enumerate()
            {
                assert_eq!(
                    kn.to_bits(),
                    nk.to_bits(),
                    "{k}x{n}[{index}]: Gemm transB=0 gave {kn}, transB=1 gave {nk}"
                );
                assert_eq!(
                    kn.to_bits(),
                    mm.to_bits(),
                    "{k}x{n}[{index}]: Gemm gave {kn}, MatMul gave {mm}"
                );
            }
        }
    }

    /// Declining the transpose cache (#1056) must fall back, not fail.
    ///
    /// The plan can refuse the footprint on a large model, and then the
    /// `[K, N]` weight has to be read in place again. That path must still be
    /// taken, still be correct, and -- unlike the admitted one -- must retain
    /// nothing.
    #[test]
    fn a_declined_transpose_cache_falls_back_to_reading_in_place() {
        let (k, n) = (263usize, 137usize);
        let a = operand(k, 0.5);
        let b_kn = operand(k * n, 2.25);

        matmul::reset_half_decode_transposed_calls();
        let (out, calls) = decode_gemm(false, k, n, &a, &b_kn, false);

        assert_eq!(calls, 1, "the decode GEMV must still serve the call");
        assert_eq!(
            matmul::half_decode_transposed_calls(),
            0,
            "a declined cache must not reach the transposed kernel"
        );
        let want = reference(k, n, &a, &b_kn);
        let worst = worst_rel(&out, &want);
        assert!(
            worst <= 2e-3,
            "declined-cache fallback drifted from the f64 reference: {worst:e}"
        );
    }

    /// #1381: `MatMul` and `Gemm` must take the *same* `m == 1` f16 route.
    ///
    /// They did not. `MatMul` diverted to the fused widen-pack GEBP once
    /// `k * n` reached 1M and `Gemm` stayed on the decode GEMV at every
    /// weight, so the identical operation had two kernels and two costs
    /// depending on which op the exporter emitted. Re-measuring picked the
    /// GEMV, so this asserts *both* ops reach it -- above and below the weight
    /// where the divert used to happen, and out to a 45M `mlp` shape.
    ///
    /// Fails loudly if either side re-acquires a weight-dependent divert: the
    /// counter is incremented by the GEMV arm alone.
    #[test]
    fn gemm_and_matmul_take_the_same_decode_route() {
        if !half_gemv::simd_available(HalfFormat::F16) {
            return;
        }
        // 1024x1024 is exactly the weight the retired divert triggered at;
        // 1024x768 the largest below it; the rest are decode shapes from a
        // 7B-class graph, every one of which the divert used to claim.
        for (k, n) in [
            (64usize, 64usize),
            (1024, 768),
            (1024, 1024),
            (1024, 2048),
            (4096, 4096),
        ] {
            let a = operand(k, 0.25);
            let b = operand(k * n, -0.5);

            let (gemm_out, gemm_gemv) = decode_gemm(true, k, n, &a, &b, false);
            assert_eq!(
                gemm_gemv, 1,
                "k={k} n={n}: Gemm must serve an m == 1 f16 decode with the GEMV"
            );

            let (matmul_out, matmul_gemv) = decode_matmul(k, n, &a, &b);
            assert_eq!(
                matmul_gemv, 1,
                "k={k} n={n}: MatMul must serve an m == 1 f16 decode with the GEMV"
            );

            assert_eq!(
                gemm_out, matmul_out,
                "k={k} n={n}: Gemm and MatMul decode must be bit-identical"
            );

            let worst = worst_rel(&gemm_out, &reference(k, n, &a, &b));
            assert!(
                worst <= 2e-3,
                "k={k} n={n}: decode disagrees with the f64 reference by {worst:e}"
            );
        }
    }

    /// A transposed weight is `[N, K]` and keeps its own GEMV at every size.
    ///
    /// Worth pinning separately because the `[N, K]` arm is the layout every
    /// `nn.Linear` export produces, and because declining it drops `Gemm` into
    /// the portable blocked half GEMM -- there is no other fast path past this
    /// point without the `mlas` feature.
    #[test]
    fn transposed_decode_keeps_its_gemv_at_every_weight() {
        if !half_gemv::simd_available(HalfFormat::F16) {
            return;
        }
        for (k, n) in [(1024usize, 2048usize), (4096, 4096)] {
            let a = operand(k, 0.25);
            let kn = operand(k * n, -0.5);
            let mut nk = vec![0.0f32; n * k];
            for p in 0..k {
                for j in 0..n {
                    nk[j * k + p] = kn[p * n + j];
                }
            }
            let (out, gemv) = decode_gemm(true, k, n, &a, &nk, true);
            assert_eq!(gemv, 1, "k={k} n={n}: a transB decode must reach the GEMV");

            let worst = worst_rel(&out, &reference(k, n, &a, &kn));
            assert!(
                worst <= 2e-3,
                "k={k} n={n}: transB decode disagrees by {worst:e}"
            );
        }
    }

    /// A `bf16` decode through `Gemm`, which used to be excluded by dtype.
    ///
    /// `MatMul` served a `bf16` `m == 1` from the decode GEMV and `Gemm` did
    /// not -- its fast path required both operands to be `Float16` -- so the
    /// identical decode landed in the portable blocked half GEMM, the slowest
    /// dense region measured anywhere in this EP. This pins the pair the same
    /// way the `f16` test above does: both ops on the GEMV, bit-identical to
    /// each other, and inside tolerance of an `f64` reference taken over the
    /// *bf16-narrowed* operand values.
    #[test]
    fn bf16_decode_takes_the_same_gemv_in_both_ops() {
        if !half_gemv::simd_available(HalfFormat::Bf16) {
            return;
        }
        for (k, n) in [(64usize, 64usize), (1024, 1024), (2048, 3072)] {
            let a = operand(k, 0.25);
            let b = operand(k * n, -0.5);

            let (gemm_out, gemm_gemv) = decode_gemm_bf16(k, n, &a, &b, false);
            assert_eq!(
                gemm_gemv, 1,
                "k={k} n={n}: Gemm must serve an m == 1 bf16 decode with the GEMV"
            );

            let (matmul_out, matmul_gemv) = decode_matmul_bf16(k, n, &a, &b);
            assert_eq!(
                matmul_gemv, 1,
                "k={k} n={n}: MatMul must serve an m == 1 bf16 decode with the GEMV"
            );

            assert_eq!(
                gemm_out, matmul_out,
                "k={k} n={n}: Gemm and MatMul bf16 decode must be bit-identical"
            );

            let worst = worst_rel(&gemm_out, &reference_bf16(k, n, &a, &b));
            assert!(
                worst <= 8e-3,
                "k={k} n={n}: bf16 decode disagrees with the f64 reference by {worst:e}"
            );
        }
    }

    /// A *transposed* `bf16` decode now takes the `[N, K]` GEMV, and the
    /// numerics are what prove the weight is read as `bf16` and not as `f16`.
    ///
    /// This test used to assert the opposite. The decline was kernel coverage,
    /// not policy — the `[N, K]` GEMV existed only in an `f16` spelling — so
    /// the fix was to instantiate it per format rather than to keep gating on
    /// dtype. Reading a `bf16` weight through the `f16` kernel would not fault;
    /// it would silently reinterpret every bit pattern, which is why the route
    /// assertion alone is not enough and the error bound is checked against an
    /// `f64` reference built from the untransposed operand.
    #[test]
    fn a_transposed_bf16_decode_takes_the_same_gemv_as_f16() {
        if !half_gemv::simd_available(HalfFormat::Bf16) {
            return;
        }
        let (k, n) = (512usize, 256usize);
        let a = operand(k, 0.25);
        let kn = operand(k * n, -0.5);
        let mut nk = vec![0.0f32; n * k];
        for p in 0..k {
            for j in 0..n {
                nk[j * k + p] = kn[p * n + j];
            }
        }
        let (out, gemv) = decode_gemm_bf16(k, n, &a, &nk, true);
        assert_eq!(
            gemv, 1,
            "a transposed bf16 decode must reach the [N, K] GEMV, not the blocked GEMM"
        );
        let worst = worst_rel(&out, &reference_bf16(k, n, &a, &kn));
        assert!(
            worst <= 8e-3,
            "transposed bf16 decode disagrees by {worst:e} -- \
             an f16 reinterpretation of the weight would land here"
        );
    }

    /// `m > 1` is not decode and must not be counted as such in either dtype.
    ///
    /// The counter is the instrument the two tests above read, so a change
    /// that made it fire for a prefill would make them pass vacuously.
    #[test]
    fn a_multi_row_half_gemm_is_not_counted_as_decode() {
        if !half_gemv::simd_available(HalfFormat::F16) {
            return;
        }
        let (m, k, n) = (4usize, 256usize, 128usize);
        let a = Owned::f16(&[m, k], &operand(m * k, 0.25));
        let b = Owned::f16(&[k, n], &operand(k * n, -0.5));
        let mut out = Owned::zeros_f32(&[m, n]);
        let mut kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.0,
            beta: 1.0,
            trans_a: false,
            trans_b: false,
            nd: false,
            prepack: MatMulPrepack::default(),
        };
        kernel.set_constant_inputs(&[false, true]);
        super::reset_half_decode_gemv_calls();
        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            super::half_decode_gemv_calls(),
            0,
            "an m = 4 half Gemm is a prefill and must not touch the decode GEMV"
        );
    }

    /// `bf16` twin of [`decode_gemm`].
    fn decode_gemm_bf16(
        k: usize,
        n: usize,
        a: &[f32],
        b: &[f32],
        trans_b: bool,
    ) -> (Vec<f32>, u64) {
        let a_t = Owned::bf16(&[1, k], a);
        let b_t = if trans_b {
            Owned::bf16(&[n, k], b)
        } else {
            Owned::bf16(&[k, n], b)
        };
        let mut out = Owned::zeros_f32(&[1, n]);
        let mut kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.0,
            beta: 1.0,
            trans_a: false,
            trans_b,
            nd: false,
            prepack: MatMulPrepack::default(),
        };
        kernel.set_constant_inputs(&[false, true]);
        super::reset_half_decode_gemv_calls();
        kernel
            .execute_prepared(&[a_t.view(), b_t.view()], &mut [out.view_mut()])
            .unwrap();
        (out.to_f32(), super::half_decode_gemv_calls())
    }

    /// `bf16` twin of [`decode_matmul`].
    fn decode_matmul_bf16(k: usize, n: usize, a: &[f32], b: &[f32]) -> (Vec<f32>, u64) {
        let a_t = Owned::bf16(&[1, k], a);
        let b_t = Owned::bf16(&[k, n], b);
        let mut out = Owned::zeros_f32(&[1, n]);
        let mut kernel = matmul::MatMulKernel::default();
        kernel.set_constant_inputs(&[false, true]);
        matmul::reset_half_decode_gemv_calls();
        kernel
            .execute_prepared(&[a_t.view(), b_t.view()], &mut [out.view_mut()])
            .unwrap();
        (out.to_f32(), matmul::half_decode_gemv_calls())
    }

    /// `f64` reference over the *bf16-narrowed* operand values.
    fn reference_bf16(k: usize, n: usize, a: &[f32], b: &[f32]) -> Vec<f64> {
        let narrow = |v: &[f32]| -> Vec<f64> {
            v.iter()
                .map(|&x| f64::from(half::bf16::from_f32(x).to_f32()))
                .collect()
        };
        let (a, b) = (narrow(a), narrow(b));
        let mut out = vec![0.0f64; n];
        for (p, &av) in a.iter().enumerate().take(k) {
            for j in 0..n {
                out[j] += av * b[p * n + j];
            }
        }
        out
    }
}

/// Production-path A/B for the `m == 1` f16 `Gemm` decode route.
///
/// Both arms come out of one build, selected by environment, because
/// `half_prefill_gebp_enabled` is a process-wide `OnceLock` -- so one arm per
/// process, exactly as `benches/half_decode_gemv_ab.rs` does it for `MatMul`:
///
/// ```text
/// ONNX_GENAI_CPU_MM_HALF_GEBP=0 cargo test -p onnx-runtime-ep-cpu --release --lib \
///     bench_gemm_half_decode_route -- --ignored --nocapture   # GEMV (pre-change)
/// cargo test -p onnx-runtime-ep-cpu --release --lib \
///     bench_gemm_half_decode_route -- --ignored --nocapture   # shipped routing
/// ```
///
/// The `f32` row runs the same shape through the same kernel on a path neither
/// arm can move, so it says whether a difference between two processes is the
/// route or the machine.
#[cfg(all(test, target_arch = "x86_64"))]
mod half_decode_route_bench {
    use super::*;
    use crate::kernels::testutil::Owned;
    use std::time::Instant;

    fn median(mut samples: Vec<f64>) -> f64 {
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        samples[samples.len() / 2]
    }

    fn operand(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32) * 0.0137 + seed).sin() * 0.5)
            .collect()
    }

    fn time_decode(dtype: DataType, k: usize, n: usize, reps: usize) -> (f64, f64, u64) {
        let a_data = operand(k, 0.25);
        let b_data = operand(k * n, -0.5);
        let (a, b) = match dtype {
            DataType::Float16 => (Owned::f16(&[1, k], &a_data), Owned::f16(&[k, n], &b_data)),
            DataType::BFloat16 => (Owned::bf16(&[1, k], &a_data), Owned::bf16(&[k, n], &b_data)),
            _ => (Owned::f32(&[1, k], &a_data), Owned::f32(&[k, n], &b_data)),
        };
        let mut out = Owned::zeros_f32(&[1, n]);
        let mut kernel = GemmKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            alpha: 1.0,
            beta: 1.0,
            trans_a: false,
            trans_b: false,
            nd: false,
            prepack: MatMulPrepack::default(),
        };
        kernel.set_constant_inputs(&[false, true]);

        // Cold: the first Run of a session, weight not yet resident.
        super::reset_half_decode_gemv_calls();
        let start = Instant::now();
        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();
        let cold = start.elapsed().as_secs_f64() * 1e3;
        let gemv = super::half_decode_gemv_calls();

        let mut samples = Vec::with_capacity(reps);
        for _ in 0..reps {
            let start = Instant::now();
            kernel
                .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
                .unwrap();
            samples.push(start.elapsed().as_secs_f64() * 1e3);
        }
        (cold, median(samples), gemv)
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_gemm_half_decode_route() {
        let shapes: [(&str, usize, usize); 8] = [
            ("k1024n768", 1024, 768),
            ("k1024n1024", 1024, 1024),
            ("k1024n2048", 1024, 2048),
            ("k2048n1024", 2048, 1024),
            ("k512n4096", 512, 4096),
            ("qwen_qkv", 3584, 4608),
            ("llama_mlp", 4096, 11008),
            ("llama_qkv", 4096, 4096),
        ];
        let reps: usize = std::env::var("REPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(25);
        println!("threads={}", rayon::current_num_threads());
        let dtype = match std::env::var("PROBE_DTYPE").as_deref() {
            Ok("bf16") => DataType::BFloat16,
            _ => DataType::Float16,
        };
        println!(
            "{:>12} {:>7} {:>7} {:>9} {:>10} {:>8} {:>7}",
            "shape", "k", "n", "cold_ms", "steady_ms", "GB/s", "route"
        );
        for (name, k, n) in shapes {
            let (cold, steady, gemv) = time_decode(dtype, k, n, reps);
            let route = if gemv == 1 { "gemv" } else { "other" };
            let gb = (2 * k * n) as f64 / (steady * 1e-3) / 1e9;
            println!("{name:>12} {k:>7} {n:>7} {cold:>9.3} {steady:>10.3} {gb:>8.1} {route:>7}");
            let (cold, steady, _) = time_decode(DataType::Float32, k, n, reps.min(10));
            let gb = (4 * k * n) as f64 / (steady * 1e-3) / 1e9;
            println!(
                "{:>12} {k:>7} {n:>7} {cold:>9.3} {steady:>10.3} {gb:>8.1} {:>7}",
                "  ^f32 ctl", "ctl"
            );
        }
    }
}

#[cfg(test)]
#[path = "gemm/half_workspace_tests.rs"]
mod half_workspace_tests;

#[cfg(test)]
#[path = "gemm/dense_workspace_tests.rs"]
mod dense_workspace_tests;
