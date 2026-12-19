use std::ffi::{CStr, c_void};
use std::mem::MaybeUninit;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use nxrt_ep_api::{
    Cost, DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence, GraphKernelRequest,
    GraphKernelScope, Kernel, KernelMatch, NodeRunState, Result, WorkspacePlanning,
};
use nxrt_ir::{
    DataType, DeviceId, DeviceType, Graph, GraphView, Node, NodeId, NodeIndex, Shape, TensorLayout,
};

use crate::add;
use crate::attention::{self, Attention};
use crate::fp32_pair::{self, Fp32Pair};
use crate::hip::{CopyKind, HipDevice, HipKernel};
use crate::hiprtc::HipRtc;
use crate::matmul::{self, MatMul};
use crate::migraphx::Migraphx;
use crate::residual_rms::{self, ResidualRms};
use crate::rms_norm::{self, RmsNorm};
use crate::rotary_embedding::{self, RotaryEmbedding};
use crate::rotary_phase::{self, RotaryPhase};
use crate::swiglu;
use crate::{
    PackedGeometry,
    packed_get_rows::GetRows,
    packed_projection::{Encoding, Projection},
};

/// Linux AMD GPU provider using the HIP and MIGraphX C libraries.
pub struct AmdGpuExecutionProvider {
    device: DeviceId,
    hip: Arc<HipDevice>,
    migraphx: Arc<Migraphx>,
    hiprtc: Result<HipRtc>,
    add_module: OnceLock<Result<Arc<HipKernel>>>,
    swish_mul_module: OnceLock<Result<Arc<HipKernel>>>,
    q8_module: OnceLock<Result<Arc<HipKernel>>>,
    q5_module: OnceLock<Result<Arc<HipKernel>>>,
    q4_k_module: OnceLock<Result<Arc<HipKernel>>>,
    q6_k_module: OnceLock<Result<Arc<HipKernel>>>,
    packed_rows_module: OnceLock<Result<Arc<HipKernel>>>,
    attention_module: OnceLock<Result<Arc<HipKernel>>>,
    rms_norm_module: OnceLock<Result<Arc<HipKernel>>>,
    residual_rms_module: OnceLock<Result<Arc<HipKernel>>>,
    rotary_embedding_module: OnceLock<Result<Arc<HipKernel>>>,
    rotary_phase_module: OnceLock<Result<Arc<HipKernel>>>,
}

impl AmdGpuExecutionProvider {
    /// Open a visible GPU ordinal using a trusted ROCm installation's `lib` directory.
    pub fn load(library_dir: &Path, ordinal: u32) -> Result<Self> {
        if !library_dir.is_absolute() {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU library directory '{}' is not absolute; supply the trusted ROCm installation's lib directory",
                library_dir.display()
            )));
        }
        let hip = HipDevice::load(&library_dir.join("libamdhip64.so"), ordinal)?;
        let migraphx = Migraphx::load(&library_dir.join("libmigraphx_c.so"))?;
        let hiprtc = HipRtc::load(&library_dir.join("libhiprtc.so"));
        Ok(Self {
            device: DeviceId::new(DeviceType::Rocm, ordinal),
            hip,
            migraphx,
            hiprtc,
            add_module: OnceLock::new(),
            swish_mul_module: OnceLock::new(),
            q8_module: OnceLock::new(),
            q5_module: OnceLock::new(),
            q4_k_module: OnceLock::new(),
            q6_k_module: OnceLock::new(),
            packed_rows_module: OnceLock::new(),
            attention_module: OnceLock::new(),
            rms_norm_module: OnceLock::new(),
            residual_rms_module: OnceLock::new(),
            rotary_embedding_module: OnceLock::new(),
            rotary_phase_module: OnceLock::new(),
        })
    }

    fn hip_kernel(
        &self,
        module: &OnceLock<Result<Arc<HipKernel>>>,
        source: &str,
        name: &CStr,
    ) -> Result<Arc<HipKernel>> {
        module
            .get_or_init(|| {
                let compiler = self.hiprtc.as_ref().map_err(|error| {
                    EpError::KernelFailed(format!(
                        "cannot initialize AMD GPU kernel {name:?}: {error}"
                    ))
                })?;
                let source = CStr::from_bytes_with_nul(source.as_bytes())
                    .expect("built-in HIP source contains no NUL");
                let code = {
                    let _guard = self.hip.select()?;
                    compiler.compile_for_selected_device(source, name)?
                };
                HipKernel::load(self.hip.clone(), &code, name).map(Arc::new)
            })
            .as_ref()
            .map(Arc::clone)
            .map_err(|error| EpError::KernelFailed(error.to_string()))
    }

    /// Opaque HIP stream handle borrowed for the lifetime of this provider.
    #[doc(hidden)]
    pub fn native_stream_handle(&self) -> *mut c_void {
        self.hip.stream()
    }

    fn check_device(&self, buffer: &DeviceBuffer) -> Result<()> {
        if buffer.device() != self.device {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU {:?} cannot access buffer on {:?}; pass storage from the selected ROCm GPU",
                self.device,
                buffer.device()
            )));
        }
        Ok(())
    }

    fn check_destination(dst: &DeviceBuffer, offset: usize, bytes: usize) -> Result<()> {
        if bytes != 0 && dst.readable_alias_len().is_some() {
            return Err(EpError::KernelFailed(
                "AMD GPU copy destination is a read-only alias; bind writable storage".into(),
            ));
        }
        if offset.checked_add(bytes).is_none_or(|end| end > dst.len()) {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU copy cannot write {bytes} bytes at offset {offset} into a {}-byte destination; reduce the transfer or allocate a larger buffer",
                dst.len()
            )));
        }
        Ok(())
    }

    fn download(&self, src: &DeviceBuffer, dst: *mut c_void, bytes: usize) -> Result<()> {
        self.check_device(src)?;
        if bytes > src.len() {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU download requests {bytes} bytes from a {}-byte source; reduce the transfer or provide a larger source",
                src.len()
            )));
        }
        // SAFETY: Callers supply a writable host slice of exactly `bytes` bytes.
        unsafe {
            self.hip
                .copy(src.as_ptr(), dst, bytes, CopyKind::DeviceToHost)
        }
    }
}

fn dense_output_match(outputs: usize) -> KernelMatch {
    KernelMatch::Supported {
        workspace_planning: WorkspacePlanning::None,
        cost: Cost::ZERO,
        required_input_layouts: None,
        output_layouts: vec![TensorLayout::contiguous(); outputs],
    }
}

impl ExecutionProvider for AmdGpuExecutionProvider {
    fn name(&self) -> &str {
        "amdgpu_ep"
    }

    fn device_type(&self) -> DeviceType {
        self.device.device_type
    }

    fn device_id(&self) -> DeviceId {
        self.device
    }

    fn memory_vendor_id(&self) -> u32 {
        0x1002
    }

    fn initialize(&mut self, config: &EpConfig) -> Result<()> {
        if config.options.is_empty() {
            Ok(())
        } else {
            Err(EpError::KernelFailed(format!(
                "AMD GPU provider does not accept session options {:?}; configure the ROCm library directory and ordinal at creation",
                config.options.keys().collect::<Vec<_>>()
            )))
        }
    }

    fn shutdown(&mut self) -> Result<()> {
        self.sync()
    }

    fn custom_passes(&self) -> Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> {
        if self.hiprtc.is_ok() {
            vec![
                Box::new(rotary_phase::Fuse),
                Box::new(swiglu::Fuse),
                Box::new(residual_rms::Fuse),
            ]
        } else {
            Vec::new()
        }
    }

    fn claim_graph(&self, graph: &Graph) -> Result<Vec<NodeId>> {
        let mut claims = Vec::new();
        for node in graph.nodes().values() {
            let opset = graph.effective_opset(node).unwrap_or(0);
            if rotary_phase::matches(node) {
                rotary_phase::check_node(graph, node, opset)?;
                claims.push(node.id());
            } else if swiglu::matches(node) {
                swiglu::check_node(graph, node, opset)
                    .map_err(|why| fp32_pair::unsupported(swiglu::OP, why))?;
                claims.push(node.id());
            } else if residual_rms::matches(node) {
                residual_rms::check_node(graph, node, opset)?;
                claims.push(node.id());
            }
        }
        Ok(claims)
    }

    fn get_graph_kernel(
        &self,
        request: GraphKernelRequest<'_>,
        _shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        if request.scope != GraphKernelScope::Unscoped {
            return Err(EpError::KernelFailed(
                "AMD GPU closed rewrites are available only through the strict dynamic Device plugin; load the plugin and compile the original closed ONNX region".into(),
            ));
        }
        if request.inputs != request.node.inputs() {
            return Err(EpError::KernelFailed(
                "AMD GPU closed rewrite requires the ordered operands certified by its proof; recompile the original ONNX region".into(),
            ));
        }
        if swiglu::matches(request.node) {
            swiglu::check_node(request.graph, request.node, opset)
                .map_err(|why| fp32_pair::unsupported(swiglu::OP, why))?;
            return Ok(Box::new(Fp32Pair {
                op: swiglu::OP,
                kernel: self.hip_kernel(
                    &self.swish_mul_module,
                    concat!(include_str!("swiglu.hip"), "\0"),
                    c"swish_mul",
                )?,
                device: self.device,
            }));
        }
        if residual_rms::matches(request.node) {
            return Ok(Box::new(ResidualRms {
                spec: residual_rms::check_node(request.graph, request.node, opset)?,
                kernel: self.hip_kernel(
                    &self.residual_rms_module,
                    concat!(
                        "#define NXRT_RESIDUAL_RMS\n",
                        include_str!("rms_norm.hip"),
                        "\0"
                    ),
                    c"residual_rms",
                )?,
                device: self.device,
            }));
        }
        rotary_phase::check_node(request.graph, request.node, opset)?;
        Ok(Box::new(RotaryPhase {
            kernel: self.hip_kernel(
                &self.rotary_phase_module,
                concat!(include_str!("rotary_phase.hip"), "\0"),
                c"rotary_phase",
            )?,
            device: self.device,
        }))
    }

    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        if attention::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU Attention compiler is unavailable: {error}"
                ));
            }
            return match attention::Spec::parse(node, opset)
                .and_then(|spec| spec.supports_inputs(shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(3),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if rms_norm::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU RMSNormalization compiler is unavailable: {error}"
                ));
            }
            return match rms_norm::Spec::parse(node, opset)
                .and_then(|spec| spec.check_inputs(shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(1),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if rotary_embedding::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU RotaryEmbedding compiler is unavailable: {error}"
                ));
            }
            return match rotary_embedding::Spec::parse(node, opset)
                .and_then(|spec| spec.check_inputs(shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(1),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if node.domain() == nxrt_ir::gguf_functions::DOMAIN {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU packed kernel compiler is unavailable: {error}"
                ));
            }
            if let Err(error) =
                PackedGeometry::from_node(node, opset).and_then(|geometry| match geometry {
                    PackedGeometry::Projection(geometry) => {
                        geometry.check_inputs(shapes, input_dtypes, layouts)
                    }
                    PackedGeometry::GetRows(geometry) => {
                        geometry.check_inputs(shapes, input_dtypes, layouts)
                    }
                })
            {
                return KernelMatch::unsupported(error.to_string());
            }
            return dense_output_match(1);
        }
        if add::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU Add compiler is unavailable: {error}"
                ));
            }
            return match add::check_operator(node, opset)
                .and_then(|()| fp32_pair::check_inputs(add::NAME, shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(1),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if let Err(error) = matmul::check_operator(node, opset) {
            return KernelMatch::unsupported(error.to_string());
        }
        if input_dtypes != [DataType::Float32; 2] {
            return KernelMatch::unsupported(format!(
                "AMD GPU MatMul requires two FP32 inputs, got {input_dtypes:?}; use FP32 inputs or a provider that supports these dtypes"
            ));
        }
        let (Some(shapes), [lhs_layout, rhs_layout]) = (
            shapes
                .iter()
                .map(|shape| {
                    shape
                        .iter()
                        .map(|d| d.as_static())
                        .collect::<Option<Vec<_>>>()
                })
                .collect::<Option<Vec<_>>>(),
            layouts,
        ) else {
            return KernelMatch::unsupported(
                "AMD GPU MatMul requires currently resolved input shapes and layouts; specialize this partition or use a dynamic provider",
            );
        };
        let [lhs, rhs] = shapes.as_slice() else {
            return KernelMatch::unsupported("AMD GPU MatMul needs shapes for both inputs");
        };
        if let Err(error) = matmul::geometry(lhs, rhs) {
            return KernelMatch::unsupported(error.to_string());
        }
        if !lhs_layout.is_contiguous(lhs) || !rhs_layout.is_contiguous(rhs) {
            return KernelMatch::unsupported(
                "AMD GPU MatMul requires contiguous row-major inputs; materialize both operands as dense matrices",
            );
        }
        dense_output_match(1)
    }

    fn supports_node(&self, view: &GraphView<'_>, index: NodeIndex, opset: u64) -> KernelMatch {
        let node = view.node(index);
        if attention::matches(node) || rotary_embedding::matches(node) {
            let inputs = view.node_inputs(index);
            return self.supports_op(
                node,
                opset,
                &inputs
                    .iter()
                    .map(|slot| {
                        slot.map(|id| view.value(id).shape().to_vec())
                            .unwrap_or_default()
                    })
                    .collect::<Vec<_>>(),
                &inputs
                    .iter()
                    .map(|slot| {
                        slot.map(|id| view.value(id).dtype())
                            .unwrap_or(DataType::Undefined)
                    })
                    .collect::<Vec<_>>(),
                &inputs
                    .iter()
                    .map(|slot| {
                        slot.map(|id| view.value(id).layout.clone())
                            .unwrap_or_default()
                    })
                    .collect::<Vec<_>>(),
            );
        }
        if node.domain() == nxrt_ir::gguf_functions::DOMAIN
            && view.graph().opset_import("") != Some(crate::ONNX_OPSET)
        {
            return KernelMatch::unsupported(
                "AMD GPU packed operators require an ONNX opset-29 model; use the standard conversion policy",
            );
        }
        let [Some(a), Some(b)] = view.node_inputs(index) else {
            return KernelMatch::unsupported(
                "AMD GPU operator requires exactly two present inputs",
            );
        };
        let inputs = [view.value(*a), view.value(*b)];
        self.supports_op(
            node,
            opset,
            &inputs.map(|v| v.shape().to_vec()),
            &inputs.map(|v| v.dtype()),
            &inputs.map(|v| v.layout.clone()),
        )
    }

    fn create_node_run_state(
        &self,
        node: &Node,
        opset: u64,
    ) -> Result<Option<Box<dyn NodeRunState>>> {
        if attention::matches(node) {
            attention::Spec::parse(node, opset)?;
        } else if rms_norm::matches(node) {
            rms_norm::Spec::parse(node, opset)?;
        } else if rotary_embedding::matches(node) {
            rotary_embedding::Spec::parse(node, opset)?;
        } else if node.domain() == nxrt_ir::gguf_functions::DOMAIN {
            PackedGeometry::from_node(node, opset)?;
        } else if add::matches(node) {
            add::check_operator(node, opset)?;
        } else {
            matmul::check_operator(node, opset)?;
        }
        Ok(None)
    }

    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        if attention::matches(node) {
            return Ok(Box::new(Attention {
                spec: attention::Spec::parse(node, opset)?,
                kernel: self.hip_kernel(
                    &self.attention_module,
                    concat!(include_str!("attention.hip"), "\0"),
                    c"causal_attention",
                )?,
                device: self.device,
            }));
        }
        if rms_norm::matches(node) {
            return Ok(Box::new(RmsNorm {
                spec: rms_norm::Spec::parse(node, opset)?,
                kernel: self.hip_kernel(
                    &self.rms_norm_module,
                    concat!(include_str!("rms_norm.hip"), "\0"),
                    c"rms_norm",
                )?,
                device: self.device,
            }));
        }
        if rotary_embedding::matches(node) {
            return Ok(Box::new(RotaryEmbedding {
                spec: rotary_embedding::Spec::parse(node, opset)?,
                kernel: self.hip_kernel(
                    &self.rotary_embedding_module,
                    concat!(include_str!("rotary_embedding.hip"), "\0"),
                    c"rotary_embedding",
                )?,
                device: self.device,
            }));
        }
        if node.domain() == nxrt_ir::gguf_functions::DOMAIN {
            return match PackedGeometry::from_node(node, opset)? {
                PackedGeometry::Projection(geometry) => {
                    macro_rules! source {
                        ($define:literal) => {
                            concat!(
                                $define,
                                include_str!("packed_block32.hip"),
                                include_str!("packed_k_block.hip"),
                                include_str!("packed_projection.hip"),
                                "\0"
                            )
                        };
                    }
                    let (module, source) = match geometry.encoding {
                        Encoding::Q8 => (&self.q8_module, source!("")),
                        Encoding::Q5 => (&self.q5_module, source!("#define NXRT_PACKED_Q5_0\n")),
                        Encoding::Q4K => (&self.q4_k_module, source!("#define NXRT_PACKED_Q4_K\n")),
                        Encoding::Q6K => (&self.q6_k_module, source!("#define NXRT_PACKED_Q6_K\n")),
                    };
                    Ok(Box::new(Projection::new(
                        geometry,
                        self.hip_kernel(module, source, c"packed_projection")?,
                        self.device,
                        shapes,
                    )?))
                }
                PackedGeometry::GetRows(geometry) => Ok(Box::new(GetRows::new(
                    geometry,
                    self.hip_kernel(
                        &self.packed_rows_module,
                        concat!(
                            include_str!("packed_block32.hip"),
                            include_str!("packed_get_rows.hip"),
                            "\0"
                        ),
                        c"packed_get_rows",
                    )?,
                    self.hip.clone(),
                    self.device,
                )?)),
            };
        }
        if add::matches(node) {
            add::check_operator(node, opset)?;
            return Ok(Box::new(Fp32Pair {
                op: add::NAME,
                kernel: self.hip_kernel(
                    &self.add_module,
                    concat!(include_str!("add.hip"), "\0"),
                    c"add_fp32",
                )?,
                device: self.device,
            }));
        }
        matmul::check_operator(node, opset)?;
        let [lhs, rhs] = shapes else {
            return Err(EpError::KernelFailed(
                "AMD GPU MatMul compilation requires two concrete input shapes; specialize both operands".into(),
            ));
        };
        let shapes = matmul::geometry(lhs, rhs)?;
        Ok(Box::new(MatMul::new(
            self.device,
            shapes,
            self.migraphx.clone(),
            self.hip.clone(),
        )?))
    }

    fn allocate(&self, size: usize, alignment: usize) -> Result<DeviceBuffer> {
        if !alignment.is_power_of_two() {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU allocation alignment {alignment} is invalid; request a nonzero power of two"
            )));
        }
        let ptr = self.hip.allocate(size)?;
        if !ptr.as_ptr().addr().is_multiple_of(alignment) {
            // SAFETY: The newly allocated address has not escaped.
            unsafe { self.hip.free(ptr.as_ptr()) }?;
            return Err(EpError::KernelFailed(format!(
                "AMD GPU could not satisfy {alignment}-byte alignment for {size} bytes; use the standard tensor alignment"
            )));
        }
        // SAFETY: HIP allocated at least `size` bytes, the alignment was checked,
        // and this transfers the only owner to the native provider contract.
        Ok(unsafe { DeviceBuffer::from_raw_parts(ptr.as_ptr(), self.device, size, alignment) })
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
        self.check_device(&buffer)?;
        if buffer.is_borrowed() {
            return Ok(());
        }
        if buffer.is_bound() {
            return Err(EpError::KernelFailed(
                "AMD GPU cannot free a bound allocation; retire it through the allocator that supplied it".into(),
            ));
        }
        // SAFETY: The native EP's DeviceBuffer contract requires returning the sole
        // owner to the same provider; borrowed and externally bound storage is excluded.
        unsafe { self.hip.free(buffer.into_raw()) }
    }

    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, bytes: usize) -> Result<()> {
        Self::check_destination(dst, 0, bytes)?;
        let (from, to) = (src.device(), dst.device());
        let kind = match (from, to) {
            (from, to) if from == self.device && to == self.device => {
                if src.as_ptr().addr().abs_diff(dst.as_ptr().addr()) < bytes {
                    return Err(EpError::KernelFailed(
                        "AMD GPU device copy ranges overlap; use disjoint storage".into(),
                    ));
                }
                CopyKind::DeviceToDevice
            }
            (from, to) if from.device_type == DeviceType::Cpu && to == self.device => {
                CopyKind::HostToDevice
            }
            (from, to) if from == self.device && to.device_type == DeviceType::Cpu => {
                CopyKind::DeviceToHost
            }
            _ => {
                return Err(EpError::KernelFailed(format!(
                    "AMD GPU {:?} cannot copy {from:?} to {to:?}; use host staging for transfers between different GPU ordinals or providers",
                    self.device
                )));
            }
        };
        if bytes > src.len() {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU copy requests {bytes} bytes from a {}-byte source; reduce the transfer or provide a larger source",
                src.len()
            )));
        }
        // SAFETY: Device kinds, bounds, and writable destination have been checked.
        unsafe { self.hip.copy(src.as_ptr(), dst.as_mut_ptr(), bytes, kind) }
    }

    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        bytes: usize,
    ) -> Result<Fence> {
        self.copy(src, dst, bytes)?;
        Ok(Fence::signalled())
    }

    fn copy_from_host(&self, src: &[u8], dst: &mut DeviceBuffer) -> Result<()> {
        self.copy_from_host_at(src, dst, 0)
    }

    fn copy_from_host_at(
        &self,
        src: &[u8],
        dst: &mut DeviceBuffer,
        byte_offset: usize,
    ) -> Result<()> {
        self.check_device(dst)?;
        Self::check_destination(dst, byte_offset, src.len())?;
        let dst = dst.as_mut_ptr().cast::<u8>().wrapping_add(byte_offset);
        // SAFETY: The host slice is readable, and the device destination and bounds were checked.
        unsafe {
            self.hip.copy(
                src.as_ptr().cast(),
                dst.cast(),
                src.len(),
                CopyKind::HostToDevice,
            )
        }
    }

    fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> Result<()> {
        self.download(src, dst.as_mut_ptr().cast(), dst.len())
    }

    fn copy_to_host_uninit(&self, src: &DeviceBuffer, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        self.download(src, dst.as_mut_ptr().cast(), dst.len())
    }

    fn sync(&self) -> Result<()> {
        let _guard = self.hip.select()?;
        self.hip.synchronize_selected()
    }
}
