use super::*;
use crate::{
    CUDA_DOMAIN,
    optimizer::{
        CudaRewriteTarget, PackedProjectionBiasRewrite, StandaloneCudaRewrite,
        set_cuda_packed_projection,
    },
};

fn specialized_opset(node: &Node) -> u64 {
    if node.domain().is_empty() { 29 } else { 1 }
}

fn specialize_cuda_gguf_op(
    op: &Node,
    spec: nxrt_ir::gguf_functions::VerifiedGgufOp,
    packed_arithmetic: Option<&nxrt_optimizer::quantized_matmul::PackedArithmeticPolicy>,
) -> Node {
    if let nxrt_ir::gguf_functions::VerifiedGgufOp::PackedMulMat(cfg) = spec
        && cfg.activation_dtype == DataType::Float32
        && cfg.output_dtype == DataType::Float32
        && crate::kernels::block_quantized_matmul::packed_matmul_layout(cfg.format.name()).is_some()
    {
        let mut lowered = op.clone();
        set_cuda_packed_projection(
            &mut lowered,
            cfg.format.name(),
            cfg.width,
            cfg.depth,
            packed_arithmetic,
        );
        return lowered;
    }
    let mut lowered = nxrt_ep_ops::gguf::specialize_op(op, spec);
    if let Some(policy) = packed_arithmetic
        && lowered.domain() == nxrt_ir::RUNTIME_DOMAIN
        && lowered.op_type == nxrt_ir::quantized_grouped::PACKED_OP
        && !lowered
            .attributes
            .contains_key(nxrt_ir::packed_arithmetic::ATTRIBUTE)
        && let Ok(metadata) = nxrt_ir::dequantize_packed::Metadata::from_node(&lowered)
    {
        let format = metadata.format().name().to_owned();
        policy.stamp_attributes(&mut lowered.attributes, &format);
    }
    lowered
}

impl CudaExecutionProvider {
    /// The valid shared packed-arithmetic policy, if one was selected.
    fn packed_arithmetic_policy(
        &self,
    ) -> Option<&nxrt_optimizer::quantized_matmul::PackedArithmeticPolicy> {
        self.packed_arithmetic
            .as_ref()
            .ok()
            .and_then(Option::as_ref)
    }

    fn specialized_gguf_node(&self, op: &Node) -> Option<(Node, u64)> {
        let spec = nxrt_ir::gguf_functions::parse_verified(op)?;
        let specialized = specialize_cuda_gguf_op(op, spec, self.packed_arithmetic_policy());
        let opset = specialized_opset(&specialized);
        Some((specialized, opset))
    }
}

impl ExecutionProvider for CudaExecutionProvider {
    fn validate_external_device_range(
        &self,
        stream: usize,
        address: usize,
        bytes: usize,
    ) -> Result<()> {
        if stream == 0 || stream != self.runtime().stream_ptr() as usize {
            return Err(EpError::KernelFailed(
                "foreign CUDA buffer validation requires the selected provider's native invocation stream".into(),
            ));
        }
        self.runtime()
            .validate_foreign_device_range(address as _, bytes)
    }

    fn name(&self) -> &str {
        "cuda_ep"
    }

    fn device_type(&self) -> DeviceType {
        DeviceType::Cuda
    }

    fn device_id(&self) -> DeviceId {
        self.device
    }

    fn runtime_identity(&self) -> Option<usize> {
        Some(Arc::as_ptr(&self.runtime) as usize)
    }

    fn provider_context_identity(&self) -> Option<ProviderContextIdentity> {
        Some(self.provider_context_identity())
    }

    fn prepares_immutable_constant(&self, node: &Node, input_idx: usize) -> bool {
        node.domain() == nxrt_ir::RUNTIME_DOMAIN
            && node.op_type == "BlockQuantizedMoE"
            && matches!(input_idx, 2 | 4 | 6)
            && node.inputs().get(input_idx).is_some_and(Option::is_some)
    }

    fn upload_sealed_constant(
        &self,
        bytes: &[u8],
        alignment: usize,
    ) -> Result<Arc<dyn SealedDeviceAllocation>> {
        Ok(Arc::new(self.upload_sealed(bytes, alignment)?))
    }

    fn upload_sealed_constant_parts(
        &self,
        size: usize,
        alignment: usize,
        parts: &[(usize, &[u8])],
    ) -> Result<Arc<dyn SealedDeviceAllocation>> {
        Ok(Arc::new(self.upload_sealed_parts(size, alignment, parts)?))
    }

    fn memory_vendor_id(&self) -> u32 {
        // NVIDIA PCI vendor id — must match the value the plugin factory used
        // to register the CUDA device allocator's `OrtMemoryInfo` (#982).
        0x10DE
    }

    fn host_to_device_copier(&self) -> Option<std::sync::Arc<dyn HostToDeviceCopier>> {
        Some(std::sync::Arc::new(CudaHostToDeviceCopier {
            runtime: Arc::clone(&self.runtime),
        }))
    }

    /// Advertise the `nxrt` weight-paging capability only when device weight
    /// offload is enabled. This is what makes the session build real lazy weight
    /// handles for boundary-matched quantized weights; the default (offload off)
    /// path keeps stock capabilities so the fast resident path is unchanged.
    fn capabilities(&self) -> ExecutionProviderCapabilities {
        if self.residency.is_some() {
            ExecutionProviderCapabilities::nxrt_weight_paging()
        } else {
            ExecutionProviderCapabilities::stock()
        }
    }

    /// Page a lazy weight into VRAM (or reuse a resident page) through the LRU
    /// residency cache, returning a [`PagedWeight`] whose keep-alive pins the
    /// device allocation for the kernel's lifetime. Returns `Ok(None)` when
    /// offload is disabled so dispatch falls back to the resident path.
    fn page_lazy_weight(
        &self,
        key: u64,
        weight: &LazyWeight,
        source: &dyn nxrt_ep_api::MmapRegionSource,
    ) -> Result<Option<PagedWeight>> {
        let Some(residency) = self.residency.as_ref() else {
            return Ok(None);
        };
        // A layer routed through the whole-layer prefill double buffer at
        // prefetch time is redeemed here; its keep-alive releases the slot when
        // the kernel binding drops. `Ok(None)` means this key was never routed
        // through the pipeline (disabled, ineligible, or declined), so the
        // single-slot residency path below serves it unchanged.
        if let Some(paged) = residency
            .prefill_pipeline_page(key, self.device)
            .map_err(|error| {
                EpError::KernelFailed(format!("weight offload page-in (double buffer): {error}"))
            })?
        {
            return Ok(Some(paged));
        }
        let page = residency
            .resident_mapped(key, weight, source)
            .map_err(|error| EpError::KernelFailed(format!("weight offload page-in: {error}")))?;
        let device_ptr = page.device_ptr();
        let len = page.len();
        Ok(Some(PagedWeight::new(
            device_ptr,
            self.device,
            len,
            page as Arc<dyn std::any::Any + Send + Sync>,
        )))
    }

    fn page_lazy_weight_for_executor(
        &self,
        executor: ExecutorInstanceId,
        key: u64,
        weight: &LazyWeight,
        source: &dyn nxrt_ep_api::MmapRegionSource,
    ) -> Result<Option<PagedWeight>> {
        if let Some(residency) = self.residency.as_ref()
            && let Some(page) = residency
                .route_weight_page(executor, key, weight, self.device)
                .map_err(|error| {
                    EpError::KernelFailed(format!("routed bank page binding: {error}"))
                })?
        {
            return Ok(Some(page));
        }
        self.page_lazy_weight(key, weight, source)
    }

    /// Mint a routed-residency guard for a QMoE-family dispatch. Returns
    /// `Ok(None)` when offload is disabled (nothing pages lazily, so nothing
    /// needs a guard against a resize the executor's default path never
    /// initiates); when offload is enabled this always proves whole-bank
    /// for shipped CUDA fused-routing kernels: they expose no host snapshot
    /// before weight consumption. CPU scoped routed programs can request an
    /// exact set, but that capability does not authorize a CUDA kernel that
    /// internally reroutes. See [`nxrt_ep_api::prove_routed_residency`].
    fn acquire_routed_residency(
        &self,
        _key: u64,
        requirement: nxrt_ep_api::RoutedResidencyRequirement<'_>,
        catalog: &nxrt_ir::weight_layout::WeightRegionCatalog,
    ) -> Result<Option<Box<dyn nxrt_ep_api::RoutedResidencyGuardHandle>>> {
        let Some(residency) = self.residency.as_ref() else {
            return Ok(None);
        };
        let guard = residency.acquire_routed_residency(requirement, catalog);
        Ok(Some(
            Box::new(guard) as Box<dyn nxrt_ep_api::RoutedResidencyGuardHandle>
        ))
    }

    fn acquire_routed_residency_for_executor(
        &self,
        executor: ExecutorInstanceId,
        key: u64,
        requirement: nxrt_ep_api::RoutedResidencyRequirement<'_>,
        catalog: &nxrt_ir::weight_layout::WeightRegionCatalog,
    ) -> Result<Option<Box<dyn nxrt_ep_api::RoutedResidencyGuardHandle>>> {
        let Some(residency) = self.residency.as_ref() else {
            return Ok(None);
        };
        let Ok(value) = u32::try_from(key) else {
            return Err(EpError::KernelFailed(format!(
                "routed residency key {key} does not fit ValueId"
            )));
        };
        let Some(health) = residency.route_reservation_health(executor, ValueId(value)) else {
            return self.acquire_routed_residency(key, requirement, catalog);
        };
        let guard = residency
            .acquire_route_reservation_use(
                executor,
                self.device.index,
                requirement,
                catalog,
                health,
            )
            .map_err(|reason| {
                EpError::KernelFailed(format!(
                    "cuda_ep: executor {} CUDA:{} cannot acquire route-bank dispatch lease for \
                     value {value}: {reason}",
                    executor.get(),
                    self.device.index
                ))
            })?;
        Ok(Some(
            Box::new(guard) as Box<dyn nxrt_ep_api::RoutedResidencyGuardHandle>
        ))
    }

    /// Start an ahead-of-need transfer for a lazy weight the executor's
    /// look-ahead has named (issue #82 cycle 7). `Ok(true)` only when a
    /// `BlockQuantizedMoE` transfer was genuinely started asynchronously and
    /// still needs a later [`Self::page_lazy_weight`] call for the same `key`
    /// to promote it; every other boundary (dense `MatMul`/`MatMulNBits`,
    /// `QMoE`) and every case this increment cannot prove safe returns
    /// `Ok(false)` unchanged, identical to this method not existing.
    fn prefetch_lazy_weight(
        &self,
        key: u64,
        weight: &LazyWeight,
        source: &dyn nxrt_ep_api::MmapRegionSource,
    ) -> Result<bool> {
        let Some(residency) = self.residency.as_ref() else {
            return Ok(false);
        };
        // Prefer the whole-layer prefill double buffer for eligible BQMoE
        // layers when it is enabled; a `Prefetched` route started an async fill
        // that a later `page_lazy_weight` for this key redeems, so it needs the
        // same later page call and reports `true`. Any decline (including the
        // default-off `Disabled`, which issues no CUDA work) falls through to
        // the byte-identical single-slot prefetch.
        match residency.prefill_pipeline_prefetch(key, weight, source) {
            PrefillRoute::Prefetched => return Ok(true),
            PrefillRoute::Declined(_reason) => {}
        }
        residency
            .prefetch_block_quantized_moe(key, weight, source)
            .map_err(|error| EpError::KernelFailed(format!("weight prefetch: {error}")))
    }

    fn prefetch_lazy_weight_for_executor(
        &self,
        executor: ExecutorInstanceId,
        key: u64,
        weight: &LazyWeight,
        source: &dyn nxrt_ep_api::MmapRegionSource,
    ) -> Result<bool> {
        if let Some(residency) = self.residency.as_ref()
            && let Ok(value) = u32::try_from(key)
            && residency
                .coarse_route_bank_reservation(executor, ValueId(value))
                .is_some()
        {
            return Ok(false);
        }
        self.prefetch_lazy_weight(key, weight, source)
    }

    fn initialize(&mut self, _config: &EpConfig) -> Result<()> {
        // The context, stream, and cuBLASLt handle are created eagerly in
        // `new`; binding here confirms the device is reachable on this thread.
        self.runtime.bind()?;
        self.initialized = true;
        Ok(())
    }

    /// Stop accepting provider-owned work and retire what this provider holds.
    ///
    /// This deliberately does **not** wait and does not synchronize the device:
    ///
    /// * new provider-owned work is refused (`closed`), and the queue stops
    ///   accepting new requests;
    /// * device residency is dropped, so every weight page it held enqueues its
    ///   release behind the stream fences recorded at that moment;
    /// * releases already accepted keep running afterwards, because the queue,
    ///   the CUDA context, and both streams are pinned by the queue's own worker
    ///   and by the binding's provider-context resource.
    ///
    /// Ownership that was already observed as retained is reported here rather
    /// than being silently dropped: a caller that shuts down with quarantined
    /// device memory should see it.
    fn shutdown(&mut self) -> Result<()> {
        self.initialized = false;
        if self.allocation_domain.closed.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        // Drain any installed route-residency binding first, so the boundary
        // consumer is inert during teardown and the producer source/residency
        // handles it held are released before residency retirement.
        self.drain_all_route_residency();
        // Retire residency so every page it holds enqueues its release behind
        // the stream fences recorded at this moment. Releases already accepted
        // finish afterwards, because the queue's worker, the binding's
        // provider-context pin, and each request's own pins keep the CUDA
        // context and streams alive.
        self.retire_residency();
        self.arm_memory_cleanup();
        // The queue is told to close *once drained*, not now: releases of memory
        // this provider already issued are ownership it is obliged to settle,
        // and settling them is what tears down the allocator and its
        // reservations — which produces the last piece of work the queue must
        // accept.
        self.allocation_domain.release_queue.close_after_drain();
        // One non-blocking sweep, so a release whose fences are already complete
        // is reflected in the report below instead of looking pending.
        self.allocation_domain.release_queue.poll();
        self.report_release_state("shutdown");
        Ok(())
    }

    fn retains_model_function(
        &self,
        node: &Node,
        opset: u64,
        dtypes: &[DataType],
        function: &nxrt_ir::onnx::FunctionProto,
        _has_local_calls: bool,
    ) -> bool {
        if let Some(spec) = nxrt_ir::gguf_functions::parse_for_function(node, function) {
            let specialized = specialize_cuda_gguf_op(node, spec, self.packed_arithmetic_policy());
            let spec_opset = specialized_opset(&specialized);
            return self
                .supports_op(&specialized, spec_opset, &[], dtypes, &[])
                .is_supported();
        }
        self.supports_op(node, opset, &[], dtypes, &[])
            .is_supported()
    }

    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        if let Some((specialized, spec_opset)) = self.specialized_gguf_node(op) {
            return self.supports_op(&specialized, spec_opset, shapes, input_dtypes, layouts);
        }
        // Keyed on (op_type, domain, opset) via the registry, the same single
        // source of truth the CPU EP uses.
        let Some(factory) = self.registry.lookup(&op.op_type, op.domain(), opset) else {
            let domain = if op.domain().is_empty() {
                "ai.onnx"
            } else {
                op.domain()
            };
            if let Some(since) = self
                .registry
                .earliest_since_version(&op.op_type, op.domain())
            {
                deny!(
                    "no handler for {}::{} at opset {} — this EP registers {} since opset {} (or: add a claim+handler)",
                    domain,
                    op.op_type,
                    opset,
                    op.op_type,
                    since
                );
            }
            deny!(
                "no handler for {}::{} at opset {} — add a claim+handler",
                domain,
                op.op_type,
                opset
            );
        };
        if let Some(reason) = factory.unsupported_reason(op, opset, shapes, input_dtypes) {
            return KernelMatch::unsupported(reason);
        }
        if op.is_default_domain()
            && op.op_type == "Transpose"
            && let Some(&dtype) = input_dtypes.first()
            && let Err(reason) = nxrt_ir::transpose::validate_dtype(dtype, opset)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = nxrt_ep_api::random::unsupported_reason(op, opset, input_dtypes) {
            return KernelMatch::unsupported(reason);
        }
        if nxrt_ep_api::random::is_native_only(&op.op_type, op.domain())
            && input_dtypes.first() == Some(&DataType::String)
        {
            deny!(
                "{}: managed string tensors have no CUDA representation; use a native CPU session or supply a numeric tensor with the same shape",
                op.op_type
            );
        }
        if let Some(reason) =
            nxrt_ep_api::packed_routed::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = input_dtypes.first().and_then(|&dtype| {
            nxrt_ir::trig::bf16_unsupported_reason(&op.op_type, op.domain(), opset, dtype)
        }) {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            nxrt_ep_api::standard_math::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = nxrt_ep_api::det::unsupported_reason(op, opset, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            nxrt_ep_api::standard_activation::unsupported_reason(op, opset, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            nxrt_ep_api::mean_variance_normalization::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            nxrt_ir::roi_align::unsupported_reason(op, opset, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = nxrt_ep_api::gemm::unsupported_reason(
            op,
            opset,
            shapes,
            input_dtypes,
            crate::kernels::gemm::DTYPES,
        ) {
            return KernelMatch::unsupported(reason);
        }
        if matches!(op.op_type.as_str(), "FusedMatMulBias" | "FusedGemm")
            && matches!(op.domain(), "com.microsoft" | CUDA_DOMAIN)
        {
            if op.domain() == CUDA_DOMAIN && input_dtypes != [DataType::Float32; 3] {
                deny!(
                    "{}: recovered CUDA GEMM epilogues require three Float32 inputs, got {input_dtypes:?}; keep narrow inputs on standard ONNX MatMul and Add",
                    op.op_type
                );
            }
            if let Some(reason) = crate::kernels::fused_gemm::unsupported_reason(op, shapes) {
                return KernelMatch::unsupported(reason);
            }
        }
        if op.op_type == "Einsum"
            && (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Some(reason) = if self.native_einsum_dtype_extensions {
                crate::kernels::einsum::unsupported_reason_for_native_opset(
                    op,
                    opset,
                    shapes,
                    input_dtypes,
                    layouts,
                )
            } else {
                crate::kernels::einsum::unsupported_reason_for_opset(
                    op,
                    opset,
                    shapes,
                    input_dtypes,
                    layouts,
                )
            }
        {
            return KernelMatch::unsupported(reason);
        }
        if let Err(error) = self.validate_execution_surface(op, opset) {
            return KernelMatch::unsupported(error.to_string());
        }
        if op.op_type == "DFT"
            && (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Some(reason) =
                crate::kernels::dft::unsupported_reason(op, opset, shapes, input_dtypes, layouts)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "STFT"
            && (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Some(reason) =
                crate::kernels::stft::unsupported_reason(op, shapes, input_dtypes, layouts)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "Unique"
            && (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Some(reason) = crate::kernels::unique::unsupported_reason(
                op,
                opset,
                shapes,
                input_dtypes,
                layouts,
                self.runtime.capabilities(),
            )
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "NonMaxSuppression"
            && (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Some(reason) = crate::kernels::non_max_suppression::unsupported_reason(
                op,
                shapes,
                input_dtypes,
                layouts,
            )
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "BlockQuantizedMatMul"
            && op.domain() == nxrt_ir::RUNTIME_DOMAIN
            && let Some(reason) = crate::kernels::block_quantized_matmul::unsupported_reason(op)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "BlockQuantizedMoE"
            && op.domain() == nxrt_ir::RUNTIME_DOMAIN
            && let Some(reason) =
                crate::kernels::block_quantized_moe::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "CompressedSparseAttention"
            && op.domain() == nxrt_ir::RUNTIME_DOMAIN
            && let Some(reason) = crate::kernels::compressed_sparse_attention::unsupported_reason(
                op,
                shapes,
                input_dtypes,
            )
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "KvCacheCapacityAppend"
            && op.domain() == nxrt_ir::RUNTIME_DOMAIN
            && let Some(reason) =
                crate::kernels::kv_cache_capacity_append::unsupported_reason(shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "IndexShare"
            && op.domain() == nxrt_ir::RUNTIME_DOMAIN
            && let Some(reason) =
                crate::kernels::index_share::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "DsaIndexSelect"
            && op.domain() == nxrt_ir::RUNTIME_DOMAIN
            && let Some(reason) =
                crate::kernels::dsa_index_select::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "PackedVarlenAttention"
            && op.domain() == nxrt_ir::RUNTIME_DOMAIN
            && let Some(reason) =
                crate::kernels::packed_varlen_attention::unsupported_reason(op, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "VarlenAttention"
            && op.domain() == nxrt_ir::RUNTIME_DOMAIN
            && let Some(reason) =
                crate::kernels::varlen_attention::unsupported_reason(op, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "QMoE"
            && op.domain() == "com.microsoft"
            && let Some(reason) = crate::kernels::qmoe::unsupported_reason(op)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == nxrt_ir::quantized_grouped::PACKED_OP
            && op.domain() == nxrt_ir::RUNTIME_DOMAIN
        {
            // Claim and kernel creation share one arithmetic gate, so an
            // integer grouped projection is declined at placement instead of
            // failing after assignment.
            if let Err(error) = crate::kernels::validate_packed_arithmetic(op) {
                return KernelMatch::unsupported(error.to_string());
            }
            if nxrt_ir::quantized_grouped::skips_negative_one(op) {
                return KernelMatch::unsupported(
                    "CUDA PackedGroupedMatMul does not implement negative-one skipped routes; use the opset-29 model-local lowering",
                );
            }
            match nxrt_ir::dequantize_packed::Metadata::from_node(op) {
                Err(detail) => {
                    return KernelMatch::unsupported(format!("CUDA PackedGroupedMatMul: {detail}"));
                }
                Ok(meta) if meta.dtype() != DataType::Float32 => {
                    return KernelMatch::unsupported(format!(
                        "CUDA PackedGroupedMatMul requires FLOAT output_dtype, got {:?}; use the opset-29 model-local lowering",
                        meta.dtype()
                    ));
                }
                Ok(_) => {}
            }
            if let Some(rank) = shapes.first().map(|shape| shape.len())
                && rank != 0
                && rank != 2
            {
                return KernelMatch::unsupported(format!(
                    "CUDA PackedGroupedMatMul requires a rank-2 [M, K] activation, got rank {rank}; per-slot activations use the opset-29 model-local lowering"
                ));
            }
            if input_dtypes
                .first()
                .is_some_and(|&dt| dt != DataType::Undefined && dt != DataType::Float32)
            {
                return KernelMatch::unsupported(
                    "CUDA PackedGroupedMatMul requires FLOAT activation; use the opset-29 model-local lowering",
                );
            }
        }
        if op.op_type == "GroupQueryAttention"
            && op.domain() == "com.microsoft"
            && let Some(reason) = crate::kernels::group_query_attention::unsupported_reason(op)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "MultiHeadAttention"
            && op.domain() == "com.microsoft"
            && let Some(reason) =
                crate::kernels::multi_head_attention::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "GatherBlockQuantized"
            && op.domain() == "com.microsoft"
            && let Some(reason) =
                crate::kernels::gather_block_quantized::unsupported_reason(op, shapes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "CausalConvWithState"
            && (op.is_default_domain() || op.domain() == "com.microsoft")
            && let Some(reason) =
                crate::kernels::causal_conv_with_state::unsupported_reason(op, opset, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "LinearAttention"
            && matches!(op.domain(), "" | "ai.onnx" | "com.microsoft")
            && let Some(reason) =
                crate::kernels::linear_attention::unsupported_reason(op, opset, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "Attention"
            && (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Some(reason) = crate::kernels::standard_attention::unsupported_reason(
                op,
                opset,
                input_dtypes,
                shapes.first().map(|shape| shape.len()),
            )
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "RotaryEmbedding"
            && matches!(op.domain(), "" | "ai.onnx" | "com.microsoft")
            && let Some(reason) = crate::kernels::rotary_embedding::unsupported_reason(
                op.domain() == "com.microsoft",
                input_dtypes,
            )
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "DeformConv"
            && (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Some(reason) =
                crate::kernels::deform_conv::unsupported_reason(op, opset, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "MaxRoiPool"
            && (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Err(reason) =
                nxrt_ir::max_roi_pool::validate_claim(op, opset, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(format!("MaxRoiPool: {reason}"));
        }
        if (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Some(reason) = crate::kernels::standard_claims::unsupported_reason_at_opset(
                op,
                opset,
                shapes,
                input_dtypes,
                self.conv_transpose_contract,
            )
        {
            return KernelMatch::unsupported(reason);
        }
        if matches!(
            op.op_type.as_str(),
            "Equal" | "Greater" | "Less" | "GreaterOrEqual" | "LessOrEqual"
        ) && (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Some(reason) =
                crate::kernels::pointwise::comparison_unsupported_reason(&op.op_type, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if matches!(op.op_type.as_str(), "IsInf" | "IsNaN")
            && (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Some(reason) =
                crate::kernels::unary_predicate::unsupported_reason(op, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = nxrt_ep_api::negative_log_likelihood_loss::unsupported_reason(
            op,
            opset,
            shapes,
            input_dtypes,
        ) {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "PRelu"
            && (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Some(reason) = crate::kernels::prelu::unsupported_reason(op, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if matches!(
            op.op_type.as_str(),
            "BitwiseAnd" | "BitwiseOr" | "BitwiseXor" | "BitwiseNot" | "BitShift"
        ) && (op.domain().is_empty() || op.domain() == "ai.onnx")
            && let Some(reason) =
                crate::kernels::bitwise::unsupported_reason(&op.op_type, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "PagedAttention"
            && op.domain() == "com.microsoft"
            && let Some(reason) =
                crate::kernels::paged_attention::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        let output_layouts = vec![TensorLayout::contiguous(); op.outputs().len()];
        // Report *structure only*, never a machine rate (issue #995). The old
        // `Cost::new(elems*0.01, elems*0.01, 0.0).with_launch_us(10.0)
        // .with_bytes_moved(elems*4)` fabricated three machine constants — a
        // GPU-is-100×-faster-per-element ratio, a 10 µs launch latency, and an
        // f32 byte count (wrong by 8× for the int4 weights that dominate
        // decode) — none of which an EP can know portably. The EP knows only
        // the honest byte traffic from the real dtypes and shapes; the host's
        // bandwidth, FLOP/s, and launch latency are supplied by the placement
        // cost model (`nxrt-cost-model`) from measured rates. Time
        // components are therefore left zero here.
        let bytes_moved = structural_input_bytes(shapes, input_dtypes);
        let cost = Cost::ZERO.with_bytes_moved(bytes_moved);
        KernelMatch::Supported {
            workspace_planning: self
                .registry
                .workspace_planning(&op.op_type, op.domain(), opset)
                .expect("supported kernel has a versioned registration"),
            cost,
            required_input_layouts: match (op.domain(), op.op_type.as_str()) {
                (nxrt_ir::RUNTIME_DOMAIN, nxrt_ir::routed_moe::softmax_first::OP) => {
                    Some(vec![TensorLayout::contiguous(); op.inputs().len()])
                }
                (_, nxrt_ep_api::mean_variance_normalization::OP) => {
                    Some(vec![TensorLayout::contiguous()])
                }
                _ => None,
            },
            output_layouts,
        }
    }

    fn create_node_run_state(
        &self,
        op: &Node,
        opset: u64,
    ) -> Result<Option<Box<dyn nxrt_ep_api::NodeRunState>>> {
        let specialized = self.specialized_gguf_node(op);
        let (op, opset) = specialized
            .as_ref()
            .map_or((op, opset), |(node, version)| (node, *version));
        self.with_registered_factory(op, opset, |factory, node| {
            factory.create_node_run_state(node)
        })
    }

    fn weight_delivery(&self, node: &Node, opset: u64) -> nxrt_ep_api::NodeWeightDelivery {
        if let Some((specialized, spec_opset)) = self.specialized_gguf_node(node) {
            return self.weight_delivery(&specialized, spec_opset);
        }
        self.registry
            .lookup(&node.op_type, node.domain(), opset)
            .map_or(nxrt_ep_api::NodeWeightDelivery::Resident, |factory| {
                factory.weight_delivery(node)
            })
    }

    fn expert_bank_metadata(
        &self,
        graph: &nxrt_ir::Graph,
        node: &Node,
    ) -> Result<Vec<nxrt_ep_api::ExpertBankMetadata>> {
        if let Some((specialized, spec_opset)) = self.specialized_gguf_node(node) {
            let Some(factory) =
                self.registry
                    .lookup(&specialized.op_type, specialized.domain(), spec_opset)
            else {
                return Ok(Vec::new());
            };
            return factory.expert_bank_metadata(graph, &specialized);
        }
        let Some(opset) = graph.effective_opset(node) else {
            return Ok(Vec::new());
        };
        let Some(factory) = self.registry.lookup(&node.op_type, node.domain(), opset) else {
            return Ok(Vec::new());
        };
        factory.expert_bank_metadata(graph, node)
    }

    fn get_kernel(&self, op: &Node, shapes: &[Vec<usize>], opset: u64) -> Result<Box<dyn Kernel>> {
        if let Some((specialized, spec_opset)) = self.specialized_gguf_node(op) {
            return self.get_kernel(&specialized, shapes, spec_opset);
        }
        if self.executor_kernel_scope(op) == ExecutorKernelScope::Required {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: {}::{} requires a session-owned executor lifecycle because route \
                 residency is enabled; compile it through an nxrt-session executor so all \
                 kernels use the same provider generation",
                if op.domain().is_empty() {
                    "ai.onnx"
                } else {
                    op.domain()
                },
                op.op_type,
            )));
        }
        self.create_registered_kernel(op, shapes, opset)
    }

    fn claim_graph(&self, graph: &Graph) -> Result<Vec<NodeId>> {
        if matches!(
            self.conv_transpose_contract,
            ConvTransposeContract::OrtPlugin
        ) {
            return Ok(Vec::new());
        }
        for node in graph.nodes().values() {
            if PackedProjectionBiasRewrite::matches_identity(node) {
                PackedProjectionBiasRewrite::validate_graph(graph, node)?;
            }
        }
        // Private rewrites have no shared shape rules. Dispatch unresolved
        // outputs through the kernel's metadata sizing hook.
        Ok(graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                if !StandaloneCudaRewrite::matches(node) {
                    return None;
                }
                let packed_bias = PackedProjectionBiasRewrite::matches_identity(node);
                if !packed_bias
                    && node.output_values().all(|value| {
                        graph
                            .value(value)
                            .tensor_shape()
                            .is_some_and(|shape| shape.iter().all(|dim| dim.is_static()))
                    })
                {
                    return None;
                }
                let opset = graph.effective_opset(node)?;
                let (shapes, dtypes): (Vec<_>, Vec<_>) = node
                    .input_values()
                    .map(|id| {
                        let value = graph.value(id);
                        (value.shape().to_vec(), value.dtype())
                    })
                    .unzip();
                self.supports_op(node, opset, &shapes, &dtypes, &[])
                    .is_supported()
                    .then_some(id)
            })
            .collect())
    }

    fn get_graph_kernel(
        &self,
        request: nxrt_ep_api::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        StandaloneCudaRewrite::validate(request.node)?;
        if !StandaloneCudaRewrite::matches(request.node) {
            return Err(EpError::NoEpForOp {
                domain: request.node.domain().to_owned(),
                op_type: request.node.op_type.clone(),
                opset,
            });
        }
        if !request
            .graph
            .try_node(request.node.id())
            .is_some_and(|node| std::ptr::eq(node, request.node))
            || request.inputs != request.node.inputs()
            || request.graph.effective_opset(request.node) != Some(opset)
        {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: {}::{} graph kernel must use the exact rewritten node, ordered inputs and opset from its preparation graph; rebuild the kernel from that graph",
                request.node.domain(),
                request.node.op_type,
            )));
        }
        if PackedProjectionBiasRewrite::matches_identity(request.node) {
            let bias_first =
                PackedProjectionBiasRewrite::validate_graph(request.graph, request.node)?;
            return self.with_registered_factory(request.node, opset, |_, node| {
                crate::kernels::block_quantized_matmul::BlockQuantizedMatMulFactory {
                    runtime: self.runtime().clone(),
                }
                .create_sealed_bias(node, bias_first)
            });
        }
        self.get_kernel(request.node, shapes, opset)
    }

    fn get_kernel_for_executor(
        &self,
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        if let Some((specialized, spec_opset)) = self.specialized_gguf_node(op) {
            return self.get_kernel_for_executor(
                provider,
                executor,
                generation,
                &specialized,
                shapes,
                spec_opset,
            );
        }
        self.validate_artifact_provider(provider, executor)?;
        self.route_telemetry_registry
            .with_executor_scope(executor, generation, || {
                self.create_registered_kernel(op, shapes, opset)
            })?
    }

    fn executor_kernel_scope(&self, op: &Node) -> ExecutorKernelScope {
        if self.route_residency_config == ExecutorRouteResidencyConfig::Enabled
            && nxrt_ep_api::LazyWeightBoundary::for_op(op.domain(), &op.op_type).is_some_and(
                |boundary| boundary.route_telemetry_producer_may_appear_after_compilation(),
            )
        {
            ExecutorKernelScope::Required
        } else {
            ExecutorKernelScope::Unscoped
        }
    }

    fn custom_passes(&self) -> Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> {
        let caps = self.runtime.capabilities();
        let target = match self.conv_transpose_contract {
            ConvTransposeContract::Standalone => CudaRewriteTarget::Standalone,
            ConvTransposeContract::OrtPlugin => CudaRewriteTarget::OrtPlugin,
        };
        let mut passes =
            cuda_optimization_passes(Some(caps), self.packed_arithmetic_policy().cloned(), target);
        if let Err(message) = &self.packed_arithmetic {
            passes.insert(
                0,
                Box::new(
                    nxrt_optimizer::quantized_matmul::InvalidPackedArithmeticPolicy(
                        message.clone(),
                    ),
                ),
            );
        }
        if self.registry.supports(
            nxrt_ir::routed_moe::softmax_first::OP,
            nxrt_ir::RUNTIME_DOMAIN,
            1,
        ) && caps.max_grid_dim_x() > 0
            && caps.max_threads_per_block()
                >= crate::kernels::affine_moe::MAX_ROUTES_PER_TOKEN as u32
        {
            // Before other passes rewrite the explicit SiLU and identity casts.
            passes.insert(
                1,
                Box::new(nxrt_optimizer::routed_moe::softmax_first::Fusion::new(
                    crate::kernels::affine_moe::admits,
                )),
            );
        }
        passes
    }

    fn mapped_bytes_for_allocation(&self, bytes: usize, alignment: usize) -> Result<u64> {
        self.allocation_domain
            .mapped_bytes_for_allocation(bytes, alignment)
    }

    fn prepare_mapped_growth(
        &self,
        bytes: u64,
        role: MemoryRole,
    ) -> Result<Option<nxrt_memory_governor::MappedGrowthGrant>> {
        self.allocation_domain.prepare_mapped_growth(bytes, role)
    }

    fn allocate(&self, size: usize, alignment: usize) -> Result<DeviceBuffer> {
        self.allocation_domain
            .reject_injected_allocation_failure(size)?;
        if self.allocation_domain.dynamic_kv_weight_lending
            && let Some(arena) = self.allocation_domain.managed_vmm()
            && let Some(governor) = self.allocation_domain.governor.as_deref()
            && let Some(requester) =
                self.allocation_domain
                    .attribution
                    .allowance(mapped_attribution_role(
                        nxrt_memory_api::MemoryRole::Workspace { step_scoped: false },
                    ))
        {
            let virtual_backing =
                nxrt_memory_api::DeviceAllocator::as_virtual_backing(arena.as_ref())
                    .expect("managed_vmm requires VirtualBacking");
            let bytes = virtual_backing
                .mapped_bytes_for_allocation(size, alignment)
                .map_err(EpError::Memory)?;
            let grant = governor
                .prepare_mapped_growth(&requester, bytes)
                .map_err(EpError::Memory)?;
            return self.allocate_with_mapped_growth(size, alignment, grant);
        }
        let full = 0..size;
        self.allocate_committed(size, alignment, std::slice::from_ref(&full))
    }

    fn allocate_with_mapped_growth(
        &self,
        size: usize,
        alignment: usize,
        grant: nxrt_memory_governor::MappedGrowthGrant,
    ) -> Result<DeviceBuffer> {
        self.allocation_domain.allocate_with_mapped_growth_for_role(
            size,
            alignment,
            grant,
            MemoryRole::Workspace { step_scoped: false },
        )
    }

    fn workspace_pressure_registry(
        &self,
    ) -> Result<Option<nxrt_memory_governor::PressureRegistry>> {
        self.allocation_domain.memory_binding.authority.pressure_registry().map_err(|error| {
            EpError::KernelFailed(format!(
                "cuda_ep: workspace authority pressure registry is invalid: {error}; bind workspace backing and its pressure registry to the same physical authority"
            ))
        })
    }

    fn allocate_workspace(
        &self,
        capacity: nxrt_ep_api::CapacityRange,
        alignment: usize,
        role: MemoryRole,
    ) -> Result<WorkspaceAllocation> {
        let size = usize::try_from(capacity.minimum()).map_err(|_| {
            nxrt_ep_api::EpError::KernelFailed(format!(
                "workspace minimum {} exceeds usize; reduce workspace dimensions",
                capacity.minimum()
            ))
        })?;

        self.allocation_domain.require_allocation_outside_capture(
            &self.runtime,
            "allocate workspace",
            size,
            alignment,
        )?;
        Self::wait_for_workspace_release_barrier(
            &self.workspace_release_barrier,
            std::time::Duration::from_secs(30),
        )?;
        // Waiting may span a capture-state transition, so the common admission
        // rechecks the real stream before grants or allocation mutation.
        self.allocation_domain
            .allocate_governed(&self.runtime, size, alignment, role)
            .map(WorkspaceAllocation::new)
    }

    fn replace_workspace(
        &self,
        old: &mut Option<WorkspaceAllocation>,
        capacity: nxrt_ep_api::CapacityRange,
        alignment: usize,
        role: MemoryRole,
    ) -> Result<WorkspaceAllocation> {
        let size = usize::try_from(capacity.minimum()).map_err(|_| {
            nxrt_ep_api::EpError::KernelFailed(format!(
                "workspace minimum {} exceeds usize; reduce workspace dimensions",
                capacity.minimum()
            ))
        })?;

        self.allocation_domain.require_allocation_outside_capture(
            &self.runtime,
            "replace workspace",
            size,
            alignment,
        )?;
        if old.is_some() {
            self.sync()?;
        }
        if let Some(previous) = old.take() {
            self.deallocate_workspace(previous)?;
            Self::wait_for_workspace_release_barrier(
                &self.workspace_release_barrier,
                std::time::Duration::from_secs(30),
            )?;
        }
        self.allocate_workspace(capacity, alignment, role)
    }

    fn deallocate_workspace(&self, workspace: WorkspaceAllocation) -> Result<()> {
        let captured = self.workspace_release_barrier.capture(&workspace);
        let buffer = workspace.into_buffer();
        assert!(
            captured,
            "CUDA workspace must carry allocation-specific manager settlement"
        );
        self.deallocate(buffer)
    }

    fn allocate_committed(
        &self,
        size: usize,
        alignment: usize,
        committed_ranges: &[std::ops::Range<usize>],
    ) -> Result<DeviceBuffer> {
        self.allocation_domain.allocate_transaction(
            size,
            alignment,
            committed_ranges,
            MemoryRole::Workspace { step_scoped: false },
            false,
        )
    }

    fn commit_allocation_range(
        &self,
        buffer: &DeviceBuffer,
        offset: usize,
        bytes: usize,
    ) -> Result<()> {
        assert_eq!(
            buffer.device(),
            self.device,
            "cuda_ep: refusing to commit a buffer from device {:?}",
            buffer.device()
        );
        let Some(virtual_backing) = self
            .allocation_domain
            .bound_virtual_backing("committing an allocation range")?
        else {
            // Eager fallback: the whole allocation was already physically
            // backed, so there is no accounting-changing operation to perform.
            return Ok(());
        };
        // Bound capability call: the binding identity and the allocation
        // generation are validated before the concrete VMM commit runs, so a
        // foreign or stale buffer fails closed instead of committing over
        // whatever now occupies the address.
        let owner = self.bound_owner(buffer, "committing an allocation range")?;
        virtual_backing
            .commit_allocation_range(owner, offset, bytes)
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: could not commit range {offset}..{} of {} byte allocation on CUDA device {}: {error}",
                    offset.saturating_add(bytes),
                    buffer.len(),
                    self.device.index
                ))
            })
    }

    fn commit_allocation_ranges(&self, ranges: &[(&DeviceBuffer, usize, usize)]) -> Result<()> {
        assert_commit_buffer_devices(self.device, ranges);
        let Some(virtual_backing) = self
            .allocation_domain
            .bound_virtual_backing("committing allocation ranges")?
        else {
            // Same explicit eager fallback as the single-range operation.
            return Ok(());
        };
        let owners = ranges
            .iter()
            .map(|&(buffer, offset, bytes)| {
                Ok((
                    self.bound_owner(buffer, "committing allocation ranges")?,
                    offset,
                    bytes,
                ))
            })
            .collect::<Result<Vec<(&OwningAllocation, usize, usize)>>>()?;
        virtual_backing
            .commit_allocation_ranges(&owners)
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: could not commit {} binding range(s) atomically on CUDA device {}: {error}",
                    owners.len(),
                    self.device.index
                ))
            })
    }

    fn commit_allocation_ranges_with_mapped_growth(
        &self,
        ranges: &[(&DeviceBuffer, usize, usize)],
        grant: &mut nxrt_memory_governor::MappedGrowthGrant,
    ) -> Result<u64> {
        let Some(arena) = self.allocation_domain.managed_vmm() else {
            return Err(EpError::KernelFailed(
                "cuda_ep: mapped growth requires the construction-selected CUDA VMM allocator; \
                 injected allocators use their ordinary capability path"
                    .into(),
            ));
        };
        // The capacity-token commit is a specialized arena call, so the bound
        // owner is validated explicitly first: identity, generation, and live
        // record are all checked before any concrete VMM range is built.
        let virtual_backing = self
            .allocation_domain
            .bound_virtual_backing("committing allocation ranges with mapped growth")?;
        let raw = ranges
            .iter()
            .map(|&(buffer, offset, bytes)| {
                let owner =
                    self.bound_owner(buffer, "committing allocation ranges with mapped growth")?;
                if let Some(virtual_backing) = virtual_backing.as_ref() {
                    virtual_backing
                        .allocation_committed_bytes(owner)
                        .map_err(|error| {
                            manager_failure("cannot validate a mapped-growth commit range", error)
                        })?;
                }
                Ok(nxrt_memory_api::AllocationCommitRange {
                    ptr: owner.as_ptr(),
                    allocation_bytes: owner.len(),
                    align: owner.alignment(),
                    offset,
                    bytes,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        arena
            .commit_allocation_ranges_with_capacity(&raw, grant.physical_capacity())
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: could not commit {} binding range(s) atomically on CUDA device {}: {error}",
                    raw.len(),
                    self.device.index
                ))
            })
    }

    fn mapped_bytes_for_allocation_ranges(
        &self,
        ranges: &[(&DeviceBuffer, usize, usize)],
    ) -> Result<u64> {
        let Some(virtual_backing) = self.allocation_domain.memory().as_virtual_backing() else {
            return Ok(ranges.iter().fold(0_u64, |total, &(_, _, bytes)| {
                total.saturating_add(bytes as u64)
            }));
        };
        let raw = ranges
            .iter()
            .map(|&(buffer, offset, bytes)| {
                let owner = self.bound_owner(buffer, "querying mapped bytes for ranges")?;
                Ok(nxrt_memory_api::AllocationCommitRange {
                    ptr: owner.as_ptr(),
                    allocation_bytes: owner.len(),
                    align: owner.alignment(),
                    offset,
                    bytes,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        virtual_backing
            .mapped_bytes_for_allocation_ranges(&raw)
            .map_err(EpError::Memory)
    }

    /// Explicitly unmap part of a live allocation, before the caller proceeds.
    ///
    /// This is the one path that still waits, and it waits on **events**, not
    /// on the device: a completion event is recorded at the tail of the compute
    /// stream and one at the tail of the copy stream and only those two are
    /// awaited. Work submitted afterwards, other streams, and other contexts
    /// are unaffected. The wait is here because the caller asked for the range
    /// to be unmapped *now*; nothing on the deferred final-release path waits at
    /// all.
    ///
    /// The structured decommit outcome is then honoured exactly:
    ///
    /// * `Complete` — refund exactly the bytes the allocator unmapped;
    /// * `RolledBack` — refund nothing, because the mapping was restored;
    /// * `Quarantined` — refund only what the outcome reports as actually
    ///   unmapped, keep the residual charged, and fail hard.
    fn decommit_allocation_range(
        &self,
        buffer: &DeviceBuffer,
        offset: usize,
        bytes: usize,
    ) -> Result<u64> {
        assert_eq!(
            buffer.device(),
            self.device,
            "cuda_ep: refusing to decommit a buffer from device {:?}",
            buffer.device()
        );
        let Some(virtual_backing) = self
            .allocation_domain
            .bound_virtual_backing("decommitting a range")?
        else {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: allocator for CUDA device {} has no VirtualBacking capability; \
                 partial decommit is unsupported for eager allocations",
                self.device.index
            )));
        };
        let owner = self.bound_owner(buffer, "decommitting a range")?;
        self.wait_for_recorded_stream_tails("an explicit partial decommit")?;
        let Some(arena) = self.allocation_domain.managed_vmm() else {
            // An injected VirtualBacking has no structured decommit outcome;
            // its adapter already refuses on anything but a complete unmap.
            let unmapped = virtual_backing
                .decommit_allocation_range(owner, offset, bytes)
                .map_err(|error| {
                    EpError::KernelFailed(format!(
                        "cuda_ep: could not decommit range {offset}..{} of {} byte allocation on CUDA device {}: {error}",
                        offset.saturating_add(bytes),
                        buffer.len(),
                        self.device.index
                    ))
                })?;
            self.allocation_domain
                .refund_canonical_mapped_zone(unmapped);
            return Ok(unmapped);
        };
        // Validate the generation through the bound capability before the
        // concrete arena call, so a stale or foreign buffer cannot reach the
        // VMM at all.
        virtual_backing
            .allocation_committed_bytes(owner)
            .map_err(|error| manager_failure("cannot validate a decommit range", error))?;
        let outcome = arena
            .decommit_allocation_range_outcome(owner.as_ptr(), owner.len(), offset, bytes)
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: could not decommit range {offset}..{} of {} byte allocation on CUDA device {}: {error}",
                    offset.saturating_add(bytes),
                    buffer.len(),
                    self.device.index
                ))
            })?;
        match outcome {
            crate::vmm_allocator::DecommitOutcome::Complete { accounting } => {
                self.allocation_domain
                    .refund_canonical_mapped_zone(accounting.unmapped_bytes);
                Ok(accounting.unmapped_bytes)
            }
            crate::vmm_allocator::DecommitOutcome::RolledBack { reason } => {
                // The mapping was restored, so nothing is refunded and the
                // allocation is exactly as usable as it was.
                Err(EpError::KernelFailed(format!(
                    "cuda_ep: decommit of {offset}..{} was refused and the original mapping was \
                     restored, so the allocation is unchanged and still usable: {reason}",
                    offset.saturating_add(bytes)
                )))
            }
            crate::vmm_allocator::DecommitOutcome::Quarantined {
                accounting,
                residual,
                reason,
            } => {
                // Refund only what the outcome reports as actually unmapped;
                // the residual stays charged because it is still owned.
                self.allocation_domain
                    .refund_canonical_mapped_zone(accounting.unmapped_bytes);
                Err(EpError::KernelFailed(format!(
                    "cuda_ep: decommit of {offset}..{} could not be rolled back; the whole \
                     allocation at {:#x} is quarantined with {} byte(s) of physical ownership \
                     retained after {} byte(s) were actually unmapped, and can no longer be used \
                     or released: {reason}",
                    offset.saturating_add(bytes),
                    residual.address,
                    residual.retained_bytes,
                    accounting.unmapped_bytes,
                )))
            }
        }
    }

    fn allocation_committed_bytes(&self, buffer: &DeviceBuffer) -> usize {
        let Some(owner) = buffer.bound_owner() else {
            return buffer.len();
        };
        match self
            .allocation_domain
            .bound_virtual_backing("querying committed bytes")
        {
            Ok(Some(virtual_backing)) => virtual_backing
                .allocation_committed_bytes(owner)
                .unwrap_or(buffer.len()),
            _ => buffer.len(),
        }
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
        self.deallocate_with_unmapped(buffer).map(|_| ())
    }

    /// Hand final ownership to the deferred queue, ordered after both streams.
    ///
    /// The returned byte count is `0`, and that is the truthful answer: at the
    /// moment this returns, **nothing has been unmapped**. The physical release
    /// happens later, once the compute and copy completion events recorded here
    /// have both been observed, and the mapped-attribution refund is applied
    /// from that release's actual structured outcome by the queue's accounting
    /// observer. Callers that need the refund must observe it (see
    /// [`CudaExecutionProvider::deferred_release_stats`]) rather than reading it
    /// from this legacy return value.
    fn deallocate_with_unmapped(&self, buffer: DeviceBuffer) -> Result<u64> {
        assert_eq!(
            buffer.device(),
            self.device,
            "cuda_ep: refusing to deallocate a buffer from device {:?}",
            buffer.device()
        );
        // Borrowed buffers alias memory owned elsewhere and must never be
        // cuMemFree'd. CUDA does not yet produce borrowed buffers, but keep the
        // invariant sound so one can never be freed here.
        if buffer.is_borrowed() {
            return Ok(0);
        }
        // This address is about to stop naming this weight. Anything derived
        // from it and keyed by it has to go now, before the allocator can hand
        // the address to the next weight of the same size and let its key match
        // (#1726). Doing it here, rather than at an agreed point in teardown,
        // is what makes it precise -- entries for *other* live executors on
        // this shared provider are untouched, and one of those may have the
        // interleaved pointer baked into a captured graph.
        self.runtime
            .invalidate_interleaved_for(crate::runtime::cuptr(buffer.as_ptr()), buffer.len());
        self.allocation_domain.retire_owned(buffer).map(|()| 0)
    }

    fn wait_for_deferred_releases(&self) -> Result<()> {
        // `deallocate` recorded completion events at both stream tails before
        // enqueueing ownership. Wait on those structured fences; do not add an
        // unrelated stream/device synchronization at teardown.
        if !self
            .allocation_domain
            .release_queue
            .wait_until_idle(std::time::Duration::from_secs(30))
        {
            let stats = self.allocation_domain.release_queue.stats();
            record_allocator_release_observation(stats);
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: timed out waiting for deferred allocator releases to settle: {stats:?}"
            )));
        }
        let stats = self.allocation_domain.release_queue.stats();
        record_allocator_release_observation(stats);
        if stats.quarantined != 0 || stats.retained != 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: deferred allocator release reached idle with {} quarantined release(s) \
                 and {} retained ownership record(s); device memory remains owned",
                stats.quarantined, stats.retained
            )));
        }
        Ok(())
    }

    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<()> {
        assert_eq!(
            src.device(),
            self.device,
            "cuda_ep::copy: foreign src buffer"
        );
        assert_eq!(
            dst.device(),
            self.device,
            "cuda_ep::copy: foreign dst buffer"
        );
        if size > src.len() || size > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep::copy: size {size} exceeds src {} or dst {}",
                src.len(),
                dst.len()
            )));
        }
        if size == 0 {
            return Ok(());
        }
        let src_p = cuptr(src.as_ptr());
        let dst_p = cuptr(dst.as_mut_ptr());
        // SAFETY: both endpoints are live device allocations of >= `size` bytes
        // (checked) on this EP's device; `dst` is `&mut` so it cannot alias `src`.
        unsafe { self.runtime.dtod(src_p, dst_p, size) }
    }

    fn copy_async(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<Fence> {
        assert_eq!(
            dst.device(),
            self.device,
            "cuda_ep::copy_async: foreign dst buffer"
        );
        if size > dst.len() || size > src.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep::copy_async: size {size} exceeds src {} or dst {}",
                src.len(),
                dst.len()
            )));
        }
        if size == 0 {
            return Ok(Fence::signalled());
        }
        let dst_p = cuptr(dst.as_mut_ptr());
        if src.device().is_host_accessible() {
            // Host → device weight prefetch: the real Phase-4 overlap path. The
            // copy is enqueued on the dedicated transfer stream and the returned
            // fence names its completion event.
            // SAFETY: a host-accessible src buffer exposes a dereferenceable host
            // pointer to at least `size` bytes (checked); the async copy keeps
            // reading `src` until the transfer stream completes, which the caller
            // orders via `wait_fence` before mutating or freeing `src`.
            let host = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), size) };
            // SAFETY: `dst` is a live device allocation of >= `size` bytes.
            unsafe { self.runtime.htod_async(host, dst_p) }?;
        } else {
            assert_eq!(
                src.device(),
                self.device,
                "cuda_ep::copy_async: foreign device src buffer"
            );
            let src_p = cuptr(src.as_ptr());
            // SAFETY: both endpoints are live device allocations of >= `size`
            // bytes (checked) on this EP's device; `dst` is `&mut` so it cannot
            // alias `src`. The transfer-stream copy is ordered via the fence.
            unsafe { self.runtime.dtod_async_on_copy_stream(src_p, dst_p, size) }?;
        }
        let fence_id = self.runtime.record_copy_fence()?;
        Ok(Fence::new(fence_id))
    }

    fn wait_fence(&self, fence: &Fence) -> Result<()> {
        // Order the compute stream after the prefetch transfer: a stream-ordered,
        // non host-blocking cross-stream wait so the next kernel reads the fully
        // transferred bytes. An already-signalled fence is a no-op.
        self.runtime.compute_wait_fence(fence.id)
    }

    fn record_compute_fence(&self) -> Result<Fence> {
        // Record a completion event over the compute stream so a later reuse
        // prefetch (via `copy_wait_fence`) waits for this consumer to finish
        // reading a double-buffer slot before overwriting it (WAR ordering).
        let fence_id = self.runtime.record_compute_fence()?;
        Ok(Fence::new(fence_id))
    }

    fn copy_wait_fence(&self, fence: &Fence) -> Result<()> {
        // Order the transfer stream after the prior consumer's compute: a
        // stream-ordered, non host-blocking cross-stream wait so a reuse prefetch
        // never clobbers a staging buffer mid-read. Already-signalled is a no-op.
        self.runtime.copy_wait_fence(fence.id)
    }

    fn device_argmax_supported(&self) -> bool {
        true
    }

    fn device_argmax(
        &self,
        logits: &DeviceBuffer,
        elements: usize,
        batch: usize,
        dtype: DataType,
        result: &mut DeviceBuffer,
        tie_break: nxrt_ep_api::ArgmaxTieBreak,
    ) -> Result<()> {
        crate::kernels::device_argmax::launch(
            &self.runtime,
            logits,
            elements,
            batch,
            dtype,
            result,
            tie_break.select_last_index(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn device_token_writer(
        &self,
        result: &DeviceBuffer,
        input_ids: &DeviceBuffer,
        position_ids: &DeviceBuffer,
        attention_mask: &DeviceBuffer,
        scratch: &DeviceBuffer,
        capacity: usize,
        next_position: i64,
        mask_len: usize,
        write_position: bool,
        step: u32,
    ) -> Result<()> {
        crate::kernels::device_token_writer::launch(
            &self.runtime,
            result,
            input_ids,
            position_ids,
            attention_mask,
            scratch,
            capacity,
            next_position,
            mask_len,
            write_position,
            step,
        )
    }

    fn copy_from_host(&self, src: &[u8], dst: &mut DeviceBuffer) -> Result<()> {
        assert_eq!(
            dst.device(),
            self.device,
            "cuda_ep::copy_from_host: foreign dst buffer"
        );
        if src.len() > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep::copy_from_host: source {} bytes exceeds dst {}",
                src.len(),
                dst.len()
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `dst` is a live allocation on this CUDA device with enough
        // capacity (checked above), and the synchronous copy completes here.
        unsafe { self.runtime.htod(src, cuptr(dst.as_mut_ptr())) }
    }

    fn copy_from_host_at(
        &self,
        src: &[u8],
        dst: &mut DeviceBuffer,
        byte_offset: usize,
    ) -> Result<()> {
        assert_eq!(
            dst.device(),
            self.device,
            "cuda_ep::copy_from_host_at: foreign dst buffer"
        );
        let end = byte_offset.checked_add(src.len()).ok_or_else(|| {
            EpError::KernelFailed("cuda_ep::copy_from_host_at: upload range overflows".into())
        })?;
        if end > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep::copy_from_host_at: range {byte_offset}..{end} exceeds dst {}",
                dst.len()
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        let ptr = cuptr(dst.as_mut_ptr())
            .checked_add(byte_offset as u64)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep::copy_from_host_at: device pointer offset overflows".into(),
                )
            })?;
        // SAFETY: `ptr` names the checked byte range within `dst`, and the
        // synchronous copy completes before this method returns.
        unsafe { self.runtime.htod(src, ptr) }
    }

    fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> Result<()> {
        let len = dst.len();
        // SAFETY: `MaybeUninit<u8>` is `repr(transparent)` over `u8`, and
        // `copy_to_host_uninit` overwrites every byte of `dst` on success.
        let uninit = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<std::mem::MaybeUninit<u8>>(),
                len,
            )
        };
        self.copy_to_host_uninit(src, uninit)
    }

    fn copy_to_host_uninit(
        &self,
        src: &DeviceBuffer,
        dst: &mut [std::mem::MaybeUninit<u8>],
    ) -> Result<()> {
        assert_eq!(
            src.device(),
            self.device,
            "cuda_ep::copy_to_host: foreign src buffer"
        );
        if dst.len() > src.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep::copy_to_host: destination {} bytes exceeds src {}",
                dst.len(),
                src.len()
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `src` is a live allocation on this CUDA device with enough
        // readable bytes (checked above); `dtoh_uninit` synchronizes and writes
        // every byte of `dst` directly without an extra host zero-fill pass.
        unsafe { self.runtime.dtoh_uninit(dst, cuptr(src.as_ptr())) }
    }

    fn copy_device_to_device(
        &self,
        src: &DeviceBuffer,
        src_offset: usize,
        dst: &mut DeviceBuffer,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        assert_eq!(
            src.device(),
            self.device,
            "cuda_ep::copy_device_to_device: foreign src buffer"
        );
        assert_eq!(
            dst.device(),
            self.device,
            "cuda_ep::copy_device_to_device: foreign dst buffer"
        );
        if bytes == 0 {
            return Ok(());
        }
        let src_end = src_offset.checked_add(bytes).ok_or_else(|| {
            EpError::KernelFailed("cuda_ep::copy_device_to_device: src range overflows".into())
        })?;
        if src_end > src.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep::copy_device_to_device: src range {src_offset}..{src_end} exceeds {}",
                src.len()
            )));
        }
        let dst_end = dst_offset.checked_add(bytes).ok_or_else(|| {
            EpError::KernelFailed("cuda_ep::copy_device_to_device: dst range overflows".into())
        })?;
        if dst_end > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep::copy_device_to_device: dst range {dst_offset}..{dst_end} exceeds {}",
                dst.len()
            )));
        }
        let src_ptr = cuptr(src.as_ptr())
            .checked_add(src_offset as u64)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep::copy_device_to_device: src pointer offset overflows".into(),
                )
            })?;
        let dst_ptr = cuptr(dst.as_mut_ptr())
            .checked_add(dst_offset as u64)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep::copy_device_to_device: dst pointer offset overflows".into(),
                )
            })?;
        // SAFETY: both pointers name checked byte ranges within live device
        // allocations that outlive the enqueued copy; the copy is ordered on the
        // EP stream against the surrounding forward passes that read/write them.
        unsafe { self.runtime.dtod_async(src_ptr, dst_ptr, bytes) }
    }

    fn begin_device_graph_capture(&self, kernels: &[&dyn Kernel]) -> Result<()> {
        self.runtime.begin_graph_capture(kernels)
    }

    fn end_device_graph_capture(&self) -> Result<()> {
        self.runtime.end_graph_capture()
    }

    fn abort_device_graph_capture(&self) -> Result<()> {
        self.runtime.abort_graph_capture()
    }

    fn replay_device_graph(&self) -> Result<()> {
        self.runtime.replay_graph()
    }

    fn replay_device_graph_segment(&self, index: usize) -> Result<()> {
        self.runtime.replay_graph_segment(index)
    }

    fn reset_device_graph(&self) -> Result<bool> {
        self.runtime.reset_graph()
    }

    fn begin_device_graph_capture_in(
        &self,
        slot: DeviceGraphSlot,
        kernels: &[&dyn Kernel],
    ) -> Result<()> {
        self.runtime.begin_graph_capture_in(slot, kernels)
    }

    fn end_device_graph_capture_in(&self, slot: DeviceGraphSlot) -> Result<()> {
        self.runtime.end_graph_capture_in(slot)
    }

    fn abort_device_graph_capture_in(&self, slot: DeviceGraphSlot) -> Result<()> {
        self.runtime.abort_graph_capture_in(slot)
    }

    fn replay_device_graph_in(&self, slot: DeviceGraphSlot) -> Result<()> {
        self.runtime.replay_graph_in(slot)
    }

    fn replay_device_graph_segment_in(&self, slot: DeviceGraphSlot, index: usize) -> Result<()> {
        self.runtime.replay_graph_segment_in(slot, index)
    }

    fn reset_device_graph_in(&self, slot: DeviceGraphSlot) -> Result<bool> {
        self.runtime.reset_graph_in(slot)
    }

    fn begin_owned_device_graph_capture(
        &self,
        owner: DeviceGraphOwner,
        slot: DeviceGraphSlot,
        continuation: Option<DeviceGraphToken>,
        kernels: &[&dyn Kernel],
        resources: Vec<nxrt_ep_api::DeviceGraphResource>,
    ) -> Result<DeviceGraphToken> {
        self.runtime.begin_owned_graph_capture_in(
            owner,
            slot,
            continuation,
            kernels,
            resources,
            self.provider_context_identity(),
        )
    }

    fn end_owned_device_graph_capture(&self, token: DeviceGraphToken) -> Result<()> {
        self.runtime.end_owned_graph_capture(token)
    }

    fn abort_owned_device_graph_capture(&self, token: DeviceGraphToken) -> Result<()> {
        self.runtime.abort_owned_graph_capture(token)
    }

    fn replay_owned_device_graph(&self, token: DeviceGraphToken) -> Result<()> {
        self.replay_owned_with_validation(token, || self.runtime.replay_owned_graph(token))
    }

    fn replay_owned_device_graph_segment(
        &self,
        token: DeviceGraphToken,
        index: usize,
    ) -> Result<()> {
        self.replay_owned_with_validation(token, || {
            self.runtime.replay_owned_graph_segment(token, index)
        })
    }

    fn reset_owned_device_graph(&self, token: DeviceGraphToken) -> Result<bool> {
        self.runtime.reset_owned_graph(token)
    }

    fn retire_owned_device_graphs(&self, owner: DeviceGraphOwner) -> Result<()> {
        self.runtime.retire_owned_graphs(owner)
    }

    fn has_owned_device_graph(&self, token: DeviceGraphToken) -> Result<bool> {
        self.runtime.has_owned_graph(token)
    }

    fn register_device_validation_owner(
        &self,
    ) -> Result<nxrt_ep_api::DeviceValidationRegistration> {
        self.runtime.register_device_validation_owner()
    }

    fn unregister_device_validation_owner(
        &self,
        registration: &mut nxrt_ep_api::DeviceValidationRegistration,
    ) -> Result<()> {
        self.runtime
            .unregister_device_validation_owner(registration)
    }

    fn begin_device_validation(
        &self,
        registration: &nxrt_ep_api::DeviceValidationRegistration,
    ) -> Result<nxrt_ep_api::DeviceValidationToken> {
        self.runtime.begin_device_validation(registration)
    }

    fn add_device_validation_recipient(
        &self,
        submission: nxrt_ep_api::DeviceValidationToken,
        recipient: &nxrt_ep_api::DeviceValidationRegistration,
    ) -> Result<nxrt_ep_api::DeviceValidationToken> {
        self.runtime
            .add_device_validation_recipient(submission, recipient)
    }

    fn activate_device_validation(
        &self,
        submission: nxrt_ep_api::DeviceValidationToken,
    ) -> Result<()> {
        self.runtime.activate_device_validation(submission)
    }

    fn abort_device_validation_submission(
        &self,
        submission: nxrt_ep_api::DeviceValidationToken,
    ) -> Result<u32> {
        self.runtime.abort_device_validation_submission(submission)
    }

    fn defers_device_validation(&self) -> bool {
        self.runtime.eager_sync_deferred()
    }

    fn has_device_graph_in(&self, slot: DeviceGraphSlot) -> Result<bool> {
        // The CUDA EP owns one `CudaGraphLifecycle` per slot whose segments can be
        // reset out-of-band (kernel-variant eviction retires kernels baked into a
        // captured graph and resets both slots). Report the real per-slot liveness
        // so the executor re-warms instead of replaying an emptied slot.
        self.runtime.has_graph_executable_in(slot)
    }

    fn poll_device_validation_completion(
        &self,
        registration: &nxrt_ep_api::DeviceValidationRegistration,
        token: nxrt_ep_api::DeviceValidationToken,
    ) -> Result<nxrt_ep_api::DeviceValidationCompletion> {
        self.runtime
            .poll_device_validation_completion(registration, token)
    }

    fn consume_device_validation_error(
        &self,
        registration: &nxrt_ep_api::DeviceValidationRegistration,
        token: nxrt_ep_api::DeviceValidationToken,
    ) -> Result<u32> {
        self.runtime.consume_device_validation(registration, token)
    }

    /// Slice-7C: the coarse safe-boundary route-telemetry consumer, called once
    /// per top-level request from `Executor::finish_device_validation` (after
    /// `sync()`, past capture/replay). Artifact finalization resolves whether
    /// this exact executor owns a boundary; disabled and declined executors
    /// never call this method. A required call must find the owner-scoped
    /// boundary and drives snapshot → consume → reset exactly once, recording
    /// the typed outcome in
    /// [`route_residency_diagnostics`](Self::route_residency_diagnostics).
    fn consume_route_residency_at_boundary_for_executor(
        &self,
        executor: ExecutorInstanceId,
    ) -> Result<()> {
        #[cfg(any(test, feature = "gpu-tests"))]
        self.route_request_boundary_calls
            .fetch_add(1, Ordering::Relaxed);
        self.consume_route_residency_for_executor(executor)
    }

    fn executor_artifact_policy(&self) -> Result<ExecutorArtifactPolicy> {
        Ok(self.artifact_policy())
    }

    fn inspect_executor_artifacts(
        &self,
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
        readiness: ExecutorArtifactReadinessEpoch,
        _graph: &Graph,
        banks: &[nxrt_ep_api::FinalizedExpertBank],
    ) -> Result<ExecutorArtifactReport> {
        self.validate_artifact_provider(provider, executor)?;
        let outcome =
            self.route_telemetry_registry
                .with_executor_scope(executor, generation, || {
                    self.finalize_route_residency_for_executor(
                        executor, generation, readiness, banks,
                    )
                })??;
        #[cfg(any(test, feature = "gpu-tests"))]
        if matches!(outcome, RouteArtifactFinalization::Required)
            && self
                .fail_allocation_after_required_report
                .swap(false, Ordering::AcqRel)
        {
            self.allocation_domain
                .fail_next_allocation
                .store(true, Ordering::Release);
        }
        Ok(ExecutorArtifactReport::observed(
            provider,
            executor,
            generation,
            readiness,
            match outcome {
                RouteArtifactFinalization::Disabled => ExecutorArtifactState::Disabled,
                RouteArtifactFinalization::Declined => ExecutorArtifactState::Declined,
                RouteArtifactFinalization::Required => ExecutorArtifactState::Required,
                RouteArtifactFinalization::Pending(pending) => {
                    ExecutorArtifactState::Pending(pending)
                }
            },
        ))
    }

    fn executor_artifact_requirement(
        &self,
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
    ) -> Result<Option<Arc<dyn nxrt_ep_api::executor_artifacts::ExecutorArtifactRequirementState>>>
    {
        self.validate_artifact_provider(provider, executor)?;
        let active = {
            let states = self
                .route_executors
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            states.get(&executor).and_then(|state| {
                matches!(
                    state.outcome,
                    Some(RouteResidencyInstallOutcome::Installed { .. })
                )
                .then(|| state.reservation_health.clone())
                .flatten()
            })
        };
        let health = match active {
            Some(health) => health,
            None => match self.retired_route_reservation(executor) {
                Some(health) => health,
                None => return Ok(None),
            },
        };
        health
            .validate_artifact_scope(provider, executor, generation, self.device.index)
            .map_err(|reason| EpError::KernelFailed(format!(
                "cuda_ep: executor {} generation {} route-bank requirement is foreign or stale: \
                 {reason}",
                executor.get(),
                generation.get(),
            )))?;
        health.requirement_state().map(Some).map_err(|reason| {
            EpError::KernelFailed(format!(
                "cuda_ep: executor {} generation {} route-bank requirement is invalid: {reason}",
                executor.get(),
                generation.get(),
            ))
        })
    }

    fn drain_executor_artifacts(
        &self,
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
    ) -> Result<()> {
        self.validate_artifact_provider(provider, executor)?;
        self.route_telemetry_registry
            .retire_scope(executor, generation, |newly_retired| {
                if newly_retired {
                    self.drain_route_residency_for_executor(executor);
                }
            })?;
        Ok(())
    }

    fn device_allocation_counts(&self) -> Option<(u64, u64)> {
        // The sum of both paths. Kernels still reach the driver through
        // `CudaRuntime::alloc_raw` for their own workspaces, while buffers this
        // EP hands out go through the replaceable allocator. Reporting only one
        // of them is how the capture-safety assertions stopped observing
        // anything without ever going red.
        let counts = self.runtime.allocation_counts();
        Some((counts.allocations, counts.frees))
    }

    fn raw_device_allocation_site_stats(&self) -> Vec<nxrt_ep_api::RawDeviceAllocationSiteStats> {
        self.runtime.raw_allocation_site_stats()
    }

    fn release_mapped_growth(&self, bytes: u64, role: nxrt_memory_api::MemoryRole) {
        // VMM deallocation performs the canonical arena-zone refund. Keeping
        // this hook as a no-op preserves compatibility for callers/providers
        // that do not use the CUDA arena without permitting double release.
        let _ = (bytes, role);
    }

    /// True when the VMM arena is in use: it maps 2 MiB granules as spans are
    /// handed out and leases each one before mapping it, so committed memory
    /// tracks real use rather than the largest request anyone might make.
    ///
    /// False only when a caller has injected an allocator that takes physical
    /// memory at the moment it is asked for, the way `cuMemAlloc` does.
    fn commits_on_demand(&self) -> bool {
        self.allocation_domain.memory().commits_on_demand()
    }

    fn set_weight_residency_budget(&self, budget_bytes: u64) -> Result<Option<u64>> {
        let Some(residency) = self.residency.as_ref() else {
            return Ok(None);
        };
        residency
            .set_ungoverned_budget(budget_bytes)
            .map(Some)
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: cannot set the device weight-residency budget to \
                     {budget_bytes} bytes before governor adoption: {error}"
                ))
            })
    }

    fn adopt_memory_governor(
        &self,
        governor: &dyn nxrt_memory_governor::MemoryGovernor,
        tier: nxrt_memory_api::Tier,
        holder: nxrt_memory_governor::HolderId,
    ) -> Result<u64> {
        if let Some(arena) = self.allocation_domain.memory.vmm() {
            if let Some(authority) = arena.physical_pool_authority()
                && authority != governor.authority_id(tier)
            {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep: physical-handle pool uses {authority}, but adoption supplied {}; \
                     both must use the same memory authority",
                    governor.authority_id(tier)
                )));
            }
            // The arena has been serving allocations against its own ledger
            // since construction. Move the claim to the real one now that it
            // exists.
            let adoption = arena.adopt_governor(governor, holder);
            if adoption.recorded_bytes > 0 {
                let bytes = adoption.recorded_bytes;
                eprintln!(
                    "cuda_ep: VMM arena joined the memory ledger holding {bytes} bytes already \
                     committed"
                );
            }
            if adoption.unaccounted_bytes > 0 {
                let bytes = adoption.unaccounted_bytes;
                eprintln!(
                    "cuda_ep: WARNING: {bytes} committed VMM arena byte(s) were not recorded in \
                     the memory ledger; profile output will report the accounting fault"
                );
            }
        }

        // The weight-residency cache is the standing pool this EP keeps. With
        // offload disabled there is none, and zero is the honest answer rather
        // than a failure.
        let Some(residency) = self.residency.as_ref() else {
            return Ok(0);
        };
        let governed = residency
            .adopt_governed_budget(governor, tier, holder)
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: the device weight-residency cache holds a budget the governor \
                     cannot grant on {tier:?}: {error}"
                ))
            })?;
        if self.offload_policy.managed_no_spill
            && self.offload_policy.dynamic_kv_weight_lending
            && self.mapped_reclaim_registration.get().is_none()
        {
            let reclaimable: Arc<dyn nxrt_memory_governor::ReclaimableMappedHolder> =
                Arc::clone(residency) as Arc<dyn nxrt_memory_governor::ReclaimableMappedHolder>;
            match governor.register_reclaimable_mapped_holder(&reclaimable) {
                Ok(registration) => {
                    let _ = self.mapped_reclaim_registration.set(registration);
                    eprintln!(
                        "cuda_ep: registered CUDA weight residency holder {holder:?} with \
                         {governed} allowance byte(s) for transactional mapped growth"
                    );
                }
                Err(error) => eprintln!(
                    "cuda_ep: WARNING: dynamic KV/weight lending is unavailable because the \
                     memory authority does not provide mapped-growth registration: {error}"
                ),
            }
        }
        Ok(governed)
    }

    fn sync(&self) -> Result<()> {
        // `ExecutionProvider::sync` is an explicit host/cross-stream completion
        // boundary, not a trailing per-op eager sync that may be deferred.
        self.runtime.drain_for_unmap()?;
        self.runtime.sync_copy_stream()
    }

    fn describe_device_validation_flags(&self, flags: u32) -> Option<String> {
        crate::kernels::describe_capture_error(flags)
    }
}

impl Drop for CudaExecutionProvider {
    /// Initiate the same safe close as `shutdown`, without waiting.
    ///
    /// A provider that was dropped without an explicit shutdown must still stop
    /// accepting work and let its residency enqueue its page releases. It must
    /// not wait for them: the queue's worker holds the queue, the CUDA context,
    /// and every request's ownership, so pending releases complete after this
    /// returns. Nothing here panics, synchronizes, or joins a thread.
    fn drop(&mut self) {
        self.allocation_domain.closed.store(true, Ordering::Release);
        // Graph executables are the final owners of any sealed allocations whose
        // addresses they embedded. Destroy both slots while the release queue is
        // still open so those owners can enqueue exactly-once, stream-ordered
        // releases before provider teardown retires the allocator.
        let _ = self.runtime.reset_graph();
        let _ = self.runtime.reset_graph_in(DeviceGraphSlot::Verify);
        self.drain_all_route_residency();
        if let Some(validation) = self.owned_replay_validation.as_mut()
            && let Ok(state) = validation.get_mut()
        {
            let _ = self
                .runtime
                .unregister_device_validation_owner(&mut state.registration);
        }
        // Residency is retired first so its pages can still enqueue, then the
        // queue is closed: nothing else can reach this provider afterwards.
        self.retire_residency();
        self.arm_memory_cleanup();
        self.allocation_domain.release_queue.close_after_drain();
        self.allocation_domain.release_queue.poll();
        self.report_release_state("provider teardown");
    }
}
