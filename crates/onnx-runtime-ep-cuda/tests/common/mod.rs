//! Shared GPU parity harness for the CUDA EP integration tests.
//!
//! Every helper here builds a single-node ONNX graph, runs it on the real CUDA
//! execution provider, and (where a reference is needed) runs the identical node
//! on the CPU execution provider — the conformance oracle. This is the same
//! `run_cuda` vs `run_cpu` pattern used by the hand-written op suites, factored
//! into one place so the data-driven conformance profile
//! (`cuda_conformance_gpu.rs`) and future suites can reuse it instead of
//! copy-pasting the boilerplate per op.
//!
//! The harness skips cleanly when no CUDA runtime is present (see [`require_cuda`]),
//! so a host without a GPU still passes.

// Integration tests are separate crates; a shared `tests/common` module is
// compiled into every test binary that includes it, so not every helper is used
// by every binary. Allow the unused-across-binaries case rather than sprinkle
// per-item attributes.
#![allow(dead_code)]

use std::ptr::NonNull;
use std::sync::Arc;
#[cfg(feature = "gpu-tests")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};

use cudarc::driver::CudaContext;
use half::{bf16, f16};
use onnx_runtime_ep_api::{
    DeviceBuffer, DeviceId, DevicePtr, DevicePtrMut, ExecutionProvider, Kernel, TensorMetadata,
    TensorMut, TensorView, WorkspaceAllocation, WorkspaceRequirement, WorkspaceView,
};
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ep_cuda::runtime::cuptr;
use onnx_runtime_ep_cuda::{CudaExecutionProvider, CudaRuntime};
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, NodeId, compute_contiguous_strides, static_shape,
};
use onnx_runtime_loader::Model;
use onnx_runtime_memory_api::{DeviceAllocator, DeviceKey, MemoryError, Tier};

/// Runtime-exact workspace bytes for one dispatch.
pub fn runtime_workspace_requirement(
    kernel: &dyn Kernel,
    inputs: &[TensorView],
    outputs: &[onnx_runtime_ep_api::OutputMetadata<'_>],
    output_views: &[TensorMut],
) -> onnx_runtime_ep_api::Result<WorkspaceRequirement> {
    let metadata = inputs
        .iter()
        .map(|input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()))
        .collect::<Vec<_>>();
    kernel
        .workspace_requirement_for_execution(inputs, output_views, &metadata, outputs, None)?
        .require_ready()
}

/// Ensure `workspace` satisfies `requirement`, reusing or replacing it through
/// the provider's governed workspace path.
pub fn prepare_workspace(
    ep: &CudaExecutionProvider,
    requirement: WorkspaceRequirement,
    workspace: &mut Option<WorkspaceAllocation>,
) -> onnx_runtime_ep_api::Result<Option<WorkspaceView>> {
    if requirement.capacity.minimum() == 0 {
        return Ok(None);
    }
    let required = usize::try_from(requirement.capacity.minimum()).map_err(|_| {
        onnx_runtime_ep_api::EpError::KernelFailed(format!(
            "test workspace requirement {} does not fit usize",
            requirement.capacity.minimum()
        ))
    })?;
    let needs_replacement = workspace
        .as_ref()
        .is_none_or(|buffer| buffer.len() < required || buffer.alignment() < requirement.alignment);
    if needs_replacement {
        let fresh = ep.replace_workspace(
            workspace,
            onnx_runtime_ep_api::CapacityRange::exact((required) as u64),
            requirement.alignment,
            requirement.role(),
        )?;
        *workspace = Some(fresh);
    }
    let workspace = workspace
        .as_mut()
        .expect("a non-zero workspace requirement must prepare a buffer");
    Ok(Some(WorkspaceView::new(
        DevicePtrMut(workspace.as_mut_ptr()),
        workspace.len(),
    )))
}

/// Prepare a caller owner without launching the kernel or changing telemetry.
pub fn prepare_kernel_workspace(
    ep: &CudaExecutionProvider,
    kernel: &dyn Kernel,
    inputs: &[TensorView],
    outputs: &[TensorMut],
    workspace: &mut Option<WorkspaceAllocation>,
) -> onnx_runtime_ep_api::Result<Option<WorkspaceView>> {
    let output_metadata = outputs
        .iter()
        .map(onnx_runtime_ep_api::OutputMetadata::from_view)
        .collect::<Vec<_>>();
    let metadata = inputs
        .iter()
        .map(|input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()))
        .collect::<Vec<_>>();
    kernel
        .workspace_requirement_for_execution(inputs, outputs, &metadata, &output_metadata, None)?
        .resolve(kernel, |requirement| {
            prepare_workspace(ep, requirement, workspace)
        })
        .map(|(_, view)| view)
}

/// Execute one kernel through the same prepared-workspace path the session
/// executor uses.
pub fn execute_kernel(
    ep: &CudaExecutionProvider,
    kernel: &dyn Kernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    workspace: &mut Option<WorkspaceAllocation>,
) -> onnx_runtime_ep_api::Result<()> {
    let workspace_view = prepare_kernel_workspace(ep, kernel, inputs, outputs, workspace)?;
    kernel.execute_in_context(
        inputs,
        outputs,
        onnx_runtime_ep_api::resources::KernelExecutionContext::new(workspace_view, None),
    )
}

/// A concrete input tensor: dtype, shape, and contiguous little-endian bytes.
///
/// An `absent` tensor models an omitted positional optional input: the harness
/// materialises it as a null-backed [`TensorView::absent`] placeholder so a
/// kernel's `is_absent()` checks and the EP's claim gate behave exactly as they
/// do under ORT (which reports omitted optionals with an `Undefined` dtype).
#[derive(Clone)]
pub struct Tensor {
    pub dtype: DataType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
    pub absent: bool,
}

/// Reinterpret a slice of plain-old-data scalars as raw little-endian bytes.
pub fn raw<T: Copy>(values: &[T]) -> Vec<u8> {
    // SAFETY: primitive test values are plain old data with no padding.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)).to_vec()
    }
}

/// Build a [`Tensor`] from typed scalar values.
pub fn input<T: Copy>(dtype: DataType, shape: &[usize], values: &[T]) -> Tensor {
    let bytes = raw(values);
    let expected = dtype.storage_bytes(shape.iter().product());
    assert_eq!(
        bytes.len(),
        expected,
        "input fixture for {dtype:?} with shape {shape:?} must provide exactly {expected} storage bytes, got {} bytes from {} values of {}",
        bytes.len(),
        values.len(),
        std::any::type_name::<T>(),
    );
    Tensor {
        dtype,
        shape: shape.to_vec(),
        bytes,
        absent: false,
    }
}

/// An omitted positional optional input (a null-backed placeholder).
pub fn absent_input(dtype: DataType) -> Tensor {
    Tensor {
        dtype,
        shape: Vec::new(),
        bytes: Vec::new(),
        absent: true,
    }
}

/// Encode f32 logical values into the storage bytes of a float dtype
/// (`Float32`/`Float16`/`BFloat16`).
pub fn encode_floats(values: &[f32], dtype: DataType) -> Vec<u8> {
    match dtype {
        DataType::Float32 => values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        DataType::Float16 => values
            .iter()
            .flat_map(|v| f16::from_f32(*v).to_bits().to_ne_bytes())
            .collect(),
        DataType::BFloat16 => values
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_bits().to_ne_bytes())
            .collect(),
        other => panic!("unsupported float dtype {other:?}"),
    }
}

/// Build a float [`Tensor`] from f32 logical values, encoded for `dtype`.
pub fn float_input(dtype: DataType, shape: &[usize], values: &[f32]) -> Tensor {
    Tensor {
        dtype,
        shape: shape.to_vec(),
        bytes: encode_floats(values, dtype),
        absent: false,
    }
}

/// Decode the storage bytes of a float dtype back to f32 logical values.
pub fn decode_floats(bytes: &[u8], dtype: DataType) -> Vec<f32> {
    match dtype {
        DataType::Float32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect(),
        DataType::Float16 => bytes
            .chunks_exact(2)
            .map(|c| f16::from_bits(u16::from_ne_bytes(c.try_into().unwrap())).to_f32())
            .collect(),
        DataType::BFloat16 => bytes
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_ne_bytes(c.try_into().unwrap())).to_f32())
            .collect(),
        DataType::Float64 => bytes
            .chunks_exact(8)
            .map(|c| f64::from_ne_bytes(c.try_into().unwrap()) as f32)
            .collect(),
        other => panic!("unsupported float dtype {other:?}"),
    }
}

/// Assemble a single-node graph named after `op` in `domain` with the given
/// inputs, outputs and attributes. Returns the graph and the node id so callers
/// can look the node back up on the model.
///
/// `domain` is `""` for the default ONNX domain or e.g. `"com.microsoft"` for
/// contrib ops; the domain is recorded on both the node and `opset_imports` so
/// the EP registries key the lookup correctly.
pub fn build_graph(
    op: &str,
    domain: &str,
    opset: u64,
    inputs: &[Tensor],
    outputs: &[(DataType, Vec<usize>)],
    attrs: &[(&str, Attribute)],
) -> (Graph, NodeId) {
    let mut graph = Graph::new();
    // Always import a default-domain opset so shape inference / claim gates have
    // a base version, and additionally import the op's own (contrib) domain.
    graph.set_opset_import(String::new(), if domain.is_empty() { opset } else { 21 });
    if !domain.is_empty() {
        graph.set_opset_import(domain, opset);
    }
    let input_values = inputs
        .iter()
        .enumerate()
        .map(|(index, tensor)| {
            // An omitted optional is a `None` node input (no graph value), so
            // positional arity is preserved and later present inputs are not
            // misread as the omitted one.
            if tensor.absent {
                return None;
            }
            let value = graph.create_named_value(
                format!("input_{index}"),
                tensor.dtype,
                static_shape(tensor.shape.iter().copied()),
            );
            graph.add_input(value);
            Some(value)
        })
        .collect::<Vec<_>>();
    let output_values = outputs
        .iter()
        .enumerate()
        .map(|(index, (dtype, shape))| {
            graph.create_named_value(
                format!("output_{index}"),
                *dtype,
                static_shape(shape.iter().copied()),
            )
        })
        .collect::<Vec<_>>();
    let mut node = Node::new(NodeId(0), op, input_values, output_values.clone());
    node.set_domain(domain);
    for (name, value) in attrs {
        node.attributes.insert((*name).into(), value.clone());
    }
    let node_id = graph.insert_node(node);
    for output in output_values {
        graph.add_output(output);
    }
    (graph, node_id)
}

/// Execute a single node on the CUDA EP and return each output's raw bytes.
///
/// Asserts the EP's claim gate (`supports_op`) accepts the node — a partitioner
/// would otherwise fall back to the CPU EP and the parity check would be void.
pub fn run_cuda(
    ep: &CudaExecutionProvider,
    op: &str,
    domain: &str,
    opset: u64,
    inputs: &[Tensor],
    outputs: &[(DataType, Vec<usize>)],
    attrs: &[(&str, Attribute)],
) -> Vec<Vec<u8>> {
    try_run_cuda(ep, op, domain, opset, inputs, outputs, attrs).unwrap()
}

pub fn try_run_cuda(
    ep: &CudaExecutionProvider,
    op: &str,
    domain: &str,
    opset: u64,
    inputs: &[Tensor],
    outputs: &[(DataType, Vec<usize>)],
    attrs: &[(&str, Attribute)],
) -> onnx_runtime_ep_api::Result<Vec<Vec<u8>>> {
    try_run_cuda_with_origin_offset(ep, op, domain, opset, inputs, outputs, attrs, 0)
}

#[allow(clippy::too_many_arguments)]
pub fn try_run_cuda_with_origin_offset(
    ep: &CudaExecutionProvider,
    op: &str,
    domain: &str,
    opset: u64,
    inputs: &[Tensor],
    outputs: &[(DataType, Vec<usize>)],
    attrs: &[(&str, Attribute)],
    offset: usize,
) -> onnx_runtime_ep_api::Result<Vec<Vec<u8>>> {
    let (graph, node_id) = build_graph(op, domain, opset, inputs, outputs, attrs);
    let model = Model::new(&graph);
    let concrete_shapes = inputs
        .iter()
        .map(|tensor| tensor.shape.clone())
        .collect::<Vec<_>>();
    let claim_shapes = inputs
        .iter()
        .map(|tensor| static_shape(tensor.shape.iter().copied()))
        .collect::<Vec<_>>();
    let claim_dtypes = inputs
        .iter()
        .map(|tensor| {
            // ORT reports an omitted optional with an `Undefined` element type;
            // mirror that so claim gates key off absence, not a stale dtype.
            if tensor.absent {
                DataType::Undefined
            } else {
                tensor.dtype
            }
        })
        .collect::<Vec<_>>();
    let claim = ep.supports_op(
        model.graph.node(node_id),
        opset,
        &claim_shapes,
        &claim_dtypes,
        &[],
    );
    assert!(
        claim.is_supported(),
        "{op} (opset {opset}) must be claimed by the CUDA EP, got: {:?}",
        claim.reason()
    );
    let kernel = ep
        .get_kernel(model.graph.node(node_id), &concrete_shapes, opset)
        .unwrap();

    let input_buffers = inputs
        .iter()
        .map(|tensor| {
            let buffer = ep
                .allocate(tensor.bytes.len().max(1) + offset, 256)
                .unwrap();
            if !tensor.bytes.is_empty() {
                unsafe {
                    ep.runtime()
                        .htod(
                            &tensor.bytes,
                            cuptr(buffer.as_ptr().cast::<u8>().wrapping_add(offset).cast()),
                        )
                        .unwrap()
                };
            }
            buffer
        })
        .collect::<Vec<_>>();
    let input_strides = inputs
        .iter()
        .map(|tensor| {
            compute_contiguous_strides(&tensor.shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let input_views = inputs
        .iter()
        .zip(&input_buffers)
        .zip(&input_strides)
        .map(|((tensor, buffer), strides)| {
            if tensor.absent {
                return TensorView::absent(tensor.dtype);
            }
            TensorView::new(
                DevicePtr(buffer.as_ptr().cast::<u8>().wrapping_add(offset).cast()),
                tensor.dtype,
                &tensor.shape,
                strides,
                ep.device_id(),
            )
        })
        .collect::<Vec<_>>();
    let mut output_buffers = outputs
        .iter()
        .map(|(dtype, shape)| {
            ep.allocate(
                dtype.storage_bytes(shape.iter().product()).max(1) + offset,
                256,
            )
            .unwrap()
        })
        .collect::<Vec<DeviceBuffer>>();
    let output_strides = outputs
        .iter()
        .map(|(_, shape)| {
            compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let mut output_views = outputs
        .iter()
        .zip(output_buffers.iter_mut())
        .zip(&output_strides)
        .map(|(((dtype, shape), buffer), strides)| {
            TensorMut::new(
                DevicePtrMut(buffer.as_mut_ptr().cast::<u8>().wrapping_add(offset).cast()),
                *dtype,
                shape,
                strides,
                ep.device_id(),
            )
        })
        .collect::<Vec<_>>();
    let mut workspace = None;
    let execution = execute_kernel(
        ep,
        kernel.as_ref(),
        &input_views,
        &mut output_views,
        &mut workspace,
    );

    let result = execution.map(|()| {
        outputs
            .iter()
            .zip(&output_buffers)
            .map(|((dtype, shape), buffer)| {
                let mut bytes = vec![0; dtype.storage_bytes(shape.iter().product())];
                if !bytes.is_empty() {
                    unsafe {
                        ep.runtime()
                            .dtoh(
                                &mut bytes,
                                cuptr(buffer.as_ptr().cast::<u8>().wrapping_add(offset).cast()),
                            )
                            .unwrap()
                    };
                }
                bytes
            })
            .collect()
    });
    for buffer in input_buffers {
        ep.deallocate(buffer).unwrap();
    }
    for buffer in output_buffers {
        ep.deallocate(buffer).unwrap();
    }
    if let Some(workspace) = workspace {
        ep.deallocate_workspace(workspace).unwrap();
    }
    result
}

/// Execute a CPU oracle kernel using its declared scratch, without CUDA calls.
pub fn execute_cpu_kernel(
    ep: &dyn ExecutionProvider,
    kernel: &dyn Kernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> onnx_runtime_ep_api::Result<()> {
    let output_metadata = outputs
        .iter()
        .map(onnx_runtime_ep_api::OutputMetadata::from_view)
        .collect::<Vec<_>>();
    let metadata = inputs
        .iter()
        .map(|input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()))
        .collect::<Vec<_>>();
    let preparation = kernel.workspace_requirement_for_execution(
        inputs,
        outputs,
        &metadata,
        &output_metadata,
        None,
    )?;
    let host = matches!(
        preparation,
        onnx_runtime_ep_api::WorkspaceExecutionPreparation::HostAdmission(_)
    )
    .then(|| {
        ep.synchronous_host_workspace()
            .map(|service| service.execution_proof())
    })
    .flatten();
    let mut owner: Option<WorkspaceAllocation> = None;
    let resolved = preparation.resolve_execution(
        kernel,
        inputs,
        host,
        onnx_runtime_ep_api::WorkspaceTightFloor::Unresolved,
        |request| -> onnx_runtime_ep_api::Result<Option<WorkspaceView>> {
            let requirement = match request {
                onnx_runtime_ep_api::WorkspaceAdmissionRequest::Fit(req) => req,
                onnx_runtime_ep_api::WorkspaceAdmissionRequest::Upgrade { .. } => {
                    return Ok(owner
                        .as_mut()
                        .map(|buf| WorkspaceView::new(DevicePtrMut(buf.as_mut_ptr()), buf.len())));
                }
                onnx_runtime_ep_api::WorkspaceAdmissionRequest::Tight(target) => {
                    target.requirement()
                }
            };
            if requirement.capacity.minimum() == 0 {
                return Ok(owner
                    .as_mut()
                    .map(|buf| WorkspaceView::new(DevicePtrMut(buf.as_mut_ptr()), buf.len())));
            }
            let bytes = usize::try_from(requirement.capacity.preferred()).map_err(|_| {
                onnx_runtime_ep_api::EpError::KernelFailed(format!(
                    "CPU oracle workspace requires {} bytes beyond usize; reduce the test dimensions",
                    requirement.capacity.preferred()
                ))
            })?;
            let needs_replace = owner
                .as_ref()
                .is_none_or(|buf| buf.len() < bytes || buf.alignment() < requirement.alignment);
            if needs_replace {
                let fresh = ep.replace_workspace(
                    &mut owner,
                    onnx_runtime_ep_api::CapacityRange::exact(bytes as u64),
                    requirement.alignment,
                    requirement.role(),
                )?;
                owner = Some(fresh);
            }
            Ok(owner
                .as_mut()
                .map(|buf| WorkspaceView::new(DevicePtrMut(buf.as_mut_ptr()), buf.len())))
        },
    )?;
    let result = kernel.execute_in_context(
        inputs,
        outputs,
        onnx_runtime_ep_api::resources::KernelExecutionContext::new(resolved.view(), None),
    );
    drop(resolved);
    if let Some(owner) = owner {
        ep.deallocate_workspace(owner)?;
    }
    result
}

/// Execute the identical node on the CPU EP (the conformance oracle) and return
/// each output's raw bytes.
pub fn run_cpu(
    op: &str,
    domain: &str,
    opset: u64,
    inputs: &[Tensor],
    outputs: &[(DataType, Vec<usize>)],
    attrs: &[(&str, Attribute)],
) -> Vec<Vec<u8>> {
    try_run_cpu(op, domain, opset, inputs, outputs, attrs).unwrap()
}

pub fn try_run_cpu(
    op: &str,
    domain: &str,
    opset: u64,
    inputs: &[Tensor],
    outputs: &[(DataType, Vec<usize>)],
    attrs: &[(&str, Attribute)],
) -> onnx_runtime_ep_api::Result<Vec<Vec<u8>>> {
    let ep = CpuExecutionProvider::new().unwrap();
    let (graph, node_id) = build_graph(op, domain, opset, inputs, outputs, attrs);
    let model = Model::new(&graph);
    let concrete_shapes = inputs
        .iter()
        .map(|tensor| tensor.shape.clone())
        .collect::<Vec<_>>();
    let kernel = ep
        .get_kernel(model.graph.node(node_id), &concrete_shapes, opset)
        .unwrap();
    let input_strides = inputs
        .iter()
        .map(|tensor| {
            compute_contiguous_strides(&tensor.shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let input_views = inputs
        .iter()
        .zip(&input_strides)
        .map(|(tensor, strides)| {
            if tensor.absent {
                return TensorView::absent(tensor.dtype);
            }
            TensorView::new(
                DevicePtr(tensor.bytes.as_ptr().cast()),
                tensor.dtype,
                &tensor.shape,
                strides,
                DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    let output_strides = outputs
        .iter()
        .map(|(_, shape)| {
            compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let mut output_bytes = outputs
        .iter()
        .map(|(dtype, shape)| vec![0_u8; dtype.storage_bytes(shape.iter().product())])
        .collect::<Vec<_>>();
    let mut output_views = outputs
        .iter()
        .zip(&output_strides)
        .zip(output_bytes.iter_mut())
        .map(|(((dtype, shape), strides), bytes)| {
            TensorMut::new(
                DevicePtrMut(bytes.as_mut_ptr().cast()),
                *dtype,
                shape,
                strides,
                DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    execute_cpu_kernel(&ep, kernel.as_ref(), &input_views, &mut output_views)?;
    drop(output_views);
    Ok(output_bytes)
}

/// Construct the default CUDA EP or panic. CPU-only runs rely on the `gpu-tests`
/// ignore gate; feature-enabled runs must fail loudly if CUDA is unavailable.
pub fn require_cuda() -> CudaExecutionProvider {
    match std::panic::catch_unwind(CudaExecutionProvider::new_default) {
        Ok(Ok(ep)) => ep,
        Ok(Err(error)) => panic!(
            "CUDA test requires CUDA device/runtime; CPU-only runs must leave this test ignored: {error}"
        ),
        Err(_) => panic!(
            "CUDA test requires CUDA runtime libraries; CPU-only runs must leave this test ignored"
        ),
    }
}

#[cfg(feature = "gpu-tests")]
pub fn reset_capture_error_for_isolated_test(
    runtime: &CudaRuntime,
) -> onnx_runtime_ep_api::Result<()> {
    // SAFETY: GPU integration tests serialize access and do not open a session
    // validation generation around their isolated raw-latch probes.
    unsafe { runtime.reset_capture_error_for_isolated_test() }
}

#[cfg(not(feature = "gpu-tests"))]
pub fn reset_capture_error_for_isolated_test(_: &CudaRuntime) -> onnx_runtime_ep_api::Result<()> {
    panic!("isolated CUDA latch reset requires the gpu-tests feature")
}

/// Construct a raw CUDA context for the current visible device or panic.
pub fn require_context(what: &str) -> Arc<CudaContext> {
    match CudaContext::new(0) {
        Ok(context) => context,
        Err(error) => panic!(
            "{what} requires the CUDA driver on the visible device, but creating a context failed: {error}"
        ),
    }
}

/// An injected eager `cuMemAlloc` allocator for tests that need to prove the
/// provider routed a workspace through the selected `DeviceAllocator`.
#[derive(Debug)]
pub struct ExternalEagerAllocator {
    context: Arc<CudaContext>,
    device: DeviceKey,
    cumemalloc_calls: AtomicU64,
    frees: AtomicU64,
    #[cfg(feature = "gpu-tests")]
    fail_next_allocation: AtomicBool,
}

impl ExternalEagerAllocator {
    pub fn new(context: Arc<CudaContext>) -> Self {
        let ordinal = context.ordinal() as u32;
        Self {
            context,
            device: DeviceKey::device(ordinal),
            cumemalloc_calls: AtomicU64::new(0),
            frees: AtomicU64::new(0),
            #[cfg(feature = "gpu-tests")]
            fail_next_allocation: AtomicBool::new(false),
        }
    }

    pub fn cumemalloc_calls(&self) -> u64 {
        self.cumemalloc_calls.load(Ordering::Relaxed)
    }

    pub fn frees(&self) -> u64 {
        self.frees.load(Ordering::Relaxed)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn fail_next_allocation(&self) {
        self.fail_next_allocation.store(true, Ordering::Relaxed);
    }
}

impl DeviceAllocator for ExternalEagerAllocator {
    fn allocate(&self, bytes: usize, align: usize) -> Result<NonNull<u8>, MemoryError> {
        #[cfg(feature = "gpu-tests")]
        if self.fail_next_allocation.swap(false, Ordering::Relaxed) {
            return Err(MemoryError::AllocationFailed {
                tier: Tier::Device.name(),
                requested: bytes as u64,
                reason: String::from("injected workspace allocation failure"),
            });
        }
        if align == 0 || !align.is_power_of_two() || align > 256 {
            return Err(MemoryError::InvalidRequest {
                tier: Tier::Device.name(),
                requested: bytes as u64,
                reason: "cuMemAlloc guarantees 256-byte alignment and this allocator does not \
                         over-allocate to exceed it",
            });
        }
        self.context
            .bind_to_thread()
            .map_err(|error| MemoryError::AllocationFailed {
                tier: Tier::Device.name(),
                requested: bytes as u64,
                reason: format!("could not bind the CUDA context: {error}"),
            })?;
        // SAFETY: a fresh device allocation on the bound context, owned here and
        // freed exactly once in `deallocate`.
        let dptr =
            unsafe { cudarc::driver::result::malloc_sync(bytes.max(1)) }.map_err(|error| {
                MemoryError::AllocationFailed {
                    tier: Tier::Device.name(),
                    requested: bytes as u64,
                    reason: format!("cuMemAlloc refused: {error}"),
                }
            })?;
        NonNull::new(dptr as *mut u8)
            .ok_or(MemoryError::AllocationFailed {
                tier: Tier::Device.name(),
                requested: bytes as u64,
                reason: String::from("cuMemAlloc returned a null device pointer"),
            })
            .inspect(|_| {
                self.cumemalloc_calls.fetch_add(1, Ordering::Relaxed);
            })
    }

    unsafe fn release(
        &self,
        ptr: NonNull<u8>,
        bytes: usize,
        _align: usize,
    ) -> onnx_runtime_memory_api::AllocationReleaseOutcome {
        if let Err(error) = self.context.bind_to_thread() {
            return onnx_runtime_memory_api::AllocationReleaseOutcome::failed(format!(
                "CUDA context binding before release failed: {error}; retain this allocation and retry in its device context"
            ));
        }
        // SAFETY: the caller passes the unique live allocation issued here.
        match unsafe {
            cudarc::driver::result::free_sync(ptr.as_ptr() as cudarc::driver::sys::CUdeviceptr)
        } {
            Ok(()) => {
                self.frees.fetch_add(1, Ordering::Relaxed);
                onnx_runtime_memory_api::AllocationReleaseOutcome::complete(
                    onnx_runtime_memory_api::ReleaseAccounting::eager(bytes as u64),
                )
            }
            Err(error) => onnx_runtime_memory_api::AllocationReleaseOutcome::failed(format!(
                "CUDA free failed: {error}; retain the allocation until device release succeeds"
            )),
        }
    }

    fn device(&self) -> DeviceKey {
        self.device
    }
}

/// Wait until the provider's deferred release queue is idle so allocator-side
/// free counters reflect every enqueued release.
pub fn drain_releases(provider: &CudaExecutionProvider, what: &str) {
    assert!(
        provider
            .release_queue()
            .wait_until_idle(std::time::Duration::from_secs(30)),
        "the deferred release queue must drain before {what} is asserted: {:?}",
        provider.deferred_release_stats()
    );
}

/// Assert two f32 value vectors agree element-wise within `tolerance`.
pub fn assert_close(label: &str, dtype: DataType, got: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label} {dtype:?}: length mismatch"
    );
    for (index, (&got, &want)) in got.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() <= tolerance,
            "{label} {dtype:?} index {index}: got {got}, expected {want}, tolerance {tolerance}"
        );
    }
}

/// One caller-owned lane for explicit Einsum route probes. Preparation is the
/// production host-only refiner; fitting backing is reused across calls.
#[derive(Default)]
pub struct EinsumCallerWorkspace {
    owner: std::cell::RefCell<Option<WorkspaceAllocation>>,
}
impl EinsumCallerWorkspace {
    pub fn execute(
        &self,
        ep: &CudaExecutionProvider,
        kernel: &dyn Kernel,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        route: onnx_runtime_ep_cuda::EinsumRouteOverride,
        ceiling: Option<u128>,
    ) -> onnx_runtime_ep_api::Result<()> {
        let preparation = onnx_runtime_ep_cuda::einsum_workspace_requirement_for_route(
            kernel, inputs, outputs, route, ceiling,
        )?;
        let (_, view) = preparation.resolve(kernel, |requirement| {
            prepare_workspace(ep, requirement, &mut self.owner.borrow_mut())
        })?;
        match ceiling {
            Some(ceiling) => onnx_runtime_ep_cuda::execute_einsum_with_route_and_memory_ceiling(
                kernel, inputs, outputs, route, ceiling, view,
            ),
            None => onnx_runtime_ep_cuda::execute_einsum_with_route(
                kernel, inputs, outputs, route, view,
            ),
        }
    }
    pub fn resources(&self) -> Vec<onnx_runtime_ep_api::DeviceGraphResource> {
        self.owner
            .borrow()
            .as_ref()
            .and_then(|owner| owner.device_graph_resource().unwrap())
            .into_iter()
            .collect()
    }
    pub fn retire(&self, ep: &CudaExecutionProvider) -> onnx_runtime_ep_api::Result<()> {
        if let Some(owner) = self.owner.borrow_mut().take() {
            ep.deallocate_workspace(owner)?;
        }
        Ok(())
    }
}

pub struct EinsumCallerLane<'a> {
    ep: &'a CudaExecutionProvider,
    workspace: EinsumCallerWorkspace,
}
impl<'a> EinsumCallerLane<'a> {
    pub fn new(ep: &'a CudaExecutionProvider) -> Self {
        Self {
            ep,
            workspace: Default::default(),
        }
    }
    pub fn execute(
        &self,
        kernel: &dyn Kernel,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        route: onnx_runtime_ep_cuda::EinsumRouteOverride,
        ceiling: Option<u128>,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.workspace
            .execute(self.ep, kernel, inputs, outputs, route, ceiling)
    }
    pub fn execute_auto(
        &self,
        kernel: &dyn Kernel,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> onnx_runtime_ep_api::Result<()> {
        self.execute(
            kernel,
            inputs,
            outputs,
            onnx_runtime_ep_cuda::EinsumRouteOverride::Auto,
            None,
        )
    }
    pub fn resources(&self) -> Vec<onnx_runtime_ep_api::DeviceGraphResource> {
        self.workspace.resources()
    }
}
impl Drop for EinsumCallerLane<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.workspace.retire(self.ep) {
            if std::thread::panicking() {
                eprintln!("retire Einsum fixture caller workspace during unwind: {error}");
            } else {
                panic!("retire Einsum fixture caller workspace: {error}");
            }
        }
    }
}
