//! Capture-safe CUDA execution for canonical ONNX `Einsum` plans.
//!
//! The equation is parsed exactly once by [`EinsumShapePlan`] when the
//! shape-specialized kernel is created. Execution consumes only the plan's axis
//! mappings. Binary contractions whose contiguous storage can be represented by
//! cuBLASLt layouts run without materialized operand transposes; view-only
//! permutations and diagonals use the executor's zero-copy view contract. Every
//! other schema-valid expression executes through an immutable, device-resident
//! index program built from the shared semantic plan.

mod plan;

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cudarc::driver::sys::CUdeviceptr;
use onnx_runtime_ep_api::{
    CaptureSupport, DeviceGraphResource, EpError, Kernel, KernelFactory, OutputMetadata, Result,
    TensorMetadata, TensorMut, TensorView, ViewOutput, WorkspaceExecutionPreparation,
    WorkspaceLayout, WorkspacePreparation, WorkspaceRequirement, WorkspaceView,
};
use onnx_runtime_ir::{
    DataType, DeviceId, EinsumContractionPlan, EinsumInput, EinsumOperandPlan,
    EinsumPermutationPlan, EinsumPlan, EinsumPlanningClassification, EinsumSchema, EinsumShapePlan,
    Node, Shape, TensorLayout,
};

use super::movement::{PersistentMetadata, launch_persistent_metadata};
use crate::blas::{
    self, CaptureStridedBatchedGemmPlan, GemmDtype, RowMajorGemmAlgorithmContract,
    StridedBatchedGemmParams, WORKSPACE_BYTES,
};
use crate::error::{driver_err, not_implemented};
use crate::runtime::{CudaRuntime, cuptr};
pub use plan::CudaEinsumRoute;
use plan::{CudaEinsumPlan, CudaEinsumProgram, CudaEinsumRecipe, RequestedRoute};

/// Counters proving which CUDA Einsum route executed and what persistent state
/// it established. Values are process-global diagnostics, so GPU tests serialize
/// around reset/read windows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EinsumExecutionStats {
    pub plan_builds: u64,
    pub plan_cache_hits: u64,
    pub view_aliases: u64,
    pub view_materializations: u64,
    pub gemm_launches: u64,
    pub canonical_gemm_launches: u64,
    pub descriptor_transpose_gemm_launches: u64,
    pub zero_fill_launches: u64,
    pub capture_recordings: u64,
    pub claim_fallbacks: u64,
    pub last_fallback_reason: Option<String>,
    pub workspace_bytes: u64,
    pub workspace_ptr: u64,
    pub setup_ns: u64,
    pub persistent_metadata_bytes: u64,
    pub materialization_bytes: u64,
    pub generic_native_launches: u64,
    pub optimized_launches: u64,
    pub optimized_step_launches: u64,
    pub optimized_cublas_launches: u64,
    pub plan_rewarms: u64,
    pub cublas_algorithm_contract: Option<RowMajorGemmAlgorithmContract>,
    pub last_route: Option<CudaEinsumRoute>,
}

static PLAN_BUILDS: AtomicU64 = AtomicU64::new(0);
static PLAN_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static VIEW_ALIASES: AtomicU64 = AtomicU64::new(0);
static VIEW_MATERIALIZATIONS: AtomicU64 = AtomicU64::new(0);
static GEMM_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static CANONICAL_GEMM_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static DESCRIPTOR_TRANSPOSE_GEMM_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static ZERO_FILL_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static CAPTURE_RECORDINGS: AtomicU64 = AtomicU64::new(0);
static CLAIM_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static LAST_FALLBACK_REASON: Mutex<Option<String>> = Mutex::new(None);
static WORKSPACE_BYTES_LAST: AtomicU64 = AtomicU64::new(0);
static WORKSPACE_PTR_LAST: AtomicU64 = AtomicU64::new(0);
static SETUP_NS_LAST: AtomicU64 = AtomicU64::new(0);
static PERSISTENT_METADATA_BYTES_LAST: AtomicU64 = AtomicU64::new(0);
static MATERIALIZATION_BYTES: AtomicU64 = AtomicU64::new(0);
static GENERIC_NATIVE_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static OPTIMIZED_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static OPTIMIZED_STEP_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static OPTIMIZED_CUBLAS_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static PLAN_REWARMS: AtomicU64 = AtomicU64::new(0);
static LAST_CUBLAS_ALGORITHM_CONTRACT: Mutex<Option<RowMajorGemmAlgorithmContract>> =
    Mutex::new(None);
static LAST_ROUTE: Mutex<Option<CudaEinsumRoute>> = Mutex::new(None);

pub fn einsum_execution_stats() -> EinsumExecutionStats {
    let last_fallback_reason = LAST_FALLBACK_REASON
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .clone();
    EinsumExecutionStats {
        plan_builds: PLAN_BUILDS.load(Ordering::Relaxed),
        plan_cache_hits: PLAN_CACHE_HITS.load(Ordering::Relaxed),
        view_aliases: VIEW_ALIASES.load(Ordering::Relaxed),
        view_materializations: VIEW_MATERIALIZATIONS.load(Ordering::Relaxed),
        gemm_launches: GEMM_LAUNCHES.load(Ordering::Relaxed),
        canonical_gemm_launches: CANONICAL_GEMM_LAUNCHES.load(Ordering::Relaxed),
        descriptor_transpose_gemm_launches: DESCRIPTOR_TRANSPOSE_GEMM_LAUNCHES
            .load(Ordering::Relaxed),
        zero_fill_launches: ZERO_FILL_LAUNCHES.load(Ordering::Relaxed),
        capture_recordings: CAPTURE_RECORDINGS.load(Ordering::Relaxed),
        claim_fallbacks: CLAIM_FALLBACKS.load(Ordering::Relaxed),
        last_fallback_reason,
        workspace_bytes: WORKSPACE_BYTES_LAST.load(Ordering::Relaxed),
        workspace_ptr: WORKSPACE_PTR_LAST.load(Ordering::Relaxed),
        setup_ns: SETUP_NS_LAST.load(Ordering::Relaxed),
        persistent_metadata_bytes: PERSISTENT_METADATA_BYTES_LAST.load(Ordering::Relaxed),
        materialization_bytes: MATERIALIZATION_BYTES.load(Ordering::Relaxed),
        generic_native_launches: GENERIC_NATIVE_LAUNCHES.load(Ordering::Relaxed),
        optimized_launches: OPTIMIZED_LAUNCHES.load(Ordering::Relaxed),
        optimized_step_launches: OPTIMIZED_STEP_LAUNCHES.load(Ordering::Relaxed),
        optimized_cublas_launches: OPTIMIZED_CUBLAS_LAUNCHES.load(Ordering::Relaxed),
        plan_rewarms: PLAN_REWARMS.load(Ordering::Relaxed),
        cublas_algorithm_contract: *LAST_CUBLAS_ALGORITHM_CONTRACT
            .lock()
            .unwrap_or_else(|error| error.into_inner()),
        last_route: *LAST_ROUTE.lock().unwrap_or_else(|error| error.into_inner()),
    }
}

pub fn reset_einsum_execution_stats() {
    PLAN_BUILDS.store(0, Ordering::Relaxed);
    PLAN_CACHE_HITS.store(0, Ordering::Relaxed);
    VIEW_ALIASES.store(0, Ordering::Relaxed);
    VIEW_MATERIALIZATIONS.store(0, Ordering::Relaxed);
    GEMM_LAUNCHES.store(0, Ordering::Relaxed);
    CANONICAL_GEMM_LAUNCHES.store(0, Ordering::Relaxed);
    DESCRIPTOR_TRANSPOSE_GEMM_LAUNCHES.store(0, Ordering::Relaxed);
    ZERO_FILL_LAUNCHES.store(0, Ordering::Relaxed);
    CAPTURE_RECORDINGS.store(0, Ordering::Relaxed);
    CLAIM_FALLBACKS.store(0, Ordering::Relaxed);
    *LAST_FALLBACK_REASON
        .lock()
        .unwrap_or_else(|error| error.into_inner()) = None;
    WORKSPACE_BYTES_LAST.store(0, Ordering::Relaxed);
    WORKSPACE_PTR_LAST.store(0, Ordering::Relaxed);
    SETUP_NS_LAST.store(0, Ordering::Relaxed);
    PERSISTENT_METADATA_BYTES_LAST.store(0, Ordering::Relaxed);
    MATERIALIZATION_BYTES.store(0, Ordering::Relaxed);
    GENERIC_NATIVE_LAUNCHES.store(0, Ordering::Relaxed);
    OPTIMIZED_LAUNCHES.store(0, Ordering::Relaxed);
    OPTIMIZED_STEP_LAUNCHES.store(0, Ordering::Relaxed);
    OPTIMIZED_CUBLAS_LAUNCHES.store(0, Ordering::Relaxed);
    PLAN_REWARMS.store(0, Ordering::Relaxed);
    *LAST_CUBLAS_ALGORITHM_CONTRACT
        .lock()
        .unwrap_or_else(|error| error.into_inner()) = None;
    *LAST_ROUTE.lock().unwrap_or_else(|error| error.into_inner()) = None;
}

fn equation(node: &Node) -> Result<&str> {
    let attribute = node.attr("equation").ok_or_else(|| {
        EpError::KernelFailed(
            "cuda_ep Einsum: required string attribute `equation` is missing".into(),
        )
    })?;
    attribute.as_str().ok_or_else(|| {
        EpError::KernelFailed(
            "cuda_ep Einsum: attribute `equation` must be a valid UTF-8 string".into(),
        )
    })
}

fn einsum_dtype(dtype: DataType) -> Result<GemmDtype> {
    match dtype {
        DataType::Float32 => Ok(GemmDtype::F32),
        DataType::Float16 => Ok(GemmDtype::F16),
        DataType::BFloat16 => Ok(GemmDtype::Bf16),
        other => Err(not_implemented(format!(
            "Einsum dtype {other:?} is not a cuBLASLt storage type; use the native generic CUDA route"
        ))),
    }
}

fn validate_einsum_dtype(
    schema: EinsumSchema,
    dtype: DataType,
    native_runtime: bool,
) -> Result<()> {
    let supported = if native_runtime {
        schema.supports_native_dtype(dtype)
    } else {
        schema.supports_dtype(dtype)
    };
    if supported {
        Ok(())
    } else {
        Err(not_implemented(format!(
            "Einsum dtype {dtype:?} is not admitted by {schema}; BFloat16 requires Einsum-28 \
             (effective ai.onnx opset >= 28), while Einsum-12 admits f16/f32/f64 and \
             u8/u16/u32/u64/i8/i16/i32/i64"
        )))
    }
}

fn physical_axis(operand: &EinsumOperandPlan, unique_axis: usize) -> Result<usize> {
    let axis = operand.unique_axes().get(unique_axis).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "cuda_ep Einsum: canonical operand #{} references missing unique axis {unique_axis}",
            operand.input()
        ))
    })?;
    let [physical] = axis.input_axes() else {
        return Err(not_implemented(format!(
            "Einsum contraction with a diagonal on operand #{}; use a separate diagonal view before the contraction",
            operand.input()
        )));
    };
    Ok(*physical)
}

fn physical_sequence(
    operand: &EinsumOperandPlan,
    order: impl IntoIterator<Item = Option<usize>>,
) -> Result<Vec<usize>> {
    order
        .into_iter()
        .flatten()
        .map(|axis| physical_axis(operand, axis))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StorageOrder {
    Canonical,
    Transposed,
}

fn storage_order(
    operand: &EinsumOperandPlan,
    order: &[Option<usize>],
    batch_rank: usize,
    first_group_rank: usize,
) -> Result<StorageOrder> {
    if order.len() < batch_rank + first_group_rank {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep Einsum: canonical axis order for operand #{} is truncated",
            operand.input()
        )));
    }
    let (batch, matrix) = order.split_at(batch_rank);
    let (first, second) = matrix.split_at(first_group_rank);
    if matrix.iter().any(Option::is_none) {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep Einsum: canonical matrix axes for operand #{} contain a synthetic singleton",
            operand.input()
        )));
    }

    let expected: Vec<_> = (0..operand.rank()).collect();
    let canonical = physical_sequence(
        operand,
        batch
            .iter()
            .copied()
            .chain(first.iter().copied())
            .chain(second.iter().copied()),
    )?;
    if canonical == expected {
        return Ok(StorageOrder::Canonical);
    }
    let transposed = physical_sequence(
        operand,
        batch
            .iter()
            .copied()
            .chain(second.iter().copied())
            .chain(first.iter().copied()),
    )?;
    if transposed == expected {
        return Ok(StorageOrder::Transposed);
    }
    Err(not_implemented(format!(
        "Einsum operand #{} axis permutation cannot be represented by one cuBLASLt transpose descriptor",
        operand.input()
    )))
}

fn contraction_structure_reason(
    plan: &EinsumShapePlan,
    contraction: &EinsumContractionPlan,
) -> Option<String> {
    if contraction
        .output_permutation()
        .iter()
        .copied()
        .ne(0..contraction.output_permutation().len())
    {
        return Some(format!(
            "cuda_ep Einsum `{}`: requested output permutation {:?} is not a contiguous canonical [batch..., M..., N...] result; insert an explicit Transpose after Einsum",
            plan.equation(),
            contraction.output_permutation()
        ));
    }
    let [left, right] = plan.operands() else {
        return Some(format!(
            "cuda_ep Einsum `{}`: canonical GEMM classification did not contain exactly two operands",
            plan.equation()
        ));
    };
    if let Err(error) = storage_order(
        left,
        contraction.left_axis_order(),
        contraction.batch_axes().len(),
        contraction.left_free_axes().len(),
    ) {
        return Some(error.to_string());
    }
    if let Err(error) = storage_order(
        right,
        contraction.right_axis_order(),
        contraction.batch_axes().len(),
        contraction.contract_axes().len(),
    ) {
        return Some(error.to_string());
    }
    None
}

/// Return an actionable claim decline only when the ONNX schema or supplied
/// metadata is invalid. Every schema-valid numeric expression has a native
/// generic CUDA route; layout restrictions affect only optional fast paths.
fn unsupported_reason_impl(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    input_dtypes: &[DataType],
    layouts: &[TensorLayout],
    native_runtime: bool,
) -> Option<String> {
    let equation = match equation(node) {
        Ok(equation) => equation,
        Err(error) => return Some(error.to_string()),
    };
    if shapes.len() != input_dtypes.len() {
        return Some(format!(
            "cuda_ep Einsum `{equation}`: received {} shapes but {} input dtypes",
            shapes.len(),
            input_dtypes.len()
        ));
    }
    if !layouts.is_empty() && layouts.len() != shapes.len() {
        return Some(format!(
            "cuda_ep Einsum `{equation}`: received {} input layouts for {} inputs",
            layouts.len(),
            shapes.len()
        ));
    }
    let inputs = shapes
        .iter()
        .zip(input_dtypes)
        .map(|(shape, &dtype)| EinsumInput::new(dtype, shape.as_slice()))
        .collect::<Vec<_>>();
    let planned = if native_runtime {
        EinsumPlan::build_for_native_opset(equation, &inputs, opset)
    } else {
        EinsumPlan::build_for_opset(equation, &inputs, opset)
    };
    let plan = match planned {
        Ok(plan) => plan,
        Err(error) => return Some(format!("cuda_ep Einsum `{equation}`: {error}")),
    };
    validate_einsum_dtype(plan.schema(), plan.dtype(), native_runtime)
        .err()
        .map(|error| error.to_string())
}

/// Claim-time capability check using the original Einsum-12 contract.
///
/// This compatibility wrapper intentionally does not inspect node metadata or
/// infer a schema from the operand dtypes. Model/provider paths that have an
/// effective opset must call [`unsupported_reason_for_opset`] instead.
pub fn unsupported_reason(
    node: &Node,
    shapes: &[Shape],
    input_dtypes: &[DataType],
    layouts: &[TensorLayout],
) -> Option<String> {
    unsupported_reason_for_opset(node, 12, shapes, input_dtypes, layouts)
}

/// Claim-time capability check for a model's effective ONNX opset.
pub fn unsupported_reason_for_opset(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    input_dtypes: &[DataType],
    layouts: &[TensorLayout],
) -> Option<String> {
    recorded_unsupported_reason(node, opset, shapes, input_dtypes, layouts, false)
}

pub(crate) fn unsupported_reason_for_native_opset(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    input_dtypes: &[DataType],
    layouts: &[TensorLayout],
) -> Option<String> {
    recorded_unsupported_reason(node, opset, shapes, input_dtypes, layouts, true)
}

fn recorded_unsupported_reason(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    input_dtypes: &[DataType],
    layouts: &[TensorLayout],
    native_runtime: bool,
) -> Option<String> {
    let reason =
        unsupported_reason_impl(node, opset, shapes, input_dtypes, layouts, native_runtime);
    if let Some(reason) = &reason {
        CLAIM_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        *LAST_FALLBACK_REASON
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = Some(reason.clone());
    }
    reason
}

pub struct EinsumFactory {
    pub runtime: Arc<CudaRuntime>,
}

/// Route override used by conformance and benchmark harnesses.
///
/// Production execution uses [`Auto`](Self::Auto). The forced variants exist so
/// tests can prove that both the universal and optimized native paths actually
/// execute instead of inferring a route from the equation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EinsumRouteOverride {
    #[default]
    Auto,
    GenericNative,
    Optimized,
    CudaCublas,
}

impl KernelFactory for EinsumFactory {
    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let equation = equation(node)?.to_owned();
        let input_shape_refs = input_shapes.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let schema = EinsumSchema::resolve(node.local_opset().unwrap_or(12))
            .map_err(|error| EpError::KernelFailed(format!("cuda_ep Einsum: {error}")))?;
        let plan = EinsumShapePlan::build_for_schema(&equation, &input_shape_refs, schema)
            .map_err(|error| {
                EpError::KernelFailed(format!("cuda_ep Einsum `{equation}`: {error}"))
            })?;
        Ok(Box::new(EinsumKernel {
            runtime: self.runtime.clone(),
            input_shapes: input_shapes.to_vec(),
            plan: Arc::new(plan),
            arithmetic_execution: Mutex::new(ArithmeticWarmState::default()),
            view_metadata: Mutex::new(PersistentMetadata::new(self.runtime.clone())),
            view_materialization: Mutex::new(None),
            view_alias_warmed: AtomicBool::new(false),
            last_call_capture_safe: AtomicBool::new(false),
            last_route: Mutex::new(None),
        }))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ContractionLayout {
    dtype: DataType,
    output_shape: Vec<usize>,
    batch_shape: Vec<usize>,
    m: usize,
    k: usize,
    n: usize,
    left_order: StorageOrder,
    right_order: StorageOrder,
    left_batch_stride: usize,
    right_batch_stride: usize,
}

fn checked_product(values: &[usize], target: &str) -> Result<usize> {
    values.iter().try_fold(1usize, |product, &value| {
        product.checked_mul(value).ok_or_else(|| {
            EpError::KernelFailed(format!("cuda_ep Einsum: {target} product overflows usize"))
        })
    })
}

fn operand_batch_stride(
    operand: &EinsumOperandPlan,
    order: &[Option<usize>],
    batch_shape: &[usize],
    input_shape: &[usize],
    matrix_elements: usize,
) -> Result<usize> {
    let mut operand_batch = Vec::with_capacity(batch_shape.len());
    for (&axis, &output_dim) in order.iter().take(batch_shape.len()).zip(batch_shape) {
        let dim = match axis {
            Some(axis) => input_shape[physical_axis(operand, axis)?],
            None => 1,
        };
        if dim != 1 && dim != output_dim {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Einsum: operand #{} batch extent {dim} does not broadcast to {output_dim}",
                operand.input()
            )));
        }
        operand_batch.push(dim);
    }
    if batch_shape.iter().all(|&dim| dim == 1) || operand_batch.iter().all(|&dim| dim == 1) {
        return Ok(0);
    }
    if operand_batch == batch_shape {
        return Ok(matrix_elements);
    }
    Err(not_implemented(format!(
        "Einsum operand #{} uses partial multi-axis batch broadcasting {:?} -> {:?}; cuBLASLt supports this lowering only when the whole operand batch is equal or stride-zero broadcast",
        operand.input(),
        operand_batch,
        batch_shape
    )))
}

fn concrete_contraction_layout(
    plan: &EinsumShapePlan,
    contraction: &EinsumContractionPlan,
    input_shapes: &[Vec<usize>],
    dtype: DataType,
) -> Result<ContractionLayout> {
    let [left_shape, right_shape] = input_shapes else {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep Einsum `{}`: GEMM/BMM lowering requires exactly two inputs",
            plan.equation()
        )));
    };
    let shapes = [left_shape.as_slice(), right_shape.as_slice()];
    let output_shape = plan
        .resolve_concrete_output_shape(&shapes)
        .map_err(|error| {
            EpError::KernelFailed(format!("cuda_ep Einsum `{}`: {error}", plan.equation()))
        })?;
    let geometry = plan
        .resolve_concrete_gemm_geometry(&shapes)
        .map_err(|error| {
            EpError::KernelFailed(format!("cuda_ep Einsum `{}`: {error}", plan.equation()))
        })?
        .ok_or_else(|| {
            EpError::KernelFailed(format!(
                "cuda_ep Einsum `{}`: canonical plan lost its GEMM geometry",
                plan.equation()
            ))
        })?;
    let [left, right] = plan.operands() else {
        unreachable!("the concrete input count was checked above");
    };
    let left_order = storage_order(
        left,
        contraction.left_axis_order(),
        contraction.batch_axes().len(),
        contraction.left_free_axes().len(),
    )?;
    let right_order = storage_order(
        right,
        contraction.right_axis_order(),
        contraction.batch_axes().len(),
        contraction.contract_axes().len(),
    )?;
    let left_matrix = geometry.m().checked_mul(geometry.k()).ok_or_else(|| {
        EpError::KernelFailed("cuda_ep Einsum: left matrix element count overflows usize".into())
    })?;
    let right_matrix = geometry.k().checked_mul(geometry.n()).ok_or_else(|| {
        EpError::KernelFailed("cuda_ep Einsum: right matrix element count overflows usize".into())
    })?;
    let left_batch_stride = operand_batch_stride(
        left,
        contraction.left_axis_order(),
        geometry.batch_shape(),
        left_shape,
        left_matrix,
    )?;
    let right_batch_stride = operand_batch_stride(
        right,
        contraction.right_axis_order(),
        geometry.batch_shape(),
        right_shape,
        right_matrix,
    )?;
    Ok(ContractionLayout {
        dtype,
        output_shape,
        batch_shape: geometry.batch_shape().to_vec(),
        m: geometry.m(),
        k: geometry.k(),
        n: geometry.n(),
        left_order,
        right_order,
        left_batch_stride,
        right_batch_stride,
    })
}

enum ExecutionKind {
    NoOp,
    ZeroFill,
    Gemm(CachedGemm),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ArithmeticTensorSignature {
    pub(super) device: DeviceId,
    pub(super) raw_base_pointer: CUdeviceptr,
    pub(super) byte_offset: usize,
    pub(super) effective_pointer: CUdeviceptr,
    pub(super) dtype: DataType,
    pub(super) shape: Vec<usize>,
    pub(super) strides: Vec<i64>,
}

impl ArithmeticTensorSignature {
    fn input(input: &TensorView) -> Self {
        Self {
            device: input.device,
            raw_base_pointer: cuptr(input.data.0),
            byte_offset: input.byte_offset,
            effective_pointer: cuptr(input.data_ptr::<u8>() as *const c_void),
            dtype: input.dtype,
            shape: input.shape.to_vec(),
            strides: input.strides.to_vec(),
        }
    }

    fn output(output: &TensorMut) -> Self {
        Self {
            device: output.device,
            raw_base_pointer: cuptr(output.data.0 as *const c_void),
            byte_offset: output.byte_offset,
            effective_pointer: cuptr(
                (output.data.0 as *const u8).wrapping_add(output.byte_offset) as *const c_void,
            ),
            dtype: output.dtype,
            shape: output.shape.to_vec(),
            strides: output.strides.to_vec(),
        }
    }

    fn mismatch_reason(&self, current: &Self, label: &str) -> Option<String> {
        if self.device != current.device {
            return Some(format!(
                "{label} device changed from {:?} to {:?}",
                self.device, current.device
            ));
        }
        if self.raw_base_pointer != current.raw_base_pointer {
            return Some(format!(
                "{label} raw base pointer changed from {:#x} to {:#x}",
                self.raw_base_pointer, current.raw_base_pointer
            ));
        }
        if self.byte_offset != current.byte_offset {
            return Some(format!(
                "{label} byte offset changed from {} to {}",
                self.byte_offset, current.byte_offset
            ));
        }
        if self.effective_pointer != current.effective_pointer {
            return Some(format!(
                "{label} effective pointer changed from {:#x} to {:#x}",
                self.effective_pointer, current.effective_pointer
            ));
        }
        if self.dtype != current.dtype {
            return Some(format!(
                "{label} dtype changed from {:?} to {:?}",
                self.dtype, current.dtype
            ));
        }
        if self.shape != current.shape {
            return Some(format!(
                "{label} shape changed from {:?} to {:?}",
                self.shape, current.shape
            ));
        }
        if self.strides != current.strides {
            return Some(format!(
                "{label} strides changed from {:?} to {:?}",
                self.strides, current.strides
            ));
        }
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ArithmeticAliasProof {
    OutputDisjointFromEveryInput,
}

/// Complete identity and route-safety authority for one arithmetic execution.
///
/// The owned snapshot binds every fact used to derive device addresses plus
/// the overlap proof that permits an out-of-place arithmetic launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ArithmeticExecutionSignature {
    pub(super) inputs: Vec<ArithmeticTensorSignature>,
    pub(super) output: ArithmeticTensorSignature,
    alias_proof: ArithmeticAliasProof,
}

impl ArithmeticExecutionSignature {
    fn new(inputs: &[TensorView], output: &TensorMut, alias_proof: ArithmeticAliasProof) -> Self {
        Self {
            inputs: inputs
                .iter()
                .map(ArithmeticTensorSignature::input)
                .collect(),
            output: ArithmeticTensorSignature::output(output),
            alias_proof,
        }
    }

    pub(super) fn mismatch_reason(&self, current: &Self) -> Option<String> {
        if self.inputs.len() != current.inputs.len() {
            return Some(format!(
                "input count changed from {} to {}",
                self.inputs.len(),
                current.inputs.len()
            ));
        }
        for (index, (warmed, current)) in self.inputs.iter().zip(&current.inputs).enumerate() {
            if let Some(reason) = warmed.mismatch_reason(current, &format!("input #{index}")) {
                return Some(reason);
            }
        }
        if let Some(reason) = self.output.mismatch_reason(&current.output, "output") {
            return Some(reason);
        }
        if self.alias_proof != current.alias_proof {
            return Some(format!(
                "alias/overlap proof changed from {:?} to {:?}",
                self.alias_proof, current.alias_proof
            ));
        }
        None
    }

    fn validate_tensor_device(
        actual: DeviceId,
        expected: DeviceId,
        label: &str,
        equation: &str,
    ) -> Result<()> {
        if actual != expected {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Einsum `{equation}`: {label} is on {actual:?}, but the active CUDA \
                 execution provider owns {expected:?}; move or allocate the tensor on the active \
                 CUDA device before execution"
            )));
        }
        Ok(())
    }

    pub(super) fn validate_device_ownership(
        &self,
        expected: DeviceId,
        equation: &str,
    ) -> Result<()> {
        for (index, input) in self.inputs.iter().enumerate() {
            Self::validate_tensor_device(
                input.device,
                expected,
                &format!("input #{index}"),
                equation,
            )?;
        }
        Self::validate_tensor_device(self.output.device, expected, "output", equation)
    }

    pub(super) fn validate_alias_proof(&self, equation: &str) -> Result<()> {
        if self.alias_proof != ArithmeticAliasProof::OutputDisjointFromEveryInput {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Einsum `{equation}`: semantic execution signature has no proof that the \
                 output is disjoint from every input"
            )));
        }
        Ok(())
    }

    fn pointers(&self) -> ContractionPointers {
        ContractionPointers {
            a: self
                .inputs
                .first()
                .map_or(0, |input| input.effective_pointer),
            b: self
                .inputs
                .get(1)
                .map_or(0, |input| input.effective_pointer),
            c: self.output.effective_pointer,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DirectExecutionMetadata {
    // Tensor identity and layout interpretation are exact. The retained
    // cuBLASLt alignment contract is also revalidated before every reuse.
    signature: ArithmeticExecutionSignature,
    layout: ContractionLayout,
}

impl DirectExecutionMetadata {
    fn mismatch_reason(&self, current: &Self) -> Option<String> {
        if let Some(reason) = self.signature.mismatch_reason(&current.signature) {
            return Some(format!("direct {reason}"));
        }
        if self.layout != current.layout {
            return Some(format!(
                "direct contraction interpretation changed from {:?} to {:?}",
                self.layout, current.layout
            ));
        }
        None
    }
}

/// Single authority for both selecting and reusing the direct cuBLASLt route.
enum DirectRouteEligibility {
    Eligible(DirectExecutionMetadata),
    Ineligible(String),
}

struct CachedExecution {
    metadata: DirectExecutionMetadata,
    kind: ExecutionKind,
}

struct CachedGemm {
    plan: CaptureStridedBatchedGemmPlan,
}

impl CachedGemm {
    fn params(
        &self,
        layout: &ContractionLayout,
        a: CUdeviceptr,
        b: CUdeviceptr,
        c: CUdeviceptr,
    ) -> Result<StridedBatchedGemmParams> {
        Ok(StridedBatchedGemmParams {
            dtype: einsum_dtype(layout.dtype)?,
            a,
            b,
            c,
            m: layout.m,
            k: layout.k,
            n: layout.n,
            batch: checked_product(&layout.batch_shape, "batch")?,
            transpose_a: layout.left_order == StorageOrder::Transposed,
            transpose_b: layout.right_order == StorageOrder::Transposed,
            a_batch_stride: layout.left_batch_stride,
            b_batch_stride: layout.right_batch_stride,
        })
    }

    fn supports(
        &self,
        layout: &ContractionLayout,
        a: CUdeviceptr,
        b: CUdeviceptr,
        c: CUdeviceptr,
    ) -> Result<bool> {
        Ok(self.plan.supports(&self.params(layout, a, b, c)?))
    }

    fn launch(
        &self,
        layout: &ContractionLayout,
        runtime: &CudaRuntime,
        pointers: ContractionPointers,
        workspace: Option<WorkspaceView>,
        capturing: bool,
    ) -> Result<CUdeviceptr> {
        let params = self.params(layout, pointers.a, pointers.b, pointers.c)?;
        let bytes = self.plan.workspace_bytes();
        let used = direct_workspace(bytes, workspace)?;
        let pointer = if bytes == 0 {
            0
        } else {
            cuptr(used.ptr().0.cast_const())
        };
        if capturing && bytes != 0 {
            runtime
                .require_registered_workspace_capture(used, "Einsum direct cuBLASLt workspace")?;
        }
        // SAFETY: exact actual-I/O algorithm/layout proof, disjoint outputs and
        // complete caller backing; stream/request completion belongs to caller.
        unsafe {
            self.plan
                .launch(runtime.blas(), runtime.stream_ptr(), &params, pointer)
        }?;
        Ok(pointer)
    }

    fn algorithm_contract(&self) -> RowMajorGemmAlgorithmContract {
        self.plan.algorithm_contract()
    }

    fn workspace_bytes(&self) -> usize {
        self.plan.workspace_bytes()
    }
}

fn direct_workspace(bytes: usize, workspace: Option<WorkspaceView>) -> Result<WorkspaceView> {
    let layout = std::alloc::Layout::from_size_align(bytes, blas::WORKSPACE_ALIGNMENT)
        .map_err(|_| EpError::KernelFailed(format!("cuda_ep Einsum: direct workspace {bytes} bytes exceeds addressable capacity; reduce the contraction")))?;
    let [used] = WorkspaceLayout::new([layout])?
        .bind(workspace)
        .map_err(|source| EpError::Backend {
            operation: "bind Einsum direct caller workspace",
            source: Box::new(source),
        })?;
    Ok(used)
}

enum ArithmeticExecution {
    Direct(CachedExecution),
    Semantic(CudaEinsumPlan),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ArithmeticRequest {
    route: EinsumRouteOverride,
    memory_ceiling_bytes: u128,
}

#[derive(Clone, Copy, Debug)]
struct ContractionPointers {
    a: CUdeviceptr,
    b: CUdeviceptr,
    c: CUdeviceptr,
}

struct ArithmeticExecutionSnapshot {
    request: ArithmeticRequest,
    execution: ArithmeticExecution,
}

impl ArithmeticExecutionSnapshot {
    fn mismatch_reason(
        &self,
        request: ArithmeticRequest,
        direct_eligibility: &DirectRouteEligibility,
        signature: &ArithmeticExecutionSignature,
        pointers: ContractionPointers,
    ) -> Result<Option<String>> {
        if self.request != request {
            return Ok(Some(format!(
                "execution request changed from {:?} to {:?}",
                self.request, request
            )));
        }
        match &self.execution {
            ArithmeticExecution::Direct(cached) => match direct_eligibility {
                DirectRouteEligibility::Ineligible(reason) => Ok(Some(reason.clone())),
                DirectRouteEligibility::Eligible(current) => {
                    if let Some(reason) = cached.metadata.mismatch_reason(current) {
                        return Ok(Some(reason));
                    }
                    let layout = &cached.metadata.layout;
                    match &cached.kind {
                        ExecutionKind::Gemm(gemm)
                            if !gemm.supports(layout, pointers.a, pointers.b, pointers.c)? =>
                        {
                            Ok(Some(format!(
                                "direct effective pointers a={:#x}, b={:#x}, c={:#x} do not \
                                 satisfy the warmed cuBLASLt alignment contract {:?}; byte \
                                 offsets are inputs={:?}, output={}",
                                pointers.a,
                                pointers.b,
                                pointers.c,
                                gemm.algorithm_contract(),
                                current
                                    .signature
                                    .inputs
                                    .iter()
                                    .map(|input| input.byte_offset)
                                    .collect::<Vec<_>>(),
                                current.signature.output.byte_offset
                            )))
                        }
                        ExecutionKind::Gemm(_) | ExecutionKind::NoOp | ExecutionKind::ZeroFill => {
                            Ok(None)
                        }
                    }
                }
            },
            ArithmeticExecution::Semantic(plan) => {
                let requested = match request.route {
                    EinsumRouteOverride::Auto => RequestedRoute::Auto,
                    EinsumRouteOverride::GenericNative => RequestedRoute::GenericNative,
                    EinsumRouteOverride::Optimized => RequestedRoute::Optimized,
                    EinsumRouteOverride::CudaCublas => {
                        return Ok(Some(
                            "forced cuBLASLt cannot reuse a warmed semantic snapshot".into(),
                        ));
                    }
                };
                if plan.matches(requested, request.memory_ceiling_bytes, signature) {
                    Ok(None)
                } else {
                    Ok(plan.mismatch_reason(signature).map_or_else(
                        || Some("semantic route request or memory ceiling changed".into()),
                        |reason| Some(format!("semantic {reason}")),
                    ))
                }
            }
        }
    }

    fn requirement(&self) -> WorkspaceRequirement {
        match &self.execution {
            ArithmeticExecution::Direct(CachedExecution {
                kind: ExecutionKind::Gemm(gemm),
                ..
            }) => blas::governed_workspace_requirement(gemm.workspace_bytes()),
            ArithmeticExecution::Semantic(plan) => plan.requirement(),
            _ => WorkspaceRequirement::NONE,
        }
    }
    fn resources(&self) -> Vec<DeviceGraphResource> {
        match &self.execution {
            ArithmeticExecution::Direct(_) => Vec::new(),
            ArithmeticExecution::Semantic(plan) => plan.resources(),
        }
    }
}

#[derive(Default)]
struct ArithmeticWarmState {
    published: Option<ArithmeticExecutionSnapshot>,
    prepared: Option<PreparedArithmetic>,
}

enum PreparedArithmetic {
    Direct {
        snapshot: Box<ArithmeticExecutionSnapshot>,
        setup_ns: u64,
    },
    SemanticRecipe {
        request: ArithmeticRequest,
        recipe: Box<CudaEinsumRecipe>,
        setup_ns: u64,
    },
    SemanticProgram {
        request: ArithmeticRequest,
        program: Box<CudaEinsumProgram>,
        setup_ns: u64,
    },
}
impl PreparedArithmetic {
    fn setup_ns(&self) -> u64 {
        match self {
            Self::Direct { setup_ns, .. }
            | Self::SemanticRecipe { setup_ns, .. }
            | Self::SemanticProgram { setup_ns, .. } => *setup_ns,
        }
    }
    fn set_setup_ns(&mut self, value: u64) {
        match self {
            Self::Direct { setup_ns, .. }
            | Self::SemanticRecipe { setup_ns, .. }
            | Self::SemanticProgram { setup_ns, .. } => *setup_ns = value,
        }
    }
    fn matches(
        &self,
        request: ArithmeticRequest,
        eligibility: &DirectRouteEligibility,
        signature: &ArithmeticExecutionSignature,
        pointers: ContractionPointers,
    ) -> Result<bool> {
        match self {
            Self::Direct { snapshot, .. } => Ok(snapshot
                .mismatch_reason(request, eligibility, signature, pointers)?
                .is_none()),
            Self::SemanticRecipe {
                request: prepared,
                recipe,
                ..
            } => Ok(*prepared == request && recipe.matches(signature)),
            Self::SemanticProgram {
                request: prepared,
                program,
                ..
            } => Ok(*prepared == request && program.matches(signature)),
        }
    }
    fn preparation(&self) -> WorkspaceExecutionPreparation {
        match self {
            Self::Direct { snapshot, .. } => {
                WorkspaceExecutionPreparation::Ready(snapshot.requirement())
            }
            Self::SemanticRecipe { recipe, .. } => {
                WorkspaceExecutionPreparation::Bind(recipe.prefix_requirement())
            }
            Self::SemanticProgram { program, .. } => {
                WorkspaceExecutionPreparation::Ready(program.requirement())
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ViewMaterialization {
    dtype: DataType,
    input_shape: Vec<usize>,
    input_strides: Vec<i64>,
    output_shape: Vec<usize>,
    metadata: Vec<u64>,
}

impl ViewMaterialization {
    fn matches(&self, input: &TensorView, output: &TensorMut) -> bool {
        self.dtype == input.dtype
            && self.input_shape.as_slice() == input.shape
            && self.input_strides.as_slice() == input.strides
            && self.output_shape.as_slice() == output.shape
    }
}

pub struct EinsumKernel {
    runtime: Arc<CudaRuntime>,
    input_shapes: Vec<Vec<usize>>,
    plan: Arc<EinsumShapePlan>,
    arithmetic_execution: Mutex<ArithmeticWarmState>,
    view_metadata: Mutex<PersistentMetadata>,
    view_materialization: Mutex<Option<ViewMaterialization>>,
    view_alias_warmed: AtomicBool,
    last_call_capture_safe: AtomicBool,
    last_route: Mutex<Option<CudaEinsumRoute>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeviceByteRange {
    start: u64,
    end: u64,
}

fn checked_nonnegative_strided_byte_range(
    base: CUdeviceptr,
    byte_offset: usize,
    dtype: DataType,
    shape: &[usize],
    strides: &[i64],
    context: &str,
) -> Result<Option<DeviceByteRange>> {
    if shape.len() != strides.len() {
        return Err(EpError::KernelFailed(format!(
            "{context}: shape rank {} does not match stride rank {}; provide a valid tensor view",
            shape.len(),
            strides.len()
        )));
    }
    if let Some((axis, stride)) = strides
        .iter()
        .copied()
        .enumerate()
        .find(|(_, stride)| *stride < 0)
    {
        return Err(not_implemented(format!(
            "{context} with negative stride {stride} on axis {axis}; execute through the zero-copy view path"
        )));
    }
    if shape.contains(&0) {
        return Ok(None);
    }
    let element_bytes = u64::try_from(dtype.byte_size()).map_err(|_| {
        EpError::KernelFailed(format!(
            "{context}: element byte size does not fit u64 device addressing"
        ))
    })?;
    if element_bytes == 0 {
        return Err(EpError::KernelFailed(format!(
            "{context}: dtype {dtype:?} has no fixed-width addressable element size"
        )));
    }
    let offset = u64::try_from(byte_offset).map_err(|_| {
        EpError::KernelFailed(format!(
            "{context}: byte_offset {byte_offset} does not fit u64 device addressing"
        ))
    })?;
    let start = base.checked_add(offset).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{context}: address range overflows u64 while adding base {base:#x} and byte_offset {byte_offset}; use a view whose byte offset, shape, and strides fit device addressing"
        ))
    })?;
    let max_element_offset = shape.iter().zip(strides).enumerate().try_fold(
        0u64,
        |offset, (axis, (&dim, &stride))| {
            let dim_extent = u64::try_from(dim - 1).map_err(|_| {
                EpError::KernelFailed(format!(
                    "{context}: axis {axis} extent {} does not fit u64 device addressing",
                    dim - 1
                ))
            })?;
            let stride = u64::try_from(stride).expect("negative strides were rejected above");
            let axis_extent = dim_extent.checked_mul(stride).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "{context}: address range overflows u64 for shape {shape:?}, strides {strides:?}, byte_offset {byte_offset} at axis {axis}; use a smaller validated view"
                ))
            })?;
            offset.checked_add(axis_extent).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "{context}: address range overflows u64 while summing shape {shape:?}, strides {strides:?}, byte_offset {byte_offset}; use a smaller validated view"
                ))
            })
        },
    )?;
    let span = max_element_offset
        .checked_mul(element_bytes)
        .and_then(|bytes| bytes.checked_add(element_bytes))
        .ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{context}: address range overflows u64 converting shape {shape:?} and strides {strides:?} to bytes for {dtype:?}; use a smaller validated view"
            ))
        })?;
    let end = start.checked_add(span).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{context}: address range overflows u64 from start {start:#x} with byte span {span}; use a view whose byte offset, shape, and strides fit device addressing"
        ))
    })?;
    Ok(Some(DeviceByteRange { start, end }))
}

fn overlaps(left: Option<DeviceByteRange>, right: Option<DeviceByteRange>) -> bool {
    matches!((left, right), (Some(left), Some(right)) if left.start < right.end && right.start < left.end)
}

fn checked_strided_byte_range(
    base: CUdeviceptr,
    byte_offset: usize,
    dtype: DataType,
    shape: &[usize],
    strides: &[i64],
    context: &str,
) -> Result<Option<DeviceByteRange>> {
    if shape.len() != strides.len() {
        return Err(EpError::KernelFailed(format!(
            "{context}: shape rank {} does not match stride rank {}",
            shape.len(),
            strides.len()
        )));
    }
    if shape.contains(&0) {
        return Ok(None);
    }
    let element_bytes = i128::try_from(dtype.byte_size()).map_err(|_| {
        EpError::KernelFailed(format!(
            "{context}: element byte size does not fit checked device addressing"
        ))
    })?;
    if element_bytes == 0 {
        return Err(EpError::KernelFailed(format!(
            "{context}: dtype {dtype:?} has no fixed-width addressable element size"
        )));
    }
    let origin = i128::from(base)
        .checked_add(i128::try_from(byte_offset).map_err(|_| {
            EpError::KernelFailed(format!(
                "{context}: byte_offset {byte_offset} does not fit checked device addressing"
            ))
        })?)
        .ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{context}: address overflow while adding base and byte offset"
            ))
        })?;
    let mut minimum = 0i128;
    let mut maximum = 0i128;
    for (axis, (&dimension, &stride)) in shape.iter().zip(strides).enumerate() {
        let extent = i128::try_from(dimension - 1).map_err(|_| {
            EpError::KernelFailed(format!(
                "{context}: axis {axis} extent does not fit checked device addressing"
            ))
        })?;
        let contribution = extent.checked_mul(i128::from(stride)).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{context}: address range overflow for shape {shape:?} and strides {strides:?}"
            ))
        })?;
        if contribution < 0 {
            minimum = minimum.checked_add(contribution).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "{context}: minimum address range overflow for shape {shape:?} and strides {strides:?}"
                ))
            })?;
        } else {
            maximum = maximum.checked_add(contribution).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "{context}: maximum address range overflow for shape {shape:?} and strides {strides:?}"
                ))
            })?;
        }
    }
    let start = origin
        .checked_add(minimum.checked_mul(element_bytes).ok_or_else(|| {
            EpError::KernelFailed(format!("{context}: minimum byte address overflow"))
        })?)
        .ok_or_else(|| EpError::KernelFailed(format!("{context}: start address overflow")))?;
    let end = origin
        .checked_add(maximum.checked_mul(element_bytes).ok_or_else(|| {
            EpError::KernelFailed(format!("{context}: maximum byte address overflow"))
        })?)
        .and_then(|address| address.checked_add(element_bytes))
        .ok_or_else(|| EpError::KernelFailed(format!("{context}: end address overflow")))?;
    let start = u64::try_from(start).map_err(|_| {
        EpError::KernelFailed(format!(
            "{context}: negative addressed byte range; byte_offset does not cover the negative stride"
        ))
    })?;
    let end = u64::try_from(end).map_err(|_| {
        EpError::KernelFailed(format!("{context}: addressed byte range exceeds u64"))
    })?;
    Ok(Some(DeviceByteRange { start, end }))
}

impl EinsumKernel {
    fn record_route(&self, route: CudaEinsumRoute) {
        if route != CudaEinsumRoute::CudaCublas {
            *LAST_CUBLAS_ALGORITHM_CONTRACT
                .lock()
                .unwrap_or_else(|error| error.into_inner()) = None;
        }
        *self
            .last_route
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = Some(route);
        *LAST_ROUTE.lock().unwrap_or_else(|error| error.into_inner()) = Some(route);
    }

    fn validate_common(&self, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<()> {
        if inputs.len() != self.input_shapes.len() || outputs.len() != 1 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Einsum `{}`: expected {} inputs and 1 output, got {} and {}",
                self.plan.equation(),
                self.input_shapes.len(),
                inputs.len(),
                outputs.len()
            )));
        }
        let expected_device = self.expected_device();
        for (index, input) in inputs.iter().enumerate() {
            ArithmeticExecutionSignature::validate_tensor_device(
                input.device,
                expected_device,
                &format!("input #{index}"),
                self.plan.equation(),
            )?;
        }
        ArithmeticExecutionSignature::validate_tensor_device(
            outputs[0].device,
            expected_device,
            "output",
            self.plan.equation(),
        )?;
        let dtype = inputs[0].dtype;
        validate_einsum_dtype(self.plan.schema(), dtype, true)?;
        for (index, (input, expected_shape)) in inputs.iter().zip(&self.input_shapes).enumerate() {
            input.validate().map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep Einsum `{}`: input #{index} is invalid: {error}",
                    self.plan.equation()
                ))
            })?;
            if input.dtype != dtype {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep Einsum `{}`: input #{index} dtype {:?} differs from input #0 dtype {dtype:?}",
                    self.plan.equation(),
                    input.dtype
                )));
            }
            if input.shape != expected_shape {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep Einsum `{}`: input #{index} shape {:?} differs from the warmed shape {expected_shape:?}; request a shape-specialized kernel",
                    self.plan.equation(),
                    input.shape
                )));
            }
        }
        if outputs[0].dtype != dtype {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Einsum `{}`: output dtype {:?} must equal input dtype {dtype:?}",
                self.plan.equation(),
                outputs[0].dtype
            )));
        }
        outputs[0].validate().map_err(|error| {
            EpError::KernelFailed(format!(
                "cuda_ep Einsum `{}`: output is invalid: {error}",
                self.plan.equation()
            ))
        })?;
        let shapes = inputs.iter().map(|input| input.shape).collect::<Vec<_>>();
        let expected = self
            .plan
            .resolve_concrete_output_shape(&shapes)
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep Einsum `{}`: runtime shape validation failed: {error}",
                    self.plan.equation()
                ))
            })?;
        if outputs[0].shape != expected {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Einsum `{}`: output shape {:?} does not match canonical shape {expected:?}",
                self.plan.equation(),
                outputs[0].shape
            )));
        }
        Ok(())
    }

    fn expected_device(&self) -> DeviceId {
        DeviceId::cuda(self.runtime.ordinal())
    }

    fn semantic_signature(
        &self,
        inputs: &[TensorView],
        output: &TensorMut,
    ) -> Result<ArithmeticExecutionSignature> {
        let signature = ArithmeticExecutionSignature::new(
            inputs,
            output,
            ArithmeticAliasProof::OutputDisjointFromEveryInput,
        );
        self.validate_no_output_alias(&signature)?;
        Ok(signature)
    }

    fn compile_contraction(
        &self,
        metadata: DirectExecutionMetadata,
        pointers: ContractionPointers,
    ) -> Result<CachedExecution> {
        let layout = &metadata.layout;
        let output_numel = checked_product(&layout.output_shape, "output")?;
        let kind = if output_numel == 0 {
            ExecutionKind::NoOp
        } else if layout.k == 0 {
            ExecutionKind::ZeroFill
        } else {
            self.runtime
                .staged_warm_cache_mutation("Einsum direct cuBLASLt planning")?;
            let params = StridedBatchedGemmParams {
                dtype: einsum_dtype(layout.dtype)?,
                a: pointers.a,
                b: pointers.b,
                c: pointers.c,
                m: layout.m,
                k: layout.k,
                n: layout.n,
                batch: checked_product(&layout.batch_shape, "batch")?,
                transpose_a: layout.left_order == StorageOrder::Transposed,
                transpose_b: layout.right_order == StorageOrder::Transposed,
                a_batch_stride: layout.left_batch_stride,
                b_batch_stride: layout.right_batch_stride,
            };
            let plan = blas::plan_capture_strided_batched_gemm(self.runtime.blas(), &params)?;
            let workspace_bytes = plan.workspace_bytes();
            if workspace_bytes > WORKSPACE_BYTES {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep Einsum `{}`: cuBLASLt selected {workspace_bytes} workspace bytes, above the {WORKSPACE_BYTES}-byte bound",
                    self.plan.equation()
                )));
            }
            ExecutionKind::Gemm(CachedGemm { plan })
        };
        Ok(CachedExecution { metadata, kind })
    }

    fn ensure_arithmetic_prepared(
        &self,
        state: &mut ArithmeticWarmState,
        request: ArithmeticRequest,
        pointers: ContractionPointers,
        signature: &ArithmeticExecutionSignature,
        direct_eligibility: &DirectRouteEligibility,
        observe_capture: impl FnOnce() -> Result<bool>,
    ) -> Result<bool> {
        let mismatch = match state.published.as_ref() {
            Some(snapshot) => {
                snapshot.mismatch_reason(request, direct_eligibility, signature, pointers)?
            }
            None => Some("no arithmetic execution snapshot has been warmed".into()),
        };
        if mismatch.is_none() {
            // This only reports the immutable plan's requirement. If caller
            // backing was retired, provider cold admission independently
            // rejects real capture before any quota/owner mutation.
            state.prepared = None;
            return Ok(true);
        }
        // Includes a staged-but-unpublished Bind: never defer this check until
        // after the caller could attempt cold prefix admission.
        if observe_capture()? {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Einsum `{}`: cannot reuse the warmed arithmetic snapshot during CUDA graph capture because {}. HOW: abort capture and eagerly warm this exact route/layout first",
                self.plan.equation(),
                mismatch.unwrap()
            )));
        }
        if let Some(prepared) = state.prepared.as_ref()
            && prepared.matches(request, direct_eligibility, signature, pointers)?
        {
            return Ok(false);
        }
        let start = Instant::now();
        let direct = match request.route {
            EinsumRouteOverride::Auto | EinsumRouteOverride::CudaCublas => match direct_eligibility
            {
                DirectRouteEligibility::Eligible(metadata) => {
                    match self.compile_contraction(metadata.clone(), pointers) {
                        Ok(cached) => Some(cached),
                        Err(_) if request.route == EinsumRouteOverride::Auto => None,
                        Err(error) => return Err(error),
                    }
                }
                DirectRouteEligibility::Ineligible(reason) => {
                    if request.route == EinsumRouteOverride::CudaCublas {
                        return Err(not_implemented(format!(
                            "Einsum `{}` cannot take the forced cuBLASLt route: {reason}",
                            self.plan.equation()
                        )));
                    }
                    None
                }
            },
            EinsumRouteOverride::GenericNative | EinsumRouteOverride::Optimized => None,
        };
        let mut prepared = match direct {
            Some(cached) => PreparedArithmetic::Direct {
                snapshot: Box::new(ArithmeticExecutionSnapshot {
                    request,
                    execution: ArithmeticExecution::Direct(cached),
                }),
                setup_ns: 0,
            },
            None => {
                let requested = match request.route {
                    EinsumRouteOverride::Auto => RequestedRoute::Auto,
                    EinsumRouteOverride::GenericNative => RequestedRoute::GenericNative,
                    EinsumRouteOverride::Optimized => RequestedRoute::Optimized,
                    EinsumRouteOverride::CudaCublas => return Err(EpError::KernelFailed("cuda_ep Einsum: forced cuBLASLt lost its prepared host plan; repeat actual-view refinement".into())),
                };
                let recipe = CudaEinsumRecipe::build(
                    Arc::clone(&self.plan),
                    signature.clone(),
                    requested,
                    request.memory_ceiling_bytes,
                )?;
                if recipe.needs_binding() {
                    PreparedArithmetic::SemanticRecipe {
                        request,
                        recipe: Box::new(recipe),
                        setup_ns: 0,
                    }
                } else {
                    PreparedArithmetic::SemanticProgram {
                        request,
                        program: Box::new(recipe.prepare_algorithms(&self.runtime, None)?),
                        setup_ns: 0,
                    }
                }
            }
        };
        prepared.set_setup_ns(start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64);
        state.prepared = Some(prepared);
        Ok(false)
    }

    fn prepare_workspace_for_request(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        route: EinsumRouteOverride,
        memory_ceiling_bytes: u128,
    ) -> Result<WorkspaceExecutionPreparation> {
        let result = (|| {
            self.validate_common(inputs, outputs)?;
            if route == EinsumRouteOverride::Auto && self.is_view_dispatch(inputs, outputs) {
                return Ok(WorkspaceExecutionPreparation::Ready(
                    WorkspaceRequirement::NONE,
                ));
            }
            let signature = self.semantic_signature(inputs, &outputs[0])?;
            let eligibility = self.direct_route_eligibility(inputs, &outputs[0], signature.clone());
            let mut state = self.arithmetic_execution.lock().map_err(|_| {
                EpError::KernelFailed("cuda_ep Einsum: arithmetic preparation lock poisoned; inspect the prior panic and recreate the kernel".into())
            })?;
            let hit = self.ensure_arithmetic_prepared(
                &mut state,
                ArithmeticRequest {
                    route,
                    memory_ceiling_bytes,
                },
                signature.pointers(),
                &signature,
                &eligibility,
                || self.runtime.is_capturing(),
            )?;
            Ok(if hit {
                WorkspaceExecutionPreparation::Ready(
                    state.published.as_ref().unwrap().requirement(),
                )
            } else {
                state.prepared.as_ref().unwrap().preparation()
            })
        })();
        if result.is_err() {
            self.last_call_capture_safe.store(false, Ordering::Relaxed);
        }
        result
    }

    fn prepare_bound_workspace(
        &self,
        prefix: Option<WorkspaceView>,
    ) -> Result<WorkspaceRequirement> {
        let result = (|| {
            if self.runtime.is_capturing()? {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep Einsum `{}`: cannot select a cold bound algorithm while recording; abort capture and eagerly prepare the exact workspace first",
                    self.plan.equation()
                )));
            }
            let mut state = self.arithmetic_execution.lock().map_err(|_| {
                EpError::KernelFailed(
                    "cuda_ep Einsum: bound preparation lock poisoned; recreate the kernel".into(),
                )
            })?;
            if !matches!(
                state.prepared,
                Some(PreparedArithmetic::SemanticRecipe { .. })
            ) {
                return Err(EpError::KernelFailed("cuda_ep Einsum: no staged semantic recipe awaits a prefix; repeat actual-view preparation before binding workspace".into()));
            }
            let PreparedArithmetic::SemanticRecipe {
                request,
                recipe,
                setup_ns,
            } = state.prepared.take().unwrap()
            else {
                unreachable!()
            };
            let start = Instant::now();
            let program = recipe.prepare_algorithms(&self.runtime, prefix)?;
            let requirement = program.requirement();
            let setup_ns = setup_ns
                .saturating_add(start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64);
            state.prepared = Some(PreparedArithmetic::SemanticProgram {
                request,
                program: Box::new(program),
                setup_ns,
            });
            Ok(requirement)
        })();
        if result.is_err() {
            self.last_call_capture_safe.store(false, Ordering::Relaxed);
        }
        result
    }

    fn run_arithmetic(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        requested: EinsumRouteOverride,
        memory_ceiling_bytes: u128,
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        self.validate_common(inputs, outputs)?;
        let signature = self.semantic_signature(inputs, &outputs[0])?;
        let pointers = signature.pointers();
        let direct_eligibility =
            self.direct_route_eligibility(inputs, &outputs[0], signature.clone());
        let request = ArithmeticRequest {
            route: requested,
            memory_ceiling_bytes,
        };
        // Observe once for this execution; launch helpers reuse the result,
        // never a flag saved across preparation or caller admission.
        let capturing = self.runtime.is_capturing()?;
        let mut state = self.arithmetic_execution.lock().map_err(|_| {
            EpError::KernelFailed(format!(
                "cuda_ep Einsum `{}`: arithmetic execution-snapshot lock was poisoned",
                self.plan.equation()
            ))
        })?;
        let cache_hit = self.ensure_arithmetic_prepared(
            &mut state,
            request,
            pointers,
            &signature,
            &direct_eligibility,
            || Ok(capturing),
        )?;
        let start = Instant::now();
        let mut candidate = if cache_hit {
            PLAN_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
            None
        } else {
            let staged = state
                .prepared
                .take()
                .expect("host preparation must stage a choice");
            let setup_ns = staged.setup_ns();
            let snapshot = match staged {
                PreparedArithmetic::Direct { snapshot, .. } => *snapshot,
                PreparedArithmetic::SemanticProgram { program, .. } => ArithmeticExecutionSnapshot { request, execution: ArithmeticExecution::Semantic(program.into_plan()) },
                PreparedArithmetic::SemanticRecipe { .. } => return Err(EpError::KernelFailed("cuda_ep Einsum: semantic plan needs an admitted prefix before execution; resolve the Bind preparation through the caller workspace owner".into())),
            };
            Some((snapshot, setup_ns))
        };
        let prepared = if cache_hit {
            state.published.as_mut()
        } else {
            candidate.as_mut().map(|(snapshot, _)| snapshot)
        }
        .expect("an existing or staged arithmetic snapshot is present");
        let mut semantic_rebound = false;

        let (route, workspace_bytes, workspace_ptr, metadata_bytes, capture_launches) =
            match &mut prepared.execution {
                ArithmeticExecution::Direct(cached) => {
                    signature
                        .validate_device_ownership(self.expected_device(), self.plan.equation())?;
                    signature.validate_alias_proof(self.plan.equation())?;
                    let layout = &cached.metadata.layout;
                    if layout.output_shape.as_slice() != outputs[0].shape {
                        return Err(EpError::KernelFailed(format!(
                            "cuda_ep Einsum `{}`: output shape {:?}, expected {:?}",
                            self.plan.equation(),
                            outputs[0].shape,
                            layout.output_shape
                        )));
                    }
                    let (workspace_bytes, workspace_ptr, contract) = match &cached.kind {
                        ExecutionKind::NoOp => (0, 0, None),
                        ExecutionKind::ZeroFill => {
                            self.runtime.bind()?;
                            // SAFETY: C covers the validated contiguous output byte length;
                            // the memset is stream-ordered and capture-safe.
                            unsafe {
                                cudarc::driver::result::memset_d8_async(
                                    pointers.c,
                                    0,
                                    outputs[0].byte_size(),
                                    self.runtime.stream_ptr(),
                                )
                            }
                            .map_err(|error| {
                                driver_err("zero-fill empty Einsum contraction", error)
                            })?;
                            ZERO_FILL_LAUNCHES.fetch_add(1, Ordering::Relaxed);
                            (0, 0, None)
                        }
                        ExecutionKind::Gemm(gemm) => {
                            let used_pointer =
                                gemm.launch(layout, &self.runtime, pointers, workspace, capturing)?;
                            GEMM_LAUNCHES.fetch_add(1, Ordering::Relaxed);
                            if layout.left_order == StorageOrder::Transposed
                                || layout.right_order == StorageOrder::Transposed
                            {
                                DESCRIPTOR_TRANSPOSE_GEMM_LAUNCHES.fetch_add(1, Ordering::Relaxed);
                            } else {
                                CANONICAL_GEMM_LAUNCHES.fetch_add(1, Ordering::Relaxed);
                            }
                            (
                                gemm.workspace_bytes(),
                                used_pointer,
                                Some(gemm.algorithm_contract()),
                            )
                        }
                    };
                    *LAST_CUBLAS_ALGORITHM_CONTRACT
                        .lock()
                        .unwrap_or_else(|error| error.into_inner()) = contract;
                    (
                        CudaEinsumRoute::CudaCublas,
                        workspace_bytes,
                        workspace_ptr,
                        0,
                        1,
                    )
                }
                ArithmeticExecution::Semantic(plan) => {
                    semantic_rebound = plan.launch(
                        &self.runtime,
                        self.expected_device(),
                        self.plan.equation(),
                        &signature,
                        workspace,
                        capturing,
                    )?;
                    let summary = plan.summary();
                    match summary.route {
                        CudaEinsumRoute::GenericNative => {
                            GENERIC_NATIVE_LAUNCHES.fetch_add(1, Ordering::Relaxed);
                        }
                        CudaEinsumRoute::OptimizedDp | CudaEinsumRoute::OptimizedHeuristic => {
                            OPTIMIZED_LAUNCHES.fetch_add(1, Ordering::Relaxed);
                            OPTIMIZED_STEP_LAUNCHES
                                .fetch_add(summary.kernel_launches as u64, Ordering::Relaxed);
                            OPTIMIZED_CUBLAS_LAUNCHES
                                .fetch_add(summary.cublas_launches as u64, Ordering::Relaxed);
                        }
                        CudaEinsumRoute::ViewAlias
                        | CudaEinsumRoute::ViewMaterialized
                        | CudaEinsumRoute::CudaCublas => {
                            unreachable!(
                                "semantic plan cannot report a view or direct cuBLAS route"
                            )
                        }
                    }
                    (
                        summary.route,
                        summary.workspace_bytes,
                        plan.workspace_ptr(),
                        summary.metadata_bytes,
                        summary.kernel_launches as u64,
                    )
                }
            };
        if let Some((candidate, preparation_ns)) = candidate {
            if state.published.is_some() {
                PLAN_REWARMS.fetch_add(1, Ordering::Relaxed);
            }
            state.published = Some(candidate);
            PLAN_BUILDS.fetch_add(1, Ordering::Relaxed);
            let execution_ns = start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
            SETUP_NS_LAST.store(
                preparation_ns.saturating_add(execution_ns),
                Ordering::Relaxed,
            );
        }
        if cache_hit && semantic_rebound {
            PLAN_REWARMS.fetch_add(1, Ordering::Relaxed);
            SETUP_NS_LAST.store(
                start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
                Ordering::Relaxed,
            );
        }
        WORKSPACE_BYTES_LAST.store(workspace_bytes as u64, Ordering::Relaxed);
        WORKSPACE_PTR_LAST.store(workspace_ptr, Ordering::Relaxed);
        PERSISTENT_METADATA_BYTES_LAST.store(metadata_bytes as u64, Ordering::Relaxed);
        self.record_route(route);
        if capturing {
            CAPTURE_RECORDINGS.fetch_add(capture_launches, Ordering::Relaxed);
        }
        self.last_call_capture_safe.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn validate_no_output_alias(&self, signature: &ArithmeticExecutionSignature) -> Result<()> {
        let output_context = format!(
            "cuda_ep Einsum `{}` arithmetic output",
            self.plan.equation()
        );
        let output_range = checked_strided_byte_range(
            signature.output.raw_base_pointer,
            signature.output.byte_offset,
            signature.output.dtype,
            &signature.output.shape,
            &signature.output.strides,
            &output_context,
        )?;
        for (index, input) in signature.inputs.iter().enumerate() {
            let input_context = format!(
                "cuda_ep Einsum `{}` arithmetic input #{index}",
                self.plan.equation()
            );
            let input_range = checked_strided_byte_range(
                input.raw_base_pointer,
                input.byte_offset,
                input.dtype,
                &input.shape,
                &input.strides,
                &input_context,
            )?;
            if overlaps(output_range, input_range) {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep Einsum `{}`: output byte range {output_range:?} overlaps input \
                     #{index} byte range {input_range:?}; arithmetic Einsum requires \
                     non-overlapping storage",
                    self.plan.equation()
                )));
            }
        }
        Ok(())
    }

    fn direct_route_eligibility(
        &self,
        inputs: &[TensorView],
        output: &TensorMut,
        signature: ArithmeticExecutionSignature,
    ) -> DirectRouteEligibility {
        if !matches!(
            inputs.first().map(|input| input.dtype),
            Some(DataType::Float32 | DataType::Float16)
        ) {
            return DirectRouteEligibility::Ineligible(format!(
                "the direct route requires Float16 or Float32 storage, got {:?}",
                inputs.first().map(|input| input.dtype)
            ));
        }
        if let Some((index, input)) = inputs
            .iter()
            .enumerate()
            .find(|(_, input)| !input.is_contiguous())
        {
            return DirectRouteEligibility::Ineligible(format!(
                "direct input #{index} shape {:?} with strides {:?} is not contiguous",
                input.shape, input.strides
            ));
        }
        if !output.is_contiguous() {
            return DirectRouteEligibility::Ineligible(format!(
                "direct output shape {:?} with strides {:?} is not contiguous",
                output.shape, output.strides
            ));
        }
        let EinsumPlanningClassification::Gemm(contraction) = self.plan.planning_classification()
        else {
            return DirectRouteEligibility::Ineligible(format!(
                "canonical plan classification {:?} is not a binary GEMM contraction",
                self.plan.planning_classification()
            ));
        };
        if let Some(reason) = contraction_structure_reason(&self.plan, contraction) {
            return DirectRouteEligibility::Ineligible(reason);
        }
        let shapes = inputs
            .iter()
            .map(|input| input.shape.to_vec())
            .collect::<Vec<_>>();
        match concrete_contraction_layout(&self.plan, contraction, &shapes, inputs[0].dtype) {
            Ok(layout) => {
                DirectRouteEligibility::Eligible(DirectExecutionMetadata { signature, layout })
            }
            Err(error) => DirectRouteEligibility::Ineligible(format!(
                "the canonical contraction cannot be represented by the direct descriptor: \
                 {error}"
            )),
        }
    }

    fn view_spec(
        &self,
        input: &TensorView,
        output_shape: &[usize],
        permutation: &EinsumPermutationPlan,
    ) -> Option<ViewOutput> {
        if input.dtype.byte_size() == 0 || permutation.input() != 0 {
            return None;
        }
        let shapes = [input.shape];
        let expected = self.plan.resolve_concrete_output_shape(&shapes).ok()?;
        if expected != output_shape {
            return None;
        }
        let operand = self.plan.operands().first()?;
        let mut strides = Vec::with_capacity(output_shape.len());
        for &unique_axis in permutation.output_to_operand_axis() {
            let axis = operand.unique_axes().get(unique_axis)?;
            let stride = axis.input_axes().iter().try_fold(0i64, |sum, &physical| {
                sum.checked_add(*input.strides.get(physical)?)
            })?;
            strides.push(stride);
        }
        Some(ViewOutput {
            input_index: 0,
            shape: output_shape.to_vec(),
            strides,
            byte_offset: input.byte_offset,
        })
    }

    fn run_view(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.validate_common(inputs, outputs)?;
        let permutation = match self.plan.planning_classification() {
            EinsumPlanningClassification::ViewOnlyPermutation(permutation)
            | EinsumPlanningClassification::DiagonalView(permutation) => permutation,
            _ => unreachable!("run_view is called only for view plans"),
        };
        let view = self
            .view_spec(&inputs[0], outputs[0].shape, permutation)
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "cuda_ep Einsum `{}`: output is not the canonical permutation/diagonal view",
                    self.plan.equation()
                ))
            })?;
        if view.strides.iter().any(|&stride| stride < 0) {
            return Err(not_implemented(format!(
                "Einsum `{}` fallback materialization with negative source strides; execute through the zero-copy view path",
                self.plan.equation()
            )));
        }
        if !outputs[0].is_contiguous() {
            return Err(not_implemented(format!(
                "Einsum `{}` view fallback with a non-contiguous destination",
                self.plan.equation()
            )));
        }
        let input_context = format!(
            "cuda_ep Einsum `{}` materialized permutation/diagonal input",
            self.plan.equation()
        );
        let output_context = format!(
            "cuda_ep Einsum `{}` materialized permutation/diagonal output",
            self.plan.equation()
        );
        let input_range = checked_nonnegative_strided_byte_range(
            cuptr(inputs[0].data.0),
            inputs[0].byte_offset,
            inputs[0].dtype,
            inputs[0].shape,
            inputs[0].strides,
            &input_context,
        )?;
        let output_range = checked_nonnegative_strided_byte_range(
            cuptr(outputs[0].data.0 as *const c_void),
            outputs[0].byte_offset,
            outputs[0].dtype,
            outputs[0].shape,
            outputs[0].strides,
            &output_context,
        )?;
        if overlaps(input_range, output_range) {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Einsum `{}`: materialized permutation/diagonal output byte range {output_range:?} overlaps input byte range {input_range:?}; use non-overlapping storage or execute through the zero-copy view path",
                self.plan.equation()
            )));
        }
        let capturing = self.runtime.is_capturing()?;
        let mut warmed = self.view_materialization.lock().map_err(|_| {
            EpError::KernelFailed(format!(
                "cuda_ep Einsum `{}`: view-materialization lock was poisoned",
                self.plan.equation()
            ))
        })?;
        let candidate = if capturing {
            let signature = warmed.as_ref().ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "cuda_ep Einsum `{}`: view materialization was not warmed before CUDA graph capture",
                    self.plan.equation()
                ))
            })?;
            if !signature.matches(&inputs[0], &outputs[0]) {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep Einsum `{}`: view materialization signature changed during CUDA graph capture",
                    self.plan.equation()
                )));
            }
            signature.clone()
        } else {
            let mut metadata = outputs[0]
                .shape
                .iter()
                .map(|&dim| dim as u64)
                .collect::<Vec<_>>();
            metadata.extend(view.strides.iter().map(|&stride| stride as u64));
            ViewMaterialization {
                dtype: inputs[0].dtype,
                input_shape: inputs[0].shape.to_vec(),
                input_strides: inputs[0].strides.to_vec(),
                output_shape: outputs[0].shape.to_vec(),
                metadata,
            }
        };
        if outputs[0].numel() == 0 {
            if !capturing {
                *warmed = Some(candidate);
            }
            self.last_call_capture_safe.store(true, Ordering::Relaxed);
            self.record_route(CudaEinsumRoute::ViewMaterialized);
            return Ok(());
        }
        let mut metadata = self.view_metadata.lock().map_err(|_| {
            EpError::KernelFailed(format!(
                "cuda_ep Einsum `{}`: view metadata lock was poisoned",
                self.plan.equation()
            ))
        })?;
        let metadata_candidate = metadata.stage(&candidate.metadata, "Einsum view metadata")?;
        let metadata_ptr = metadata_candidate.ptr("Einsum view")?;
        let metadata_bytes = metadata_candidate.allocation_bytes();
        launch_persistent_metadata(
            &self.runtime,
            "transpose_bytes",
            &inputs[0],
            &mut outputs[0],
            metadata_ptr,
        )?;
        VIEW_MATERIALIZATIONS.fetch_add(1, Ordering::Relaxed);
        PERSISTENT_METADATA_BYTES_LAST.store(metadata_bytes as u64, Ordering::Relaxed);
        MATERIALIZATION_BYTES.fetch_add(outputs[0].byte_size() as u64, Ordering::Relaxed);
        if capturing {
            CAPTURE_RECORDINGS.fetch_add(1, Ordering::Relaxed);
        } else {
            *metadata = metadata_candidate;
            *warmed = Some(candidate);
        }
        self.last_call_capture_safe.store(true, Ordering::Relaxed);
        self.record_route(CudaEinsumRoute::ViewMaterialized);
        Ok(())
    }
}

impl EinsumKernel {
    fn is_view_dispatch(&self, inputs: &[TensorView], outputs: &[TensorMut]) -> bool {
        matches!(
            self.plan.planning_classification(),
            EinsumPlanningClassification::ViewOnlyPermutation(_)
                | EinsumPlanningClassification::DiagonalView(_)
        ) && inputs
            .first()
            .is_some_and(|input| input.strides.iter().all(|&stride| stride >= 0))
            && outputs.first().is_some_and(TensorMut::is_contiguous)
    }

    fn execute_with_override(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        route: EinsumRouteOverride,
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        self.execute_with_override_and_ceiling(
            inputs,
            outputs,
            route,
            plan::DEFAULT_MEMORY_CEILING_BYTES,
            workspace,
        )
    }

    fn execute_with_override_and_ceiling(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        route: EinsumRouteOverride,
        memory_ceiling_bytes: u128,
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        self.last_call_capture_safe.store(false, Ordering::Relaxed);
        if route == EinsumRouteOverride::Auto && self.is_view_dispatch(inputs, outputs) {
            self.run_view(inputs, outputs)
        } else {
            self.run_arithmetic(inputs, outputs, route, memory_ceiling_bytes, workspace)
        }
    }
}

impl Kernel for EinsumKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_with_override(inputs, outputs, EinsumRouteOverride::Auto, None)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.execute_with_override(inputs, outputs, EinsumRouteOverride::Auto, workspace)
    }
    fn workspace_requirement(
        &self,
        _inputs: &[TensorMetadata<'_>],
        _outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        Ok(WorkspacePreparation::Deferred)
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        _metadata: &[TensorMetadata<'_>],
        _output_metadata: &[OutputMetadata<'_>],
        _cached: Option<WorkspacePreparation>,
    ) -> Result<onnx_runtime_ep_api::WorkspaceExecutionPreparation> {
        self.prepare_workspace_for_request(
            inputs,
            outputs,
            EinsumRouteOverride::Auto,
            plan::DEFAULT_MEMORY_CEILING_BYTES,
        )
    }

    fn workspace_requirement_for_bound_execution(
        &self,
        workspace: Option<WorkspaceView>,
    ) -> Result<WorkspaceRequirement> {
        self.prepare_bound_workspace(workspace)
    }

    fn view_outputs(
        &self,
        inputs: &[TensorView],
        output_shapes: &[Vec<usize>],
        num_outputs: usize,
    ) -> Option<Vec<ViewOutput>> {
        if inputs.len() != 1 || num_outputs != 1 || output_shapes.len() != 1 {
            return None;
        }
        validate_einsum_dtype(self.plan.schema(), inputs[0].dtype, true).ok()?;
        if inputs[0].shape != self.input_shapes[0] {
            return None;
        }
        let permutation = match self.plan.planning_classification() {
            EinsumPlanningClassification::ViewOnlyPermutation(permutation)
            | EinsumPlanningClassification::DiagonalView(permutation) => permutation,
            _ => return None,
        };
        let view = self.view_spec(&inputs[0], &output_shapes[0], permutation)?;
        self.view_alias_warmed.store(true, Ordering::Relaxed);
        self.last_call_capture_safe.store(true, Ordering::Relaxed);
        VIEW_ALIASES.fetch_add(1, Ordering::Relaxed);
        self.record_route(CudaEinsumRoute::ViewAlias);
        Some(vec![view])
    }

    fn may_produce_views(&self, _input_dtypes: &[DataType]) -> bool {
        matches!(
            self.plan.planning_classification(),
            EinsumPlanningClassification::ViewOnlyPermutation(_)
                | EinsumPlanningClassification::DiagonalView(_)
        )
    }

    fn supports_strided_input(&self, input_idx: usize) -> bool {
        input_idx < self.input_shapes.len()
    }

    fn device_graph_resources(&self) -> Vec<DeviceGraphResource> {
        let mut resources = Vec::with_capacity(2);
        if let Ok(state) = self.arithmetic_execution.lock()
            && let Some(execution) = state.published.as_ref()
        {
            resources.extend(execution.resources());
        }
        if let Ok(metadata) = self.view_metadata.lock()
            && let Some(resource) = metadata.device_graph_resource()
        {
            resources.push(resource);
        }
        resources
    }

    fn capture_support(&self) -> CaptureSupport {
        let arithmetic_warmed = self
            .arithmetic_execution
            .lock()
            .is_ok_and(|state| state.published.is_some());
        if arithmetic_warmed && self.last_call_capture_safe.load(Ordering::Relaxed) {
            return CaptureSupport::Supported;
        }
        match self.plan.planning_classification() {
            EinsumPlanningClassification::ViewOnlyPermutation(_)
            | EinsumPlanningClassification::DiagonalView(_) => {
                match self.view_materialization.lock() {
                    Ok(signature) => {
                        let materialization_warmed = signature.is_some();
                        let metadata_required = signature
                            .as_ref()
                            .is_some_and(|signature| !signature.output_shape.contains(&0));
                        let metadata_ready = !metadata_required
                            || self
                                .view_metadata
                                .lock()
                                .is_ok_and(|metadata| metadata.device_graph_resource().is_some());
                        if (self.view_alias_warmed.load(Ordering::Relaxed)
                            || materialization_warmed)
                            && metadata_ready
                        {
                            CaptureSupport::Supported
                        } else {
                            CaptureSupport::unsupported(format!(
                                "Einsum `{}` must establish its zero-copy view or exact materialization signature and persistent metadata before capture",
                                self.plan.equation()
                            ))
                        }
                    }
                    Err(_) => CaptureSupport::unsupported(format!(
                        "Einsum `{}` view-materialization lock was poisoned",
                        self.plan.equation()
                    )),
                }
            }
            EinsumPlanningClassification::Gemm(_)
            | EinsumPlanningClassification::ContractionTree(_)
            | EinsumPlanningClassification::ReductionOrElementwise(_) => {
                CaptureSupport::unsupported(format!(
                    "Einsum `{}` must warm its exact arithmetic route, dtype/shape/stride/address \
                     signature, caller workspace binding and immutable metadata before capture; resolve its workspace preparation and execute eagerly before recording",
                    self.plan.equation()
                ))
            }
            _ => CaptureSupport::unsupported(
                "CUDA Einsum received a newer unrecognized canonical classification",
            ),
        }
    }
}

/// Execute a concrete CUDA Einsum kernel through a required native route.
///
/// This is intentionally a narrow conformance/benchmark hook. It downcasts the
/// real production kernel and uses the same validation, warm, launch, resource,
/// and telemetry path as [`Kernel::execute`].
#[doc(hidden)]
pub fn execute_einsum_with_route(
    kernel: &dyn Kernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    route: EinsumRouteOverride,
    workspace: Option<WorkspaceView>,
) -> Result<()> {
    let kernel = kernel
        .as_any()
        .downcast_ref::<EinsumKernel>()
        .ok_or_else(|| {
            EpError::KernelFailed(
                "cuda_ep Einsum route override received a non-Einsum kernel".into(),
            )
        })?;
    kernel.execute_with_override(inputs, outputs, route, workspace)
}

/// Execute with an explicit optimizer workspace ceiling.
#[doc(hidden)]
pub fn execute_einsum_with_route_and_memory_ceiling(
    kernel: &dyn Kernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    route: EinsumRouteOverride,
    memory_ceiling_bytes: u128,
    workspace: Option<WorkspaceView>,
) -> Result<()> {
    let kernel = kernel
        .as_any()
        .downcast_ref::<EinsumKernel>()
        .ok_or_else(|| {
            EpError::KernelFailed(
                "cuda_ep Einsum route override received a non-Einsum kernel".into(),
            )
        })?;
    kernel.execute_with_override_and_ceiling(
        inputs,
        outputs,
        route,
        memory_ceiling_bytes,
        workspace,
    )
}

/// Host-only actual-view preparation for explicit route probes.
#[doc(hidden)]
pub fn einsum_workspace_requirement_for_route(
    kernel: &dyn Kernel,
    inputs: &[TensorView],
    outputs: &[TensorMut],
    route: EinsumRouteOverride,
    memory_ceiling_bytes: Option<u128>,
) -> Result<WorkspaceExecutionPreparation> {
    let kernel = kernel
        .as_any()
        .downcast_ref::<EinsumKernel>()
        .ok_or_else(|| {
            EpError::KernelFailed(
                "cuda_ep Einsum workspace preparation received a non-Einsum kernel".into(),
            )
        })?;
    kernel.prepare_workspace_for_request(
        inputs,
        outputs,
        route,
        memory_ceiling_bytes.unwrap_or(plan::DEFAULT_MEMORY_CEILING_BYTES),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_scratch_requires_exact_aligned_caller_backing() {
        use onnx_runtime_ep_api::DevicePtrMut;
        let view = WorkspaceView::new(DevicePtrMut(0x1000usize as *mut _), 8192);
        let used = direct_workspace(1024, Some(view)).unwrap();
        assert_eq!(used.ptr().0, view.ptr().0);
        assert_eq!(used.bytes(), 1024);
        for offered in [
            None,
            Some(WorkspaceView::new(view.ptr(), 1023)),
            Some(WorkspaceView::new(
                DevicePtrMut(0x1001usize as *mut _),
                8192,
            )),
        ] {
            let error = direct_workspace(1024, offered).unwrap_err().to_string();
            assert!(
                error.contains("1024 bytes") && error.contains("prepare and pass"),
                "{error}"
            );
        }
        assert_eq!(direct_workspace(0, None).unwrap().bytes(), 0);
        assert!(direct_workspace(usize::MAX, None).is_err());
    }

    fn plan(equation: &str, shapes: &[&[usize]]) -> EinsumPlan {
        let inputs = shapes
            .iter()
            .map(|shape| EinsumInput::new(DataType::Float32, shape))
            .collect::<Vec<_>>();
        EinsumPlan::build(equation, &inputs).unwrap()
    }

    #[test]
    fn multilinear_tree_is_claimed_for_native_execution() {
        let mut node = Node::new(onnx_runtime_ir::NodeId(0), "Einsum", vec![], vec![]);
        node.attributes.insert(
            "equation".into(),
            onnx_runtime_ir::Attribute::String(b"i,ij,j->".to_vec()),
        );
        let shapes = [
            onnx_runtime_ir::static_shape([2]),
            onnx_runtime_ir::static_shape([2, 8]),
            onnx_runtime_ir::static_shape([8]),
        ];
        assert_eq!(
            unsupported_reason_impl(
                &node,
                12,
                &shapes,
                &[DataType::Float32; 3],
                &[
                    TensorLayout::contiguous(),
                    TensorLayout::contiguous(),
                    TensorLayout::contiguous(),
                ],
                false,
            ),
            None
        );
    }

    #[test]
    fn large_arity_cuda_claim_accepts_bounded_generic_fallback() {
        let arity = 256;
        let equation = format!(
            "{}->",
            std::iter::repeat_n("i", arity)
                .collect::<Vec<_>>()
                .join(",")
        );
        let mut node = Node::new(onnx_runtime_ir::NodeId(0), "Einsum", vec![], vec![]);
        node.attributes.insert(
            "equation".into(),
            onnx_runtime_ir::Attribute::String(equation.into_bytes()),
        );
        let shapes = vec![onnx_runtime_ir::static_shape([1]); arity];
        let dtypes = vec![DataType::Float32; arity];
        let layouts = vec![TensorLayout::contiguous(); arity];
        assert_eq!(
            unsupported_reason_impl(&node, 12, &shapes, &dtypes, &layouts, false),
            None
        );
    }

    #[test]
    fn cuda_claim_resolves_schema_before_staged_backend_dtype_support() {
        let mut node = Node::new(onnx_runtime_ir::NodeId(0), "Einsum", vec![], vec![]);
        node.attributes.insert(
            "equation".into(),
            onnx_runtime_ir::Attribute::String(b"i->i".to_vec()),
        );
        let shapes = [onnx_runtime_ir::static_shape([2])];
        let layouts = [TensorLayout::contiguous()];

        let opset11 =
            unsupported_reason_impl(&node, 11, &shapes, &[DataType::Float32], &layouts, false)
                .unwrap();
        assert!(opset11.contains("predates Einsum-12"), "{opset11}");

        let opset27 =
            unsupported_reason_impl(&node, 27, &shapes, &[DataType::BFloat16], &layouts, false)
                .unwrap();
        assert!(opset27.contains("not admitted by Einsum-12"), "{opset27}");
        assert_eq!(
            unsupported_reason_impl(&node, 27, &shapes, &[DataType::BFloat16], &layouts, true,),
            None
        );

        assert_eq!(
            unsupported_reason_impl(&node, 28, &shapes, &[DataType::BFloat16], &layouts, false,),
            None
        );
    }

    #[test]
    fn layout_accepts_descriptor_transposes_without_materialization() {
        for (equation, shapes, left, right) in [
            ("ik,kj->ij", [&[2, 3][..], &[3, 4][..]], false, false),
            ("ki,kj->ij", [&[3, 2][..], &[3, 4][..]], true, false),
            ("ik,jk->ij", [&[2, 3][..], &[4, 3][..]], false, true),
            ("ki,jk->ij", [&[3, 2][..], &[4, 3][..]], true, true),
        ] {
            let plan = plan(equation, &shapes);
            let EinsumPlanningClassification::Gemm(contraction) = plan.planning_classification()
            else {
                panic!("{equation} was not GEMM");
            };
            let concrete = shapes
                .iter()
                .map(|shape| shape.to_vec())
                .collect::<Vec<_>>();
            let layout = concrete_contraction_layout(
                plan.shape_plan(),
                contraction,
                &concrete,
                DataType::Float32,
            )
            .unwrap();
            assert_eq!(
                layout.left_order == StorageOrder::Transposed,
                left,
                "{equation}"
            );
            assert_eq!(
                layout.right_order == StorageOrder::Transposed,
                right,
                "{equation}"
            );
        }
    }

    #[test]
    fn layout_admits_whole_batch_stride_zero_and_rejects_partial_broadcast() {
        let broadcast = plan("mk,...kn->...mn", &[&[2, 3], &[6, 5, 3, 4]]);
        let EinsumPlanningClassification::Gemm(contraction) = broadcast.planning_classification()
        else {
            panic!("expected GEMM");
        };
        let layout = concrete_contraction_layout(
            broadcast.shape_plan(),
            contraction,
            &[vec![2, 3], vec![6, 5, 3, 4]],
            DataType::Float32,
        )
        .unwrap();
        assert_eq!(layout.left_batch_stride, 0);
        assert_eq!(layout.right_batch_stride, 12);

        let partial = plan("...mk,...kn->...mn", &[&[2, 1, 3, 4], &[2, 5, 4, 6]]);
        let EinsumPlanningClassification::Gemm(contraction) = partial.planning_classification()
        else {
            panic!("expected GEMM");
        };
        let error = concrete_contraction_layout(
            partial.shape_plan(),
            contraction,
            &[vec![2, 1, 3, 4], vec![2, 5, 4, 6]],
            DataType::Float32,
        )
        .unwrap_err();
        assert!(error.to_string().contains("partial multi-axis batch"));
    }

    #[test]
    fn addressed_byte_range_accounts_for_offsets_strides_and_empty_tensors() {
        let range = checked_nonnegative_strided_byte_range(
            0x1000,
            8,
            DataType::Float32,
            &[2, 3],
            &[5, 1],
            "test input",
        )
        .unwrap();
        assert_eq!(
            range,
            Some(DeviceByteRange {
                start: 0x1008,
                end: 0x1028
            })
        );
        assert_eq!(
            checked_nonnegative_strided_byte_range(
                u64::MAX,
                usize::MAX,
                DataType::Float32,
                &[0, usize::MAX],
                &[i64::MAX, i64::MAX],
                "empty test input",
            )
            .unwrap(),
            None
        );
    }

    #[test]
    fn addressed_byte_range_rejects_pointer_overflow_actionably() {
        let error = checked_nonnegative_strided_byte_range(
            u64::MAX - 1,
            4,
            DataType::Float32,
            &[1],
            &[1],
            "test input",
        )
        .unwrap_err();
        let message = error.to_string();
        assert!(message.contains("test input"));
        assert!(message.contains("address range overflows u64"));
        assert!(message.contains("byte_offset 4"));
    }
}
