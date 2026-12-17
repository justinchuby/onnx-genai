//! Native CUDA execution-provider kernels for `pkg.torch.aten` opset-1
//! linear-algebra inverse, decomposition, and triangular/LU solve operators:
//! - `linalg_inv`
//! - `linalg_cholesky_ex`
//! - `linalg_solve_triangular`
//! - `linalg_lu_factor_ex`
//! - `linalg_lu_solve`
//! - `linalg_qr`
//! - `linalg_svd`
//! - `linalg_eigh`
//!
//! All kernels are compiled at runtime via NVRTC from `linalg_ops.cu` so the
//! crate preserves its strict zero-build-time-CUDA-toolkit guarantee.

use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::result::memset_d8_async;
use cudarc::driver::sys::CUdeviceptr;
use cudarc::driver::{DeviceRepr, LaunchConfig, PushKernelArg};
use onnx_runtime_ep_api::{
    CapacityRange, CaptureSupport, DeviceId, EpError, Kernel, KernelFactory, OutputMetadata,
    Result, TensorMetadata, TensorMut, TensorView, WorkspaceLifetime, WorkspacePreparation,
    WorkspaceRequirement, WorkspaceView,
};
use onnx_runtime_ir::{
    DataType, Node, Shape, broadcast_shapes,
    linalg_ops::{LinalgOp, OPSET, QrMode, TORCH_ATEN_DOMAIN, Triangle, is_supported_dtype},
};

use crate::error::driver_err;
use crate::runtime::{CudaRuntime, cuptr};

const MODULE_KEY: &str = "linalg_ops_v2";
const SOURCE: &str = include_str!("linalg_ops.cu");
const MAX_BLOCKS: usize = 128;
const BLOCK_THREADS: u32 = 256;
const MAX_BATCH_DIMS: usize = 16;
const STATUS_WORDS_PER_BLOCK: usize = 4;
const STATUS_BYTES_PER_BLOCK: usize = STATUS_WORDS_PER_BLOCK * size_of::<u64>();
const SCRATCH_ALIGN: usize = 2 * align_of::<f64>();

const ERR_OK: u64 = 0;
const ERR_NON_FINITE: u64 = 1;
const ERR_SINGULAR: u64 = 2;
const ERR_NOT_SPD: u64 = 3;
const ERR_BAD_PIVOT: u64 = 4;
const ERR_NO_CONVERGE: u64 = 5;

/// Element types advertised for `pkg.torch.aten` linalg ops that take or
/// produce an auxiliary `INT32` tensor (`info` or `pivots`).
pub(crate) const LINALG_FLOAT_AND_INT32_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float64,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Int32,
];

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BatchBroadcast2 {
    dims: [u64; MAX_BATCH_DIMS],
    a_strides: [u64; MAX_BATCH_DIMS],
    b_strides: [u64; MAX_BATCH_DIMS],
    rank: u32,
    pad: u32,
}

// SAFETY: `BatchBroadcast2` is a `#[repr(C)]` plain-old-data struct containing
// only `u64` and `u32` fields with no padding holes and matches the exact
// `struct BatchBroadcast2` layout in `linalg_ops.cu`.
unsafe impl DeviceRepr for BatchBroadcast2 {}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BatchBroadcast3 {
    dims: [u64; MAX_BATCH_DIMS],
    lu_strides: [u64; MAX_BATCH_DIMS],
    piv_strides: [u64; MAX_BATCH_DIMS],
    b_strides: [u64; MAX_BATCH_DIMS],
    rank: u32,
    pad: u32,
}

// SAFETY: `BatchBroadcast3` is a `#[repr(C)]` plain-old-data struct containing
// only `u64` and `u32` fields with no padding holes and matches the exact
// `struct BatchBroadcast3` layout in `linalg_ops.cu`.
unsafe impl DeviceRepr for BatchBroadcast3 {}

pub struct Factory(pub Arc<CudaRuntime>);

fn failure(op: &str, reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("CUDA {op}: {reason}"))
}

fn dtype_suffix(op: &str, dtype: DataType, complex: bool) -> Result<&'static str> {
    if complex {
        match dtype {
            DataType::Float32 => Ok("c32"),
            DataType::Float64 => Ok("c64"),
            other => Err(failure(
                op,
                format_args!(
                    "complex=1 requires FLOAT32 (complex64) or FLOAT64 (complex128), got {other:?}"
                ),
            )),
        }
    } else {
        match dtype {
            DataType::Float32 => Ok("f32"),
            DataType::Float64 => Ok("f64"),
            DataType::Float16 => Ok("f16"),
            DataType::BFloat16 => Ok("bf16"),
            other => Err(failure(
                op,
                format_args!(
                    "unsupported dtype {other:?}; expected FLOAT16, BFLOAT16, FLOAT32, or FLOAT64"
                ),
            )),
        }
    }
}

fn split_matrix_shape<'a>(
    op: &str,
    name: &str,
    shape: &'a [usize],
    complex: bool,
) -> Result<(&'a [usize], usize, usize)> {
    if complex {
        let [batch @ .., m, n, lane] = shape else {
            return Err(failure(
                op,
                format_args!(
                    "complex input {name} must have rank >= 3 with shape [..., M, N, 2], got {shape:?}"
                ),
            ));
        };
        if *lane != 2 {
            return Err(failure(
                op,
                format_args!(
                    "complex input {name} must have trailing real/imag lane dimension 2, got {shape:?}"
                ),
            ));
        }
        Ok((batch, *m, *n))
    } else {
        let [batch @ .., m, n] = shape else {
            return Err(failure(
                op,
                format_args!("input {name} must have rank >= 2, got {shape:?}"),
            ));
        };
        Ok((batch, *m, *n))
    }
}

fn dtype_alignment(dtype: DataType) -> usize {
    match dtype {
        DataType::Float64 => align_of::<f64>(),
        DataType::Float32 | DataType::Int32 => align_of::<f32>(),
        DataType::Float16 | DataType::BFloat16 => align_of::<u16>(),
        _ => 1,
    }
}

fn check_lu_pivot_i32_bounds(op: &str, m: usize, n: usize, pivot: bool) -> Result<()> {
    let max_i32 = i32::MAX as usize;
    if pivot {
        if m > max_i32 {
            return Err(failure(
                op,
                format_args!(
                    "row dimension M={m} exceeds i32::MAX ({max_i32}) for 1-based INT32 LAPACK pivots; \
                     reduce matrix row count"
                ),
            ));
        }
    } else {
        let k = m.min(n);
        if k > max_i32 {
            return Err(failure(
                op,
                format_args!(
                    "min(M, N)={k} exceeds i32::MAX ({max_i32}) for 1-based INT32 LAPACK pivots; \
                     reduce matrix dimensions"
                ),
            ));
        }
    }
    Ok(())
}

fn check_origin_alignment(
    op: &str,
    role: &str,
    idx: usize,
    dtype: DataType,
    origin_addr: usize,
    count: usize,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let align = dtype_alignment(dtype);
    if !origin_addr.is_multiple_of(align) {
        return Err(failure(
            op,
            format_args!(
                "{role} {idx} ({dtype:?}) element origin {origin_addr:#x} is not {align}-byte aligned; \
                 align base pointer and byte_offset to a multiple of {align} bytes"
            ),
        ));
    }
    Ok(())
}

fn validate_device_tensors(
    op: &str,
    device: DeviceId,
    inputs: &[TensorView],
    outputs: &[TensorMut],
) -> Result<()> {
    for (idx, input) in inputs.iter().enumerate() {
        if input.is_absent() {
            continue;
        }
        if input.device != device {
            return Err(failure(
                op,
                format_args!(
                    "input {idx} is on {:?}, expected {device:?}; explicitly transfer tensors to the execution device",
                    input.device
                ),
            ));
        }
        let count = input.validate()?;
        if !input.is_contiguous() {
            return Err(failure(
                op,
                format_args!(
                    "input {idx} is non-contiguous (strided); materialize contiguous tensors before CUDA execution"
                ),
            ));
        }
        check_origin_alignment(
            op,
            "input",
            idx,
            input.dtype,
            input.data_ptr::<u8>() as usize,
            count,
        )?;
    }
    for (idx, output) in outputs.iter().enumerate() {
        if output.is_absent() {
            continue;
        }
        if output.device != device {
            return Err(failure(
                op,
                format_args!(
                    "output {idx} is on {:?}, expected {device:?}; bind device-resident CUDA output tensors",
                    output.device
                ),
            ));
        }
        let count = output.validate()?;
        if !output.is_contiguous() {
            return Err(failure(
                op,
                format_args!(
                    "output {idx} is non-contiguous (strided); bind contiguous output tensors for CUDA execution"
                ),
            ));
        }
        let origin_addr = (output.data.0 as *const u8).wrapping_add(output.byte_offset) as usize;
        check_origin_alignment(op, "output", idx, output.dtype, origin_addr, count)?;
    }
    Ok(())
}

fn compute_scalar_size(op: &str, dtype: DataType, complex: bool) -> Result<usize> {
    if complex {
        match dtype {
            DataType::Float64 => Ok(2 * size_of::<f64>()),
            DataType::Float32 => Ok(2 * size_of::<f32>()),
            other => Err(failure(
                op,
                format_args!(
                    "complex=1 requires FLOAT32 (complex64) or FLOAT64 (complex128), got {other:?}"
                ),
            )),
        }
    } else {
        match dtype {
            DataType::Float64 => Ok(size_of::<f64>()),
            DataType::Float32 | DataType::Float16 | DataType::BFloat16 => Ok(size_of::<f32>()),
            other => Err(failure(
                op,
                format_args!(
                    "unsupported dtype {other:?}; expected FLOAT16, BFLOAT16, FLOAT32, or FLOAT64"
                ),
            )),
        }
    }
}

fn checked_product(op: &str, dims: &[usize]) -> Result<usize> {
    if dims.contains(&0) {
        return Ok(0);
    }
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            failure(
                op,
                format_args!("shape {dims:?} element count overflows usize"),
            )
        })
    })
}

fn checked_align_up(op: &str, value: usize, align: usize) -> Result<usize> {
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        value.checked_add(align - rem).ok_or_else(|| {
            failure(
                op,
                "workspace byte offset overflows usize; reduce matrix or batch size",
            )
        })
    }
}

fn broadcast_batch_strides(src_batch: &[usize], out_batch: &[usize]) -> Vec<u64> {
    let pad = out_batch.len() - src_batch.len();
    let mut src_strides = vec![0u64; out_batch.len()];
    let mut stride = 1u64;
    for i in (0..src_batch.len()).rev() {
        let dim = src_batch[i];
        if dim > 1 {
            src_strides[pad + i] = stride;
        }
        stride = stride.saturating_mul(dim as u64);
    }
    src_strides
}

fn build_broadcast2(
    op: &str,
    a_batch: &[usize],
    b_batch: &[usize],
    out_batch: &[usize],
) -> Result<BatchBroadcast2> {
    if a_batch == out_batch && b_batch == out_batch {
        return Ok(BatchBroadcast2 {
            dims: [0; MAX_BATCH_DIMS],
            a_strides: [0; MAX_BATCH_DIMS],
            b_strides: [0; MAX_BATCH_DIMS],
            rank: 0,
            pad: 0,
        });
    }
    let a_raw = broadcast_batch_strides(a_batch, out_batch);
    let b_raw = broadcast_batch_strides(b_batch, out_batch);
    let mut dims: Vec<u64> = Vec::with_capacity(out_batch.len());
    let mut a_st: Vec<u64> = Vec::with_capacity(out_batch.len());
    let mut b_st: Vec<u64> = Vec::with_capacity(out_batch.len());
    for i in 0..out_batch.len() {
        let d = out_batch[i] as u64;
        if d == 1 {
            continue;
        }
        let sa = a_raw[i];
        let sb = b_raw[i];
        if let Some(last_d) = dims.last_mut() {
            let last_sa = *a_st.last().unwrap();
            let last_sb = *b_st.last().unwrap();
            let a_merge = (last_sa == 0 && sa == 0) || (last_sa == sa.saturating_mul(d));
            let b_merge = (last_sb == 0 && sb == 0) || (last_sb == sb.saturating_mul(d));
            if a_merge && b_merge {
                *last_d = last_d.saturating_mul(d);
                *a_st.last_mut().unwrap() = sa;
                *b_st.last_mut().unwrap() = sb;
                continue;
            }
        }
        dims.push(d);
        a_st.push(sa);
        b_st.push(sb);
    }
    if dims.len() > MAX_BATCH_DIMS {
        return Err(failure(
            op,
            format_args!(
                "broadcast batch rank {} after coalescing exceeds CUDA limit {MAX_BATCH_DIMS}; \
                 flatten non-broadcast batch dimensions before execution",
                dims.len()
            ),
        ));
    }
    let mut desc = BatchBroadcast2 {
        dims: [0; MAX_BATCH_DIMS],
        a_strides: [0; MAX_BATCH_DIMS],
        b_strides: [0; MAX_BATCH_DIMS],
        rank: dims.len() as u32,
        pad: 0,
    };
    desc.dims[..dims.len()].copy_from_slice(&dims);
    desc.a_strides[..dims.len()].copy_from_slice(&a_st);
    desc.b_strides[..dims.len()].copy_from_slice(&b_st);
    Ok(desc)
}

fn build_broadcast3(
    op: &str,
    lu_batch: &[usize],
    piv_batch: &[usize],
    b_batch: &[usize],
    out_batch: &[usize],
) -> Result<BatchBroadcast3> {
    if lu_batch == out_batch && piv_batch == out_batch && b_batch == out_batch {
        return Ok(BatchBroadcast3 {
            dims: [0; MAX_BATCH_DIMS],
            lu_strides: [0; MAX_BATCH_DIMS],
            piv_strides: [0; MAX_BATCH_DIMS],
            b_strides: [0; MAX_BATCH_DIMS],
            rank: 0,
            pad: 0,
        });
    }
    let lu_raw = broadcast_batch_strides(lu_batch, out_batch);
    let piv_raw = broadcast_batch_strides(piv_batch, out_batch);
    let b_raw = broadcast_batch_strides(b_batch, out_batch);
    let mut dims: Vec<u64> = Vec::with_capacity(out_batch.len());
    let mut lu_st: Vec<u64> = Vec::with_capacity(out_batch.len());
    let mut piv_st: Vec<u64> = Vec::with_capacity(out_batch.len());
    let mut b_st: Vec<u64> = Vec::with_capacity(out_batch.len());
    for i in 0..out_batch.len() {
        let d = out_batch[i] as u64;
        if d == 1 {
            continue;
        }
        let slu = lu_raw[i];
        let spiv = piv_raw[i];
        let sb = b_raw[i];
        if let Some(last_d) = dims.last_mut() {
            let last_lu = *lu_st.last().unwrap();
            let last_piv = *piv_st.last().unwrap();
            let last_b = *b_st.last().unwrap();
            let lu_merge = (last_lu == 0 && slu == 0) || (last_lu == slu.saturating_mul(d));
            let piv_merge = (last_piv == 0 && spiv == 0) || (last_piv == spiv.saturating_mul(d));
            let b_merge = (last_b == 0 && sb == 0) || (last_b == sb.saturating_mul(d));
            if lu_merge && piv_merge && b_merge {
                *last_d = last_d.saturating_mul(d);
                *lu_st.last_mut().unwrap() = slu;
                *piv_st.last_mut().unwrap() = spiv;
                *b_st.last_mut().unwrap() = sb;
                continue;
            }
        }
        dims.push(d);
        lu_st.push(slu);
        piv_st.push(spiv);
        b_st.push(sb);
    }
    if dims.len() > MAX_BATCH_DIMS {
        return Err(failure(
            op,
            format_args!(
                "broadcast batch rank {} after coalescing exceeds CUDA limit {MAX_BATCH_DIMS}; \
                 flatten non-broadcast batch dimensions before execution",
                dims.len()
            ),
        ));
    }
    let mut desc = BatchBroadcast3 {
        dims: [0; MAX_BATCH_DIMS],
        lu_strides: [0; MAX_BATCH_DIMS],
        piv_strides: [0; MAX_BATCH_DIMS],
        b_strides: [0; MAX_BATCH_DIMS],
        rank: dims.len() as u32,
        pad: 0,
    };
    desc.dims[..dims.len()].copy_from_slice(&dims);
    desc.lu_strides[..dims.len()].copy_from_slice(&lu_st);
    desc.piv_strides[..dims.len()].copy_from_slice(&piv_st);
    desc.b_strides[..dims.len()].copy_from_slice(&b_st);
    Ok(desc)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OutputBindings {
    has_info: bool,
    has_q: bool,
    has_u: bool,
    has_vh: bool,
    has_v: bool,
}

impl OutputBindings {
    fn from_node(op: LinalgOp, node: &Node) -> Self {
        let outputs = node.outputs();
        match op {
            LinalgOp::Cholesky { .. } => Self {
                has_info: outputs.get(1).is_some_and(Option::is_some),
                has_q: false,
                has_u: false,
                has_vh: false,
                has_v: false,
            },
            LinalgOp::LuFactor { .. } => Self {
                has_info: outputs.get(2).is_some_and(Option::is_some),
                has_q: false,
                has_u: false,
                has_vh: false,
                has_v: false,
            },
            LinalgOp::Qr { mode, .. } => Self {
                has_info: false,
                has_q: mode != QrMode::R && outputs.first().is_some_and(Option::is_some),
                has_u: false,
                has_vh: false,
                has_v: false,
            },
            LinalgOp::Svd { compute_uv, .. } => {
                let has_u = compute_uv
                    && outputs.len() == 3
                    && outputs.first().is_some_and(Option::is_some);
                let has_vh =
                    compute_uv && outputs.len() == 3 && outputs.get(2).is_some_and(Option::is_some);
                Self {
                    has_info: false,
                    has_q: false,
                    has_u,
                    has_vh,
                    has_v: false,
                }
            }
            LinalgOp::Eigh { .. } => Self {
                has_info: false,
                has_q: false,
                has_u: false,
                has_vh: false,
                has_v: outputs.get(1).is_some_and(Option::is_some),
            },
            LinalgOp::Inv { .. } | LinalgOp::TriangularSolve { .. } | LinalgOp::LuSolve { .. } => {
                Self {
                    has_info: false,
                    has_q: false,
                    has_u: false,
                    has_vh: false,
                    has_v: false,
                }
            }
        }
    }

    fn refine_with_metadata(self, op: LinalgOp, outputs: &[OutputMetadata<'_>]) -> Self {
        if outputs.is_empty() {
            return self;
        }
        let present = |idx: usize| {
            outputs
                .get(idx)
                .is_some_and(|meta| !matches!(meta, OutputMetadata::Absent))
        };
        match op {
            LinalgOp::Cholesky { .. } => Self {
                has_info: present(1),
                ..self
            },
            LinalgOp::LuFactor { .. } => Self {
                has_info: present(2),
                ..self
            },
            LinalgOp::Qr { mode, .. } => Self {
                has_q: mode != QrMode::R && present(0),
                ..self
            },
            LinalgOp::Svd { compute_uv, .. } => Self {
                has_u: compute_uv && outputs.len() == 3 && present(0),
                has_vh: compute_uv && outputs.len() == 3 && present(2),
                ..self
            },
            LinalgOp::Eigh { .. } => Self {
                has_v: present(1),
                ..self
            },
            _ => self,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct WorkspacePlan {
    total_bytes: usize,
    slots: usize,
    status_offset: Option<usize>,
    pool_offsets: [usize; 6],
}

impl WorkspacePlan {
    const EMPTY: Self = Self {
        total_bytes: 0,
        slots: 0,
        status_offset: None,
        pool_offsets: [0; 6],
    };

    fn requirement(&self) -> WorkspaceRequirement {
        if self.total_bytes == 0 {
            WorkspaceRequirement::NONE
        } else {
            WorkspaceRequirement {
                capacity: CapacityRange::exact(self.total_bytes as u64),
                alignment: SCRATCH_ALIGN,
                lifetime: WorkspaceLifetime::StepScoped,
            }
        }
    }
}

struct ScratchBuilder {
    op: &'static str,
    cursor: usize,
}

impl ScratchBuilder {
    fn new(op: &'static str) -> Self {
        Self { op, cursor: 0 }
    }

    fn alloc_bytes(&mut self, bytes: usize) -> Result<usize> {
        if bytes == 0 {
            return Ok(0);
        }
        let offset = checked_align_up(self.op, self.cursor, SCRATCH_ALIGN)?;
        self.cursor = offset.checked_add(bytes).ok_or_else(|| {
            failure(
                self.op,
                "workspace scratch bytes overflow usize; reduce matrix or batch size",
            )
        })?;
        Ok(offset)
    }

    fn alloc_elems(
        &mut self,
        slots: usize,
        elems_per_slot: usize,
        elem_size: usize,
    ) -> Result<usize> {
        if slots == 0 || elems_per_slot == 0 {
            return Ok(0);
        }
        let bytes = slots
            .checked_mul(elems_per_slot)
            .and_then(|n| n.checked_mul(elem_size))
            .ok_or_else(|| {
                failure(
                    self.op,
                    "workspace element count overflows usize; reduce matrix or batch size",
                )
            })?;
        self.alloc_bytes(bytes)
    }
}

fn plan_workspace(
    op: LinalgOp,
    bindings: OutputBindings,
    shapes: &[&[usize]],
    dtypes: &[DataType],
) -> Result<WorkspacePlan> {
    let op_name = op.name();
    let complex = op.is_complex();
    let mut b = ScratchBuilder::new(op_name);
    let mut plan = WorkspacePlan::EMPTY;

    match op {
        LinalgOp::Inv { .. } => {
            let [a_shape] = shapes else {
                return Err(failure(
                    op_name,
                    "expected 1 input shape for workspace planning",
                ));
            };
            let (batch_dims, m, n) = split_matrix_shape(op_name, "A", a_shape, complex)?;
            if m != n {
                return Err(failure(
                    op_name,
                    format_args!("input A must be square, got {a_shape:?}"),
                ));
            }
            let batch_count = checked_product(op_name, batch_dims)?;
            if batch_count == 0 || n == 0 {
                return Ok(WorkspacePlan::EMPTY);
            }
            let scalar = compute_scalar_size(op_name, dtypes[0], complex)?;
            let slots = batch_count.min(MAX_BLOCKS);
            plan.slots = slots;
            plan.status_offset = Some(b.alloc_bytes(slots * STATUS_BYTES_PER_BLOCK)?);
            if n >= 2 {
                let mat_len = n
                    .checked_mul(n)
                    .ok_or_else(|| failure(op_name, "matrix size overflows usize"))?;
                plan.pool_offsets[0] = b.alloc_elems(slots, mat_len, scalar)?; // lu_pool
                plan.pool_offsets[1] = b.alloc_elems(slots, mat_len, scalar)?; // work_pool
                plan.pool_offsets[2] = b.alloc_elems(slots, n, size_of::<i32>())?; // piv_pool
                plan.pool_offsets[3] = b.alloc_elems(slots, n, size_of::<i32>())?; // perm_pool
            }
            plan.total_bytes = b.cursor;
        }
        LinalgOp::Cholesky { .. } => {
            let [a_shape] = shapes else {
                return Err(failure(
                    op_name,
                    "expected 1 input shape for workspace planning",
                ));
            };
            let (batch_dims, m, n) = split_matrix_shape(op_name, "A", a_shape, complex)?;
            if m != n {
                return Err(failure(
                    op_name,
                    format_args!("input A must be square, got {a_shape:?}"),
                ));
            }
            let batch_count = checked_product(op_name, batch_dims)?;
            if batch_count == 0 || n == 0 {
                return Ok(WorkspacePlan::EMPTY);
            }
            let scalar = compute_scalar_size(op_name, dtypes[0], complex)?;
            let slots = batch_count.min(MAX_BLOCKS);
            plan.slots = slots;
            if !bindings.has_info {
                plan.status_offset = Some(b.alloc_bytes(slots * STATUS_BYTES_PER_BLOCK)?);
            }
            let mat_len = n
                .checked_mul(n)
                .ok_or_else(|| failure(op_name, "matrix size overflows usize"))?;
            plan.pool_offsets[0] = b.alloc_elems(slots, mat_len, scalar)?; // work_pool
            plan.total_bytes = b.cursor;
        }
        LinalgOp::TriangularSolve { left, .. } => {
            let [a_shape, b_shape] = shapes else {
                return Err(failure(
                    op_name,
                    "expected 2 input shapes for workspace planning",
                ));
            };
            let (a_batch, am, an) = split_matrix_shape(op_name, "A", a_shape, complex)?;
            let (b_batch, bm, bn) = split_matrix_shape(op_name, "B", b_shape, complex)?;
            if am != an {
                return Err(failure(
                    op_name,
                    format_args!("A must be square, got {a_shape:?}"),
                ));
            }
            let n = an;
            let (b_match, rhs) = if left { (bm, bn) } else { (bn, bm) };
            if b_match != n {
                return Err(failure(
                    op_name,
                    format_args!(
                        "B shape {b_shape:?} is incompatible with A order {n} for left={left}"
                    ),
                ));
            }
            let out_batch = broadcast_shapes(a_batch, b_batch).map_err(|_| {
                failure(
                    op_name,
                    format_args!("cannot broadcast batch shapes A {a_batch:?} and B {b_batch:?}"),
                )
            })?;
            let batch_count = checked_product(op_name, &out_batch)?;
            if batch_count == 0 || n == 0 || rhs == 0 {
                return Ok(WorkspacePlan::EMPTY);
            }
            let scalar = compute_scalar_size(op_name, dtypes[0], complex)?;
            let slots = batch_count.min(MAX_BLOCKS);
            plan.slots = slots;
            let b_len = n
                .checked_mul(rhs)
                .ok_or_else(|| failure(op_name, "RHS matrix size overflows usize"))?;
            plan.pool_offsets[0] = b.alloc_elems(slots, b_len, scalar)?; // x_pool
            plan.total_bytes = b.cursor;
        }
        LinalgOp::LuFactor { pivot, .. } => {
            let [a_shape] = shapes else {
                return Err(failure(
                    op_name,
                    "expected 1 input shape for workspace planning",
                ));
            };
            let (batch_dims, m, n) = split_matrix_shape(op_name, "A", a_shape, complex)?;
            let k = m.min(n);
            let batch_count = checked_product(op_name, batch_dims)?;
            if batch_count == 0 || k == 0 {
                return Ok(WorkspacePlan::EMPTY);
            }
            check_lu_pivot_i32_bounds(op_name, m, n, pivot)?;
            let scalar = compute_scalar_size(op_name, dtypes[0], complex)?;
            let slots = batch_count.min(MAX_BLOCKS);
            plan.slots = slots;
            if !bindings.has_info {
                plan.status_offset = Some(b.alloc_bytes(slots * STATUS_BYTES_PER_BLOCK)?);
            }
            let mat_len = m
                .checked_mul(n)
                .ok_or_else(|| failure(op_name, "matrix size overflows usize"))?;
            plan.pool_offsets[0] = b.alloc_elems(slots, mat_len, scalar)?; // lu_pool
            plan.total_bytes = b.cursor;
        }
        LinalgOp::LuSolve { left, .. } => {
            let [lu_shape, piv_shape, b_shape] = shapes else {
                return Err(failure(
                    op_name,
                    "expected 3 input shapes for workspace planning",
                ));
            };
            let (lu_batch, lu_m, lu_n) = split_matrix_shape(op_name, "LU", lu_shape, complex)?;
            let [piv_batch @ .., piv_n] = piv_shape else {
                return Err(failure(
                    op_name,
                    format_args!("pivots must have rank >= 1, got {piv_shape:?}"),
                ));
            };
            let (b_batch, bm, bn) = split_matrix_shape(op_name, "B", b_shape, complex)?;
            if lu_m != lu_n {
                return Err(failure(
                    op_name,
                    format_args!("LU must be square, got {lu_shape:?}"),
                ));
            }
            let n = lu_n;
            if *piv_n != n {
                return Err(failure(
                    op_name,
                    format_args!("pivots trailing dim {piv_n} must match LU order {n}"),
                ));
            }
            let (b_match, rhs) = if left { (bm, bn) } else { (bn, bm) };
            if b_match != n {
                return Err(failure(
                    op_name,
                    format_args!(
                        "B shape {b_shape:?} is incompatible with LU order {n} for left={left}"
                    ),
                ));
            }
            let ab_batch = broadcast_shapes(lu_batch, piv_batch).map_err(|_| {
                failure(
                    op_name,
                    format_args!(
                        "cannot broadcast LU batch {lu_batch:?} and pivots batch {piv_batch:?}"
                    ),
                )
            })?;
            let out_batch = broadcast_shapes(&ab_batch, b_batch).map_err(|_| {
                failure(
                    op_name,
                    format_args!("cannot broadcast batch {ab_batch:?} and B batch {b_batch:?}"),
                )
            })?;
            let batch_count = checked_product(op_name, &out_batch)?;
            if batch_count == 0 || n == 0 || rhs == 0 {
                return Ok(WorkspacePlan::EMPTY);
            }
            let scalar = compute_scalar_size(op_name, dtypes[0], complex)?;
            let slots = batch_count.min(MAX_BLOCKS);
            plan.slots = slots;
            plan.status_offset = Some(b.alloc_bytes(slots * STATUS_BYTES_PER_BLOCK)?);
            let b_len = n
                .checked_mul(rhs)
                .ok_or_else(|| failure(op_name, "RHS matrix size overflows usize"))?;
            plan.pool_offsets[0] = b.alloc_elems(slots, b_len, scalar)?; // x_pool
            plan.total_bytes = b.cursor;
        }
        LinalgOp::Qr { mode, .. } => {
            let [a_shape] = shapes else {
                return Err(failure(
                    op_name,
                    "expected 1 input shape for workspace planning",
                ));
            };
            let (batch_dims, m, n) = split_matrix_shape(op_name, "A", a_shape, complex)?;
            let k = m.min(n);
            let batch_count = checked_product(op_name, batch_dims)?;
            if batch_count == 0 || k == 0 {
                return Ok(WorkspacePlan::EMPTY);
            }
            let scalar = compute_scalar_size(op_name, dtypes[0], complex)?;
            let slots = batch_count.min(MAX_BLOCKS);
            plan.slots = slots;
            let a_len = m
                .checked_mul(n)
                .ok_or_else(|| failure(op_name, "matrix size overflows usize"))?;
            let q_cols = match mode {
                QrMode::Reduced => k,
                QrMode::Complete => m,
                QrMode::R => 0,
            };
            let q_len = if bindings.has_q && q_cols > 0 {
                m.checked_mul(q_cols)
                    .ok_or_else(|| failure(op_name, "Q matrix size overflows usize"))?
            } else {
                0
            };
            plan.pool_offsets[0] = b.alloc_elems(slots, a_len, scalar)?; // a_pool
            plan.pool_offsets[1] = b.alloc_elems(slots, q_len, scalar)?; // q_pool
            plan.pool_offsets[2] = b.alloc_elems(slots, k, scalar)?; // tau_pool
            plan.total_bytes = b.cursor;
        }
        LinalgOp::Svd { full_matrices, .. } => {
            let [a_shape] = shapes else {
                return Err(failure(
                    op_name,
                    "expected 1 input shape for workspace planning",
                ));
            };
            let (batch_dims, m_orig, n_orig) = split_matrix_shape(op_name, "A", a_shape, complex)?;
            let k = m_orig.min(n_orig);
            let batch_count = checked_product(op_name, batch_dims)?;
            if batch_count == 0 || k == 0 {
                return Ok(WorkspacePlan::EMPTY);
            }
            let scalar = compute_scalar_size(op_name, dtypes[0], complex)?;
            let slots = batch_count.min(MAX_BLOCKS);
            plan.slots = slots;
            plan.status_offset = Some(b.alloc_bytes(slots * STATUS_BYTES_PER_BLOCK)?);

            let wide = m_orig < n_orig;
            let m = m_orig.max(n_orig);
            let n = k;
            let u_cols = if full_matrices { m } else { n };
            let need_ut = if wide {
                bindings.has_vh
            } else {
                bindings.has_u
            };
            let need_vh = if wide {
                bindings.has_u
            } else {
                bindings.has_vh
            };

            let a_len = m
                .checked_mul(n)
                .ok_or_else(|| failure(op_name, "matrix size overflows usize"))?;
            let ut_len = if need_ut {
                u_cols
                    .checked_mul(m)
                    .ok_or_else(|| failure(op_name, "Ut matrix size overflows usize"))?
            } else {
                0
            };
            let vh_len = if need_vh {
                n.checked_mul(n)
                    .ok_or_else(|| failure(op_name, "Vh matrix size overflows usize"))?
            } else {
                0
            };
            let vec_len = n
                .checked_mul(4)
                .ok_or_else(|| failure(op_name, "vector scratch overflows usize"))?;

            plan.pool_offsets[0] = b.alloc_elems(slots, a_len, scalar)?; // a_pool
            plan.pool_offsets[1] = b.alloc_elems(slots, ut_len, scalar)?; // ut_pool
            plan.pool_offsets[2] = b.alloc_elems(slots, vh_len, scalar)?; // vh_pool
            plan.pool_offsets[3] = b.alloc_elems(slots, vec_len, scalar)?; // vec_pool
            plan.pool_offsets[4] = b.alloc_elems(slots, n, size_of::<i32>())?; // order_pool
            plan.total_bytes = b.cursor;
        }
        LinalgOp::Eigh { .. } => {
            let [a_shape] = shapes else {
                return Err(failure(
                    op_name,
                    "expected 1 input shape for workspace planning",
                ));
            };
            let (batch_dims, m, n) = split_matrix_shape(op_name, "A", a_shape, complex)?;
            if m != n {
                return Err(failure(
                    op_name,
                    format_args!("input A must be square, got {a_shape:?}"),
                ));
            }
            let batch_count = checked_product(op_name, batch_dims)?;
            if batch_count == 0 || n == 0 {
                return Ok(WorkspacePlan::EMPTY);
            }
            let scalar = compute_scalar_size(op_name, dtypes[0], complex)?;
            let slots = batch_count.min(MAX_BLOCKS);
            plan.slots = slots;
            plan.status_offset = Some(b.alloc_bytes(slots * STATUS_BYTES_PER_BLOCK)?);
            if n >= 2 {
                let mat_len = n
                    .checked_mul(n)
                    .ok_or_else(|| failure(op_name, "matrix size overflows usize"))?;
                let v_len = if bindings.has_v { mat_len } else { 0 };
                let vec_len = n
                    .checked_mul(5)
                    .ok_or_else(|| failure(op_name, "vector scratch overflows usize"))?;
                plan.pool_offsets[0] = b.alloc_elems(slots, mat_len, scalar)?; // z_pool
                plan.pool_offsets[1] = b.alloc_elems(slots, v_len, scalar)?; // qt_pool
                plan.pool_offsets[2] = b.alloc_elems(slots, mat_len, scalar)?; // sub_pool
                plan.pool_offsets[3] = b.alloc_elems(slots, v_len, scalar)?; // sub_qt_pool
                plan.pool_offsets[4] = b.alloc_elems(slots, vec_len, scalar)?; // vec_pool
                plan.pool_offsets[5] = b.alloc_elems(slots, vec_len, size_of::<i32>())?; // int_pool
            }
            plan.total_bytes = b.cursor;
        }
    }

    Ok(plan)
}

/// GPU-free contract and capability check shared by `Factory::unsupported_reason`
/// and host unit tests.
pub(crate) fn unsupported_reason(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    dtypes: &[DataType],
) -> Option<String> {
    if opset != OPSET {
        return Some(format!(
            "CUDA {} supports {TORCH_ATEN_DOMAIN} opset {OPSET}, got opset {opset}",
            node.op_type
        ));
    }
    let op = match LinalgOp::from_node(node) {
        Ok(op) => op,
        Err(reason) => return Some(failure(&node.op_type, reason).to_string()),
    };

    let complex = op.is_complex();
    let float_ok = |dt: DataType| dt == DataType::Undefined || is_supported_dtype(dt, complex);
    let float_desc = if complex {
        "FLOAT32 or FLOAT64 (packed complex64/complex128)"
    } else {
        "FLOAT16, BFLOAT16, FLOAT32, or FLOAT64"
    };
    let matches_extent = |a: onnx_runtime_ir::Dim, b: onnx_runtime_ir::Dim| !matches!((a.as_static(), b.as_static()), (Some(x), Some(y)) if x != y);
    fn split_shape_dims(
        s: &Shape,
        complex: bool,
    ) -> Option<(
        &[onnx_runtime_ir::Dim],
        onnx_runtime_ir::Dim,
        onnx_runtime_ir::Dim,
    )> {
        if complex {
            match s.as_slice() {
                [batch @ .., m, n, lane] if !matches!(lane.as_static(), Some(d) if d != 2) => {
                    Some((batch, *m, *n))
                }
                _ => None,
            }
        } else {
            match s.as_slice() {
                [batch @ .., m, n] => Some((batch, *m, *n)),
                _ => None,
            }
        }
    }

    match op {
        LinalgOp::Inv { .. } | LinalgOp::Cholesky { .. } | LinalgOp::Eigh { .. } => {
            if let Some(&dt) = dtypes.first()
                && !float_ok(dt)
            {
                return Some(format!(
                    "CUDA {} requires {float_desc} input, got {dt:?}",
                    op.name()
                ));
            }
            if let [x] = shapes
                && !x.is_empty()
                && !matches!(split_shape_dims(x, complex), Some((_, m, n)) if matches_extent(m, n))
            {
                return Some(format!(
                    "CUDA {} requires square input {}",
                    op.name(),
                    if complex {
                        "[..., N, N, 2]"
                    } else {
                        "[..., N, N]"
                    }
                ));
            }
        }
        LinalgOp::LuFactor { .. } | LinalgOp::Qr { .. } | LinalgOp::Svd { .. } => {
            if let Some(&dt) = dtypes.first()
                && !float_ok(dt)
            {
                return Some(format!(
                    "CUDA {} requires {float_desc} input, got {dt:?}",
                    op.name()
                ));
            }
            if let [x] = shapes
                && !x.is_empty()
                && split_shape_dims(x, complex).is_none()
            {
                return Some(format!(
                    "CUDA {} requires input {}",
                    op.name(),
                    if complex {
                        "[..., M, N, 2] with rank >= 3"
                    } else {
                        "with rank >= 2"
                    }
                ));
            }
            if let LinalgOp::LuFactor { pivot, .. } = op
                && let [x] = shapes
                && let Some((batch, m_dim, n_dim)) = split_shape_dims(x, complex)
                && !batch.iter().any(|d| d.as_static() == Some(0))
                && m_dim.as_static() != Some(0)
                && n_dim.as_static() != Some(0)
            {
                if pivot {
                    if let Some(m) = m_dim.as_static()
                        && let Err(err) = check_lu_pivot_i32_bounds(op.name(), m, 1, true)
                    {
                        return Some(err.to_string());
                    }
                } else if let (Some(m), Some(n)) = (m_dim.as_static(), n_dim.as_static())
                    && let Err(err) = check_lu_pivot_i32_bounds(op.name(), m, n, false)
                {
                    return Some(err.to_string());
                }
            }
        }
        LinalgOp::TriangularSolve { left, .. } => {
            if dtypes.iter().any(|&dt| !float_ok(dt)) {
                return Some(format!(
                    "CUDA linalg_solve_triangular requires {float_desc} inputs"
                ));
            }
            if let [a, b] = dtypes
                && *a != DataType::Undefined
                && *b != DataType::Undefined
                && a != b
            {
                return Some(format!(
                    "CUDA linalg_solve_triangular requires matching A and B dtypes, got {a:?} and {b:?}"
                ));
            }
            if let [a, b] = shapes {
                if !a.is_empty()
                    && !matches!(split_shape_dims(a, complex), Some((_, m, n)) if matches_extent(m, n))
                {
                    return Some(format!(
                        "CUDA linalg_solve_triangular requires square A{}",
                        if complex {
                            "[..., N, N, 2]"
                        } else {
                            "[..., N, N]"
                        }
                    ));
                }
                if !b.is_empty() && split_shape_dims(b, complex).is_none() {
                    return Some(format!(
                        "CUDA linalg_solve_triangular requires B {}",
                        if complex {
                            "[..., M, K, 2] with rank >= 3"
                        } else {
                            "with rank >= 2"
                        }
                    ));
                }
                if let (Some((a_batch, am, an)), Some((b_batch, bm, bn))) =
                    (split_shape_dims(a, complex), split_shape_dims(b, complex))
                {
                    let b_dim = if left { bm } else { bn };
                    if !matches_extent(am, b_dim) || !matches_extent(an, b_dim) {
                        return Some(
                            "CUDA linalg_solve_triangular matrix order N must match corresponding B dimension"
                                .into(),
                        );
                    }
                    if let (Some(ab), Some(bb)) = (
                        a_batch
                            .iter()
                            .map(|d| d.as_static())
                            .collect::<Option<Vec<_>>>(),
                        b_batch
                            .iter()
                            .map(|d| d.as_static())
                            .collect::<Option<Vec<_>>>(),
                    ) {
                        let out_batch = match broadcast_shapes(&ab, &bb) {
                            Ok(ob) => ob,
                            Err(_) => {
                                return Some(format!(
                                    "CUDA linalg_solve_triangular cannot broadcast batch shapes {ab:?} and {bb:?}"
                                ));
                            }
                        };
                        if let Err(err) = build_broadcast2(op.name(), &ab, &bb, &out_batch) {
                            return Some(err.to_string());
                        }
                    }
                }
            }
        }
        LinalgOp::LuSolve { left, .. } => {
            if let [lu_dt, piv_dt, b_dt] = dtypes {
                if !float_ok(*lu_dt) || !float_ok(*b_dt) {
                    return Some(format!(
                        "CUDA linalg_lu_solve requires {float_desc} for LU and B"
                    ));
                }
                if *piv_dt != DataType::Undefined && *piv_dt != DataType::Int32 {
                    return Some(format!(
                        "CUDA linalg_lu_solve requires INT32 pivots, got {piv_dt:?}"
                    ));
                }
                if *lu_dt != DataType::Undefined && *b_dt != DataType::Undefined && lu_dt != b_dt {
                    return Some(format!(
                        "CUDA linalg_lu_solve requires matching LU and B dtypes, got {lu_dt:?} and {b_dt:?}"
                    ));
                }
            }
            if let [lu, piv, b] = shapes {
                if !lu.is_empty()
                    && !matches!(split_shape_dims(lu, complex), Some((_, m, n)) if matches_extent(m, n))
                {
                    return Some(format!(
                        "CUDA linalg_lu_solve requires square LU{}",
                        if complex {
                            "[..., N, N, 2]"
                        } else {
                            "[..., N, N]"
                        }
                    ));
                }
                if !b.is_empty() && split_shape_dims(b, complex).is_none() {
                    return Some(format!(
                        "CUDA linalg_lu_solve requires B {}",
                        if complex {
                            "[..., M, K, 2] with rank >= 3"
                        } else {
                            "with rank >= 2"
                        }
                    ));
                }
                if let (Some((lu_batch, lm, ln)), [piv_batch @ .., pn], Some((b_batch, bm, bn))) = (
                    split_shape_dims(lu, complex),
                    piv.as_slice(),
                    split_shape_dims(b, complex),
                ) {
                    let b_dim = if left { bm } else { bn };
                    if !matches_extent(lm, *pn)
                        || !matches_extent(ln, *pn)
                        || !matches_extent(lm, b_dim)
                        || !matches_extent(ln, b_dim)
                    {
                        return Some(
                            "CUDA linalg_lu_solve requires LU, pivots, and B to agree on matrix order N"
                                .into(),
                        );
                    }
                    if let (Some(lb), Some(pb), Some(bb)) = (
                        lu_batch
                            .iter()
                            .map(|d| d.as_static())
                            .collect::<Option<Vec<_>>>(),
                        piv_batch
                            .iter()
                            .map(|d| d.as_static())
                            .collect::<Option<Vec<_>>>(),
                        b_batch
                            .iter()
                            .map(|d| d.as_static())
                            .collect::<Option<Vec<_>>>(),
                    ) {
                        let ab = match broadcast_shapes(&lb, &pb) {
                            Ok(v) => v,
                            Err(_) => {
                                return Some(format!(
                                    "CUDA linalg_lu_solve cannot broadcast LU batch {lb:?} and pivots batch {pb:?}"
                                ));
                            }
                        };
                        let out_batch = match broadcast_shapes(&ab, &bb) {
                            Ok(v) => v,
                            Err(_) => {
                                return Some(format!(
                                    "CUDA linalg_lu_solve cannot broadcast batch {ab:?} and B batch {bb:?}"
                                ));
                            }
                        };
                        if let Err(err) = build_broadcast3(op.name(), &lb, &pb, &bb, &out_batch) {
                            return Some(err.to_string());
                        }
                    }
                }
            }
        }
    }
    None
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        if let Some(version) = node.version
            && version != OPSET as i64
        {
            return Err(failure(
                &node.op_type,
                format_args!(
                    "supports {TORCH_ATEN_DOMAIN} opset {OPSET}, got node opset {version}"
                ),
            ));
        }
        let op = LinalgOp::from_node(node).map_err(|reason| failure(&node.op_type, reason))?;
        let bindings = OutputBindings::from_node(op, node);
        Ok(Box::new(LinalgKernel {
            runtime: self.0.clone(),
            op,
            bindings,
        }))
    }

    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        unsupported_reason(node, opset, shapes, dtypes)
    }
}

struct LinalgKernel {
    runtime: Arc<CudaRuntime>,
    op: LinalgOp,
    bindings: OutputBindings,
}

fn needs_host_error_check(op: LinalgOp, bindings: OutputBindings) -> bool {
    match op {
        LinalgOp::Inv { .. }
        | LinalgOp::LuSolve { .. }
        | LinalgOp::Svd { .. }
        | LinalgOp::Eigh { .. } => true,
        LinalgOp::Cholesky { .. } | LinalgOp::LuFactor { .. } => !bindings.has_info,
        LinalgOp::TriangularSolve { .. } | LinalgOp::Qr { .. } => false,
    }
}

fn capture_support_for(op: LinalgOp, bindings: OutputBindings) -> CaptureSupport {
    if !needs_host_error_check(op, bindings) {
        return CaptureSupport::Supported;
    }
    match op {
        LinalgOp::Inv { .. } => CaptureSupport::unsupported(
            "CUDA linalg_inv reads device status to report non-finite or singular matrices",
        ),
        LinalgOp::Cholesky { .. } => CaptureSupport::unsupported(
            "CUDA linalg_cholesky_ex without `info` output reads device status to report non-positive-definite matrices",
        ),
        LinalgOp::LuFactor { .. } => CaptureSupport::unsupported(
            "CUDA linalg_lu_factor_ex without `info` output reads device status to report singular matrices",
        ),
        LinalgOp::LuSolve { .. } => CaptureSupport::unsupported(
            "CUDA linalg_lu_solve reads device status to validate 1-based pivot indices",
        ),
        LinalgOp::Svd { .. } => CaptureSupport::unsupported(
            "CUDA linalg_svd reads device status to report non-finite inputs or convergence failure",
        ),
        LinalgOp::Eigh { .. } => CaptureSupport::unsupported(
            "CUDA linalg_eigh reads device status to report non-finite inputs or convergence failure",
        ),
        LinalgOp::TriangularSolve { .. } | LinalgOp::Qr { .. } => CaptureSupport::Supported,
    }
}

fn format_status_error(
    op: LinalgOp,
    slots: &[[u64; STATUS_WORDS_PER_BLOCK]],
    order_for_context: usize,
) -> Result<()> {
    let op_name = op.name();
    let best = slots
        .iter()
        .filter(|s| s[0] != ERR_OK)
        .min_by_key(|s| s[1])
        .copied();
    let Some([code, batch, aux0, aux1]) = best else {
        return Ok(());
    };
    match code {
        ERR_NON_FINITE => Err(failure(
            op_name,
            format_args!(
                "matrix {batch} has non-finite input at row {aux0}, column {aux1}; provide finite entries"
            ),
        )),
        ERR_SINGULAR => match op {
            LinalgOp::Inv { .. } => Err(failure(
                op_name,
                format_args!(
                    "matrix {batch} is singular at pivot {aux0}; provide an invertible matrix"
                ),
            )),
            LinalgOp::LuFactor { .. } => Err(failure(
                op_name,
                format_args!(
                    "matrix {batch} is singular at 1-based diagonal U[{aux0}, {aux0}] == 0; \
                     provide a nonsingular matrix or bind the optional third `info` output"
                ),
            )),
            _ => Err(failure(
                op_name,
                format_args!("matrix {batch} is singular at pivot {aux0}"),
            )),
        },
        ERR_NOT_SPD => Err(failure(
            op_name,
            format_args!(
                "matrix {batch} is not positive definite (leading minor {aux0} failed); \
                 provide a symmetric positive-definite matrix or bind the optional `info` output"
            ),
        )),
        ERR_BAD_PIVOT => {
            let bad = aux1 as u32 as i32;
            Err(failure(
                op_name,
                format_args!(
                    "matrix {batch} has out-of-range 1-based pivot pivots[{aux0}]={bad} for order {order_for_context}; \
                     expected 1..={order_for_context} from linalg_lu_factor_ex"
                ),
            ))
        }
        ERR_NO_CONVERGE => {
            let max_iters = match op {
                LinalgOp::Svd { .. } => 60 * order_for_context,
                LinalgOp::Eigh { .. } => 60,
                _ => 60,
            };
            Err(failure(
                op_name,
                format_args!(
                    "matrix {batch} failed to converge on block [{aux0}..={aux1}] within {max_iters} iterations; \
                     check input conditioning or scale"
                ),
            ))
        }
        other => Err(failure(
            op_name,
            format_args!("unexpected device status code {other} on matrix {batch}"),
        )),
    }
}

impl LinalgKernel {
    fn check_device_and_contiguous(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
    ) -> Result<()> {
        validate_device_tensors(
            self.op.name(),
            DeviceId::cuda(self.runtime.ordinal()),
            inputs,
            outputs,
        )
    }

    fn bind_scratch(
        &self,
        workspace: Option<WorkspaceView>,
        plan: &WorkspacePlan,
    ) -> Result<CUdeviceptr> {
        if plan.total_bytes == 0 {
            return Ok(0);
        }
        let op = self.op.name();
        let view = workspace
            .filter(|w| {
                w.bytes() >= plan.total_bytes
                    && !w.ptr().0.is_null()
                    && (w.ptr().0 as usize).is_multiple_of(SCRATCH_ALIGN)
            })
            .ok_or_else(|| {
                failure(
                    op,
                    format_args!(
                        "executor must supply at least {} bytes of {SCRATCH_ALIGN}-byte aligned device scratch",
                        plan.total_bytes
                    ),
                )
            })?;
        Ok(cuptr(view.ptr().0 as *const c_void))
    }

    fn zero_device_bytes(&self, ptr: CUdeviceptr, bytes: usize, label: &str) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.runtime.bind()?;
        // SAFETY: `ptr` covers `bytes` bytes of a validated output or step-scoped
        // workspace allocation on the active stream.
        unsafe { memset_d8_async(ptr, 0, bytes, self.runtime.stream_ptr()) }
            .map_err(|e| driver_err(label, e))
    }

    fn read_status_and_check(
        &self,
        status_ptr: CUdeviceptr,
        slots: usize,
        order_for_context: usize,
    ) -> Result<()> {
        if slots == 0 {
            return Ok(());
        }
        if self.runtime.is_capturing()? {
            return Err(failure(
                self.op.name(),
                "cannot read device status during CUDA graph capture; run eagerly or bind `info` where supported",
            ));
        }
        let mut host = vec![[0u64; STATUS_WORDS_PER_BLOCK]; slots];
        let byte_len = slots * STATUS_BYTES_PER_BLOCK;
        // SAFETY: `host` is a contiguous `[[u64; 4]]` buffer of `byte_len` bytes and
        // `status_ptr` covers `byte_len` bytes of the active step-scoped scratch.
        let host_bytes =
            unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr().cast::<u8>(), byte_len) };
        // SAFETY: `status_ptr` is a live device slice of `byte_len` bytes.
        unsafe { self.runtime.dtoh(host_bytes, status_ptr) }?;
        format_status_error(self.op, &host, order_for_context)
    }

    fn launch_batched_identity(
        &self,
        out: &mut TensorMut,
        batch_count: usize,
        order: usize,
    ) -> Result<()> {
        let op = self.op.name();
        let complex = self.op.is_complex();
        if batch_count == 0 || order == 0 {
            return Ok(());
        }
        if matches!(out.dtype, DataType::Float16 | DataType::BFloat16) {
            self.runtime.require_nvrtc_half_headers(op)?;
        }
        let suffix = dtype_suffix(op, out.dtype, complex)?;
        let entry = format!("batched_identity_{suffix}");
        let func = self.runtime.nvrtc_function(MODULE_KEY, SOURCE, &entry)?;
        let out_ptr = cuptr(out.data_ptr_mut::<u8>().cast_const().cast());
        let total = batch_count
            .checked_mul(order)
            .and_then(|v| v.checked_mul(order))
            .ok_or_else(|| failure(op, "identity output element count overflows usize"))?;
        let grid = total.div_ceil(BLOCK_THREADS as usize).min(MAX_BLOCKS * 4) as u32;
        let bc = batch_count as u64;
        let ord = order as u64;
        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&func);
        launch.arg(&out_ptr).arg(&bc).arg(&ord);
        // SAFETY: `out_ptr` is a validated contiguous output covering `batch_count * order * order` elements.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (grid.max(1), 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_err(&format!("launch CUDA {op} ({entry})"), e))?;
        Ok(())
    }

    fn exec_inv(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let op = self.op.name();
        let complex = self.op.is_complex();
        let [a] = inputs else {
            return Err(failure(op, "expected 1 input A[..., N, N]"));
        };
        let [x] = outputs else {
            return Err(failure(op, "expected 1 output X[..., N, N]"));
        };
        let suffix = dtype_suffix(op, a.dtype, complex)?;
        if x.dtype != a.dtype {
            return Err(failure(
                op,
                format_args!(
                    "output dtype {:?} must match input dtype {:?}",
                    x.dtype, a.dtype
                ),
            ));
        }
        let (batch_dims, m, n) = split_matrix_shape(op, "A", a.shape, complex)?;
        if m != n || x.shape != a.shape {
            return Err(failure(
                op,
                format_args!(
                    "input trailing dimensions must be square and output must match input shape; got A {:?}, X {:?}",
                    a.shape, x.shape
                ),
            ));
        }
        let batch_count = checked_product(op, batch_dims)?;
        if batch_count == 0 || n == 0 {
            return Ok(());
        }
        let plan = plan_workspace(self.op, self.bindings, &[a.shape], &[a.dtype])?;
        let base = self.bind_scratch(workspace, &plan)?;
        let status_ptr = base + plan.status_offset.unwrap() as u64;
        self.zero_device_bytes(
            status_ptr,
            plan.slots * STATUS_BYTES_PER_BLOCK,
            "zero CUDA linalg_inv status",
        )?;

        if matches!(a.dtype, DataType::Float16 | DataType::BFloat16) {
            self.runtime.require_nvrtc_half_headers(op)?;
        }
        let entry = format!("linalg_inv_{suffix}");
        let func = self.runtime.nvrtc_function(MODULE_KEY, SOURCE, &entry)?;
        let a_ptr = cuptr(a.data_ptr::<u8>().cast());
        let x_ptr = cuptr(x.data_ptr_mut::<u8>().cast_const().cast());
        let lu_pool = if n >= 2 {
            base + plan.pool_offsets[0] as u64
        } else {
            0
        };
        let work_pool = if n >= 2 {
            base + plan.pool_offsets[1] as u64
        } else {
            0
        };
        let piv_pool = if n >= 2 {
            base + plan.pool_offsets[2] as u64
        } else {
            0
        };
        let perm_pool = if n >= 2 {
            base + plan.pool_offsets[3] as u64
        } else {
            0
        };
        let n_u64 = n as u64;
        let bc_u64 = batch_count as u64;

        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&func);
        launch
            .arg(&a_ptr)
            .arg(&x_ptr)
            .arg(&status_ptr)
            .arg(&lu_pool)
            .arg(&work_pool)
            .arg(&piv_pool)
            .arg(&perm_pool)
            .arg(&n_u64)
            .arg(&bc_u64);
        // SAFETY: validated device pointers and exact per-block scratch sub-allocations.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (plan.slots as u32, 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_err(&format!("launch CUDA {op} ({entry})"), e))?;
        self.read_status_and_check(status_ptr, plan.slots, n)
    }

    fn exec_cholesky(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
        upper: bool,
    ) -> Result<()> {
        let op = self.op.name();
        let complex = self.op.is_complex();
        let [a] = inputs else {
            return Err(failure(op, "expected 1 input A[..., N, N]"));
        };
        if outputs.is_empty() || outputs.len() > 2 || outputs[0].is_absent() {
            return Err(failure(
                op,
                "expected output L[..., N, N] and optional output info[...]",
            ));
        }
        let suffix = dtype_suffix(op, a.dtype, complex)?;
        let (l_slice, info_slice) = outputs.split_at_mut(1);
        let l_out = &mut l_slice[0];
        let info_out = info_slice.first_mut().filter(|o| !o.is_absent());

        if l_out.dtype != a.dtype {
            return Err(failure(
                op,
                format_args!(
                    "output L dtype {:?} must match input A dtype {:?}",
                    l_out.dtype, a.dtype
                ),
            ));
        }
        let (batch_dims, m, n) = split_matrix_shape(op, "A", a.shape, complex)?;
        if m != n || l_out.shape != a.shape {
            return Err(failure(
                op,
                format_args!(
                    "input A must be square and output L must match; got A {:?}, L {:?}",
                    a.shape, l_out.shape
                ),
            ));
        }
        if let Some(info) = info_out.as_deref() {
            if info.dtype != DataType::Int32 {
                return Err(failure(
                    op,
                    format_args!("output info must have INT32 dtype, got {:?}", info.dtype),
                ));
            }
            if info.shape != batch_dims {
                return Err(failure(
                    op,
                    format_args!(
                        "output info shape {:?} must match batch shape {batch_dims:?}",
                        info.shape
                    ),
                ));
            }
        }
        let batch_count = checked_product(op, batch_dims)?;
        if batch_count == 0 {
            return Ok(());
        }
        if n == 0 {
            if let Some(info) = info_out {
                let info_ptr = cuptr(info.data_ptr_mut::<u8>().cast_const().cast());
                self.zero_device_bytes(
                    info_ptr,
                    batch_count * size_of::<i32>(),
                    "zero CUDA linalg_cholesky_ex empty info",
                )?;
            }
            return Ok(());
        }

        let eff_bindings = OutputBindings {
            has_info: info_out.is_some(),
            ..self.bindings
        };
        let plan = plan_workspace(self.op, eff_bindings, &[a.shape], &[a.dtype])?;
        let base = self.bind_scratch(workspace, &plan)?;
        let status_ptr = match plan.status_offset {
            Some(off) => {
                let ptr = base + off as u64;
                self.zero_device_bytes(
                    ptr,
                    plan.slots * STATUS_BYTES_PER_BLOCK,
                    "zero CUDA linalg_cholesky_ex status",
                )?;
                ptr
            }
            None => 0,
        };

        if matches!(a.dtype, DataType::Float16 | DataType::BFloat16) {
            self.runtime.require_nvrtc_half_headers(op)?;
        }
        let entry = format!("linalg_cholesky_{suffix}");
        let func = self.runtime.nvrtc_function(MODULE_KEY, SOURCE, &entry)?;
        let a_ptr = cuptr(a.data_ptr::<u8>().cast());
        let l_ptr = cuptr(l_out.data_ptr_mut::<u8>().cast_const().cast());
        let info_ptr = match info_out {
            Some(info) => cuptr(info.data_ptr_mut::<u8>().cast_const().cast()),
            None => 0,
        };
        let work_pool = base + plan.pool_offsets[0] as u64;
        let n_u64 = n as u64;
        let bc_u64 = batch_count as u64;
        let upper_u32 = u32::from(upper);

        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&func);
        launch
            .arg(&a_ptr)
            .arg(&l_ptr)
            .arg(&info_ptr)
            .arg(&status_ptr)
            .arg(&work_pool)
            .arg(&n_u64)
            .arg(&bc_u64)
            .arg(&upper_u32);
        // SAFETY: validated device pointers and exact per-block scratch sub-allocations.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (plan.slots as u32, 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_err(&format!("launch CUDA {op} ({entry})"), e))?;

        if status_ptr != 0 {
            self.read_status_and_check(status_ptr, plan.slots, n)?;
        }
        Ok(())
    }

    fn exec_triangular_solve(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
        upper: bool,
        left: bool,
        unitriangular: bool,
    ) -> Result<()> {
        let op = self.op.name();
        let complex = self.op.is_complex();
        let [a, b] = inputs else {
            return Err(failure(op, "expected 2 inputs A and B"));
        };
        let [x_out] = outputs else {
            return Err(failure(op, "expected 1 output X"));
        };
        let suffix = dtype_suffix(op, a.dtype, complex)?;
        if b.dtype != a.dtype || x_out.dtype != a.dtype {
            return Err(failure(
                op,
                format_args!(
                    "A, B, and X must share the same floating dtype; got A {:?}, B {:?}, X {:?}",
                    a.dtype, b.dtype, x_out.dtype
                ),
            ));
        }
        let (a_batch, am, an) = split_matrix_shape(op, "A", a.shape, complex)?;
        let (b_batch, bm, bn) = split_matrix_shape(op, "B", b.shape, complex)?;
        if am != an {
            return Err(failure(
                op,
                format_args!("A trailing dimensions must be square, got {:?}", a.shape),
            ));
        }
        let n = an;
        let (b_match, rhs) = if left { (bm, bn) } else { (bn, bm) };
        if b_match != n {
            return Err(failure(
                op,
                format_args!(
                    "B shape {:?} is incompatible with A order {n} for left={left}",
                    b.shape
                ),
            ));
        }
        let out_batch = broadcast_shapes(a_batch, b_batch).map_err(|_| {
            failure(
                op,
                format_args!("cannot broadcast batch shapes A {a_batch:?} and B {b_batch:?}"),
            )
        })?;
        let mut expected_out = out_batch.clone();
        expected_out.push(bm);
        expected_out.push(bn);
        if complex {
            expected_out.push(2);
        }
        if x_out.shape != expected_out.as_slice() {
            return Err(failure(
                op,
                format_args!(
                    "output X shape {:?} must match {expected_out:?}",
                    x_out.shape
                ),
            ));
        }
        let batch_count = checked_product(op, &out_batch)?;
        if batch_count == 0 || n == 0 || rhs == 0 {
            return Ok(());
        }
        let desc = build_broadcast2(op, a_batch, b_batch, &out_batch)?;
        let plan = plan_workspace(
            self.op,
            self.bindings,
            &[a.shape, b.shape],
            &[a.dtype, b.dtype],
        )?;
        let base = self.bind_scratch(workspace, &plan)?;

        if matches!(a.dtype, DataType::Float16 | DataType::BFloat16) {
            self.runtime.require_nvrtc_half_headers(op)?;
        }
        let entry = format!("linalg_solve_triangular_{suffix}");
        let func = self.runtime.nvrtc_function(MODULE_KEY, SOURCE, &entry)?;
        let a_ptr = cuptr(a.data_ptr::<u8>().cast());
        let b_ptr = cuptr(b.data_ptr::<u8>().cast());
        let x_ptr = cuptr(x_out.data_ptr_mut::<u8>().cast_const().cast());
        let x_pool = base + plan.pool_offsets[0] as u64;
        let n_u64 = n as u64;
        let rhs_u64 = rhs as u64;
        let bc_u64 = batch_count as u64;
        let upper_u32 = u32::from(upper);
        let left_u32 = u32::from(left);
        let unit_u32 = u32::from(unitriangular);

        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&func);
        launch
            .arg(&a_ptr)
            .arg(&b_ptr)
            .arg(&x_ptr)
            .arg(&x_pool)
            .arg(&n_u64)
            .arg(&rhs_u64)
            .arg(&bc_u64)
            .arg(&upper_u32)
            .arg(&left_u32)
            .arg(&unit_u32)
            .arg(&desc);
        // SAFETY: validated device pointers, POD broadcast descriptor, and exact scratch layout.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (plan.slots as u32, 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_err(&format!("launch CUDA {op} ({entry})"), e))?;
        Ok(())
    }

    fn exec_lu_factor(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
        pivot: bool,
    ) -> Result<()> {
        let op = self.op.name();
        let complex = self.op.is_complex();
        let [a] = inputs else {
            return Err(failure(op, "expected 1 input A[..., M, N]"));
        };
        if outputs.len() < 2
            || outputs.len() > 3
            || outputs[0].is_absent()
            || outputs[1].is_absent()
        {
            return Err(failure(
                op,
                "expected outputs (LU, pivots) and optional third output info",
            ));
        }
        let suffix = dtype_suffix(op, a.dtype, complex)?;
        let (lu_slice, rest) = outputs.split_at_mut(1);
        let (piv_slice, info_slice) = rest.split_at_mut(1);
        let lu_out = &mut lu_slice[0];
        let piv_out = &mut piv_slice[0];
        let info_out = info_slice.first_mut().filter(|o| !o.is_absent());

        let (batch_dims, m, n) = split_matrix_shape(op, "A", a.shape, complex)?;
        let k = m.min(n);

        if lu_out.dtype != a.dtype || lu_out.shape != a.shape {
            return Err(failure(
                op,
                format_args!(
                    "output LU ({:?}, {:?}) must match input A ({:?}, {:?})",
                    lu_out.dtype, lu_out.shape, a.dtype, a.shape
                ),
            ));
        }
        let mut expected_piv = batch_dims.to_vec();
        expected_piv.push(k);
        if piv_out.dtype != DataType::Int32 || piv_out.shape != expected_piv.as_slice() {
            return Err(failure(
                op,
                format_args!(
                    "output pivots must be INT32 with shape {expected_piv:?}; got {:?}, {:?}",
                    piv_out.dtype, piv_out.shape
                ),
            ));
        }
        if let Some(info) = info_out.as_deref()
            && (info.dtype != DataType::Int32 || info.shape != batch_dims)
        {
            return Err(failure(
                op,
                format_args!(
                    "output info must be INT32 with shape {batch_dims:?}; got {:?}, {:?}",
                    info.dtype, info.shape
                ),
            ));
        }

        let batch_count = checked_product(op, batch_dims)?;
        if batch_count == 0 {
            return Ok(());
        }
        if k == 0 {
            if let Some(info) = info_out {
                let info_ptr = cuptr(info.data_ptr_mut::<u8>().cast_const().cast());
                self.zero_device_bytes(
                    info_ptr,
                    batch_count * size_of::<i32>(),
                    "zero CUDA linalg_lu_factor_ex empty info",
                )?;
            }
            return Ok(());
        }
        check_lu_pivot_i32_bounds(op, m, n, pivot)?;

        let eff_bindings = OutputBindings {
            has_info: info_out.is_some(),
            ..self.bindings
        };
        let plan = plan_workspace(self.op, eff_bindings, &[a.shape], &[a.dtype])?;
        let base = self.bind_scratch(workspace, &plan)?;
        let status_ptr = match plan.status_offset {
            Some(off) => {
                let ptr = base + off as u64;
                self.zero_device_bytes(
                    ptr,
                    plan.slots * STATUS_BYTES_PER_BLOCK,
                    "zero CUDA linalg_lu_factor_ex status",
                )?;
                ptr
            }
            None => 0,
        };

        if matches!(a.dtype, DataType::Float16 | DataType::BFloat16) {
            self.runtime.require_nvrtc_half_headers(op)?;
        }
        let entry = format!("linalg_lu_factor_{suffix}");
        let func = self.runtime.nvrtc_function(MODULE_KEY, SOURCE, &entry)?;
        let a_ptr = cuptr(a.data_ptr::<u8>().cast());
        let lu_ptr = cuptr(lu_out.data_ptr_mut::<u8>().cast_const().cast());
        let piv_ptr = cuptr(piv_out.data_ptr_mut::<u8>().cast_const().cast());
        let info_ptr = match info_out {
            Some(info) => cuptr(info.data_ptr_mut::<u8>().cast_const().cast()),
            None => 0,
        };
        let lu_pool = base + plan.pool_offsets[0] as u64;
        let m_u64 = m as u64;
        let n_u64 = n as u64;
        let bc_u64 = batch_count as u64;
        let piv_u32 = u32::from(pivot);

        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&func);
        launch
            .arg(&a_ptr)
            .arg(&lu_ptr)
            .arg(&piv_ptr)
            .arg(&info_ptr)
            .arg(&status_ptr)
            .arg(&lu_pool)
            .arg(&m_u64)
            .arg(&n_u64)
            .arg(&bc_u64)
            .arg(&piv_u32);
        // SAFETY: validated device pointers and exact per-block scratch sub-allocations.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (plan.slots as u32, 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_err(&format!("launch CUDA {op} ({entry})"), e))?;

        if status_ptr != 0 {
            self.read_status_and_check(status_ptr, plan.slots, k)?;
        }
        Ok(())
    }

    fn exec_lu_solve(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
        left: bool,
        adjoint: bool,
    ) -> Result<()> {
        let op = self.op.name();
        let complex = self.op.is_complex();
        let [lu, pivots, b] = inputs else {
            return Err(failure(op, "expected 3 inputs (LU, pivots, B)"));
        };
        let [x_out] = outputs else {
            return Err(failure(op, "expected 1 output X"));
        };
        let suffix = dtype_suffix(op, lu.dtype, complex)?;
        if b.dtype != lu.dtype || x_out.dtype != lu.dtype {
            return Err(failure(
                op,
                format_args!(
                    "LU, B, and X must share the same floating dtype; got LU {:?}, B {:?}, X {:?}",
                    lu.dtype, b.dtype, x_out.dtype
                ),
            ));
        }
        if pivots.dtype != DataType::Int32 {
            return Err(failure(
                op,
                format_args!("pivots must have INT32 dtype, got {:?}", pivots.dtype),
            ));
        }
        let (lu_batch, lu_m, lu_n) = split_matrix_shape(op, "LU", lu.shape, complex)?;
        let [piv_batch @ .., piv_n] = pivots.shape else {
            return Err(failure(
                op,
                format_args!("pivots must have rank >= 1, got {:?}", pivots.shape),
            ));
        };
        let (b_batch, bm, bn) = split_matrix_shape(op, "B", b.shape, complex)?;
        if lu_m != lu_n {
            return Err(failure(
                op,
                format_args!("LU trailing dimensions must be square, got {:?}", lu.shape),
            ));
        }
        let n = lu_n;
        if *piv_n != n {
            return Err(failure(
                op,
                format_args!("pivots trailing dimension {piv_n} must match LU order {n}"),
            ));
        }
        let (b_match, rhs) = if left { (bm, bn) } else { (bn, bm) };
        if b_match != n {
            return Err(failure(
                op,
                format_args!(
                    "B shape {:?} is incompatible with LU order {n} for left={left}",
                    b.shape
                ),
            ));
        }
        let ab_batch = broadcast_shapes(lu_batch, piv_batch).map_err(|_| {
            failure(
                op,
                format_args!(
                    "cannot broadcast LU batch {lu_batch:?} and pivots batch {piv_batch:?}"
                ),
            )
        })?;
        let out_batch = broadcast_shapes(&ab_batch, b_batch).map_err(|_| {
            failure(
                op,
                format_args!("cannot broadcast batch {ab_batch:?} and B batch {b_batch:?}"),
            )
        })?;
        let mut expected_out = out_batch.clone();
        expected_out.push(bm);
        expected_out.push(bn);
        if complex {
            expected_out.push(2);
        }
        if x_out.shape != expected_out.as_slice() {
            return Err(failure(
                op,
                format_args!(
                    "output X shape {:?} must match {expected_out:?}",
                    x_out.shape
                ),
            ));
        }
        let batch_count = checked_product(op, &out_batch)?;
        if batch_count == 0 || n == 0 || rhs == 0 {
            return Ok(());
        }
        let desc = build_broadcast3(op, lu_batch, piv_batch, b_batch, &out_batch)?;
        let plan = plan_workspace(
            self.op,
            self.bindings,
            &[lu.shape, pivots.shape, b.shape],
            &[lu.dtype, pivots.dtype, b.dtype],
        )?;
        let base = self.bind_scratch(workspace, &plan)?;
        let status_ptr = base + plan.status_offset.unwrap() as u64;
        self.zero_device_bytes(
            status_ptr,
            plan.slots * STATUS_BYTES_PER_BLOCK,
            "zero CUDA linalg_lu_solve status",
        )?;

        if matches!(lu.dtype, DataType::Float16 | DataType::BFloat16) {
            self.runtime.require_nvrtc_half_headers(op)?;
        }
        let entry = format!("linalg_lu_solve_{suffix}");
        let func = self.runtime.nvrtc_function(MODULE_KEY, SOURCE, &entry)?;
        let lu_ptr = cuptr(lu.data_ptr::<u8>().cast());
        let piv_ptr = cuptr(pivots.data_ptr::<u8>().cast());
        let b_ptr = cuptr(b.data_ptr::<u8>().cast());
        let x_ptr = cuptr(x_out.data_ptr_mut::<u8>().cast_const().cast());
        let x_pool = base + plan.pool_offsets[0] as u64;
        let n_u64 = n as u64;
        let rhs_u64 = rhs as u64;
        let bc_u64 = batch_count as u64;
        let left_u32 = u32::from(left);
        let adj_u32 = u32::from(adjoint);

        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&func);
        launch
            .arg(&lu_ptr)
            .arg(&piv_ptr)
            .arg(&b_ptr)
            .arg(&x_ptr)
            .arg(&status_ptr)
            .arg(&x_pool)
            .arg(&n_u64)
            .arg(&rhs_u64)
            .arg(&bc_u64)
            .arg(&left_u32)
            .arg(&adj_u32)
            .arg(&desc);
        // SAFETY: validated device pointers, POD broadcast descriptor, and exact scratch layout.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (plan.slots as u32, 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_err(&format!("launch CUDA {op} ({entry})"), e))?;
        self.read_status_and_check(status_ptr, plan.slots, n)
    }

    fn exec_qr(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
        mode: QrMode,
    ) -> Result<()> {
        let op = self.op.name();
        let complex = self.op.is_complex();
        let [a] = inputs else {
            return Err(failure(op, "expected 1 input A[..., M, N]"));
        };
        if outputs.len() != 2 {
            return Err(failure(op, "expected 2 output slots (Q, R)"));
        }
        let suffix = dtype_suffix(op, a.dtype, complex)?;
        let (batch_dims, m, n) = split_matrix_shape(op, "A", a.shape, complex)?;
        let k = m.min(n);

        let (q_slice, r_slice) = outputs.split_at_mut(1);
        let mut q_out = (!q_slice[0].is_absent()).then_some(&mut q_slice[0]);
        let r_out = (!r_slice[0].is_absent()).then_some(&mut r_slice[0]);

        let (q_cols, r_rows) = match mode {
            QrMode::Reduced => (k, k),
            QrMode::Complete => (m, m),
            QrMode::R => (0, k),
        };

        if let Some(q) = q_out.as_deref() {
            if q.dtype != a.dtype {
                return Err(failure(
                    op,
                    format_args!(
                        "output Q dtype {:?} must match A dtype {:?}",
                        q.dtype, a.dtype
                    ),
                ));
            }
            if mode == QrMode::R {
                if !q.shape.contains(&0) {
                    return Err(failure(
                        op,
                        format_args!(
                            "for mode=\"r\", output Q must be empty, got shape {:?}",
                            q.shape
                        ),
                    ));
                }
            } else {
                let mut expected_q = batch_dims.to_vec();
                expected_q.push(m);
                expected_q.push(q_cols);
                if complex {
                    expected_q.push(2);
                }
                if q.shape != expected_q.as_slice() {
                    return Err(failure(
                        op,
                        format_args!("output Q shape {:?} must match {expected_q:?}", q.shape),
                    ));
                }
            }
        }
        if let Some(r) = r_out.as_deref() {
            if r.dtype != a.dtype {
                return Err(failure(
                    op,
                    format_args!(
                        "output R dtype {:?} must match A dtype {:?}",
                        r.dtype, a.dtype
                    ),
                ));
            }
            let mut expected_r = batch_dims.to_vec();
            expected_r.push(r_rows);
            expected_r.push(n);
            if complex {
                expected_r.push(2);
            }
            if r.shape != expected_r.as_slice() {
                return Err(failure(
                    op,
                    format_args!("output R shape {:?} must match {expected_r:?}", r.shape),
                ));
            }
        }

        let batch_count = checked_product(op, batch_dims)?;
        if batch_count == 0 {
            return Ok(());
        }
        if mode == QrMode::R {
            q_out = None;
        }
        if k == 0 {
            if let Some(q) = q_out
                && mode == QrMode::Complete
                && m > 0
            {
                self.launch_batched_identity(q, batch_count, m)?;
            }
            return Ok(());
        }

        let eff_bindings = OutputBindings {
            has_q: q_out.is_some(),
            ..self.bindings
        };
        let plan = plan_workspace(self.op, eff_bindings, &[a.shape], &[a.dtype])?;
        let base = self.bind_scratch(workspace, &plan)?;

        if matches!(a.dtype, DataType::Float16 | DataType::BFloat16) {
            self.runtime.require_nvrtc_half_headers(op)?;
        }
        let entry = format!("linalg_qr_{suffix}");
        let func = self.runtime.nvrtc_function(MODULE_KEY, SOURCE, &entry)?;
        let a_ptr = cuptr(a.data_ptr::<u8>().cast());
        let q_ptr = match q_out {
            Some(q) => cuptr(q.data_ptr_mut::<u8>().cast_const().cast()),
            None => 0,
        };
        let r_ptr = match r_out {
            Some(r) => cuptr(r.data_ptr_mut::<u8>().cast_const().cast()),
            None => 0,
        };
        let a_pool = base + plan.pool_offsets[0] as u64;
        let q_pool = if q_ptr != 0 {
            base + plan.pool_offsets[1] as u64
        } else {
            0
        };
        let tau_pool = base + plan.pool_offsets[2] as u64;
        let m_u64 = m as u64;
        let n_u64 = n as u64;
        let q_cols_u64 = q_cols as u64;
        let r_rows_u64 = r_rows as u64;
        let bc_u64 = batch_count as u64;

        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&func);
        launch
            .arg(&a_ptr)
            .arg(&q_ptr)
            .arg(&r_ptr)
            .arg(&a_pool)
            .arg(&q_pool)
            .arg(&tau_pool)
            .arg(&m_u64)
            .arg(&n_u64)
            .arg(&q_cols_u64)
            .arg(&r_rows_u64)
            .arg(&bc_u64);
        // SAFETY: validated device pointers and exact per-block scratch sub-allocations.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (plan.slots as u32, 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_err(&format!("launch CUDA {op} ({entry})"), e))?;
        Ok(())
    }

    fn exec_svd(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
        full_matrices: bool,
        compute_uv: bool,
    ) -> Result<()> {
        let op = self.op.name();
        let complex = self.op.is_complex();
        let [a] = inputs else {
            return Err(failure(op, "expected 1 input A[..., M, N]"));
        };
        let suffix = dtype_suffix(op, a.dtype, complex)?;
        let (batch_dims, m, n) = split_matrix_shape(op, "A", a.shape, complex)?;
        let k = m.min(n);

        let (mut u_out, s_out, mut vh_out): (
            Option<&mut TensorMut>,
            Option<&mut TensorMut>,
            Option<&mut TensorMut>,
        ) = if !compute_uv && outputs.len() == 1 {
            let s = (!outputs[0].is_absent()).then_some(&mut outputs[0]);
            (None, s, None)
        } else if outputs.len() == 3 {
            let (u_s, rest) = outputs.split_at_mut(1);
            let (s_s, vh_s) = rest.split_at_mut(1);
            (
                (!u_s[0].is_absent()).then_some(&mut u_s[0]),
                (!s_s[0].is_absent()).then_some(&mut s_s[0]),
                (!vh_s[0].is_absent()).then_some(&mut vh_s[0]),
            )
        } else {
            return Err(failure(
                op,
                format_args!(
                    "invalid output slot count {} for compute_uv={compute_uv}",
                    outputs.len()
                ),
            ));
        };

        let u_cols = if full_matrices { m } else { k };
        let vh_rows = if full_matrices { n } else { k };

        if let Some(u) = u_out.as_deref() {
            if u.dtype != a.dtype {
                return Err(failure(
                    op,
                    format_args!(
                        "output U dtype {:?} must match A dtype {:?}",
                        u.dtype, a.dtype
                    ),
                ));
            }
            if !compute_uv {
                if !u.shape.contains(&0) {
                    return Err(failure(
                        op,
                        format_args!(
                            "for compute_uv=0, output U must be empty, got {:?}",
                            u.shape
                        ),
                    ));
                }
            } else {
                let mut expected = batch_dims.to_vec();
                expected.push(m);
                expected.push(u_cols);
                if complex {
                    expected.push(2);
                }
                if u.shape != expected.as_slice() {
                    return Err(failure(
                        op,
                        format_args!("output U shape {:?} must match {expected:?}", u.shape),
                    ));
                }
            }
        }
        if let Some(s) = s_out.as_deref() {
            if s.dtype != a.dtype {
                return Err(failure(
                    op,
                    format_args!(
                        "output S dtype {:?} must match A dtype {:?}",
                        s.dtype, a.dtype
                    ),
                ));
            }
            let mut expected = batch_dims.to_vec();
            expected.push(k);
            if s.shape != expected.as_slice() {
                return Err(failure(
                    op,
                    format_args!("output S shape {:?} must match {expected:?}", s.shape),
                ));
            }
        }
        if let Some(vh) = vh_out.as_deref() {
            if vh.dtype != a.dtype {
                return Err(failure(
                    op,
                    format_args!(
                        "output Vh dtype {:?} must match A dtype {:?}",
                        vh.dtype, a.dtype
                    ),
                ));
            }
            if !compute_uv {
                if !vh.shape.contains(&0) {
                    return Err(failure(
                        op,
                        format_args!(
                            "for compute_uv=0, output Vh must be empty, got {:?}",
                            vh.shape
                        ),
                    ));
                }
            } else {
                let mut expected = batch_dims.to_vec();
                expected.push(vh_rows);
                expected.push(n);
                if complex {
                    expected.push(2);
                }
                if vh.shape != expected.as_slice() {
                    return Err(failure(
                        op,
                        format_args!("output Vh shape {:?} must match {expected:?}", vh.shape),
                    ));
                }
            }
        }

        if !compute_uv {
            u_out = None;
            vh_out = None;
        }
        let batch_count = checked_product(op, batch_dims)?;
        if batch_count == 0 {
            return Ok(());
        }
        if k == 0 {
            if let Some(u) = u_out
                && full_matrices
                && m > 0
            {
                self.launch_batched_identity(u, batch_count, m)?;
            }
            if let Some(vh) = vh_out
                && full_matrices
                && n > 0
            {
                self.launch_batched_identity(vh, batch_count, n)?;
            }
            return Ok(());
        }

        let eff_bindings = OutputBindings {
            has_u: u_out.is_some(),
            has_vh: vh_out.is_some(),
            ..self.bindings
        };
        let plan = plan_workspace(self.op, eff_bindings, &[a.shape], &[a.dtype])?;
        let base = self.bind_scratch(workspace, &plan)?;
        let status_ptr = base + plan.status_offset.unwrap() as u64;
        self.zero_device_bytes(
            status_ptr,
            plan.slots * STATUS_BYTES_PER_BLOCK,
            "zero CUDA linalg_svd status",
        )?;

        if matches!(a.dtype, DataType::Float16 | DataType::BFloat16) {
            self.runtime.require_nvrtc_half_headers(op)?;
        }
        let entry = format!("linalg_svd_{suffix}");
        let func = self.runtime.nvrtc_function(MODULE_KEY, SOURCE, &entry)?;
        let a_ptr = cuptr(a.data_ptr::<u8>().cast());
        let u_ptr = match u_out {
            Some(u) => cuptr(u.data_ptr_mut::<u8>().cast_const().cast()),
            None => 0,
        };
        let s_ptr = match s_out {
            Some(s) => cuptr(s.data_ptr_mut::<u8>().cast_const().cast()),
            None => 0,
        };
        let vh_ptr = match vh_out {
            Some(vh) => cuptr(vh.data_ptr_mut::<u8>().cast_const().cast()),
            None => 0,
        };
        let wide = m < n;
        let need_ut = if wide { vh_ptr != 0 } else { u_ptr != 0 };
        let need_vh = if wide { u_ptr != 0 } else { vh_ptr != 0 };

        let a_pool = base + plan.pool_offsets[0] as u64;
        let ut_pool = if need_ut {
            base + plan.pool_offsets[1] as u64
        } else {
            0
        };
        let vh_pool = if need_vh {
            base + plan.pool_offsets[2] as u64
        } else {
            0
        };
        let vec_pool = base + plan.pool_offsets[3] as u64;
        let order_pool = base + plan.pool_offsets[4] as u64;
        let m_u64 = m as u64;
        let n_u64 = n as u64;
        let bc_u64 = batch_count as u64;
        let full_u32 = u32::from(full_matrices);

        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&func);
        launch
            .arg(&a_ptr)
            .arg(&u_ptr)
            .arg(&s_ptr)
            .arg(&vh_ptr)
            .arg(&status_ptr)
            .arg(&a_pool)
            .arg(&ut_pool)
            .arg(&vh_pool)
            .arg(&vec_pool)
            .arg(&order_pool)
            .arg(&m_u64)
            .arg(&n_u64)
            .arg(&bc_u64)
            .arg(&full_u32);
        // SAFETY: validated device pointers and exact per-block scratch sub-allocations.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (plan.slots as u32, 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_err(&format!("launch CUDA {op} ({entry})"), e))?;
        self.read_status_and_check(status_ptr, plan.slots, k)
    }

    fn exec_eigh(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
        uplo: Triangle,
    ) -> Result<()> {
        let op = self.op.name();
        let complex = self.op.is_complex();
        let [a] = inputs else {
            return Err(failure(op, "expected 1 input A[..., N, N]"));
        };
        if outputs.is_empty() || outputs.len() > 2 || outputs[0].is_absent() {
            return Err(failure(
                op,
                "expected output eigenvalues[..., N] and optional eigenvectors[..., N, N]",
            ));
        }
        let suffix = dtype_suffix(op, a.dtype, complex)?;
        let (batch_dims, m, n) = split_matrix_shape(op, "A", a.shape, complex)?;
        if m != n {
            return Err(failure(
                op,
                format_args!("input A must be square, got {:?}", a.shape),
            ));
        }

        let (w_slice, v_slice) = outputs.split_at_mut(1);
        let w_out = &mut w_slice[0];
        let v_out = v_slice.first_mut().filter(|o| !o.is_absent());

        let mut expected_w = batch_dims.to_vec();
        expected_w.push(n);
        if w_out.dtype != a.dtype || w_out.shape != expected_w.as_slice() {
            return Err(failure(
                op,
                format_args!(
                    "output eigenvalues ({:?}, {:?}) must be {:?} with shape {expected_w:?}",
                    w_out.dtype, w_out.shape, a.dtype
                ),
            ));
        }
        if let Some(v) = v_out.as_deref()
            && (v.dtype != a.dtype || v.shape != a.shape)
        {
            return Err(failure(
                op,
                format_args!(
                    "output eigenvectors ({:?}, {:?}) must match input A ({:?}, {:?})",
                    v.dtype, v.shape, a.dtype, a.shape
                ),
            ));
        }

        let batch_count = checked_product(op, batch_dims)?;
        if batch_count == 0 || n == 0 {
            return Ok(());
        }

        let eff_bindings = OutputBindings {
            has_v: v_out.is_some(),
            ..self.bindings
        };
        let plan = plan_workspace(self.op, eff_bindings, &[a.shape], &[a.dtype])?;
        let base = self.bind_scratch(workspace, &plan)?;
        let status_ptr = base + plan.status_offset.unwrap() as u64;
        self.zero_device_bytes(
            status_ptr,
            plan.slots * STATUS_BYTES_PER_BLOCK,
            "zero CUDA linalg_eigh status",
        )?;

        if matches!(a.dtype, DataType::Float16 | DataType::BFloat16) {
            self.runtime.require_nvrtc_half_headers(op)?;
        }
        let entry = format!("linalg_eigh_{suffix}");
        let func = self.runtime.nvrtc_function(MODULE_KEY, SOURCE, &entry)?;
        let a_ptr = cuptr(a.data_ptr::<u8>().cast());
        let w_ptr = cuptr(w_out.data_ptr_mut::<u8>().cast_const().cast());
        let v_ptr = match v_out {
            Some(v) => cuptr(v.data_ptr_mut::<u8>().cast_const().cast()),
            None => 0,
        };
        let z_pool = if n >= 2 {
            base + plan.pool_offsets[0] as u64
        } else {
            0
        };
        let qt_pool = if n >= 2 && v_ptr != 0 {
            base + plan.pool_offsets[1] as u64
        } else {
            0
        };
        let sub_pool = if n >= 2 {
            base + plan.pool_offsets[2] as u64
        } else {
            0
        };
        let sub_qt_pool = if n >= 2 && v_ptr != 0 {
            base + plan.pool_offsets[3] as u64
        } else {
            0
        };
        let vec_pool = if n >= 2 {
            base + plan.pool_offsets[4] as u64
        } else {
            0
        };
        let int_pool = if n >= 2 {
            base + plan.pool_offsets[5] as u64
        } else {
            0
        };
        let n_u64 = n as u64;
        let bc_u64 = batch_count as u64;
        let upper_u32 = u32::from(uplo == Triangle::Upper);

        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&func);
        launch
            .arg(&a_ptr)
            .arg(&w_ptr)
            .arg(&v_ptr)
            .arg(&status_ptr)
            .arg(&z_pool)
            .arg(&qt_pool)
            .arg(&sub_pool)
            .arg(&sub_qt_pool)
            .arg(&vec_pool)
            .arg(&int_pool)
            .arg(&n_u64)
            .arg(&bc_u64)
            .arg(&upper_u32);
        // SAFETY: validated device pointers and exact per-block scratch sub-allocations.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (plan.slots as u32, 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_err(&format!("launch CUDA {op} ({entry})"), e))?;
        self.read_status_and_check(status_ptr, plan.slots, n)
    }
}

impl Kernel for LinalgKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let shapes: Vec<&[usize]> = inputs.iter().map(|m| m.shape).collect();
        let dtypes: Vec<DataType> = inputs.iter().map(|m| m.dtype).collect();
        let bindings = self.bindings.refine_with_metadata(self.op, outputs);
        plan_workspace(self.op, bindings, &shapes, &dtypes)
            .map(|plan| WorkspacePreparation::Ready(plan.requirement()))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        self.check_device_and_contiguous(inputs, outputs)?;
        let workspace = kernel_execution_context.workspace();
        match self.op {
            LinalgOp::Inv { .. } => self.exec_inv(inputs, outputs, workspace),
            LinalgOp::Cholesky { upper, .. } => {
                self.exec_cholesky(inputs, outputs, workspace, upper)
            }
            LinalgOp::TriangularSolve {
                upper,
                left,
                unitriangular,
                ..
            } => self.exec_triangular_solve(inputs, outputs, workspace, upper, left, unitriangular),
            LinalgOp::LuFactor { pivot, .. } => {
                self.exec_lu_factor(inputs, outputs, workspace, pivot)
            }
            LinalgOp::LuSolve { left, adjoint, .. } => {
                self.exec_lu_solve(inputs, outputs, workspace, left, adjoint)
            }
            LinalgOp::Qr { mode, .. } => self.exec_qr(inputs, outputs, workspace, mode),
            LinalgOp::Svd {
                full_matrices,
                compute_uv,
                ..
            } => self.exec_svd(inputs, outputs, workspace, full_matrices, compute_uv),
            LinalgOp::Eigh { uplo, .. } => self.exec_eigh(inputs, outputs, workspace, uplo),
        }
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        false
    }

    fn capture_support(&self) -> CaptureSupport {
        capture_support_for(self.op, self.bindings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Attribute, NodeId, ValueId, static_shape};

    fn linalg_node(op: &str, inputs: usize, outputs: Vec<Option<ValueId>>) -> Node {
        let ins = (0..inputs).map(|i| Some(ValueId(i as u32))).collect();
        let mut node = Node::new_with_output_slots(NodeId(0), op, ins, outputs);
        node.set_domain(TORCH_ATEN_DOMAIN);
        node
    }

    #[test]
    fn pod_broadcast_descriptors_match_cuda_struct_abi() {
        assert_eq!(size_of::<BatchBroadcast2>(), 16 * 8 * 3 + 8);
        assert_eq!(align_of::<BatchBroadcast2>(), 8);
        assert_eq!(size_of::<BatchBroadcast3>(), 16 * 8 * 4 + 8);
        assert_eq!(align_of::<BatchBroadcast3>(), 8);
    }

    #[test]
    fn unsupported_reason_enforces_opset_1_and_contracts_for_all_8_ops() {
        let valid_cases = [
            (
                linalg_node("linalg_inv", 1, vec![Some(ValueId(10))]),
                vec![static_shape([2, 4, 4])],
                vec![DataType::Float32],
            ),
            (
                linalg_node(
                    "linalg_cholesky_ex",
                    1,
                    vec![Some(ValueId(10)), Some(ValueId(11))],
                ),
                vec![static_shape([3, 3])],
                vec![DataType::Float64],
            ),
            (
                linalg_node("linalg_solve_triangular", 2, vec![Some(ValueId(10))]),
                vec![static_shape([2, 1, 4, 4]), static_shape([1, 3, 4, 5])],
                vec![DataType::Float16, DataType::Float16],
            ),
            (
                linalg_node(
                    "linalg_lu_factor_ex",
                    1,
                    vec![Some(ValueId(10)), Some(ValueId(11)), Some(ValueId(12))],
                ),
                vec![static_shape([5, 3])],
                vec![DataType::BFloat16],
            ),
            (
                linalg_node("linalg_lu_solve", 3, vec![Some(ValueId(10))]),
                vec![
                    static_shape([2, 4, 4]),
                    static_shape([2, 4]),
                    static_shape([2, 4, 6]),
                ],
                vec![DataType::Float32, DataType::Int32, DataType::Float32],
            ),
            (
                linalg_node("linalg_qr", 1, vec![Some(ValueId(10)), Some(ValueId(11))]),
                vec![static_shape([6, 4])],
                vec![DataType::Float32],
            ),
            (
                linalg_node(
                    "linalg_svd",
                    1,
                    vec![Some(ValueId(10)), Some(ValueId(11)), Some(ValueId(12))],
                ),
                vec![static_shape([2, 3, 5])],
                vec![DataType::Float64],
            ),
            (
                linalg_node("linalg_eigh", 1, vec![Some(ValueId(10)), Some(ValueId(11))]),
                vec![static_shape([4, 4])],
                vec![DataType::Float16],
            ),
        ];

        for (node, shapes, dtypes) in &valid_cases {
            assert_eq!(
                unsupported_reason(node, 1, shapes, dtypes),
                None,
                "opset 1 should be accepted for {}",
                node.op_type
            );
            for bad_opset in [0u64, 2, 13] {
                let err = unsupported_reason(node, bad_opset, shapes, dtypes)
                    .expect("non-1 opset must be rejected");
                assert!(
                    err.contains("opset 1") && err.contains(&bad_opset.to_string()),
                    "unexpected opset rejection message: {err}"
                );
            }
        }

        // Wrong domain rejection.
        let mut wrong_domain = linalg_node("linalg_inv", 1, vec![Some(ValueId(10))]);
        wrong_domain.set_domain("com.microsoft");
        assert!(
            unsupported_reason(
                &wrong_domain,
                1,
                &[static_shape([2, 2])],
                &[DataType::Float32],
            )
            .unwrap()
            .contains("pkg.torch.aten")
        );

        // Unsupported dtype rejection.
        let inv = linalg_node("linalg_inv", 1, vec![Some(ValueId(10))]);
        assert!(
            unsupported_reason(&inv, 1, &[static_shape([2, 2])], &[DataType::Int32])
                .unwrap()
                .contains("FLOAT32")
        );

        // Non-square rejection.
        assert!(
            unsupported_reason(&inv, 1, &[static_shape([2, 3])], &[DataType::Float32])
                .unwrap()
                .contains("square")
        );

        // LuSolve non-INT32 pivots rejection.
        let lu_solve = linalg_node("linalg_lu_solve", 3, vec![Some(ValueId(10))]);
        assert!(
            unsupported_reason(
                &lu_solve,
                1,
                &[
                    static_shape([4, 4]),
                    static_shape([4]),
                    static_shape([4, 2]),
                ],
                &[DataType::Float32, DataType::Int64, DataType::Float32],
            )
            .unwrap()
            .contains("INT32")
        );

        // TriangularSolve mismatched dtypes and unbroadcastable batches.
        let tri = linalg_node("linalg_solve_triangular", 2, vec![Some(ValueId(10))]);
        assert!(
            unsupported_reason(
                &tri,
                1,
                &[static_shape([4, 4]), static_shape([4, 2])],
                &[DataType::Float32, DataType::Float64],
            )
            .unwrap()
            .contains("matching")
        );
        assert!(
            unsupported_reason(
                &tri,
                1,
                &[static_shape([3, 4, 4]), static_shape([2, 4, 2])],
                &[DataType::Float32, DataType::Float32],
            )
            .unwrap()
            .contains("broadcast")
        );

        // TriangularSolve left=0 checks trailing B dimension.
        let mut tri_right = linalg_node("linalg_solve_triangular", 2, vec![Some(ValueId(10))]);
        tri_right
            .attributes
            .insert("left".into(), Attribute::Int(0));
        assert!(
            unsupported_reason(
                &tri_right,
                1,
                &[static_shape([4, 4]), static_shape([3, 4])],
                &[DataType::Float32, DataType::Float32],
            )
            .is_none()
        );
        assert!(
            unsupported_reason(
                &tri_right,
                1,
                &[static_shape([4, 4]), static_shape([4, 3])],
                &[DataType::Float32, DataType::Float32],
            )
            .unwrap()
            .contains("order N")
        );
    }

    #[test]
    fn capture_support_reflects_host_error_check_requirements() {
        let chol_no_info = linalg_node("linalg_cholesky_ex", 1, vec![Some(ValueId(10))]);
        let chol_with_info = linalg_node(
            "linalg_cholesky_ex",
            1,
            vec![Some(ValueId(10)), Some(ValueId(11))],
        );
        let op_chol = LinalgOp::from_node(&chol_no_info).unwrap();
        assert!(
            !capture_support_for(op_chol, OutputBindings::from_node(op_chol, &chol_no_info))
                .is_supported()
        );
        assert!(
            capture_support_for(op_chol, OutputBindings::from_node(op_chol, &chol_with_info))
                .is_supported()
        );

        let lu_no_info = linalg_node(
            "linalg_lu_factor_ex",
            1,
            vec![Some(ValueId(10)), Some(ValueId(11))],
        );
        let lu_with_info = linalg_node(
            "linalg_lu_factor_ex",
            1,
            vec![Some(ValueId(10)), Some(ValueId(11)), Some(ValueId(12))],
        );
        let op_lu = LinalgOp::from_node(&lu_no_info).unwrap();
        assert!(
            !capture_support_for(op_lu, OutputBindings::from_node(op_lu, &lu_no_info))
                .is_supported()
        );
        assert!(
            capture_support_for(op_lu, OutputBindings::from_node(op_lu, &lu_with_info))
                .is_supported()
        );

        for (op, node) in [
            (
                LinalgOp::TriangularSolve {
                    upper: false,
                    left: true,
                    unitriangular: false,
                    complex: false,
                },
                linalg_node("linalg_solve_triangular", 2, vec![Some(ValueId(10))]),
            ),
            (
                LinalgOp::Qr {
                    mode: QrMode::Reduced,
                    complex: false,
                },
                linalg_node("linalg_qr", 1, vec![Some(ValueId(10)), Some(ValueId(11))]),
            ),
        ] {
            assert!(capture_support_for(op, OutputBindings::from_node(op, &node)).is_supported());
        }

        for (op, node) in [
            (
                LinalgOp::Inv { complex: false },
                linalg_node("linalg_inv", 1, vec![Some(ValueId(10))]),
            ),
            (
                LinalgOp::LuSolve {
                    left: true,
                    adjoint: false,
                    complex: false,
                },
                linalg_node("linalg_lu_solve", 3, vec![Some(ValueId(10))]),
            ),
            (
                LinalgOp::Svd {
                    full_matrices: false,
                    compute_uv: true,
                    complex: false,
                },
                linalg_node(
                    "linalg_svd",
                    1,
                    vec![Some(ValueId(10)), Some(ValueId(11)), Some(ValueId(12))],
                ),
            ),
            (
                LinalgOp::Eigh {
                    uplo: Triangle::Lower,
                    complex: false,
                },
                linalg_node("linalg_eigh", 1, vec![Some(ValueId(10)), Some(ValueId(11))]),
            ),
        ] {
            assert!(!capture_support_for(op, OutputBindings::from_node(op, &node)).is_supported());
        }
    }

    #[test]
    fn workspace_planning_handles_empty_shapes_block_capping_and_optional_outputs() {
        let empty_bindings = OutputBindings {
            has_info: false,
            has_q: true,
            has_u: true,
            has_vh: true,
            has_v: true,
        };

        // Empty batch and zero-area matrices require zero workspace.
        assert_eq!(
            plan_workspace(
                LinalgOp::Inv { complex: false },
                empty_bindings,
                &[&[0, 4, 4]],
                &[DataType::Float32]
            )
            .unwrap()
            .requirement(),
            WorkspaceRequirement::NONE
        );
        assert_eq!(
            plan_workspace(
                LinalgOp::Inv { complex: false },
                empty_bindings,
                &[&[3, 0, 0]],
                &[DataType::Float64]
            )
            .unwrap()
            .requirement(),
            WorkspaceRequirement::NONE
        );
        assert_eq!(
            plan_workspace(
                LinalgOp::Qr {
                    mode: QrMode::Complete,
                    complex: false,
                },
                empty_bindings,
                &[&[2, 4, 0]],
                &[DataType::Float32],
            )
            .unwrap()
            .requirement(),
            WorkspaceRequirement::NONE
        );
        assert_eq!(
            plan_workspace(
                LinalgOp::Svd {
                    full_matrices: true,
                    compute_uv: true,
                    complex: false,
                },
                empty_bindings,
                &[&[2, 0, 5]],
                &[DataType::Float32],
            )
            .unwrap()
            .requirement(),
            WorkspaceRequirement::NONE
        );
        assert_eq!(
            plan_workspace(
                LinalgOp::TriangularSolve {
                    upper: false,
                    left: true,
                    unitriangular: false,
                    complex: false,
                },
                empty_bindings,
                &[&[2, 4, 4], &[2, 4, 0]],
                &[DataType::Float32, DataType::Float32],
            )
            .unwrap()
            .requirement(),
            WorkspaceRequirement::NONE
        );

        // Batch count > MAX_BLOCKS caps scratch slots at MAX_BLOCKS.
        let p_cap = plan_workspace(
            LinalgOp::Inv { complex: false },
            empty_bindings,
            &[&[MAX_BLOCKS, 4, 4]],
            &[DataType::Float32],
        )
        .unwrap();
        let p_huge = plan_workspace(
            LinalgOp::Inv { complex: false },
            empty_bindings,
            &[&[MAX_BLOCKS * 4, 4, 4]],
            &[DataType::Float32],
        )
        .unwrap();
        assert_eq!(p_cap.slots, MAX_BLOCKS);
        assert_eq!(p_huge.slots, MAX_BLOCKS);
        assert_eq!(p_cap.total_bytes, p_huge.total_bytes);

        // Half dtypes widen to f32 scratch, while f64 uses double-sized scratch.
        let p_f16 = plan_workspace(
            LinalgOp::Qr {
                mode: QrMode::Reduced,
                complex: false,
            },
            empty_bindings,
            &[&[2, 8, 6]],
            &[DataType::Float16],
        )
        .unwrap();
        let p_f32 = plan_workspace(
            LinalgOp::Qr {
                mode: QrMode::Reduced,
                complex: false,
            },
            empty_bindings,
            &[&[2, 8, 6]],
            &[DataType::Float32],
        )
        .unwrap();
        let p_f64 = plan_workspace(
            LinalgOp::Qr {
                mode: QrMode::Reduced,
                complex: false,
            },
            empty_bindings,
            &[&[2, 8, 6]],
            &[DataType::Float64],
        )
        .unwrap();
        assert_eq!(p_f16.total_bytes, p_f32.total_bytes);
        assert!(p_f64.total_bytes > p_f32.total_bytes);

        // Unbound optional outputs shrink scratch.
        let svd_full = plan_workspace(
            LinalgOp::Svd {
                full_matrices: true,
                compute_uv: true,
                complex: false,
            },
            OutputBindings {
                has_u: true,
                has_vh: true,
                ..empty_bindings
            },
            &[&[1, 16, 8]],
            &[DataType::Float32],
        )
        .unwrap();
        let svd_s_only = plan_workspace(
            LinalgOp::Svd {
                full_matrices: true,
                compute_uv: false,
                complex: false,
            },
            OutputBindings {
                has_u: false,
                has_vh: false,
                ..empty_bindings
            },
            &[&[1, 16, 8]],
            &[DataType::Float32],
        )
        .unwrap();
        assert!(svd_s_only.total_bytes < svd_full.total_bytes);

        // All allocated sub-pool offsets are 16-byte aligned.
        let eigh_plan = plan_workspace(
            LinalgOp::Eigh {
                uplo: Triangle::Lower,
                complex: false,
            },
            empty_bindings,
            &[&[3, 5, 5]],
            &[DataType::Float32],
        )
        .unwrap();
        assert_eq!(eigh_plan.status_offset.unwrap() % SCRATCH_ALIGN, 0);
        for off in eigh_plan.pool_offsets {
            assert_eq!(off % SCRATCH_ALIGN, 0);
        }
    }

    #[test]
    fn broadcast_descriptors_coalesce_and_handle_identity_fast_path() {
        let same = build_broadcast2("linalg_solve_triangular", &[2, 3], &[2, 3], &[2, 3]).unwrap();
        assert_eq!(same.rank, 0);

        let bcast = build_broadcast2(
            "linalg_solve_triangular",
            &[2, 3, 1, 4],
            &[2, 3, 5, 1],
            &[2, 3, 5, 4],
        )
        .unwrap();
        // Leading [2, 3] coalesce into one dim of size 6; total rank = 3 ([6, 5, 4]).
        assert_eq!(bcast.rank, 3);
        assert_eq!(&bcast.dims[..3], &[6, 5, 4]);
        assert_eq!(&bcast.a_strides[..3], &[4, 0, 1]);
        assert_eq!(&bcast.b_strides[..3], &[5, 1, 0]);

        let bcast3 =
            build_broadcast3("linalg_lu_solve", &[1, 4], &[3, 1], &[3, 4], &[3, 4]).unwrap();
        assert_eq!(bcast3.rank, 2);
        assert_eq!(&bcast3.dims[..2], &[3, 4]);
        assert_eq!(&bcast3.lu_strides[..2], &[0, 1]);
        assert_eq!(&bcast3.piv_strides[..2], &[1, 0]);
        assert_eq!(&bcast3.b_strides[..2], &[4, 1]);
    }

    #[test]
    fn status_error_formatting_picks_smallest_failing_batch() {
        let slots = [
            [ERR_OK, 0, 0, 0],
            [ERR_SINGULAR, 5, 2, 0],
            [ERR_NON_FINITE, 1, 3, 4],
        ];
        let err = format_status_error(LinalgOp::Inv { complex: false }, &slots, 6).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("matrix 1") && msg.contains("row 3") && msg.contains("column 4"),
            "{msg}"
        );

        let bad_piv = [[ERR_BAD_PIVOT, 0, 2, (-1i32) as u32 as u64]];
        let err = format_status_error(
            LinalgOp::LuSolve {
                left: true,
                adjoint: false,
                complex: false,
            },
            &bad_piv,
            4,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("pivots[2]=-1") && msg.contains("1..=4"),
            "{msg}"
        );

        let not_spd = [[ERR_NOT_SPD, 2, 3, 0]];
        let err = format_status_error(
            LinalgOp::Cholesky {
                upper: false,
                complex: false,
            },
            &not_spd,
            4,
        )
        .unwrap_err();
        assert!(err.to_string().contains("leading minor 3"));

        let no_conv = [[ERR_NO_CONVERGE, 0, 1, 4]];
        let err = format_status_error(
            LinalgOp::Svd {
                full_matrices: false,
                compute_uv: true,
                complex: false,
            },
            &no_conv,
            5,
        )
        .unwrap_err();
        assert!(err.to_string().contains("[1..=4]") && err.to_string().contains("300 iterations"));
    }

    #[test]
    fn nvrtc_source_declares_all_entry_points_and_avoids_host_cpp_headers() {
        // NVRTC builds without standard C++ host headers.
        for forbidden in [
            "#include <cmath>",
            "#include <cstdint>",
            "#include <vector>",
            "#include <algorithm>",
        ] {
            assert!(
                !SOURCE.contains(forbidden),
                "linalg_ops.cu must not include non-NVRTC header {forbidden}"
            );
        }
        assert!(SOURCE.contains("#define NXRT_HAS_HALF_HEADERS"));
        assert!(SOURCE.contains("struct BatchBroadcast2"));
        assert!(SOURCE.contains("struct BatchBroadcast3"));
        assert!(SOURCE.contains("DEFINE_LINALG_KERNELS(float, float, f32)"));
        assert!(SOURCE.contains("DEFINE_LINALG_KERNELS(double, double, f64)"));
        assert!(SOURCE.contains("DEFINE_LINALG_KERNELS(__half, float, f16)"));
        assert!(SOURCE.contains("DEFINE_LINALG_KERNELS(__nv_bfloat16, float, bf16)"));
        assert!(SOURCE.contains("DEFINE_COMPLEX_LINALG_KERNELS(float, c32)"));
        assert!(SOURCE.contains("DEFINE_COMPLEX_LINALG_KERNELS(double, c64)"));
        assert!(SOURCE.contains("c_div("));
        assert!(SOURCE.contains("c_householder_vec_block"));
        assert!(SOURCE.contains("__fsub_rn(acc, __fmul_rn(a, b))"));
        assert!(SOURCE.contains("__dsub_rn(acc, __dmul_rn(a, b))"));
        assert!(SOURCE.contains("apply_householder_vec_scaled"));
        assert!(SOURCE.contains("svd_demmel_kahan_split"));
        assert!(SOURCE.contains("quiet_nan()"));
        assert!(SOURCE.contains("if (factor != S(0))"));
        for kernel in [
            "batched_identity_",
            "linalg_inv_",
            "linalg_cholesky_",
            "linalg_solve_triangular_",
            "linalg_lu_factor_",
            "linalg_lu_solve_",
            "linalg_qr_",
            "linalg_svd_",
            "linalg_eigh_",
        ] {
            assert!(
                SOURCE.contains(kernel),
                "linalg_ops.cu missing kernel entry prefix {kernel}"
            );
        }
    }

    #[test]
    fn origin_alignment_validation_rejects_misaligned_f64_and_allows_empty() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};

        let dev = DeviceId::cuda(0);
        let mut backing = [0u64; 16];
        let base_in = DevicePtr(backing.as_ptr().cast());
        let mut out_backing = [0u64; 16];
        let base_out = DevicePtrMut(out_backing.as_mut_ptr().cast());
        let shape = [2usize, 2];
        let strides = [2i64, 1];

        // Aligned f64 input and output succeed.
        let in_ok = TensorView::new(base_in, DataType::Float64, &shape, &strides, dev);
        let out_ok = TensorMut::new(base_out, DataType::Float64, &shape, &strides, dev);
        assert!(validate_device_tensors("linalg_inv", dev, &[in_ok], &[out_ok]).is_ok());

        // Misaligned f64 input base pointer (passes TensorView::validate with byte_offset=0,
        // caught by element-origin alignment check before typed CUDA kernel dereference).
        let misaligned_in = DevicePtr(backing.as_ptr().cast::<u8>().wrapping_add(4).cast());
        let in_bad = TensorView::new(misaligned_in, DataType::Float64, &shape, &strides, dev);
        let out_ok = TensorMut::new(base_out, DataType::Float64, &shape, &strides, dev);
        let err = validate_device_tensors("linalg_inv", dev, &[in_bad], &[out_ok]).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("input 0") && msg.contains("Float64") && msg.contains("8-byte aligned"),
            "{msg}"
        );

        // Misaligned f64 output base pointer fails with actionable alignment message.
        let in_ok = TensorView::new(base_in, DataType::Float64, &shape, &strides, dev);
        let misaligned_out =
            DevicePtrMut(out_backing.as_mut_ptr().cast::<u8>().wrapping_add(4).cast());
        let out_bad = TensorMut::new(misaligned_out, DataType::Float64, &shape, &strides, dev);
        let err = validate_device_tensors("linalg_inv", dev, &[in_ok], &[out_bad]).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("output 0") && msg.contains("Float64") && msg.contains("8-byte aligned"),
            "{msg}"
        );

        // Empty tensor with unaligned base pointer is allowed (no device dereference occurs).
        let empty_shape = [0usize, 2];
        let empty_strides = [2i64, 1];
        let in_empty = TensorView::new(
            misaligned_in,
            DataType::Float64,
            &empty_shape,
            &empty_strides,
            dev,
        );
        let out_empty = TensorMut::new(
            misaligned_out,
            DataType::Float64,
            &empty_shape,
            &empty_strides,
            dev,
        );
        assert!(validate_device_tensors("linalg_inv", dev, &[in_empty], &[out_empty]).is_ok());

        // Touch backing arrays so they remain live through pointer checks.
        backing[0] = 1;
        out_backing[0] = 2;
        assert_eq!(backing[0] + out_backing[0], 3);
    }

    #[test]
    fn lu_factor_rejects_pivot_overflow_above_i32_max() {
        let too_big = (i32::MAX as usize) + 1;
        let bindings = OutputBindings {
            has_info: false,
            has_q: false,
            has_u: false,
            has_vh: false,
            has_v: false,
        };

        // Pivoted LU rejects M > i32::MAX in both unsupported_reason and plan_workspace.
        let piv_node = linalg_node(
            "linalg_lu_factor_ex",
            1,
            vec![Some(ValueId(10)), Some(ValueId(11))],
        );
        let reason = unsupported_reason(
            &piv_node,
            1,
            &[static_shape([too_big, 2])],
            &[DataType::Float32],
        )
        .expect("pivoted LU with M > i32::MAX must be rejected");
        assert!(reason.contains("i32::MAX"), "{reason}");

        let err = plan_workspace(
            LinalgOp::LuFactor {
                pivot: true,
                complex: false,
            },
            bindings,
            &[&[too_big, 2]],
            &[DataType::Float32],
        )
        .unwrap_err();
        assert!(err.to_string().contains("i32::MAX"), "{err}");

        // Empty batch [0, too_big, 2] or zero-column [too_big, 0] has zero pivots and is allowed.
        assert_eq!(
            unsupported_reason(
                &piv_node,
                1,
                &[static_shape([0, too_big, 2])],
                &[DataType::Float32],
            ),
            None
        );
        assert_eq!(
            plan_workspace(
                LinalgOp::LuFactor {
                    pivot: true,
                    complex: false,
                },
                bindings,
                &[&[0, too_big, 2]],
                &[DataType::Float32],
            )
            .unwrap()
            .requirement(),
            WorkspaceRequirement::NONE
        );

        // Unpivoted LU allows M > i32::MAX when min(M, N) <= i32::MAX, but rejects min(M, N) > i32::MAX.
        let mut nopiv_node = linalg_node(
            "linalg_lu_factor_ex",
            1,
            vec![Some(ValueId(10)), Some(ValueId(11))],
        );
        nopiv_node
            .attributes
            .insert("pivot".into(), Attribute::Int(0));
        assert_eq!(
            unsupported_reason(
                &nopiv_node,
                1,
                &[static_shape([too_big, 2])],
                &[DataType::Float32],
            ),
            None
        );
        let reason = unsupported_reason(
            &nopiv_node,
            1,
            &[static_shape([too_big, too_big])],
            &[DataType::Float32],
        )
        .expect("unpivoted LU with min(M, N) > i32::MAX must be rejected");
        assert!(reason.contains("i32::MAX"), "{reason}");

        let err = plan_workspace(
            LinalgOp::LuFactor {
                pivot: false,
                complex: false,
            },
            bindings,
            &[&[too_big, too_big]],
            &[DataType::Float32],
        )
        .unwrap_err();
        assert!(err.to_string().contains("i32::MAX"), "{err}");
    }

    #[test]
    fn complex_linalg_contracts_and_workspace_sizing() {
        let mut inv_c = linalg_node("linalg_inv", 1, vec![Some(ValueId(10))]);
        inv_c.attributes.insert("complex".into(), Attribute::Int(1));

        // Accepts Float32 and Float64 with trailing lane 2; rejects Float16, lane != 2, rank < 3.
        assert_eq!(
            unsupported_reason(
                &inv_c,
                1,
                &[static_shape([2, 4, 4, 2])],
                &[DataType::Float32]
            ),
            None
        );
        assert_eq!(
            unsupported_reason(&inv_c, 1, &[static_shape([4, 4, 2])], &[DataType::Float64]),
            None
        );
        assert!(
            unsupported_reason(&inv_c, 1, &[static_shape([4, 4, 2])], &[DataType::Float16])
                .is_some()
        );
        assert!(
            unsupported_reason(&inv_c, 1, &[static_shape([4, 4, 3])], &[DataType::Float32])
                .is_some()
        );
        assert!(
            unsupported_reason(&inv_c, 1, &[static_shape([4, 4])], &[DataType::Float32]).is_some()
        );

        // Complex workspace uses 2x element bytes (8 for c32, 16 for c64) with 16-byte alignment.
        let bindings = OutputBindings {
            has_info: false,
            has_q: true,
            has_u: true,
            has_vh: true,
            has_v: true,
        };
        let p_real = plan_workspace(
            LinalgOp::Eigh {
                uplo: Triangle::Lower,
                complex: false,
            },
            bindings,
            &[&[2, 8, 8]],
            &[DataType::Float64],
        )
        .unwrap();
        let p_cplx = plan_workspace(
            LinalgOp::Eigh {
                uplo: Triangle::Lower,
                complex: true,
            },
            bindings,
            &[&[2, 8, 8, 2]],
            &[DataType::Float64],
        )
        .unwrap();
        assert!(p_cplx.total_bytes > p_real.total_bytes);
        for off in p_cplx.pool_offsets {
            assert_eq!(off % SCRATCH_ALIGN, 0);
        }

        // Complex empty shape [2, 0, 0, 2] requires zero workspace.
        assert_eq!(
            plan_workspace(
                LinalgOp::Inv { complex: true },
                bindings,
                &[&[2, 0, 0, 2]],
                &[DataType::Float32],
            )
            .unwrap()
            .requirement(),
            WorkspaceRequirement::NONE
        );

        // Complex LuSolve checks square LU[..., N, N, 2], pivots[..., N], B[..., N, K, 2].
        let mut lus_c = linalg_node("linalg_lu_solve", 3, vec![Some(ValueId(10))]);
        lus_c.attributes.insert("complex".into(), Attribute::Int(1));
        assert_eq!(
            unsupported_reason(
                &lus_c,
                1,
                &[
                    static_shape([2, 4, 4, 2]),
                    static_shape([2, 4]),
                    static_shape([2, 4, 3, 2]),
                ],
                &[DataType::Float32, DataType::Int32, DataType::Float32],
            ),
            None
        );
        assert!(
            unsupported_reason(
                &lus_c,
                1,
                &[
                    static_shape([2, 4, 4, 2]),
                    static_shape([2, 5]),
                    static_shape([2, 4, 3, 2]),
                ],
                &[DataType::Float32, DataType::Int32, DataType::Float32],
            )
            .is_some()
        );
    }
}
