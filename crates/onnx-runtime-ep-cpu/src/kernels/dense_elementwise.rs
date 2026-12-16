//! Shared dense-elementwise SIMD infrastructure for per-element unary ops.
//!
//! ## Design
//!
//! A per-element operation (Relu, Clip, …) does not depend on logical
//! axis order — only on visiting every element exactly once. The traditional
//! "contiguity guard" (`is_contiguous()`) unnecessarily rejects dense-but-permuted
//! tensors (e.g. NHWC layout in an NCHW model). This module dispatches forward
//! **dense** storage (all elements packed without holes) with matching traversal
//! and aligned Host origins, regardless of logical axis order. Dense reversed
//! views still require strided conversion from their logical origin.
//!
//! Dispatch paths:
//! 1. **Dense SIMD** — input & output are both dense with matching strides.
//!    Processes the entire backing buffer with NEON (aarch64) or AVX2 (x86_64)
//!    32-lane/16-lane unrolled loops, writing directly into `&mut [MaybeUninit<T>]`
//!    without forming `&mut [T]` over uninitialized `HostAllocator` buffers, and
//!    fans out via `task_runtime::chunk_runs_mut` for large tensors (`>= 64 Ki`
//!    elements).
//! 2. **Exact in-place** — a single mutable slice uses bounded L1 stack staging
//!    and parallels large tensors across disjoint worker slices.
//! 3. **Snapshot/strided** — gaps, reversed axes, unaligned origins or shifted
//!    half overlap use the caller's generic path. Non-dense gaps are counted.
//! 4. **Scalar fallback** — last resort (covered by caller's widen path).
//!
//! ## Dtype coverage
//!
//! - **f32**: NEON `vmaxq_f32`/`vminq_f32` on aarch64, AVX2 `_mm256_max_ps`/
//!   `_mm256_min_ps` (with constant as first operand for exact NaN propagation
//!   and signed-zero parity) on x86_64, scalar elsewhere.
//! - **f16**: L1-staged `dtype::widen_f16_slice_into` (NEON `vcvt_f32_f16` /
//!   x86 F16C+AVX2 / scalar) → f32 SIMD → `dtype::narrow_f16_slice_into_ptr`.
//! - **bf16**: L1-staged `dtype::widen_bf16_slice_quieting_into` (NEON / AVX2 /
//!   scalar) → f32 SIMD → `dtype::narrow_bf16_slice_into_ptr`.
//!
//! ## NaN semantics
//!
//! NaN **propagates** on all paths. On NEON: `vmaxq_f32` / `vminq_f32` lower
//! to `FMAX` / `FMIN` (propagating). On AVX2: putting the bound first in
//! `_mm256_max_ps(bound, x)` / `_mm256_min_ps(bound, x)` returns `x` whenever
//! either operand is NaN, matching scalar `PartialOrd` bit-for-bit.
//!
//! ## Signed zero
//!
//! NEON `FMAX(+0, -0)` returns `+0`; AVX2 and scalar comparisons preserve `-0`.
//! This is an accepted divergence (matches ONNX spec and ORT/MLAS behaviour).

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, Ordering};

use onnx_runtime_ep_api::{Result, TensorMut, TensorView};
use onnx_runtime_ir::DataType;

use crate::strided::numel;

/// Minimum element count before fanning out across `task_runtime::chunk_runs_mut`.
#[cfg(not(miri))]
const MIN_PARALLEL_DENSE_ELEMS: usize = 64 * 1024;

/// Minimum chunk size in elements per parallel worker task.
#[cfg(not(miri))]
const DENSE_PARALLEL_CHUNK_ELEMS: usize = 16 * 1024;

// ─── Dispatch counters ──────────────────────────────────────────────────────

/// Counter: dense SIMD path fired for f32.
#[doc(hidden)]
pub static DENSE_ELEM_F32_HITS: AtomicU64 = AtomicU64::new(0);

/// Counter: dense SIMD path fired for f16 (via widen/narrow NEON).
#[doc(hidden)]
pub static DENSE_ELEM_F16_HITS: AtomicU64 = AtomicU64::new(0);

/// Counter: dense SIMD path fired for bf16 (via widen/narrow scalar).
#[doc(hidden)]
pub static DENSE_ELEM_BF16_HITS: AtomicU64 = AtomicU64::new(0);

/// Counter: non-dense input fell through to caller's generic path.
#[doc(hidden)]
pub static DENSE_ELEM_NON_DENSE_FALLBACK_HITS: AtomicU64 = AtomicU64::new(0);

// ─── Op trait ───────────────────────────────────────────────────────────────

/// Trusted direct-to-`MaybeUninit<f32>` dispatch tags for built-in ops.
///
/// Keeping uninitialized output writes behind this closed enum guarantees that
/// no safe external [`ElementwiseOp`] implementation can leave output slots
/// uninitialized.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub enum DirectUninitOp {
    Relu,
    Clip { minimum: f32, maximum: f32 },
}

/// A per-element unary operation that can be applied via SIMD bulk or scalar.
pub trait ElementwiseOp {
    /// Apply to a contiguous f32 buffer: `dst[i] = op(src[i])`.
    fn apply_f32_bulk(&self, src: &[f32], dst: &mut [f32]);

    /// Scalar f32 application for tail/fallback.
    fn apply_f32_scalar(&self, x: f32) -> f32;

    /// Optional closed-set fast path allowing direct uninitialized writes and
    /// parallel dispatch without requiring `ElementwiseOp: Sync`.
    #[doc(hidden)]
    fn direct_uninit_op(&self) -> Option<DirectUninitOp> {
        None
    }
}

// ─── Dispatch ───────────────────────────────────────────────────────────────

/// Attempt the dense elementwise fast path. Returns `Ok(true)` if handled.
///
/// Accepts when:
/// - Input and output have the same shape.
/// - Input and output strides match (same memory traversal visits
///   corresponding elements).
/// - Both are **dense** (backing memory has no holes).
/// - Dtype is f32, f16, or bf16.
/// - Nonempty, Host-accessible, representable spans with aligned origins.
/// - Nontrivial axes have forward strides; reversed layouts use strided conversion.
/// - Half/bfloat storage is disjoint or exactly identical; shifted overlap
///   uses the caller's snapshot. F32 overlap retains its existing snapshot.
pub fn try_dense_elementwise(
    op: &dyn ElementwiseOp,
    input: &TensorView,
    output: &mut TensorMut,
) -> Result<bool> {
    // Shape must match.
    if input.shape != output.shape {
        return Ok(false);
    }

    // Strides must match on every non-unit axis (same memory traversal order;
    // size-1 axes always index 0, so zero-copy Slice views stay dense).
    if !crate::strided::strides_match_nonunit(input.shape, input.strides, output.strides) {
        return Ok(false);
    }

    // Both must be dense (elements packed without holes).
    if !onnx_runtime_ir::is_dense(input.shape, input.strides) {
        DENSE_ELEM_NON_DENSE_FALLBACK_HITS.fetch_add(1, Ordering::Relaxed);
        return Ok(false);
    }

    // Dtype dispatch.
    match (input.dtype, output.dtype) {
        (DataType::Float32, DataType::Float32) => {
            let Some(aliasing) = dense_storage::<f32>(input, output)? else {
                return Ok(false);
            };
            dispatch_dense_f32(op, input, output, aliasing)?;
            DENSE_ELEM_F32_HITS.fetch_add(1, Ordering::Relaxed);
            Ok(true)
        }
        (DataType::Float16, DataType::Float16) => {
            match dense_storage::<half::f16>(input, output)? {
                Some(DenseAliasing::Disjoint) => dispatch_dense_f16(op, input, output)?,
                Some(DenseAliasing::SameOrigin) => {
                    // SAFETY: the layout guard proves nonempty aligned Host
                    // storage and exact aliasing. Borrow only the output.
                    let values = unsafe {
                        std::slice::from_raw_parts_mut(output.data_ptr_mut::<u16>(), output.numel())
                    };
                    f16_in_place(op, values);
                }
                Some(DenseAliasing::Shifted) | None => return Ok(false),
            }
            DENSE_ELEM_F16_HITS.fetch_add(1, Ordering::Relaxed);
            Ok(true)
        }
        (DataType::BFloat16, DataType::BFloat16) => {
            match dense_storage::<half::bf16>(input, output)? {
                Some(DenseAliasing::Disjoint) => dispatch_dense_bf16(op, input, output)?,
                Some(DenseAliasing::SameOrigin) => {
                    // SAFETY: the layout guard proves nonempty aligned Host
                    // storage and exact aliasing. Borrow only the output.
                    let values = unsafe {
                        std::slice::from_raw_parts_mut(output.data_ptr_mut::<u16>(), output.numel())
                    };
                    bf16_in_place(op, values);
                }
                Some(DenseAliasing::Shifted) | None => return Ok(false),
            }
            DENSE_ELEM_BF16_HITS.fetch_add(1, Ordering::Relaxed);
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Raw dense slices require their physical span to start at an aligned origin.
/// A dense reversed view has no holes but its origin is at the far end; ordinary
/// strided conversion must handle it. Aliasing selects an operation-specific
/// borrow: disjoint slices, one exact in-place slice, or a complete snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DenseAliasing {
    Disjoint,
    SameOrigin,
    Shifted,
}

// Callers establish equal shapes and either matching dense strides or
// row-major contiguity for both views before using this shared slice guard.
pub(super) fn dense_storage<T: crate::dtype::NumericElem>(
    input: &TensorView,
    output: &TensorMut,
) -> Result<Option<DenseAliasing>> {
    let source =
        crate::strided::validate_host_storage::<T>("CPU dense elementwise", "input", input)?;
    let target = TensorView::new(
        onnx_runtime_ep_api::DevicePtr(output.data.0.cast_const()),
        output.dtype,
        output.shape,
        output.strides,
        output.device,
    )
    .with_byte_offset(output.byte_offset);
    let destination =
        crate::strided::validate_host_storage::<T>("CPU dense elementwise", "output", &target)?;
    if source.elements() == 0
        || input
            .shape
            .iter()
            .zip(input.strides)
            .any(|(&dim, &stride)| dim > 1 && stride < 0)
        || !input.data_ptr::<T>().is_aligned()
        || !target.data_ptr::<T>().is_aligned()
    {
        return Ok(None);
    }
    Ok(Some(if !source.overlaps(destination) {
        DenseAliasing::Disjoint
    } else if input.data_ptr::<T>() == target.data_ptr::<T>() {
        DenseAliasing::SameOrigin
    } else {
        DenseAliasing::Shifted
    }))
}

// ─── Parallel dispatch guard ────────────────────────────────────────────────

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
fn caller_has_standard_fp_mode() -> bool {
    let fpcr: u64;
    // SAFETY: `mrs fpcr` is an unprivileged EL0 register read on AArch64.
    unsafe {
        std::arch::asm!("mrs {}, fpcr", out(reg) fpcr, options(nomem, nostack, preserves_flags));
    }
    // RMode[23:22], FZ[24], DN[25], AHP[26], FZ16[19], AH[1], FIZ[0] must all be 0.
    (fpcr & ((3 << 22) | (1 << 24) | (1 << 25) | (1 << 26) | (1 << 19) | (1 << 1) | 1)) == 0
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn caller_has_standard_fp_mode() -> bool {
    let mut mxcsr = 0u32;
    // SAFETY: `stmxcsr` stores the calling thread's 32-bit MXCSR to a valid
    // aligned stack slot (SSE2 is baseline on x86_64).
    unsafe {
        std::arch::asm!(
            "stmxcsr [{}]",
            in(reg) &mut mxcsr,
            options(nostack, preserves_flags),
        );
    }
    // DAZ[6], RC[14:13] (RNE == 0), and FTZ[15] must all be 0.
    (mxcsr & ((1 << 6) | (3 << 13) | (1 << 15))) == 0
}

#[cfg(all(not(target_arch = "aarch64"), not(target_arch = "x86_64"), not(miri)))]
#[inline]
fn caller_has_standard_fp_mode() -> bool {
    true
}

#[cfg(not(miri))]
#[inline]
fn should_parallelize(len: usize) -> bool {
    len >= MIN_PARALLEL_DENSE_ELEMS
        && caller_has_standard_fp_mode()
        && !crate::task_runtime::in_task()
        && !crate::kernels::decoded_projection::in_explicit_rayon_pool()
}

impl DirectUninitOp {
    #[inline]
    fn apply_uninit(self, src: &[f32], dst: &mut [MaybeUninit<f32>]) {
        match self {
            Self::Relu => relu_f32_simd_uninit(src, dst),
            Self::Clip { minimum, maximum } => clip_f32_simd_uninit(src, dst, minimum, maximum),
        }
    }

    #[cfg(not(miri))]
    #[inline]
    fn apply_bulk(self, src: &[f32], dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len());
        // SAFETY: `MaybeUninit<f32>` is `#[repr(transparent)]` over `f32`, and
        // `apply_uninit` writes an initialized `f32` into every slot.
        let dst_uninit = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<f32>>(), dst.len())
        };
        self.apply_uninit(src, dst_uninit);
    }
}

// ─── f32 dispatch ───────────────────────────────────────────────────────────

fn apply_f32_to_uninit_serial(op: &dyn ElementwiseOp, src: &[f32], dst: &mut [MaybeUninit<f32>]) {
    assert_eq!(src.len(), dst.len());
    if let Some(direct) = op.direct_uninit_op() {
        direct.apply_uninit(src, dst);
        return;
    }
    let mut stage = [0.0f32; HALF_STAGE_CHUNK];
    for (src_chunk, dst_chunk) in src
        .chunks(HALF_STAGE_CHUNK)
        .zip(dst.chunks_mut(HALF_STAGE_CHUNK))
    {
        let n = src_chunk.len();
        op.apply_f32_bulk(src_chunk, &mut stage[..n]);
        // SAFETY: `dst_chunk` covers `n` aligned writable slots disjoint from `stage`.
        unsafe {
            std::ptr::copy_nonoverlapping(stage.as_ptr(), dst_chunk.as_mut_ptr().cast::<f32>(), n);
        }
    }
}

fn run_dense_f32_disjoint(op: &dyn ElementwiseOp, src: &[f32], dst: &mut [MaybeUninit<f32>]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(not(miri))]
    if let Some(direct) = op.direct_uninit_op()
        && should_parallelize(src.len())
    {
        // Split strictly on `HALF_STAGE_CHUNK` boundaries so no interior chunk
        // introduces a scalar tail that could differ from serial SIMD lanes.
        let aligned = (src.len() / HALF_STAGE_CHUNK) * HALF_STAGE_CHUNK;
        let (dst_aligned, dst_tail) = dst.split_at_mut(aligned);
        let min_blocks = DENSE_PARALLEL_CHUNK_ELEMS / HALF_STAGE_CHUNK;
        crate::task_runtime::chunk_runs_mut(
            dst_aligned,
            HALF_STAGE_CHUNK,
            min_blocks,
            |first_block, dst_run| {
                let first_elem = first_block * HALF_STAGE_CHUNK;
                direct.apply_uninit(&src[first_elem..first_elem + dst_run.len()], dst_run);
            },
        );
        if !dst_tail.is_empty() {
            direct.apply_uninit(&src[aligned..], dst_tail);
        }
        return;
    }
    apply_f32_to_uninit_serial(op, src, dst);
}

fn run_dense_f32_in_place_serial(op: &dyn ElementwiseOp, values: &mut [f32]) {
    let mut src_stage = [0.0f32; HALF_STAGE_CHUNK];
    for chunk in values.chunks_mut(HALF_STAGE_CHUNK) {
        let n = chunk.len();
        src_stage[..n].copy_from_slice(chunk);
        op.apply_f32_bulk(&src_stage[..n], chunk);
    }
}

#[cfg(not(miri))]
fn run_direct_f32_in_place_serial(direct: DirectUninitOp, values: &mut [f32]) {
    let mut src_stage = [0.0f32; HALF_STAGE_CHUNK];
    for chunk in values.chunks_mut(HALF_STAGE_CHUNK) {
        let n = chunk.len();
        src_stage[..n].copy_from_slice(chunk);
        direct.apply_bulk(&src_stage[..n], chunk);
    }
}

fn dispatch_dense_f32(
    op: &dyn ElementwiseOp,
    input: &TensorView,
    output: &mut TensorMut,
    aliasing: DenseAliasing,
) -> Result<()> {
    let len = numel(input.shape);

    match aliasing {
        DenseAliasing::Disjoint => {
            // SAFETY: `dense_storage::<f32>` proved aligned, disjoint, nonempty
            // Host storage of `len` elements. Writing directly into
            // `&mut [MaybeUninit<f32>]` avoids both `&mut [f32]` over uninit
            // outputs and an intermediate stack copy.
            let src = unsafe { std::slice::from_raw_parts(input.data_ptr::<f32>(), len) };
            let dst = unsafe {
                std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<f32>>(), len)
            };
            run_dense_f32_disjoint(op, src, dst);
        }
        DenseAliasing::SameOrigin => {
            // SAFETY: exact-start in-place storage of `len` initialized `f32`s.
            // Access exclusively through `output` so Stacked Borrows sees one
            // provenance.
            let values =
                unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<f32>(), len) };
            #[cfg(not(miri))]
            if let Some(direct) = op.direct_uninit_op()
                && should_parallelize(len)
            {
                let aligned = (len / HALF_STAGE_CHUNK) * HALF_STAGE_CHUNK;
                let (vals_aligned, vals_tail) = values.split_at_mut(aligned);
                let min_blocks = DENSE_PARALLEL_CHUNK_ELEMS / HALF_STAGE_CHUNK;
                crate::task_runtime::chunk_runs_mut(
                    vals_aligned,
                    HALF_STAGE_CHUNK,
                    min_blocks,
                    |_first_block, chunk| run_direct_f32_in_place_serial(direct, chunk),
                );
                if !vals_tail.is_empty() {
                    run_direct_f32_in_place_serial(direct, vals_tail);
                }
                return Ok(());
            }
            run_dense_f32_in_place_serial(op, values);
        }
        DenseAliasing::Shifted => {
            // Shifted overlap: snapshot the entire source before any store.
            let src = unsafe { std::slice::from_raw_parts(input.data_ptr::<f32>(), len) }.to_vec();
            let dst = unsafe {
                std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<f32>>(), len)
            };
            run_dense_f32_disjoint(op, &src, dst);
        }
    }
    Ok(())
}

// ─── Unified 16-bit (f16 / bf16) staged dispatch ────────────────────────────

/// Number of elements converted per staging pass.
///
/// Two `f32` staging buffers of this length are stack-allocated per call
/// (8 KiB of buffer payload at 1024), independent of tensor size.
const HALF_STAGE_CHUNK: usize = 1024;

/// Staged disjoint 16-bit kernel: L1-resident widen -> f32 SIMD -> raw narrow.
fn staged_half_disjoint_serial(
    op: &dyn ElementwiseOp,
    src: &[u16],
    dst: &mut [MaybeUninit<u16>],
    widen: fn(&[u16], &mut [f32]),
    narrow_ptr: unsafe fn(&[f32], *mut u16),
) {
    assert_eq!(src.len(), dst.len());
    let mut widened = [0.0f32; HALF_STAGE_CHUNK];
    let mut applied = [0.0f32; HALF_STAGE_CHUNK];
    for (src_chunk, dst_chunk) in src
        .chunks(HALF_STAGE_CHUNK)
        .zip(dst.chunks_mut(HALF_STAGE_CHUNK))
    {
        let n = src_chunk.len();
        widen(src_chunk, &mut widened[..n]);
        op.apply_f32_bulk(&widened[..n], &mut applied[..n]);
        // SAFETY: `dst_chunk` covers `n` aligned writable `u16` slots disjoint from `applied`.
        unsafe { narrow_ptr(&applied[..n], dst_chunk.as_mut_ptr().cast::<u16>()) };
    }
}

#[cfg(not(miri))]
fn staged_half_direct_disjoint_serial(
    direct: DirectUninitOp,
    src: &[u16],
    dst: &mut [MaybeUninit<u16>],
    widen: fn(&[u16], &mut [f32]),
    narrow_ptr: unsafe fn(&[f32], *mut u16),
) {
    assert_eq!(src.len(), dst.len());
    let mut widened = [0.0f32; HALF_STAGE_CHUNK];
    let mut applied = [0.0f32; HALF_STAGE_CHUNK];
    for (src_chunk, dst_chunk) in src
        .chunks(HALF_STAGE_CHUNK)
        .zip(dst.chunks_mut(HALF_STAGE_CHUNK))
    {
        let n = src_chunk.len();
        widen(src_chunk, &mut widened[..n]);
        direct.apply_bulk(&widened[..n], &mut applied[..n]);
        // SAFETY: `dst_chunk` covers `n` aligned writable `u16` slots disjoint from `applied`.
        unsafe { narrow_ptr(&applied[..n], dst_chunk.as_mut_ptr().cast::<u16>()) };
    }
}

fn staged_half_disjoint(
    op: &dyn ElementwiseOp,
    src: &[u16],
    dst: &mut [MaybeUninit<u16>],
    widen: fn(&[u16], &mut [f32]),
    narrow_ptr: unsafe fn(&[f32], *mut u16),
) {
    assert_eq!(src.len(), dst.len());
    #[cfg(not(miri))]
    if let Some(direct) = op.direct_uninit_op()
        && should_parallelize(src.len())
    {
        let aligned = (src.len() / HALF_STAGE_CHUNK) * HALF_STAGE_CHUNK;
        let (dst_aligned, dst_tail) = dst.split_at_mut(aligned);
        let min_blocks = DENSE_PARALLEL_CHUNK_ELEMS / HALF_STAGE_CHUNK;
        crate::task_runtime::chunk_runs_mut(
            dst_aligned,
            HALF_STAGE_CHUNK,
            min_blocks,
            |first_block, dst_run| {
                let first_elem = first_block * HALF_STAGE_CHUNK;
                staged_half_direct_disjoint_serial(
                    direct,
                    &src[first_elem..first_elem + dst_run.len()],
                    dst_run,
                    widen,
                    narrow_ptr,
                );
            },
        );
        if !dst_tail.is_empty() {
            staged_half_direct_disjoint_serial(
                direct,
                &src[aligned..],
                dst_tail,
                widen,
                narrow_ptr,
            );
        }
        return;
    }
    staged_half_disjoint_serial(op, src, dst, widen, narrow_ptr);
}

/// Widen a complete chunk before any store to its single mutable slice.
fn staged_half_in_place_serial(
    op: &dyn ElementwiseOp,
    values: &mut [u16],
    widen: fn(&[u16], &mut [f32]),
    narrow: fn(&[f32], &mut [u16]),
) {
    let mut widened = [0.0f32; HALF_STAGE_CHUNK];
    let mut applied = [0.0f32; HALF_STAGE_CHUNK];
    for chunk in values.chunks_mut(HALF_STAGE_CHUNK) {
        let len = chunk.len();
        widen(chunk, &mut widened[..len]);
        op.apply_f32_bulk(&widened[..len], &mut applied[..len]);
        narrow(&applied[..len], chunk);
    }
}

#[cfg(not(miri))]
fn staged_half_direct_in_place_serial(
    direct: DirectUninitOp,
    values: &mut [u16],
    widen: fn(&[u16], &mut [f32]),
    narrow: fn(&[f32], &mut [u16]),
) {
    let mut widened = [0.0f32; HALF_STAGE_CHUNK];
    let mut applied = [0.0f32; HALF_STAGE_CHUNK];
    for chunk in values.chunks_mut(HALF_STAGE_CHUNK) {
        let len = chunk.len();
        widen(chunk, &mut widened[..len]);
        direct.apply_bulk(&widened[..len], &mut applied[..len]);
        narrow(&applied[..len], chunk);
    }
}

fn staged_half_in_place(
    op: &dyn ElementwiseOp,
    values: &mut [u16],
    widen: fn(&[u16], &mut [f32]),
    narrow: fn(&[f32], &mut [u16]),
) {
    #[cfg(not(miri))]
    if let Some(direct) = op.direct_uninit_op()
        && should_parallelize(values.len())
    {
        let aligned = (values.len() / HALF_STAGE_CHUNK) * HALF_STAGE_CHUNK;
        let (vals_aligned, vals_tail) = values.split_at_mut(aligned);
        let min_blocks = DENSE_PARALLEL_CHUNK_ELEMS / HALF_STAGE_CHUNK;
        crate::task_runtime::chunk_runs_mut(
            vals_aligned,
            HALF_STAGE_CHUNK,
            min_blocks,
            |_first_block, chunk| staged_half_direct_in_place_serial(direct, chunk, widen, narrow),
        );
        if !vals_tail.is_empty() {
            staged_half_direct_in_place_serial(direct, vals_tail, widen, narrow);
        }
        return;
    }
    staged_half_in_place_serial(op, values, widen, narrow);
}

fn dispatch_dense_f16(
    op: &dyn ElementwiseOp,
    input: &TensorView,
    output: &mut TensorMut,
) -> Result<()> {
    let len = numel(input.shape);
    // SAFETY: `dense_storage::<half::f16>` proved aligned, disjoint, nonempty
    // Host storage of `len` elements. Using `&mut [MaybeUninit<u16>]` stays
    // sound on uninitialized `HostAllocator` outputs.
    let src_u16 = unsafe { std::slice::from_raw_parts(input.data_ptr::<u16>(), len) };
    let dst_u16 =
        unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<u16>>(), len) };
    staged_half_disjoint(
        op,
        src_u16,
        dst_u16,
        crate::dtype::widen_f16_slice_into,
        crate::dtype::narrow_f16_slice_into_ptr,
    );
    Ok(())
}

fn f16_in_place(op: &dyn ElementwiseOp, values: &mut [u16]) {
    staged_half_in_place(
        op,
        values,
        crate::dtype::widen_f16_slice_into,
        crate::dtype::narrow_f16_slice_into,
    );
}

fn dispatch_dense_bf16(
    op: &dyn ElementwiseOp,
    input: &TensorView,
    output: &mut TensorMut,
) -> Result<()> {
    let len = numel(input.shape);
    // SAFETY: `dense_storage::<half::bf16>` proved aligned, disjoint, nonempty
    // Host storage of `len` elements. Using `&mut [MaybeUninit<u16>]` stays
    // sound on uninitialized `HostAllocator` outputs.
    let src_u16 = unsafe { std::slice::from_raw_parts(input.data_ptr::<u16>(), len) };
    let dst_u16 =
        unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<u16>>(), len) };
    staged_half_disjoint(
        op,
        src_u16,
        dst_u16,
        crate::dtype::widen_bf16_slice_quieting_into,
        crate::dtype::narrow_bf16_slice_into_ptr,
    );
    Ok(())
}

fn bf16_in_place(op: &dyn ElementwiseOp, values: &mut [u16]) {
    staged_half_in_place(
        op,
        values,
        crate::dtype::widen_bf16_slice_quieting_into,
        crate::dtype::narrow_bf16_slice_into,
    );
}

#[cfg(test)]
fn elementwise_f16_staged(op: &dyn ElementwiseOp, src: &[u16], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len(), "f16 staging needs equal lengths");
    // SAFETY: `MaybeUninit<u16>` is `#[repr(transparent)]` over `u16` and every
    // slot is overwritten with an initialized `u16`.
    let dst_uninit = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<u16>>(), dst.len())
    };
    staged_half_disjoint_serial(
        op,
        src,
        dst_uninit,
        crate::dtype::widen_f16_slice_into,
        crate::dtype::narrow_f16_slice_into_ptr,
    );
}

#[cfg(test)]
fn elementwise_bf16_staged(op: &dyn ElementwiseOp, src: &[u16], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len(), "bf16 staging needs equal lengths");
    // SAFETY: `MaybeUninit<u16>` is `#[repr(transparent)]` over `u16` and every
    // slot is overwritten with an initialized `u16`.
    let dst_uninit = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<u16>>(), dst.len())
    };
    staged_half_disjoint_serial(
        op,
        src,
        dst_uninit,
        crate::dtype::widen_bf16_slice_quieting_into,
        crate::dtype::narrow_bf16_slice_into_ptr,
    );
}

// ═══════════════════════════════════════════════════════════════════════════════
// Relu operation
// ═══════════════════════════════════════════════════════════════════════════════

/// Relu: `max(0, x)` — NaN-propagating, uses NEON `vmaxq_f32` or AVX2 `_mm256_max_ps`.
pub struct ReluOp;

impl ElementwiseOp for ReluOp {
    fn apply_f32_bulk(&self, src: &[f32], dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len());
        // SAFETY: `MaybeUninit<f32>` is `#[repr(transparent)]` over `f32` and
        // `relu_f32_simd_uninit` writes an initialized `f32` into every slot.
        let dst_uninit = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<f32>>(), dst.len())
        };
        relu_f32_simd_uninit(src, dst_uninit);
    }

    fn apply_f32_scalar(&self, x: f32) -> f32 {
        if x < 0.0 { 0.0 } else { x }
    }

    fn direct_uninit_op(&self) -> Option<DirectUninitOp> {
        Some(DirectUninitOp::Relu)
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Clip operation
// ═══════════════════════════════════════════════════════════════════════════════

/// Clip: `clamp(x, min, max)` — NaN-propagating, uses NEON `vmaxq_f32`/`vminq_f32`
/// or AVX2 `_mm256_max_ps`/`_mm256_min_ps`.
pub struct ClipOp {
    pub minimum: f32,
    pub maximum: f32,
}

impl ElementwiseOp for ClipOp {
    fn apply_f32_bulk(&self, src: &[f32], dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len());
        // SAFETY: `MaybeUninit<f32>` is `#[repr(transparent)]` over `f32` and
        // `clip_f32_simd_uninit` writes an initialized `f32` into every slot.
        let dst_uninit = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<f32>>(), dst.len())
        };
        clip_f32_simd_uninit(src, dst_uninit, self.minimum, self.maximum);
    }

    fn apply_f32_scalar(&self, x: f32) -> f32 {
        clamp_nan_propagating(x, self.minimum, self.maximum)
    }

    fn direct_uninit_op(&self) -> Option<DirectUninitOp> {
        Some(DirectUninitOp::Clip {
            minimum: self.minimum,
            maximum: self.maximum,
        })
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// f32 SIMD implementations
// ═══════════════════════════════════════════════════════════════════════════════

fn relu_f32_simd_uninit(src: &[f32], dst: &mut [MaybeUninit<f32>]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        relu_f32_neon_uninit(src, dst);
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime check confirmed AVX2 and `src.len() == dst.len()`.
        unsafe { relu_f32_avx2_uninit(src, dst) };
        return;
    }
    #[allow(unreachable_code)]
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        d.write(if s < 0.0 { 0.0 } else { s });
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn relu_f32_neon_uninit(src: &[f32], dst: &mut [MaybeUninit<f32>]) {
    use std::arch::aarch64::*;
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    let dst_ptr = dst.as_mut_ptr().cast::<f32>();
    unsafe {
        let vzero = vdupq_n_f32(0.0);
        let mut i = 0usize;
        let bulk_end = n & !15;
        while i < bulk_end {
            let a0 = vld1q_f32(src.as_ptr().add(i));
            let a1 = vld1q_f32(src.as_ptr().add(i + 4));
            let a2 = vld1q_f32(src.as_ptr().add(i + 8));
            let a3 = vld1q_f32(src.as_ptr().add(i + 12));
            let r0 = vmaxq_f32(a0, vzero);
            let r1 = vmaxq_f32(a1, vzero);
            let r2 = vmaxq_f32(a2, vzero);
            let r3 = vmaxq_f32(a3, vzero);
            vst1q_f32(dst_ptr.add(i), r0);
            vst1q_f32(dst_ptr.add(i + 4), r1);
            vst1q_f32(dst_ptr.add(i + 8), r2);
            vst1q_f32(dst_ptr.add(i + 12), r3);
            i += 16;
        }
        while i + 4 <= n {
            let a = vld1q_f32(src.as_ptr().add(i));
            let r = vmaxq_f32(a, vzero);
            vst1q_f32(dst_ptr.add(i), r);
            i += 4;
        }
        while i < n {
            let v = *src.get_unchecked(i);
            dst_ptr.add(i).write(if v < 0.0 { 0.0 } else { v });
            i += 1;
        }
    }
}

/// x86_64 AVX2 Relu: `_mm256_max_ps(vzero, a)` computes `0.0 > a ? 0.0 : a`,
/// returning `a` on NaN and `-0.0` (bit-exact with `if a < 0.0 { 0.0 } else { a }`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn relu_f32_avx2_uninit(src: &[f32], dst: &mut [MaybeUninit<f32>]) {
    use std::arch::x86_64::*;
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr().cast::<f32>();
    unsafe {
        let vzero = _mm256_setzero_ps();
        let mut i = 0usize;
        let bulk_end = n & !31;
        while i < bulk_end {
            let a0 = _mm256_loadu_ps(src_ptr.add(i));
            let a1 = _mm256_loadu_ps(src_ptr.add(i + 8));
            let a2 = _mm256_loadu_ps(src_ptr.add(i + 16));
            let a3 = _mm256_loadu_ps(src_ptr.add(i + 24));
            _mm256_storeu_ps(dst_ptr.add(i), _mm256_max_ps(vzero, a0));
            _mm256_storeu_ps(dst_ptr.add(i + 8), _mm256_max_ps(vzero, a1));
            _mm256_storeu_ps(dst_ptr.add(i + 16), _mm256_max_ps(vzero, a2));
            _mm256_storeu_ps(dst_ptr.add(i + 24), _mm256_max_ps(vzero, a3));
            i += 32;
        }
        while i + 8 <= n {
            let a = _mm256_loadu_ps(src_ptr.add(i));
            _mm256_storeu_ps(dst_ptr.add(i), _mm256_max_ps(vzero, a));
            i += 8;
        }
        while i < n {
            let v = *src_ptr.add(i);
            dst_ptr.add(i).write(if v < 0.0 { 0.0 } else { v });
            i += 1;
        }
    }
}

fn clip_f32_simd_uninit(src: &[f32], dst: &mut [MaybeUninit<f32>], minimum: f32, maximum: f32) {
    assert_eq!(src.len(), dst.len());
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        clip_f32_neon_uninit(src, dst, minimum, maximum);
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime check confirmed AVX2 and `src.len() == dst.len()`.
        unsafe { clip_f32_avx2_uninit(src, dst, minimum, maximum) };
        return;
    }
    #[allow(unreachable_code)]
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        d.write(clamp_nan_propagating(s, minimum, maximum));
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn clip_f32_neon_uninit(src: &[f32], dst: &mut [MaybeUninit<f32>], minimum: f32, maximum: f32) {
    use std::arch::aarch64::*;
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    let dst_ptr = dst.as_mut_ptr().cast::<f32>();
    // Scalar `clamp_nan_propagating` ignores a NaN bound (comparisons with NaN
    // are false) while propagating NaN inputs. NEON `FMAX`/`FMIN` return NaN if
    // either operand is NaN, so skip any NaN bound up front with zero overhead on
    // the common finite-bound path.
    let has_min = !minimum.is_nan();
    let has_max = !maximum.is_nan();
    if !has_min && !has_max {
        // SAFETY: `src` and `dst_ptr` are disjoint equal-length buffers.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, n) };
        return;
    }
    unsafe {
        let vmin = vdupq_n_f32(minimum);
        let vmax = vdupq_n_f32(maximum);
        let mut i = 0usize;
        let bulk_end = n & !15;
        if has_min && has_max {
            while i < bulk_end {
                let a0 = vld1q_f32(src.as_ptr().add(i));
                let a1 = vld1q_f32(src.as_ptr().add(i + 4));
                let a2 = vld1q_f32(src.as_ptr().add(i + 8));
                let a3 = vld1q_f32(src.as_ptr().add(i + 12));
                let c0 = vminq_f32(vmaxq_f32(a0, vmin), vmax);
                let c1 = vminq_f32(vmaxq_f32(a1, vmin), vmax);
                let c2 = vminq_f32(vmaxq_f32(a2, vmin), vmax);
                let c3 = vminq_f32(vmaxq_f32(a3, vmin), vmax);
                vst1q_f32(dst_ptr.add(i), c0);
                vst1q_f32(dst_ptr.add(i + 4), c1);
                vst1q_f32(dst_ptr.add(i + 8), c2);
                vst1q_f32(dst_ptr.add(i + 12), c3);
                i += 16;
            }
            while i + 4 <= n {
                let a = vld1q_f32(src.as_ptr().add(i));
                let c = vminq_f32(vmaxq_f32(a, vmin), vmax);
                vst1q_f32(dst_ptr.add(i), c);
                i += 4;
            }
        } else if has_min {
            while i + 4 <= n {
                let a = vld1q_f32(src.as_ptr().add(i));
                vst1q_f32(dst_ptr.add(i), vmaxq_f32(a, vmin));
                i += 4;
            }
        } else {
            while i + 4 <= n {
                let a = vld1q_f32(src.as_ptr().add(i));
                vst1q_f32(dst_ptr.add(i), vminq_f32(a, vmax));
                i += 4;
            }
        }
        while i < n {
            dst_ptr.add(i).write(clamp_nan_propagating(
                *src.get_unchecked(i),
                minimum,
                maximum,
            ));
            i += 1;
        }
    }
}

/// x86_64 AVX2 Clip: `_mm256_min_ps(vmax, _mm256_max_ps(vmin, a))` places the
/// bound first so every NaN and signed zero matches `clamp_nan_propagating`
/// bit-for-bit (`vmin > a ? vmin : a`, then `vmax < x1 ? vmax : x1`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn clip_f32_avx2_uninit(
    src: &[f32],
    dst: &mut [MaybeUninit<f32>],
    minimum: f32,
    maximum: f32,
) {
    use std::arch::x86_64::*;
    assert_eq!(src.len(), dst.len());
    let n = src.len();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr().cast::<f32>();
    unsafe {
        let vmin = _mm256_set1_ps(minimum);
        let vmax = _mm256_set1_ps(maximum);
        let mut i = 0usize;
        let bulk_end = n & !31;
        while i < bulk_end {
            let a0 = _mm256_loadu_ps(src_ptr.add(i));
            let a1 = _mm256_loadu_ps(src_ptr.add(i + 8));
            let a2 = _mm256_loadu_ps(src_ptr.add(i + 16));
            let a3 = _mm256_loadu_ps(src_ptr.add(i + 24));
            let c0 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, a0));
            let c1 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, a1));
            let c2 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, a2));
            let c3 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, a3));
            _mm256_storeu_ps(dst_ptr.add(i), c0);
            _mm256_storeu_ps(dst_ptr.add(i + 8), c1);
            _mm256_storeu_ps(dst_ptr.add(i + 16), c2);
            _mm256_storeu_ps(dst_ptr.add(i + 24), c3);
            i += 32;
        }
        while i + 8 <= n {
            let a = _mm256_loadu_ps(src_ptr.add(i));
            _mm256_storeu_ps(dst_ptr.add(i), _mm256_min_ps(vmax, _mm256_max_ps(vmin, a)));
            i += 8;
        }
        while i < n {
            dst_ptr
                .add(i)
                .write(clamp_nan_propagating(*src_ptr.add(i), minimum, maximum));
            i += 1;
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Scalar helpers
// ═══════════════════════════════════════════════════════════════════════════════

/// NaN-propagating clamp. If `x` is NaN, both comparisons are false and NaN
/// passes through unchanged. Matches NEON FMAX/FMIN semantics.
#[inline(always)]
pub fn clamp_nan_propagating(x: f32, minimum: f32, maximum: f32) -> f32 {
    let x = if x < minimum { minimum } else { x };
    if x > maximum { maximum } else { x }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn half_ops() -> Vec<Box<dyn ElementwiseOp>> {
        let mut ops: Vec<Box<dyn ElementwiseOp>> = vec![Box::new(ReluOp)];
        for (minimum, maximum) in [
            (-1., 1.),
            (0.12345, 6.789),
            (-0., 0.),
            (0., f32::INFINITY),
            (f32::NAN, 1.),
            (-1., f32::NAN),
        ] {
            ops.push(Box::new(ClipOp { minimum, maximum }));
        }
        ops
    }

    fn compare_half_in_place(op: &dyn ElementwiseOp, dtype: DataType, source: &[u16]) {
        let shape = [source.len()];
        let strides = [1];
        let mut expected = vec![0u16; source.len()];
        let input = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(source.as_ptr().cast()),
            dtype,
            &shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let mut target = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(expected.as_mut_ptr().cast()),
            dtype,
            &shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        assert_eq!(
            try_dense_elementwise(op, &input, &mut target).unwrap(),
            !source.is_empty()
        );
        let mut actual = source.to_vec();
        let ptr = actual.as_mut_ptr();
        let input = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(ptr.cast()),
            dtype,
            &shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let mut target = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(ptr.cast()),
            dtype,
            &shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        assert_eq!(
            try_dense_elementwise(op, &input, &mut target).unwrap(),
            !source.is_empty()
        );
        assert_eq!(actual, expected, "{dtype:?}, len={}", source.len());
    }

    #[test]
    fn half_in_place_preserves_every_storage_bit_pattern_and_tail() {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let mut lengths: Vec<usize> = (0..=33).collect();
        for base in [HALF_STAGE_CHUNK, 2 * HALF_STAGE_CHUNK] {
            for delta in 0..=17 {
                lengths.extend([base - delta, base + delta]);
            }
        }
        for dtype in [DataType::Float16, DataType::BFloat16] {
            for op in half_ops() {
                compare_half_in_place(op.as_ref(), dtype, &all);
                for &len in &lengths {
                    // Rotate special encodings through vector and scalar tails.
                    for seed in [0usize, 0x7bfe, 0x7ffe, 0x8000, 0xfbfe, 0xfffe] {
                        let source: Vec<u16> =
                            (0..len).map(|i| all[(seed + i) % all.len()]).collect();
                        compare_half_in_place(op.as_ref(), dtype, &source);
                    }
                }
            }
        }
    }

    #[test]
    fn half_in_place_uses_actual_origins_in_dense_permuted_views() {
        let shape = [2, 3, 5];
        let strides = [1, 10, 2];
        let count = 30;
        let prefix = 7;
        let source: Vec<u16> = (0..count).map(|i| (i as u16).wrapping_mul(2701)).collect();
        for dtype in [DataType::Float16, DataType::BFloat16] {
            for op in half_ops() {
                let mut expected = vec![0u16; count];
                let input = TensorView::new(
                    onnx_runtime_ep_api::DevicePtr(source.as_ptr().cast()),
                    dtype,
                    &shape,
                    &strides,
                    onnx_runtime_ir::DeviceId::cpu(),
                );
                let mut output = TensorMut::new(
                    onnx_runtime_ep_api::DevicePtrMut(expected.as_mut_ptr().cast()),
                    dtype,
                    &shape,
                    &strides,
                    onnx_runtime_ir::DeviceId::cpu(),
                );
                assert!(try_dense_elementwise(op.as_ref(), &input, &mut output).unwrap());
                let mut actual = vec![0x1357u16; prefix + count + 9];
                actual[prefix..prefix + count].copy_from_slice(&source);
                let ptr = actual.as_mut_ptr();
                let input = TensorView::new(
                    onnx_runtime_ep_api::DevicePtr(ptr.cast()),
                    dtype,
                    &shape,
                    &strides,
                    onnx_runtime_ir::DeviceId::cpu(),
                )
                .with_byte_offset(prefix * 2);
                let mut output = TensorMut::new(
                    onnx_runtime_ep_api::DevicePtrMut(ptr.wrapping_add(prefix).cast()),
                    dtype,
                    &shape,
                    &strides,
                    onnx_runtime_ir::DeviceId::cpu(),
                );
                assert!(try_dense_elementwise(op.as_ref(), &input, &mut output).unwrap());
                assert_eq!(&actual[prefix..prefix + count], &expected);
                assert!(
                    actual[..prefix]
                        .iter()
                        .chain(&actual[prefix + count..])
                        .all(|&bits| bits == 0x1357)
                );
            }
        }
    }

    #[test]
    fn dense_storage_accepts_exact_half_alias_but_declines_shifted_or_empty() {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let mut storage = [0u16; 5];
            let ptr = storage.as_mut_ptr();
            for offset in [0, 2] {
                let input = TensorView::new(
                    onnx_runtime_ep_api::DevicePtr(ptr.cast()),
                    dtype,
                    &[4],
                    &[1],
                    onnx_runtime_ir::DeviceId::cpu(),
                );
                let mut output = TensorMut::new(
                    onnx_runtime_ep_api::DevicePtrMut(ptr.cast()),
                    dtype,
                    &[4],
                    &[1],
                    onnx_runtime_ir::DeviceId::cpu(),
                )
                .with_byte_offset(offset);
                assert!(
                    try_dense_elementwise(&ReluOp, &input, &mut output).unwrap() == (offset == 0),
                    "only identical origins may use the single-slice half path"
                );
            }
        }
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let input = TensorView::new(
                onnx_runtime_ep_api::DevicePtr(std::ptr::dangling::<std::ffi::c_void>()),
                dtype,
                &[0],
                &[1],
                onnx_runtime_ir::DeviceId::cpu(),
            );
            let mut output = TensorMut::new(
                onnx_runtime_ep_api::DevicePtrMut(std::ptr::dangling_mut::<std::ffi::c_void>()),
                dtype,
                &[0],
                &[1],
                onnx_runtime_ir::DeviceId::cpu(),
            );
            assert!(
                !try_dense_elementwise(&ReluOp, &input, &mut output).unwrap(),
                "empty storage must not form a typed slice"
            );
        }
    }

    #[test]
    fn dense_storage_rejects_unreadable_descriptors_before_slice_construction() {
        use crate::kernels::testutil::Owned;
        let source = Owned::f32(&[4], &[1., 2., 3., 4.]);
        let mut target = Owned::f32(&[4], &[77.; 4]);
        let mut input = source.view();
        input.device = onnx_runtime_ir::DeviceId::cuda(0);
        input.data = onnx_runtime_ep_api::DevicePtr(4usize as *const std::ffi::c_void);
        let error = try_dense_elementwise(&ReluOp, &input, &mut target.view_mut())
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("input") && error.contains("Host-accessible"),
            "{error}"
        );
        let mut output = target.view_mut();
        output.device = onnx_runtime_ir::DeviceId::cuda(0);
        output.data = onnx_runtime_ep_api::DevicePtrMut(4usize as *mut std::ffi::c_void);
        let error = try_dense_elementwise(&ReluOp, &source.view(), &mut output)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("output") && error.contains("Host-accessible"),
            "{error}"
        );
        let mut wrapped = source.view();
        wrapped.data = onnx_runtime_ep_api::DevicePtr((usize::MAX - 3) as *const std::ffi::c_void);
        let error = try_dense_elementwise(&ReluOp, &wrapped, &mut target.view_mut())
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("input") && error.contains("unaddressable span"),
            "{error}"
        );
        assert_eq!(target.to_f32(), [77.; 4]);
    }

    #[test]
    fn is_dense_basic_cases() {
        // Contiguous is always dense.
        assert!(onnx_runtime_ir::is_dense(&[2, 3, 4], &[12, 4, 1]));
        // Column-major [4,3] with strides [1,4] is dense.
        assert!(onnx_runtime_ir::is_dense(&[4, 3], &[1, 4]));
        // Row-major [4,3] with strides [3,1] is dense.
        assert!(onnx_runtime_ir::is_dense(&[4, 3], &[3, 1]));
        // Strided [4,3] with strides [4,1] has holes — NOT dense.
        assert!(!onnx_runtime_ir::is_dense(&[4, 3], &[4, 1]));
        // Scalar is dense.
        assert!(onnx_runtime_ir::is_dense(&[], &[]));
        // Size-1 dims have unconstrained strides.
        assert!(onnx_runtime_ir::is_dense(&[1, 4, 3], &[999, 3, 1]));
        // Transposed [2,4,3] from [2,3,4] with strides [12,1,4] is dense.
        assert!(onnx_runtime_ir::is_dense(&[2, 4, 3], &[12, 1, 4]));
        // Broadcast stride 0 for size > 1 is not dense (repeats elements).
        assert!(!onnx_runtime_ir::is_dense(&[4, 3], &[0, 1]));
    }

    #[test]
    fn dense_elementwise_accepts_non_canonical_unit_dim_strides() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;

        let shape = [1, 1, 19];
        let slice_strides = [64i64, 64, 1];
        let contig_strides = [19i64, 19, 1];
        let src_f32: Vec<f32> = (0..19)
            .map(|i| if i == 5 { f32::NAN } else { i as f32 - 8.0 })
            .collect();
        let ops: Vec<Box<dyn ElementwiseOp>> = vec![
            Box::new(ReluOp),
            Box::new(ClipOp {
                minimum: f32::NAN,
                maximum: 2.5,
            }),
            Box::new(ClipOp {
                minimum: -2.5,
                maximum: f32::NAN,
            }),
            Box::new(ClipOp {
                minimum: f32::NAN,
                maximum: f32::NAN,
            }),
        ];
        for op in &ops {
            let mut dst_f32 = vec![MaybeUninit::<f32>::uninit(); 19];
            let iv = TensorView::new(
                DevicePtr(src_f32.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &slice_strides,
                DeviceId::cpu(),
            );
            let mut ov = TensorMut::new(
                DevicePtrMut(dst_f32.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &contig_strides,
                DeviceId::cpu(),
            );
            assert!(try_dense_elementwise(op.as_ref(), &iv, &mut ov).unwrap());
            for (i, (&s, slot)) in src_f32.iter().zip(&dst_f32).enumerate() {
                // SAFETY: initialized by `try_dense_elementwise`.
                let got = unsafe { slot.assume_init() };
                let want = op.apply_f32_scalar(s);
                if want.is_nan() {
                    assert!(got.is_nan(), "expected NaN at {i}, got {got}");
                } else {
                    assert_eq!(got, want, "mismatch at {i}: got {got} != want {want}");
                }
            }
        }
    }

    #[test]
    fn relu_f32_nan_propagates() {
        let op = ReluOp;
        let src = [f32::NAN, -1.0, 0.0, 1.0];
        let mut dst = [0.0f32; 4];
        op.apply_f32_bulk(&src, &mut dst);
        assert!(dst[0].is_nan());
        assert_eq!(dst[1], 0.0);
        assert_eq!(dst[2], 0.0);
        assert_eq!(dst[3], 1.0);
    }

    #[test]
    fn clip_f32_nan_propagates() {
        let op = ClipOp {
            minimum: -0.5,
            maximum: 0.5,
        };
        let src = [f32::NAN, -1.0, 0.0, 1.0];
        let mut dst = [0.0f32; 4];
        op.apply_f32_bulk(&src, &mut dst);
        assert!(dst[0].is_nan());
        assert_eq!(dst[1], -0.5);
        assert_eq!(dst[2], 0.0);
        assert_eq!(dst[3], 0.5);
    }

    #[test]
    fn relu_f32_boundary_lengths() {
        let op = ReluOp;
        for len in [1, 3, 4, 15, 16, 17, 63, 64, 65, 1023] {
            let src: Vec<f32> = (0..len).map(|i| (i as f32) - (len as f32 / 2.0)).collect();
            let mut dst = vec![0.0f32; len];
            op.apply_f32_bulk(&src, &mut dst);
            for (idx, (&s, &d)) in src.iter().zip(dst.iter()).enumerate() {
                let expected = if s < 0.0 { 0.0 } else { s };
                assert_eq!(expected.to_bits(), d.to_bits(), "len={len} idx={idx}");
            }
        }
    }

    #[test]
    fn clip_f32_boundary_lengths() {
        let op = ClipOp {
            minimum: -2.0,
            maximum: 2.0,
        };
        for len in [1, 3, 4, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
            let src: Vec<f32> = (0..len).map(|i| (i as f32) - (len as f32 / 2.0)).collect();
            let mut dst = vec![MaybeUninit::<f32>::uninit(); len];
            apply_f32_to_uninit_serial(&op, &src, &mut dst);
            for (idx, (&s, slot)) in src.iter().zip(&dst).enumerate() {
                // SAFETY: `apply_f32_bulk_uninit` initialized every slot.
                let d = unsafe { slot.assume_init() };
                let expected = clamp_nan_propagating(s, -2.0, 2.0);
                assert_eq!(expected.to_bits(), d.to_bits(), "len={len} idx={idx}");
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[test]
    fn avx2_relu_and_clip_match_scalar_bit_exact_including_nan_and_signed_zero() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let specials: Vec<f32> = (0..67)
            .map(|i| match i % 13 {
                0 => f32::from_bits(0x7fc0_0001),
                1 => f32::from_bits(0xffc0_1234),
                2 => -0.0,
                3 => 0.0,
                4 => f32::NEG_INFINITY,
                5 => f32::INFINITY,
                6 => f32::MIN_POSITIVE,
                7 => -f32::MIN_POSITIVE,
                8 => f32::from_bits(0x0000_0001),
                9 => f32::from_bits(0x8000_0001),
                _ => (i as f32 - 33.0) * 0.375,
            })
            .collect();
        let ops: Vec<Box<dyn ElementwiseOp>> = vec![
            Box::new(ReluOp),
            Box::new(ClipOp {
                minimum: -2.0,
                maximum: 3.0,
            }),
            Box::new(ClipOp {
                minimum: 0.0,
                maximum: -0.0,
            }),
            Box::new(ClipOp {
                minimum: f32::NAN,
                maximum: 1.0,
            }),
            Box::new(ClipOp {
                minimum: -1.0,
                maximum: f32::NAN,
            }),
        ];
        for op in &ops {
            let mut dst = vec![MaybeUninit::<f32>::uninit(); specials.len()];
            apply_f32_to_uninit_serial(op.as_ref(), &specials, &mut dst);
            for (i, (&s, slot)) in specials.iter().zip(&dst).enumerate() {
                // SAFETY: initialized by `apply_f32_bulk_uninit`.
                let got = unsafe { slot.assume_init() };
                let want = op.apply_f32_scalar(s);
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "i={i} input={s} ({:#010x}): got {got} ({:#010x}) != want {want} ({:#010x})",
                    s.to_bits(),
                    got.to_bits(),
                    want.to_bits()
                );
            }
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn dense_parallel_disjoint_and_in_place_match_scalar_across_f32_f16_bf16() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        let n = MIN_PARALLEL_DENSE_ELEMS + 37;
        let op = ClipOp {
            minimum: -1.5,
            maximum: 2.0,
        };
        let src_f32: Vec<f32> = (0..n)
            .map(|i| {
                if i % 1021 == 0 {
                    f32::NAN
                } else {
                    ((i % 97) as f32 - 48.0) * 0.125
                }
            })
            .collect();
        let shape = [n];
        let strides = [1i64];

        // f32 disjoint (uninitialized) + in-place.
        let mut dst_f32 = vec![MaybeUninit::<f32>::uninit(); n];
        let iv = TensorView::new(
            DevicePtr(src_f32.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut ov = TensorMut::new(
            DevicePtrMut(dst_f32.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        assert!(try_dense_elementwise(&op, &iv, &mut ov).unwrap());
        let mut inplace_f32 = src_f32.clone();
        let iv_same = TensorView::new(
            DevicePtr(inplace_f32.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut ov_same = TensorMut::new(
            DevicePtrMut(inplace_f32.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        assert!(try_dense_elementwise(&op, &iv_same, &mut ov_same).unwrap());
        for i in 0..n {
            let want = op.apply_f32_scalar(src_f32[i]);
            // SAFETY: initialized by `try_dense_elementwise`.
            let got = unsafe { dst_f32[i].assume_init() };
            if want.is_nan() {
                assert!(got.is_nan() && inplace_f32[i].is_nan());
            } else {
                assert_eq!(got, want, "f32 disjoint mismatch at {i}");
                assert_eq!(inplace_f32[i], want, "f32 in-place mismatch at {i}");
            }
        }

        // Parallel SIMD-aligned chunking must match serial SIMD bit-for-bit even on
        // signed zeros and NaN bounds (no interior scalar tails).
        let signed_src: Vec<f32> = (0..n)
            .map(|i| {
                if i % 7 == 0 {
                    -0.0
                } else {
                    (i % 19) as f32 - 9.0
                }
            })
            .collect();
        for edge_op in [
            Box::new(ReluOp) as Box<dyn ElementwiseOp>,
            Box::new(ClipOp {
                minimum: f32::NAN,
                maximum: 1.0,
            }),
        ] {
            let mut serial_dst = vec![MaybeUninit::<f32>::uninit(); n];
            apply_f32_to_uninit_serial(edge_op.as_ref(), &signed_src, &mut serial_dst);
            let mut par_dst = vec![MaybeUninit::<f32>::uninit(); n];
            run_dense_f32_disjoint(edge_op.as_ref(), &signed_src, &mut par_dst);
            for i in 0..n {
                // SAFETY: both slices initialized across `0..n`.
                let s_bits = unsafe { serial_dst[i].assume_init() }.to_bits();
                let p_bits = unsafe { par_dst[i].assume_init() }.to_bits();
                assert_eq!(p_bits, s_bits, "parallel/serial bit divergence at {i}");
            }
        }

        // f16 & bf16 disjoint (uninitialized) + in-place.
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let src_u16: Vec<u16> = src_f32
                .iter()
                .map(|&v| match dtype {
                    DataType::Float16 => half::f16::from_f32(v).to_bits(),
                    DataType::BFloat16 => half::bf16::from_f32(v).to_bits(),
                    _ => unreachable!(),
                })
                .collect();
            let mut dst_u16 = vec![MaybeUninit::<u16>::uninit(); n];
            let iv = TensorView::new(
                DevicePtr(src_u16.as_ptr().cast()),
                dtype,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let mut ov = TensorMut::new(
                DevicePtrMut(dst_u16.as_mut_ptr().cast()),
                dtype,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            assert!(try_dense_elementwise(&op, &iv, &mut ov).unwrap());
            let mut inplace_u16 = src_u16.clone();
            let iv_same = TensorView::new(
                DevicePtr(inplace_u16.as_ptr().cast()),
                dtype,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let mut ov_same = TensorMut::new(
                DevicePtrMut(inplace_u16.as_mut_ptr().cast()),
                dtype,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            assert!(try_dense_elementwise(&op, &iv_same, &mut ov_same).unwrap());
            for i in 0..n {
                // SAFETY: initialized by `try_dense_elementwise`.
                let got = unsafe { dst_u16[i].assume_init() };
                assert_eq!(got, inplace_u16[i], "{dtype:?} mismatch at {i}");
            }
        }
    }

    fn f32_to_f16_bits_miri_safe(v: f32) -> u16 {
        #[cfg(miri)]
        {
            half::f16::from_f32_const(v).to_bits()
        }
        #[cfg(not(miri))]
        {
            half::f16::from_f32(v).to_bits()
        }
    }

    fn f16_bits_to_f32_miri_safe(bits: u16) -> f32 {
        #[cfg(miri)]
        {
            half::f16::from_bits(bits).to_f32_const()
        }
        #[cfg(not(miri))]
        {
            half::f16::from_bits(bits).to_f32()
        }
    }

    #[test]
    fn relu_f16_via_widen_narrow() {
        // Test the full dispatch path for f16.
        let values_f32 = [f32::NAN, -1.0, 0.0, 1.0, -0.5, 2.0, -3.0, 0.5];
        let src: Vec<u16> = values_f32
            .iter()
            .map(|&v| f32_to_f16_bits_miri_safe(v))
            .collect();
        let mut dst = vec![0u16; src.len()];

        let op = ReluOp;
        elementwise_f16_staged(&op, &src, &mut dst);

        let results: Vec<f32> = dst
            .iter()
            .map(|&bits| f16_bits_to_f32_miri_safe(bits))
            .collect();
        assert!(results[0].is_nan(), "NaN must propagate through f16 path");
        assert_eq!(results[1], 0.0);
        assert_eq!(results[2], 0.0);
        assert_eq!(results[3], 1.0);
        assert_eq!(results[4], 0.0);
        assert_eq!(results[5], 2.0);
        assert_eq!(results[6], 0.0);
        assert_eq!(results[7], 0.5);
    }

    #[test]
    fn clip_f16_via_widen_narrow() {
        let values_f32 = [f32::NAN, -1.0, 0.0, 1.0, -0.5, 2.0, -3.0, 0.5];
        let src: Vec<u16> = values_f32
            .iter()
            .map(|&v| f32_to_f16_bits_miri_safe(v))
            .collect();
        let mut dst = vec![0u16; src.len()];

        let op = ClipOp {
            minimum: -0.5,
            maximum: 0.5,
        };
        elementwise_f16_staged(&op, &src, &mut dst);

        let results: Vec<f32> = dst
            .iter()
            .map(|&bits| f16_bits_to_f32_miri_safe(bits))
            .collect();
        assert!(results[0].is_nan(), "NaN must propagate through f16 Clip");
        assert_eq!(results[1], -0.5);
        assert_eq!(results[2], 0.0);
        assert_eq!(results[3], 0.5);
        assert_eq!(results[4], -0.5);
        assert_eq!(results[5], 0.5);
        assert_eq!(results[6], -0.5);
        assert_eq!(results[7], 0.5);
    }

    #[test]
    fn relu_bf16_via_widen_narrow() {
        let values_f32 = [f32::NAN, -1.0, 0.0, 1.0];
        let src: Vec<u16> = values_f32
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_bits())
            .collect();
        let mut dst = vec![0u16; src.len()];

        let op = ReluOp;
        // Use dispatch_dense_bf16 logic manually.
        let mut f32_buf: Vec<f32> = src
            .iter()
            .map(|&bits| half::bf16::from_bits(bits).to_f32())
            .collect();
        let f32_src = f32_buf.clone();
        op.apply_f32_bulk(&f32_src, &mut f32_buf);
        for (d, &v) in dst.iter_mut().zip(f32_buf.iter()) {
            *d = half::bf16::from_f32(v).to_bits();
        }

        let results: Vec<f32> = dst
            .iter()
            .map(|&bits| half::bf16::from_bits(bits).to_f32())
            .collect();
        assert!(results[0].is_nan());
        assert_eq!(results[1], 0.0);
        assert_eq!(results[2], 0.0);
        assert_eq!(results[3], 1.0);
    }

    #[test]
    fn bf16_staged_path_is_bit_identical_over_whole_domain_and_tails() {
        let ops: Vec<(&str, Box<dyn ElementwiseOp>)> = vec![
            ("Relu", Box::new(ReluOp)),
            (
                "Clip(-1,1)",
                Box::new(ClipOp {
                    minimum: -1.0,
                    maximum: 1.0,
                }),
            ),
            (
                "Clip(0,inf)",
                Box::new(ClipOp {
                    minimum: 0.0,
                    maximum: f32::INFINITY,
                }),
            ),
        ];
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let all_f32: Vec<f32> = all
            .iter()
            .map(|&bits| half::bf16::from_bits(bits).to_f32())
            .collect();
        let mut ref_f32 = vec![0.0f32; all.len()];
        let mut dst = vec![0u16; all.len()];
        for (name, op) in &ops {
            op.apply_f32_bulk(&all_f32, &mut ref_f32);
            elementwise_bf16_staged(op.as_ref(), &all, &mut dst);
            for (i, (&bits, &r)) in all.iter().zip(&ref_f32).enumerate() {
                let want = half::bf16::from_f32(r).to_bits();
                assert_eq!(
                    dst[i], want,
                    "{name}: bf16 input {bits:#06x} gave {:#06x}, reference gives {want:#06x}",
                    dst[i]
                );
            }
        }
        // Tail lengths around HALF_STAGE_CHUNK and vector widths.
        let pattern: Vec<u16> = (0..=u16::MAX).step_by(7).collect();
        for len in [
            0,
            1,
            3,
            7,
            8,
            9,
            15,
            16,
            17,
            HALF_STAGE_CHUNK - 1,
            HALF_STAGE_CHUNK,
            HALF_STAGE_CHUNK + 1,
            HALF_STAGE_CHUNK + 7,
        ] {
            let src = &pattern[..len];
            let src_f32: Vec<f32> = src
                .iter()
                .map(|&s| half::bf16::from_bits(s).to_f32())
                .collect();
            let mut want_f32 = vec![0.0f32; len];
            let mut got = vec![0u16; len];
            for (name, op) in &ops {
                op.apply_f32_bulk(&src_f32, &mut want_f32);
                let want: Vec<u16> = want_f32
                    .iter()
                    .map(|&v| half::bf16::from_f32(v).to_bits())
                    .collect();
                elementwise_bf16_staged(op.as_ref(), src, &mut got);
                assert_eq!(got, want, "{name}: bf16 tail mismatch at length {len}");
            }
        }
    }

    #[test]
    fn dense_elementwise_accepts_uninitialized_f32_f16_bf16_and_in_place_f32() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        use std::mem::MaybeUninit;

        let op = ClipOp {
            minimum: -0.5,
            maximum: 1.5,
        };
        let shape = [19usize];
        let strides = [1i64];

        // 1. Disjoint f32 -> uninit f32.
        let src_f32: Vec<f32> = (0..19).map(|i| (i as f32 - 9.0) * 0.25).collect();
        let mut out_f32 = vec![MaybeUninit::<f32>::uninit(); 19];
        let iv = TensorView::new(
            DevicePtr(src_f32.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut ov = TensorMut::new(
            DevicePtrMut(out_f32.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        assert!(try_dense_elementwise(&op, &iv, &mut ov).unwrap());
        let got_f32: Vec<f32> = out_f32
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        for (&g, &s) in got_f32.iter().zip(&src_f32) {
            assert_eq!(g.to_bits(), clamp_nan_propagating(s, -0.5, 1.5).to_bits());
        }

        // 2. Exact same-origin in-place f32 (single provenance, zero heap alloc).
        let mut inplace_f32 = src_f32.clone();
        let ptr = inplace_f32.as_mut_ptr();
        let iv_same = TensorView::new(
            DevicePtr(ptr.cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut ov_same = TensorMut::new(
            DevicePtrMut(ptr.cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        assert!(try_dense_elementwise(&op, &iv_same, &mut ov_same).unwrap());
        assert_eq!(inplace_f32, got_f32);

        // 3. Disjoint bf16 -> uninit bf16 (width 19 >= 17 covers SIMD + tail).
        let src_bf16: Vec<u16> = src_f32
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_bits())
            .collect();
        let mut out_bf16 = vec![MaybeUninit::<u16>::uninit(); 19];
        let iv_bf = TensorView::new(
            DevicePtr(src_bf16.as_ptr().cast()),
            DataType::BFloat16,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut ov_bf = TensorMut::new(
            DevicePtrMut(out_bf16.as_mut_ptr().cast()),
            DataType::BFloat16,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        assert!(try_dense_elementwise(&op, &iv_bf, &mut ov_bf).unwrap());
        for (slot, &s) in out_bf16.into_iter().zip(&src_bf16) {
            let g = unsafe { slot.assume_init() };
            let want = half::bf16::from_f32(clamp_nan_propagating(
                half::bf16::from_bits(s).to_f32(),
                -0.5,
                1.5,
            ))
            .to_bits();
            assert_eq!(g, want);
        }

        // 4. Disjoint f16 -> uninit f16 (width 19 covers 16-wide NEON/8-wide F16C + tail).
        let src_f16: Vec<u16> = src_f32
            .iter()
            .map(|&v| {
                #[cfg(miri)]
                {
                    half::f16::from_f32_const(v).to_bits()
                }
                #[cfg(not(miri))]
                {
                    half::f16::from_f32(v).to_bits()
                }
            })
            .collect();
        let mut out_f16 = vec![MaybeUninit::<u16>::uninit(); 19];
        let iv_f16 = TensorView::new(
            DevicePtr(src_f16.as_ptr().cast()),
            DataType::Float16,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut ov_f16 = TensorMut::new(
            DevicePtrMut(out_f16.as_mut_ptr().cast()),
            DataType::Float16,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        assert!(try_dense_elementwise(&op, &iv_f16, &mut ov_f16).unwrap());
        for (slot, &s) in out_f16.into_iter().zip(&src_f16) {
            let g = unsafe { slot.assume_init() };
            #[cfg(miri)]
            let sv = half::f16::from_bits(s).to_f32_const();
            #[cfg(not(miri))]
            let sv = half::f16::from_bits(s).to_f32();
            let clamped = clamp_nan_propagating(sv, -0.5, 1.5);
            #[cfg(miri)]
            let want = half::f16::from_f32_const(clamped).to_bits();
            #[cfg(not(miri))]
            let want = half::f16::from_f32(clamped).to_bits();
            assert_eq!(g, want);
        }
    }
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
mod x86_stage_tests {
    use super::*;

    /// Reference: the scalar `half` loop the F16C path replaced.
    fn scalar_f16(op: &dyn ElementwiseOp, src: &[u16]) -> Vec<u16> {
        src.iter()
            .map(|&s| {
                let v = half::f16::from_bits(s).to_f32();
                half::f16::from_f32(op.apply_f32_scalar(v)).to_bits()
            })
            .collect()
    }

    /// Reference: the scalar `half` loop the AVX2 bf16 path replaced.
    fn scalar_bf16(op: &dyn ElementwiseOp, src: &[u16]) -> Vec<u16> {
        src.iter()
            .map(|&s| {
                let v = half::bf16::from_bits(s).to_f32();
                half::bf16::from_f32(op.apply_f32_scalar(v)).to_bits()
            })
            .collect()
    }

    fn vector_f16(op: &dyn ElementwiseOp, src: &[u16]) -> Vec<u16> {
        let mut dst = vec![0u16; src.len()];
        elementwise_f16_staged(op, src, &mut dst);
        dst
    }

    fn vector_bf16(op: &dyn ElementwiseOp, src: &[u16]) -> Vec<u16> {
        let mut dst = vec![0u16; src.len()];
        elementwise_bf16_staged(op, src, &mut dst);
        dst
    }

    /// Every one of the 65536 f16 bit patterns — normals, subnormals, ±0, ±Inf,
    /// and every NaN payload — must come back bit-identical to the scalar path.
    /// Run over the full space at once so the input spans many staging chunks.
    /// 65536 is a whole number of chunks and of vectors, so this test says
    /// nothing about tails; `..._handle_every_tail_length` below covers those.
    #[test]
    fn f16_vector_path_is_bit_identical_over_the_whole_domain() {
        if !crate::dtype::f16c::available() {
            eprintln!("skipping: host lacks f16c/avx2");
            return;
        }
        let all: Vec<u16> = (0..=u16::MAX).collect();
        for (name, op) in ops() {
            let want = scalar_f16(op.as_ref(), &all);
            let got = vector_f16(op.as_ref(), &all);
            for i in 0..all.len() {
                assert_eq!(
                    got[i], want[i],
                    "{name}: f16 input {:#06x} gave {:#06x}, scalar gives {:#06x}",
                    all[i], got[i], want[i]
                );
            }
        }
    }

    /// Same, for bf16.
    #[test]
    fn bf16_vector_path_is_bit_identical_over_the_whole_domain() {
        if !crate::dtype::bf16x::available() {
            eprintln!("skipping: host lacks avx2");
            return;
        }
        let all: Vec<u16> = (0..=u16::MAX).collect();
        for (name, op) in ops() {
            let want = scalar_bf16(op.as_ref(), &all);
            let got = vector_bf16(op.as_ref(), &all);
            for i in 0..all.len() {
                assert_eq!(
                    got[i], want[i],
                    "{name}: bf16 input {:#06x} gave {:#06x}, scalar gives {:#06x}",
                    all[i], got[i], want[i]
                );
            }
        }
    }

    /// Lengths around the staging-chunk boundary and the 8-wide vector width,
    /// so a tail-handling bug cannot hide behind a 65536-element run.
    #[test]
    fn f16_and_bf16_vector_paths_handle_every_tail_length() {
        if !crate::dtype::f16c::available() {
            eprintln!("skipping: host lacks f16c/avx2");
            return;
        }
        let pattern: Vec<u16> = (0..=u16::MAX).step_by(7).collect();
        let mut lengths: Vec<usize> = (0..=17).collect();
        for base in [HALF_STAGE_CHUNK, 2 * HALF_STAGE_CHUNK] {
            for d in 0..=8 {
                lengths.push(base - d);
                lengths.push(base + d);
            }
        }
        for (name, op) in ops() {
            for &len in &lengths {
                let src = &pattern[..len.min(pattern.len())];
                assert_eq!(
                    vector_f16(op.as_ref(), src),
                    scalar_f16(op.as_ref(), src),
                    "{name}: f16 mismatch at length {len}"
                );
                assert_eq!(
                    vector_bf16(op.as_ref(), src),
                    scalar_bf16(op.as_ref(), src),
                    "{name}: bf16 mismatch at length {len}"
                );
            }
        }
    }

    fn ops() -> Vec<(&'static str, Box<dyn ElementwiseOp>)> {
        vec![
            ("Relu", Box::new(ReluOp)),
            (
                "Clip(-1,1)",
                Box::new(ClipOp {
                    minimum: -1.0,
                    maximum: 1.0,
                }),
            ),
            (
                "Clip(0,inf)",
                Box::new(ClipOp {
                    minimum: 0.0,
                    maximum: f32::INFINITY,
                }),
            ),
        ]
    }
}
