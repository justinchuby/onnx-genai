//! Shared dense-elementwise SIMD infrastructure for per-element unary ops.
//!
//! ## Design
//!
//! A per-element operation (Relu, Clip, Abs, Neg, …) does not depend on logical
//! axis order — only on visiting every element exactly once. The traditional
//! "contiguity guard" (`is_contiguous()`) unnecessarily rejects dense-but-permuted
//! tensors (e.g. NHWC layout in an NCHW model). This module dispatches forward
//! **dense** storage (all elements packed without holes) with matching traversal
//! and aligned Host origins, regardless of logical axis order. Dense reversed
//! views still require strided conversion from their logical origin.
//!
//! Dispatch paths:
//! 1. **Dense SIMD** — input & output are both dense with matching strides.
//!    Process the entire backing buffer with NEON/scalar bulk loops.
//! 2. **Exact in-place half** — a single mutable slice uses bounded stack staging.
//! 3. **Snapshot/strided** — gaps, reversed axes, unaligned origins or shifted
//!    half overlap use the caller's generic path. Non-dense gaps are counted.
//! 4. **Scalar fallback** — last resort (covered by caller's widen path).
//!
//! ## Dtype coverage
//!
//! - **f32**: NEON `vmaxq_f32` / `vminq_f32` on aarch64, scalar elsewhere.
//! - **f16**: NEON widen-to-f32 (`vcvt_f32_f16`), process via f32 SIMD, narrow
//!   back (`vcvt_f16_f32`) — available on ALL aarch64 (no `target_feature = "fp16"`
//!   required). This gives SIMD throughput for f16 on every Apple Silicon chip.
//! - **bf16**: Widen-to-f32, compute, narrow-back via scalar (no native bf16
//!   comparison on NEON).
//!
//! ## NaN semantics
//!
//! NaN **propagates** on all paths. On NEON: `vmaxq_f32` / `vminq_f32` lower
//! to `FMAX` / `FMIN` (propagating). On scalar: PartialOrd comparisons (NaN
//! compares false, passing through unchanged). The f16 path inherits f32
//! NaN-propagation since it widens through `vcvt_f32_f16` (NaN f16 → NaN f32).
//!
//! ## Signed zero
//!
//! NEON `FMAX(+0, -0)` returns `+0`; scalar comparison preserves `-0`. This is
//! an accepted divergence (matches ONNX spec and ORT/MLAS behaviour).

use std::sync::atomic::{AtomicU64, Ordering};

use onnx_runtime_ep_api::{Result, TensorMut, TensorView};
use onnx_runtime_ir::DataType;

use crate::strided::numel;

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

/// A per-element unary operation that can be applied via SIMD bulk or scalar.
pub trait ElementwiseOp {
    /// Apply to a contiguous f32 buffer: `dst[i] = op(src[i])`.
    fn apply_f32_bulk(&self, src: &[f32], dst: &mut [f32]);

    /// Scalar f32 application for tail/fallback.
    fn apply_f32_scalar(&self, x: f32) -> f32;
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

    // Strides must match (same memory traversal order).
    if input.strides != output.strides {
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

// ─── f32 dispatch ───────────────────────────────────────────────────────────

fn dispatch_dense_f32(
    op: &dyn ElementwiseOp,
    input: &TensorView,
    output: &mut TensorMut,
    aliasing: DenseAliasing,
) -> Result<()> {
    let len = numel(input.shape);
    let dst_ptr = output.data_ptr_mut::<f32>();

    match aliasing {
        DenseAliasing::Disjoint => {
            // SAFETY: `dense_storage::<f32>` proved aligned, disjoint, nonempty
            // Host storage of `len` elements. Staging through an L1-resident
            // buffer and copying via raw pointers avoids forming `&mut [f32]`
            // over potentially uninitialized `HostAllocator` outputs.
            let src = unsafe { std::slice::from_raw_parts(input.data_ptr::<f32>(), len) };
            let mut stage = [0.0f32; HALF_STAGE_CHUNK];
            let mut offset = 0usize;
            for chunk in src.chunks(HALF_STAGE_CHUNK) {
                let n = chunk.len();
                op.apply_f32_bulk(chunk, &mut stage[..n]);
                // SAFETY: `dst_ptr.add(offset)` covers `n` aligned writable slots disjoint from `stage`.
                unsafe {
                    std::ptr::copy_nonoverlapping(stage.as_ptr(), dst_ptr.add(offset), n);
                }
                offset += n;
            }
        }
        DenseAliasing::SameOrigin => {
            // SAFETY: exact-start in-place storage of `len` initialized `f32`s.
            // Access exclusively through `dst_ptr` so Stacked Borrows sees one
            // provenance, copying each L1 chunk into a disjoint stack buffer
            // instead of allocating a whole-tensor `Vec<f32>`.
            let mut src_stage = [0.0f32; HALF_STAGE_CHUNK];
            let mut dst_stage = [0.0f32; HALF_STAGE_CHUNK];
            let mut offset = 0usize;
            while offset < len {
                let n = (len - offset).min(HALF_STAGE_CHUNK);
                unsafe {
                    std::ptr::copy_nonoverlapping(dst_ptr.add(offset), src_stage.as_mut_ptr(), n);
                }
                op.apply_f32_bulk(&src_stage[..n], &mut dst_stage[..n]);
                unsafe {
                    std::ptr::copy_nonoverlapping(dst_stage.as_ptr(), dst_ptr.add(offset), n);
                }
                offset += n;
            }
        }
        DenseAliasing::Shifted => {
            // Shifted overlap: snapshot the entire source before any store.
            let src = unsafe { std::slice::from_raw_parts(input.data_ptr::<f32>(), len) }.to_vec();
            let mut stage = [0.0f32; HALF_STAGE_CHUNK];
            let mut offset = 0usize;
            for chunk in src.chunks(HALF_STAGE_CHUNK) {
                let n = chunk.len();
                op.apply_f32_bulk(chunk, &mut stage[..n]);
                unsafe {
                    std::ptr::copy_nonoverlapping(stage.as_ptr(), dst_ptr.add(offset), n);
                }
                offset += n;
            }
        }
    }
    Ok(())
}

// ─── f16 dispatch (widen→f32 SIMD→narrow) ───────────────────────────────────

fn dispatch_dense_f16(
    op: &dyn ElementwiseOp,
    input: &TensorView,
    output: &mut TensorMut,
) -> Result<()> {
    let len = numel(input.shape);

    // SAFETY: `dense_storage::<half::f16>` proved aligned, disjoint, nonempty
    // Host storage of `len` elements. Writing through `dst_ptr` avoids forming
    // `&mut [u16]` over potentially uninitialized `HostAllocator` outputs.
    let src_u16 = unsafe { std::slice::from_raw_parts(input.data_ptr::<u16>(), len) };
    let dst_ptr = output.data_ptr_mut::<u16>();

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // NEON widen/narrow path: process 4 f16 values at a time through f32 SIMD.
        // SAFETY: NEON is always available on aarch64 and buffers are disjoint.
        unsafe { elementwise_f16_neon_ptr(op, src_u16, dst_ptr) };
    }

    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if crate::dtype::f16c::available() {
            // SAFETY: `available()` confirmed `f16c` + `avx2` and buffers are disjoint.
            unsafe { elementwise_f16_f16c_ptr(op, src_u16, dst_ptr) };
            return Ok(());
        }
        // Scalar widen/narrow fallback.
        for (i, &s) in src_u16.iter().enumerate() {
            #[cfg(miri)]
            let v = half::f16::from_bits(s).to_f32_const();
            #[cfg(not(miri))]
            let v = half::f16::from_bits(s).to_f32();
            let r = op.apply_f32_scalar(v);
            #[cfg(miri)]
            let bits = half::f16::from_f32_const(r).to_bits();
            #[cfg(not(miri))]
            let bits = half::f16::from_f32(r).to_bits();
            // SAFETY: `dst_ptr` covers `len` aligned writable `u16` slots.
            unsafe { dst_ptr.add(i).write(bits) };
        }
    }

    Ok(())
}

/// Number of elements converted per staging pass.
///
/// Two `f32` staging buffers of this length are stack-allocated per call
/// (8 KiB of buffer payload at 1024), independent of tensor size. This keeps
/// the existing vector-conversion staging limit when reusing it for in-place
/// processing; it is a bounded resource policy, not a cross-device timing claim.
const HALF_STAGE_CHUNK: usize = 1024;

/// Widen a complete chunk before any store to its single mutable slice.
/// Conversion closures reborrow the chunk sequentially; no aliased pair of
/// input/output slices is ever passed to the existing disjoint primitives.
fn staged_half_in_place(
    op: &dyn ElementwiseOp,
    values: &mut [u16],
    widen: impl Fn(&[u16], &mut [f32]),
    narrow: impl Fn(&[f32], &mut [u16]),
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

fn f16_in_place(op: &dyn ElementwiseOp, values: &mut [u16]) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // Preserve the existing 16/4/scalar NEON grouping. The tiny source
        // snapshot is disjoint from each mutable output chunk and lives only
        // on the stack; SIMD conversion/arithmetic remains the existing code.
        let mut source = [0u16; 16];
        for chunk in values.chunks_mut(source.len()) {
            let len = chunk.len();
            source[..len].copy_from_slice(chunk);
            // SAFETY: NEON is available and the equally sized slices are disjoint.
            unsafe { elementwise_f16_neon_ptr(op, &source[..len], chunk.as_mut_ptr()) };
        }
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if crate::dtype::f16c::available() {
            staged_half_in_place(
                op,
                values,
                |src, dst| {
                    // SAFETY: runtime gating proved f16c/avx2; staging supplies
                    // equally sized disjoint input and output slices.
                    unsafe { crate::dtype::f16c::widen(src, dst) }
                },
                |src, dst| {
                    // SAFETY: the same gate and chunk-size proof apply.
                    unsafe { crate::dtype::f16c::narrow_ptr(src, dst.as_mut_ptr()) }
                },
            );
            return;
        }
        for value in values {
            #[cfg(miri)]
            let v = half::f16::from_bits(*value).to_f32_const();
            #[cfg(not(miri))]
            let v = half::f16::from_bits(*value).to_f32();
            let r = op.apply_f32_scalar(v);
            #[cfg(miri)]
            {
                *value = half::f16::from_f32_const(r).to_bits();
            }
            #[cfg(not(miri))]
            {
                *value = half::f16::from_f32(r).to_bits();
            }
        }
    }
}

fn bf16_in_place(op: &dyn ElementwiseOp, values: &mut [u16]) {
    staged_half_in_place(
        op,
        values,
        crate::dtype::widen_bf16_slice_quieting_into,
        crate::dtype::narrow_bf16_slice_into,
    );
}

/// x86 f16 path: F16C widen 8 f16→f32, apply the op's f32 bulk kernel, F16C
/// narrow back through raw pointers, in `HALF_STAGE_CHUNK`-element passes.
///
/// # Safety
/// The running CPU must support `f16c` + `avx2`; `dst` must point to `src.len()`
/// aligned, writable `u16` slots disjoint from `src`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn elementwise_f16_f16c_ptr(op: &dyn ElementwiseOp, src: &[u16], dst: *mut u16) {
    let mut widened = [0.0f32; HALF_STAGE_CHUNK];
    let mut applied = [0.0f32; HALF_STAGE_CHUNK];
    let mut offset = 0usize;
    for src_chunk in src.chunks(HALF_STAGE_CHUNK) {
        let len = src_chunk.len();
        // SAFETY: caller guarantees f16c+avx2; the slices are equal length.
        unsafe { crate::dtype::f16c::widen(src_chunk, &mut widened[..len]) };
        op.apply_f32_bulk(&widened[..len], &mut applied[..len]);
        // SAFETY: caller guarantees `dst.add(offset)` has `len` aligned writable slots.
        unsafe { crate::dtype::f16c::narrow_ptr(&applied[..len], dst.add(offset)) };
        offset += len;
    }
}

/// NEON f16 path: widen 4 f16→f32, apply op, narrow 4 f32→f16 into raw `dst`.
/// Uses `vcvt_f32_f16` / `vcvt_f16_f32` which are available on ALL aarch64.
///
/// # Safety
/// `dst` must point to `src.len()` aligned, writable `u16` slots disjoint from `src`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
unsafe fn elementwise_f16_neon_ptr(op: &dyn ElementwiseOp, src: &[u16], dst: *mut u16) {
    use std::arch::aarch64::*;

    let n = src.len();
    let mut i = 0usize;

    // Process 16 f16 values per iteration (4×4 f32 vectors).
    let bulk_end = n & !15;
    while i < bulk_end {
        unsafe {
            let h0 = vld1_u16(src.as_ptr().add(i));
            let h1 = vld1_u16(src.as_ptr().add(i + 4));
            let h2 = vld1_u16(src.as_ptr().add(i + 8));
            let h3 = vld1_u16(src.as_ptr().add(i + 12));

            let f0 = vcvt_f32_f16(vreinterpret_f16_u16(h0));
            let f1 = vcvt_f32_f16(vreinterpret_f16_u16(h1));
            let f2 = vcvt_f32_f16(vreinterpret_f16_u16(h2));
            let f3 = vcvt_f32_f16(vreinterpret_f16_u16(h3));

            let mut src_buf = [0.0f32; 16];
            let mut dst_buf = [0.0f32; 16];
            vst1q_f32(src_buf.as_mut_ptr(), f0);
            vst1q_f32(src_buf.as_mut_ptr().add(4), f1);
            vst1q_f32(src_buf.as_mut_ptr().add(8), f2);
            vst1q_f32(src_buf.as_mut_ptr().add(12), f3);

            op.apply_f32_bulk(&src_buf, &mut dst_buf);

            let r0 = vcvt_f16_f32(vld1q_f32(dst_buf.as_ptr()));
            let r1 = vcvt_f16_f32(vld1q_f32(dst_buf.as_ptr().add(4)));
            let r2 = vcvt_f16_f32(vld1q_f32(dst_buf.as_ptr().add(8)));
            let r3 = vcvt_f16_f32(vld1q_f32(dst_buf.as_ptr().add(12)));

            vst1_u16(dst.add(i), vreinterpret_u16_f16(r0));
            vst1_u16(dst.add(i + 4), vreinterpret_u16_f16(r1));
            vst1_u16(dst.add(i + 8), vreinterpret_u16_f16(r2));
            vst1_u16(dst.add(i + 12), vreinterpret_u16_f16(r3));
        }

        i += 16;
    }

    // Tail: 4 at a time.
    while i + 4 <= n {
        unsafe {
            let h = vld1_u16(src.as_ptr().add(i));
            let f = vcvt_f32_f16(vreinterpret_f16_u16(h));
            let mut src_buf = [0.0f32; 4];
            let mut dst_buf = [0.0f32; 4];
            vst1q_f32(src_buf.as_mut_ptr(), f);
            op.apply_f32_bulk(&src_buf, &mut dst_buf);
            let r = vcvt_f16_f32(vld1q_f32(dst_buf.as_ptr()));
            vst1_u16(dst.add(i), vreinterpret_u16_f16(r));
        }
        i += 4;
    }

    // Scalar tail.
    while i < n {
        unsafe {
            let v = half::f16::from_bits(*src.get_unchecked(i)).to_f32();
            let r = op.apply_f32_scalar(v);
            dst.add(i).write(half::f16::from_f32(r).to_bits());
        }
        i += 1;
    }
}

// ─── bf16 dispatch (chunked widen→f32 SIMD→narrow, zero heap allocation) ────

/// Apply `op` to contiguous `bf16` slices in `HALF_STAGE_CHUNK`-sized stack
/// buffers, widening with sNaN quieting and narrowing with IEEE RNE.
///
/// # Safety
/// `dst` must point to `src.len()` aligned, writable `u16` slots (may be
/// uninitialized) disjoint from `src`.
unsafe fn elementwise_bf16_staged_ptr(op: &dyn ElementwiseOp, src: &[u16], dst: *mut u16) {
    let mut widened = [0.0f32; HALF_STAGE_CHUNK];
    let mut applied = [0.0f32; HALF_STAGE_CHUNK];
    let mut offset = 0usize;
    for src_chunk in src.chunks(HALF_STAGE_CHUNK) {
        let chunk_len = src_chunk.len();
        crate::dtype::widen_bf16_slice_quieting_into(src_chunk, &mut widened[..chunk_len]);
        op.apply_f32_bulk(&widened[..chunk_len], &mut applied[..chunk_len]);
        // SAFETY: caller guarantees `dst.add(offset)` has `chunk_len` aligned
        // writable slots disjoint from `applied`.
        unsafe {
            crate::dtype::narrow_bf16_slice_into_ptr(&applied[..chunk_len], dst.add(offset));
        }
        offset += chunk_len;
    }
}

#[cfg(test)]
fn elementwise_bf16_staged(op: &dyn ElementwiseOp, src: &[u16], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len(), "bf16 staging needs equal lengths");
    // SAFETY: `src` and `dst` are disjoint equal-length slices.
    unsafe { elementwise_bf16_staged_ptr(op, src, dst.as_mut_ptr()) };
}

fn dispatch_dense_bf16(
    op: &dyn ElementwiseOp,
    input: &TensorView,
    output: &mut TensorMut,
) -> Result<()> {
    let len = numel(input.shape);

    // SAFETY: `dense_storage::<half::bf16>` already verified aligned, disjoint,
    // nonempty Host storage of `len` elements for both `input` and `output`.
    // Writing `output` through raw pointers avoids forming `&mut [u16]` over
    // potentially uninitialized `HostAllocator` output buffers.
    let src_u16 = unsafe { std::slice::from_raw_parts(input.data_ptr::<u16>(), len) };
    let dst_ptr = output.data_ptr_mut::<u16>();

    // SAFETY: `src_u16` and `dst_ptr` are verified disjoint aligned `len`-element buffers.
    unsafe { elementwise_bf16_staged_ptr(op, src_u16, dst_ptr) };

    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════════
// Relu operation
// ═══════════════════════════════════════════════════════════════════════════════

/// Relu: `max(0, x)` — NaN-propagating, uses `vmaxq_f32` (FMAX) on NEON.
pub struct ReluOp;

impl ElementwiseOp for ReluOp {
    fn apply_f32_bulk(&self, src: &[f32], dst: &mut [f32]) {
        relu_f32_simd(src, dst);
    }

    fn apply_f32_scalar(&self, x: f32) -> f32 {
        if x < 0.0 { 0.0 } else { x }
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Clip operation
// ═══════════════════════════════════════════════════════════════════════════════

/// Clip: `clamp(x, min, max)` — NaN-propagating, uses `vmaxq_f32`/`vminq_f32`.
pub struct ClipOp {
    pub minimum: f32,
    pub maximum: f32,
}

impl ElementwiseOp for ClipOp {
    fn apply_f32_bulk(&self, src: &[f32], dst: &mut [f32]) {
        clip_f32_simd(src, dst, self.minimum, self.maximum);
    }

    fn apply_f32_scalar(&self, x: f32) -> f32 {
        clamp_nan_propagating(x, self.minimum, self.maximum)
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// f32 SIMD implementations
// ═══════════════════════════════════════════════════════════════════════════════

fn relu_f32_simd(src: &[f32], dst: &mut [f32]) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        relu_f32_neon(src, dst);
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = if s < 0.0 { 0.0 } else { s };
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn relu_f32_neon(src: &[f32], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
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
            vst1q_f32(dst.as_mut_ptr().add(i), r0);
            vst1q_f32(dst.as_mut_ptr().add(i + 4), r1);
            vst1q_f32(dst.as_mut_ptr().add(i + 8), r2);
            vst1q_f32(dst.as_mut_ptr().add(i + 12), r3);
            i += 16;
        }
        while i + 4 <= n {
            let a = vld1q_f32(src.as_ptr().add(i));
            let r = vmaxq_f32(a, vzero);
            vst1q_f32(dst.as_mut_ptr().add(i), r);
            i += 4;
        }
        while i < n {
            let v = *src.get_unchecked(i);
            *dst.get_unchecked_mut(i) = if v < 0.0 { 0.0 } else { v };
            i += 1;
        }
    }
}

fn clip_f32_simd(src: &[f32], dst: &mut [f32], minimum: f32, maximum: f32) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        clip_f32_neon(src, dst, minimum, maximum);
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = clamp_nan_propagating(s, minimum, maximum);
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn clip_f32_neon(src: &[f32], dst: &mut [f32], minimum: f32, maximum: f32) {
    use std::arch::aarch64::*;
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    unsafe {
        let vmin = vdupq_n_f32(minimum);
        let vmax = vdupq_n_f32(maximum);
        let mut i = 0usize;
        let bulk_end = n & !15;
        while i < bulk_end {
            let a0 = vld1q_f32(src.as_ptr().add(i));
            let a1 = vld1q_f32(src.as_ptr().add(i + 4));
            let a2 = vld1q_f32(src.as_ptr().add(i + 8));
            let a3 = vld1q_f32(src.as_ptr().add(i + 12));
            let c0 = vminq_f32(vmaxq_f32(a0, vmin), vmax);
            let c1 = vminq_f32(vmaxq_f32(a1, vmin), vmax);
            let c2 = vminq_f32(vmaxq_f32(a2, vmin), vmax);
            let c3 = vminq_f32(vmaxq_f32(a3, vmin), vmax);
            vst1q_f32(dst.as_mut_ptr().add(i), c0);
            vst1q_f32(dst.as_mut_ptr().add(i + 4), c1);
            vst1q_f32(dst.as_mut_ptr().add(i + 8), c2);
            vst1q_f32(dst.as_mut_ptr().add(i + 12), c3);
            i += 16;
        }
        while i + 4 <= n {
            let a = vld1q_f32(src.as_ptr().add(i));
            let c = vminq_f32(vmaxq_f32(a, vmin), vmax);
            vst1q_f32(dst.as_mut_ptr().add(i), c);
            i += 4;
        }
        while i < n {
            *dst.get_unchecked_mut(i) =
                clamp_nan_propagating(*src.get_unchecked(i), minimum, maximum);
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
        for len in [1, 3, 4, 15, 16, 17, 63, 64, 65] {
            let src: Vec<f32> = (0..len).map(|i| (i as f32) - (len as f32 / 2.0)).collect();
            let mut dst = vec![0.0f32; len];
            op.apply_f32_bulk(&src, &mut dst);
            for (idx, (&s, &d)) in src.iter().zip(dst.iter()).enumerate() {
                let expected = clamp_nan_propagating(s, -2.0, 2.0);
                assert_eq!(expected.to_bits(), d.to_bits(), "len={len} idx={idx}");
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

        #[cfg(all(target_arch = "aarch64", not(miri)))]
        unsafe {
            elementwise_f16_neon_ptr(&op, &src, dst.as_mut_ptr());
        }
        #[cfg(not(all(target_arch = "aarch64", not(miri))))]
        {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                let v = f16_bits_to_f32_miri_safe(s);
                let r = op.apply_f32_scalar(v);
                *d = f32_to_f16_bits_miri_safe(r);
            }
        }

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

        #[cfg(all(target_arch = "aarch64", not(miri)))]
        unsafe {
            elementwise_f16_neon_ptr(&op, &src, dst.as_mut_ptr());
        }
        #[cfg(not(all(target_arch = "aarch64", not(miri))))]
        {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                let v = f16_bits_to_f32_miri_safe(s);
                let r = op.apply_f32_scalar(v);
                *d = f32_to_f16_bits_miri_safe(r);
            }
        }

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
        // SAFETY: guarded by the caller's `available()` check.
        unsafe { elementwise_f16_f16c_ptr(op, src, dst.as_mut_ptr()) };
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
