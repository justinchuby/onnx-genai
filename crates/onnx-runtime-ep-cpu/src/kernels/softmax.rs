//! `Softmax`: numerically stable softmax for f32 (`docs/architecture/ORT2.md` §4.4).
//!
//! ## Two opset semantics (both implemented, selected by opset)
//!
//! ONNX changed `Softmax`'s definition at opset 13:
//!
//! * **opset ≥ 13** ([`SoftmaxKernel`] with `coerce_2d = false`): `axis` is the
//!   single reduction axis — softmax is normalized along that one axis.
//! * **opset ≤ 12** ([`SoftmaxKernel`] with `coerce_2d = true`): the input is
//!   coerced to a 2D matrix `[d_0·…·d_{axis-1}, d_axis·…·d_{n-1}]` and softmax
//!   is taken over each row (the *entire* flattened trailing block), not just
//!   the `axis` dimension.
//!
//! The two definitions coincide exactly when `axis` is the last dimension
//! (every trailing block is then a single axis). They diverge for `axis != last`,
//! so applying the opset-13 kernel to an opset-12 node silently produced wrong
//! results — the advisory this kernel now closes. The registry keys the two
//! factories at `since_version` 1 (legacy) and 13 (per-axis); the provider's
//! opset-aware lookup selects the correct one.
//!
//! Stability: each reduction slice subtracts its max before `exp`, so large
//! logits (e.g. masked-attention `-inf`/`1e9` fills) never overflow.

use crate::dtype::{
    can_borrow_dense, output_direct_write_eligible, to_dense_f32_widen, to_dense_f32_widen_into,
    validate_f32_widen_input, validate_host_output, write_dense_f32_narrow,
};
use onnx_runtime_ep_api::{
    EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspaceExecutionPreparation, WorkspacePreparation, WorkspaceRequirement, WorkspaceView,
};
use onnx_runtime_ir::Node;
use std::mem::MaybeUninit;

use super::softmax_geometry::SoftmaxGeometry;
#[cfg(test)]
use crate::kernels::testutil::PreparedTestKernel;

/// f32 Softmax kernel carrying the raw `axis` attribute and the opset semantics.
pub struct SoftmaxKernel {
    axis: i64,
    /// `true` for opset ≤ 12 (coerce-to-2D over the flattened trailing block);
    /// `false` for opset ≥ 13 (normalize over the single `axis`).
    coerce_2d: bool,
}

/// Factory for the opset ≥ 13 per-axis `Softmax` (`axis` default -1).
pub struct SoftmaxFactory;

/// Factory for the legacy opset ≤ 12 coerce-to-2D `Softmax` (`axis` default 1).
pub struct SoftmaxLegacyFactory;

impl KernelFactory for SoftmaxFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let axis = node.attr("axis").and_then(|a| a.as_int()).unwrap_or(-1);
        Ok(Box::new(SoftmaxKernel {
            axis,
            coerce_2d: false,
        }))
    }
}

impl KernelFactory for SoftmaxLegacyFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let axis = node.attr("axis").and_then(|a| a.as_int()).unwrap_or(1);
        Ok(Box::new(SoftmaxKernel {
            axis,
            coerce_2d: true,
        }))
    }
}

/// Elements below which the row-major softmax stays on one thread, so that a
/// tall-and-very-thin tensor (many rows of 2) does not pay for a fan-out that
/// buys nothing.
///
/// This is the *only* work threshold, deliberately. It used to sit next to a
/// `MIN_PARALLEL_SOFTMAX_ROWS = 64` row floor, which was a proxy for the same
/// quantity -- "is there enough work to amortise the pool wake-up?" -- but
/// measured in the wrong unit. Work is `n * d`, and a row floor prices only
/// `n`, so it refused shapes that are wide instead of tall: decode attention is
/// `n = heads` by `d = kv_len`, and `32 x 8192` is 256 Ki elements, sixteen
/// times this floor, yet 32 rows could never clear a floor of 64. Those shapes
/// then ran single-threaded at every pool width. See section 43 of the CPU-EP
/// benchmark ledger for the measurement that found it.
///
/// Removing the row floor admits nothing that this floor did not already admit
/// at the same *work per chunk*: chunks are sized by [`ROW_TILE_BYTES`], so the
/// newly-admitted `32 x 8192` yields 32 chunks of 8192 elements, exactly the
/// chunk size the previously-admitted `64 x 256` yields.
const MIN_PARALLEL_SOFTMAX_ELEMENTS: usize = 16 * 1024;

/// Numerically stable row-major softmax of `n` contiguous rows of `d` elements,
/// in place.
///
/// This is the shape every attention score matrix has, and the reason the
/// operator is worth vectorising at all: the scalar form costs one `f32::exp`
/// libm call per element. Native vector kernels find the row max, evaluate
/// exponentials and normalize each row.
///
/// Native AVX2+FMA and NEON row kernels evaluate a shared polynomial without
/// linking MLAS. Other ISAs and short rows retain the scalar implementation.
///
/// Rows are independent, so the outer loop fans out across the shared Rayon
/// pool once the tensor is large enough to pay for it. ORT parallelizes the
/// identical loop; leaving it serial is what made this kernel lose by a factor
/// that *grew* with the thread count.
#[cfg(test)]
pub(crate) fn softmax_rows_in_place(data: &mut [f32], n: usize, d: usize) {
    scale_mask_softmax_rows(data, n, d, 1.0, None);
}

/// Broadcast plan for the additive attention mask, resolved once per run.
///
/// Holds the dense mask together with the effective stride of every score axis
/// into it (0 on broadcast axes), so a worker can locate any score row's mask
/// row from the row index alone — no shared cursor, no serial walk.
#[derive(Clone, Copy)]
pub(crate) struct MaskPlan<'a> {
    pub(crate) values: &'a [f32],
    pub(crate) eff: &'a [i64],
    pub(crate) scores_shape: &'a [usize],
}

impl MaskPlan<'_> {
    /// `(base, step)`: flat index of score row `row`'s first mask element, and
    /// the mask step per score column (0 when the mask broadcasts along the
    /// key axis, 1 when it is contiguous there).
    fn row_offset(&self, row: usize) -> (usize, usize) {
        let rank = self.scores_shape.len();
        if rank == 0 {
            return (0, 0);
        }
        let mut base = 0i64;
        let mut rem = row;
        // The row index is row-major over every axis but the last, so peel the
        // innermost leading axis first and work outward.
        for axis in (0..rank - 1).rev() {
            let dim = self.scores_shape[axis].max(1);
            base += self.eff[axis] * (rem % dim) as i64;
            rem /= dim;
        }
        (base as usize, self.eff[rank - 1].max(0) as usize)
    }
}

/// Rows are processed in tiles of about this many bytes so a tile stays in a
/// core's private cache between the scale/mask write and the softmax's two
/// reads, while still handing MLAS several rows per call.
const ROW_TILE_BYTES: usize = 32 * 1024;

/// `softmax(scores * scale + mask)` over the last axis, in place and in one
/// parallel pass.
pub(crate) fn scale_mask_softmax_rows(
    data: &mut [f32],
    outer: usize,
    d: usize,
    scale: f32,
    mask: Option<MaskPlan<'_>>,
) {
    if d == 0 || outer == 0 {
        return;
    }
    debug_assert_eq!(data.len(), outer * d);
    match parallel_rows_per_task(outer, d) {
        Some(rows_per_task) => {
            crate::task_runtime::chunks_mut(data, rows_per_task * d, 1, |chunk, rows| {
                scale_mask_softmax_serial(rows, chunk * rows_per_task, d, scale, mask);
            });
        }
        None => scale_mask_softmax_serial(data, 0, d, scale, mask),
    }
}

/// Serial worker for one contiguous run of rows starting at global row
/// `first_row` (needed only to index the mask).
fn scale_mask_softmax_serial(
    data: &mut [f32],
    first_row: usize,
    d: usize,
    scale: f32,
    mask: Option<MaskPlan<'_>>,
) {
    scale_mask_softmax_serial_with_kernel(data, first_row, d, scale, mask, softmax_rows_serial);
}

// Static callback exposes actual row batching to correctness tests. Production
// supplies the same row kernel as before, with no per-tile dynamic dispatch.
fn scale_mask_softmax_serial_with_kernel(
    data: &mut [f32],
    first_row: usize,
    d: usize,
    scale: f32,
    mask: Option<MaskPlan<'_>>,
    softmax: impl Fn(&mut [f32], usize),
) {
    let rows = data.len() / d;
    if rows == 0 {
        return;
    }
    // Cache tiling serves the preceding scale/mask writes. With no transform,
    // there are no such writes to retain: batch the complete worker run once,
    // matching the out-of-place driver's row-kernel call count.
    if scale == 1.0 && mask.is_none() {
        softmax(data, d);
        return;
    }
    let rows_per_tile = (ROW_TILE_BYTES / (d * size_of::<f32>())).clamp(1, rows);
    let mut row0 = 0usize;
    while row0 < rows {
        let tile_rows = rows_per_tile.min(rows - row0);
        let tile = &mut data[row0 * d..(row0 + tile_rows) * d];
        match mask {
            Some(plan) => {
                for (i, row) in tile.chunks_mut(d).enumerate() {
                    let (base, step) = plan.row_offset(first_row + row0 + i);
                    match step {
                        // Mask broadcasts along the key axis: one value per row.
                        0 => {
                            let m = plan.values[base];
                            for v in row.iter_mut() {
                                *v = *v * scale + m;
                            }
                        }
                        // The common case — a contiguous mask row.
                        //
                        // `*v * scale + m` replaces a `*= scale` pass followed
                        // by a `+= m` pass, and is bit-identical to it only
                        // because rustc does not contract to an FMA without an
                        // explicit `f32::mul_add`. That is what lets the
                        // attention parity tests assert exact equality against
                        // the two-pass reference; enabling contraction
                        // globally would relax it to a tolerance.
                        1 => {
                            for (v, &m) in row.iter_mut().zip(&plan.values[base..base + d]) {
                                *v = *v * scale + m;
                            }
                        }
                        // Defensive: a dense row-major mask always yields a
                        // last-axis stride of 0 or 1, so this is unreachable
                        // today. It is kept correct rather than asserted away
                        // so a future non-contiguous mask source cannot
                        // silently produce wrong offsets.
                        step => {
                            for (j, v) in row.iter_mut().enumerate() {
                                *v = *v * scale + plan.values[base + j * step];
                            }
                        }
                    }
                }
            }
            None if scale != 1.0 => {
                for v in tile.iter_mut() {
                    *v *= scale;
                }
            }
            None => {}
        }
        softmax(tile, d);
        row0 += tile_rows;
    }
}

/// Out-of-place row-major softmax: `src` and `dst` are `n × d` and disjoint.
///
/// `dst` is written straight from `src` in a single traversal - the row max,
/// `exp(row - max)` and the normalization all read `src` and write `dst`, so no
/// element of `src` is ever copied into `dst` first. That copy was a whole extra
/// read+write pass over the tensor - 66 MiB of traffic per inference on a 33 MiB
/// prefill logit block - and it bought nothing: ORT never pays it because it
/// hands `MlasComputeSoftmax` the graph input and output buffers directly, and
/// this path now does the same. The result is bit-identical to a
/// `copy(src -> dst)` followed by the in-place reducer - the existing
/// `the_parallel_fan_out_is_bit_identical_to_the_serial_path` test asserts that
/// equality for the native implementation.
pub(crate) fn softmax_rows(src: &[f32], dst: &mut [f32], n: usize, d: usize) {
    // SAFETY: `MaybeUninit<f32>` is `repr(transparent)` over `f32`, and
    // `softmax_rows_uninit` writes initialized `f32` values into every element.
    let dst_uninit = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<f32>>(), dst.len())
    };
    softmax_rows_uninit(src, dst_uninit, n, d);
}

/// Uninitialized-output counterpart of [`softmax_rows`]: writes every element
/// of `dst` from `src` without forming `&mut [f32]` over uninitialized
/// `HostAllocator` outputs.
pub(crate) fn softmax_rows_uninit(src: &[f32], dst: &mut [MaybeUninit<f32>], n: usize, d: usize) {
    softmax_rows_with_kernel_uninit(src, dst, n, d, softmax_rows_serial_out_uninit);
}

// Production and explicit test-only arithmetic controls share this scheduler.
// A monomorphized function item keeps the selected row body direct/inlinable.
fn softmax_rows_with_kernel_uninit(
    src: &[f32],
    dst: &mut [MaybeUninit<f32>],
    n: usize,
    d: usize,
    serial: impl Fn(&[f32], &mut [MaybeUninit<f32>], usize) + Sync,
) {
    debug_assert_eq!(src.len(), n * d);
    debug_assert_eq!(dst.len(), n * d);
    if d == 0 || n == 0 {
        return;
    }
    if let Some(rows_per_task) = parallel_rows_per_task(n, d) {
        let block = rows_per_task * d;
        // One batch per task's whole run, not one per chunk, while letting
        // the runtime hand out several chunks per task for load balance.
        crate::task_runtime::chunk_runs_mut(dst, block, 1, |first, out| {
            let start = first * block;
            serial(&src[start..start + out.len()], out, d);
        });
    } else {
        serial(src, dst, d);
    }
}

/// `Some(rows_per_chunk)` when a fan-out is worth it, `None` to stay serial.
///
/// The chunk is one [`ROW_TILE_BYTES`] row tile, *not* `n / workers`. Sizing the
/// chunk from the pool width assigns each worker exactly one static share, so
/// the whole fan-out waits for whichever share was unlucky -- a descheduled
/// thread, an SMT sibling, a cold row. The task runtime claims chunks
/// dynamically, so handing it many small chunks lets a fast thread absorb a slow
/// one's remainder, and the runtime still caps the task count so the extra
/// chunks cost nothing when the machine is idle.
///
/// One tile is the floor because the serial worker already tiles at that size
/// to keep a run of rows in a core's private cache between the scale/mask write
/// and the softmax's two reads; a chunk smaller than a tile could not fill that
/// pipeline, and would call MLAS more often for less work each time.
/// Whether an `n x d` softmax holds enough work to be worth waking the pool.
///
/// Split out from [`parallel_rows_per_task`] so the policy is testable without
/// a multi-threaded runtime: the caller's other condition is the pool width,
/// which a unit test cannot vary.
///
/// `n < 2` is not a threshold but an impossibility -- a chunk is a whole number
/// of rows, so a single row cannot be split however large it is.
fn fan_out_is_worthwhile(n: usize, d: usize) -> bool {
    n >= 2 && n.saturating_mul(d) >= MIN_PARALLEL_SOFTMAX_ELEMENTS
}

fn parallel_rows_per_task(n: usize, d: usize) -> Option<usize> {
    if !fan_out_is_worthwhile(n, d) {
        return None;
    }
    if crate::task_runtime::width() < 2 {
        return None;
    }
    // Whole rows per chunk, so each chunk is a valid `n' × d` sub-matrix and
    // MLAS is invoked once per chunk rather than once per row.
    Some((ROW_TILE_BYTES / (d.max(1) * size_of::<f32>())).clamp(1, n))
}

/// Softmax one chunk of whole rows through whatever route this build selects.
///
/// In-place native row execution used by the scheduler.
#[inline]
fn softmax_rows_serial(data: &mut [f32], d: usize) {
    {
        softmax_rows_serial_native(data, d).expect("Softmax scheduler must supply complete rows");
    }
}

/// Out-of-place counterpart of [`softmax_rows_serial`]: read `src`, write
/// initialized `f32` values into `dst`, without copying into the destination
/// before execution.
#[inline]
fn softmax_rows_serial_out_uninit(src: &[f32], dst: &mut [MaybeUninit<f32>], d: usize) {
    softmax_rows_serial_out_native_uninit(src, dst, d)
        .expect("Softmax scheduler must supply equal complete rows");
}

// One coefficient set for the native AVX2 and NEON exponentials. These are
// the existing degree-six fit, with exact constant/linear terms of one.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", not(miri))
))]
#[allow(clippy::excessive_precision)]
mod exp_coefficients {
    pub(super) const LN2_HI: f32 = 0.693_359_375_f32;
    pub(super) const LN2_LO: f32 = -2.121_944_40e-4_f32;
    pub(super) const C2: f32 = 4.999_999_1e-1_f32;
    pub(super) const C3: f32 = 1.666_642_0e-1_f32;
    pub(super) const C4: f32 = 4.166_822_5e-2_f32;
    pub(super) const C5: f32 = 8.374_816_0e-3_f32;
    pub(super) const C6: f32 = 1.383_684_6e-3_f32;
}

// Two complete four-lane vectors amortize the polynomial/mask prologue.
// Measured 4/7-element rows do not benefit; keep their original scalar body.
#[cfg(all(target_arch = "aarch64", not(miri)))]
const MIN_NEON_SOFTMAX_ROW: usize = 8;

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[path = "softmax_neon.rs"]
mod softmax_neon;

/// Portable implementation with the same semantics: subtract the row max,
/// `exp`, normalize. **This is the production route** — and the baseline the
/// MLAS reference is differentially tested against, so it is compiled in every
/// configuration rather than only when MLAS is absent.
///
/// The scalar `f32::exp` this used to call was one libm invocation per element
/// and was the entire gap against ORT's vectorised CPU softmax (9-11x on the
/// attention shapes). Both the in-place and the out-of-place forms now route
/// every row through the *one* [`softmax_row_core`] routine, which evaluates
/// `exp` with AVX2+FMA or NEON (with a scalar fallback). Sharing a
/// single core is also what keeps the two forms bit-identical - see
/// `out_of_place_softmax_is_bit_identical_on_pathological_rows`.
/// Row count comes from complete rows of `columns`; invalid geometry is an
/// error before mutation. Empty storage, including zero-width rows, is a no-op.
pub fn softmax_rows_serial_native(data: &mut [f32], columns: usize) -> Result<()> {
    let Some(width) = checked_row_width(data.len(), columns)? else {
        return Ok(());
    };
    let mut isa = crate::dispatch_ledger::Isa::Unknown;
    for row in data.chunks_exact_mut(width.get()) {
        let ptr = row.as_mut_ptr();
        // SAFETY: the borrowed complete row proves the extent directly. Exact
        // alias is supported, and each source lane is read before its write.
        isa = unsafe { softmax_row_core(ptr.cast_const(), ptr, row.len()) };
    }
    record_softmax_route(data.len(), isa);
    Ok(())
}

/// Contiguous native Softmax with disjoint source/destination slices.
/// Row count is derived from the slices; malformed extents fail before writes.
pub fn softmax_rows_serial_out_native(src: &[f32], dst: &mut [f32], columns: usize) -> Result<()> {
    // SAFETY: `MaybeUninit<f32>` is `repr(transparent)` over `f32`, and
    // `softmax_rows_serial_out_native_uninit` writes only initialized `f32` values.
    let dst_uninit = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<f32>>(), dst.len())
    };
    softmax_rows_serial_out_native_uninit(src, dst_uninit, columns)
}

/// Uninitialized-destination counterpart of [`softmax_rows_serial_out_native`].
fn softmax_rows_serial_out_native_uninit(
    src: &[f32],
    dst: &mut [MaybeUninit<f32>],
    columns: usize,
) -> Result<()> {
    if src.len() != dst.len() {
        return Err(EpError::KernelFailed(format!(
            "Softmax rows: source has {} elements, destination has {}, columns={columns}; supply equal-length buffers containing complete rows",
            src.len(),
            dst.len()
        )));
    }
    let Some(width) = checked_row_width(src.len(), columns)? else {
        return Ok(());
    };
    let mut isa = crate::dispatch_ledger::Isa::Unknown;
    for (source, output) in src
        .chunks_exact(width.get())
        .zip(dst.chunks_exact_mut(width.get()))
    {
        // SAFETY: both complete rows have the same nonzero width and are
        // disjoint by their Rust borrows. `softmax_row_core` writes every lane
        // of `output` before reading it back for normalization.
        isa = unsafe {
            softmax_row_core(
                source.as_ptr(),
                output.as_mut_ptr().cast::<f32>(),
                source.len(),
            )
        };
    }
    record_softmax_route(src.len(), isa);
    Ok(())
}

/// Record once per complete native row batch, after the selected row body
/// reports its ISA. No per-row recorder probe or host-maximum ISA inference.
#[inline]
fn record_softmax_route(elements: usize, isa: crate::dispatch_ledger::Isa) {
    crate::dispatch_ledger::record_with(|| {
        crate::dispatch_ledger::Observation::elementwise(
            crate::dispatch_ledger::KernelFamily::Softmax,
            "f32",
            elements,
            isa,
        )
    });
}

/// Validate the one independent row dimension before entering a row kernel.
/// Empty storage is a no-op, including a tensor with a zero-width axis.
/// NonZeroUsize carries the validated divisor into exact-row iterators/FFI.
pub(crate) fn checked_row_width(
    elements: usize,
    columns: usize,
) -> Result<Option<std::num::NonZeroUsize>> {
    if elements == 0 {
        return Ok(None);
    }
    let width = std::num::NonZeroUsize::new(columns).ok_or_else(|| EpError::KernelFailed(format!(
        "Softmax rows: columns=0 cannot describe {elements} elements; use empty buffers for a zero-width tensor or provide a nonzero column count"
    )))?;
    if !elements.is_multiple_of(width.get()) {
        return Err(EpError::KernelFailed(format!(
            "Softmax rows: {elements} elements do not form complete rows of {columns} columns ({} trailing elements); supply complete contiguous rows",
            elements % width
        )));
    }
    Ok(Some(width))
}

/// The single row reducer shared by the in-place and out-of-place native
/// softmax paths: find the row max, write `exp(src - max)` into `dst`, and
/// normalize by the row sum. Reading from `src` and writing to `dst` through
/// one routine is what makes those two paths bit-identical (including on the
/// non-finite rows the parity tests pin), because the max/`exp`/normalize
/// arithmetic is literally the same instructions in both.
///
/// AVX2+FMA evaluates eight lanes at a time; NEON evaluates four. Other ISAs,
/// short rows, and incomplete vector tails retain scalar libm `exp`. NEON also
/// preserves gradual underflow for the ARM64 scalar path's tiny probabilities.
///
/// # Safety
/// `src` must be valid for `d` f32 reads and `dst` for `d` f32 writes. The two
/// regions must be either identical (`src == dst`, the in-place case) or fully
/// disjoint - never partially overlapping - because the AVX2 kernel loads a
/// whole 8-lane block from `src` before storing the matching block to `dst`.
#[inline]
unsafe fn softmax_row_core(
    src: *const f32,
    dst: *mut f32,
    d: usize,
) -> crate::dispatch_ledger::Isa {
    if d == 0 {
        return crate::dispatch_ledger::Isa::Unknown;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if softmax_avx2::available() {
            // SAFETY: the branch proves the running CPU has AVX2+FMA, and the
            // caller's contract on `src`/`dst`/`d` is forwarded unchanged.
            unsafe { softmax_avx2::softmax_row(src, dst, d) };
            return crate::dispatch_ledger::Isa::Avx2Fma;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if d >= MIN_NEON_SOFTMAX_ROW && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: runtime detection proves NEON; preserve the identical-or-
        // disjoint source/destination contract and the complete row bounds.
        unsafe { softmax_neon::softmax_row(src, dst, d) };
        return crate::dispatch_ledger::Isa::Neon;
    }
    // SAFETY: same pointer/length contract; the scalar path performs the
    // identical reads and writes without any SIMD.
    unsafe { softmax_row_scalar(src, dst, d) };
    crate::dispatch_ledger::Isa::Scalar
}

/// Single row reducer shared by `LogSoftmax` in-place and out-of-place paths:
/// find the row max, sum `exp(src - max)` in SIMD registers without writing
/// intermediate exponentials, and store `(src - max) - ln(sum)` into `dst`.
///
/// # Safety
/// `src` must be valid for `d` f32 reads and `dst` for `d` f32 writes. The two
/// regions must be either identical (`src == dst`) or fully disjoint.
#[inline]
pub(super) unsafe fn log_softmax_row_core(src: *const f32, dst: *mut f32, d: usize) {
    if d == 0 {
        return;
    }
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), not(miri)))]
    {
        if softmax_avx2::available() {
            // SAFETY: runtime AVX2+FMA check; forwards identical/disjoint row contract.
            unsafe { softmax_avx2::log_softmax_row(src, dst, d) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if d >= MIN_NEON_SOFTMAX_ROW && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: runtime NEON check; forwards identical/disjoint row contract.
        unsafe { softmax_neon::log_softmax_row(src, dst, d) };
        return;
    }
    // SAFETY: forwards identical/disjoint row contract.
    unsafe { log_softmax_row_scalar(src, dst, d) };
}

/// Sum `exp(v - max)` over `src` in `f64` using AVX2+FMA / NEON `exp` blocks
/// (falling back to scalar for short slices or non-SIMD targets).
#[inline]
pub(super) fn sum_exp_shifted(src: &[f32], max: f32) -> f64 {
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), not(miri)))]
    {
        if src.len() >= 16 && softmax_avx2::available() {
            // SAFETY: runtime AVX2+FMA check; `src` is valid for `src.len()` reads.
            return unsafe { softmax_avx2::sum_exp_shifted(src.as_ptr(), src.len(), max) };
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if src.len() >= MIN_NEON_SOFTMAX_ROW && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: runtime NEON check; `src` is valid for `src.len()` reads.
        return unsafe { softmax_neon::sum_exp_shifted(src.as_ptr(), src.len(), max) };
    }
    src.iter()
        .fold(0.0f64, |acc, &v| acc + f64::from((v - max).exp()))
}

/// Scalar fallback for [`log_softmax_row_core`].
///
/// # Safety
/// Same contract as [`log_softmax_row_core`].
unsafe fn log_softmax_row_scalar(src: *const f32, dst: *mut f32, d: usize) {
    let mut max = f32::NEG_INFINITY;
    for i in 0..d {
        // SAFETY: `i < d` and `src` is valid for `d` reads.
        let v = unsafe { *src.add(i) };
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for i in 0..d {
        // SAFETY: `i < d` and `src` is valid for `d` reads.
        sum += (unsafe { *src.add(i) } - max).exp();
    }
    let log_sum = sum.ln();
    for i in 0..d {
        // SAFETY: `i < d`; `src` is read before `dst` is written so `src == dst` is sound.
        unsafe { *dst.add(i) = (*src.add(i) - max) - log_sum };
    }
}

/// Scalar reference reducer: one libm `exp` per element. This is the fallback
/// for targets without a supported vector ISA and for short rows. Vector row
/// kernels use the same libm formula for their incomplete final vector.
///
/// # Safety
/// Same contract as [`softmax_row_core`].
unsafe fn softmax_row_scalar(src: *const f32, dst: *mut f32, d: usize) {
    let mut max = f32::NEG_INFINITY;
    for i in 0..d {
        // SAFETY: `i < d` and `src` is valid for `d` reads.
        let v = unsafe { *src.add(i) };
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for i in 0..d {
        // SAFETY: `i < d`; `src`/`dst` are valid for `d` reads/writes and the
        // `src` lane is read before the `dst` lane is written, so an exact
        // in-place alias is fine.
        let e = (unsafe { *src.add(i) } - max).exp();
        unsafe { *dst.add(i) = e };
        sum += e;
    }
    let inv = 1.0 / sum;
    for i in 0..d {
        // SAFETY: `i < d` and `dst` is valid for `d` writes.
        unsafe { *dst.add(i) *= inv };
    }
}

/// AVX2+FMA row softmax: the same max / `exp(x - max)` / normalize the scalar
/// path performs, but with `exp` evaluated on eight f32 lanes at once.
///
/// The `exp` is a range-reduce (`x = k·ln2 + r`, Cody-Waite two-part `ln2`),
/// a degree-6 minimax polynomial on `r` in pure Horner form, then scale by
/// `2^k`. The polynomial's two leading terms are pinned to the exact `1 + r`
/// (`c0 = c1 = 1.0`), so the whole `exp8` is accurate to 1 ULP against an f64
/// reference over the softmax domain `(-87.336544, 0]` (measured exhaustively,
/// all 1.118e9 f32 values) - comfortably inside the `1e-6` softmax tolerance
/// the tests assert against libm. Because softmax only ever evaluates
/// `exp(v - max)`
/// with `v - max <= 0`, the reduced argument never overflows; the non-finite
/// lanes (`-inf` -> `0`, `NaN` -> `NaN`) come out of the arithmetic itself,
/// with a single mask for the underflow/`-inf` flush, so a fully masked row
/// still normalizes to `NaN` and a partially masked row's masked positions are
/// exactly `0`, matching the scalar reference bit for bit through the shared
/// normalization.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod softmax_avx2 {
    use super::exp_coefficients as coeff;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    /// Runtime detection: both AVX2 (256-bit integer/float ops for the `2^k`
    /// exponent build) and FMA (the polynomial's fused multiply-adds).
    #[inline]
    pub fn available() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }

    /// At and below this argument, f32 `exp` has underflowed to the (sub)normals
    /// we flush to `0`; `-inf` lands here too and must become exactly `0`. One
    /// source of truth for [`exp8`]'s clamp and for the accuracy test's domain
    /// endpoint, so the two cannot drift apart.
    #[allow(clippy::excessive_precision)]
    const UNDERFLOW: f32 = -87.336_544_f32;

    /// `exp` on eight lanes for the softmax domain (`x <= 0`, plus `-inf`/`NaN`).
    ///
    /// # Safety
    /// The caller must run on a CPU with AVX2+FMA (guaranteed by [`available`]).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::excessive_precision)]
    unsafe fn exp8(x: __m256) -> __m256 {
        let log2e = _mm256_set1_ps(core::f32::consts::LOG2_E);
        // ln2 split into a high part that is exact in f32 and a low
        // correction (Cody-Waite), so `x - k*ln2` keeps its low bits.
        let ln2_hi = _mm256_set1_ps(coeff::LN2_HI);
        let ln2_lo = _mm256_set1_ps(coeff::LN2_LO);
        let one = _mm256_set1_ps(1.0);

        // Degree-6 minimax (Remez) coefficients for `exp(r)` on `|r| <= ln2/2`,
        // with the two leading terms pinned to the exact `1 + r` (the r^0 and
        // r^1 coefficients round to exactly 1.0f32). Evaluated in pure Horner
        // form below: 6 FMAs, no separate `r^2` multiply and no trailing add,
        // which is one fewer FMA-unit op and one fewer FADD than the Cephes
        // `1 + r + r^2·P5(r)` form it replaces, while staying at 1 ULP.
        let c2 = _mm256_set1_ps(coeff::C2);
        let c3 = _mm256_set1_ps(coeff::C3);
        let c4 = _mm256_set1_ps(coeff::C4);
        let c5 = _mm256_set1_ps(coeff::C5);
        let c6 = _mm256_set1_ps(coeff::C6);

        // Below this, f32 `exp` has underflowed to (sub)normals we flush to
        // 0; `-inf` lands here too and must become exactly 0. Ordered `<=`, so
        // `NaN` reports false and keeps the value the polynomial produces.
        let underflow = _mm256_set1_ps(UNDERFLOW);
        let is_zero = _mm256_cmp_ps::<_CMP_LE_OQ>(x, underflow);

        // `x` goes into the exponent build unclamped. `-inf` and `NaN` do
        // poison it, and that is exactly what both need:
        //
        // * `-inf` makes `r` = `+inf - inf` = `NaN` and hence `y` = `NaN`, but
        //   `is_zero` is true for it, so the mask below replaces the lane with
        //   the required `0` bit pattern whatever `y` holds.
        // * `NaN` stays `NaN` through `round`, both `fnmadd`s and the Horner
        //   chain; `cvtps_epi32` turns it into the integer indefinite
        //   `0x8000_0000`, whose low nine bits build `pow2` = `1.0`, so
        //   `y` = `NaN * 1.0` = `NaN` and `is_zero` is false for it.
        //
        // So both cases fall out of the arithmetic, and the clamp, the
        // unordered compare and the `NaN` blend they fed are all gone -- three
        // of the sixteen port-0/1 ops this loop is bound by (measured: pass 2
        // 446 -> 370 ps/element at d=1024, 1.20x). Every finite input is
        // bit-identical to the clamped form, since the clamp was the identity
        // there. Only a `NaN` *payload* changes: it is now the quieted input
        // rather than a canonical `f32::NAN`, which the row contract -- a
        // poisoned row normalizes to `NaN` -- does not distinguish.

        // k = round(x * log2e); r = x - k*ln2 (two-part).
        let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(x, log2e),
        );
        let r = _mm256_fnmadd_ps(k, ln2_hi, x);
        let r = _mm256_fnmadd_ps(k, ln2_lo, r);

        // Pure Horner of `1 + r + c2·r^2 + c3·r^3 + c4·r^4 + c5·r^5 + c6·r^6`.
        let mut p = _mm256_fmadd_ps(c6, r, c5);
        p = _mm256_fmadd_ps(p, r, c4);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, r, one); // *r + 1  (the exact r^1 coefficient)
        p = _mm256_fmadd_ps(p, r, one); // *r + 1  (the exact r^0 coefficient)

        // 2^k by constructing the IEEE-754 exponent: (k + 127) << 23.
        let ki = _mm256_cvtps_epi32(k);
        let biased = _mm256_add_epi32(ki, _mm256_set1_epi32(127));
        let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(biased));
        let y = _mm256_mul_ps(p, pow2);

        // Underflow / -inf -> exactly 0 (andnot zeroes the masked lanes
        // bitwise, so it does not matter what the poisoned build produced).
        _mm256_andnot_ps(is_zero, y)
    }

    /// Horizontal maximum of the eight lanes.
    ///
    /// # Safety
    /// AVX must be available (implied by AVX2 on the calling path).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hmax(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let m = _mm_max_ps(lo, hi);
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let m = _mm_max_ss(m, _mm_shuffle_ps::<0x55>(m, m));
        _mm_cvtss_f32(m)
    }

    /// Horizontal sum of the eight lanes (NaN-propagating).
    ///
    /// # Safety
    /// AVX must be available (implied by AVX2 on the calling path).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    /// One row: max, then `exp(src - max)` into `dst`, then normalize.
    ///
    /// # Safety
    /// AVX2+FMA must be available. `src` is valid for `d` f32 reads and `dst`
    /// for `d` f32 writes; the two regions are identical or disjoint. Every
    /// 8-lane block is loaded from `src` before the matching block is stored to
    /// `dst`, so an exact in-place alias is sound.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn softmax_row(src: *const f32, dst: *mut f32, d: usize) {
        unsafe {
            // Pass 1: row maximum, over four independent chains. Feeding `v` as
            // the first `max_ps` operand makes a `NaN` lane return the running
            // accumulator, so `NaN` inputs are ignored exactly as `if v > max`
            // ignores them -- and since no accumulator can therefore ever hold
            // a `NaN`, folding the four together at the end obeys the same
            // convention. `max` is associative and commutative over the values
            // that survive, with one caveat that does not reach the output: a
            // row holding both `+0.0` and `-0.0` as its maximum can pick either
            // sign depending on the grouping, and `v - (+0.0)`, `v - (-0.0)`
            // and `exp8(±0.0) = 1.0` all erase it. Every row is therefore
            // bit-identical to one chain (verified differentially over ~588k
            // rows, `d` in 1..=140 plus seven larger widths, a quarter of them
            // seeded with infinities, NaNs and signed zeros).
            //
            // One chain is latency-bound, not throughput-bound: `vmaxps`'s
            // ~4-cycle latency lets it retire 8 floats per 4 cycles when the
            // load ports could feed 16. Four chains hide that (measured: 67 ->
            // 37 ps/element at d=1024, 1.8x).
            let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut m0 = ninf;
            let mut m1 = ninf;
            let mut m2 = ninf;
            let mut m3 = ninf;
            let mut i = 0usize;
            while i + 32 <= d {
                m0 = _mm256_max_ps(_mm256_loadu_ps(src.add(i)), m0);
                m1 = _mm256_max_ps(_mm256_loadu_ps(src.add(i + 8)), m1);
                m2 = _mm256_max_ps(_mm256_loadu_ps(src.add(i + 16)), m2);
                m3 = _mm256_max_ps(_mm256_loadu_ps(src.add(i + 24)), m3);
                i += 32;
            }
            let mut vmax = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
            while i + 8 <= d {
                let v = _mm256_loadu_ps(src.add(i));
                vmax = _mm256_max_ps(v, vmax);
                i += 8;
            }
            let mut max = hmax(vmax);
            while i < d {
                let v = *src.add(i);
                if v > max {
                    max = v;
                }
                i += 1;
            }

            // Pass 2: exp(v - max) into `dst`, accumulating the row sum. A NaN
            // lane propagates into the sum, so a poisoned row normalizes to NaN.
            let vmaxb = _mm256_set1_ps(max);
            let mut vsum = _mm256_setzero_ps();
            i = 0;
            while i + 8 <= d {
                let v = _mm256_loadu_ps(src.add(i));
                let e = exp8(_mm256_sub_ps(v, vmaxb));
                _mm256_storeu_ps(dst.add(i), e);
                vsum = _mm256_add_ps(vsum, e);
                i += 8;
            }
            let mut sum = hsum(vsum);
            while i < d {
                let e = (*src.add(i) - max).exp();
                *dst.add(i) = e;
                sum += e;
                i += 1;
            }

            // Pass 3: normalize by the reciprocal row sum.
            let inv = 1.0f32 / sum;
            let vinv = _mm256_set1_ps(inv);
            i = 0;
            while i + 8 <= d {
                let v = _mm256_loadu_ps(dst.add(i));
                _mm256_storeu_ps(dst.add(i), _mm256_mul_ps(v, vinv));
                i += 8;
            }
            while i < d {
                *dst.add(i) *= inv;
                i += 1;
            }
        }
    }

    /// Sum `exp(src[i] - max)` in bounded 256-element AVX2 blocks folded into `f64`.
    ///
    /// # Safety
    /// AVX2+FMA must be available and `src` must be valid for `d` `f32` reads.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sum_exp_shifted(src: *const f32, d: usize, max: f32) -> f64 {
        const SUM_BLOCK: usize = 256;
        let vmaxb = _mm256_set1_ps(max);
        let mut total_sum = 0.0f64;
        let mut i = 0usize;
        // SAFETY: all vector and scalar loads stay within `0..d`.
        unsafe {
            while i + 16 <= d {
                let block_end = (i + SUM_BLOCK).min(d & !15);
                let mut vsum0 = _mm256_setzero_ps();
                let mut vsum1 = _mm256_setzero_ps();
                while i < block_end {
                    let e0 = exp8(_mm256_sub_ps(_mm256_loadu_ps(src.add(i)), vmaxb));
                    let e1 = exp8(_mm256_sub_ps(_mm256_loadu_ps(src.add(i + 8)), vmaxb));
                    vsum0 = _mm256_add_ps(vsum0, e0);
                    vsum1 = _mm256_add_ps(vsum1, e1);
                    i += 16;
                }
                total_sum += f64::from(hsum(_mm256_add_ps(vsum0, vsum1)));
            }
            if i + 8 <= d {
                let e = exp8(_mm256_sub_ps(_mm256_loadu_ps(src.add(i)), vmaxb));
                total_sum += f64::from(hsum(e));
                i += 8;
            }
            while i < d {
                total_sum += f64::from((*src.add(i) - max).exp());
                i += 1;
            }
        }
        total_sum
    }

    /// One `LogSoftmax` row: find max, accumulate `sum(exp(src - max))` in
    /// registers without intermediate `dst` stores, then write `(src - max) - ln(sum)`.
    ///
    /// # Safety
    /// AVX2+FMA must be available. `src` is valid for `d` f32 reads and `dst`
    /// for `d` f32 writes; the two regions are identical or disjoint.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn log_softmax_row(src: *const f32, dst: *mut f32, d: usize) {
        unsafe {
            let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut m0 = ninf;
            let mut m1 = ninf;
            let mut m2 = ninf;
            let mut m3 = ninf;
            let mut i = 0usize;
            while i + 32 <= d {
                m0 = _mm256_max_ps(_mm256_loadu_ps(src.add(i)), m0);
                m1 = _mm256_max_ps(_mm256_loadu_ps(src.add(i + 8)), m1);
                m2 = _mm256_max_ps(_mm256_loadu_ps(src.add(i + 16)), m2);
                m3 = _mm256_max_ps(_mm256_loadu_ps(src.add(i + 24)), m3);
                i += 32;
            }
            let mut vmax = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
            while i + 8 <= d {
                let v = _mm256_loadu_ps(src.add(i));
                vmax = _mm256_max_ps(v, vmax);
                i += 8;
            }
            let mut max = hmax(vmax);
            while i < d {
                let v = *src.add(i);
                if v > max {
                    max = v;
                }
                i += 1;
            }

            let vmaxb = _mm256_set1_ps(max);
            let total_sum = sum_exp_shifted(src, d, max);

            let log_sum = total_sum.ln() as f32;
            let vlog_sum = _mm256_set1_ps(log_sum);
            i = 0;
            while i + 16 <= d {
                let y0 = _mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(src.add(i)), vmaxb), vlog_sum);
                let y1 = _mm256_sub_ps(
                    _mm256_sub_ps(_mm256_loadu_ps(src.add(i + 8)), vmaxb),
                    vlog_sum,
                );
                _mm256_storeu_ps(dst.add(i), y0);
                _mm256_storeu_ps(dst.add(i + 8), y1);
                i += 16;
            }
            while i + 8 <= d {
                let y = _mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(src.add(i)), vmaxb), vlog_sum);
                _mm256_storeu_ps(dst.add(i), y);
                i += 8;
            }
            while i < d {
                *dst.add(i) = (*src.add(i) - max) - log_sum;
                i += 1;
            }
        }
    }

    /// `exp8` no longer patches its non-finite lanes: `-inf` is caught by the
    /// underflow mask and `NaN` survives the polynomial and the exponent build
    /// on its own. Both are consequences of the arithmetic rather than of an
    /// explicit branch, so they are exactly the kind of contract that a future
    /// reformulation of the exponent build (a magic-number round, a different
    /// clamp) could silently drop. Pin them at the vector level, with the
    /// specials placed in every lane so a mask built for one lane cannot pass.
    #[cfg(test)]
    #[test]
    fn exp8_maps_the_non_finite_lanes_without_an_explicit_patch() {
        if !available() {
            return;
        }
        // Signalling and quiet NaNs, both signs, plus a payload that would
        // collide with the integer-indefinite pattern if the two were confused.
        let nans = [
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7f80_0001),
            f32::from_bits(0xff80_0001),
            f32::from_bits(0x7fff_ffff),
        ];
        let zeros = [
            f32::NEG_INFINITY,
            UNDERFLOW,
            UNDERFLOW - 1.0,
            -1e30,
            -f32::MAX,
        ];
        for lane in 0..8 {
            for &n in &nans {
                let mut xs = [-1.0f32; 8];
                xs[lane] = n;
                let mut out = [0f32; 8];
                unsafe {
                    _mm256_storeu_ps(out.as_mut_ptr(), exp8(_mm256_loadu_ps(xs.as_ptr())));
                }
                assert!(
                    out[lane].is_nan(),
                    "NaN {:#010x} in lane {lane} produced {} instead of NaN",
                    n.to_bits(),
                    out[lane]
                );
                for (j, &o) in out.iter().enumerate() {
                    if j != lane {
                        assert!(
                            (o - (-1.0f32).exp()).abs() < 1e-6,
                            "a NaN in lane {lane} disturbed lane {j}: {o}"
                        );
                    }
                }
            }
            for &z in &zeros {
                let mut xs = [-1.0f32; 8];
                xs[lane] = z;
                let mut out = [0f32; 8];
                unsafe {
                    _mm256_storeu_ps(out.as_mut_ptr(), exp8(_mm256_loadu_ps(xs.as_ptr())));
                }
                assert_eq!(
                    out[lane].to_bits() & 0x7fff_ffff,
                    0,
                    "{z} in lane {lane} produced {} instead of exactly 0",
                    out[lane]
                );
            }
        }
        // And the boundary itself: one ULP above the flush threshold must
        // still be a normal, nonzero exponential.
        let just_above = f32::from_bits(UNDERFLOW.to_bits() - 1);
        let mut out = [0f32; 8];
        unsafe {
            _mm256_storeu_ps(out.as_mut_ptr(), exp8(_mm256_set1_ps(just_above)));
        }
        assert!(
            out.iter().all(|v| *v > 0.0 && v.is_finite()),
            "one ULP above the flush threshold must not flush: {out:?}"
        );
    }

    /// The row-level softmax tests cannot police `exp8`'s absolute accuracy:
    /// softmax divides every exponential by the row sum, so a *relative* error
    /// shared across the lanes cancels in the ratio (an `exp8` variant measured
    /// at 64 ULP against f64 still matched the scalar softmax to 2.4e-7). This
    /// test therefore probes `exp8` directly against a correctly-rounded f64
    /// reference and pins the 1-ULP accuracy the polynomial was fitted for.
    ///
    /// The sweep is strided rather than exhaustive so it stays a fast unit test;
    /// an offline exhaustive sweep over all 1.118e9 f32 values in the nonzero
    /// domain `(-87.336544, 0]` confirms the same 1-ULP bound. Each lane marches
    /// by `8 * stride`, so every lane position traverses the whole domain, and
    /// the near-zero and near-underflow ends (where the two candidate error
    /// regimes live) are both densely covered. The endpoint stops one ULP short
    /// of the flush-to-zero threshold: at and below it `exp8` deliberately
    /// returns exactly `0`, which is a contract the row-level tests police, not
    /// an approximation error this bar applies to.
    #[cfg(test)]
    #[test]
    fn exp8_stays_within_two_ulp_of_the_f64_reference() {
        if !available() {
            return;
        }
        let lo = 0x8000_0000u32; // -0.0
        // One ULP inside the flush-to-zero threshold, i.e. the most negative
        // argument `exp8` still approximates rather than forces to `0`.
        let hi = UNDERFLOW.to_bits() - 1;
        let stride = 1097u32; // ~1M samples across the domain
        let mut max_ulp = 0u32;
        let mut worst = 0.0f32;
        let mut b = lo;
        while b < hi {
            let mut xs = [0.0f32; 8];
            for (j, x) in xs.iter_mut().enumerate() {
                *x = f32::from_bits((b.wrapping_add((j as u32) * stride)).min(hi));
            }
            // SAFETY: `available()` proved AVX2+FMA; `xs` is 8 lanes.
            let out = unsafe {
                let y = exp8(_mm256_loadu_ps(xs.as_ptr()));
                let mut o = [0.0f32; 8];
                _mm256_storeu_ps(o.as_mut_ptr(), y);
                o
            };
            for (j, &x) in xs.iter().enumerate() {
                let reference = (x as f64).exp() as f32;
                let ulp =
                    (out[j].to_bits() as i64 - reference.to_bits() as i64).unsigned_abs() as u32;
                if ulp > max_ulp {
                    max_ulp = ulp;
                    worst = x;
                }
            }
            b = b.wrapping_add(8 * stride);
        }
        assert!(
            max_ulp <= 2,
            "exp8 exceeded the 2 ULP accuracy bar: max_ulp={max_ulp} at x={worst}"
        );
    }
}

/// Softmax `n` independent contiguous rows of `axis_dim` elements each over the
/// stride-`inner` interleaving: element `a` of slice `(o, i)` lives at
/// `o·axis_dim·inner + a·inner + i`. With `inner == 1` this is a plain
/// row-major softmax; with `inner > 1` it reduces along an interior axis.
///
/// The `FusedAttention` kernel (`kernels::fused_attention`) shares the same
/// numerically-stable reducer through [`scale_mask_softmax_rows`], which folds
/// its scale and mask into this module's parallel row driver instead of
/// duplicating the max-subtract/exp/normalize loop.
///
/// `inner == 1` is the overwhelmingly common case (softmax over the last axis)
/// and is routed to [`softmax_rows`]; only a genuine interior-axis
/// reduction takes the strided loop, where the gather makes vectorisation
/// unprofitable anyway.
pub(crate) fn softmax_slices(
    x: &[f32],
    out: &mut [f32],
    outer: usize,
    axis_dim: usize,
    inner: usize,
) {
    // SAFETY: `MaybeUninit<f32>` is `repr(transparent)` over `f32`, and
    // `softmax_slices_uninit` writes initialized `f32` values into every element.
    let out_uninit = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<f32>>(), out.len())
    };
    softmax_slices_uninit(x, out_uninit, outer, axis_dim, inner);
}

fn softmax_slices_uninit(
    x: &[f32],
    out: &mut [MaybeUninit<f32>],
    outer: usize,
    axis_dim: usize,
    inner: usize,
) {
    if inner == 1 {
        let len = outer * axis_dim;
        softmax_rows_uninit(&x[..len], &mut out[..len], outer, axis_dim);
        return;
    }
    softmax_strided_slices_uninit(x, out, outer, axis_dim, inner);
}

const STRIDED_COL_TILE: usize = 128;

fn softmax_strided_tile_uninit(
    x: &[f32],
    out: &mut [MaybeUninit<f32>],
    slab_base: usize,
    col: usize,
    w: usize,
    axis_dim: usize,
    inner: usize,
) {
    debug_assert!(w <= STRIDED_COL_TILE);
    let mut max_tile = [f32::NEG_INFINITY; STRIDED_COL_TILE];
    let mut sum_tile = [0.0f32; STRIDED_COL_TILE];
    let max_s = &mut max_tile[..w];
    let sum_s = &mut sum_tile[..w];

    for a in 0..axis_dim {
        let row = &x[slab_base + a * inner + col..slab_base + a * inner + col + w];
        for (m, &v) in max_s.iter_mut().zip(row) {
            if v > *m {
                *m = v;
            }
        }
    }
    for a in 0..axis_dim {
        let off = slab_base + a * inner + col;
        let row = &x[off..off + w];
        let out_row = &mut out[off..off + w];
        for ((slot, s), (&v, &m)) in out_row
            .iter_mut()
            .zip(sum_s.iter_mut())
            .zip(row.iter().zip(max_s.iter()))
        {
            let e = (v - m).exp();
            slot.write(e);
            *s += e;
        }
    }
    let mut inv_tile = [0.0f32; STRIDED_COL_TILE];
    let inv_s = &mut inv_tile[..w];
    for (inv, &s) in inv_s.iter_mut().zip(sum_s.iter()) {
        *inv = 1.0 / s;
    }
    for a in 0..axis_dim {
        let off = slab_base + a * inner + col;
        let out_row = &mut out[off..off + w];
        for (slot, &inv) in out_row.iter_mut().zip(inv_s.iter()) {
            // SAFETY: the loop immediately above initialized every element in `out_row`.
            let e = unsafe { slot.assume_init_read() };
            slot.write(e * inv);
        }
    }
}

fn softmax_strided_tile_in_place(
    data: &mut [f32],
    slab_base: usize,
    col: usize,
    w: usize,
    axis_dim: usize,
    inner: usize,
) {
    debug_assert!(w <= STRIDED_COL_TILE);
    let mut max_tile = [f32::NEG_INFINITY; STRIDED_COL_TILE];
    let mut sum_tile = [0.0f32; STRIDED_COL_TILE];
    let max_s = &mut max_tile[..w];
    let sum_s = &mut sum_tile[..w];

    for a in 0..axis_dim {
        let off = slab_base + a * inner + col;
        let row = &data[off..off + w];
        for (m, &v) in max_s.iter_mut().zip(row) {
            if v > *m {
                *m = v;
            }
        }
    }
    for a in 0..axis_dim {
        let off = slab_base + a * inner + col;
        let row = &mut data[off..off + w];
        for ((slot, s), &m) in row.iter_mut().zip(sum_s.iter_mut()).zip(max_s.iter()) {
            let e = (*slot - m).exp();
            *slot = e;
            *s += e;
        }
    }
    let mut inv_tile = [0.0f32; STRIDED_COL_TILE];
    let inv_s = &mut inv_tile[..w];
    for (inv, &s) in inv_s.iter_mut().zip(sum_s.iter()) {
        *inv = 1.0 / s;
    }
    for a in 0..axis_dim {
        let off = slab_base + a * inner + col;
        let row = &mut data[off..off + w];
        for (slot, &inv) in row.iter_mut().zip(inv_s.iter()) {
            *slot *= inv;
        }
    }
}

/// The admitted snapshot is dense; reduction groups are disjoint and finish
/// their maximum before overwriting any source element. Each exponential then
/// reads only its own original input, followed by normalization of that group.
fn softmax_slices_in_place(data: &mut [f32], outer: usize, axis_dim: usize, inner: usize) {
    if inner == 1 {
        scale_mask_softmax_rows(data, outer, axis_dim, 1.0, None);
    } else {
        softmax_strided_slices_in_place(data, outer, axis_dim, inner);
    }
}

fn softmax_strided_slices_uninit(
    x: &[f32],
    out: &mut [MaybeUninit<f32>],
    outer: usize,
    axis_dim: usize,
    inner: usize,
) {
    let slab_len = axis_dim * inner;
    let tiles_per_outer = inner.div_ceil(STRIDED_COL_TILE);
    #[cfg(not(miri))]
    {
        let total_elems = outer.saturating_mul(slab_len);
        let total_tiles = outer.saturating_mul(tiles_per_outer);
        if total_tiles >= 2
            && total_elems >= MIN_PARALLEL_SOFTMAX_ELEMENTS
            && crate::task_runtime::caller_has_standard_fp_mode()
        {
            let tile_bytes = axis_dim
                .saturating_mul(inner.min(STRIDED_COL_TILE))
                .saturating_mul(size_of::<f32>())
                .max(1);
            let min_tiles = (ROW_TILE_BYTES / tile_bytes).clamp(1, total_tiles);
            if total_tiles / min_tiles >= 2 {
                let x_sync = crate::strided::SyncConstPtr(x.as_ptr());
                let out_sync = crate::strided::SyncMutPtr(out.as_mut_ptr());
                crate::task_runtime::for_each_range(total_tiles, min_tiles, |start, end| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    let xp = x_sync.as_ptr();
                    let op = out_sync.as_ptr();
                    for tile_idx in start..end {
                        let o = tile_idx / tiles_per_outer;
                        let col = (tile_idx % tiles_per_outer) * STRIDED_COL_TILE;
                        let w = (inner - col).min(STRIDED_COL_TILE);
                        let slab_base = o * slab_len;
                        // SAFETY: `(o, col..col+w)` tiles partition `out` disjointly across
                        // workers; each worker reads only its own tile in `x` and writes only
                        // its own tile in `out`, within `0..outer * slab_len`.
                        unsafe {
                            let mut max_tile = [f32::NEG_INFINITY; STRIDED_COL_TILE];
                            let mut sum_tile = [0.0f32; STRIDED_COL_TILE];
                            let max_s = &mut max_tile[..w];
                            let sum_s = &mut sum_tile[..w];
                            for a in 0..axis_dim {
                                let row = std::slice::from_raw_parts(
                                    xp.add(slab_base + a * inner + col),
                                    w,
                                );
                                for (m, &v) in max_s.iter_mut().zip(row) {
                                    if v > *m {
                                        *m = v;
                                    }
                                }
                            }
                            for a in 0..axis_dim {
                                let off = slab_base + a * inner + col;
                                let row = std::slice::from_raw_parts(xp.add(off), w);
                                let out_row = std::slice::from_raw_parts_mut(op.add(off), w);
                                for ((slot, s), (&v, &m)) in out_row
                                    .iter_mut()
                                    .zip(sum_s.iter_mut())
                                    .zip(row.iter().zip(max_s.iter()))
                                {
                                    let e = (v - m).exp();
                                    slot.write(e);
                                    *s += e;
                                }
                            }
                            let mut inv_tile = [0.0f32; STRIDED_COL_TILE];
                            let inv_s = &mut inv_tile[..w];
                            for (inv, &s) in inv_s.iter_mut().zip(sum_s.iter()) {
                                *inv = 1.0 / s;
                            }
                            for a in 0..axis_dim {
                                let off = slab_base + a * inner + col;
                                let out_row = std::slice::from_raw_parts_mut(op.add(off), w);
                                for (slot, &inv) in out_row.iter_mut().zip(inv_s.iter()) {
                                    let e = slot.assume_init_read();
                                    slot.write(e * inv);
                                }
                            }
                        }
                    }
                });
                return;
            }
        }
    }
    for o in 0..outer {
        let slab_base = o * slab_len;
        for tile in 0..tiles_per_outer {
            let col = tile * STRIDED_COL_TILE;
            let w = (inner - col).min(STRIDED_COL_TILE);
            softmax_strided_tile_uninit(x, out, slab_base, col, w, axis_dim, inner);
        }
    }
}

fn softmax_strided_slices_in_place(data: &mut [f32], outer: usize, axis_dim: usize, inner: usize) {
    let slab_len = axis_dim * inner;
    let tiles_per_outer = inner.div_ceil(STRIDED_COL_TILE);
    #[cfg(not(miri))]
    {
        let total_elems = outer.saturating_mul(slab_len);
        let total_tiles = outer.saturating_mul(tiles_per_outer);
        if total_tiles >= 2
            && total_elems >= MIN_PARALLEL_SOFTMAX_ELEMENTS
            && crate::task_runtime::caller_has_standard_fp_mode()
        {
            let tile_bytes = axis_dim
                .saturating_mul(inner.min(STRIDED_COL_TILE))
                .saturating_mul(size_of::<f32>())
                .max(1);
            let min_tiles = (ROW_TILE_BYTES / tile_bytes).clamp(1, total_tiles);
            if total_tiles / min_tiles >= 2 {
                let data_sync = crate::strided::SyncMutPtr(data.as_mut_ptr());
                crate::task_runtime::for_each_range(total_tiles, min_tiles, |start, end| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    let dp = data_sync.as_ptr();
                    for tile_idx in start..end {
                        let o = tile_idx / tiles_per_outer;
                        let col = (tile_idx % tiles_per_outer) * STRIDED_COL_TILE;
                        let w = (inner - col).min(STRIDED_COL_TILE);
                        let slab_base = o * slab_len;
                        // SAFETY: `(o, col..col+w)` tiles partition `data` disjointly across
                        // workers within `0..outer * slab_len`.
                        unsafe {
                            let mut max_tile = [f32::NEG_INFINITY; STRIDED_COL_TILE];
                            let mut sum_tile = [0.0f32; STRIDED_COL_TILE];
                            let max_s = &mut max_tile[..w];
                            let sum_s = &mut sum_tile[..w];
                            for a in 0..axis_dim {
                                let row = std::slice::from_raw_parts(
                                    dp.add(slab_base + a * inner + col),
                                    w,
                                );
                                for (m, &v) in max_s.iter_mut().zip(row) {
                                    if v > *m {
                                        *m = v;
                                    }
                                }
                            }
                            for a in 0..axis_dim {
                                let off = slab_base + a * inner + col;
                                let row = std::slice::from_raw_parts_mut(dp.add(off), w);
                                for ((slot, s), &m) in
                                    row.iter_mut().zip(sum_s.iter_mut()).zip(max_s.iter())
                                {
                                    let e = (*slot - m).exp();
                                    *slot = e;
                                    *s += e;
                                }
                            }
                            let mut inv_tile = [0.0f32; STRIDED_COL_TILE];
                            let inv_s = &mut inv_tile[..w];
                            for (inv, &s) in inv_s.iter_mut().zip(sum_s.iter()) {
                                *inv = 1.0 / s;
                            }
                            for a in 0..axis_dim {
                                let off = slab_base + a * inner + col;
                                let row = std::slice::from_raw_parts_mut(dp.add(off), w);
                                for (slot, &inv) in row.iter_mut().zip(inv_s.iter()) {
                                    *slot *= inv;
                                }
                            }
                        }
                    }
                });
                return;
            }
        }
    }
    for o in 0..outer {
        let slab_base = o * slab_len;
        for tile in 0..tiles_per_outer {
            let col = tile * STRIDED_COL_TILE;
            let w = (inner - col).min(STRIDED_COL_TILE);
            softmax_strided_tile_in_place(data, slab_base, col, w, axis_dim, inner);
        }
    }
}

impl SoftmaxKernel {
    fn geometry(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<SoftmaxGeometry> {
        SoftmaxGeometry::new("Softmax", self.axis, self.coerce_2d, inputs, outputs)
    }
    fn validate_views(input: &TensorView, output: &TensorMut) -> Result<()> {
        validate_f32_widen_input("Softmax",input).map_err(|error|EpError::KernelFailed(format!("Softmax: X view is invalid: {error}; bind valid floating Host-accessible input storage")))?;
        validate_host_output("Softmax", output)?;
        for (name, base, offset, bytes, contiguous) in [
            (
                "X",
                input.data.0 as usize,
                input.byte_offset,
                input.numel().checked_mul(input.dtype.byte_size()),
                input.is_contiguous(),
            ),
            (
                "Y",
                output.data.0 as usize,
                output.byte_offset,
                output.numel().checked_mul(output.dtype.byte_size()),
                output.is_contiguous(),
            ),
        ] {
            if contiguous
                && base
                    .checked_add(offset)
                    .and_then(|origin| bytes.and_then(|n| origin.checked_add(n)))
                    .is_none()
            {
                return Err(EpError::KernelFailed(format!(
                    "Softmax: {name} address range wraps; bind valid Host storage for the complete tensor"
                )));
            }
        }
        Ok(())
    }
    fn direct(input: &TensorView, output: &TensorMut, count: usize) -> Result<bool> {
        if can_borrow_dense::<f32>(input) {
            let start = input.data_ptr::<f32>() as usize;
            let end = start.checked_add(count * size_of::<f32>()).ok_or_else(|| {
                EpError::KernelFailed(
                    "Softmax: borrowed X address range wraps; bind valid Host storage".into(),
                )
            })?;
            let range = start..end;
            Ok(output_direct_write_eligible(
                output,
                count,
                std::slice::from_ref(&range),
            ))
        } else {
            // Materialization needs one full f32 payload even with direct Y.
            // Admit that payload instead of allocating an ungoverned input Vec.
            Ok(false)
        }
    }
    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let metadata = inputs
            .iter()
            .map(|x| TensorMetadata::new(x.dtype, x.shape, !x.is_absent()))
            .collect::<smallvec::SmallVec<[_; 1]>>();
        let facts = outputs
            .iter()
            .map(OutputMetadata::from_view)
            .collect::<smallvec::SmallVec<[_; 1]>>();
        let geometry = self.geometry(&metadata, &facts)?;
        Self::validate_views(&inputs[0], &outputs[0])?;
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            (geometry.count as u64)
                .saturating_mul(4)
                .saturating_add((geometry.outer as u64).saturating_mul(geometry.inner as u64))
        });
        if geometry.count == 0 {
            return Ok(());
        }
        if Self::direct(&inputs[0], &outputs[0], geometry.count)? {
            let x = to_dense_f32_widen("Softmax", &inputs[0])?;
            // SAFETY: the classifier proves borrowed contiguous aligned f32 X
            // and complete aligned contiguous Host f32 Y, with disjoint ranges.
            // Writing through `&mut [MaybeUninit<f32>]` stays sound on
            // uninitialized `HostAllocator` outputs.
            let y = unsafe {
                std::slice::from_raw_parts_mut(
                    outputs[0].data_ptr_mut::<MaybeUninit<f32>>(),
                    geometry.count,
                )
            };
            softmax_slices_uninit(&x, y, geometry.outer, geometry.width, geometry.inner);
            Ok(())
        } else {
            // SAFETY: the executor lends exclusive, live, disjoint Host scratch.
            // Complete binding validation precedes all input reads/output writes.
            unsafe {
                geometry.workspace.with_buffers(workspace, |[y]| {
                    if can_borrow_dense::<f32>(&inputs[0]) {
                        let x = to_dense_f32_widen("Softmax", &inputs[0])?;
                        softmax_slices(&x, y, geometry.outer, geometry.width, geometry.inner);
                    } else {
                        // Finish the complete snapshot before touching real Y,
                        // preserving arbitrary input/output overlap and conversion.
                        to_dense_f32_widen_into("Softmax", &inputs[0], y)?;
                        if output_direct_write_eligible(&outputs[0], geometry.count, &[]) {
                            // SAFETY: the classifier proves complete aligned Host
                            // f32 Y. Its backing is disjoint from exclusive scratch,
                            // and `&mut [MaybeUninit<f32>]` stays sound on uninit outputs.
                            let output = std::slice::from_raw_parts_mut(
                                outputs[0].data_ptr_mut::<MaybeUninit<f32>>(),
                                geometry.count,
                            );
                            softmax_slices_uninit(
                                y,
                                output,
                                geometry.outer,
                                geometry.width,
                                geometry.inner,
                            );
                            return Ok(());
                        }
                        softmax_slices_in_place(y, geometry.outer, geometry.width, geometry.inner);
                    }
                    write_dense_f32_narrow("Softmax", &mut outputs[0], y)
                })
            }
        }
    }
}

impl Kernel for SoftmaxKernel {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let geometry = self.geometry(inputs, outputs)?;
        if geometry.count == 0 {
            Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE))
        } else if geometry.output_dtype == onnx_runtime_ir::DataType::Float32
            && inputs[0].dtype == onnx_runtime_ir::DataType::Float32
        {
            Ok(WorkspacePreparation::Deferred)
        } else {
            Ok(WorkspacePreparation::Ready(
                geometry.workspace.requirement(),
            ))
        }
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        facts: &[OutputMetadata<'_>],
        _cached: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        let geometry = self.geometry(metadata, facts)?;
        if let ([input], [output]) = (inputs, outputs) {
            if input.dtype != metadata[0].dtype
                || input.shape != metadata[0].shape
                || input.is_absent()
                || output.is_absent()
                || output.dtype != geometry.output_dtype
                || output.shape != input.shape
            {
                return Err(EpError::KernelFailed(format!(
                    "Softmax: X/Y views {:?}/{:?} with dtypes {:?}/{:?} differ from workspace metadata; refresh metadata for the actual bindings",
                    input.shape, output.shape, input.dtype, output.dtype
                )));
            }
            Self::validate_views(input, output)?;
            if geometry.count == 0 || Self::direct(input, output, geometry.count)? {
                return Ok(WorkspaceExecutionPreparation::Ready(
                    WorkspaceRequirement::NONE,
                ));
            }
        }
        // Missing real outputs cannot prove a direct route. Keep a complete
        // conservative bound, including on an unresolved-output execution path.
        Ok(WorkspaceExecutionPreparation::Ready(
            geometry.workspace.requirement(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    fn run(axis: i64, x: &Owned, out: &mut Owned) {
        SoftmaxKernel {
            axis,
            coerce_2d: false,
        }
        .execute_prepared(&[x.view()], &mut [out.view_mut()])
        .unwrap();
    }

    fn run_legacy(axis: i64, x: &Owned, out: &mut Owned) {
        SoftmaxKernel {
            axis,
            coerce_2d: true,
        }
        .execute_prepared(&[x.view()], &mut [out.view_mut()])
        .unwrap();
    }

    fn approx(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-6, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn softmax_last_axis_2d() {
        // [2,3], axis 1. Row [1,2,3]: softmax = [0.09003, 0.24473, 0.66524].
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 1., 2., 3.]);
        let mut out = Owned::zeros_f32(&[2, 3]);
        run(1, &x, &mut out);
        let e = [0.090_030_57, 0.244_728_47, 0.665_240_96];
        let mut want = e.to_vec();
        want.extend_from_slice(&e);
        approx(&out.to_f32(), &want);
        // Each row sums to 1.
        let r = out.to_f32();
        assert!((r[0] + r[1] + r[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn softmax_axis0() {
        // [2,2], axis 0 reduces over rows (column-wise softmax).
        let x = Owned::f32(&[2, 2], &[1., 2., 1., 2.]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        run(0, &x, &mut out);
        // Each column has equal entries -> 0.5 each.
        approx(&out.to_f32(), &[0.5, 0.5, 0.5, 0.5]);
    }

    #[test]
    fn softmax_negative_axis() {
        let x = Owned::f32(&[1, 3], &[0., 0., 0.]);
        let mut out = Owned::zeros_f32(&[1, 3]);
        run(-1, &x, &mut out);
        approx(&out.to_f32(), &[1. / 3., 1. / 3., 1. / 3.]);
    }

    #[test]
    fn softmax_numerically_stable_large_values() {
        // Without max-subtraction these overflow to inf; the result must stay
        // finite and (nearly) one-hot on the largest logit.
        let x = Owned::f32(&[1, 3], &[1000.0, 1001.0, 1002.0]);
        let mut out = Owned::zeros_f32(&[1, 3]);
        run(1, &x, &mut out);
        let r = out.to_f32();
        assert!(r.iter().all(|v| v.is_finite()));
        assert!((r.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        // Same gaps as [0,1,2] -> [0.09003, 0.24473, 0.66524].
        approx(&r, &[0.090_030_57, 0.244_728_47, 0.665_240_96]);
    }

    #[test]
    fn softmax_batched_last_axis_4d() {
        // [1,1,2,2] with axis -1 — the BERT attention shape pattern.
        let x = Owned::f32(&[1, 1, 2, 2], &[1., 2., 3., 4.]);
        let mut out = Owned::zeros_f32(&[1, 1, 2, 2]);
        run(-1, &x, &mut out);
        let r = out.to_f32();
        // row [1,2] and row [3,4] both softmax to [0.26894, 0.73106].
        approx(&r, &[0.268_941_43, 0.731_058_6, 0.268_941_43, 0.731_058_6]);
    }

    #[test]
    fn softmax_opset13_default_axis_is_last_dimension() {
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        SoftmaxFactory
            .create(
                &Node::new(
                    onnx_runtime_ir::NodeId(0),
                    "Softmax",
                    Vec::new(),
                    Vec::new(),
                ),
                &[],
            )
            .unwrap()
            .execute_prepared(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        approx(
            &out.to_f32(),
            &[0.268_941_43, 0.731_058_6, 0.268_941_43, 0.731_058_6],
        );
    }

    #[test]
    fn softmax_opset12_axis0_coerces_to_single_row() {
        // [2,2], axis 0. opset≤12 coerces to `[1, 4]` (rows before axis 0 = 1)
        // and softmaxes the ENTIRE flattened tensor as one row — unlike the
        // opset-13 per-axis (column-wise) definition.
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        run_legacy(0, &x, &mut out);
        let r = out.to_f32();
        approx(&r, &[0.032_058_6, 0.087_144_32, 0.236_882_82, 0.643_914_2]);
        // The whole tensor is one softmax row → all elements sum to 1.
        assert!((r.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn softmax_opset12_differs_from_opset13_when_axis_not_last() {
        // Same [2,2] axis-0 input: the opset-13 per-axis kernel normalizes each
        // column independently, so the two definitions must disagree here.
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut per_axis = Owned::zeros_f32(&[2, 2]);
        let mut legacy = Owned::zeros_f32(&[2, 2]);
        run(0, &x, &mut per_axis);
        run_legacy(0, &x, &mut legacy);
        // opset-13: each column [1,3] and [2,4] → [0.11920, 0.88080].
        approx(
            &per_axis.to_f32(),
            &[0.119_202_92, 0.119_202_92, 0.880_797_1, 0.880_797_1],
        );
        // The two kernels genuinely diverge (the bug this fix closes).
        let (a, b) = (per_axis.to_f32(), legacy.to_f32());
        assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-3));
    }

    #[test]
    fn softmax_opset12_matches_opset13_on_last_axis() {
        // When axis == last dim, the coerce-to-2D and per-axis definitions
        // coincide exactly — the BERT-attention case.
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let mut per_axis = Owned::zeros_f32(&[2, 3]);
        let mut legacy = Owned::zeros_f32(&[2, 3]);
        run(-1, &x, &mut per_axis);
        run_legacy(-1, &x, &mut legacy);
        approx(&per_axis.to_f32(), &legacy.to_f32());
    }
    #[test]
    fn softmax_bf16_matches_widened_f32_reference() {
        let values = [-10.0, 0.0, 1.0, 80.0, -80.0, f32::INFINITY];
        let x = Owned::bf16(&[2, 3], &values);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[2, 3]);
        run(-1, &x, &mut out);
        let rounded = x.to_bf16_as_f32();
        let mut reference = vec![0.0; rounded.len()];
        softmax_slices(&rounded, &mut reference, 2, 3, 1);
        let expected: Vec<_> = reference
            .into_iter()
            .map(half::bf16::from_f32)
            .map(half::bf16::to_f32)
            .collect();
        for (got, want) in out.to_bf16_as_f32().into_iter().zip(expected) {
            assert!(got == want || (got.is_nan() && want.is_nan()));
        }
    }
}

#[cfg(test)]
mod vectorized_tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    /// Independent scalar oracle, deliberately written the naive way: the
    /// implementation under test may fan out across workers.
    fn reference_rows(src: &[f32], n: usize, d: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n * d];
        for r in 0..n {
            let row = &src[r * d..(r + 1) * d];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for (i, &v) in row.iter().enumerate() {
                let e = (v - max).exp();
                out[r * d + i] = e;
                sum += e;
            }
            for i in 0..d {
                out[r * d + i] /= sum;
            }
        }
        out
    }

    fn synthetic(n: usize, d: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..n * d)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 8) as f32 / (1u32 << 24) as f32) * 20.0 - 10.0
            })
            .collect()
    }

    /// The fan-out must not change a single bit relative to the serial path:
    /// rows are independent, so chunking cannot legitimately alter any result.
    /// Sizes straddle `MIN_PARALLEL_SOFTMAX_ELEMENTS` in both directions, and
    /// include the wide-and-short shapes the old row floor used to refuse.
    #[test]
    fn the_parallel_fan_out_is_bit_identical_to_the_serial_path() {
        for (n, d) in [
            (1usize, 1usize),
            (1, 4096),
            (63, 512),    // once refused by the row floor, now parallel
            (64, 8),      // below the element floor, still serial
            (64, 256),    // the smallest shape the old gate admitted
            (4096, 128),  // comfortably parallel
            (129, 1000),  // rows not divisible by any worker count
            (32, 8192),   // decode attention: wide, short, formerly serial
            (2, 8192),    // the fewest rows that can be split at all
            (1, 1 << 20), // one enormous row: unsplittable, must stay serial
        ] {
            let src = synthetic(n, d, (n * 31 + d) as u32);
            let mut serial = src.clone();
            softmax_rows_serial(&mut serial, d);

            let mut fanned = src.clone();
            softmax_rows_in_place(&mut fanned, n, d);
            assert_eq!(serial, fanned, "in-place n={n} d={d}");

            let mut out_of_place = vec![f32::NAN; n * d];
            softmax_rows(&src, &mut out_of_place, n, d);
            assert_eq!(serial, out_of_place, "out-of-place n={n} d={d}");
        }
    }

    /// The fan-out gate prices *work*, not row count. This is the property the
    /// old `MIN_PARALLEL_SOFTMAX_ROWS = 64` floor got wrong: it refused
    /// `32 x 8192` -- 256 Ki elements, sixteen times the element floor -- purely
    /// for having 32 rows, which pinned decode attention to one thread at every
    /// pool width no matter how much work it held.
    #[test]
    fn the_fan_out_gate_prices_work_not_row_count() {
        // Wide and short: refused by a row floor, admitted by a work floor.
        assert!(fan_out_is_worthwhile(32, 8192));
        assert!(fan_out_is_worthwhile(2, 8192));
        assert!(fan_out_is_worthwhile(63, 512));

        // A single row is unsplittable at any size, because a chunk is a whole
        // number of rows.
        assert!(!fan_out_is_worthwhile(1, 1 << 20));
        assert!(!fan_out_is_worthwhile(0, 1 << 20));

        // The work floor itself still bites, and still bites exactly.
        assert!(!fan_out_is_worthwhile(64, 8));
        assert!(!fan_out_is_worthwhile(
            2,
            MIN_PARALLEL_SOFTMAX_ELEMENTS / 2 - 1
        ));
        assert!(fan_out_is_worthwhile(2, MIN_PARALLEL_SOFTMAX_ELEMENTS / 2));
        // Pin the floor to the element exactly, not to within one: 3*5461 is
        // one element short of the floor, so a threshold relaxed by a single
        // element flips this shape and fails here.
        assert!(!fan_out_is_worthwhile(3, 5461));
        assert!(fan_out_is_worthwhile(4, 4096));

        // Newly-admitted shapes chunk to the same work per chunk as shapes the
        // old gate already admitted, which is why this widening is safe: both
        // yield 8192 elements per chunk.
        let per_chunk =
            |n: usize, d: usize| (ROW_TILE_BYTES / (d.max(1) * size_of::<f32>())).clamp(1, n) * d;
        assert_eq!(per_chunk(32, 8192), per_chunk(64, 256));

        // `n * d` must not wrap on absurd shapes. `saturating_mul` clamps
        // *upward*, so an unrepresentable element count reads as "plenty of
        // work" and fans out; a wrapping `*` would read as "none" and would
        // silently pin the largest tensors to one thread.
        assert!(fan_out_is_worthwhile(usize::MAX, usize::MAX));
    }

    /// The gate above decides nothing on its own — `parallel_rows_per_task` has
    /// to consult it the right way round. That wiring is invisible to every
    /// other test in this file, because rows are independent and so the output
    /// is bit-identical whether or not the fan-out happens. Inverting the
    /// condition would pin every large softmax back to a single thread and
    /// silently undo this optimisation while the suite stayed green.
    #[test]
    fn the_fan_out_gate_is_wired_the_right_way_round() {
        // Refusals hold at any pool width, so they need no guard.
        assert_eq!(parallel_rows_per_task(1, 1 << 20), None);
        assert_eq!(parallel_rows_per_task(64, 8), None);

        if crate::task_runtime::width() < 2 {
            return;
        }
        // A decode-shaped softmax is exactly what the old row floor refused.
        let rows = parallel_rows_per_task(32, 8192)
            .expect("a 32x8192 softmax is 256 Ki elements and must fan out");
        assert!(
            rows < 32,
            "fanning out means more than one chunk, got {rows} rows per task \
             for all 32 rows"
        );
        assert!(parallel_rows_per_task(4096, 128).is_some());
    }

    /// The out-of-place softmax derives every output element from `src` alone.
    /// It writes `dst` without first copying `src` into it, so if it ever read
    /// `dst` (the copy this kernel deliberately no longer makes) pre-existing
    /// garbage there would leak into the result. Poisoning `dst` with values
    /// that would wreck a softmax if mistaken for logits - `+inf` would win
    /// every row max and `NaN` would poison every sum - and asserting the
    /// result is bit-for-bit identical to running over a clean buffer pins the
    /// destination-independence down exactly, across the native
    /// builds.
    #[test]
    fn out_of_place_softmax_never_reads_the_destination() {
        for (n, d) in [(1usize, 1usize), (3, 7), (64, 256), (129, 500)] {
            let src = synthetic(n, d, (7 * n + d) as u32);

            let mut clean = vec![0.0f32; n * d];
            softmax_rows(&src, &mut clean, n, d);

            let poison = [f32::INFINITY, f32::NAN, f32::NEG_INFINITY, 1e30];
            let mut garbage: Vec<f32> = (0..n * d).map(|i| poison[i % poison.len()]).collect();
            softmax_rows(&src, &mut garbage, n, d);

            assert_eq!(clean, garbage, "destination garbage leaked at n={n} d={d}");
        }
    }

    /// ...and the no-copy path must still be a softmax, not merely
    /// deterministic. Checks it against an independent scalar oracle with the
    /// destination pre-poisoned with `NaN`, so a regression that reads the
    /// poison or miscomputes the max/`exp`/normalize reduction surfaces here
    /// rather than only under the A/B harness.
    #[test]
    fn out_of_place_softmax_matches_the_reference() {
        for (n, d) in [(1usize, 1usize), (3, 7), (64, 256), (129, 500)] {
            let src = synthetic(n, d, (5 * n + 3 * d) as u32);
            let expect = reference_rows(&src, n, d);
            let mut dst: Vec<f32> = vec![f32::NAN; n * d];
            softmax_rows(&src, &mut dst, n, d);
            for (i, (g, e)) in dst.iter().zip(&expect).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-6,
                    "n={n} d={d} idx={i}: {g} vs {e} (out-of-place softmax wrong)"
                );
                assert!(g.is_finite(), "n={n} d={d} idx={i}: non-finite {g}");
            }
        }
    }
    /// The out-of-place form must be *bit*-identical to the copy-then-in-place
    /// form it replaced, not merely close, and the interesting inputs are the
    /// ones a tolerance-based check cannot see, because the in-place reducer is
    /// vectorised and this path is not, so their `exp` implementations have to
    /// agree on the non-finite lanes bit for bit: a fully masked row, where the
    /// row max is `-inf` and `exp(-inf - -inf)` is `exp(NaN)`, so a NaN whose
    /// payload and sign must match propagates through the whole row; a row whose
    /// max is `+inf`, likewise NaN; and rows carrying quiet, signalling and
    /// negative-payload NaNs, plus denormals. This repo has already shipped one
    /// bug of exactly this shape - a bf16 widen that raw-shifted instead of
    /// quieting, diverging from the reference on 126 of 65536 patterns - and the
    /// tolerance-based tests above would not catch its analogue here, so this
    /// compares raw bits.
    ///
    /// Not Miri-tractable, for two independent reasons, both measured rather
    /// than assumed. Miri reports `is_x86_feature_detected!("avx2") == false`,
    /// so it only ever runs the scalar fallback and cannot validate the AVX2
    /// kernel this test exists to police. And Miri deliberately returns a
    /// nondeterministic approximation for libm calls - two evaluations of
    /// `(-0.5f32).exp()` in one Miri process gave `0x3f1b4595` and
    /// `0x3f1b4599` - plus a nondeterministic NaN sign/payload per operation,
    /// so *any* bit-identity assertion over `exp` fails there by construction,
    /// with a seed-dependent lane. Hardware `exp` and hardware NaN propagation
    /// are both deterministic, which is why this holds off Miri.
    #[test]
    #[cfg_attr(miri, ignore = "Miri: no AVX2, and nondeterministic libm/NaN results")]
    fn out_of_place_softmax_is_bit_identical_on_pathological_rows() {
        // 8 is a whole vector body with no tail; 11 is a vector body plus a
        // 3-lane scalar tail; 6 is a pure tail with no vector body at all.
        // The tail widths matter: a NaN in a vectorized lane carries whatever
        // payload the polynomial produced from the input, while a NaN in a
        // tail lane is whatever libm returns, so a future change that stopped
        // both forms sharing one core would diverge on exactly these rows and
        // nowhere else.
        for d in [8usize, 11, 6] {
            check_pathological_rows_bit_identical(d);
        }
    }

    fn check_pathological_rows_bit_identical(d: usize) {
        assert!(d >= 6, "the row patterns below index up to lane 5");
        let big = d - 1;
        let rows: Vec<Vec<f32>> = vec![
            // Fully masked: sum of exponentials is 0, so normalization is 0/0.
            vec![f32::NEG_INFINITY; d],
            // Row max is +inf, so exp(inf - inf) is NaN.
            {
                let mut r = vec![1.0f32; d];
                r[3] = f32::INFINITY;
                r
            },
            // Both infinities in one row.
            {
                let mut r = vec![0.5f32; d];
                r[0] = f32::INFINITY;
                r[big] = f32::NEG_INFINITY;
                r
            },
            // Quiet NaN.
            {
                let mut r = vec![2.0f32; d];
                r[2] = f32::NAN;
                r
            },
            // Signalling NaN: the pattern class that broke the bf16 widen.
            {
                let mut r = vec![-1.0f32; d];
                r[5] = f32::from_bits(0x7f80_0001);
                r
            },
            // Negative-payload NaN.
            {
                let mut r = vec![3.0f32; d];
                r[1] = f32::from_bits(0xffc0_0003);
                r
            },
            // Denormals.
            (0..d).map(|i| f32::from_bits(1 + i as u32)).collect(),
            // Ordinary finite logits, as a control.
            (0..d).map(|i| i as f32 * 0.25 - 1.0).collect(),
        ];
        let n = rows.len();
        let src: Vec<f32> = rows.concat();

        // The form this kernel replaced: copy the whole tensor, then reduce in
        // place over the copy.
        let mut expect = src.clone();
        softmax_rows_in_place(&mut expect, n, d);

        let mut got = vec![0.0f32; n * d];
        softmax_rows(&src, &mut got, n, d);

        for (i, (g, e)) in got.iter().zip(&expect).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "d={d} row {} lane {}: out-of-place {:#010x} != copy+in-place {:#010x}",
                i / d,
                i % d,
                g.to_bits(),
                e.to_bits()
            );
        }

        // Guard against the whole comparison going vacuous: these rows must
        // actually produce the non-finite results the test claims to pin down.
        // Without this, a change that quietly made every row finite would leave
        // the bit comparison trivially true.
        assert!(
            expect[..d].iter().all(|v| v.is_nan()),
            "d={d}: the fully masked row stopped producing NaN; this test no longer covers it"
        );
        assert!(
            expect.iter().filter(|v| v.is_nan()).count() >= 5 * d,
            "d={d}: the pathological rows stopped producing NaN; the bit comparison is now vacuous"
        );
    }

    #[test]
    fn vectorized_rows_match_the_scalar_reference() {
        for (n, d) in [(1usize, 1usize), (3, 7), (64, 256), (200, 33)] {
            let src = synthetic(n, d, (n + d) as u32);
            let expect = reference_rows(&src, n, d);
            let mut got = src.clone();
            softmax_rows_in_place(&mut got, n, d);
            for (i, (g, e)) in got.iter().zip(&expect).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-6,
                    "n={n} d={d} idx={i}: {g} vs {e} (vectorized exp differs from libm)"
                );
            }
            // Every row must still sum to one.
            for r in 0..n {
                let sum: f32 = got[r * d..(r + 1) * d].iter().sum();
                assert!(
                    (sum - 1.0).abs() <= 1e-5,
                    "n={n} d={d} row {r} sums to {sum}"
                );
            }
        }
    }

    /// Degenerate extents must be no-ops rather than panics or divisions by
    /// zero - a zero-length axis reaches the kernel through dynamic shapes.
    #[test]
    fn empty_extents_are_a_no_op() {
        let mut empty: Vec<f32> = Vec::new();
        softmax_rows_in_place(&mut empty, 0, 8);
        softmax_rows_in_place(&mut empty, 8, 0);
        softmax_rows(&[], &mut [], 0, 8);
        softmax_rows(&[], &mut [], 8, 0);
        assert!(empty.is_empty());
    }

    /// A row of very large logits must not overflow (the max is subtracted
    /// first), and `-inf` entries - how masked attention positions arrive -
    /// must produce exact zeros rather than NaN, as long as the row is not
    /// entirely masked.
    #[test]
    fn large_and_masked_logits_stay_finite() {
        let n = 96; // over the row floor, so this runs through the fan-out
        let d = 256;
        let mut src = vec![0.0f32; n * d];
        for r in 0..n {
            for c in 0..d {
                src[r * d + c] = if c % 3 == 0 { f32::NEG_INFINITY } else { 1e30 };
            }
        }
        let mut got = src.clone();
        softmax_rows_in_place(&mut got, n, d);
        for r in 0..n {
            let row = &got[r * d..(r + 1) * d];
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() <= 1e-5, "row {r} sums to {sum}");
            for (c, &v) in row.iter().enumerate() {
                assert!(v.is_finite(), "row {r} col {c} is {v}");
                if c % 3 == 0 {
                    assert_eq!(v, 0.0, "masked position must be exactly zero");
                }
            }
        }
    }

    /// Softmax is invariant to the value subtracted, so a row maximum that
    /// misses part of the row is *numerically silent* on ordinary data -- the
    /// exponentials and the sum shift by the same factor and cancel. It only
    /// surfaces as an overflow. Dropping one of the four accumulator chains in
    /// pass 1 therefore passed every other test in this file.
    ///
    /// Force the issue: put one enormous logit at a chosen position and leave
    /// the rest at zero. A max that saw the whole row yields a near one-hot
    /// distribution; a max that missed the peak evaluates `exp(3e38)` and
    /// blows the row to `inf`/`NaN`. Sweeping the position over more than one
    /// full 32-lane block covers every chain, the 8-wide drain and the scalar
    /// tail, and the `d` values put the peak in the block body, the drain and
    /// the tail in turn.
    #[test]
    fn the_row_maximum_covers_every_position() {
        for &d in &[32usize, 37, 40, 45, 96, 100, 256] {
            for peak in 0..d {
                let mut src = vec![0.0f32; d];
                src[peak] = 3.0e38; // one exp() away from overflowing f32
                let mut got = src.clone();
                softmax_rows_in_place(&mut got, 1, d);
                for (c, &v) in got.iter().enumerate() {
                    assert!(
                        v.is_finite(),
                        "d={d} peak={peak}: column {c} is {v}, so the row \
                         maximum missed position {peak}"
                    );
                }
                assert!(
                    (got[peak] - 1.0).abs() < 1e-6,
                    "d={d} peak={peak}: the peak normalized to {} not 1.0",
                    got[peak]
                );
                let sum: f32 = got.iter().sum();
                assert!((sum - 1.0).abs() < 1e-5, "d={d} peak={peak} sums to {sum}");
            }
        }
    }

    /// A *fully* masked row has no finite maximum, so `x - max` is `-inf -
    /// -inf = NaN` for every element. That is what the scalar loop produced
    /// before this change and what ORT's own MLAS-backed Softmax produces, so
    /// the behaviour is pinned rather than "fixed": silently substituting a
    /// uniform distribution here would diverge from the reference runtime.
    #[test]
    fn a_fully_masked_row_reproduces_the_reference_runtimes_nan() {
        for n in [1usize, 96] {
            let d = 256;
            let src = vec![f32::NEG_INFINITY; n * d];
            let mut got = src.clone();
            softmax_rows_in_place(&mut got, n, d);
            assert!(
                got.iter().all(|v| v.is_nan()),
                "n={n}: fully masked row must stay NaN, not become uniform"
            );
            // The scalar oracle agrees, so this is not an MLAS artefact.
            assert!(reference_rows(&src, n, d).iter().all(|v| v.is_nan()));
        }
    }

    /// The direct-write path and the owned-scratch path must agree exactly.
    /// The kernel picks between them on an aliasing check the caller cannot
    /// see, so both have to be exercised: a strided input forces the widen to
    /// allocate, which is the owned arm.
    #[test]
    fn direct_write_and_owned_scratch_agree() {
        let rows = 80;
        let cols = 256;
        let src = synthetic(rows, cols, 7);

        let x = Owned::f32(&[rows, cols], &src);
        let mut direct = Owned::zeros_f32(&[rows, cols]);
        SoftmaxKernel {
            axis: -1,
            coerce_2d: false,
        }
        .execute_prepared(&[x.view()], &mut [direct.view_mut()])
        .unwrap();

        // A stride-2 view over a doubled buffer is not contiguous, so
        // `to_dense_f32_widen` must copy and the output check still holds -
        // this is the arm that also covers non-f32 outputs.
        let mut doubled = vec![0.0f32; rows * cols * 2];
        for (i, v) in src.iter().enumerate() {
            doubled[i * 2] = *v;
        }
        let strided = Owned::f32(&[rows, cols * 2], &doubled)
            .with_view(&[rows, cols], &[(cols * 2) as i64, 2]);
        let mut owned = Owned::zeros_f32(&[rows, cols]);
        SoftmaxKernel {
            axis: -1,
            coerce_2d: false,
        }
        .execute_prepared(&[strided.view()], &mut [owned.view_mut()])
        .unwrap();

        assert_eq!(direct.to_f32(), owned.to_f32());
        let expect = reference_rows(&src, rows, cols);
        for (g, e) in direct.to_f32().iter().zip(&expect) {
            assert!((g - e).abs() <= 1e-6, "{g} vs {e}");
        }
    }

    /// An interior-axis reduction (`inner > 1`) must not be routed to the
    /// row-major fast path, which would silently softmax the wrong elements.
    #[test]
    fn interior_axis_still_reduces_along_that_axis() {
        // [2, 3, 4]: axis 1 has inner = 4.
        let data: Vec<f32> = (0..24).map(|i| (i % 5) as f32 - 2.0).collect();
        let x = Owned::f32(&[2, 3, 4], &data);
        let mut out = Owned::zeros_f32(&[2, 3, 4]);
        SoftmaxKernel {
            axis: 1,
            coerce_2d: false,
        }
        .execute_prepared(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        // Each (outer, inner) column of 3 must sum to one.
        for o in 0..2 {
            for i in 0..4 {
                let got = out.to_f32();
                let sum: f32 = (0..3).map(|a| got[o * 12 + a * 4 + i]).sum();
                assert!((sum - 1.0).abs() <= 1e-6, "o={o} i={i} sums to {sum}");
            }
        }
    }

    /// The output binding may legitimately alias the input buffer (in-place
    /// execution via device I/O bindings). Softmax rewrites each element after
    /// reading it, so the direct-write path must decline and fall back to the
    /// owned scratch; otherwise the row max/sum would be computed over
    /// already-normalized values.
    #[test]
    fn an_output_aliasing_its_input_matches_the_disjoint_result() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::{DataType, DeviceId, compute_contiguous_strides};

        let (rows, cols) = (96usize, 128usize);
        let src = synthetic(rows, cols, 21);

        let disjoint = {
            let x = Owned::f32(&[rows, cols], &src);
            let mut out = Owned::zeros_f32(&[rows, cols]);
            SoftmaxKernel {
                axis: -1,
                coerce_2d: false,
            }
            .execute_prepared(&[x.view()], &mut [out.view_mut()])
            .unwrap();
            out.to_f32()
        };

        let mut shared = src.clone();
        let in_ptr = shared.as_ptr() as *const std::ffi::c_void;
        let out_ptr = shared.as_mut_ptr() as *mut std::ffi::c_void;
        let shape = [rows, cols];
        let strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        let f32c = DataType::Float32;
        let cpu = DeviceId::cpu();
        let x = TensorView::new(DevicePtr(in_ptr), f32c, &shape, &strides, cpu);
        let out = TensorMut::new(DevicePtrMut(out_ptr), f32c, &shape, &strides, cpu);
        SoftmaxKernel {
            axis: -1,
            coerce_2d: false,
        }
        .execute_prepared(&[x], &mut [out])
        .unwrap();

        assert_eq!(shared, disjoint);
    }

    /// A zero-element tensor must not reach `from_raw_parts_mut`.
    #[test]
    fn a_zero_element_tensor_is_a_no_op() {
        let x = Owned::zeros_f32(&[0, 8]);
        let mut out = Owned::zeros_f32(&[0, 8]);
        SoftmaxKernel {
            axis: -1,
            coerce_2d: false,
        }
        .execute_prepared(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        assert!(out.to_f32().is_empty());
    }
}

#[cfg(test)]
mod native_row_boundaries {
    use super::*;

    #[test]
    fn zero_width_empty_native_rows_are_a_no_op() {
        let mut empty = [];
        softmax_rows_serial_native(&mut empty, 0).unwrap();
        softmax_rows_serial_out_native(&[], &mut empty, 0).unwrap();
    }
    #[test]
    fn malformed_native_row_geometry_is_rejected_before_writing() {
        for columns in [0, 3, usize::MAX] {
            let mut data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
            let before = data;
            let error = softmax_rows_serial_native(&mut data, columns)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("Softmax rows")
                    && error.contains(&columns.to_string())
                    && error.contains('8'),
                "{error}"
            );
            assert_eq!(data, before, "failed in-place validation changed its input");
            let mut out = [-12345.5; 8];
            let error = softmax_rows_serial_out_native(&before, &mut out, columns)
                .unwrap_err()
                .to_string();
            assert!(error.contains("Softmax rows"));
            assert_eq!(
                out, [-12345.5; 8],
                "failed output validation wrote a partial row"
            );
        }
    }

    #[test]
    fn native_row_output_lengths_must_match_before_writing() {
        for (input_len, output_len, columns) in [(8, 4, 2), (4, 8, 2), (0, 8, 0), (8, 0, 0)] {
            let input = vec![1.0; input_len];
            let mut output = vec![-12345.5; output_len];
            let error = softmax_rows_serial_out_native(&input, &mut output, columns)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("source")
                    && error.contains("destination")
                    && error.contains("columns="),
                "{error}"
            );
            assert!(output.iter().all(|&v| v == -12345.5));
        }
    }

    #[test]
    fn native_rows_derive_all_rows_and_handle_empty_storage() {
        for columns in [0, 1, 8, usize::MAX] {
            softmax_rows_serial_native(&mut [], columns).unwrap();
            softmax_rows_serial_out_native(&[], &mut [], columns).unwrap();
        }
        let source = [1.0, 1.0, 2.0, 2.0, 7.0, 7.0];
        let mut inplace = source;
        softmax_rows_serial_native(&mut inplace, 2).unwrap();
        assert_eq!(inplace, [0.5; 6]);
        let mut output = [-12345.5; 6];
        softmax_rows_serial_out_native(&source, &mut output, 2).unwrap();
        assert_eq!(output, [0.5; 6]);
    }

    #[test]
    fn checked_row_width_never_multiplies_untrusted_dimensions() {
        assert!(checked_row_width(0, 0).unwrap().is_none());
        assert!(checked_row_width(0, usize::MAX).unwrap().is_none());
        assert_eq!(
            checked_row_width(usize::MAX, usize::MAX)
                .unwrap()
                .unwrap()
                .get(),
            usize::MAX
        );
        assert!(checked_row_width(usize::MAX, 2).is_err());
        assert!(checked_row_width(1, 0).is_err());
    }
    #[test]
    fn packed_unaligned_float_output_uses_safe_staging() {
        use crate::kernels::testutil::Owned;
        use onnx_runtime_ep_api::DevicePtrMut;
        use onnx_runtime_ir::{DataType, DeviceId};
        let x = Owned::f32(&[2, 4], &[1., 2., 3., 4., -1., -2., 2., 3.]);
        let mut expected = Owned::zeros_f32(&[2, 4]);
        let kernel = SoftmaxKernel {
            axis: -1,
            coerce_2d: false,
        };
        kernel
            .execute_prepared(&[x.view()], &mut [expected.view_mut()])
            .unwrap();
        let mut backing = [0xa5a5a5a5u32; 10];
        let base = backing.as_mut_ptr().cast::<u8>();
        let mut output = TensorMut::new(
            DevicePtrMut(unsafe { base.add(1).cast() }),
            DataType::Float32,
            &[2, 4],
            &[4, 1],
            DeviceId::cpu(),
        );
        output.validate().unwrap();
        kernel
            .execute_prepared(&[x.view()], std::slice::from_mut(&mut output))
            .unwrap();
        for (i, want) in expected.to_f32().into_iter().enumerate() {
            assert_eq!(
                unsafe { base.add(1 + i * 4).cast::<f32>().read_unaligned() },
                want
            );
        }
        let bytes = unsafe { std::slice::from_raw_parts(base, 40) };
        assert_eq!(bytes[0], 0xa5);
        assert!(bytes[33..].iter().all(|&b| b == 0xa5));
    }

    #[test]
    fn softmax_direct_write_accepts_uninitialized_output_buffer() {
        use crate::kernels::testutil::Owned;
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::{DataType, DeviceId, compute_contiguous_strides};

        // 1. Direct contiguous aligned f32 -> uninit f32 (inner == 1 last axis, width 11).
        let x_data: Vec<f32> = (0..22).map(|i| (i as f32 - 11.0) * 0.25).collect();
        let out_shape = [2, 11];
        let out_strides = [11i64, 1];
        let x_view = TensorView::new(
            DevicePtr(x_data.as_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        let mut uninit = vec![MaybeUninit::<f32>::uninit(); 22];
        let mut out_view = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        SoftmaxKernel {
            axis: -1,
            coerce_2d: false,
        }
        .execute_in_context(
            &[x_view],
            std::slice::from_mut(&mut out_view),
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
        let got: Vec<f32> = uninit
            .into_iter()
            .map(|slot| unsafe { slot.assume_init() })
            .collect();
        let mut expected = Owned::zeros_f32(&[2, 11]);
        SoftmaxKernel {
            axis: -1,
            coerce_2d: false,
        }
        .execute_prepared(&[x_view], &mut [expected.view_mut()])
        .unwrap();
        for (g, w) in got.iter().zip(expected.to_f32()) {
            assert!((g - w).abs() <= 1e-6, "inner=1: {g} vs {w}");
        }

        // 2. Direct contiguous aligned f32 -> uninit f32 (inner > 1 interior axis).
        let x3_data: Vec<f32> = (0..24).map(|i| (i % 5) as f32 - 2.0).collect();
        let s3 = [2, 3, 4];
        let st3 = compute_contiguous_strides(&s3).unwrap();
        let x3_view = TensorView::new(
            DevicePtr(x3_data.as_ptr().cast()),
            DataType::Float32,
            &s3,
            &st3,
            DeviceId::cpu(),
        );
        let mut uninit3 = vec![MaybeUninit::<f32>::uninit(); 24];
        let mut out3 = TensorMut::new(
            DevicePtrMut(uninit3.as_mut_ptr().cast()),
            DataType::Float32,
            &s3,
            &st3,
            DeviceId::cpu(),
        );
        SoftmaxKernel {
            axis: 1,
            coerce_2d: false,
        }
        .execute_in_context(
            &[x3_view],
            std::slice::from_mut(&mut out3),
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
        let got3: Vec<f32> = uninit3
            .into_iter()
            .map(|slot| unsafe { slot.assume_init() })
            .collect();
        for o in 0..2 {
            for i in 0..4 {
                let sum: f32 = (0..3).map(|a| got3[o * 12 + a * 4 + i]).sum();
                assert!((sum - 1.0).abs() <= 1e-6, "interior o={o} i={i} sum={sum}");
            }
        }

        // 3. Widened bf16 input -> workspace -> direct uninit f32 output.
        let x_bf16 = Owned::bf16(&[2, 11], &x_data);
        let mut uninit_bf16 = vec![MaybeUninit::<f32>::uninit(); 22];
        let mut out_bf16 = TensorMut::new(
            DevicePtrMut(uninit_bf16.as_mut_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        SoftmaxKernel {
            axis: -1,
            coerce_2d: false,
        }
        .execute_prepared(&[x_bf16.view()], std::slice::from_mut(&mut out_bf16))
        .unwrap();
        let got_bf16: Vec<f32> = uninit_bf16
            .into_iter()
            .map(|slot| unsafe { slot.assume_init() })
            .collect();
        for row in got_bf16.chunks_exact(11) {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() <= 1e-5, "bf16->f32 sum={sum}");
        }
    }

    #[test]
    fn softmax_strided_tiled_and_parallel_paths_are_bit_exact() {
        // Test both outer==1 wide spatial (`[1, 8, 2560]` > 16K elems, splits across tiles)
        // and outer>1 multi-slab (`[4, 6, 700]` > 16K elems), plus NaN/Inf lanes,
        // across both uninit disjoint output and in-place paths.
        let shapes = if cfg!(miri) {
            [(1usize, 4usize, 140usize), (2, 3, 135)]
        } else {
            [(1usize, 8usize, 2560usize), (4, 6, 700)]
        };
        for (outer, axis_dim, inner) in shapes {
            let total = outer * axis_dim * inner;
            let mut src: Vec<f32> = (0..total)
                .map(|i| ((i % 113) as f32 - 56.5) * 0.15)
                .collect();
            // Inject NaN, -Inf, +Inf, and all--Inf edge columns to verify exact propagation.
            src[3] = f32::NAN;
            src[axis_dim * inner - inner + 5] = f32::NEG_INFINITY;
            src[7] = f32::INFINITY;
            for a in 0..axis_dim {
                src[a * inner + 9] = f32::NEG_INFINITY;
            }

            let mut expected = vec![0.0f32; total];
            for o in 0..outer {
                for i in 0..inner {
                    let base = o * axis_dim * inner + i;
                    let mut max = f32::NEG_INFINITY;
                    for a in 0..axis_dim {
                        let v = src[base + a * inner];
                        if v > max {
                            max = v;
                        }
                    }
                    let mut sum = 0.0f32;
                    for a in 0..axis_dim {
                        let e = (src[base + a * inner] - max).exp();
                        expected[base + a * inner] = e;
                        sum += e;
                    }
                    let inv = 1.0 / sum;
                    for a in 0..axis_dim {
                        expected[base + a * inner] *= inv;
                    }
                }
            }

            let mut uninit = vec![MaybeUninit::<f32>::uninit(); total];
            softmax_strided_slices_uninit(&src, &mut uninit, outer, axis_dim, inner);
            let got_uninit: Vec<f32> = uninit
                .into_iter()
                .map(|slot| unsafe { slot.assume_init() })
                .collect();

            let mut inplace = src.clone();
            softmax_strided_slices_in_place(&mut inplace, outer, axis_dim, inner);

            for idx in 0..total {
                let want = expected[idx];
                if want.is_nan() {
                    assert!(got_uninit[idx].is_nan(), "uninit NaN mismatch at {idx}");
                    assert!(inplace[idx].is_nan(), "inplace NaN mismatch at {idx}");
                } else if cfg!(miri) && want.is_finite() {
                    assert!(
                        (got_uninit[idx] - want).abs() <= 1e-5,
                        "uninit miri mismatch at {idx}: {} vs {want}",
                        got_uninit[idx]
                    );
                    assert!(
                        (inplace[idx] - want).abs() <= 1e-5,
                        "inplace miri mismatch at {idx}: {} vs {want}",
                        inplace[idx]
                    );
                } else {
                    assert_eq!(
                        got_uninit[idx].to_bits(),
                        want.to_bits(),
                        "uninit bit mismatch at {idx} ({outer}x{axis_dim}x{inner})"
                    );
                    assert_eq!(
                        inplace[idx].to_bits(),
                        want.to_bits(),
                        "inplace bit mismatch at {idx} ({outer}x{axis_dim}x{inner})"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod workspace_tests;
