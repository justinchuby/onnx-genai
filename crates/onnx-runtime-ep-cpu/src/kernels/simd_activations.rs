//! Vectorised transcendental primitives for the activation family (`Tanh`,
//! `Sigmoid`, `Erf`, `Gelu` in both its exact and tanh forms, `FastGelu`,
//! `QuickGelu`, `BiasGelu`).
//!
//! The MLAS-derived algorithms and coefficients retain Microsoft's MIT
//! copyright and permission notice in this crate's `MLAS_LICENSE`, independently
//! of the optional reference/vendor crate.
//!
//! # Why this exists
//!
//! The scalar kernels evaluate one `libm` transcendental per element. On this
//! class of hardware a dependent `tanhf` is ~13 ns and `f64::tanh` ~25 ns per
//! element, which is roughly two orders of magnitude above what ONNX Runtime
//! achieves for the same op. ORT's advantage is not algorithmic: MLAS ships
//! hand-written FMA3 kernels (`lib/x86_64/{Tanh,Logistic,Erf}KernelFma3.S`)
//! that evaluate a *polynomial* over a clamped range, eight lanes at a time,
//! with no branches and no libm call.
//!
//! This module reproduces those approximations in safe-ish Rust over
//! architecture intrinsics (AVX2, plus NEON for Erf and exact GELU), without
//! linking an external math-kernel library.
//!
//! # Numerical contract
//!
//! * The polynomials and their evaluation order are taken verbatim from
//!   `MlasTanhConstants` / `MlasLogisticConstants` (which MLAS in turn took
//!   from Eigen) and `MlasErfConstants`, so a build using this path tracks
//!   ORT's own CPU output.
//! * `erf` is the one member of the family whose scalar fallback is *more*
//!   accurate than its vector path: `libm::erf` is correctly rounded, MLAS's
//!   polynomial is only faithfully rounded (measured worst error 5.96e-8 =
//!   1 ulp below 1.0, over a 400 003-point sweep of `[-6, 6]` plus both branch
//!   boundaries). That is the same trade ORT itself makes, and 1 ulp is two
//!   orders of magnitude inside the conformance suite's `rtol=1e-4`.
//! * MLAS clamps its input to the polynomial's valid band and returns the
//!   polynomial value at the clamp point; this module *saturates* instead,
//!   substituting the exact limit outside the band. On this host the two
//!   agree bit-for-bit everywhere they were probed, `±Inf` included: the
//!   vendored `MlasComputeLogistic` returns exactly `0.0` for `sigmoid(-Inf)`
//!   and for every `x <= -18`. That is not an underflow: at the clamp point
//!   the rational evaluates to `-5.96e-8`, and `logistic.cpp`'s own *output*
//!   clamp (`std::clamp((p / q) + 0.5f, 0.0f, 1.0f)`) pins that negative
//!   value to `0.0`. Saturation is therefore an *equivalent* formulation that
//!   makes the endpoints exact by construction rather than by that accident —
//!   it is not a correctness win, and earlier revisions of this comment
//!   wrongly claimed clamping leaked `1.5e-8` at `-Inf`. It is still the
//!   formulation worth keeping: it is exact for any future constant set, and
//!   it costs nothing measurable. Note that saturation is *not* correctly
//!   rounded at the very edge of the `tanh` band: `sigmoid(18) = 1 - 1.523e-8`
//!   does round to `1.0f32`, but `tanh(9) = 1 - 3.046e-8` rounds to
//!   `0.99999994` (`0x3F7FFFFF`) because `3.046e-8` exceeds the `2.98e-8`
//!   half-ulp threshold below `1.0`. `tanh` only rounds to `1.0f32` from
//!   `|x| >= 9.010914` (the first f32 whose `tanh` does), so the substituted
//!   `±1` is one ulp high on `9 < |x| < 9.010914`. MLAS and ORT return `1.0`
//!   there too, the scaled error is `6.62e-9` against the module's asserted
//!   `4e-7` bound, and the alternative in that range is the rational's own
//!   out-of-range overshoot, so this is accepted rather than special-cased.
//! * `NaN` propagates unchanged. Both the clamp (`maxps`/`minps` with the
//!   value as the *second* operand, matching MLAS) and the saturation selects
//!   (ordered compares, which are false for `NaN`) preserve it. Measured
//!   against ORT 1.28.0 CPU, the payload and sign survive exactly
//!   (`0x7FC01234 -> 0x7FC01234`) and a signalling `NaN` is quieted with its
//!   payload kept (`0x7F800001 -> 0x7FC00001`), on both the vector and the
//!   scalar path.
//! * Signed zero is preserved: the numerator is odd, so `p * (-0.0) = -0.0`
//!   and `-0.0 / q = -0.0`.
//! * **Two deliberate divergences from ORT**, both verified by running ORT
//!   1.28.0 on identical inputs. Over 140 probed `(function, special value)`
//!   pairs these are the only two disagreements; in 32 of the remaining pairs
//!   this vector path matches ORT where the exact-libm scalar fallback does
//!   not.
//!     1. `tanh` is pinned to `[-1, 1]` (see the note at the pin site); ORT
//!        returns `1.0000001` at `x = 8.442762`.
//!     2. `tanh_gelu(-Inf)` and `quick_gelu(-Inf)` return `+0.0`, the
//!        mathematical limit; ORT evaluates `-Inf * 0` and returns `NaN`.
//!        ONNX does not specify either. The limit is pinned by
//!        `gelu_special_values`; the scalar fallback and the f64 references
//!        agree only because they carry the same explicit `-Inf` guard, so
//!        that agreement documents intent rather than corroborating it.
//!
//! # ISA dependence
//!
//! Dispatch is by runtime feature detection and only ever *adds* a path:
//! without an applicable AVX2+FMA or NEON path the exact scalar closure is used.
//! As with ORT, this means results can differ by
//! ~1e-7 relative between an AVX2 host and a non-AVX2 host. Tests therefore
//! assert an error bound against an `f64` reference rather than bit equality.

#![allow(clippy::excessive_precision)]

use crate::dtype::{output_direct_write_eligible, slice_byte_range, write_dense_f32_narrow};
use onnx_runtime_ep_api::{Result, TensorMut};

// ---------------------------------------------------------------------------
// Direct-write plumbing
// ---------------------------------------------------------------------------

/// Apply `f` to `x` and land the result in `out`, writing straight into the
/// output tensor's storage whenever that is sound.
///
/// The obvious spelling — `let mut y = vec![0.0; n]; f(&x, &mut y);
/// write_dense_f32_narrow(op, out, &y)` — makes three passes over the data
/// (zero the scratch, compute into it, copy it out) plus an allocation. At
/// prefill sizes the activation itself is a handful of cycles per element, so
/// those extra passes, not the arithmetic, set the runtime: they cost more than
/// the kernel.
///
/// So when [`output_direct_write_eligible`] says the output is a contiguous,
/// host-visible, correctly-sized `f32` buffer that does *not* alias the input we
/// still have to read, `f` writes into it in place and the scratch disappears.
/// Any other case — f16/bf16/f64 output, a strided view, a device pointer, or
/// an in-place `y = act(y)` node where the ranges do overlap — falls back to the
/// owned buffer, which is exactly the situation `write_dense_f32_narrow` exists
/// to handle. Correctness never depends on which arm runs.
///
/// `f` must be a pure elementwise map: `y[i]` may depend on `x[i]` but on no
/// other index. The narrow-output arm below evaluates it in chunks, so a
/// closure that reads across lanes — a row-broadcast bias, say — would see a
/// different window per chunk. Those callers exist ([`write_mapped_reading`]'s
/// `also_read` cases), and declaring their extra range is what keeps them off
/// the chunked path; the gate is structural rather than a convention.
macro_rules! write_mapped {
    ($op:expr, $out:expr, $x:expr, $f:expr $(,)?) => {{
        match ($op, &mut *$out) {
            (op, out) => {
                $crate::kernels::simd_activations::prepare_mapped_reading(op, out, $x, &[], $f)
                    .and_then(|prepared| {
                        $crate::kernels::simd_activations::finish_mapped(op, out, prepared)
                    })
            }
        }
    }};
}
pub(crate) use write_mapped;

/// Bulk `f32` → 16-bit narrow writing through a raw pointer so uninitialized
/// `HostAllocator` output buffers remain sound.
///
/// # Safety
/// The caller must have confirmed the corresponding ISA is available and that
/// `dst` points to at least `src.len()` writable, 2-byte aligned `u16` slots
/// disjoint from `src`.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", not(miri))
))]
type NarrowFn = unsafe fn(&[f32], *mut u16);

/// End of the fused-narrow chunk starting at `start`, for a tensor of `n`.
///
/// Two properties matter, and both are about staying bit-identical to a single
/// whole-tensor pass rather than about speed:
///
/// * **No short chunk.** `dispatch!` picks the scalar path for any slice below
///   [`SIMD_MIN_LEN`], and scalar and vector are not bit-identical for the
///   approximated kernels. A tensor of `NARROW_CHUNK + 16` elements split
///   naively would run its last 16 elements scalar where one pass would have
///   run them vectorised. So a trailing remainder below `SIMD_MIN_LEN` is
///   absorbed into the chunk before it instead of becoming its own.
/// * **Lane-aligned boundaries.** `NARROW_CHUNK` is a multiple of 8, so every
///   boundary lands where the 8-wide vector run would have been anyway and the
///   scalar remainder is the same `n % 8` elements either way.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", not(miri))
))]
fn chunk_end(start: usize, n: usize) -> usize {
    let end = (start + NARROW_CHUNK).min(n);
    if n - end < SIMD_MIN_LEN { n } else { end }
}

/// Elements of `f32` scratch held between the kernel and the narrow when the
/// two are fused.
///
/// 8192 f32 is 32 KiB, so a chunk's intermediate is still in L1/L2 when the
/// narrow reads it back. The unfused path allocated one buffer the size of the
/// whole tensor and made three passes over it — widen, compute, narrow — which
/// on a 1 Mi tensor is 4 MB streamed twice more than it needs to be.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", not(miri))
))]
pub(crate) const NARROW_CHUNK: usize = 8192;

/// [`write_mapped`] for closures that read a slice *besides* `x`.
///
/// The disjointness check has to cover every buffer the closure still reads
/// once we start writing, not just the primary input. FastGelu's bias is the
/// motivating case: it is a `Cow::Borrowed` view of the bias tensor whenever
/// that tensor is contiguous `f32`, so it is live borrowed storage, and the
/// fused kernel re-reads it for every row. Were it ever handed to us aliasing
/// the output, writing row 0 would corrupt the bias that every later row still
/// depends on — and we would be holding `&mut` and `&` over the same bytes.
/// Callers declare those extra ranges here and the direct-write arm is skipped
/// when any of them overlaps the output.
#[cfg(test)]
macro_rules! write_mapped_reading {
    ($op:expr, $out:expr, $x:expr, $also_read:expr, $f:expr $(,)?) => {{
        match ($op, &mut *$out) {
            (op, out) => $crate::kernels::simd_activations::prepare_mapped_reading(
                op, out, $x, $also_read, $f,
            )
            .and_then(|prepared| {
                $crate::kernels::simd_activations::finish_mapped(op, out, prepared)
            }),
        }
    }};
}

// Overlapping inputs cannot remain function arguments while their backing is
// written through a raw output pointer: Miri strongly protects those shared
// references until this function returns. Compute first, then let the macros
// publish the owned result only after every read argument and captured read has
// left `prepare_mapped_reading`.
pub(crate) enum PreparedMapped {
    Complete,
    Owned(Vec<f32>),
}

pub(crate) fn finish_mapped(op: &str, out: &mut TensorMut, prepared: PreparedMapped) -> Result<()> {
    match prepared {
        PreparedMapped::Complete => Ok(()),
        PreparedMapped::Owned(values) => write_dense_f32_narrow(op, out, &values),
    }
}

/// [`write_mapped`] for row-broadcast closures (e.g. `BiasGelu`/`FastGelu`)
/// whose input consists of independent rows of `width` elements.
///
/// Chunks by whole rows into an L1-resident staging buffer (preserving the
/// `SIMD_MIN_LEN` tail absorption so bit-identity with single-pass execution is
/// maintained) and copies via raw pointers into `out`, staying sound on
/// uninitialized `HostAllocator` outputs without whole-tensor allocations.
macro_rules! write_mapped_rows {
    ($op:expr, $out:expr, $x:expr, $width:expr, $also_read:expr, $f:expr $(,)?) => {{
        match ($op, &mut *$out) {
            (op, out) => $crate::kernels::simd_activations::prepare_mapped_rows(
                op, out, $x, $width, $also_read, $f,
            )
            .and_then(|prepared| {
                $crate::kernels::simd_activations::finish_mapped(op, out, prepared)
            }),
        }
    }};
}
pub(crate) use write_mapped_rows;

/// Zero-allocation partition of `0..total_len` into nominal `chunk`-sized task
/// ranges, absorbing any trailing remainder shorter than [`SIMD_MIN_LEN`] into
/// the preceding task so no worker falls back to scalar arithmetic when the
/// full tensor is above the vector threshold.
#[cfg(not(miri))]
struct StagedRanges {
    total_len: usize,
    chunk: usize,
    count: usize,
}

#[cfg(not(miri))]
impl StagedRanges {
    fn new(total_len: usize, chunk: usize) -> Self {
        debug_assert!(chunk > 0 && chunk < total_len);
        let mut count = total_len.div_ceil(chunk);
        if count >= 2 && total_len - (count - 1) * chunk < SIMD_MIN_LEN {
            count -= 1;
        }
        Self {
            total_len,
            chunk,
            count,
        }
    }

    #[inline]
    fn range(&self, index: usize) -> (usize, usize) {
        let start = index * self.chunk;
        let end = if index + 1 == self.count {
            self.total_len
        } else {
            start + self.chunk
        };
        (start, end - start)
    }
}

/// Dispatches staged uninitialized writes using the same host-pool (`HOST_MIN_LEN`)
/// and native `task_runtime` (`PAR_MIN_LEN`) split policy as [`run_chunked`],
/// absorbing undersized tails via [`StagedRanges`] without heap allocation.
///
/// `#[inline(never)]` keeps this cold dispatch machinery out of hot inner loops.
#[cfg(not(miri))]
#[inline(never)]
fn dispatch_staged_uninit<F>(
    x: &[f32],
    out_uninit: &mut [std::mem::MaybeUninit<f32>],
    row_width: Option<usize>,
    run_range: F,
) where
    F: Fn(&[f32], &mut [std::mem::MaybeUninit<f32>]) + Sync,
{
    let n = x.len();
    if n < HOST_MIN_LEN
        || force_serial()
        || onnx_runtime_ep_api::host_parallel::in_host_task()
        || crate::task_runtime::pool::in_task()
    {
        serial_scope(|| run_range(x, out_uninit));
        return;
    }

    struct UninitRangeTable {
        src: *const f32,
        dst: *mut std::mem::MaybeUninit<f32>,
        ranges: StagedRanges,
    }
    // SAFETY: `ranges` partitions `0..n` into strictly disjoint half-open
    // intervals; each index runs at most once on one worker.
    unsafe impl Sync for UninitRangeTable {}

    impl UninitRangeTable {
        unsafe fn run<F>(&self, index: usize, run_range: &F)
        where
            F: Fn(&[f32], &mut [std::mem::MaybeUninit<f32>]),
        {
            let (start, len) = self.ranges.range(index);
            // SAFETY: `(start, len)` is in-bounds and disjoint across indices.
            let (src, dst) = unsafe {
                (
                    core::slice::from_raw_parts(self.src.add(start), len),
                    core::slice::from_raw_parts_mut(self.dst.add(start), len),
                )
            };
            serial_scope(|| run_range(src, dst));
        }
    }

    if let Some(host) = onnx_runtime_ep_api::host_parallel::current() {
        if host.prefer_host() {
            let split = match row_width {
                Some(width) => host_chunk_len_rows(n, width),
                None => host_chunk_len(n),
            };
            if let Some((chunk, _)) = split {
                let ranges = StagedRanges::new(n, chunk);
                if ranges.count >= 2 {
                    let count = ranges.count;
                    let table = UninitRangeTable {
                        src: x.as_ptr(),
                        dst: out_uninit.as_mut_ptr(),
                        ranges,
                    };
                    let table = &table;
                    host.run(count, &|index| {
                        // SAFETY: `HostParallel::run` invokes each index in `0..count` once.
                        unsafe { table.run(index, &run_range) };
                    });
                    return;
                }
            }
        }
        serial_scope(|| run_range(x, out_uninit));
        return;
    }

    if n >= PAR_MIN_LEN && rayon::current_thread_index().is_none() {
        let threads = crate::task_runtime::planning_width();
        let chunk = match row_width {
            Some(width) => par_chunk_len_rows(n, width, threads),
            None => par_chunk_len(n, threads),
        };
        if let Some(chunk) = chunk {
            let ranges = StagedRanges::new(n, chunk);
            if ranges.count >= 2 {
                let count = ranges.count;
                let table = UninitRangeTable {
                    src: x.as_ptr(),
                    dst: out_uninit.as_mut_ptr(),
                    ranges,
                };
                let table = &table;
                crate::task_runtime::for_each_range(count, 1, |start_idx, end_idx| {
                    for index in start_idx..end_idx {
                        // SAFETY: `for_each_range` partitions `0..count` into disjoint ranges.
                        unsafe { table.run(index, &run_range) };
                    }
                });
                return;
            }
        }
    }

    serial_scope(|| run_range(x, out_uninit));
}

/// L1-staged elementwise f32 writer into potentially uninitialized `out_uninit`.
///
/// Chunks into `8192`-element L1 buffers (absorbing any trailing `< SIMD_MIN_LEN`
/// elements so vector/scalar dispatch stays bit-identical to a single pass),
/// preserves the host-pool (`HOST_MIN_LEN`) and Rayon (`PAR_MIN_LEN`) split
/// policies with tail-merged task boundaries on non-Miri builds, and copies
/// each chunk via `copy_nonoverlapping` so `&mut [f32]` is never formed over
/// uninitialized `HostAllocator` output storage.
pub(crate) fn write_f32_staged_uninit<F>(
    x: &[f32],
    out_uninit: &mut [std::mem::MaybeUninit<f32>],
    f: F,
) where
    F: Fn(&[f32], &mut [f32]) + Sync,
{
    assert_eq!(x.len(), out_uninit.len());
    let n = x.len();
    if n == 0 {
        return;
    }
    const STAGE_CHUNK: usize = 8192;
    let run_staged = |src: &[f32], dst: &mut [std::mem::MaybeUninit<f32>]| {
        let len = src.len();
        let mut stage = [0.0f32; STAGE_CHUNK + SIMD_MIN_LEN];
        let mut start = 0usize;
        while start < len {
            let mut end = (start + STAGE_CHUNK).min(len);
            if len - end < SIMD_MIN_LEN {
                end = len;
            }
            let chunk_len = end - start;
            let buf = &mut stage[..chunk_len];
            f(&src[start..end], buf);
            // SAFETY: `dst[start..end]` is disjoint from `buf` and covers
            // `chunk_len` aligned writable `f32` slots.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buf.as_ptr(),
                    dst[start..end].as_mut_ptr().cast::<f32>(),
                    chunk_len,
                );
            }
            start = end;
        }
    };

    #[cfg(not(miri))]
    {
        dispatch_staged_uninit(x, out_uninit, None, run_staged);
    }
    #[cfg(miri)]
    {
        serial_scope(|| run_staged(x, out_uninit));
    }
}

pub(crate) fn prepare_mapped_rows<F>(
    op: &str,
    out: &mut TensorMut,
    x: &[f32],
    width: usize,
    also_read: &[core::ops::Range<usize>],
    f: F,
) -> Result<PreparedMapped>
where
    F: Fn(&[f32], &mut [f32]) + Sync,
{
    crate::dtype::validate_host_output(op, out)?;
    let n = x.len();
    let mut reads = Vec::with_capacity(1 + also_read.len());
    reads.push(slice_byte_range(x));
    reads.extend_from_slice(also_read);
    if output_direct_write_eligible(out, n, &reads) {
        if n == 0 {
            return Ok(PreparedMapped::Complete);
        }
        if width != 0 && n.is_multiple_of(width) {
            // SAFETY: `output_direct_write_eligible` confirmed a validated,
            // aligned, contiguous Host Float32 tensor holding `n` elements
            // disjoint from `x` and `also_read`. Writing through
            // `&mut [MaybeUninit<f32>]` stays sound on uninitialized outputs.
            let out_uninit = unsafe {
                std::slice::from_raw_parts_mut(out.data_ptr_mut::<std::mem::MaybeUninit<f32>>(), n)
            };
            const STAGE_TARGET: usize = 8192;
            let min_rows_for_simd = SIMD_MIN_LEN.div_ceil(width).max(1);
            let rows_per_stage = (STAGE_TARGET / width).max(min_rows_for_simd);
            // Only whole rows whose total elements are strictly `< SIMD_MIN_LEN`
            // can ever be absorbed into a stage; for `width >= SIMD_MIN_LEN`
            // this is 0 so common widths like 4096 stay entirely on the stack.
            let max_absorbed_rows = (SIMD_MIN_LEN - 1) / width;
            let max_stage_elems_cap = rows_per_stage
                .saturating_add(max_absorbed_rows)
                .saturating_mul(width);
            let run_row_range = |src: &[f32], dst: &mut [std::mem::MaybeUninit<f32>]| {
                let total_rows = src.len() / width;
                let needed = max_stage_elems_cap.min(src.len());
                let mut stack_buf = [0.0f32; STAGE_TARGET + SIMD_MIN_LEN];
                let mut heap_buf = Vec::new();
                let stage_storage: &mut [f32] = if needed <= stack_buf.len() {
                    &mut stack_buf[..needed]
                } else {
                    heap_buf.resize(needed, 0.0);
                    &mut heap_buf
                };
                let mut row = 0usize;
                while row < total_rows {
                    let mut end_row = (row + rows_per_stage).min(total_rows);
                    if (total_rows - end_row) * width < SIMD_MIN_LEN {
                        end_row = total_rows;
                    }
                    let start = row * width;
                    let end = end_row * width;
                    let len = end - start;
                    let mid = &mut stage_storage[..len];
                    f(&src[start..end], mid);
                    // SAFETY: `dst[start..end]` covers `len` aligned writable slots disjoint from `mid`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            mid.as_ptr(),
                            dst[start..end].as_mut_ptr().cast::<f32>(),
                            len,
                        );
                    }
                    row = end_row;
                }
            };
            #[cfg(not(miri))]
            {
                dispatch_staged_uninit(x, out_uninit, Some(width), run_row_range);
            }
            #[cfg(miri)]
            {
                serial_scope(|| run_row_range(x, out_uninit));
            }
            return Ok(PreparedMapped::Complete);
        }
    }
    let mut y = vec![0.0f32; n];
    serial_scope(|| f(x, &mut y));
    Ok(PreparedMapped::Owned(y))
}

pub(crate) fn prepare_mapped_reading<F>(
    op: &str,
    out: &mut TensorMut,
    x: &[f32],
    also_read: &[core::ops::Range<usize>],
    f: F,
) -> Result<PreparedMapped>
where
    F: Fn(&[f32], &mut [f32]) + Sync,
{
    crate::dtype::validate_host_output(op, out)?;
    let n = x.len();
    let eligible = if also_read.is_empty() {
        output_direct_write_eligible(out, n, &[slice_byte_range(x)])
    } else {
        let mut reads = Vec::with_capacity(1 + also_read.len());
        reads.push(slice_byte_range(x));
        reads.extend_from_slice(also_read);
        output_direct_write_eligible(out, n, &reads)
    };
    if eligible {
        if n == 0 {
            return Ok(PreparedMapped::Complete);
        }
        if also_read.is_empty() {
            // SAFETY: `output_direct_write_eligible` confirmed a validated,
            // aligned, contiguous Host Float32 tensor holding `n` elements
            // disjoint from `x`. Staging through L1 and writing via raw
            // pointers stays sound on uninitialized `HostAllocator` outputs.
            let dst_uninit = unsafe {
                std::slice::from_raw_parts_mut(out.data_ptr_mut::<std::mem::MaybeUninit<f32>>(), n)
            };
            write_f32_staged_uninit(x, dst_uninit, f);
            return Ok(PreparedMapped::Complete);
        }
    }
    // Fuse the kernel and the narrow for a contiguous 16-bit output, the shape
    // every f16/bf16 activation lands in. Chunking keeps each intermediate in
    // L1 instead of writing a tensor-sized `f32` buffer out to memory and
    // reading all of it back.
    //
    // The result stays bit-identical to the unfused arm, but that takes more
    // than the kernel being elementwise: `dispatch!` picks scalar or vector
    // from the length of the slice it is handed, and the two are *not*
    // bit-identical for the approximated kernels. So a chunk must never be
    // shorter than `SIMD_MIN_LEN` unless it is the whole tensor, and every
    // boundary must be a multiple of the 8-wide lane so the vector run lines
    // up with where it would have fallen in one pass. `chunk_end` maintains
    // both.
    #[cfg(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "aarch64", not(miri))
    ))]
    if also_read.is_empty() && n != 0 && out.is_contiguous() && out.numel() == n {
        use onnx_runtime_ir::DataType;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let narrow: Option<NarrowFn> = {
            use crate::dtype::{bf16x, f16c};
            match out.dtype {
                DataType::Float16 if f16c::available() => Some(f16c::narrow_ptr),
                DataType::BFloat16 if bf16x::available() => Some(bf16x::narrow_ptr),
                _ => None,
            }
        };
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        let narrow: Option<NarrowFn> = match out.dtype {
            DataType::Float16 => Some(crate::dtype::neon_f32_to_f16_bulk_ptr),
            DataType::BFloat16 => Some(crate::dtype::neon_f32_to_bf16_bulk_ptr),
            _ => None,
        };
        if let Some(narrow) = narrow {
            let out_ptr = out.data_ptr_mut::<u16>();
            let out_bytes = n
                .checked_mul(2)
                .and_then(|bytes| (out_ptr as usize).checked_add(bytes))
                .map(|end| (out_ptr as usize)..end);
            let x_bytes = slice_byte_range(x);
            // Mixed-dtype callers can still borrow x from the output's bytes.
            // Verify alignment, non-wrapping extent, and disjointness; write
            // through raw pointers so uninitialized HostAllocator outputs stay sound.
            if out_ptr.is_aligned()
                && let Some(out_bytes) = out_bytes
                && !crate::dtype::byte_ranges_overlap(&x_bytes, &out_bytes)
            {
                // The final chunk can absorb a short tail, so size for that.
                let mut scratch = vec![0.0f32; (NARROW_CHUNK + SIMD_MIN_LEN).min(n)];
                // Serial for the same reason the unfused arm is: see `serial_scope`.
                serial_scope(|| {
                    let mut start = 0;
                    while start < n {
                        let end = chunk_end(start, n);
                        let mid = &mut scratch[..end - start];
                        f(&x[start..end], mid);
                        // SAFETY: ISA availability, alignment, and disjointness
                        // were verified above; `start..end` lies within `0..n`.
                        unsafe { narrow(mid, out_ptr.add(start)) };
                        start = end;
                    }
                });
                return Ok(PreparedMapped::Complete);
            }
        }
    }
    let mut y = vec![0.0f32; n];
    // Serial on purpose: see `serial_scope`. This arm always ends in a full
    // serial pass over `y`, so splitting the kernel only costs locality.
    serial_scope(|| f(x, &mut y));
    Ok(PreparedMapped::Owned(y))
}

/// Smallest slice length for which the vector path is worth its dispatch
/// overhead. Below this the scalar loop wins (measured: crossover sits between
/// 8 and 32 elements; 32 is the conservative side of it).
///
/// Only the `x86_64` dispatch arms consult this, but the tests below use it as
/// a length unit on every architecture, so it stays compiled rather than
/// `cfg`-gated.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) const SIMD_MIN_LEN: usize = 32;

/// Smallest slice length worth splitting across threads.
///
/// These kernels are memory-bound at length, so the payoff is real bandwidth,
/// not arithmetic: one core cannot saturate this socket's memory controllers.
/// Below the threshold the fork/join costs more than the work it hands out, so
/// the split has to earn its place.
///
/// **This threshold is set by what the split costs inside a real session, not
/// by what it costs in a benchmark loop.** A rayon worker parks when it runs
/// out of work, and a session hands the pool one short burst per node with
/// non-trivial gaps in between, so nearly every call pays to wake the pool
/// again. A tight benchmark loop never sees that, because it keeps the workers
/// spinning. Measured through a real ORT session, our EP against ORT's CPU EP
/// on the same graph and the same input:
///
/// | elements | `PAR_MIN_LEN` 16 Ki | `PAR_MIN_LEN` 1 Mi |
/// |---|---|---|
/// | 16384 | 0.19x | 1.20x |
/// | 32768 | 0.17x | 1.43x |
/// | 65536 | 0.16x | 1.60x |
/// | 131072 | 0.21x | 1.68x |
/// | 262144 | 0.98x | 1.80x |
///
/// (`Sqrt`, f32, ORT 1.28.0. Both sides at `intra_op_num_threads = 1`; ours
/// additionally at `RAYON_NUM_THREADS = 32`, so the comparison is our
/// *parallel* kernel against single-threaded ORT — which is what makes the
/// wake-up visible. p50 of 200 interleaved runs, our EP's assignment asserted
/// from ORT's profiler.) The wake-up costs ~50 us and the work below a megabyte is worth less
/// than that, so the old 16 Ki threshold turned a 1.2-1.8x win into a 5x loss
/// on exactly the sizes a decode step uses.
///
/// One threshold for every kernel is a simplification, and a measured one.
/// A later 16-thread sweep found the expensive kernels want it lower: dropping
/// `PAR_MIN_LEN` to 256 Ki made `Gelu` 1.26-2.35x faster over 256 Ki - 2 Mi,
/// `Erf` 1.23-1.78x and `FastGelu` 1.28-2.03x, while making `Sqrt` at 256 Ki
/// *2.3x slower*. Break-even scales with per-element cost, and `Sqrt` — the
/// cheapest, most bandwidth-bound kernel here — is the one this constant was
/// derived from, so it is conservative for the transcendentals. Splitting it
/// into a per-kernel cost class needs the class plumbed through four generic
/// entry points and is left to a follow-up; this value is the safe one,
/// because being too high costs throughput while being too low cost 5x.
///
/// Kept well above [`SIMD_MIN_LEN`] so that every chunk is still long enough to
/// take the vector path. That matters for more than speed: the scalar and
/// vector paths are not bit-identical for the approximated kernels, so a chunk
/// that fell back to scalar would make the result depend on the thread count.
pub(crate) const PAR_MIN_LEN: usize = 1_048_576;

/// Minimum elements per thread.
///
/// A chunk shorter than this spends more time waking the worker that runs it
/// than the worker saves. At the measured ~50 us wake-up and ~0.3 ns/element,
/// break-even is around 160 Ki elements per chunk; 256 Ki keeps a margin and
/// still splits a 4 Mi prefill sixteen ways.
const PAR_MIN_CHUNK: usize = 262_144;

thread_local! {
    /// Set while a caller has to keep the f32 kernel on one thread.
    ///
    /// The f16/bf16 activations are a sandwich: widen the input into an f32
    /// scratch, run the kernel, narrow the scratch back. Only the middle layer is
    /// parallelisable here, and splitting just that layer measured *slower* than
    /// leaving it alone — on a 2M-element prefill, Sqrt/f16 dropped to 0.59x and
    /// Tanh/f16 to 0.79x against the same binary at one thread. Spreading the
    /// scratch across sixteen private caches only to have a serial narrow pull all
    /// 8 MB of it back costs more locality than the arithmetic saves, and it makes
    /// the result wildly variable (bf16 prefill ranged 1.6-3.4 ns/element across
    /// repeats where f32 held to +/-5%).
    ///
    /// So the narrow-output arm of `write_mapped_reading` runs the kernel under
    /// this guard and takes the serial path, which is exactly what it did before.
    /// The fix for f16/bf16 is to fuse widen, compute and narrow into a single
    /// pass per chunk so each thread keeps its slice in L2 — a different change,
    /// and one that has to be measured on its own.
    static FORCE_SERIAL: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// Runs `f` with the elementwise kernels' parallel split disabled.
///
/// Restores the previous value on unwind as well as on return. A leaked flag
/// would only cost speed, never correctness -- serial and parallel results are
/// bit-identical -- but it would leave that thread quietly serialised for every
/// later activation, which is a hard bug to find afterwards.
pub(crate) fn serial_scope<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCE_SERIAL.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(FORCE_SERIAL.with(|c| c.replace(true)));
    f()
}

#[inline]
fn force_serial() -> bool {
    FORCE_SERIAL.with(core::cell::Cell::get)
}

/// Chunk length for [`run_chunked`], or `None` to run the slice in one call.
///
/// Split out from the execution so the boundaries can be swept over thread
/// counts this machine does not have. Rounding to eight lanes keeps every
/// chunk on an AVX2 vector boundary, and the [`PAR_MIN_CHUNK`] floor keeps
/// each one long enough to stay on the vector path — a chunk that fell back to
/// scalar would round differently from its neighbours.
#[inline]
fn par_chunk_len(len: usize, threads: usize) -> Option<usize> {
    if threads < 2 {
        return None;
    }
    let chunk = len.div_ceil(threads).max(PAR_MIN_CHUNK).next_multiple_of(8);
    (chunk < len).then_some(chunk)
}

/// Chunks to cut `len` into when the *host* runtime owns the pool.
///
/// The rayon split asks the pool how wide it is and cuts exactly that many
/// pieces, because a rayon `par_chunks` costs a wake-up per piece and handing
/// it more pieces than threads is wasted scheduling. The host pool is the
/// opposite: it is already spinning, we cannot ask ORT how many intra-op
/// threads it was given, and `TrySimpleParallelFor` claims indices
/// dynamically. So we cut by *size* rather than by thread count and let the
/// host decide how many of its threads to point at the result.
///
/// Cutting by size rather than by pool width is also a **correctness**
/// property, not only a scheduling one: the chunk boundaries — and therefore
/// the exact bit pattern of the output — depend only on `len`, never on how
/// many intra-op threads the session happens to have. The same tensor produces
/// the same bits whether it is run at `intra_op = 1` or `16`, so a result can
/// never move when the session is reconfigured. Had we cut by pool width (as
/// the rayon path does), reducing `intra_op` would re-chunk the slice and
/// perturb the last-lane rounding of the split boundaries.
///
/// [`HOST_MIN_CHUNK`] is the floor, so a chunk is never too short to be worth
/// dispatching or to stay on the vector path; this cap is the other end, and
/// keeps a very long slice from turning into thousands of tiny tasks. Raising
/// it to 256 or 1024 measured within noise of 64 at every size swept, so 64 —
/// four tasks per thread on a sixteen-thread session, enough for the host to
/// balance with — is the one that dispatches least.
const MAX_HOST_CHUNKS: usize = 64;

/// Length below which the host split is not worth dispatching.
///
/// Sixteen times lower than [`PAR_MIN_LEN`], and for a concrete reason: that
/// constant pays for waking rayon's workers, and ORT's intra-op workers are
/// already awake — they spin. Measured at `intra_op = 16` against ORT's own
/// CPU EP, splitting a 256 Ki slice on the host pool instead of leaving it
/// whole moved `Gelu` from 0.15x to 0.94x, `FastGelu` 0.11x to 0.64x, `Erf`
/// 0.24x to 1.33x and `Sqrt` 0.19x to 0.91x. At 64 Ki the split still helps
/// (`Tanh` 0.40x to 1.36x, `Relu` 0.61x to 1.12x); at 16 Ki it stopped
/// mattering, every gate measuring within noise of every other, so this is the
/// last length where the evidence is one-sided.
const HOST_MIN_LEN: usize = 65_536;

/// Shortest chunk worth handing to one of the host's threads.
///
/// [`PAR_MIN_CHUNK`] is 256 Ki because a rayon wake-up costs ~50 us. A host
/// task costs a fraction of that, and the sweep is monotone in this direction:
/// at `intra_op = 16` over 64 Ki - 1 Mi, dropping the floor from 256 Ki to
/// 64 Ki to 16 Ki to 4 Ki improved almost every op at almost every size
/// (`Erf` at 256 Ki: 0.18x, 0.33x, 0.79x, 1.02x against ORT; `Gelu`: 0.16x,
/// 0.31x, 0.90x, 0.98x). 4 Ki is where it flattened.
const HOST_MIN_CHUNK: usize = 4_096;

/// Chunk length and count for the host-pool split, or `None` to stay whole.
#[inline]
fn host_chunk_len(len: usize) -> Option<(usize, usize)> {
    if len < HOST_MIN_LEN {
        return None;
    }
    let chunk = len
        .div_ceil(MAX_HOST_CHUNKS)
        .max(HOST_MIN_CHUNK)
        .next_multiple_of(8);
    (chunk < len).then(|| (chunk, len.div_ceil(chunk)))
}

/// [`host_chunk_len`] for the bias-fused kernels: whole multiples of `width`.
#[inline]
fn host_chunk_len_rows(len: usize, width: usize) -> Option<(usize, usize)> {
    if width == 0 || len < HOST_MIN_LEN {
        return None;
    }
    let rows = len
        .div_ceil(width)
        .div_ceil(MAX_HOST_CHUNKS)
        .max(HOST_MIN_CHUNK.div_ceil(width));
    let chunk = rows.checked_mul(width)?;
    (chunk < len).then(|| (chunk, len.div_ceil(chunk)))
}

/// `input`/`output` as raw pointers, so the host's threads can share them.
///
/// Rayon proves disjointness with `par_chunks_mut`; the host pool has no such
/// API, so the split is done by index arithmetic and the disjointness argument
/// moves into [`run_on_host`].
struct HostChunks {
    input: *const f32,
    output: *mut f32,
    len: usize,
    chunk: usize,
}

// SAFETY: the only thing shared across threads is a pair of pointers plus the
// two lengths needed to derive a chunk from an index. `run_on_host` gives each
// index a disjoint half-open range of both slices, and `HostParallel::run`
// promises each index runs exactly once, so no two threads ever hold
// overlapping references to the output.
unsafe impl Sync for HostChunks {}

impl HostChunks {
    /// Runs `body` on the `index`-th chunk of the input and output slices.
    ///
    /// Takes the body rather than returning the two slices so that the
    /// caller's closure captures the whole `&HostChunks` — which is `Sync` —
    /// instead of the raw pointer fields individually, which are not.
    ///
    /// # Safety
    ///
    /// `index` must be below the chunk count this was built for, and no two
    /// live calls may share one: the `&mut` handed to `body` is only unique
    /// because distinct indices give disjoint ranges.
    unsafe fn run_chunk<F>(&self, index: usize, body: &F)
    where
        F: Fn(&[f32], &mut [f32]),
    {
        let start = index * self.chunk;
        // The last chunk is short whenever `chunk` does not divide `len`.
        let this = self.chunk.min(self.len - start);
        // SAFETY: `start + this <= len` by construction, and the caller
        // guarantees no other thread holds this range.
        let (input, output) = unsafe {
            (
                core::slice::from_raw_parts(self.input.add(start), this),
                core::slice::from_raw_parts_mut(self.output.add(start), this),
            )
        };
        body(input, output);
    }
}

/// Runs `body` on the host runtime's pool if this session has one worth using.
///
/// Returns whether `body` was run at all; a `false` return leaves `output`
/// untouched and the caller free to pick another split.
///
/// `#[inline(never)]` on purpose. Everything here is cold -- the decision is a
/// relaxed load, and the split it guards only happens inside an ORT session
/// whose pool has been proven parallel -- while `run_chunked`'s callers are the
/// hottest elementwise kernels in the crate. Inlining it grew `run_chunked`
/// enough to repartition codegen units: at `intra_op = 1` it cost `Relu` 34% at
/// 1 Mi (236 -> 315 us) with no path change at all, the same failure mode as
/// the instantiation note on `clip_chunked`.
#[inline(never)]
fn try_host<F>(input: &[f32], output: &mut [f32], body: &F) -> bool
where
    F: Fn(&[f32], &mut [f32]) + Sync + Send,
{
    let Some(host) = onnx_runtime_ep_api::host_parallel::current() else {
        return false;
    };
    if !host.prefer_host() {
        return false;
    }
    match host_chunk_len(input.len()) {
        Some((chunk, count)) => run_on_host(host, input, output, chunk, count, body),
        // Too short to split across the host's threads. Our own pool is not
        // the answer either: it would be a second pool on the same cores.
        None => body(input, output),
    }
    true
}

/// [`try_host`] for the row-shaped split. Outlined for the same reason.
#[inline(never)]
fn try_host_rows<F>(input: &[f32], output: &mut [f32], width: usize, body: &F) -> bool
where
    F: Fn(&[f32], &mut [f32]) + Sync + Send,
{
    let Some(host) = onnx_runtime_ep_api::host_parallel::current() else {
        return false;
    };
    if !host.prefer_host() {
        return false;
    }
    match host_chunk_len_rows(input.len(), width) {
        Some((chunk, count)) => run_on_host(host, input, output, chunk, count, body),
        None => body(input, output),
    }
    true
}

/// Splits `input`/`output` into `count` chunks of `chunk` and runs `body` on
/// each one on the host runtime's pool.
///
/// Bit-identical to calling `body` on the whole slice, but *not* because every
/// chunk is vector-shaped — the last one usually is not: `host_chunk_len`
/// rounds the chunk up, so a length of 65537 ends with a chunk of one. It
/// holds because every chunk *starts* on an 8-lane boundary and every chunk
/// runs the same kernel, which handles its own remainder with a masked tail.
/// The scalar-versus-vector decision is taken once, on the whole slice, before
/// any of this: no chunk can take a path its neighbours did not. A kernel that
/// fell back to scalar arithmetic per chunk, or that reduced across elements,
/// would break this and must not be handed to it.
fn run_on_host<F>(
    host: onnx_runtime_ep_api::HostParallel,
    input: &[f32],
    output: &mut [f32],
    chunk: usize,
    count: usize,
    body: &F,
) where
    F: Fn(&[f32], &mut [f32]) + Sync,
{
    debug_assert_eq!(input.len(), output.len());
    debug_assert!(chunk > 0 && count > 0);
    let shared = HostChunks {
        input: input.as_ptr(),
        output: output.as_mut_ptr(),
        len: input.len(),
        chunk,
    };
    let shared = &shared;
    host.run(count, &|index| {
        // SAFETY: `HostParallel::run` invokes every index in `0..count`
        // exactly once, so this call owns its range for its whole duration.
        unsafe { shared.run_chunk(index, body) };
    });
}

/// Chunk length for [`run_chunked_rows`], always a whole multiple of `width`.
#[inline]
fn par_chunk_len_rows(len: usize, width: usize, threads: usize) -> Option<usize> {
    if threads < 2 || width == 0 {
        return None;
    }
    let rows = len
        .div_ceil(width)
        .div_ceil(threads)
        .max(PAR_MIN_CHUNK.div_ceil(width));
    let chunk = rows.checked_mul(width)?;
    (chunk < len).then_some(chunk)
}

/// Split `input`/`output` across the rayon pool and run `body` on each chunk.
///
/// Elementwise ops are exactly chunk-independent, so this is bit-identical to
/// running `body` over the whole slice — provided every chunk takes the same
/// code path, which is why chunks are never shorter than [`PAR_MIN_CHUNK`] and
/// are rounded to a multiple of eight lanes.
///
/// Falls back to a single call when the pool has one thread, when the slice is
/// short, or when already inside a rayon worker: nesting a `par_chunks` inside
/// an outer parallel region only adds scheduling overhead, since the outer
/// region is already keeping the pool busy.
///
/// `pub(crate)` because it is not specific to this file: any elementwise f32
/// kernel wants it, and the `SiLU`/`Relu`/`Clip` paths in sibling
/// modules were single-threaded for want of it.
#[inline]
fn run_chunked<F>(input: &[f32], output: &mut [f32], body: F)
where
    F: Fn(&[f32], &mut [f32]) + Sync + Send,
{
    let len = input.len();
    // Test the length *before* touching rayon. `current_num_threads` reaches
    // the global registry, and initialising it spawns the pool; paying that on
    // a 4096-element decode call cost ~1.4 us, which is more than the whole
    // call. Measured as a uniform 0.6-0.8x regression on every short case
    // until this check moved above it.
    if len < HOST_MIN_LEN || force_serial() {
        body(input, output);
        return;
    }
    // Inside a host task we are already occupying one of the host's threads;
    // splitting again would nest a pool inside the pool we were handed.
    if onnx_runtime_ep_api::host_parallel::in_host_task() {
        body(input, output);
        return;
    }
    // Prefer the host's pool over ours whenever the host has one. Ours would
    // be a *second* pool on the same cores: measured 1.5-3.1x slower than
    // staying serial at 1 Mi under an `intra_op = 16` session.
    //
    // A host pool of *one* thread is the opposite case. It is not using the
    // machine, so there is nothing to contend with and our own pool is the
    // right tool: at `intra_op = 1`, rayon beat borrowing ORT's single thread
    // by 2-9x over 1-4 Mi. `prefer_host` decides which of the two a session is
    // by watching whether the host's pool ever actually runs our chunks.
    if try_host(input, &mut *output, &body) {
        return;
    }
    if len < PAR_MIN_LEN {
        body(input, output);
        return;
    }
    // Nesting a split inside an outer parallel region only adds scheduling
    // overhead: the outer region is already keeping the pool busy. Rayon is
    // still checked because plenty of this crate fans out through it directly.
    if rayon::current_thread_index().is_some() || crate::task_runtime::in_task() {
        body(input, output);
        return;
    }
    let Some(chunk) = par_chunk_len(len, crate::task_runtime::width()) else {
        body(input, output);
        return;
    };

    note_parallel_dispatch();
    run_on_task_runtime(input, output, chunk, &body);
}

/// Splits `input`/`output` into `chunk`-sized pieces across the native task
/// runtime and runs `body` on each.
///
/// Bit-identical to calling `body` on the whole slice, for the same reason
/// [`run_on_host`] is: the kernels are elementwise, every chunk is a multiple of
/// eight lanes, and none is shorter than [`PAR_MIN_CHUNK`], so no chunk takes a
/// different code path from its neighbours.
///
/// The runtime's pool replaces rayon here because rayon parks its workers
/// between regions and an elementwise op is *all* region boundary: an isolated
/// region measured 67 us back-to-back and 226 us when the previous one ended
/// 20 us earlier, which is the spacing between two activations in a decode step.
///
/// `#[inline(never)]` for the same reason as [`try_host`]: `run_chunked`'s
/// callers are the hottest elementwise kernels in the crate, and growing it has
/// repartitioned codegen units before -- 34% on `Relu` at 1 Mi with no path
/// change at all.
#[inline(never)]
fn run_on_task_runtime<F>(input: &[f32], output: &mut [f32], chunk: usize, body: &F)
where
    F: Fn(&[f32], &mut [f32]) + Sync,
{
    debug_assert_eq!(input.len(), output.len());
    crate::task_runtime::chunk_runs_mut(output, chunk, 1, |first, out| {
        let start = first * chunk;
        body(&input[start..start + out.len()], out);
    });
}

#[cfg(test)]
thread_local! {
    /// Times *this* thread has handed work to the pool from [`run_chunked`].
    ///
    /// Thread-local rather than a global atomic so that concurrently running
    /// tests cannot bump each other's count: the increment happens on the
    /// calling thread, before the slice is split.
    static PARALLEL_DISPATCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline(always)]
fn note_parallel_dispatch() {
    #[cfg(test)]
    PARALLEL_DISPATCHES.with(|c| c.set(c.get() + 1));
}

/// Chunk a whole-slice kernel that needs no captured state.
///
/// Takes a `fn` pointer rather than `impl Fn` on purpose: every caller shares
/// one instantiation, and that instantiation lives in this module. See
/// `clip_chunked` for why that matters.
pub(crate) fn run_chunked_fn(input: &[f32], output: &mut [f32], body: fn(&[f32], &mut [f32])) {
    run_chunked(input, output, body);
}

/// Chunk a parameterized `Swish(x; alpha) = x * sigmoid(alpha * x)` slice kernel.
pub(crate) fn swish_f32_slice(input: &[f32], output: &mut [f32], alpha: f32) {
    let eval = |src: &[f32], dst: &mut [f32]| {
        for (o, &x) in dst.iter_mut().zip(src) {
            let z = alpha * x;
            let s = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let e = z.exp();
                e / (1.0 + e)
            };
            *o = x * s;
        }
    };
    if !crate::task_runtime::caller_has_standard_fp_mode() {
        eval(input, output);
        return;
    }
    run_chunked(input, output, |src, dst| {
        let _fp = crate::task_runtime::StandardFpModeGuard::enter();
        eval(src, dst);
    });
}

/// How many times this thread has reached [`run_chunked`]'s parallel branch.
#[cfg(test)]
pub(crate) fn parallel_dispatches() -> usize {
    PARALLEL_DISPATCHES.with(std::cell::Cell::get)
}

/// [`run_chunked`] for the bias-fused kernels, whose element mapping is
/// `bias[i % width]`.
///
/// Chunks are whole multiples of `width`, so every chunk starts on a row
/// boundary and its elements keep the same bias offsets they had in the
/// un-split slice. A chunk cut mid-row would silently rotate the bias.
#[inline]
fn run_chunked_rows<F>(input: &[f32], output: &mut [f32], width: usize, body: F)
where
    F: Fn(&[f32], &mut [f32]) + Sync + Send,
{
    let len = input.len();
    if len < HOST_MIN_LEN || width == 0 || force_serial() {
        body(input, output);
        return;
    }
    if onnx_runtime_ep_api::host_parallel::in_host_task() {
        body(input, output);
        return;
    }
    if try_host_rows(input, &mut *output, width, &body) {
        return;
    }
    if len < PAR_MIN_LEN {
        body(input, output);
        return;
    }
    if rayon::current_thread_index().is_some() || crate::task_runtime::in_task() {
        body(input, output);
        return;
    }
    let Some(chunk) = par_chunk_len_rows(len, width, crate::task_runtime::width()) else {
        body(input, output);
        return;
    };

    run_on_task_runtime(input, output, chunk, &body);
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[path = "simd_activations_neon.rs"]
mod neon_erf;

// ---------------------------------------------------------------------------
// MLAS constants
// ---------------------------------------------------------------------------

/// `MlasTanhConstants`, `onnxruntime/core/mlas/lib/tanh.cpp`.
///
/// Shared by the x86 AVX2 and ARM64 NEON implementations.
#[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", not(miri))))]
mod tanh_c {
    pub(super) const LOWER: f32 = -9.0;
    pub(super) const UPPER: f32 = 9.0;
    pub(super) const ALPHA_13: f32 = -2.76076847742355e-16;
    pub(super) const ALPHA_11: f32 = 2.00018790482477e-13;
    pub(super) const ALPHA_9: f32 = -8.60467152213735e-11;
    pub(super) const ALPHA_7: f32 = 5.12229709037114e-08;
    pub(super) const ALPHA_5: f32 = 1.48572235717979e-05;
    pub(super) const ALPHA_3: f32 = 6.37261928875436e-04;
    pub(super) const ALPHA_1: f32 = 4.89352455891786e-03;
    pub(super) const BETA_6: f32 = 1.19825839466702e-06;
    pub(super) const BETA_4: f32 = 1.18534705686654e-04;
    pub(super) const BETA_2: f32 = 2.26843463243900e-03;
    pub(super) const BETA_0: f32 = 4.89352518554385e-03;
}

/// `MlasLogisticConstants`, `onnxruntime/core/mlas/lib/logistic.cpp`.
///
/// Shared by the x86 AVX2 and ARM64 NEON implementations.
#[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", not(miri))))]
mod logistic_c {
    pub(super) const LOWER: f32 = -18.0;
    pub(super) const UPPER: f32 = 18.0;
    pub(super) const ALPHA_9: f32 = 4.37031012579801e-11;
    pub(super) const ALPHA_7: f32 = 1.15627324459942e-07;
    pub(super) const ALPHA_5: f32 = 6.08574864600143e-05;
    pub(super) const ALPHA_3: f32 = 8.51377133304701e-03;
    pub(super) const ALPHA_1: f32 = 2.48287947061529e-01;
    pub(super) const BETA_10: f32 = 6.10247389755681e-13;
    pub(super) const BETA_8: f32 = 5.76102136993427e-09;
    pub(super) const BETA_6: f32 = 6.29106785017040e-06;
    pub(super) const BETA_4: f32 = 1.70198817374094e-03;
    pub(super) const BETA_2: f32 = 1.16817656904453e-01;
    pub(super) const BETA_0: f32 = 9.93151921023180e-01;
}

/// `MlasErfConstants`, `onnxruntime/core/mlas/lib/erf.cpp`.
///
/// MLAS took the algorithm and coefficients from the "efficient faithfully
/// rounded implementation of erff" reference cited at the top of that file.
/// Shared by the x86 AVX2 and ARM64 NEON implementations.
///
/// The two polynomials split at `|x| = 0.921875`:
///
/// * below it, `erf(x) ≈ x·(1 + P(x²))` with `SMALL_P5_MINUS_ONE` folded so
///   the final step is a single `fma(r, x, x)`;
/// * above it, `erf(x) = 1 - exp(-R(|x|))` with `R` a degree-7 polynomial in
///   `|x|` (again with the leading `1` folded into `BIG_P6_MINUS_ONE`), and
///   `exp` evaluated by the standard range-reduce/`2^k` scheme whose constants
///   follow.
#[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", not(miri))))]
mod erf_c {
    /// `erf` is within half an ulp of `±1` past this, so MLAS clamps `|x|` here
    /// and lets the big-branch polynomial return exactly `1`.
    pub(super) const UPPER_ABS_RANGE: f32 = 3.925;
    pub(super) const SPLIT_BOUNDARY: f32 = 0.921875;

    pub(super) const SMALL_P0: f32 = -5.99104969e-4;
    pub(super) const SMALL_P1: f32 = 4.99339588e-3;
    pub(super) const SMALL_P2: f32 = -2.67667342e-2;
    pub(super) const SMALL_P3: f32 = 1.12818025e-1;
    pub(super) const SMALL_P4: f32 = -3.76124859e-1;
    pub(super) const SMALL_P5_MINUS_ONE: f32 = 1.28379151e-1;

    pub(super) const BIG_P0: f32 = 1.72948930e-5;
    pub(super) const BIG_P1: f32 = -3.83208680e-4;
    pub(super) const BIG_P2: f32 = 3.88393435e-3;
    pub(super) const BIG_P3: f32 = -2.42545605e-2;
    pub(super) const BIG_P4: f32 = 1.06777847e-1;
    pub(super) const BIG_P5: f32 = 6.34846687e-1;
    pub(super) const BIG_P6_MINUS_ONE: f32 = 1.28717512e-1;

    // Independent `exp` parameters, used only by the big branch.
    pub(super) const EXP_LOWER_RANGE: f32 = -88.376_262_664_794_9;
    /// MLAS spells this `1.44269504088896341f`, which rounds to exactly
    /// `f32::consts::LOG2_E`.
    pub(super) const EXP_LOG2_RECIPROCAL: f32 = std::f32::consts::LOG2_E;
    pub(super) const EXP_LOG2_HI: f32 = -6.93145752e-1;
    pub(super) const EXP_LOG2_LO: f32 = -1.42860677e-6;
    pub(super) const EXP_P0: f32 = 1.38319808e-3;
    pub(super) const EXP_P1: f32 = 8.37550033e-3;
    pub(super) const EXP_P2: f32 = 4.16689515e-2;
    pub(super) const EXP_P3: f32 = 1.66664466e-1;
    pub(super) const EXP_P4: f32 = 4.99999851e-1;
    pub(super) const EXP_P5: f32 = 1.0;
    pub(super) const EXP_P6: f32 = 1.0;
    /// `1.5 · 2^23`: adding then subtracting it rounds a float to the nearest
    /// integer under the default rounding mode without a `roundps`.
    pub(super) const EXP_C: f32 = 1.25829120e7;
}

/// Cephes `logf` constants.
///
/// These are the same coefficients Eigen's `plog` carries, which is what ORT's
/// CPU `Log` ultimately evaluates, so matching them is what buys us parity
/// rather than merely accuracy. Shared by the x86 AVX2 and ARM64 NEON kernels.
#[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", not(miri))))]
mod log_c {
    /// `sqrt(0.5)`. The mantissa is folded into `[sqrt(0.5), sqrt(2))` around
    /// this point so the polynomial argument `f = m - 1` stays small and
    /// symmetric about zero.
    pub(super) const SQRT_HALF: f32 = core::f32::consts::FRAC_1_SQRT_2;
    pub(super) const P0: f32 = 7.037_683_6E-2;
    pub(super) const P1: f32 = -1.151_461_0E-1;
    pub(super) const P2: f32 = 1.167_699_9E-1;
    pub(super) const P3: f32 = -1.242_014_1E-1;
    pub(super) const P4: f32 = 1.424_932_3E-1;
    pub(super) const P5: f32 = -1.666_805_8E-1;
    pub(super) const P6: f32 = 2.000_071_5E-1;
    pub(super) const P7: f32 = -2.499_999_4E-1;
    pub(super) const P8: f32 = 3.333_333_1E-1;
    /// `ln 2` split so that `e * LN2_HI` is exact for every `e` a `f32`
    /// exponent can hold; `LN2_LO` carries the remainder.
    pub(super) const LN2_HI: f32 = 0.693_359_38;
    pub(super) const LN2_LO: f32 = -2.121_944_4E-4;
    /// Denormal inputs have no usable exponent field, so they are scaled by
    /// `2^25` first and `25` is subtracted from the recovered exponent.
    pub(super) const DENORM_SCALE: f32 = 33_554_432.0;
    pub(super) const DENORM_EXP: f32 = 25.0;
}

/// `MlasExpConstants` (`onnxruntime/core/mlas/lib/compute.cpp`), the parameter
/// set behind `MlasComputeExp`.
///
/// These are *not* the `erf_c::EXP_*` values above. `erf_c`'s copy is the older
/// polynomial extracted from `MlasErfConstants`, valid only on
/// `[-88.376, 0]` — enough for `erf`'s big branch, which never sees a positive
/// argument. A standalone `Exp` operator has to cover the whole `f32` line, so
/// MLAS uses a separately refined polynomial plus XNNPACK's two-piece exponent
/// reconstruction, which extends the representable output range down to
/// `-103.972` (subnormal results) and up to `88.776` (overflow to `+Inf`).
#[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", not(miri))))]
mod exp_c {
    /// Below this every result is `0`; `-Inf` clamps here.
    pub(super) const LOWER_RANGE: f32 = -103.9720840454;
    /// Above this every result overflows `f32`; `+Inf` clamps here and the
    /// reconstruction below still evaluates to `+Inf`.
    pub(super) const UPPER_RANGE: f32 = 88.7762626647950;
    /// `1.5 · 2^23`, the round-to-nearest-integer magic constant. Also reused
    /// as the raw bit source for the exponent reconstruction.
    pub(super) const ROUNDING_BIAS: f32 = 1.25829120e7;
    pub(super) const LOG2_RECIPROCAL: f32 = std::f32::consts::LOG2_E;
    pub(super) const LOG2_HIGH: f32 = -6.93145752e-1;
    pub(super) const LOG2_LOW: f32 = -1.42860677e-6;
    pub(super) const P0: f32 = f32::from_bits(0x3AB4_A000);
    pub(super) const P1: f32 = f32::from_bits(0x3C09_2F6E);
    pub(super) const P2: f32 = f32::from_bits(0x3D2A_ADAD);
    pub(super) const P3: f32 = f32::from_bits(0x3E2A_AA28);
    pub(super) const P4: f32 = f32::from_bits(0x3EFF_FFFB);
    /// MLAS stores a single `poly_56` field because the degree-5 and degree-6
    /// coefficients are both exactly `1.0`. In `MlasComputeExpVector` — the
    /// variant ported here — only one of them appears in the Horner chain; the
    /// other is merged into the overflow-exponent multiply/add below, following
    /// XNNPACK. (The reduced-range helper further down `compute.cpp` instead
    /// applies `poly_56` twice, because it has no overflow term to fold into.)
    pub(super) const P56: f32 = 1.0;
    /// Exponent field clamps for the two-piece `2^m` reconstruction.
    pub(super) const MINIMUM_EXPONENT: i32 = 0xC100_0000u32 as i32;
    pub(super) const MAXIMUM_EXPONENT: i32 = 0x3F80_0000;
}

/// Constants for 4-part Cody-Waite `pi/2` range reduction and Cephes minimax
/// `sin`/`cos` polynomials on `[-pi/4, pi/4]` (max error `<= 2 ULP` for all
/// `|x| <= 8192.0`, including multiples of `pi/2`).
#[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", not(miri))))]
pub(super) mod trig_c {
    pub(super) const RANGE_LIMIT: f32 = 8192.0;
    pub(super) const FRAC_2_PI: f32 = std::f32::consts::FRAC_2_PI;
    // c1, c2, c3 each carry 11 leading significand bits (13 trailing zero bits)
    // so `k * c_i` is exact for every integer `|k| <= 5216` (`|x| <= 8192`).
    // c4 holds the remaining 24 bits of pi/2 (total residual < 8.4e-20).
    pub(super) const PIO2_1: f32 = 1.5703125;
    pub(super) const PIO2_2: f32 = 0.0004837512969970703;
    pub(super) const PIO2_3: f32 = 7.549533620476723e-08;
    pub(super) const PIO2_4: f32 = 2.5633440682570896e-12;
    pub(super) const S1: f32 = -1.666_665_5e-1;
    pub(super) const S2: f32 = 8.332_161e-3;
    pub(super) const S3: f32 = -1.951_529_6e-4;
    pub(super) const C1: f32 = 4.166_664_6e-2;
    pub(super) const C2: f32 = -1.388_731_6e-3;
    pub(super) const C3: f32 = 2.443_315_7e-5;
}

/// `√(2/π)` and the cubic coefficient of the tanh GELU approximation, rounded
/// to `f32`. Matches ORT's `contrib_ops/cpu/bert/fast_gelu.cc`.
const GELU_B: f32 = 0.7978845608028654;
const GELU_C: f32 = 0.044715;

/// `1/√2`, the inner scale of exact GELU, rounded to `f32`. ORT's
/// `Gelu(approximate="none")` CPU kernel scales by `M_SQRT1_2` in `float`
/// before calling `MlasComputeErf`, so this matches its evaluation order.
#[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", not(miri))))]
const FRAC_1_SQRT_2_F32: f32 = std::f32::consts::FRAC_1_SQRT_2;

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Returns `true` when the AVX2+FMA vector kernels in this module are live.
///
/// Deliberately answers on every architecture (`false` off `x86_64`) so tests
/// can branch on it portably; only the `x86_64` dispatch arms call it, hence
/// the conditional `dead_code` allowance.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[inline]
pub(crate) fn vector_path_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Dispatch helper: run `vector` when AVX2+FMA is present and the slice is
/// long enough to amortise it, otherwise map `scalar` element-wise.
///
/// `input` and `output` must have equal length; the caller guarantees it.
macro_rules! dispatch {
    (@observe $input:expr, $output:expr, $scalar:expr, $vector:expr, $neon:path) => {
        dispatch!(@route true, $input, $output, $scalar, $vector, $neon)
    };
    ($input:expr, $output:expr, $scalar:expr, $vector:expr, $neon:path) => {
        dispatch!(@route false, $input, $output, $scalar, $vector, $neon)
    };
    ($input:expr, $output:expr, $scalar:expr, $vector:expr) => {
        dispatch!(@route false, $input, $output, $scalar, $vector)
    };
    (@route $observe:literal, $input:expr, $output:expr, $scalar:expr, $vector:expr, $neon:path) => {{
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            let input: &[f32] = $input;
            let output: &mut [f32] = $output;
            debug_assert_eq!(input.len(), output.len());
            if input.len() >= SIMD_MIN_LEN && std::arch::is_aarch64_feature_detected!("neon") {
                if $observe {
                    crate::dispatch_ledger::record_with(|| {
                        crate::dispatch_ledger::Observation::elementwise(
                            crate::dispatch_ledger::KernelFamily::Activations,
                            "f32",
                            input.len(),
                            crate::dispatch_ledger::Isa::Neon,
                        )
                    });
                }
                // Choose once for the entire slice, including short tail chunks.
                // SAFETY: runtime detection above; map bounds every lane access.
                run_chunked(input, output, |i, o| unsafe { $neon(i, o) });
                return;
            }
        }
        dispatch!(@route $observe, $input, $output, $scalar, $vector);
    }};

    (@route $observe:literal, $input:expr, $output:expr, $scalar:expr, $vector:expr) => {{
        let input: &[f32] = $input;
        let output: &mut [f32] = $output;
        debug_assert_eq!(input.len(), output.len());
        #[cfg(target_arch = "x86_64")]
        {
            if input.len() >= SIMD_MIN_LEN && vector_path_available() {
                if $observe {
                    crate::dispatch_ledger::record_with(|| {
                        crate::dispatch_ledger::Observation::elementwise(
                            crate::dispatch_ledger::KernelFamily::Activations,
                            "f32",
                            input.len(),
                            crate::dispatch_ledger::Isa::Avx2Fma,
                        )
                    });
                }
                // The vector/scalar choice is made once, on the whole slice,
                // and every chunk then inherits it. Deciding per chunk would
                // let a short tail chunk take the scalar path, and the two are
                // not bit-identical for the approximated kernels — results
                // would start depending on the thread count.
                //
                // SAFETY: guarded by the runtime AVX2+FMA detection above.
                run_chunked(input, output, |i, o| unsafe { $vector(i, o) });
                return;
            }
        }
        if $observe {
            crate::dispatch_ledger::record_with(|| {
                crate::dispatch_ledger::Observation::elementwise(
                    crate::dispatch_ledger::KernelFamily::Activations,
                    "f32",
                    input.len(),
                    crate::dispatch_ledger::Isa::Scalar,
                )
            });
        }
        let scalar = $scalar;
        run_chunked(input, output, |i, o| {
            for (o, &i) in o.iter_mut().zip(i) {
                *o = scalar(i);
            }
        });
    }};
}
/// `y = tanh(x)`.
pub(crate) fn tanh_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, tanh_scalar, tanh_avx2, neon_erf::tanh);
}

/// `y = √x`.
///
/// Unlike every other kernel in this module this is **not** an approximation.
/// `vsqrtps` and `sqrtss` are the same correctly-rounded IEEE-754 square root,
/// so the vector body, the scalar tail and the pre-existing `f32::sqrt` kernel
/// this replaces all produce bit-identical results — `-0.0 -> -0.0`,
/// `x < 0 -> NaN`, `+Inf -> +Inf`, subnormals exact. Nothing here trades
/// accuracy for speed; the win is eight lanes per instruction plus the caller
/// no longer materialising an intermediate `Vec` per call.
///
/// Both instructions read the same `MXCSR`, so the equivalence also holds under
/// flush-to-zero / denormals-are-zero: if the host process has set `FTZ`/`DAZ`
/// then subnormals are flushed by the replacement exactly as they were by the
/// code it replaces. "Subnormals exact" above is a statement about the default
/// `MXCSR`, not a guarantee this kernel adds or removes.
pub(crate) fn sqrt_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, f32::sqrt, sqrt_avx2);
}

/// `y = 1 / (1 + e^-x)`.
pub(crate) fn sigmoid_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(
        input,
        output,
        sigmoid_scalar,
        sigmoid_avx2,
        neon_erf::sigmoid
    );
}

/// `y = e^x`.
///
/// The vector path is a port of `MlasComputeExpVector`
/// (`onnxruntime/core/mlas/lib/compute.cpp`), the same polynomial MLAS uses
/// inside its own softmax and logistic kernels. The scalar fallback is
/// `f32::exp`, which is correctly rounded, so — exactly as for [`erf_f32_slice`]
/// — a value can differ by ~1 ulp depending on whether the tensor was long
/// enough to reach [`SIMD_MIN_LEN`]. `Exp` has no bit-exactness contract in
/// ONNX and ORT's own CPU kernel is a different (Eigen) approximation again, so
/// this seam is a documented accuracy property, not a correctness bug. Over a
/// 65536-point sweep of `[-110, 89]` the worst observed error against an `f64`
/// reference is **1 ulp**, including through the subnormal range.
///
/// Special values match `f32::exp` and ORT: `NaN` in gives `NaN` out (see
/// [`avx2::exp_full_ps`] — it falls out of the clamp's operand order rather
/// than a mask), `+Inf` gives `+Inf`, `-Inf` gives `+0`, arguments above
/// `88.7762626647950` overflow to `+Inf`, and arguments below
/// `-103.9720840454` flush to `+0` through the subnormal range.
pub(crate) fn exp_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, f32::exp, exp_avx2, neon_erf::exp);
}

/// `y = erf(x)`, the Gauss error function.
///
/// The vector path is a port of `MlasErfKernel` (`onnxruntime/core/mlas/lib/
/// erf.cpp`), which is what ORT's own CPU `Erf` and `Gelu(approximate="none")`
/// kernels evaluate via `MlasComputeErf`. It is a *faithfully rounded* `f32`
/// approximation, not the correctly-rounded `libm::erf` the scalar fallback
/// uses: see the module-level note on ISA dependence. Measured against an
/// `f64` reference over a dense sweep the worst observed error is 5.96e-8
/// (1 ulp below `1.0`), and against ORT 1.28.0 on identical inputs the two
/// agree bit-for-bit over 4M+ probed points — which is the point of porting
/// MLAS's coefficients rather than inventing a polynomial.
///
/// # The `SIMD_MIN_LEN` seam
///
/// Slices shorter than [`SIMD_MIN_LEN`] take the correctly-rounded scalar
/// fallback, so the *same* input value can differ by up to 1 ulp depending on
/// how many elements the tensor has — measured at 286 of 2000 random values
/// between a 31-element and a 40-element tensor. `Tanh` and `Sigmoid` have had
/// exactly this seam since they were vectorised, and ORT has it too (MLAS
/// dispatches its own scalar tail below the vector width). It is accepted for
/// the same reason: 1 ulp is three orders of magnitude inside the conformance
/// tolerance, and the alternative is making short tensors 20x slower to buy
/// bit-stability nothing depends on.
pub(crate) fn erf_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(@observe input, output, erf_scalar, erf_avx2, neon_erf::erf);
}

/// `y = 0.5·x·(1 + erf(x/√2))`, the exact (`approximate="none"`) GELU.
///
/// Fused rather than composed out of [`erf_f32_slice`] so the intermediate
/// `x/√2` is never written to memory.
pub(crate) fn erf_gelu_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(
        @observe
        input,
        output,
        erf_gelu_scalar,
        erf_gelu_avx2,
        neon_erf::gelu
    );
}

/// `y = 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`, the tanh GELU
/// approximation used by `FastGelu`.
pub(crate) fn tanh_gelu_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(
        input,
        output,
        tanh_gelu_scalar,
        tanh_gelu_avx2,
        neon_erf::tanh_gelu
    );
}

/// `y = ln(x)`.
///
/// Vectorised rather than left to `f32::ln`: `Log` was the last unary op in
/// this module still taking a `libm` call per element.
pub(crate) fn log_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, log_scalar, log_avx2, neon_erf::log);
}

/// `y = x·tanh(softplus(x))`, `Mish`.
pub(crate) fn mish_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, mish_scalar, mish_avx2, neon_erf::mish);
}

/// `y = ln(1 + e^x)`, numerically stable `Softplus`.
pub(crate) fn softplus_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(
        input,
        output,
        softplus_scalar,
        softplus_avx2,
        neon_erf::softplus
    );
}

/// `y = sin(x)` with 4-part Cody-Waite reduction on `|x| <= 8192` and exact
/// scalar repair beyond it.
pub(crate) fn sin_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, f32::sin, sin_avx2, neon_erf::sin);
}

/// `y = cos(x)` with 4-part Cody-Waite reduction on `|x| <= 8192` and exact
/// scalar repair beyond it.
pub(crate) fn cos_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, f32::cos, cos_avx2, neon_erf::cos);
}

/// `y = LeakyRelu(x, alpha)`.
pub(crate) fn leaky_relu_f32_slice(input: &[f32], output: &mut [f32], alpha: f32) {
    debug_assert_eq!(input.len(), output.len());
    #[cfg(target_arch = "x86_64")]
    {
        if input.len() >= SIMD_MIN_LEN && vector_path_available() {
            // SAFETY: guarded by the runtime AVX2+FMA detection above.
            run_chunked(input, output, |i, o| unsafe {
                leaky_relu_avx2(i, o, alpha)
            });
            return;
        }
    }
    for (y, x) in output.iter_mut().zip(input) {
        *y = leaky_relu_scalar(*x, alpha);
    }
}

// Historical ARM64 bodies used only by the same-binary absorption diagnostic.
// Keep generic scheduler instantiations here: the codegen-locality guard is
// load-bearing for unrelated activation hot loops.

/// `y = HardSigmoid(x, alpha, beta)`.
pub(crate) fn hard_sigmoid_f32_slice(input: &[f32], output: &mut [f32], alpha: f32, beta: f32) {
    debug_assert_eq!(input.len(), output.len());
    #[cfg(target_arch = "x86_64")]
    {
        if input.len() >= SIMD_MIN_LEN && vector_path_available() {
            // SAFETY: guarded by the runtime AVX2+FMA detection above.
            run_chunked(input, output, |i, o| unsafe {
                hard_sigmoid_avx2(i, o, alpha, beta)
            });
            return;
        }
    }
    for (y, x) in output.iter_mut().zip(input) {
        *y = hard_sigmoid_scalar(*x, alpha, beta);
    }
}

/// `y = ThresholdedRelu(x, alpha)`.
pub(crate) fn thresholded_relu_f32_slice(input: &[f32], output: &mut [f32], alpha: f32) {
    debug_assert_eq!(input.len(), output.len());
    #[cfg(target_arch = "x86_64")]
    {
        if input.len() >= SIMD_MIN_LEN && vector_path_available() {
            // SAFETY: guarded by the runtime AVX2+FMA detection above.
            run_chunked(input, output, |i, o| unsafe {
                thresholded_relu_avx2(i, o, alpha)
            });
            return;
        }
    }
    for (y, x) in output.iter_mut().zip(input) {
        *y = thresholded_relu_scalar(*x, alpha);
    }
}

/// `y = Selu(x, alpha, gamma)`.
pub(crate) fn selu_f32_slice(input: &[f32], output: &mut [f32], alpha: f32, gamma: f32) {
    debug_assert_eq!(input.len(), output.len());
    #[cfg(target_arch = "x86_64")]
    {
        if input.len() >= SIMD_MIN_LEN && vector_path_available() {
            // SAFETY: guarded by the runtime AVX2+FMA detection above.
            run_chunked(input, output, |i, o| unsafe {
                selu_avx2(i, o, alpha, gamma)
            });
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if input.len() >= SIMD_MIN_LEN && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: runtime NEON detection; map bounds every lane access.
        run_chunked(input, output, |i, o| unsafe {
            neon_erf::selu(i, o, alpha, gamma)
        });
        return;
    }
    for (y, x) in output.iter_mut().zip(input) {
        *y = selu_scalar(*x, alpha, gamma);
    }
}

/// `y = Elu(x, alpha)`.
pub(crate) fn elu_f32_slice(input: &[f32], output: &mut [f32], alpha: f32) {
    debug_assert_eq!(input.len(), output.len());
    #[cfg(target_arch = "x86_64")]
    {
        if input.len() >= SIMD_MIN_LEN && vector_path_available() {
            // SAFETY: guarded by the runtime AVX2+FMA detection above.
            run_chunked(input, output, |i, o| unsafe { elu_avx2(i, o, alpha) });
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if input.len() >= SIMD_MIN_LEN && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: runtime NEON detection; map bounds every lane access.
        run_chunked(input, output, |i, o| unsafe { neon_erf::elu(i, o, alpha) });
        return;
    }
    for (y, x) in output.iter_mut().zip(input) {
        *y = elu_scalar(*x, alpha);
    }
}

/// `y = max(0,x) + min(0, alpha·(exp(x/alpha) − 1))`, `Celu`.
///
/// `alpha` must be non-zero; ONNX requires it and the reciprocal below would
/// otherwise be infinite.
pub(crate) fn celu_f32_slice(input: &[f32], output: &mut [f32], alpha: f32) {
    debug_assert_eq!(input.len(), output.len());
    debug_assert!(alpha != 0.0);
    #[cfg(target_arch = "x86_64")]
    {
        if input.len() >= SIMD_MIN_LEN && vector_path_available() {
            // SAFETY: guarded by the runtime AVX2+FMA detection above.
            run_chunked(input, output, |i, o| unsafe { celu_avx2(i, o, alpha) });
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if input.len() >= SIMD_MIN_LEN && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: runtime NEON detection; map bounds every lane access.
        run_chunked(input, output, |i, o| unsafe { neon_erf::celu(i, o, alpha) });
        return;
    }
    run_chunked(input, output, |i, o| {
        for (o, &i) in o.iter_mut().zip(i) {
            *o = celu_scalar(i, alpha);
        }
    });
}

/// `y = x·sigmoid(alpha·x)`, the `QuickGelu` / Swish form.
pub(crate) fn quick_gelu_f32_slice(input: &[f32], output: &mut [f32], alpha: f32) {
    debug_assert_eq!(input.len(), output.len());
    #[cfg(target_arch = "x86_64")]
    {
        if input.len() >= SIMD_MIN_LEN && vector_path_available() {
            // SAFETY: guarded by the runtime AVX2+FMA detection above.
            run_chunked(input, output, |i, o| unsafe {
                quick_gelu_avx2(i, o, alpha)
            });
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if input.len() >= SIMD_MIN_LEN && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: runtime NEON detection; map bounds every lane access.
        run_chunked(input, output, |i, o| unsafe {
            neon_erf::quick_gelu(i, o, alpha)
        });
        return;
    }
    run_chunked(input, output, |i, o| {
        for (o, &i) in o.iter_mut().zip(i) {
            *o = quick_gelu_scalar(i, alpha);
        }
    });
}

/// `tanh_gelu(x[i] + bias[i % width])` for every element, without ever
/// materialising `x + bias`.
///
/// FastGelu's bias is a broadcast over the last dimension, so folding it into a
/// scratch row before the transcendental costs a full extra write *and* read of
/// the activation tensor — at prefill sizes that is more traffic than the GELU
/// itself. Adding it in-register instead keeps the whole op at one read of `x`,
/// one write of `y`, and repeated reads of a `width`-element bias row that stays
/// resident in L1.
///
/// `width` must be non-zero and `bias.len()` must equal `width`. A trailing
/// partial row is written too, consuming the matching prefix of the bias, which
/// is what ONNX's `bias[i % width]` broadcast means. Results are bit-identical
/// to folding `x + bias` first and mapping over it, because the in-register add
/// is the same IEEE `f32` addition in the same order.
pub(crate) fn tanh_gelu_bias_f32_slice(
    input: &[f32],
    bias: &[f32],
    width: usize,
    output: &mut [f32],
) {
    debug_assert_eq!(input.len(), output.len());
    debug_assert_eq!(bias.len(), width);
    debug_assert!(width != 0);
    #[cfg(target_arch = "x86_64")]
    {
        // Gated on total length, exactly as `tanh_gelu_f32_slice` is: whether a
        // FastGelu node carries a bias must not change which polynomial its
        // elements go through. `map_bias_ps` handles `width < 8` through its
        // masked tail, so narrow rows stay correct (if unexciting) here.
        if input.len() >= SIMD_MIN_LEN && vector_path_available() {
            // SAFETY: guarded by the runtime AVX2+FMA detection above; the
            // debug asserts above are the caller's contract.
            run_chunked_rows(input, output, width, |i, o| unsafe {
                tanh_gelu_bias_avx2(i, bias, width, o)
            });
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if input.len() >= SIMD_MIN_LEN && std::arch::is_aarch64_feature_detected!("neon") {
        // Choose on whole tensor length, exactly as the un-biased native op.
        // SAFETY: runtime NEON detection; the row mapper bounds every tail.
        run_chunked_rows(input, output, width, |i, o| unsafe {
            neon_erf::tanh_gelu_bias(i, bias, width, o)
        });
        return;
    }
    run_chunked_rows(input, output, width, |i, o| {
        for (row_in, row_out) in i.chunks(width).zip(o.chunks_mut(width)) {
            for ((o, &v), &b) in row_out.iter_mut().zip(row_in).zip(bias) {
                *o = tanh_gelu_scalar(v + b);
            }
        }
    });
}

/// `erf_gelu(x[i] + bias[i % width])`, the `BiasGelu` contrib op.
///
/// Same in-register bias fold as [`tanh_gelu_bias_f32_slice`], and the same
/// contract: `width` non-zero, `bias.len() == width`, a trailing partial row
/// consumes the matching bias prefix.
pub(crate) fn erf_gelu_bias_f32_slice(
    input: &[f32],
    bias: &[f32],
    width: usize,
    output: &mut [f32],
) {
    debug_assert_eq!(input.len(), output.len());
    debug_assert_eq!(bias.len(), width);
    debug_assert!(width != 0);
    #[cfg(target_arch = "x86_64")]
    {
        if input.len() >= SIMD_MIN_LEN && vector_path_available() {
            // SAFETY: guarded by the runtime AVX2+FMA detection above; the
            // debug asserts above are the caller's contract.
            run_chunked_rows(input, output, width, |i, o| unsafe {
                erf_gelu_bias_avx2(i, bias, width, o)
            });
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if input.len() >= SIMD_MIN_LEN && std::arch::is_aarch64_feature_detected!("neon") {
        // Choose on whole tensor length, exactly as the un-biased native op.
        // SAFETY: runtime NEON detection; the row mapper bounds every tail.
        run_chunked_rows(input, output, width, |i, o| unsafe {
            neon_erf::gelu_bias(i, bias, width, o)
        });
        return;
    }
    run_chunked_rows(input, output, width, |i, o| {
        for (row_in, row_out) in i.chunks(width).zip(o.chunks_mut(width)) {
            for ((o, &v), &b) in row_out.iter_mut().zip(row_in).zip(bias) {
                *o = erf_gelu_scalar(v + b);
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Exact (bit-identical) elementwise kernels
// ---------------------------------------------------------------------------
//
// Unlike the rest of this module these are **not** approximations. Each is a
// sign-bit mask, an IEEE-754 division, or `vroundps` in an explicit rounding
// mode, so the vector body, the masked tail and the scalar fallback all produce
// bit-identical results — `-0.0`, `±Inf`, subnormals and NaN payloads included.
// There is no `SIMD_MIN_LEN` accuracy seam here, only a throughput one.
//
// They needed their own kernels because `UnaryMathKernel::execute_f32` used to
// hand `write_mapped` a closure that ran `MathOp::apply` — a 24-arm `match` —
// *inside* the element loop. LLVM could not hoist it, so even `Neg`, which is
// one `vxorps`, compiled to a per-element jump table. Measured against ORT that
// put `Neg` at 0.049x at 1M elements while the plugin EP was claiming the op.
// ---------------------------------------------------------------------------

/// `y = -x`. Flips the sign bit; exact for every input, `NaN` keeps its payload
/// with the sign flipped and `-0.0 -> +0.0`.
pub(crate) fn neg_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, |v: f32| -v, neg_avx2);
}

/// `y = |x|`. Clears the sign bit; exact, and `|NaN|` keeps its payload.
pub(crate) fn abs_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, f32::abs, abs_avx2);
}

/// `y = 1 / x`.
///
/// `vdivps`, **not** `vrcpps`: the reciprocal approximation carries only ~12
/// bits and would break the bit-exactness this group promises. Division is
/// correctly rounded, so this matches `1.0 / x` exactly, including
/// `1/+0 = +Inf` and `1/-0 = -Inf`.
pub(crate) fn reciprocal_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, |v: f32| 1.0 / v, reciprocal_avx2);
}

/// `y = floor(x)`, `vroundps` mode 1 — identical to `f32::floor`.
pub(crate) fn floor_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, f32::floor, floor_avx2);
}

/// `y = ceil(x)`, `vroundps` mode 2 — identical to `f32::ceil`.
pub(crate) fn ceil_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, f32::ceil, ceil_avx2);
}

/// `y = round-half-to-even(x)`, `vroundps` mode 0.
///
/// ONNX `Round` is banker's rounding, which is `f32::round_ties_even` and
/// `_MM_FROUND_TO_NEAREST_INT` — *not* `f32::round`, which rounds halves away
/// from zero.
pub(crate) fn round_ties_even_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, f32::round_ties_even, round_ties_even_avx2);
}

/// ONNX `Sign`: `-1` / `0` / `+1`, with `sign(±0) = 0` and `sign(NaN) = NaN`.
///
/// Built from two *ordered* compares, which are false for `NaN`, so a `NaN`
/// input falls through both selects and is returned unchanged — matching the
/// scalar `is_nan()` branch bit-for-bit, payload included.
pub(crate) fn sign_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, sign_scalar, sign_avx2);
}

/// `y = x / (1 + |x|)`, ONNX `Softsign`.
///
/// One `vandps` and one `vdivps`, both exact, so this is bit-identical to the
/// scalar form rather than an approximation of it.
pub(crate) fn softsign_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, softsign_scalar, softsign_avx2);
}

/// ONNX `Sign`: `-1` / `0` / `+1`, with `sign(±0) = +0` and `sign(NaN) = NaN`.
///
/// The `NaN` input is returned **unchanged**, payload and sign bit included.
/// This function used to return the canonical `f32::NAN` instead, which
/// silently rewrote `0xFFC01234` to `0x7FC01234`. ORT 1.28.0's CPU `Sign`
/// preserves the input bit pattern (verified on both signs and a non-default
/// payload), and so does the AVX2 path below — its ordered compares are all
/// false for `NaN`, so the lane falls through every select. Canonicalising was
/// the odd one out, and it is what made the two paths disagree.
#[inline]
pub(crate) fn sign_scalar(x: f32) -> f32 {
    if x.is_nan() {
        x
    } else if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// ONNX `Softsign`: `x / (1 + |x|)`.
#[inline]
pub(crate) fn softsign_scalar(x: f32) -> f32 {
    x / (1.0 + x.abs())
}

// ---------------------------------------------------------------------------
// Scalar reference implementations
//
// These are the *exact* libm forms, not the polynomial. They are what runs
// when AVX2+FMA is unavailable, so a legacy target keeps today's accuracy and
// today's speed rather than inheriting a slow software-`fma` polynomial.
// ---------------------------------------------------------------------------

#[inline]
/// `ln(x)`, the scalar reference for [`log_f32_slice`].
fn log_scalar(x: f32) -> f32 {
    x.ln()
}

/// `Celu(x) = max(0, x) + min(0, alpha * (exp(x / alpha) - 1))`.
///
/// This is ONNX's definition evaluated literally, which is also what ORT does.
/// `alpha` is required to be non-zero by the spec.
pub(crate) fn celu_scalar(x: f32, alpha: f32) -> f32 {
    // Transcribing the formula literally is not enough. Rust's `f32::max` and
    // `f32::min` are IEEE-754 `maxNum`/`minNum`: they return the *other*
    // operand when one is NaN, so both terms collapse to zero and `Celu(NaN)`
    // comes out `0.0`. ORT propagates NaN, and so does `celu_ps` (whose
    // `maxps` keeps it) -- without this guard the answer would depend on
    // whether the slice was long enough for the vector path and on whether the
    // host has AVX2, which is exactly what `dispatch!` exists to prevent.
    if x.is_nan() {
        return x;
    }
    x.max(0.0) + (alpha * ((x / alpha).exp() - 1.0)).min(0.0)
}

/// `Elu(x) = x` for `x >= 0`, `alpha * (e^x - 1)` below it.
///
/// `exp(x) - 1` rather than `exp_m1(x)`, deliberately. `exp_m1` is the more
/// accurate spelling near zero and is what `Activation::apply` used, but ORT
/// evaluates `(x.exp() - 1)` and there is no AVX2 `expm1` to match it with, so
/// a vector path would have to disagree with whichever one this returned. The
/// two differ by at most a half-ulp of `1.0` (~6e-8) in absolute terms,
/// comfortably inside this module's `4e-7` bound, and picking ORT's spelling
/// makes the scalar path, the vector path and the oracle the same function.
pub(crate) fn elu_scalar(x: f32, alpha: f32) -> f32 {
    if x >= 0.0 { x } else { alpha * (x.exp() - 1.0) }
}

/// `LeakyRelu(x) = x` for `x >= 0`, `alpha * x` below it.
///
/// NaN answers false to `>= 0` and comes back out of `alpha * NaN` as NaN, so
/// the sign of a quiet NaN payload is the only thing the two branches can
/// disagree about -- and the vector path passes NaN through untouched, which
/// is why the agreement test compares NaN by `is_nan()` and everything else
/// bit for bit.
pub(crate) fn leaky_relu_scalar(x: f32, alpha: f32) -> f32 {
    if x < 0.0 { alpha * x } else { x }
}

/// `HardSigmoid(x) = max(0, min(1, alpha * x + beta))`.
///
/// `clamp` rather than `min`/`max`: Rust's `f32::min`/`max` are IEEE
/// `minNum`/`maxNum` and return the *other* operand when one is NaN, so the
/// literal ONNX spelling would answer `0` for a NaN input. `f32::clamp`
/// returns NaN for a NaN input (it only panics when the *bounds* are NaN),
/// which is what the AVX2 path does and what this EP does everywhere else.
pub(crate) fn hard_sigmoid_scalar(x: f32, alpha: f32, beta: f32) -> f32 {
    (alpha * x + beta).clamp(0.0, 1.0)
}

/// `ThresholdedRelu(x) = x` for `x > alpha`, `0` otherwise.
pub(crate) fn thresholded_relu_scalar(x: f32, alpha: f32) -> f32 {
    if x > alpha { x } else { 0.0 }
}

/// `Selu(x) = gamma * x` for `x > 0`, `gamma * alpha * (e^x - 1)` otherwise.
///
/// ONNX's predicate is `x > 0`, so `-0` goes down the *negative* branch. That
/// used to be evaluated as `alpha * x.exp_m1()`, which preserves the sign and
/// returns `-0`; written with `exp() - 1` -- the only spelling an AVX2 path
/// can have, since there is no vector `expm1` -- the subtraction yields `+0`
/// instead. Those are different answers, so the sign had to be settled by
/// measurement rather than by preference: a signed-zero comparison against
/// ORT's own Selu kernel says **ORT returns `+0`**, which means the old
/// `exp_m1` scalar was the one that disagreed. This kernel matches ORT.
pub(crate) fn selu_scalar(x: f32, alpha: f32, gamma: f32) -> f32 {
    if x > 0.0 {
        gamma * x
    } else {
        gamma * (alpha * (x.exp() - 1.0))
    }
}

/// `Softplus(x) = ln(1 + e^x)`, in the stable form
/// `max(x, 0) + ln(1 + e^-|x|)`.
#[inline]
pub(crate) fn softplus_scalar(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// `Mish(x) = x * tanh(softplus(x))`.
fn mish_scalar(x: f32) -> f32 {
    x * softplus_scalar(x).tanh()
}

fn tanh_scalar(x: f32) -> f32 {
    x.tanh()
}

/// Correctly-rounded `erf`, the fallback when no vector path applies.
/// `libm::erf` is `f64`; see
/// [`erf_f32_slice`].
#[inline]
fn erf_scalar(x: f32) -> f32 {
    crate::kernels::elementwise::erf(f64::from(x)) as f32
}

/// Exact GELU on the scalar fallback, in `f64` throughout to match the
/// pre-existing `kernels::gelu::exact_gelu`.
#[inline]
fn erf_gelu_scalar(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    let xf = f64::from(x);
    (0.5 * xf * (1.0 + crate::kernels::elementwise::erf(xf * std::f64::consts::FRAC_1_SQRT_2)))
        as f32
}

#[inline]
fn sigmoid_scalar(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn tanh_gelu_scalar(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    let xf = x as f64;
    let inner = f64::from(GELU_B) * (xf + f64::from(GELU_C) * xf * xf * xf);
    (0.5 * xf * (1.0 + inner.tanh())) as f32
}

#[inline]
fn quick_gelu_scalar(x: f32, alpha: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    x * sigmoid_scalar(alpha * x)
}

// ---------------------------------------------------------------------------
// AVX2 + FMA kernels
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{GELU_B, GELU_C, erf_c, exp_c, log_c, logistic_c, tanh_c};
    use core::arch::x86_64::*;

    /// `[-1; 7] ++ [0; 8]`. Loading 8 lanes at offset `7 - rem` yields a mask
    /// with exactly `rem` active lanes for `rem` in `1..=7`.
    #[rustfmt::skip]
    static MASK_TABLE: [i32; 15] = [
        -1, -1, -1, -1, -1, -1, -1,
        0, 0, 0, 0, 0, 0, 0, 0,
    ];

    /// Mask selecting the low `rem` lanes. `rem` must be in `1..=7`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn tail_mask(rem: usize) -> __m256i {
        debug_assert!((1..=7).contains(&rem));
        // SAFETY: `7 - rem` is in `0..=6`, so the 8-lane read stays inside the
        // 15-element table.
        unsafe { _mm256_loadu_si256(MASK_TABLE.as_ptr().add(7 - rem).cast()) }
    }

    /// MLAS's NaN-preserving two-step clamp. `maxps`/`minps` return their
    /// *second* operand when either input is NaN, so passing the value second
    /// lets NaN through.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn clamp_nan_preserving(v: __m256, lower: f32, upper: f32) -> __m256 {
        let v = _mm256_max_ps(_mm256_set1_ps(lower), v);
        _mm256_min_ps(_mm256_set1_ps(upper), v)
    }

    /// `tanh` over 8 lanes, following `MlasTanhKernel` but saturating to `±1`
    /// outside `[-9, 9]` instead of returning the polynomial at the clamp
    /// point.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn tanh_ps(x: __m256) -> __m256 {
        unsafe {
            let v = clamp_nan_preserving(x, tanh_c::LOWER, tanh_c::UPPER);
            let v2 = _mm256_mul_ps(v, v);

            let mut p = _mm256_fmadd_ps(
                v2,
                _mm256_set1_ps(tanh_c::ALPHA_13),
                _mm256_set1_ps(tanh_c::ALPHA_11),
            );
            p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(tanh_c::ALPHA_9));
            p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(tanh_c::ALPHA_7));
            p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(tanh_c::ALPHA_5));
            p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(tanh_c::ALPHA_3));
            p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(tanh_c::ALPHA_1));
            p = _mm256_mul_ps(p, v);

            let mut q = _mm256_fmadd_ps(
                v2,
                _mm256_set1_ps(tanh_c::BETA_6),
                _mm256_set1_ps(tanh_c::BETA_4),
            );
            q = _mm256_fmadd_ps(q, v2, _mm256_set1_ps(tanh_c::BETA_2));
            q = _mm256_fmadd_ps(q, v2, _mm256_set1_ps(tanh_c::BETA_0));

            // The rational overshoots `tanh`'s mathematical range. Sweeping
            // every f32 in `[8, 9]` through this exact FMA evaluation order,
            // `p/q` exceeds `1.0` for 57 437 of them, spanning
            // `[8.127431, 8.999997]` and peaking at `1.0000002` near
            // `|x| = 8.4755`. ORT ships the overshoot — ORT 1.28.0 CPU
            // `Tanh(8.442762)` returns `1.0000001` — and downstream code is
            // entitled to assume `|tanh| <= 1`, so we pin to `[-1, 1]`. This
            // is a deliberate, measured divergence from ORT in favour of the
            // mathematical range. (The counts are FMA-specific: the same
            // constants evaluated without fusion overshoot on only 26 503
            // points over `[8.052297, 8.999964]`.)
            // The `[-1, 1]` clamp is also the saturation. Because the input was
            // already clamped to `[-9, 9]`, the largest argument the rational
            // ever sees is `±9` — and there `p` and `q` come out bit-equal
            // (`0x3fcd33e9`), so `p/q` is *exactly* `±1.0` and the clamp,
            // being inclusive, returns it unchanged. The margin is equality,
            // not slack: the overshoot to `1.0000001` happens strictly inside
            // the range, near `|v| = 8.9999971`, and is what the clamp is
            // actually for. So every `|x| >= 9` — up to and including `±Inf` —
            // already leaves here as exactly `±1` without a separate
            // saturation step, and `NaN` survives because `maxps`/`minps`
            // return their second operand on an unordered compare.
            // `saturation_blend_is_redundant_exhaustively` proves this over
            // all 1 047 527 424 finite `f32` with `|x| >= 9`, under the
            // default rounding mode (the property also holds under the other
            // three, but only round-to-nearest is exercised in CI).
            clamp_nan_preserving(_mm256_div_ps(p, q), -1.0, 1.0)
        }
    }

    /// `sigmoid` over 8 lanes, following `MlasLogisticKernel` but saturating
    /// to `0` / `1` outside `[-18, 18]`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn sigmoid_ps(x: __m256) -> __m256 {
        unsafe {
            let v = clamp_nan_preserving(x, logistic_c::LOWER, logistic_c::UPPER);
            let v2 = _mm256_mul_ps(v, v);

            let mut p = _mm256_fmadd_ps(
                v2,
                _mm256_set1_ps(logistic_c::ALPHA_9),
                _mm256_set1_ps(logistic_c::ALPHA_7),
            );
            p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(logistic_c::ALPHA_5));
            p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(logistic_c::ALPHA_3));
            p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(logistic_c::ALPHA_1));
            p = _mm256_mul_ps(p, v);

            let mut q = _mm256_fmadd_ps(
                v2,
                _mm256_set1_ps(logistic_c::BETA_10),
                _mm256_set1_ps(logistic_c::BETA_8),
            );
            q = _mm256_fmadd_ps(q, v2, _mm256_set1_ps(logistic_c::BETA_6));
            q = _mm256_fmadd_ps(q, v2, _mm256_set1_ps(logistic_c::BETA_4));
            q = _mm256_fmadd_ps(q, v2, _mm256_set1_ps(logistic_c::BETA_2));
            q = _mm256_fmadd_ps(q, v2, _mm256_set1_ps(logistic_c::BETA_0));

            let poly = _mm256_add_ps(_mm256_div_ps(p, q), _mm256_set1_ps(0.5));

            // As in `tanh_ps`, the `[0, 1]` clamp is also the saturation. The
            // rational only ever sees `±18`: at `+18` it gives exactly `1.0`,
            // which the inclusive clamp passes through, and at `-18` it gives
            // `-5.96e-8`, which the clamp pulls to `0.0`. Either way `|x| >=
            // 18` and `±Inf` leave here saturated without a separate step.
            // `saturation_blend_is_redundant_exhaustively` proves this over
            // all 1 039 138 816 finite `f32` with `|x| >= 18`.
            clamp_nan_preserving(poly, 0.0, 1.0)
        }
    }

    /// `0.5·x·(1 + tanh(B·(x + C·x³)))` over 8 lanes.
    ///
    /// `x = -Inf` is pinned to `0` to match the scalar kernel: the natural
    /// evaluation gives `0.5·(-Inf)·(1 - 1) = NaN`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn tanh_gelu_ps(x: __m256) -> __m256 {
        unsafe {
            let x2 = _mm256_mul_ps(x, x);
            // B·x + B·C·x³, arranged so a single fma covers the cubic term.
            let inner = _mm256_mul_ps(
                _mm256_set1_ps(GELU_B),
                _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(GELU_C), x2), x, x),
            );
            let t = tanh_ps(inner);
            let y = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_set1_ps(0.5), x),
                _mm256_add_ps(_mm256_set1_ps(1.0), t),
            );
            // Blending against zero is an `andnot` of the compare mask, which
            // is one uop where `vblendvps` is two on Zen. The mask is all-ones
            // or all-zeros, so the two are exactly equivalent here.
            let neg_inf = _mm256_cmp_ps(x, _mm256_set1_ps(f32::NEG_INFINITY), _CMP_EQ_OQ);
            _mm256_andnot_ps(neg_inf, y)
        }
    }

    /// `x·sigmoid(alpha·x)` over 8 lanes, with `x = -Inf` pinned to `0`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn quick_gelu_ps(x: __m256, alpha: __m256) -> __m256 {
        unsafe {
            let s = sigmoid_ps(_mm256_mul_ps(alpha, x));
            let y = _mm256_mul_ps(x, s);
            // Blending against zero is an `andnot` of the compare mask, which
            // is one uop where `vblendvps` is two on Zen. The mask is all-ones
            // or all-zeros, so the two are exactly equivalent here.
            let neg_inf = _mm256_cmp_ps(x, _mm256_set1_ps(f32::NEG_INFINITY), _CMP_EQ_OQ);
            _mm256_andnot_ps(neg_inf, y)
        }
    }

    /// `erf` over 8 lanes, following `MlasErfKernel` step for step.
    ///
    /// Both branches are evaluated for every lane and merged with `or`, which
    /// is what MLAS does: the inactive branch is forced to `+0.0` — the small
    /// branch by `andnot(split, ..)`, the big branch because zeroing its input
    /// collapses the polynomial to `1 - exp(-0) = 0` — so the `or` acts as a
    /// select. Being branch-free is why this beats a scalar `libm::erf` by far
    /// more than the 8× the SIMD width alone would give.
    ///
    /// The sign is stripped up front (`erf` is odd) and re-applied at the end
    /// with an `or`, so `erf(-0.0) = -0.0` and a negative `NaN` stays negative.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn erf_ps(x: __m256) -> __m256 {
        unsafe {
            let neg_zero = _mm256_set1_ps(-0.0);
            let sign = _mm256_and_ps(x, neg_zero);
            // `minps` returns its *second* operand when either is NaN, so a
            // NaN input survives the clamp — matching MLAS's operand order.
            let abs = _mm256_min_ps(
                _mm256_set1_ps(erf_c::UPPER_ABS_RANGE),
                _mm256_andnot_ps(neg_zero, x),
            );
            let sq = _mm256_mul_ps(abs, abs);

            // |x| <= 0.921875: erf(x) = |x|·(1 + P(x²)).
            let mut small = _mm256_fmadd_ps(
                _mm256_set1_ps(erf_c::SMALL_P0),
                sq,
                _mm256_set1_ps(erf_c::SMALL_P1),
            );
            small = _mm256_fmadd_ps(small, sq, _mm256_set1_ps(erf_c::SMALL_P2));
            small = _mm256_fmadd_ps(small, sq, _mm256_set1_ps(erf_c::SMALL_P3));
            small = _mm256_fmadd_ps(small, sq, _mm256_set1_ps(erf_c::SMALL_P4));
            small = _mm256_fmadd_ps(small, sq, _mm256_set1_ps(erf_c::SMALL_P5_MINUS_ONE));
            small = _mm256_fmadd_ps(small, abs, abs);

            // Ordered `>`, so a NaN lane is *false* here and therefore keeps
            // the small branch, whose polynomial already produced that NaN.
            let split = _mm256_cmp_ps(abs, _mm256_set1_ps(erf_c::SPLIT_BOUNDARY), _CMP_GT_OQ);
            let small = _mm256_andnot_ps(split, small);

            // |x| > 0.921875: erf(x) = 1 - exp(-R(|x|)).
            //
            // `R` is a degree-6 polynomial, evaluated by Estrin's scheme rather
            // than Horner's. Horner is six dependent FMAs deep; Estrin splits it
            // as `a^3 * (c0 a^3 + c1 a^2 + c2 a + c3) + (c4 a^2 + c5 a + c6)`,
            // whose halves evaluate independently, and is three deep for two
            // extra multiplies. See the note on [`erf_ps`] for why depth is what
            // costs here.
            let abs = _mm256_and_ps(split, abs);
            let sq_abs = _mm256_mul_ps(abs, abs);
            let cube_abs = _mm256_mul_ps(sq_abs, abs);
            let hi = _mm256_fmadd_ps(
                _mm256_set1_ps(erf_c::BIG_P0),
                abs,
                _mm256_set1_ps(erf_c::BIG_P1),
            );
            let hi_lo = _mm256_fmadd_ps(
                _mm256_set1_ps(erf_c::BIG_P2),
                abs,
                _mm256_set1_ps(erf_c::BIG_P3),
            );
            let hi = _mm256_fmadd_ps(hi, sq_abs, hi_lo);
            let lo = _mm256_fmadd_ps(
                _mm256_set1_ps(erf_c::BIG_P4),
                abs,
                _mm256_set1_ps(erf_c::BIG_P5),
            );
            let lo = _mm256_fmadd_ps(lo, abs, _mm256_set1_ps(erf_c::BIG_P6_MINUS_ONE));
            let big = _mm256_fmadd_ps(hi, cube_abs, lo);
            let big = _mm256_fmadd_ps(big, abs, abs);

            let neg_big = _mm256_max_ps(
                _mm256_set1_ps(erf_c::EXP_LOWER_RANGE),
                _mm256_xor_ps(big, neg_zero),
            );
            let y = _mm256_sub_ps(_mm256_set1_ps(1.0), exp_ps(neg_big));

            _mm256_or_ps(_mm256_or_ps(small, y), sign)
        }
    }

    /// `exp` over 8 lanes for arguments already clamped to
    /// `[EXP_LOWER_RANGE, 0]`, using `MlasErfConstants`' `exp` parameters.
    ///
    /// Range-reduces `x = k·ln2 + f` with `k` obtained by the add-then-subtract
    /// round-to-integer trick, evaluates a degree-6 polynomial on `f`, then
    /// scales by `2^k` built directly in the exponent field. Only the `erf` big
    /// branch calls this, so it deliberately does *not* handle overflow, `Inf`
    /// or `NaN`: those lanes are masked off before they reach it.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn exp_ps(x: __m256) -> __m256 {
        unsafe {
            let magic = _mm256_set1_ps(erf_c::EXP_C);
            let k = _mm256_fmadd_ps(_mm256_set1_ps(erf_c::EXP_LOG2_RECIPROCAL), x, magic);
            let k = _mm256_sub_ps(k, magic);

            let mut f = _mm256_fmadd_ps(k, _mm256_set1_ps(erf_c::EXP_LOG2_HI), x);
            f = _mm256_fmadd_ps(k, _mm256_set1_ps(erf_c::EXP_LOG2_LO), f);

            // Estrin again: three deep instead of six, for two extra
            // multiplies. This chain sits on `erf`'s critical path, behind the
            // big-branch polynomial, so its depth is what the whole kernel waits
            // on.
            let sq_f = _mm256_mul_ps(f, f);
            let cube_f = _mm256_mul_ps(sq_f, f);
            let hi = _mm256_fmadd_ps(
                _mm256_set1_ps(erf_c::EXP_P0),
                f,
                _mm256_set1_ps(erf_c::EXP_P1),
            );
            let hi_lo = _mm256_fmadd_ps(
                _mm256_set1_ps(erf_c::EXP_P2),
                f,
                _mm256_set1_ps(erf_c::EXP_P3),
            );
            let hi = _mm256_fmadd_ps(hi, sq_f, hi_lo);
            let lo = _mm256_fmadd_ps(
                _mm256_set1_ps(erf_c::EXP_P4),
                f,
                _mm256_set1_ps(erf_c::EXP_P5),
            );
            let lo = _mm256_fmadd_ps(lo, f, _mm256_set1_ps(erf_c::EXP_P6));
            let p = _mm256_fmadd_ps(hi, cube_f, lo);

            _mm256_mul_ps(p, power_of_2_ps(k))
        }
    }

    /// Full-range `exp` over 8 lanes: a port of `MlasComputeExpVector`.
    ///
    /// Unlike [`exp_ps`], which the `erf` big branch calls with arguments that
    /// are already clamped to `[-88.376, 0]`, this covers the entire `f32`
    /// line. Two differences buy that:
    ///
    /// * `2^m` is reconstructed in **two** pieces (XNNPACK's refinement). One
    ///   exponent field cannot express the full `[-150, 128]` range a
    ///   general-purpose `exp` needs, so the biased exponent is split into a
    ///   clamped `normal` part and an `overflow` remainder, and the two are
    ///   applied at different points in the Horner chain. This is what lets
    ///   subnormal results come out right instead of flushing early.
    /// # `NaN` survives without a mask, and the clamp's operand order is why
    ///
    /// The reconstruction reinterprets `biased` as an integer, and for a `NaN`
    /// argument that integer is meaningless — so it is worth being explicit
    /// about why a `NaN` cannot come out finite. `MINPS`/`MAXPS` return their
    /// **second** operand when either input is unordered. Both clamp steps put
    /// the value being clamped second (`min(UPPER, x)`, then `max(LOWER, v)`),
    /// so a `NaN` argument passes through the clamp unchanged; the first
    /// polynomial `fmadd(P0, v, P1)` then carries it into `p`, and every later
    /// step multiplies or adds `p`, so the `NaN` reaches the result. It holds
    /// for every payload and both signs, quiet and signalling alike, because
    /// `NaN * anything` is `NaN` — including `NaN * 0` and `NaN * Inf`, the two
    /// values the integer path can produce.
    ///
    /// **The operand order in the clamp is therefore load-bearing.** Rewriting
    /// `min(UPPER, x)` as `min(x, UPPER)` would silently replace every `NaN`
    /// with `UPPER_RANGE` and turn `exp(NaN)` into `+Inf`.
    /// [`exp_tests::nan_propagates_instead_of_becoming_finite`] pins this.
    ///
    /// An explicit `_CMP_UNORD_Q` compare plus `blendv` was measured as the
    /// alternative and cost about 10% of throughput at 256 K elements for no
    /// behavioural difference.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn exp_full_ps(x: __m256) -> __m256 {
        let mut v = _mm256_min_ps(_mm256_set1_ps(exp_c::UPPER_RANGE), x);
        v = _mm256_max_ps(_mm256_set1_ps(exp_c::LOWER_RANGE), v);

        let bias = _mm256_set1_ps(exp_c::ROUNDING_BIAS);
        let biased = _mm256_fmadd_ps(v, _mm256_set1_ps(exp_c::LOG2_RECIPROCAL), bias);
        let m = _mm256_sub_ps(biased, bias);

        v = _mm256_fmadd_ps(m, _mm256_set1_ps(exp_c::LOG2_HIGH), v);
        v = _mm256_fmadd_ps(m, _mm256_set1_ps(exp_c::LOG2_LOW), v);

        let max_exp = _mm256_set1_epi32(exp_c::MAXIMUM_EXPONENT);
        let min_exp = _mm256_set1_epi32(exp_c::MINIMUM_EXPONENT);
        let raw = _mm256_slli_epi32::<23>(_mm256_castps_si256(biased));
        let normal = _mm256_max_epi32(_mm256_min_epi32(raw, max_exp), min_exp);
        let overflow = _mm256_add_epi32(_mm256_sub_epi32(raw, normal), max_exp);
        let normal = _mm256_add_epi32(normal, max_exp);
        let overflow = _mm256_castsi256_ps(overflow);
        let normal = _mm256_castsi256_ps(normal);

        let mut p = _mm256_set1_ps(exp_c::P0);
        p = _mm256_fmadd_ps(p, v, _mm256_set1_ps(exp_c::P1));
        p = _mm256_fmadd_ps(p, v, _mm256_set1_ps(exp_c::P2));
        p = _mm256_fmadd_ps(p, v, _mm256_set1_ps(exp_c::P3));
        p = _mm256_fmadd_ps(p, v, _mm256_set1_ps(exp_c::P4));
        p = _mm256_fmadd_ps(p, v, _mm256_set1_ps(exp_c::P56));

        v = _mm256_mul_ps(v, overflow);
        p = _mm256_fmadd_ps(p, v, overflow);
        p = _mm256_mul_ps(p, normal);

        p
    }

    /// `ln(x)` for eight lanes, the Cephes decomposition.
    ///
    /// `x = m * 2^e` with `m` folded into `[sqrt(0.5), sqrt(2))`, then
    /// `ln x = ln m + e ln 2`, with `ln m` from a degree-8 polynomial in
    /// `f = m - 1`. `ln 2` is split `HI + LO` so `e * HI` is exact.
    ///
    /// Denormals are handled rather than flushed: they carry no usable exponent
    /// field, so they are pre-scaled by `2^25` and `25` is taken back off the
    /// recovered exponent. That keeps the whole subnormal range accurate
    /// instead of returning `-Inf` for it.
    ///
    /// Every IEEE special is restored by a final blend, because the bit
    /// surgery in the middle destroys them:
    ///
    /// | input | result |
    /// |---|---|
    /// | `+Inf` | `+Inf` |
    /// | `±0` | `-Inf` |
    /// | `x < 0` | `NaN` |
    /// | `NaN` | that same `NaN`, payload intact |
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn log_ps(x: __m256) -> __m256 {
        let zero = _mm256_setzero_ps();

        // Denormals (and only denormals: the compare is ordered, so NaN
        // and negatives answer false, and they are overwritten at the end
        // anyway) get scaled into the normal range first.
        let is_denorm = _mm256_and_ps(
            _mm256_cmp_ps(x, _mm256_set1_ps(f32::MIN_POSITIVE), _CMP_LT_OQ),
            _mm256_cmp_ps(x, zero, _CMP_GT_OQ),
        );
        let scale = _mm256_blendv_ps(
            _mm256_set1_ps(1.0),
            _mm256_set1_ps(log_c::DENORM_SCALE),
            is_denorm,
        );
        let scaled = _mm256_mul_ps(x, scale);
        let exp_fix = _mm256_and_ps(is_denorm, _mm256_set1_ps(log_c::DENORM_EXP));

        let bits = _mm256_castps_si256(scaled);
        // 126, not 127: the mantissa below is forced into [0.5, 1) rather than
        // [1, 2), so `x == m * 2^(field - 126)`. Using the usual 127 bias here
        // costs exactly one `ln 2` and is invisible near `x = 1`, which is why
        // it has to be caught at the top of the range (`ln(f32::MAX)`).
        let raw_exp = _mm256_sub_epi32(_mm256_srli_epi32::<23>(bits), _mm256_set1_epi32(126));
        let mut e = _mm256_sub_ps(_mm256_cvtepi32_ps(raw_exp), exp_fix);

        // Mantissa into [0.5, 1): keep the fraction field, force the
        // exponent field to 126.
        let m = _mm256_or_ps(
            _mm256_and_ps(
                scaled,
                _mm256_castsi256_ps(_mm256_set1_epi32(0x807f_ffffu32 as i32)),
            ),
            _mm256_set1_ps(0.5),
        );

        // Fold to [sqrt(0.5), sqrt(2)): below the split point, double the
        // mantissa and borrow one from the exponent.
        let lt = _mm256_cmp_ps(m, _mm256_set1_ps(log_c::SQRT_HALF), _CMP_LT_OQ);
        e = _mm256_sub_ps(e, _mm256_and_ps(lt, _mm256_set1_ps(1.0)));
        let f = _mm256_sub_ps(_mm256_add_ps(m, _mm256_and_ps(lt, m)), _mm256_set1_ps(1.0));

        let z = _mm256_mul_ps(f, f);
        let mut poly = _mm256_set1_ps(log_c::P0);
        poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P1));
        poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P2));
        poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P3));
        poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P4));
        poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P5));
        poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P6));
        poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P7));
        poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P8));
        poly = _mm256_mul_ps(poly, _mm256_mul_ps(f, z));

        poly = _mm256_fmadd_ps(e, _mm256_set1_ps(log_c::LN2_LO), poly);
        poly = _mm256_fnmadd_ps(z, _mm256_set1_ps(0.5), poly);
        let mut r = _mm256_add_ps(f, poly);
        r = _mm256_fmadd_ps(e, _mm256_set1_ps(log_c::LN2_HI), r);

        // Specials, innermost first.
        let nan = _mm256_set1_ps(f32::NAN);
        r = _mm256_blendv_ps(
            r,
            _mm256_set1_ps(f32::INFINITY),
            _mm256_cmp_ps(x, _mm256_set1_ps(f32::INFINITY), _CMP_EQ_OQ),
        );
        // `-0.0 < 0.0` is false in IEEE, so both zeros land here and both
        // give `-Inf`, which is what `f32::ln` does.
        r = _mm256_blendv_ps(
            r,
            _mm256_set1_ps(f32::NEG_INFINITY),
            _mm256_cmp_ps(x, zero, _CMP_EQ_OQ),
        );
        r = _mm256_blendv_ps(r, nan, _mm256_cmp_ps(x, zero, _CMP_LT_OQ));
        // Pass the original through so the payload survives.
        _mm256_blendv_ps(r, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q))
    }

    /// `LeakyRelu(x) = x` for `x >= 0`, `alpha * x` below it.
    ///
    /// One ordered compare and one blend. NaN answers false to `x < 0` and is
    /// passed through as itself; `-0.0` also answers false and keeps its sign,
    /// matching the scalar's `x >= 0` identity branch.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn leaky_relu_ps(x: __m256, alpha: __m256) -> __m256 {
        let below = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
        _mm256_blendv_ps(x, _mm256_mul_ps(alpha, x), below)
    }

    /// `HardSigmoid(x) = max(0, min(1, alpha * x + beta))`.
    ///
    /// The operand order of both clamps is load-bearing: `minps a, b` and
    /// `maxps a, b` return `b` whenever either operand is unordered, so the
    /// value has to be the *second* operand for NaN to survive. Written the
    /// other way round this returns `1` then `0` for a NaN input, silently.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn hard_sigmoid_ps(x: __m256, alpha: __m256, beta: __m256) -> __m256 {
        // Use separate mul + add rather than FMA so cancellation matches the
        // scalar `alpha * x + beta` rounding across the SIMD dispatch threshold.
        let t = _mm256_add_ps(_mm256_mul_ps(alpha, x), beta);
        let capped = _mm256_min_ps(_mm256_set1_ps(1.0), t);
        _mm256_max_ps(_mm256_setzero_ps(), capped)
    }

    /// `ThresholdedRelu(x) = x` for `x > alpha`, `0` otherwise.
    ///
    /// NaN answers false to the ordered `>` and is therefore *not* passed
    /// through: it becomes `0`, exactly as the scalar's `if x > alpha` does.
    /// This is the one activation in this file where dropping NaN is the
    /// correct answer rather than a bug, because the comparison, not the
    /// arithmetic, decides the output.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn thresholded_relu_ps(x: __m256, alpha: __m256) -> __m256 {
        let keep = _mm256_cmp_ps(x, alpha, _CMP_GT_OQ);
        _mm256_and_ps(x, keep)
    }

    /// `Selu(x) = gamma * x` for `x > 0`, `gamma * alpha * (e^x - 1)` otherwise.
    ///
    /// The compare is `x <= 0` and ordered, which is ONNX's `x > 0` inverted:
    /// both zeros take the exponential branch and come out `+0`, matching ORT
    /// (see `selu_scalar`), while NaN answers false and is passed through the
    /// identity branch as `gamma * NaN`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn selu_ps(x: __m256, alpha: __m256, gamma: __m256) -> __m256 {
        // SAFETY: `#[target_feature(enable = "avx2,fma")]` on this function is
        // the same guarantee `exp_full_ps` asks for.
        let ex = unsafe { exp_full_ps(x) };
        let neg = _mm256_mul_ps(alpha, _mm256_sub_ps(ex, _mm256_set1_ps(1.0)));
        let below = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LE_OQ);
        _mm256_mul_ps(gamma, _mm256_blendv_ps(x, neg, below))
    }

    /// `Elu(x) = x` for `x >= 0`, `alpha * (e^x - 1)` below it.
    ///
    /// `alpha` arrives pre-splatted; it is a node attribute, so it is
    /// broadcast once per call rather than once per block.
    ///
    /// The compare is `x < 0` and ordered, which settles all three awkward
    /// inputs at once: NaN answers false and is passed through as itself,
    /// `-0.0` answers false and stays `-0.0` (matching the scalar's `x >= 0`),
    /// and `-Inf` answers true and lands on `alpha * (0 - 1) = -alpha`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn elu_ps(x: __m256, alpha: __m256) -> __m256 {
        // SAFETY: `#[target_feature(enable = "avx2,fma")]` on this function is
        // the same guarantee `exp_full_ps` asks for.
        let ex = unsafe { exp_full_ps(x) };
        let neg = _mm256_mul_ps(alpha, _mm256_sub_ps(ex, _mm256_set1_ps(1.0)));
        let below = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
        _mm256_blendv_ps(x, neg, below)
    }

    /// `Celu(x) = max(0, x) + min(0, alpha * (exp(x / alpha) - 1))`.
    ///
    /// Evaluated exactly as ONNX writes it. `alpha` is reciprocated once by the
    /// caller so the per-element cost is a multiply rather than a divide.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn celu_ps(x: __m256, alpha: __m256, inv_alpha: __m256) -> __m256 {
        unsafe {
            let zero = _mm256_setzero_ps();
            let e = exp_full_ps(_mm256_mul_ps(x, inv_alpha));
            let neg = _mm256_mul_ps(alpha, _mm256_sub_ps(e, _mm256_set1_ps(1.0)));
            // Operand order is load-bearing: `maxps a, b` returns `b` when
            // either operand is NaN, so `max(x, zero)` would quietly turn NaN
            // into 0. Passing `x` second propagates it, matching the scalar
            // reference. Same argument for `minps` on the negative half.
            _mm256_add_ps(_mm256_max_ps(zero, x), _mm256_min_ps(zero, neg))
        }
    }

    /// `Softplus(x) = max(x, 0) + log1p(exp(-|x|))` using the Sterbenz/Kahan
    /// cancellation-free `log1p(u) = (s == 1) ? u : log(s) * (u / (s - 1))`
    /// identity for `u = exp(-|x|) in [0, 1]`. Substitutes `1.0` for zero
    /// divisors before dividing so finite inputs never raise `FE_DIVBYZERO`
    /// or `FE_INVALID`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn softplus_ps(x: __m256) -> __m256 {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let neg_abs = _mm256_or_ps(x, _mm256_set1_ps(-0.0));
        // SAFETY: `avx2,fma` enabled by function attribute.
        let u = unsafe { exp_full_ps(neg_abs) };
        let s = _mm256_add_ps(one, u);
        let d = _mm256_sub_ps(s, one);
        let d_is_zero = _mm256_cmp_ps(d, zero, _CMP_EQ_OQ);
        let safe_d = _mm256_blendv_ps(d, one, d_is_zero);
        // SAFETY: `avx2,fma` enabled by function attribute.
        let log_s = unsafe { log_ps(s) };
        let ratio = _mm256_mul_ps(log_s, _mm256_div_ps(u, safe_d));
        let lp = _mm256_blendv_ps(ratio, u, d_is_zero);
        // Operand order is load-bearing: `maxps(0, x)` returns `x` when `x` is NaN.
        let pos = _mm256_max_ps(zero, x);
        _mm256_add_ps(pos, lp)
    }

    /// `Mish(x) = x * tanh(softplus(x))`, expressed directly in terms of
    /// `e = exp(-|x|) in [0, 1]` so subnormal negative tails (`x = -100`) do
    /// not flush prematurely inside `tanh_ps`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn mish_ps(x: __m256) -> __m256 {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let two = _mm256_set1_ps(2.0);
        let neg_abs = _mm256_or_ps(x, _mm256_set1_ps(-0.0));
        // SAFETY: `avx2,fma` enabled by function attribute.
        let e = unsafe { exp_full_ps(neg_abs) };
        let u = _mm256_mul_ps(e, _mm256_add_ps(two, e));
        let den_neg = _mm256_add_ps(two, u);

        let num_pos = _mm256_fmadd_ps(two, e, one);
        let den_pos = _mm256_fmadd_ps(two, _mm256_mul_ps(e, e), num_pos);

        let is_neg = _mm256_cmp_ps(x, zero, _CMP_LT_OQ);
        let num = _mm256_blendv_ps(num_pos, u, is_neg);
        let den = _mm256_blendv_ps(den_pos, den_neg, is_neg);
        _mm256_mul_ps(x, _mm256_div_ps(num, den))
    }

    /// `2^k` for integer-valued `k`, built by biasing and shifting into the
    /// exponent field (`MlasPowerOf2Float32x4`).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn power_of_2_ps(k: __m256) -> __m256 {
        let e = _mm256_add_epi32(_mm256_cvttps_epi32(k), _mm256_set1_epi32(127));
        _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e))
    }

    /// `0.5·x·(1 + erf(x/√2))` over 8 lanes.
    ///
    /// `x = -Inf` is pinned to `0` for the same reason as [`tanh_gelu_ps`]:
    /// the natural evaluation is `0.5·(-Inf)·(1 - 1) = NaN`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn erf_gelu_ps(x: __m256) -> __m256 {
        unsafe {
            let e = erf_ps(_mm256_mul_ps(x, _mm256_set1_ps(super::FRAC_1_SQRT_2_F32)));
            let y = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_set1_ps(0.5), x),
                _mm256_add_ps(_mm256_set1_ps(1.0), e),
            );
            // Blending against zero is an `andnot` of the compare mask, which
            // is one uop where `vblendvps` is two on Zen. The mask is all-ones
            // or all-zeros, so the two are exactly equivalent here.
            let neg_inf = _mm256_cmp_ps(x, _mm256_set1_ps(f32::NEG_INFINITY), _CMP_EQ_OQ);
            _mm256_andnot_ps(neg_inf, y)
        }
    }

    /// 8-lane AVX2+FMA `sin` (`IS_COS = false`) or `cos` (`IS_COS = true`)
    /// using 4-part Cody-Waite `pi/2` reduction on `|x| <= 8192` and exact
    /// scalar repair for out-of-range or non-finite lanes.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn trig_slice<const IS_COS: bool>(input: &[f32], output: &mut [f32]) {
        use super::trig_c;
        assert_eq!(
            input.len(),
            output.len(),
            "AVX2 trig input/output lengths must match"
        );
        let len = input.len();
        if len == 0 {
            return;
        }
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff_u32 as i32));
        let sign_bit = _mm256_set1_ps(-0.0);
        let limit = _mm256_set1_ps(trig_c::RANGE_LIMIT);
        let inv_pio2 = _mm256_set1_ps(trig_c::FRAC_2_PI);
        let c1 = _mm256_set1_ps(trig_c::PIO2_1);
        let c2 = _mm256_set1_ps(trig_c::PIO2_2);
        let c3 = _mm256_set1_ps(trig_c::PIO2_3);
        let c4 = _mm256_set1_ps(trig_c::PIO2_4);
        let s1 = _mm256_set1_ps(trig_c::S1);
        let s2 = _mm256_set1_ps(trig_c::S2);
        let s3 = _mm256_set1_ps(trig_c::S3);
        let cp1 = _mm256_set1_ps(trig_c::C1);
        let cp2 = _mm256_set1_ps(trig_c::C2);
        let cp3 = _mm256_set1_ps(trig_c::C3);
        let neg_half = _mm256_set1_ps(-0.5);
        let one = _mm256_set1_ps(1.0);
        let one_i = _mm256_set1_epi32(1);
        let two_i = _mm256_set1_epi32(2);

        let mut i = 0usize;
        while i < len {
            let rem = len - i;
            let (x, live_mask) = if rem >= 8 {
                // SAFETY: `rem >= 8` proves 8 initialized elements at `input[i..]`.
                (unsafe { _mm256_loadu_ps(input.as_ptr().add(i)) }, 0xffu32)
            } else {
                let mut lanes = [0.0f32; 8];
                lanes[..rem].copy_from_slice(&input[i..]);
                // SAFETY: stack buffer has 8 initialized elements.
                (
                    unsafe { _mm256_loadu_ps(lanes.as_ptr()) },
                    (1u32 << rem) - 1,
                )
            };

            let abs_x = _mm256_and_ps(x, abs_mask);
            let in_range = _mm256_cmp_ps(abs_x, limit, _CMP_LE_OQ);
            let repair_mask = ((_mm256_movemask_ps(in_range) as u32) ^ 0xff) & live_mask;

            let safe_abs = _mm256_and_ps(in_range, abs_x);
            let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                _mm256_mul_ps(safe_abs, inv_pio2),
            );
            let q = _mm256_cvtps_epi32(k);
            let mut r = _mm256_fnmadd_ps(k, c1, safe_abs);
            r = _mm256_fnmadd_ps(k, c2, r);
            r = _mm256_fnmadd_ps(k, c3, r);
            r = _mm256_fnmadd_ps(k, c4, r);

            let r2 = _mm256_mul_ps(r, r);
            let s_poly = _mm256_fmadd_ps(r2, _mm256_fmadd_ps(r2, s3, s2), s1);
            let sin_r = _mm256_fmadd_ps(_mm256_mul_ps(r, r2), s_poly, r);

            let c_poly = _mm256_fmadd_ps(r2, _mm256_fmadd_ps(r2, cp3, cp2), cp1);
            let cos_r = _mm256_fmadd_ps(r2, _mm256_fmadd_ps(r2, c_poly, neg_half), one);

            let q_eff = if IS_COS {
                _mm256_add_epi32(q, one_i)
            } else {
                q
            };
            let use_cos = _mm256_castsi256_ps(_mm256_slli_epi32::<31>(q_eff));
            let mag = _mm256_blendv_ps(sin_r, cos_r, use_cos);
            let neg_mask =
                _mm256_castsi256_ps(_mm256_slli_epi32::<30>(_mm256_and_si256(q_eff, two_i)));
            let y = if IS_COS {
                _mm256_xor_ps(mag, neg_mask)
            } else {
                let x_sign = _mm256_and_ps(x, sign_bit);
                _mm256_xor_ps(mag, _mm256_xor_ps(neg_mask, x_sign))
            };

            if rem >= 8 {
                // SAFETY: `rem >= 8` proves 8 writable elements at `output[i..]`.
                unsafe { _mm256_storeu_ps(output.as_mut_ptr().add(i), y) };
            } else {
                let mut lanes = [0.0f32; 8];
                // SAFETY: stack buffer has 8 elements; only live prefix is copied.
                unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), y) };
                output[i..].copy_from_slice(&lanes[..rem]);
            }

            if repair_mask != 0 {
                let mut m = repair_mask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    let v = input[i + lane];
                    output[i + lane] = if IS_COS { v.cos() } else { v.sin() };
                    m &= m - 1;
                }
            }
            i += 8;
        }
    }

    /// Like [`map_ps`], but adds a `width`-element bias row to each `width`-element
    /// slab of the input before applying `kernel`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn map_bias_ps(
        input: &[f32],
        bias: &[f32],
        width: usize,
        output: &mut [f32],
        kernel: impl Fn(__m256) -> __m256,
    ) {
        unsafe {
            let bptr = bias.as_ptr();
            // `chunks`, not `chunks_exact`: a tensor that is not a whole number
            // of rows must still get every element written. ONNX broadcasts the
            // bias as `bias[i % width]`, so a short final row consumes the
            // matching prefix of the bias — which is what the shorter row length
            // produces here.
            for (row_in, row_out) in input.chunks(width).zip(output.chunks_mut(width)) {
                let len = row_in.len();
                let body = len & !7;
                let rem = len - body;
                let src = row_in.as_ptr();
                let dst = row_out.as_mut_ptr();
                let mut i = 0;
                while i < body {
                    let v =
                        _mm256_add_ps(_mm256_loadu_ps(src.add(i)), _mm256_loadu_ps(bptr.add(i)));
                    _mm256_storeu_ps(dst.add(i), kernel(v));
                    i += 8;
                }
                if rem != 0 {
                    let mask = tail_mask(rem);
                    let v = _mm256_add_ps(
                        _mm256_maskload_ps(src.add(body), mask),
                        _mm256_maskload_ps(bptr.add(body), mask),
                    );
                    _mm256_maskstore_ps(dst.add(body), mask, kernel(v));
                }
            }
        }
    }

    /// Apply an 8-lane kernel across a slice. The `< 8` remainder is processed
    /// through the *same* kernel via a masked load/store, so every element of
    /// the output — tail included — is computed identically.
    ///
    /// The `target_feature` is load-bearing, not decoration. LLVM will not
    /// inline a callee that requires a feature its caller lacks — a *strict*
    /// superset; equal feature sets inline fine, which is the whole point of
    /// putting `avx2,fma` back here. Without it the `kernel` closures — which
    /// are all `avx2,fma` — cannot be inlined into this loop. Today that is masked:
    /// every caller is itself `avx2,fma`, so `map_ps` gets inlined *upwards*
    /// into the caller first and the closure folds in afterwards. That is a
    /// property of the current inlining decision, not a guarantee. Grow this
    /// function past the inline threshold and the closure becomes a real call
    /// per 8 elements, which for a kernel like `erf_ps` would also force all
    /// of its constants to be re-materialised on every call.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn map_ps(
        input: &[f32],
        output: &mut [f32],
        kernel: impl Fn(__m256) -> __m256,
    ) {
        assert_eq!(
            input.len(),
            output.len(),
            "AVX2 activation input/output lengths must match"
        );
        unsafe {
            let n = input.len();
            let src = input.as_ptr();
            let dst = output.as_mut_ptr();
            let body = n & !7;
            let mut i = 0;
            while i < body {
                _mm256_storeu_ps(dst.add(i), kernel(_mm256_loadu_ps(src.add(i))));
                i += 8;
            }
            let rem = n - body;
            if rem != 0 {
                let mask = tail_mask(rem);
                let v = _mm256_maskload_ps(src.add(body), mask);
                _mm256_maskstore_ps(dst.add(body), mask, kernel(v));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::tanh_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sigmoid_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::sigmoid_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::exp_full_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sqrt_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| core::arch::x86_64::_mm256_sqrt_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn neg_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    // XOR the sign bit. `_mm256_sub_ps(zero, v)` would turn `-0.0` into `+0.0`
    // correctly but map `NaN` through an arithmetic op; the mask is exact.
    let sign = _mm256_set1_ps(-0.0);
    unsafe { avx2::map_ps(input, output, |v| _mm256_xor_ps(v, sign)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn abs_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    let mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    unsafe { avx2::map_ps(input, output, |v| _mm256_and_ps(v, mask)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn reciprocal_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    unsafe { avx2::map_ps(input, output, |v| _mm256_div_ps(one, v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn floor_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    unsafe { avx2::map_ps(input, output, |v| _mm256_floor_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ceil_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    unsafe { avx2::map_ps(input, output, |v| _mm256_ceil_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn round_ties_even_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    unsafe {
        avx2::map_ps(input, output, |v| {
            _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v)
        })
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sign_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    unsafe {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let minus_one = _mm256_set1_ps(-1.0);
        avx2::map_ps(input, output, |v| {
            // `_CMP_GT_OQ`/`_CMP_LT_OQ` are *ordered*: both are false for NaN,
            // so a NaN lane selects neither `±1` nor `0` and `v` survives.
            let pos = _mm256_cmp_ps::<_CMP_GT_OQ>(v, zero);
            let neg = _mm256_cmp_ps::<_CMP_LT_OQ>(v, zero);
            // Zero (either sign) is ordered-equal to zero, so it takes this
            // arm and yields `+0.0`, which is what ONNX `Sign` specifies.
            let eq = _mm256_cmp_ps::<_CMP_EQ_OQ>(v, zero);
            let out = _mm256_blendv_ps(v, zero, eq);
            let out = _mm256_blendv_ps(out, one, pos);
            _mm256_blendv_ps(out, minus_one, neg)
        })
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softsign_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    unsafe {
        let one = _mm256_set1_ps(1.0);
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        avx2::map_ps(input, output, |v| {
            _mm256_div_ps(v, _mm256_add_ps(one, _mm256_and_ps(v, abs_mask)))
        })
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn erf_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::erf_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn erf_gelu_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::erf_gelu_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_gelu_bias_avx2(input: &[f32], bias: &[f32], width: usize, output: &mut [f32]) {
    unsafe { avx2::map_bias_ps(input, bias, width, output, |v| avx2::tanh_gelu_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn erf_gelu_bias_avx2(input: &[f32], bias: &[f32], width: usize, output: &mut [f32]) {
    unsafe { avx2::map_bias_ps(input, bias, width, output, |v| avx2::erf_gelu_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_gelu_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::tanh_gelu_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quick_gelu_avx2(input: &[f32], output: &mut [f32], alpha: f32) {
    unsafe {
        let a = core::arch::x86_64::_mm256_set1_ps(alpha);
        avx2::map_ps(input, output, |v| avx2::quick_gelu_ps(v, a))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn log_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::log_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mish_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::mish_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softplus_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::softplus_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sin_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::trig_slice::<false>(input, output) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cos_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::trig_slice::<true>(input, output) }
}

/// `LeakyRelu` over a whole slice.
///
/// # Safety
/// The host must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn leaky_relu_avx2(input: &[f32], output: &mut [f32], alpha: f32) {
    // SAFETY: the caller guarantees AVX2+FMA.
    unsafe {
        let a = core::arch::x86_64::_mm256_set1_ps(alpha);
        avx2::map_ps(input, output, |v| avx2::leaky_relu_ps(v, a));
    }
}

/// `HardSigmoid` over a whole slice.
///
/// # Safety
/// The host must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hard_sigmoid_avx2(input: &[f32], output: &mut [f32], alpha: f32, beta: f32) {
    // SAFETY: the caller guarantees AVX2+FMA.
    unsafe {
        let a = core::arch::x86_64::_mm256_set1_ps(alpha);
        let b = core::arch::x86_64::_mm256_set1_ps(beta);
        avx2::map_ps(input, output, |v| avx2::hard_sigmoid_ps(v, a, b));
    }
}

/// `ThresholdedRelu` over a whole slice.
///
/// # Safety
/// The host must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn thresholded_relu_avx2(input: &[f32], output: &mut [f32], alpha: f32) {
    // SAFETY: the caller guarantees AVX2+FMA.
    unsafe {
        let a = core::arch::x86_64::_mm256_set1_ps(alpha);
        avx2::map_ps(input, output, |v| avx2::thresholded_relu_ps(v, a));
    }
}

/// `Selu` over a whole slice.
///
/// # Safety
/// The host must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn selu_avx2(input: &[f32], output: &mut [f32], alpha: f32, gamma: f32) {
    // SAFETY: the caller guarantees AVX2+FMA.
    unsafe {
        let a = core::arch::x86_64::_mm256_set1_ps(alpha);
        let g = core::arch::x86_64::_mm256_set1_ps(gamma);
        avx2::map_ps(input, output, |v| avx2::selu_ps(v, a, g));
    }
}

/// `Elu` over a whole slice.
///
/// # Safety
/// The host must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn elu_avx2(input: &[f32], output: &mut [f32], alpha: f32) {
    // SAFETY: the caller guarantees AVX2+FMA.
    unsafe {
        let a = core::arch::x86_64::_mm256_set1_ps(alpha);
        avx2::map_ps(input, output, |v| avx2::elu_ps(v, a));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn celu_avx2(input: &[f32], output: &mut [f32], alpha: f32) {
    unsafe {
        let a = core::arch::x86_64::_mm256_set1_ps(alpha);
        let inv = core::arch::x86_64::_mm256_set1_ps(1.0 / alpha);
        avx2::map_ps(input, output, |v| avx2::celu_ps(v, a, inv))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- f64 references, rounded once to f32 --------------------------------

    pub(super) fn tanh_ref(x: f32) -> f32 {
        f64::from(x).tanh() as f32
    }

    pub(super) fn sigmoid_ref(x: f32) -> f32 {
        let x = f64::from(x);
        if x >= 0.0 {
            (1.0 / (1.0 + (-x).exp())) as f32
        } else {
            let e = x.exp();
            (e / (1.0 + e)) as f32
        }
    }

    fn tanh_gelu_ref(x: f32) -> f32 {
        if x == f32::NEG_INFINITY {
            return 0.0;
        }
        let xf = f64::from(x);
        let inner = f64::from(GELU_B) * (xf + f64::from(GELU_C) * xf * xf * xf);
        (0.5 * xf * (1.0 + inner.tanh())) as f32
    }

    fn quick_gelu_ref(x: f32, alpha: f32) -> f32 {
        if x == f32::NEG_INFINITY {
            return 0.0;
        }
        let xf = f64::from(x);
        let z = f64::from(alpha) * xf;
        let s = if z >= 0.0 {
            1.0 / (1.0 + (-z).exp())
        } else {
            let e = z.exp();
            e / (1.0 + e)
        };
        (xf * s) as f32
    }

    pub(super) fn erf_ref(x: f32) -> f32 {
        if x.is_nan() {
            return f32::NAN;
        }
        libm::erf(f64::from(x)) as f32
    }

    pub(super) fn erf_gelu_ref(x: f32) -> f32 {
        if x == f32::NEG_INFINITY {
            return 0.0;
        }
        let xf = f64::from(x);
        (0.5 * xf * (1.0 + libm::erf(xf * std::f64::consts::FRAC_1_SQRT_2))) as f32
    }

    /// Error normalised by the documented contract: absolute error scaled by
    /// `max(1, |x|)`. `tanh`/`sigmoid` are bounded in magnitude so the scale is
    /// 1; the GELU forms multiply by `x`, so their error scales with `|x|`.
    pub(super) fn scaled_err(got: f32, want: f32, x: f32) -> f64 {
        if (got.is_nan() && want.is_nan()) || got == want {
            return 0.0;
        }
        (f64::from(got) - f64::from(want)).abs() / f64::from(x).abs().max(1.0)
    }

    fn grid(lo: f32, hi: f32, n: usize, extra: &[f32]) -> Vec<f32> {
        let mut v: Vec<f32> = (0..n)
            .map(|i| lo + (hi - lo) * (i as f32) / (n as f32 - 1.0))
            .collect();
        v.extend_from_slice(extra);
        v
    }

    fn check(
        values: &[f32],
        got: &[f32],
        reference: impl Fn(f32) -> f32,
        bound: f64,
        name: &str,
    ) -> f64 {
        let mut worst = 0.0f64;
        let mut worst_at = 0.0f32;
        for (&x, &g) in values.iter().zip(got) {
            let e = scaled_err(g, reference(x), x);
            if e > worst {
                worst = e;
                worst_at = x;
            }
        }
        assert!(
            worst <= bound,
            "{name}: worst scaled error {worst:e} at x={worst_at:e} exceeds {bound:e}"
        );
        worst
    }

    // ---- accuracy sweeps ----------------------------------------------------

    /// Documented bound: `|err| <= 4e-7 * max(1, |x|)`.
    pub(super) const TANH_BOUND: f64 = 4e-7;
    /// Documented bound: `|err| <= 2e-7` (output is in `[0, 1]`).
    pub(super) const SIGMOID_BOUND: f64 = 2e-7;
    /// Documented bound: `|err| <= 4e-7 * max(1, |x|)`.
    const GELU_BOUND: f64 = 4e-7;

    #[test]
    fn tanh_dense_sweep_matches_f64_reference() {
        let extra = [
            -9.0,
            9.0,
            (-9.0f32).next_down(),
            9.0f32.next_up(),
            (-9.0f32).next_up(),
            9.0f32.next_down(),
            1e-3,
            -1e-3,
        ];
        let x = grid(-14.0, 14.0, 400_003, &extra);
        let mut out = vec![0.0f32; x.len()];
        tanh_f32_slice(&x, &mut out);
        let worst = check(&x, &out, tanh_ref, TANH_BOUND, "tanh");
        eprintln!("tanh worst scaled error: {worst:e}");
    }

    #[test]
    fn sigmoid_dense_sweep_matches_f64_reference() {
        let extra = [
            -18.0,
            18.0,
            (-18.0f32).next_down(),
            18.0f32.next_up(),
            (-18.0f32).next_up(),
            18.0f32.next_down(),
        ];
        let x = grid(-26.0, 26.0, 400_003, &extra);
        let mut out = vec![0.0f32; x.len()];
        sigmoid_f32_slice(&x, &mut out);
        let worst = check(&x, &out, sigmoid_ref, SIGMOID_BOUND, "sigmoid");
        eprintln!("sigmoid worst scaled error: {worst:e}");
    }

    #[test]
    fn tanh_gelu_dense_sweep_matches_f64_reference() {
        let x = grid(-25.0, 25.0, 400_003, &[]);
        let mut out = vec![0.0f32; x.len()];
        tanh_gelu_f32_slice(&x, &mut out);
        let worst = check(&x, &out, tanh_gelu_ref, GELU_BOUND, "tanh_gelu");
        eprintln!("tanh_gelu worst scaled error: {worst:e}");
    }

    #[test]
    fn quick_gelu_dense_sweep_matches_f64_reference() {
        for alpha in [1.0f32, 1.702, 0.5, -1.0, 2.0] {
            let x = grid(-25.0, 25.0, 200_003, &[]);
            let mut out = vec![0.0f32; x.len()];
            quick_gelu_f32_slice(&x, &mut out, alpha);
            // The sigmoid argument is `alpha * x`, so the error scales with
            // `|x|` only after accounting for the extra `alpha` factor.
            let bound = GELU_BOUND * f64::from(alpha.abs()).max(1.0);
            let worst = check(&x, &out, |v| quick_gelu_ref(v, alpha), bound, "quick_gelu");
            eprintln!("quick_gelu(alpha={alpha}) worst scaled error: {worst:e}");
        }
    }

    /// Documented bound: `|err| <= 3e-7` (output is in `[-1, 1]`). MLAS's own
    /// reference calls this polynomial "faithfully rounded", i.e. within one
    /// ulp of the correctly-rounded `f32` result; one ulp just below `1.0` is
    /// `5.96e-8`, so `3e-7` is a ~5x margin that still fails loudly if a
    /// coefficient is mistyped.
    pub(super) const ERF_BOUND: f64 = 3e-7;
    /// Documented bound: `|err| <= 4e-7 * max(1, |x|)`, as for tanh GELU.
    pub(super) const ERF_GELU_BOUND: f64 = 4e-7;

    #[test]
    fn erf_dense_sweep_matches_f64_reference() {
        // Both sides of the 0.921875 branch split, both sides of the 3.925
        // saturation clamp, and the near-zero region where the small
        // polynomial's leading term dominates.
        let extra = [
            0.921875,
            -0.921875,
            0.921875f32.next_up(),
            0.921875f32.next_down(),
            (-0.921875f32).next_up(),
            (-0.921875f32).next_down(),
            3.925,
            -3.925,
            3.925f32.next_up(),
            3.925f32.next_down(),
            1e-7,
            -1e-7,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
        ];
        let x = grid(-6.0, 6.0, 400_003, &extra);
        let mut out = vec![0.0f32; x.len()];
        erf_f32_slice(&x, &mut out);
        let worst = check(&x, &out, erf_ref, ERF_BOUND, "erf");
        eprintln!("erf worst scaled error: {worst:e}");
    }

    /// The interesting band is `|x| <= 1`, where `erf` is steep and the small
    /// polynomial runs; sample it far more densely than the wide sweep can.
    /// `erf`'s two on-path polynomials are evaluated by Estrin's scheme, which
    /// reassociates them, so the guard that the reassociation did not cost
    /// accuracy has to be tighter than `ERF_BOUND` — that bound carries five
    /// times the slack the kernel actually uses, so a reassociation four times
    /// worse would still pass it.
    ///
    /// Both the Horner and the Estrin evaluation reach a worst scaled error of
    /// exactly `2^-24` over this sweep, i.e. half an ulp, which is the best a
    /// correctly-rounded `f32` result can do. Pinning the *worst* case here
    /// means a regrouping that widens it fails, instead of being absorbed by
    /// `ERF_BOUND`. (Individual points do move: Estrin differs from Horner by
    /// one ulp at some two thousand of these inputs. It is the envelope that
    /// must not grow.)
    ///
    /// Calls `erf_avx2` rather than `erf_f32_slice` on purpose. The slice entry
    /// point dispatches to the scalar `libm` path when AVX2 is missing, which
    /// would exercise an implementation with no Estrin at all. Naming the kernel
    /// means the assertion is about the code the doc comment describes.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn erf_reassociation_costs_no_accuracy() {
        if !vector_path_available() {
            return;
        }
        let x = grid(-6.0, 6.0, 400_003, &[]);
        let mut out = vec![0.0f32; x.len()];
        // SAFETY: guarded by the runtime AVX2+FMA detection above.
        unsafe { erf_avx2(&x, &mut out) };
        check(&x, &out, erf_ref, 5.97e-8, "erf reassociation");
    }

    #[test]
    fn erf_dense_sweep_near_origin() {
        let x = grid(-1.5, 1.5, 400_003, &[]);
        let mut out = vec![0.0f32; x.len()];
        erf_f32_slice(&x, &mut out);
        let worst = check(&x, &out, erf_ref, ERF_BOUND, "erf near origin");
        eprintln!("erf near-origin worst scaled error: {worst:e}");
    }

    #[test]
    fn erf_gelu_dense_sweep_matches_f64_reference() {
        let x = grid(-25.0, 25.0, 400_003, &[]);
        let mut out = vec![0.0f32; x.len()];
        erf_gelu_f32_slice(&x, &mut out);
        let worst = check(&x, &out, erf_gelu_ref, ERF_GELU_BOUND, "erf_gelu");
        eprintln!("erf_gelu worst scaled error: {worst:e}");
    }

    /// `erf` saturates to exactly `±1` in `f32` well before the `3.925` clamp,
    /// so the clamp must not be observable: every input past it has to return
    /// exactly `±1.0`, not `1.0 - epsilon`.
    #[test]
    fn erf_saturates_to_exactly_one_past_the_clamp() {
        let mut x: Vec<f32> = vec![0.0; PAD];
        x.extend([
            3.925,
            3.93,
            4.0,
            5.0,
            10.0,
            1e10,
            f32::MAX,
            f32::INFINITY,
            -3.925,
            -3.93,
            -4.0,
            -5.0,
            -10.0,
            -1e10,
            f32::MIN,
            f32::NEG_INFINITY,
        ]);
        let mut out = vec![0.0f32; x.len()];
        erf_f32_slice(&x, &mut out);
        for (&v, &r) in x[PAD..].iter().zip(&out[PAD..]) {
            let want = if v > 0.0 { 1.0f32 } else { -1.0f32 };
            assert_eq!(
                r, want,
                "erf({v}) = {r}, expected exactly {want} (saturation is not exact)"
            );
        }
    }

    /// The scalar tail and the 8-lane body must agree, or a tensor's results
    /// would depend on its length modulo 8. `map_ps` routes the tail through
    /// the same kernel via a masked load/store, so this asserts bit equality
    /// rather than a tolerance.
    #[test]
    fn erf_tail_lanes_match_the_vector_body() {
        if !vector_path_available() {
            return;
        }
        let full: Vec<f32> = (0..SIMD_MIN_LEN + 8)
            .map(|i| -4.0 + 8.0 * (i as f32) / 39.0)
            .collect();
        let mut want = vec![0.0f32; full.len()];
        erf_f32_slice(&full, &mut want);
        for len in SIMD_MIN_LEN..full.len() {
            let mut got = vec![0.0f32; len];
            erf_f32_slice(&full[..len], &mut got);
            assert_eq!(got, want[..len], "erf length {len} disagrees with the body");
        }
    }

    // ---- special values -----------------------------------------------------

    /// Index of the first special value; the preceding lanes exist purely to
    /// push the slice over `SIMD_MIN_LEN` so the vector path is taken.
    const PAD: usize = SIMD_MIN_LEN;

    fn special_inputs() -> Vec<f32> {
        std::iter::repeat_n(0.0f32, PAD)
            .chain([
                f32::NEG_INFINITY,
                -0.0,
                0.0,
                f32::INFINITY,
                f32::NAN,
                -f32::MAX,
                f32::MAX,
                -1e30,
                1e30,
            ])
            .collect()
    }

    /// `sqrt` is not an approximation: the AVX2 body, the scalar tail and a
    /// plain `f32::sqrt` must agree **bit for bit** on every input, including
    /// the ones where a "fast" reciprocal-sqrt implementation would not. Every
    /// length in `0..=64` is covered so the 8-wide body and the masked tail are
    /// both exercised at every offset, and lengths below `SIMD_MIN_LEN` prove
    /// the scalar dispatch arm agrees too. Negative inputs are interleaved so
    /// the NaN-producing lanes run through the vector body as well, not only
    /// through `sqrt_special_values`.
    #[test]
    fn sqrt_is_bit_identical_to_scalar_at_every_length() {
        let base: Vec<f32> = (0..64)
            .map(|i| {
                // A spread that includes exact squares, non-squares, subnormals
                // and values whose sqrt is not representable.
                let v = match i % 8 {
                    0 => i as f32,
                    1 => 1.0 / (i as f32 + 1.0),
                    2 => (i as f32) * 1e-30,
                    3 => (i as f32) * 1e30,
                    4 => f32::from_bits(i as u32 + 1), // subnormals
                    5 => (i * i) as f32,
                    6 => 2.0f32.powi(i - 32),
                    _ => (i as f32) + 0.5,
                };
                // Every third lane is negative, so the vector body has to
                // produce NaN in arbitrary lane positions.
                if i % 3 == 1 { -v } else { v }
            })
            .collect();
        for len in 0..=64usize {
            let x = &base[..len];
            let mut got = vec![0.0f32; len];
            sqrt_f32_slice(x, &mut got);
            for (i, (&g, &v)) in got.iter().zip(x).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    v.sqrt().to_bits(),
                    "sqrt mismatch at len={len} index={i} input={v:e}"
                );
            }
        }
    }

    /// `log`'s error is relative to the *result*, not the input: `ln(1e-38)`
    /// is `-87.3`, where one ulp is `7.6e-6` and the shared `scaled_err`
    /// (which divides by `max(|x|,1)`) would call that a huge error. Divide by
    /// the reference magnitude instead, flooring at 1 so the region around
    /// `x = 1` — where `ln` legitimately passes through zero — stays an
    /// absolute test.
    fn log_err(got: f32, want: f32) -> f64 {
        if (got.is_nan() && want.is_nan()) || got == want {
            return 0.0;
        }
        (f64::from(got) - f64::from(want)).abs() / f64::from(want).abs().max(1.0)
    }

    const LOG_BOUND: f64 = 2e-7;

    fn log_sweep_inputs() -> Vec<f32> {
        // Spread over the whole positive exponent range, not just [0,1]: the
        // exponent reconstruction is the part most likely to be wrong.
        let mut values: Vec<f32> = (0..200_003)
            .map(|i| {
                let t = i as f32 / 200_002.0;
                (t * 176.0 - 88.0).exp2()
            })
            .collect();
        values.extend(grid(1e-6, 20.0, 100_003, &[]));
        values.extend(grid(0.9, 1.1, 50_003, &[]));
        values
    }

    fn check_log_sweep(values: &[f32], got: &[f32]) -> (usize, f64) {
        let mut checked = 0;
        let mut worst = 0.0f64;
        for (&xi, &got) in values.iter().zip(got) {
            let want = xi.ln();
            let e = log_err(got, want);
            checked += 1;
            worst = worst.max(e);
            assert!(e <= LOG_BOUND, "log({xi:e}) = {got}, want {want}");
        }
        (checked, worst)
    }

    #[test]
    fn log_special_values() {
        let mut x = special_inputs();
        x.extend_from_slice(&[1.0, std::f32::consts::E, 0.5]);
        let mut o = vec![0.0f32; x.len()];
        log_f32_slice(&x, &mut o);
        assert!(o[PAD].is_nan(), "log(-Inf) is NaN");
        assert_eq!(o[PAD + 1], f32::NEG_INFINITY, "log(-0) is -Inf");
        assert_eq!(o[PAD + 2], f32::NEG_INFINITY, "log(+0) is -Inf");
        assert_eq!(o[PAD + 3], f32::INFINITY, "log(+Inf) is +Inf");
        assert!(o[PAD + 4].is_nan(), "log(NaN)");
        assert!(o[PAD + 5].is_nan(), "log(-MAX) is NaN");
        assert!(log_err(o[PAD + 6], f32::MAX.ln()) <= LOG_BOUND);
        assert!(o[PAD + 7].is_nan(), "log(-1e30) is NaN");
        assert!(log_err(o[PAD + 8], 1e30f32.ln()) <= LOG_BOUND);
        assert_eq!(o[x.len() - 3], 0.0, "log(1) is exactly 0");
        assert!(log_err(o[x.len() - 2], 1.0) <= LOG_BOUND, "log(e) is 1");
        assert!(log_err(o[x.len() - 1], 0.5f32.ln()) <= LOG_BOUND);
    }

    /// The vector path must not flush subnormals: it scales them into the
    /// normal range instead, so the whole subnormal decade stays accurate.
    #[test]
    fn log_handles_subnormals() {
        let mut x = vec![0.0f32; PAD];
        x.extend_from_slice(&[
            f32::from_bits(1),
            f32::from_bits(2),
            f32::from_bits(0x0000_0f00),
            f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
        ]);
        let mut o = vec![0.0f32; x.len()];
        log_f32_slice(&x, &mut o);
        for (&xi, &got) in x[PAD..].iter().zip(&o[PAD..]) {
            let want = xi.ln();
            assert!(
                got.is_finite(),
                "log({xi:e}) returned {got}, so a subnormal was flushed"
            );
            let e = log_err(got, want);
            assert!(e <= LOG_BOUND, "log({xi:e}): {got} vs {want}, err {e:e}");
        }
    }

    #[test]
    fn log_dense_sweep_matches_scalar() {
        let x = log_sweep_inputs();
        let mut o = vec![0.0f32; x.len()];

        #[cfg(target_arch = "x86_64")]
        let simd_exercised = if vector_path_available() {
            // SAFETY: guarded by the runtime AVX2+FMA detection above. Calling
            // the kernel directly keeps this a SIMD-vs-scalar test even if the
            // public dispatch policy changes.
            unsafe { log_avx2(&x, &mut o) };
            true
        } else {
            log_f32_slice(&x, &mut o);
            false
        };
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        let simd_exercised = if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: guarded by the runtime NEON detection above.
            unsafe { neon_erf::log(&x, &mut o) };
            true
        } else {
            log_f32_slice(&x, &mut o);
            false
        };
        #[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", not(miri)))))]
        let simd_exercised = {
            log_f32_slice(&x, &mut o);
            false
        };

        let (checked, worst) = check_log_sweep(&x, &o);
        assert_eq!(checked, x.len(), "sweep did not exercise every sample");
        assert!(checked > 0, "sweep did not exercise anything");
        if simd_exercised {
            assert!(
                worst > 0.0,
                "SIMD sweep unexpectedly matched scalar at every sample"
            );
        } else {
            // Non-x86 targets currently dispatch Log to the exact scalar
            // implementation, so zero error is expected rather than evidence
            // that the sweep accepted no samples.
            assert_eq!(worst, 0.0);
        }
    }

    /// ARM currently takes `log_scalar`, but keep the shared sweep suitable
    /// for a four-lane NEON implementation and verify that independently on
    /// hosts where the ARM dispatch cannot be executed.
    #[test]
    fn log_sweep_generates_full_arm_vector_batches() {
        const ARM_F32_LANES: usize = 4;
        let x = log_sweep_inputs();
        let full_batches = x.as_chunks::<ARM_F32_LANES>().0;
        let covered = full_batches.len() * ARM_F32_LANES;

        assert!(covered > 0, "ARM sweep did not generate a full SIMD batch");
        assert!(
            x[..covered].iter().all(|v| v.is_finite() && *v > 0.0),
            "ARM sweep generated values outside log's scalar/SIMD domain"
        );
        assert!(
            x[..covered].iter().any(|v| *v < 1.0) && x[..covered].iter().any(|v| *v > 1.0),
            "ARM sweep did not cover both signs of the log result"
        );
        for batch in x[..covered].as_chunks::<ARM_F32_LANES>().0 {
            for &value in batch {
                assert!(
                    value.ln().is_finite(),
                    "ARM sweep produced an unusable sample"
                );
            }
        }
    }

    /// The four activations that moved off the generic scalar path together.
    ///
    /// Each one is checked at every special value *and* through the scalar
    /// branch, because a slice shorter than `SIMD_MIN_LEN` (or any host
    /// without AVX2) reaches a different function than the one the vector
    /// tests exercise, and the two must not be distinguishable.
    #[test]
    fn leaky_relu_special_values() {
        let mut x = special_inputs();
        x.extend_from_slice(&[1.0, -1.0, 0.25]);
        let mut o = vec![0.0f32; x.len()];
        leaky_relu_f32_slice(&x, &mut o, 0.125);
        assert_eq!(o[PAD], f32::NEG_INFINITY, "leaky(-Inf)");
        assert_eq!(o[PAD + 1].to_bits(), 0x8000_0000, "leaky(-0) stays -0");
        assert_eq!(o[PAD + 2].to_bits(), 0, "leaky(+0)");
        assert_eq!(o[PAD + 3], f32::INFINITY, "leaky(+Inf)");
        assert!(o[PAD + 4].is_nan(), "leaky(NaN)");
        assert_eq!(o[PAD + 5], -f32::MAX * 0.125, "leaky(-MAX)");
        assert_eq!(o[PAD + 6], f32::MAX, "leaky(MAX)");
        assert_eq!(o[x.len() - 1], 0.25, "leaky(0.25)");
        assert_eq!(o[x.len() - 2], -0.125, "leaky(-1)");
    }

    #[test]
    fn hard_sigmoid_special_values() {
        let mut x = special_inputs();
        x.extend_from_slice(&[1.0, -1.0, 0.25]);
        let mut o = vec![0.0f32; x.len()];
        hard_sigmoid_f32_slice(&x, &mut o, 0.2, 0.5);
        assert_eq!(o[PAD], 0.0, "hard_sigmoid(-Inf) clamps to 0");
        assert_eq!(o[PAD + 1], 0.5, "hard_sigmoid(-0) = beta");
        assert_eq!(o[PAD + 2], 0.5, "hard_sigmoid(+0) = beta");
        assert_eq!(o[PAD + 3], 1.0, "hard_sigmoid(+Inf) clamps to 1");
        // `minps`/`maxps` return their *second* operand when either is
        // unordered, so a NaN here means the constants are on the correct side
        // of both clamps. Written the other way round this is 0.
        assert!(o[PAD + 4].is_nan(), "hard_sigmoid(NaN) stays NaN");
        assert_eq!(o[PAD + 5], 0.0, "hard_sigmoid(-MAX)");
        assert_eq!(o[PAD + 6], 1.0, "hard_sigmoid(MAX)");
        for (&xi, &got) in x[x.len() - 3..].iter().zip(&o[x.len() - 3..]) {
            let want = hard_sigmoid_scalar(xi, 0.2, 0.5);
            assert!((got - want).abs() <= 1e-7, "hard_sigmoid({xi}) = {got}");
        }

        // Cancellation case where FMA vs separate mul+add flips 0.0 to 1.0:
        // scalar and vector paths must agree on both sides of SIMD_MIN_LEN.
        let alpha = 100_000_024.0f32;
        let beta = -150_000_032.0f32;
        let short = [1.5f32; 4];
        let long = [1.5f32; SIMD_MIN_LEN + 5];
        let mut out_short = [0.0f32; 4];
        let mut out_long = [0.0f32; SIMD_MIN_LEN + 5];
        hard_sigmoid_f32_slice(&short, &mut out_short, alpha, beta);
        hard_sigmoid_f32_slice(&long, &mut out_long, alpha, beta);
        let want = hard_sigmoid_scalar(1.5, alpha, beta);
        assert_eq!(out_short[0].to_bits(), want.to_bits());
        assert!(out_long.iter().all(|&v| v.to_bits() == want.to_bits()));
    }

    #[test]
    fn thresholded_relu_special_values() {
        let mut x = special_inputs();
        x.extend_from_slice(&[1.0, -1.0, 0.25]);
        let mut o = vec![0.0f32; x.len()];
        thresholded_relu_f32_slice(&x, &mut o, 0.5);
        assert_eq!(o[PAD], 0.0, "thresholded(-Inf)");
        assert_eq!(o[PAD + 1], 0.0, "thresholded(-0)");
        assert_eq!(o[PAD + 2], 0.0, "thresholded(+0)");
        assert_eq!(o[PAD + 3], f32::INFINITY, "thresholded(+Inf)");
        // The output is decided by an ordered compare, which NaN loses: 0 is
        // the right answer here, not a lost NaN.
        assert_eq!(o[PAD + 4], 0.0, "thresholded(NaN) is 0, by the compare");
        assert_eq!(o[PAD + 5], 0.0, "thresholded(-MAX)");
        assert_eq!(o[PAD + 6], f32::MAX, "thresholded(MAX)");
        assert_eq!(o[x.len() - 3], 1.0, "thresholded(1) > alpha passes");
        assert_eq!(o[x.len() - 1], 0.0, "thresholded(0.25) < alpha clears");
    }

    #[test]
    fn selu_special_values() {
        const A: f32 = 1.673_263_2;
        const G: f32 = 1.050_701;
        let mut x = special_inputs();
        x.extend_from_slice(&[1.0, -1.0, 0.25]);
        let mut o = vec![0.0f32; x.len()];
        selu_f32_slice(&x, &mut o, A, G);
        assert_eq!(o[PAD], -G * A, "selu(-Inf) saturates at -gamma*alpha");
        // Both zeros take the exponential branch, where `exp(x) - 1` erases the
        // sign -- and ORT's kernel does the same. Pinned in both directions so
        // a future rewrite cannot quietly reintroduce `exp_m1`'s `-0`.
        assert_eq!(o[PAD + 1].to_bits(), 0, "selu(-0) is +0, as in ORT");
        assert_eq!(o[PAD + 2].to_bits(), 0, "selu(+0)");
        assert_eq!(
            selu_scalar(-0.0, A, G).to_bits(),
            0,
            "scalar selu(-0) is +0"
        );
        assert_eq!(o[PAD + 3], f32::INFINITY, "selu(+Inf)");
        assert!(o[PAD + 4].is_nan(), "selu(NaN)");
        assert_eq!(o[PAD + 5], -G * A, "selu(-MAX) saturates");
        assert_eq!(o[PAD + 6], f32::MAX * G, "selu(MAX)");
        // `+Inf` and `MAX` cannot tell the two branches apart -- `alpha > 1`, so
        // the exponential branch overflows to `+Inf` there too. `1e30` can:
        // the identity branch is finite, the exponential branch is not.
        assert_eq!(o[PAD + 7], -G * A, "selu(-1e30) saturates");
        assert_eq!(o[PAD + 8], 1e30 * G, "selu(1e30) takes the identity branch");
        for (&xi, &got) in x[x.len() - 3..].iter().zip(&o[x.len() - 3..]) {
            let want = selu_scalar(xi, A, G);
            let e = (f64::from(got) - f64::from(want)).abs() / f64::from(want).abs().max(1.0);
            assert!(e <= 4e-7, "selu({xi}) = {got}, want {want}");
        }
    }

    /// Scalar branch versus vector branch, bit for bit, for all four.
    #[test]
    fn scalar_paths_agree_with_the_vector_paths() {
        let specials = [
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -0.0,
            0.0,
            -1.0,
            1.0,
            -90.0,
            0.25,
        ];
        assert!(
            specials.len() < SIMD_MIN_LEN,
            "the short slice must be short enough to take the scalar path"
        );
        let mut long_in = vec![0.0f32; PAD];
        long_in.extend_from_slice(&specials);

        let compare = |name: &str, run: &dyn Fn(&[f32], &mut [f32])| {
            let mut short_out = vec![0.0f32; specials.len()];
            run(&specials, &mut short_out);
            let mut long_out = vec![0.0f32; long_in.len()];
            run(&long_in, &mut long_out);
            for (i, &x) in specials.iter().enumerate() {
                let scalar = short_out[i];
                let vector = long_out[PAD + i];
                assert_eq!(
                    scalar.is_nan(),
                    vector.is_nan(),
                    "{name}({x}): scalar {scalar}, vector {vector}"
                );
                if !scalar.is_nan() {
                    assert_eq!(
                        scalar.to_bits(),
                        vector.to_bits(),
                        "{name}({x}): scalar {scalar}, vector {vector}"
                    );
                }
            }
        };

        for alpha in [0.01f32, 0.125, 1.0, 2.5] {
            compare("leaky_relu", &|i, o| leaky_relu_f32_slice(i, o, alpha));
            compare("thresholded_relu", &|i, o| {
                thresholded_relu_f32_slice(i, o, alpha)
            });
            compare("selu", &|i, o| selu_f32_slice(i, o, alpha, 1.050_701));
            for beta in [0.0f32, 0.5, 1.0] {
                compare("hard_sigmoid", &|i, o| {
                    hard_sigmoid_f32_slice(i, o, alpha, beta)
                });
            }
        }
    }

    #[test]
    fn dense_sweeps_match_the_scalars() {
        let x = grid(-90.0, 90.0, 20_003, &[]);
        let mut o = vec![0.0f32; x.len()];

        for alpha in [0.01f32, 0.125, 1.0, 2.5] {
            leaky_relu_f32_slice(&x, &mut o, alpha);
            for (&xi, &got) in x.iter().zip(&o) {
                assert_eq!(
                    got.to_bits(),
                    leaky_relu_scalar(xi, alpha).to_bits(),
                    "leaky_relu({xi}, {alpha}) is exact, so it must be bit-identical"
                );
            }

            thresholded_relu_f32_slice(&x, &mut o, alpha);
            for (&xi, &got) in x.iter().zip(&o) {
                assert_eq!(
                    got.to_bits(),
                    thresholded_relu_scalar(xi, alpha).to_bits(),
                    "thresholded_relu({xi}, {alpha}) is exact"
                );
            }

            hard_sigmoid_f32_slice(&x, &mut o, alpha, 0.5);
            for (&xi, &got) in x.iter().zip(&o) {
                let want = hard_sigmoid_scalar(xi, alpha, 0.5);
                // FMA in the vector path against a rounded multiply-then-add in
                // the scalar one: equal to within one rounding of the product,
                // not bit-identical.
                assert!(
                    (f64::from(got) - f64::from(want)).abs() <= 1e-7,
                    "hard_sigmoid({xi}, {alpha}) = {got}, want {want}"
                );
            }

            selu_f32_slice(&x, &mut o, alpha, 1.050_701);
            for (&xi, &got) in x.iter().zip(&o) {
                let want = selu_scalar(xi, alpha, 1.050_701);
                let e = (f64::from(got) - f64::from(want)).abs() / f64::from(want).abs().max(1.0);
                assert!(
                    e <= 4e-7 * f64::from(alpha).max(1.0),
                    "selu({xi}, {alpha}) = {got}, want {want}"
                );
            }
        }
    }

    #[test]
    fn elu_special_values() {
        let mut x = special_inputs();
        x.extend_from_slice(&[1.0, -1.0, 0.25]);
        let mut o = vec![0.0f32; x.len()];
        elu_f32_slice(&x, &mut o, 1.0);
        // exp(-Inf) - 1 = -1, so Elu saturates at -alpha rather than diverging.
        assert_eq!(o[PAD], -1.0, "elu(-Inf)");
        // `x < 0` is false at -0, so -0 is passed through with its sign intact.
        // This is where Elu and Celu part company: Celu's formula ends in an
        // addition that destroys the sign, Elu's is a select that keeps it.
        assert_eq!(o[PAD + 1].to_bits(), 0x8000_0000, "elu(-0) stays -0");
        assert_eq!(
            elu_scalar(-0.0, 1.0).to_bits(),
            0x8000_0000,
            "scalar elu(-0)"
        );
        assert_eq!(o[PAD + 2].to_bits(), 0, "elu(+0)");
        assert_eq!(o[PAD + 3], f32::INFINITY, "elu(+Inf)");
        // NaN answers false to an ordered `<`, so it takes the identity lane.
        assert!(o[PAD + 4].is_nan(), "elu(NaN)");
        assert_eq!(o[PAD + 5], -1.0, "elu(-MAX) saturates to -alpha");
        assert_eq!(o[PAD + 6], f32::MAX, "elu(MAX)");
        assert_eq!(o[PAD + 7], -1.0, "elu(-1e30)");
        assert_eq!(o[PAD + 8], 1e30, "elu(1e30)");
        for (&xi, &got) in x[x.len() - 3..].iter().zip(&o[x.len() - 3..]) {
            let want = elu_scalar(xi, 1.0);
            assert!(
                (f64::from(got) - f64::from(want)).abs() <= 4e-7,
                "elu({xi}) = {got}, want {want}"
            );
        }
    }

    /// The scalar fallback must answer exactly what the vector path answers.
    ///
    /// Reachable from outside by any tensor shorter than `SIMD_MIN_LEN` and by
    /// every non-AVX2 host, so a divergence here would make the result depend
    /// on the tensor's length and on which machine ran it.
    #[test]
    fn elu_scalar_path_agrees_with_the_vector_path() {
        let specials = [
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -0.0,
            0.0,
            -1.0,
            1.0,
            -90.0,
            0.25,
        ];
        assert!(
            specials.len() < SIMD_MIN_LEN,
            "the short slice must be short enough to take the scalar path"
        );
        for alpha in [0.25f32, 1.0, 2.0, 7.5] {
            let mut short_out = vec![0.0f32; specials.len()];
            elu_f32_slice(&specials, &mut short_out, alpha);

            let mut long = vec![0.0f32; PAD];
            long.extend_from_slice(&specials);
            let mut long_out = vec![0.0f32; long.len()];
            elu_f32_slice(&long, &mut long_out, alpha);

            for (i, &x) in specials.iter().enumerate() {
                let scalar = short_out[i];
                let vector = long_out[PAD + i];
                assert_eq!(
                    scalar.is_nan(),
                    vector.is_nan(),
                    "elu({x}, alpha={alpha}): scalar {scalar}, vector {vector}"
                );
                if !scalar.is_nan() {
                    assert_eq!(
                        scalar.to_bits(),
                        vector.to_bits(),
                        "elu({x}, alpha={alpha}): scalar {scalar}, vector {vector}"
                    );
                }
            }
        }
    }

    #[test]
    fn elu_matches_scalar_across_alphas() {
        let x = grid(-90.0, 90.0, 20_003, &[]);
        let mut o = vec![0.0f32; x.len()];
        for alpha in [0.25f32, 0.5, 1.0, 2.0, 7.5] {
            elu_f32_slice(&x, &mut o, alpha);
            for (&xi, &got) in x.iter().zip(&o) {
                let want = elu_scalar(xi, alpha);
                let e = (f64::from(got) - f64::from(want)).abs() / f64::from(want).abs().max(1.0);
                // As in Celu, alpha multiplies exp's rounding error directly.
                let bound = 4e-7 * f64::from(alpha).max(1.0);
                assert!(e <= bound, "elu({xi}, alpha={alpha}) = {got}, want {want}");
            }
        }
    }

    #[test]
    fn celu_special_values() {
        let mut x = special_inputs();
        x.extend_from_slice(&[1.0, -1.0, 0.25]);
        let mut o = vec![0.0f32; x.len()];
        celu_f32_slice(&x, &mut o, 1.0);
        // Celu(-Inf) = 0 + min(0, 1*(exp(-Inf)-1)) = -1.
        assert_eq!(o[PAD], -1.0, "celu(-Inf)");
        // Celu(x) = max(0, x) + min(0, alpha * (exp(x / alpha) - 1)). At x = -0
        // both terms are zero, and IEEE-754 round-to-nearest addition of two
        // zeros yields -0 only when *both* are -0. Here the right-hand term is
        // exp(-0) - 1 = +0, so the sign is destroyed by the formula itself --
        // for the scalar reference and for ORT exactly as for us. Pin both.
        assert_eq!(o[PAD + 1].to_bits(), 0, "celu(-0) is +0");
        assert_eq!(celu_scalar(-0.0, 1.0).to_bits(), 0, "scalar celu(-0) is +0");
        assert_eq!(o[PAD + 2], 0.0, "celu(+0)");
        assert_eq!(o[PAD + 3], f32::INFINITY, "celu(+Inf)");
        assert!(o[PAD + 4].is_nan(), "celu(NaN)");
        assert_eq!(o[PAD + 5], -1.0, "celu(-MAX) saturates to -alpha");
        assert_eq!(o[PAD + 6], f32::MAX, "celu(MAX)");
        for (&xi, &got) in x[x.len() - 3..].iter().zip(&o[x.len() - 3..]) {
            let want = celu_scalar(xi, 1.0);
            assert!(
                (f64::from(got) - f64::from(want)).abs() <= 4e-7,
                "celu({xi}) = {got}, want {want}"
            );
        }
    }

    /// The scalar fallback must answer exactly what the vector path answers.
    ///
    /// `special_inputs()` pads to `SIMD_MIN_LEN`, so every other special-value
    /// test in this file takes the vector path -- which is how `celu_scalar`
    /// silently turning NaN into `0.0` survived being written. A slice shorter
    /// than `SIMD_MIN_LEN` is the only way to reach the scalar branch from
    /// outside, and it is reached in production by small tensors and by any
    /// host without AVX2. Which one runs must not be observable.
    #[test]
    fn celu_scalar_path_agrees_with_the_vector_path() {
        let specials = [
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -0.0,
            0.0,
            -1.0,
            1.0,
            -30.0,
            0.25,
        ];
        assert!(
            specials.len() < SIMD_MIN_LEN,
            "the short slice must be short enough to take the scalar path"
        );
        for alpha in [0.25f32, 1.0, 2.0, 7.5] {
            let mut short_out = vec![0.0f32; specials.len()];
            celu_f32_slice(&specials, &mut short_out, alpha);

            let mut long = vec![0.0f32; PAD];
            long.extend_from_slice(&specials);
            let mut long_out = vec![0.0f32; long.len()];
            celu_f32_slice(&long, &mut long_out, alpha);

            for (i, &x) in specials.iter().enumerate() {
                let scalar = short_out[i];
                let vector = long_out[PAD + i];
                assert_eq!(
                    scalar.is_nan(),
                    vector.is_nan(),
                    "celu({x}, alpha={alpha}): scalar {scalar}, vector {vector}"
                );
                if !scalar.is_nan() {
                    assert_eq!(
                        scalar.to_bits(),
                        vector.to_bits(),
                        "celu({x}, alpha={alpha}): scalar {scalar}, vector {vector}"
                    );
                }
            }
        }
    }

    #[test]
    fn celu_matches_scalar_across_alphas() {
        let x = grid(-30.0, 30.0, 20_003, &[]);
        let mut o = vec![0.0f32; x.len()];
        for alpha in [0.25f32, 0.5, 1.0, 2.0, 7.5] {
            celu_f32_slice(&x, &mut o, alpha);
            for (&xi, &got) in x.iter().zip(&o) {
                let want = celu_scalar(xi, alpha);
                let e = (f64::from(got) - f64::from(want)).abs() / f64::from(want).abs().max(1.0);
                // The negative half is alpha * (exp(u) - 1), so alpha directly
                // multiplies the rounding error of exp: at alpha = 7.5 a
                // half-ulp slip in exp shows up as ~7.5 half-ulps here. The
                // bound therefore has to scale with alpha rather than pretend
                // the amplification is not real.
                let bound = 4e-7 * f64::from(alpha).max(1.0);
                assert!(
                    e <= bound,
                    "celu({xi}, alpha={alpha}) = {got}, want {want}, err {e:e}"
                );
            }
        }
    }

    #[test]
    fn mish_special_values() {
        let mut x = special_inputs();
        x.extend_from_slice(&[1.0, -1.0, 0.0]);
        let mut o = vec![0.0f32; x.len()];
        mish_f32_slice(&x, &mut o);
        // softplus(-Inf) = 0, tanh(0) = 0, so x*0 with x = -Inf is NaN --
        // which is what the scalar reference produces too.
        assert_eq!(
            o[PAD].is_nan(),
            mish_scalar(f32::NEG_INFINITY).is_nan(),
            "mish(-Inf) must agree with the scalar reference"
        );
        assert_eq!(o[PAD + 1].to_bits(), (-0.0f32).to_bits(), "mish(-0) is -0");
        assert_eq!(o[PAD + 2], 0.0, "mish(+0)");
        assert_eq!(o[PAD + 3], f32::INFINITY, "mish(+Inf)");
        assert!(o[PAD + 4].is_nan(), "mish(NaN)");
        assert_eq!(o[PAD + 6], f32::MAX, "mish(MAX) = MAX");
    }

    #[test]
    fn mish_dense_sweep_matches_scalar() {
        let x = grid(-30.0, 30.0, 200_003, &[]);
        let mut o = vec![0.0f32; x.len()];
        mish_f32_slice(&x, &mut o);
        for (&xi, &got) in x.iter().zip(&o) {
            let want = mish_scalar(xi);
            let e = (f64::from(got) - f64::from(want)).abs() / f64::from(xi).abs().max(1.0);
            assert!(e <= 6e-7, "mish({xi}) = {got}, want {want}, err {e:e}");
        }
    }

    #[test]
    fn sqrt_special_values() {
        let mut x = special_inputs();
        // `special_inputs` is signed-symmetric, which is what matters for
        // `sqrt`: every negative input must produce NaN.
        x.push(1.0);
        x.push(4.0);
        let mut o = vec![0.0f32; x.len()];
        sqrt_f32_slice(&x, &mut o);
        assert!(o[PAD].is_nan(), "sqrt(-Inf) is NaN");
        assert_eq!(
            o[PAD + 1].to_bits(),
            (-0.0f32).to_bits(),
            "sqrt(-0) is -0, not NaN"
        );
        assert_eq!(o[PAD + 2].to_bits(), 0.0f32.to_bits(), "sqrt(+0) is +0");
        assert_eq!(o[PAD + 3], f32::INFINITY, "sqrt(+Inf)");
        assert!(o[PAD + 4].is_nan(), "sqrt(NaN)");
        assert!(o[PAD + 5].is_nan(), "sqrt(-MAX) is NaN");
        assert_eq!(o[PAD + 6], f32::MAX.sqrt());
        assert!(o[PAD + 7].is_nan(), "sqrt(-1e30) is NaN");
        assert_eq!(o[PAD + 8], 1e30f32.sqrt());
        assert_eq!(o[x.len() - 2], 1.0);
        assert_eq!(o[x.len() - 1], 2.0);
    }

    /// A NaN input must come back as a NaN with its payload and sign intact —
    /// the same contract the transcendental kernels above hold.
    #[test]
    fn sqrt_preserves_nan_payload() {
        let mut x = vec![1.0f32; PAD];
        x.push(f32::from_bits(0x7FC0_1234));
        x.push(f32::from_bits(0xFFC0_1234));
        let mut o = vec![0.0f32; x.len()];
        sqrt_f32_slice(&x, &mut o);
        assert_eq!(o[PAD].to_bits(), 0x7FC0_1234);
        assert_eq!(o[PAD + 1].to_bits(), 0xFFC0_1234);
    }

    /// `y = sqrt(y)` is a legal graph, and ORT hands us the same buffer for
    /// both. `write_mapped`'s disjointness check has to reject the direct-write
    /// arm there, exactly as it does for `Tanh` — this pins that it does for the
    /// new `Sqrt` caller too, and that the narrowing (non-f32 output) arm agrees.
    #[test]
    fn sqrt_write_mapped_agrees_between_direct_and_aliased_outputs() {
        let n = 257; // not a multiple of 8, so the masked tail runs too
        let src: Vec<f32> = (0..n).map(|i| i as f32 * 0.37).collect();

        let mut expected = vec![0.0f32; n];
        sqrt_f32_slice(&src, &mut expected);

        let mut disjoint = Owned::f32(&[n], &vec![0.0f32; n]);
        write_mapped!("Sqrt", &mut disjoint.view_mut(), &src, sqrt_f32_slice).unwrap();
        assert_eq!(disjoint.to_f32(), expected);

        let mut aliased = src.clone();
        {
            let pointer = aliased.as_mut_ptr();
            // SAFETY: `pointer` addresses all `n` initialized elements. The
            // macro finishes reading this slice before publishing the result.
            let borrowed = unsafe { std::slice::from_raw_parts(pointer, n) };
            let shape = [n];
            let strides = [1];
            let mut view = TensorMut::new(
                onnx_runtime_ep_api::DevicePtrMut(pointer.cast()),
                onnx_runtime_ir::DataType::Float32,
                &shape,
                &strides,
                onnx_runtime_ir::DeviceId::cpu(),
            );
            write_mapped!("Sqrt", &mut view, borrowed, sqrt_f32_slice).unwrap();
        }
        assert_eq!(aliased, expected);

        let mut narrowed = Owned::f16(&[n], &vec![0.0f32; n]);
        write_mapped!("Sqrt", &mut narrowed.view_mut(), &src, sqrt_f32_slice).unwrap();
        let got = narrowed.to_u16_bits();
        for (g, e) in got.iter().zip(&expected) {
            assert_eq!(*g, half::f16::from_f32(*e).to_bits());
        }
    }

    #[test]
    fn tanh_special_values() {
        let x = special_inputs();
        let mut o = vec![0.0f32; x.len()];
        tanh_f32_slice(&x, &mut o);
        assert_eq!(o[PAD], -1.0, "tanh(-Inf)");
        assert_eq!(
            o[PAD + 1].to_bits(),
            (-0.0f32).to_bits(),
            "tanh(-0) keeps sign"
        );
        assert_eq!(
            o[PAD + 2].to_bits(),
            0.0f32.to_bits(),
            "tanh(+0) keeps sign"
        );
        assert_eq!(o[PAD + 3], 1.0, "tanh(+Inf)");
        assert!(o[PAD + 4].is_nan(), "tanh(NaN)");
        assert_eq!(o[PAD + 5], -1.0);
        assert_eq!(o[PAD + 6], 1.0);
        assert_eq!(o[PAD + 7], -1.0);
        assert_eq!(o[PAD + 8], 1.0);
    }

    #[test]
    fn sigmoid_special_values() {
        let x = special_inputs();
        let mut o = vec![0.0f32; x.len()];
        sigmoid_f32_slice(&x, &mut o);
        assert_eq!(o[PAD].to_bits(), 0.0f32.to_bits(), "sigmoid(-Inf) = +0");
        assert_eq!(o[PAD + 1], 0.5, "sigmoid(-0)");
        assert_eq!(o[PAD + 2], 0.5, "sigmoid(+0)");
        assert_eq!(o[PAD + 3], 1.0, "sigmoid(+Inf)");
        assert!(o[PAD + 4].is_nan(), "sigmoid(NaN)");
        assert_eq!(o[PAD + 5], 0.0);
        assert_eq!(o[PAD + 6], 1.0);
        assert_eq!(o[PAD + 7], 0.0);
        assert_eq!(o[PAD + 8], 1.0);
    }

    #[test]
    fn gelu_special_values() {
        let x = special_inputs();
        let mut o = vec![0.0f32; x.len()];

        tanh_gelu_f32_slice(&x, &mut o);
        assert_eq!(o[PAD], 0.0, "tanh_gelu(-Inf) is pinned to the limit 0");
        assert_eq!(o[PAD + 1].to_bits(), (-0.0f32).to_bits(), "tanh_gelu(-0)");
        assert_eq!(o[PAD + 2].to_bits(), 0.0f32.to_bits(), "tanh_gelu(+0)");
        assert_eq!(o[PAD + 3], f32::INFINITY, "tanh_gelu(+Inf)");
        assert!(o[PAD + 4].is_nan(), "tanh_gelu(NaN)");
        assert_eq!(o[PAD + 5], 0.0, "tanh_gelu(-MAX)");
        assert_eq!(o[PAD + 6], f32::MAX, "tanh_gelu(MAX)");
        assert_eq!(o[PAD + 7], 0.0);
        assert_eq!(o[PAD + 8], 1e30);

        quick_gelu_f32_slice(&x, &mut o, 1.702);
        assert_eq!(o[PAD], 0.0, "quick_gelu(-Inf)");
        assert_eq!(o[PAD + 1].to_bits(), (-0.0f32).to_bits(), "quick_gelu(-0)");
        assert_eq!(o[PAD + 2].to_bits(), 0.0f32.to_bits(), "quick_gelu(+0)");
        assert_eq!(o[PAD + 3], f32::INFINITY, "quick_gelu(+Inf)");
        assert!(o[PAD + 4].is_nan(), "quick_gelu(NaN)");
        assert_eq!(o[PAD + 5], 0.0, "quick_gelu(-MAX)");
        assert_eq!(o[PAD + 6], f32::MAX);
        assert_eq!(o[PAD + 7], 0.0);
        assert_eq!(o[PAD + 8], 1e30);
    }

    #[test]
    fn erf_special_values() {
        let x = special_inputs();
        let mut o = vec![0.0f32; x.len()];
        erf_f32_slice(&x, &mut o);
        assert_eq!(o[PAD], -1.0, "erf(-Inf)");
        assert_eq!(
            o[PAD + 1].to_bits(),
            (-0.0f32).to_bits(),
            "erf(-0) keeps sign"
        );
        assert_eq!(o[PAD + 2].to_bits(), 0.0f32.to_bits(), "erf(+0) keeps sign");
        assert_eq!(o[PAD + 3], 1.0, "erf(+Inf)");
        assert!(o[PAD + 4].is_nan(), "erf(NaN)");
        assert_eq!(o[PAD + 5], -1.0, "erf(-MAX)");
        assert_eq!(o[PAD + 6], 1.0, "erf(MAX)");
        assert_eq!(o[PAD + 7], -1.0);
        assert_eq!(o[PAD + 8], 1.0);
    }

    #[test]
    fn erf_gelu_special_values() {
        let x = special_inputs();
        let mut o = vec![0.0f32; x.len()];
        erf_gelu_f32_slice(&x, &mut o);
        assert_eq!(o[PAD], 0.0, "erf_gelu(-Inf) is pinned to the limit 0");
        assert_eq!(o[PAD + 1].to_bits(), (-0.0f32).to_bits(), "erf_gelu(-0)");
        assert_eq!(o[PAD + 2].to_bits(), 0.0f32.to_bits(), "erf_gelu(+0)");
        assert_eq!(o[PAD + 3], f32::INFINITY, "erf_gelu(+Inf)");
        assert!(o[PAD + 4].is_nan(), "erf_gelu(NaN)");
        assert_eq!(o[PAD + 5], 0.0, "erf_gelu(-MAX)");
        assert_eq!(o[PAD + 6], f32::MAX, "erf_gelu(MAX)");
        assert_eq!(o[PAD + 7], 0.0);
        assert_eq!(o[PAD + 8], 1e30);
    }

    /// `erf` is odd. The sign is applied by an `or` at the very end of the
    /// kernel rather than being carried through the polynomial, so exact
    /// antisymmetry is a property worth pinning: any lane where it fails means
    /// the sign mask leaked into the arithmetic.
    #[test]
    fn erf_is_exactly_odd() {
        let pos: Vec<f32> = (0..4096)
            .map(|i| 1e-4 + 6.0 * (i as f32) / 4095.0)
            .collect();
        let neg: Vec<f32> = pos.iter().map(|v| -v).collect();
        let mut po = vec![0.0f32; pos.len()];
        let mut no = vec![0.0f32; neg.len()];
        erf_f32_slice(&pos, &mut po);
        erf_f32_slice(&neg, &mut no);
        for ((p, n), x) in po.iter().zip(&no).zip(&pos) {
            assert_eq!(*n, -*p, "erf({x}) and erf(-{x}) are not antisymmetric");
        }
    }

    /// A `NaN` anywhere in a vector must not perturb its neighbours: the
    /// polynomial is branch-free, but `blendv` masks and `min`/`max` operand
    /// order both have to be right for this to hold.
    #[test]
    fn nan_does_not_contaminate_neighbouring_lanes() {
        let mut x: Vec<f32> = (0..SIMD_MIN_LEN + 8)
            .map(|i| (i as f32 - 16.0) * 0.5)
            .collect();
        let clean = x.clone();
        for poison in [3usize, 8, SIMD_MIN_LEN, SIMD_MIN_LEN + 5] {
            x.copy_from_slice(&clean);
            x[poison] = f32::NAN;
            let mut a = vec![0.0f32; x.len()];
            let mut b = vec![0.0f32; x.len()];
            tanh_f32_slice(&x, &mut a);
            tanh_f32_slice(&clean, &mut b);
            for i in 0..x.len() {
                if i == poison {
                    assert!(a[i].is_nan(), "poison lane {i} lost its NaN");
                } else {
                    assert_eq!(
                        a[i].to_bits(),
                        b[i].to_bits(),
                        "lane {i} perturbed by NaN at {poison}"
                    );
                }
            }
        }
    }

    // ---- lengths, tails, aliasing ------------------------------------------

    /// Every length from 0 up to four vectors past the dispatch threshold, so
    /// the masked tail is exercised at all eight residues and the short
    /// (scalar) path is compared against the same reference.
    #[test]
    fn all_lengths_match_reference() {
        let base: Vec<f32> = (0..SIMD_MIN_LEN + 40)
            .map(|i| (i as f32 - 30.0) * 0.37)
            .collect();
        for len in 0..base.len() {
            let x = &base[..len];
            let mut o = vec![0.0f32; len];

            tanh_f32_slice(x, &mut o);
            check(x, &o, tanh_ref, TANH_BOUND, &format!("tanh len={len}"));
            sigmoid_f32_slice(x, &mut o);
            check(
                x,
                &o,
                sigmoid_ref,
                SIGMOID_BOUND,
                &format!("sigmoid len={len}"),
            );
            tanh_gelu_f32_slice(x, &mut o);
            check(x, &o, tanh_gelu_ref, GELU_BOUND, &format!("gelu len={len}"));
            quick_gelu_f32_slice(x, &mut o, 1.702);
            check(
                x,
                &o,
                |v| quick_gelu_ref(v, 1.702),
                GELU_BOUND * 1.702,
                &format!("quick len={len}"),
            );
        }
    }

    /// The masked tail must not write past the requested length.
    #[test]
    fn masked_tail_does_not_overwrite_neighbours() {
        const GUARD: u32 = 0xDEAD_BEEF;
        for len in SIMD_MIN_LEN..SIMD_MIN_LEN + 16 {
            let x: Vec<f32> = (0..len).map(|i| i as f32 * 0.1 - 3.0).collect();
            let mut out = vec![f32::from_bits(GUARD); len + 16];
            tanh_f32_slice(&x, &mut out[..len]);
            for (i, &v) in out[len..].iter().enumerate() {
                assert_eq!(v.to_bits(), GUARD, "len {len} clobbered slot +{i}");
            }
        }
    }

    /// Misaligned inputs and outputs (the kernels use unaligned loads/stores).
    #[test]
    fn unaligned_slices_match_aligned() {
        let backing: Vec<f32> = (0..SIMD_MIN_LEN + 32)
            .map(|i| (i as f32 - 20.0) * 0.31)
            .collect();
        let n = SIMD_MIN_LEN + 8;
        let mut aligned = vec![0.0f32; n];
        tanh_f32_slice(&backing[..n], &mut aligned);
        for off in 1..8 {
            let mut out = vec![0.0f32; n + off];
            tanh_f32_slice(&backing[..n], &mut out[off..][..n]);
            for i in 0..n {
                assert_eq!(
                    out[off + i].to_bits(),
                    aligned[i].to_bits(),
                    "offset {off} lane {i}"
                );
            }
        }
    }

    // ---- documented deviations ---------------------------------------------

    /// Monotonicity.
    ///
    /// Both functions are non-decreasing in exact arithmetic. In the interior
    /// of their range — where the derivative is large relative to the output
    /// resolution — the vector kernels reproduce that exactly. Near the
    /// asymptotes they do not, for two reasons that are both inherited from
    /// MLAS/Eigen and are present in ORT as well:
    ///
    /// * `sigmoid` is evaluated as `p/q + 0.5`. In the far negative tail that
    ///   sum cancels, so the result is quantised to multiples of
    ///   `ulp(0.5) = 6e-8` and can step backwards by a few of those.
    /// * `tanh`'s `p/q` rounds to exactly `±1` slightly before the `±9`
    ///   saturation point, so a one-ulp backwards step can occur there.
    ///
    /// Both deviations are bounded by the documented absolute error, which is
    /// itself two orders of magnitude inside the ONNX conformance tolerance
    /// (`atol = 1e-5`). This test pins that: strict monotonicity where the
    /// output is informative, bounded regression everywhere else.
    #[test]
    fn monotonicity_within_documented_slack() {
        /// Region where the output is far enough from its asymptotes that
        /// strict monotonicity is required.
        fn informative(v: f32, lo: f32, hi: f32) -> bool {
            let span = hi - lo;
            v > lo + span * 1e-2 && v < hi - span * 1e-2
        }
        fn check_pair(name: &str, x: f32, prev: f32, cur: f32, lo: f32, hi: f32, slack: f64) {
            if informative(prev, lo, hi) {
                assert!(cur >= prev, "{name} not monotone at {x}: {cur} < {prev}");
            } else {
                assert!(
                    f64::from(cur) >= f64::from(prev) - slack,
                    "{name} regressed beyond the documented bound at {x}: {cur} < {prev}"
                );
            }
            assert!(
                (lo..=hi).contains(&cur),
                "{name}({x}) = {cur} escaped [{lo}, {hi}]"
            );
        }

        let x: Vec<f32> = (0..60_001).map(|i| -30.0 + i as f32 * 0.001).collect();
        let mut t = vec![0.0f32; x.len()];
        let mut s = vec![0.0f32; x.len()];
        tanh_f32_slice(&x, &mut t);
        sigmoid_f32_slice(&x, &mut s);
        for i in 1..x.len() {
            check_pair("tanh", x[i], t[i - 1], t[i], -1.0, 1.0, 2.0 * TANH_BOUND);
            check_pair(
                "sigmoid",
                x[i],
                s[i - 1],
                s[i],
                0.0,
                1.0,
                2.0 * SIGMOID_BOUND,
            );
        }
    }

    /// Known deviation: `tanh`'s numerator is `x * poly(x^2)`, and for
    /// subnormal `x` that product underflows, so the result is a signed zero
    /// rather than `x`. The absolute error is bounded by `f32::MIN_POSITIVE`
    /// (1.2e-38) and the sign is preserved. `sigmoid` is unaffected.
    #[test]
    fn subnormal_inputs_underflow_to_signed_zero() {
        let d = f32::from_bits(1);
        let x: Vec<f32> = std::iter::repeat_n(d, PAD)
            .chain([d, -d, f32::MIN_POSITIVE, -f32::MIN_POSITIVE])
            .collect();
        let mut o = vec![0.0f32; x.len()];

        tanh_f32_slice(&x, &mut o);
        for (i, (&got, &inp)) in o.iter().zip(&x).enumerate() {
            assert!(
                (f64::from(got) - f64::from(inp)).abs() <= f64::from(f32::MIN_POSITIVE),
                "lane {i}: tanh({inp:e}) = {got:e} exceeds the documented subnormal bound"
            );
            assert_eq!(
                got.is_sign_negative(),
                inp.is_sign_negative(),
                "lane {i}: tanh({inp:e}) lost the sign"
            );
        }

        sigmoid_f32_slice(&x, &mut o);
        assert!(o.iter().all(|&v| v == 0.5), "sigmoid near zero must be 0.5");
    }

    /// The `< SIMD_MIN_LEN` scalar path and the vector path must agree to
    /// within the sum of their documented bounds, so a caller cannot observe a
    /// discontinuity purely from tensor size.
    #[test]
    fn scalar_and_vector_paths_agree() {
        if !vector_path_available() {
            return;
        }
        let x: Vec<f32> = (0..SIMD_MIN_LEN * 4)
            .map(|i| (i as f32 - 60.0) * 0.21)
            .collect();
        let mut vector = vec![0.0f32; x.len()];
        tanh_f32_slice(&x, &mut vector);
        for (i, (&xi, &v)) in x.iter().zip(&vector).enumerate() {
            let scalar = tanh_scalar(xi);
            let e = scaled_err(v, scalar, xi);
            assert!(
                e <= TANH_BOUND,
                "lane {i}: vector {v} vs scalar {scalar}, err {e:e}"
            );
        }
        sigmoid_f32_slice(&x, &mut vector);
        for (i, (&xi, &v)) in x.iter().zip(&vector).enumerate() {
            let scalar = sigmoid_scalar(xi);
            let e = scaled_err(v, scalar, xi);
            assert!(
                e <= SIGMOID_BOUND,
                "lane {i}: vector {v} vs scalar {scalar}, err {e:e}"
            );
        }
    }

    // ── direct-write plumbing ─────────────────────────────────────────────

    use crate::kernels::testutil::Owned;

    /// `write_mapped` must produce the same bytes whether it took the
    /// direct-write arm or the owned-scratch arm. The interesting case is an
    /// in-place node (`y = map(y)`), where the widened input borrows the
    /// output's own storage: writing through would corrupt the tail of the
    /// input mid-kernel, so `output_direct_write_eligible` has to reject it and
    /// send us to the scratch buffer.
    #[test]
    fn write_mapped_agrees_between_direct_and_aliased_outputs() {
        let n = 257; // not a multiple of 8, so the masked tail runs too
        let src: Vec<f32> = (0..n).map(|i| (i as f32 - 128.0) * 0.11).collect();

        let map = |x: &[f32], y: &mut [f32]| {
            for (&x, y) in x.iter().zip(y) {
                *y = x * 1.5 + 0.25;
            }
        };
        let mut expected = vec![0.0f32; n];
        map(&src, &mut expected);

        // Disjoint output: takes the direct-write arm.
        let mut disjoint = Owned::f32(&[n], &vec![0.0f32; n]);
        write_mapped!("test map", &mut disjoint.view_mut(), &src, map).unwrap();
        assert_eq!(disjoint.to_f32(), expected);

        // Aliased output: the input slice *is* the output storage.
        let mut aliased = src.clone();
        {
            let pointer = aliased.as_mut_ptr();
            // SAFETY: `pointer` addresses all `n` initialized elements. The
            // macro finishes reading this slice before publishing the result.
            let borrowed = unsafe { std::slice::from_raw_parts(pointer, n) };
            let shape = [n];
            let strides = [1];
            let mut view = TensorMut::new(
                onnx_runtime_ep_api::DevicePtrMut(pointer.cast()),
                onnx_runtime_ir::DataType::Float32,
                &shape,
                &strides,
                onnx_runtime_ir::DeviceId::cpu(),
            );
            write_mapped!("test map", &mut view, borrowed, map).unwrap();
        }
        assert_eq!(aliased, expected);

        // A non-f32 output can never take the direct arm; it must still narrow
        // correctly.
        let mut narrowed = Owned::f16(&[n], &vec![0.0f32; n]);
        write_mapped!("test map", &mut narrowed.view_mut(), &src, map).unwrap();
        let got = narrowed.to_u16_bits();
        for (g, e) in got.iter().zip(&expected) {
            assert_eq!(*g, half::f16::from_f32(*e).to_bits());
        }
    }

    /// The fused narrow arm evaluates the kernel `NARROW_CHUNK` elements at a
    /// time. That is only sound if chunking is unobservable, so this pins the
    /// output bit-for-bit against a single-shot reference over a length that
    /// spans several chunks and ends mid-chunk — the case where an off-by-one
    /// in the chunk/`dst` pairing, a stale `scratch` tail, or a kernel that
    /// looked across lanes would all show up.
    /// An `x` at which the scalar and vector paths of `kernel` disagree *after*
    /// narrowing to f16.
    ///
    /// A slice shorter than [`SIMD_MIN_LEN`] takes the scalar path and a longer
    /// one takes the vector path; for the approximated kernels the two are not
    /// bit-identical. Most of those f32 disagreements are washed out by f16
    /// rounding, so the witness has to be checked in the same domain the test
    /// asserts in, or the test proves nothing. Finding it at test time — rather
    /// than hard-coding a constant a coefficient change could quietly retire —
    /// is what makes the chunking test below non-vacuous by construction.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn scalar_vector_divergence(kernel: fn(&[f32], &mut [f32])) -> Option<f32> {
        let mut short_in = [0.0f32; 8];
        let mut short_out = [0.0f32; 8];
        let mut long_in = vec![0.0f32; SIMD_MIN_LEN * 4];
        let mut long_out = vec![0.0f32; SIMD_MIN_LEN * 4];
        let mut probe = |v: f32| {
            short_in.fill(v);
            long_in.fill(v);
            kernel(&short_in, &mut short_out);
            kernel(&long_in, &mut long_out);
            half::f16::from_f32(short_out[0]).to_bits()
                != half::f16::from_f32(long_out[0]).to_bits()
        };
        // Sweep every f32 outward from zero across the range the activation
        // approximations actually bend in; f16 has resolution here, so a
        // disagreement can survive the narrow.
        for sign in [1.0f32, -1.0] {
            let base = (0.001f32).to_bits();
            for step in 0..200_000u32 {
                let v = sign * f32::from_bits(base + step);
                if v.abs() > 12.0 {
                    break;
                }
                if probe(v) {
                    return Some(v);
                }
            }
        }
        None
    }

    /// A trailing chunk shorter than [`SIMD_MIN_LEN`] would take the scalar
    /// path where a single whole-tensor pass runs the same elements vectorised,
    /// and the two are not bit-identical. `chunk_end` absorbs such a tail into
    /// the previous chunk; this pins that the output really is unchanged, using
    /// an input value where the two paths are *known* to disagree so the test
    /// cannot pass by luck.
    #[test]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn a_short_tail_does_not_fall_off_the_vector_path() {
        let mut witnesses = 0;
        for (name, kernel) in [
            ("Tanh", tanh_f32_slice as fn(&[f32], &mut [f32])),
            ("Erf", erf_f32_slice as fn(&[f32], &mut [f32])),
            ("Sigmoid", sigmoid_f32_slice as fn(&[f32], &mut [f32])),
        ] {
            let Some(v) = scalar_vector_divergence(kernel) else {
                continue;
            };
            witnesses += 1;
            for tail in [1usize, 8, 16, 31] {
                let n = NARROW_CHUNK + tail;
                // Only the tail carries the divergent value; the body is
                // ordinary so a failure localises to the seam.
                let mut src = vec![0.25f32; n];
                src[n - tail..].fill(v);

                let mut expected = vec![0.0f32; n];
                kernel(&src, &mut expected);

                let mut got = Owned::f16(&[n], &vec![0.0f32; n]);
                write_mapped!(name, &mut got.view_mut(), &src, kernel).unwrap();
                for (i, (g, e)) in got.to_u16_bits().iter().zip(&expected).enumerate() {
                    assert_eq!(
                        *g,
                        half::f16::from_f32(*e).to_bits(),
                        "{name} tail {tail}: fused != unfused at {i} of {n} (x={})",
                        src[i]
                    );
                }
            }
        }
        assert!(
            witnesses > 0,
            "found no scalar/vector divergence at all, so this test proves nothing"
        );
    }

    #[test]
    #[cfg(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "aarch64", not(miri))
    ))]
    fn fused_narrow_is_bit_identical_across_chunk_boundaries() {
        // A tail shorter than `SIMD_MIN_LEN` is the dangerous case: handed to
        // the kernel on its own it would take the scalar path, while a single
        // whole-tensor pass runs those same elements vectorised, and the two
        // are not bit-identical. 137 is a long tail, 16 and 8 are short ones,
        // and 8191 leaves a one-element remainder inside a full chunk.
        for tail in [137usize, 31, 16, 8, 7, 1, 8191] {
            let n = NARROW_CHUNK * 2 + tail;
            // Straddle the interesting parts of each kernel's domain: the tanh
            // saturation knees, erf's split boundary, and sigmoid's tail, where
            // the scalar and vector approximations part company.
            let src: Vec<f32> = (0..n).map(|i| (i as f32 - 8000.0) * 0.0037).collect();

            for (name, kernel) in [
                ("Tanh", tanh_f32_slice as fn(&[f32], &mut [f32])),
                ("Erf", erf_f32_slice as fn(&[f32], &mut [f32])),
                ("Sigmoid", sigmoid_f32_slice as fn(&[f32], &mut [f32])),
            ] {
                let mut expected = vec![0.0f32; n];
                kernel(&src, &mut expected);

                let mut f16_out = Owned::f16(&[n], &vec![0.0f32; n]);
                write_mapped!(name, &mut f16_out.view_mut(), &src, kernel).unwrap();
                for (i, (g, e)) in f16_out.to_u16_bits().iter().zip(&expected).enumerate() {
                    assert_eq!(
                        *g,
                        half::f16::from_f32(*e).to_bits(),
                        "{name} f16 differs at {i} of {n} (tail {tail}, x={})",
                        src[i]
                    );
                }

                let mut bf16_out = Owned::bf16(&[n], &vec![0.0f32; n]);
                write_mapped!(name, &mut bf16_out.view_mut(), &src, kernel).unwrap();
                for (i, (g, e)) in bf16_out.to_u16_bits().iter().zip(&expected).enumerate() {
                    assert_eq!(
                        *g,
                        half::bf16::from_f32(*e).to_bits(),
                        "{name} bf16 differs at {i} of {n} (tail {tail}, x={})",
                        src[i]
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "aarch64", not(miri))
    ))]
    fn fused_narrow_writes_uninitialized_f16_output_across_multiple_chunks() {
        use onnx_runtime_ep_api::{DevicePtrMut, TensorMut};
        use onnx_runtime_ir::{DataType, DeviceId};
        use std::mem::MaybeUninit;

        let n = NARROW_CHUNK + 37;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 - 4000.0) * 0.0025).collect();
        // Use an exact arithmetic closure so the uninitialized-output check is
        // deterministic even under Miri's transcendental rounding perturbation.
        let affine = |inp: &[f32], out: &mut [f32]| {
            for (d, &s) in out.iter_mut().zip(inp) {
                *d = s * 0.5 + 1.0;
            }
        };
        let mut expected = vec![0.0f32; n];
        affine(&src, &mut expected);

        let shape = [n];
        let mut raw = vec![MaybeUninit::<u16>::uninit(); n];
        let mut out = TensorMut::new(
            DevicePtrMut(raw.as_mut_ptr().cast()),
            DataType::Float16,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        write_mapped!("Affine", &mut out, &src, affine).unwrap();
        for (i, (slot, &want)) in raw.iter().zip(&expected).enumerate() {
            let got = unsafe { slot.assume_init() };
            assert_eq!(got, half::f16::from_f32(want).to_bits(), "mismatch at {i}");
        }
    }

    /// `chunk_end` is what keeps the kernel off the scalar path for a short
    /// trailing remainder. Pin the two properties the bit-identity argument
    /// rests on for every tensor size around a chunk boundary: no chunk is
    /// both short and not the whole tensor, and no boundary falls off an
    /// 8-wide lane.
    #[test]
    #[cfg(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "aarch64", not(miri))
    ))]
    fn chunk_end_never_emits_a_short_trailing_chunk() {
        let sizes = (1..80usize)
            .chain([NARROW_CHUNK - 1, NARROW_CHUNK, NARROW_CHUNK + 1])
            .chain((0..80).map(|i| NARROW_CHUNK + i))
            .chain((0..80).map(|i| NARROW_CHUNK * 3 + i));
        for n in sizes {
            let mut start = 0;
            let mut chunks = 0;
            while start < n {
                let end = chunk_end(start, n);
                assert!(end > start, "n={n} made no progress at {start}");
                let len = end - start;
                assert!(
                    len >= SIMD_MIN_LEN || (start == 0 && end == n),
                    "n={n} chunk [{start},{end}) is short but not the whole tensor"
                );
                assert!(
                    end == n || end.is_multiple_of(8),
                    "n={n} boundary {end} is not lane-aligned"
                );
                assert!(
                    len <= NARROW_CHUNK + SIMD_MIN_LEN,
                    "n={n} chunk [{start},{end}) overruns the scratch"
                );
                start = end;
                chunks += 1;
                assert!(chunks < 16, "n={n} did not terminate");
            }
        }
    }

    /// A closure that reads across lanes must never reach the chunked arm.
    /// `BiasGelu`/`FastGelu` declare their bias through `also_read`, and that
    /// declaration is the only thing keeping them on the whole-tensor path —
    /// so this asserts the row-broadcast result still matches a single-shot
    /// reference when the output is f16 and the tensor spans several chunks
    /// with a row width that never divides one.
    #[test]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn a_row_broadcast_closure_stays_off_the_chunked_arm() {
        let width = 61;
        let n = width * 300;
        assert!(n > NARROW_CHUNK && !NARROW_CHUNK.is_multiple_of(width));
        let src: Vec<f32> = (0..n).map(|i| (i as f32 - 9000.0) * 0.0021).collect();
        let bias: Vec<f32> = (0..width).map(|i| (i as f32 - 30.0) * 0.05).collect();

        let mut expected = vec![0.0f32; n];
        erf_gelu_bias_f32_slice(&src, &bias, width, &mut expected);

        let mut out = Owned::f16(&[n], &vec![0.0f32; n]);
        write_mapped_reading!(
            "BiasGelu",
            &mut out.view_mut(),
            &src,
            &[crate::dtype::slice_byte_range(&bias)],
            |x, y| erf_gelu_bias_f32_slice(x, &bias, width, y),
        )
        .unwrap();
        for (i, (g, e)) in out.to_u16_bits().iter().zip(&expected).enumerate() {
            assert_eq!(
                *g,
                half::f16::from_f32(*e).to_bits(),
                "row-broadcast output differs at {i}"
            );
        }
    }

    /// Fusing FastGelu's bias into the vector kernel must be bit-identical to
    /// materialising `x + bias` and mapping over it — that equivalence is the
    /// whole justification for the fused path.
    #[test]
    fn bias_fusion_is_bit_identical_to_folding_first() {
        for width in [1usize, 7, 8, 31, 32, 33, 64, 129] {
            let rows = 5;
            let n = rows * width;
            let x: Vec<f32> = (0..n).map(|i| (i as f32).sin() * 7.0).collect();
            let bias: Vec<f32> = (0..width).map(|i| (i as f32).cos() * 3.0).collect();

            let mut folded_in = vec![0.0f32; n];
            for (row_in, row_out) in x.chunks(width).zip(folded_in.chunks_mut(width)) {
                for ((o, &v), &b) in row_out.iter_mut().zip(row_in).zip(&bias) {
                    *o = v + b;
                }
            }
            let mut want = vec![0.0f32; n];
            tanh_gelu_f32_slice(&folded_in, &mut want);

            let mut got = vec![0.0f32; n];
            tanh_gelu_bias_f32_slice(&x, &bias, width, &mut got);

            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "width={width} i={i}: fused {g} != folded {w}"
                );
            }
        }
    }

    /// Special values must survive the fused bias add: `+inf + finite` stays
    /// `+inf`, `-inf` maps to `0`, and a NaN bias poisons the row.
    #[test]
    fn bias_fusion_handles_special_values() {
        let width = 40;
        let mut x = vec![1.0f32; width * 2];
        x[0] = f32::INFINITY;
        x[1] = f32::NEG_INFINITY;
        x[2] = f32::NAN;
        let mut bias = vec![0.5f32; width];
        bias[3] = f32::NAN;
        bias[4] = f32::INFINITY;

        let mut got = vec![0.0f32; x.len()];
        tanh_gelu_bias_f32_slice(&x, &bias, width, &mut got);

        assert_eq!(got[0], f32::INFINITY);
        assert_eq!(got[1], 0.0);
        assert!(got[2].is_nan());
        assert!(got[3].is_nan());
        assert_eq!(got[4], f32::INFINITY);
    }

    /// A bias that aliases the output must force the scratch arm. Writing the
    /// first row through would otherwise corrupt the bias that every later row
    /// still needs, so this is a data-corruption regression test.
    #[test]
    fn write_mapped_reading_rejects_an_aliasing_extra_read() {
        let width = 40;
        let n = width * 4;
        let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 8.0).collect();
        let bias: Vec<f32> = (0..width).map(|i| (i as f32) * 0.05 - 1.0).collect();

        let want: Vec<f32> = x
            .iter()
            .enumerate()
            .map(|(i, &value)| value + bias[i % width])
            .collect();

        // Place the bias inside the output buffer itself.
        let mut seeded = vec![0.0f32; n];
        seeded[..width].copy_from_slice(&bias);
        let mut out = seeded;
        {
            let pointer = out.as_mut_ptr();
            // SAFETY: `pointer` addresses all `n` initialized elements, and
            // `width <= n`. The macro finishes reading the bias before publish.
            let aliased = unsafe { std::slice::from_raw_parts(pointer, width) };
            let shape = [n];
            let strides = [1];
            let mut view = TensorMut::new(
                onnx_runtime_ep_api::DevicePtrMut(pointer.cast()),
                onnx_runtime_ir::DataType::Float32,
                &shape,
                &strides,
                onnx_runtime_ir::DeviceId::cpu(),
            );
            write_mapped_reading!(
                "FastGelu",
                &mut view,
                &x,
                &[crate::dtype::slice_byte_range(aliased)],
                |x, y| {
                    for (i, (&value, output)) in x.iter().zip(y).enumerate() {
                        *output = value + aliased[i % width];
                    }
                },
            )
            .unwrap();
        }
        assert_eq!(out, want);
    }

    #[test]
    fn write_mapped_macros_accept_uninitialized_output_buffers() {
        use std::mem::MaybeUninit;

        let width = 7usize;
        let n = width * 6;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 - 20.0) * 0.1).collect();
        let bias: Vec<f32> = (0..width).map(|i| (i as f32 - 3.0) * 0.25).collect();
        let shape = [n];
        let strides = [1i64];

        // 1. `write_mapped!` into uninitialized Float32 output.
        let mut uninit = vec![MaybeUninit::<f32>::uninit(); n];
        let mut view = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(uninit.as_mut_ptr().cast()),
            onnx_runtime_ir::DataType::Float32,
            &shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        write_mapped!("Neg", &mut view, &x, neg_f32_slice).unwrap();
        let got: Vec<f32> = uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        let want: Vec<f32> = x.iter().map(|&v| -v).collect();
        assert_eq!(got, want);

        // 2. `write_mapped_reading!` with non-empty `also_read` into uninitialized output.
        let mut uninit = vec![MaybeUninit::<f32>::uninit(); n];
        let mut view = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(uninit.as_mut_ptr().cast()),
            onnx_runtime_ir::DataType::Float32,
            &shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        write_mapped_reading!(
            "BiasAdd",
            &mut view,
            &x,
            &[crate::dtype::slice_byte_range(&bias)],
            |src, dst| {
                for (i, (&v, o)) in src.iter().zip(dst).enumerate() {
                    *o = v + bias[i % width];
                }
            },
        )
        .unwrap();
        let got: Vec<f32> = uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        let want: Vec<f32> = x
            .iter()
            .enumerate()
            .map(|(i, &v)| v + bias[i % width])
            .collect();
        assert_eq!(got, want);

        // 3. `write_mapped_rows!` into uninitialized Float32 output.
        let mut uninit = vec![MaybeUninit::<f32>::uninit(); n];
        let mut view = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(uninit.as_mut_ptr().cast()),
            onnx_runtime_ir::DataType::Float32,
            &shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        write_mapped_rows!(
            "FastGelu",
            &mut view,
            &x,
            width,
            &[crate::dtype::slice_byte_range(&bias)],
            |src, dst| tanh_gelu_bias_f32_slice(src, &bias, width, dst),
        )
        .unwrap();
        let got: Vec<f32> = uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        let mut want = vec![0.0f32; n];
        tanh_gelu_bias_f32_slice(&x, &bias, width, &mut want);
        assert_eq!(got, want);
    }

    /// A tensor whose length is not a whole number of bias rows must still have
    /// every element written, with the bias broadcast as `bias[i % width]`.
    #[test]
    fn bias_fusion_writes_a_trailing_partial_row() {
        let width = 48;
        for n in [1usize, width + 1, width * 2 + 7, width * 3 - 1] {
            let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.03 - 5.0).collect();
            let bias: Vec<f32> = (0..width).map(|i| (i as f32) * 0.02 - 0.4).collect();

            let mut want = vec![f32::NAN; n];
            for (row_in, row_out) in x.chunks(width).zip(want.chunks_mut(width)) {
                let folded: Vec<f32> = row_in.iter().zip(&bias).map(|(v, b)| v + b).collect();
                tanh_gelu_f32_slice(&folded, row_out);
            }

            let mut got = vec![f32::NAN; n];
            tanh_gelu_bias_f32_slice(&x, &bias, width, &mut got);

            for (i, g) in got.iter().enumerate() {
                assert!(!g.is_nan(), "n={n} i={i}: element never written");
            }
            // A short final row can land on the other side of the length
            // threshold from the reference, so bound rather than bit-compare.
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let scale = x[i].abs().max(1.0);
                assert!(
                    f64::from((g - w).abs()) / f64::from(scale) <= GELU_BOUND,
                    "n={n} i={i}: {g} vs {w}"
                );
            }
        }
    }

    fn ulp_distance(a: f32, b: f32) -> u32 {
        if a == b {
            return 0;
        }
        let to_ordered = |v: f32| -> i64 {
            let bits = v.to_bits();
            if (bits & 0x8000_0000) != 0 {
                -((bits & 0x7fff_ffff) as i64)
            } else {
                i64::from(bits)
            }
        };
        (to_ordered(a) - to_ordered(b)).unsigned_abs() as u32
    }

    #[test]
    fn softplus_simd_accuracy_and_specials() {
        // Miri intentionally perturbs host libm transcendentals by several ULPs.
        let max_ulps = if cfg!(miri) { 16 } else { 4 };
        let mut x: Vec<f32> = vec![
            0.0,
            -0.0,
            1e-7,
            -1e-7,
            -16.0,
            -17.0,
            -18.0,
            -50.0,
            -87.0,
            -88.0,
            -95.0,
            -103.5,
            -105.0,
            16.0,
            18.0,
            50.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7fa0_0001), // signaling NaN
        ];
        if !cfg!(miri) {
            for i in -2000..=2000 {
                x.push(i as f32 * 0.02);
            }
        } else {
            for i in -20..=20 {
                x.push(i as f32 * 0.5);
            }
        }
        // Check odd and large lengths across SIMD threshold and tail.
        for len in [1, 3, 7, 15, 31, 33, x.len()] {
            let slice = &x[..len];
            let mut got = vec![f32::NAN; len];
            softplus_f32_slice(slice, &mut got);
            for (idx, (&v, &y)) in slice.iter().zip(&got).enumerate() {
                let want = softplus_scalar(v);
                if want.is_nan() {
                    assert!(
                        y.is_nan() && (cfg!(miri) || (y.to_bits() & 0x0040_0000) != 0),
                        "len={len} idx={idx} x={v:#x}: expected quiet NaN, got {y:#x}",
                        v = v.to_bits(),
                        y = y.to_bits()
                    );
                } else if v.is_infinite() || (!cfg!(miri) && want == 0.0) {
                    assert_eq!(
                        y.to_bits(),
                        want.to_bits(),
                        "len={len} idx={idx} x={v}: got {y} ({:#x}) != {want} ({:#x})",
                        y.to_bits(),
                        want.to_bits()
                    );
                } else {
                    let ulps = ulp_distance(y, want);
                    assert!(
                        ulps <= max_ulps,
                        "len={len} idx={idx} x={v}: got {y} vs {want} ({ulps} ULPs)"
                    );
                }
            }
        }

        // Verify `mish_f32_slice` preserves the negative subnormal tail at x = -100.
        let mish_in = vec![-100.0f32; 40];
        let mut mish_out = vec![0.0f32; 40];
        mish_f32_slice(&mish_in, &mut mish_out);
        for (idx, &y) in mish_out.iter().enumerate() {
            assert!(
                y < 0.0 && y.is_finite(),
                "mish(-100.0)[{idx}] lost negative subnormal tail: got {y}"
            );
        }
    }

    #[test]
    fn sin_cos_simd_accuracy_multiples_and_specials() {
        let max_ulps = if cfg!(miri) { 16 } else { 2 };
        let mut x: Vec<f32> = vec![
            0.0,
            -0.0,
            1e-30,
            -1e-30,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            std::f32::consts::FRAC_PI_2,
            -std::f32::consts::FRAC_PI_2,
            std::f32::consts::PI,
            -std::f32::consts::PI,
            201.187_13,
            224.748_89,
            8191.5,
            -8191.5,
            8192.0,
            -8192.0,
            8192.5,
            -8192.5,
            1e6,
            -1e6,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7fa0_0001), // signaling NaN
        ];
        if !cfg!(miri) {
            // Dense sweep around multiples of pi/2 up to 8192.
            for m in (-5215..=5215).step_by(19) {
                if m == 0 {
                    continue;
                }
                let base = (m as f64 * std::f64::consts::FRAC_PI_2) as f32;
                for delta in -1i32..=1 {
                    let v = f32::from_bits(base.to_bits().wrapping_add_signed(delta));
                    if v.is_finite() {
                        x.push(v);
                    }
                }
            }
            for i in -1000..=1000 {
                x.push(i as f32 * 0.01);
            }
        } else {
            for i in -10..=10 {
                x.push(i as f32 * 0.3);
            }
        }

        for len in [1, 3, 7, 15, 31, 33, x.len()] {
            let slice = &x[..len];
            let mut got_s = vec![f32::NAN; len];
            let mut got_c = vec![f32::NAN; len];
            sin_f32_slice(slice, &mut got_s);
            cos_f32_slice(slice, &mut got_c);

            for (idx, &v) in slice.iter().enumerate() {
                let ref_s = (f64::from(v).sin()) as f32;
                let ref_c = (f64::from(v).cos()) as f32;
                let ys = got_s[idx];
                let yc = got_c[idx];
                if ref_s.is_nan() {
                    assert!(ys.is_nan(), "sin len={len} idx={idx} x={v}: got {ys}");
                } else if v == 0.0 {
                    assert_eq!(
                        ys.to_bits(),
                        v.to_bits(),
                        "sin({v}) must preserve sign of zero"
                    );
                } else {
                    let ulps = ulp_distance(ys, ref_s);
                    assert!(
                        ulps <= max_ulps,
                        "sin len={len} idx={idx} x={v}: got {ys} vs {ref_s} ({ulps} ULPs)"
                    );
                }
                if ref_c.is_nan() {
                    assert!(yc.is_nan(), "cos len={len} idx={idx} x={v}: got {yc}");
                } else {
                    let ulps = ulp_distance(yc, ref_c);
                    assert!(
                        ulps <= max_ulps,
                        "cos len={len} idx={idx} x={v}: got {yc} vs {ref_c} ({ulps} ULPs)"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod exact_tests {
    use super::*;

    /// Every value a `f32` kernel can be asked about that is interesting to a
    /// sign-bit mask, a division, or a rounding mode.
    fn adversarial() -> Vec<f32> {
        let mut v = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xffc0_1234),
            8_388_608.0,
            -8_388_608.0,
            16_777_216.0,
        ];
        let mut state = 0x1234_5678u32;
        for _ in 0..4096 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let f = f32::from_bits(state);
            if f.is_finite() {
                v.push(f);
            }
            v.push((state as i32 as f32) / 1024.0);
        }
        v
    }

    /// Bit-compare a vector kernel against its scalar reference over the
    /// adversarial set, at every length from 0 to `4 * SIMD_MIN_LEN` so the
    /// masked tail, the scalar-fallback seam and the aligned body are all hit.
    fn assert_bit_exact(
        name: &str,
        vector: impl Fn(&[f32], &mut [f32]),
        scalar: impl Fn(f32) -> f32,
    ) {
        let values = adversarial();
        for len in 0..=(4 * SIMD_MIN_LEN) {
            for start in [0usize, 1, 7, 13] {
                if start + len > values.len() {
                    continue;
                }
                let x = &values[start..start + len];
                let mut got = vec![0.0f32; len];
                vector(x, &mut got);
                for (i, (&g, &v)) in got.iter().zip(x).enumerate() {
                    let want = scalar(v);
                    assert_eq!(
                        g.to_bits(),
                        want.to_bits(),
                        "{name}: len={len} start={start} i={i} x={v:e} ({:#010x}): \
                         got {g:e} ({:#010x}), want {want:e} ({:#010x})",
                        v.to_bits(),
                        g.to_bits(),
                        want.to_bits()
                    );
                }
            }
        }
        // And once over the whole set, which is far longer than any threshold.
        let mut got = vec![0.0f32; values.len()];
        vector(&values, &mut got);
        for (i, (&g, &v)) in got.iter().zip(&values).enumerate() {
            assert_eq!(
                g.to_bits(),
                scalar(v).to_bits(),
                "{name}: full sweep i={i} x={v:e}"
            );
        }
    }

    #[test]
    fn neg_is_bit_exact() {
        assert_bit_exact("neg", neg_f32_slice, |v| -v);
    }

    #[test]
    fn abs_is_bit_exact() {
        assert_bit_exact("abs", abs_f32_slice, f32::abs);
    }

    #[test]
    fn reciprocal_is_bit_exact() {
        assert_bit_exact("reciprocal", reciprocal_f32_slice, |v| 1.0 / v);
    }

    #[test]
    fn floor_is_bit_exact() {
        assert_bit_exact("floor", floor_f32_slice, f32::floor);
    }

    #[test]
    fn ceil_is_bit_exact() {
        assert_bit_exact("ceil", ceil_f32_slice, f32::ceil);
    }

    #[test]
    fn round_is_bit_exact_and_ties_to_even() {
        assert_bit_exact(
            "round_ties_even",
            round_ties_even_f32_slice,
            f32::round_ties_even,
        );
        // The property that separates ONNX `Round` from `f32::round`: halves
        // go to the even neighbour, not away from zero. Long enough to be on
        // the vector path.
        let x: Vec<f32> = std::iter::repeat_n([-2.5f32, -1.5, -0.5, 0.5, 1.5, 2.5], 16)
            .flatten()
            .collect();
        let mut got = vec![0.0f32; x.len()];
        round_ties_even_f32_slice(&x, &mut got);
        for chunk in got.chunks(6) {
            assert_eq!(chunk, &[-2.0, -2.0, -0.0, 0.0, 2.0, 2.0]);
        }
    }

    #[test]
    fn sign_is_bit_exact_and_keeps_nan_payloads() {
        assert_bit_exact("sign", sign_f32_slice, sign_scalar);
        // Explicit: a NaN lane must come back as the *same* NaN, and both
        // zeros must come back as `+0.0`, on the vector path.
        let nan = f32::from_bits(0x7fc0_1234);
        let neg_nan = f32::from_bits(0xffc0_1234);
        let x: Vec<f32> = std::iter::repeat_n([nan, neg_nan, -0.0, 3.0, -3.0], 16)
            .flatten()
            .collect();
        let mut got = vec![0.0f32; x.len()];
        sign_f32_slice(&x, &mut got);
        for chunk in got.chunks(5) {
            // Matches ORT 1.28.0: the NaN comes back with its payload *and*
            // sign bit intact, not canonicalised.
            assert_eq!(chunk[0].to_bits(), nan.to_bits());
            assert_eq!(chunk[1].to_bits(), neg_nan.to_bits());
            assert_eq!(chunk[2].to_bits(), 0.0f32.to_bits());
            assert_eq!(chunk[3], 1.0);
            assert_eq!(chunk[4], -1.0);
        }
    }

    #[test]
    fn softsign_is_bit_exact() {
        assert_bit_exact("softsign", softsign_f32_slice, softsign_scalar);
    }

    /// The exact group must not have the `SIMD_MIN_LEN` accuracy seam the
    /// approximations do: a value's result cannot depend on how many elements
    /// share the tensor with it.
    /// Signalling NaN is the one input class where the scalar and AVX2 paths
    /// are **not** bit-identical, so it is deliberately excluded from
    /// [`adversarial`] and pinned here instead.
    ///
    /// The divergence is structural: `_mm256_round_ps`, `_mm256_div_ps` and
    /// the FMA in `softsign` are IEEE arithmetic and quiet a signalling NaN,
    /// while Rust's `f32::ceil`/`floor`/`round_ties_even` return the operand
    /// untouched. Neither is wrong -- ONNX does not specify NaN payload
    /// propagation -- and ORT is itself inconsistent across exactly the same
    /// split. Measured against ORT 1.28.0 CPU with input `0x7f801234`:
    ///
    /// | op | ORT | our scalar | our AVX2 |
    /// |----|-----|------------|----------|
    /// | `Ceil`       | quiets   | preserves | quiets    |
    /// | `Floor`      | quiets   | preserves | quiets    |
    /// | `Reciprocal` | quiets   | quiets    | quiets    |
    /// | `Softsign`   | quiets   | quiets    | quiets    |
    /// | `Round`      | preserves| preserves | quiets    |
    /// | `Sign`       | preserves| preserves | preserves |
    /// | `Neg`        | preserves| preserves | preserves |
    /// | `Abs`        | preserves| preserves | preserves |
    ///
    /// So on the vector path this EP matches ORT everywhere except `Round`,
    /// and on the scalar path it matches everywhere except `Ceil`/`Floor`.
    /// Closing the gap would need a per-element payload check that would cost
    /// the entire measured win, for an input class that does not occur in
    /// inference. This test exists so the behaviour cannot drift unnoticed.
    #[test]
    fn signalling_nan_behaviour_is_pinned() {
        const SNAN: u32 = 0x7f80_1234;
        const QUIETED: u32 = 0x7fc0_1234;
        let input = vec![f32::from_bits(SNAN); SIMD_MIN_LEN * 2];

        // Sign-bit-only kernels never touch the payload, on either path.
        for (name, kernel) in [
            ("sign", sign_f32_slice as fn(&[f32], &mut [f32])),
            ("neg", neg_f32_slice),
            ("abs", abs_f32_slice),
        ] {
            let mut out = vec![0.0; input.len()];
            kernel(&input, &mut out);
            assert_eq!(
                out[0].to_bits() & 0x7fff_ffff,
                SNAN,
                "{name} must leave a signalling NaN payload untouched",
            );
        }

        // Arithmetic kernels quiet it. Asserting this pins the behaviour that
        // `adversarial` cannot cover.
        for (name, kernel) in [
            ("ceil", ceil_f32_slice as fn(&[f32], &mut [f32])),
            ("floor", floor_f32_slice),
            ("round_ties_even", round_ties_even_f32_slice),
            ("reciprocal", reciprocal_f32_slice),
            ("softsign", softsign_f32_slice),
        ] {
            let mut out = vec![0.0; input.len()];
            kernel(&input, &mut out);
            assert!(
                out[0].is_nan(),
                "{name} of a signalling NaN must still be NaN",
            );
            if vector_path_available() {
                assert_eq!(
                    out[0].to_bits(),
                    QUIETED,
                    "{name} on the vector path is expected to quiet a signalling NaN",
                );
            }
        }
    }

    #[test]
    fn exact_kernels_have_no_length_seam() {
        let values = adversarial();
        type ExactKernel = fn(&[f32], &mut [f32]);
        let kernels: [(&str, ExactKernel); 8] = [
            ("neg", neg_f32_slice),
            ("abs", abs_f32_slice),
            ("reciprocal", reciprocal_f32_slice),
            ("floor", floor_f32_slice),
            ("ceil", ceil_f32_slice),
            ("round", round_ties_even_f32_slice),
            ("sign", sign_f32_slice),
            ("softsign", softsign_f32_slice),
        ];
        for (name, k) in kernels {
            // Below the threshold (scalar) and far above it (vector).
            let short = &values[..SIMD_MIN_LEN - 1];
            let mut got_short = vec![0.0f32; short.len()];
            k(short, &mut got_short);

            let long = &values[..SIMD_MIN_LEN * 8];
            let mut got_long = vec![0.0f32; long.len()];
            k(long, &mut got_long);

            for i in 0..short.len() {
                assert_eq!(
                    got_short[i].to_bits(),
                    got_long[i].to_bits(),
                    "{name}: element {i} (x={:e}) differs between a {}-element and a \
                     {}-element tensor — the exact group must have no length seam",
                    short[i],
                    short.len(),
                    long.len()
                );
            }
        }
    }
}

/// `Exp`'s vector path is a different approximation from `f32::exp`, so its
/// tests are error-bounded and special-value-pinned rather than bit-exact.
#[cfg(test)]
mod exp_tests {
    use super::*;

    /// Long enough to reach the vector path on every host that has one.
    const N: usize = 4096;

    fn vector_exp(values: &[f32]) -> Vec<f32> {
        assert!(
            values.len() >= SIMD_MIN_LEN,
            "input must be long enough to reach the vector path"
        );
        let mut out = vec![0.0f32; values.len()];
        exp_f32_slice(values, &mut out);
        out
    }

    /// Error against an `f64` reference over a dense sweep of the whole
    /// argument range, measured in ulp rather than relative error.
    ///
    /// Relative error is the wrong metric near the bottom of the range: below
    /// about `-87` the result is subnormal and carries only a handful of
    /// significand bits, so a *correctly rounded* answer can already be tens of
    /// percent away from the real value. Comparing representations counts what
    /// actually matters — how many representable `f32` steps separate us from
    /// the best possible answer — and stays meaningful through the subnormal
    /// range and at the overflow boundary.
    #[test]
    fn dense_sweep_stays_within_two_ulp_of_a_f64_reference() {
        let mut x = Vec::with_capacity(1 << 16);
        let (lo, hi) = (-110.0f64, 89.0f64);
        for i in 0..(1 << 16) {
            x.push((lo + (hi - lo) * (i as f64) / ((1 << 16) as f64 - 1.0)) as f32);
        }
        let got = vector_exp(&x);

        let mut worst = 0i64;
        let mut worst_at = 0.0f32;
        for (&v, &g) in x.iter().zip(&got) {
            let want = f64::from(v).exp() as f32;
            // Both are non-negative, so the bit patterns are monotonic in value
            // and their difference is exactly the number of representable steps
            // between them — including across the subnormal/normal boundary.
            let ulp = i64::from(g.to_bits()) - i64::from(want.to_bits());
            if ulp.abs() > worst {
                worst = ulp.abs();
                worst_at = v;
            }
        }
        assert!(
            worst <= 2,
            "worst error {worst} ulp at x={worst_at} (exp = {})",
            f64::from(worst_at).exp()
        );
    }

    /// The seam between the vector path and the correctly-rounded scalar
    /// fallback is allowed to move a result by a bounded amount, never more.
    #[test]
    fn vector_and_scalar_paths_agree_to_two_ulp() {
        let mut x = Vec::with_capacity(N);
        let mut state = 0x1234_5678u32;
        for _ in 0..N {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            x.push((state >> 8) as f32 / (1 << 24) as f32 * 60.0 - 30.0);
        }
        let vector = vector_exp(&x);
        for (&v, &g) in x.iter().zip(&vector) {
            let want = v.exp();
            let rel = ((f64::from(g) - f64::from(want)) / f64::from(want)).abs();
            assert!(
                rel <= 2.0 * f64::from(f32::EPSILON),
                "exp({v}): vector {g} vs scalar {want} (rel {rel:e})"
            );
        }
    }

    /// The reconstruction reads the biased exponent as an integer, so every
    /// saturating and non-finite argument has to be pinned explicitly. These
    /// answers were read off ORT 1.28.0's own CPU `Exp` kernel.
    #[test]
    fn special_values_match_ort() {
        let cases: [(f32, f32); 12] = [
            (f32::INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, 0.0),
            (100.0, f32::INFINITY),
            (89.0, f32::INFINITY),
            (88.7762626647950, f32::INFINITY),
            (88.3762626647949, 2.4061436e38),
            (-87.0, 1.6458115e-38),
            (-200.0, 0.0),
            (0.0, 1.0),
            (-0.0, 1.0),
            (1.0, std::f32::consts::E),
            (-1.0, 0.36787945),
        ];
        let mut x = vec![0.0f32; N];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = cases[i % cases.len()].0;
        }
        let got = vector_exp(&x);
        for (i, &g) in got.iter().enumerate() {
            let (arg, want) = cases[i % cases.len()];
            if want.is_infinite() || want == 0.0 || want == 1.0 {
                assert_eq!(g, want, "exp({arg}) = {g}, expected {want}");
            } else {
                let rel = ((f64::from(g) - f64::from(want)) / f64::from(want)).abs();
                assert!(
                    rel <= 2.0 * f64::from(f32::EPSILON),
                    "exp({arg}) = {g}, expected {want}"
                );
            }
        }
    }

    /// `NaN` survives the exponent reconstruction only because of the clamp's
    /// operand order — see [`avx2::exp_full_ps`]. Nothing in the arithmetic
    /// makes that obvious, so it gets its own test, across both signs and both
    /// quiet and signalling payloads.
    #[test]
    fn nan_propagates_instead_of_becoming_finite() {
        let payloads = [
            f32::NAN.to_bits(),
            0x7FC0_1234,
            0xFFC0_1234,
            0x7F80_0001, // signalling
        ];
        let mut x = vec![0.0f32; N];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = f32::from_bits(payloads[i % payloads.len()]);
        }
        let got = vector_exp(&x);
        for (i, &g) in got.iter().enumerate() {
            assert!(
                g.is_nan(),
                "exp(NaN 0x{:08X}) at {i} produced {g}",
                payloads[i % payloads.len()]
            );
        }
    }

    /// The tail is processed through the same kernel via a masked load, so a
    /// non-multiple-of-8 length must not change any answer.
    #[test]
    fn tail_lengths_are_computed_identically() {
        let base: Vec<f32> = (0..(SIMD_MIN_LEN + 8))
            .map(|i| (i as f32) * 0.37 - 6.0)
            .collect();
        let full = vector_exp(&base);
        for n in SIMD_MIN_LEN..base.len() {
            let mut out = vec![0.0f32; n];
            exp_f32_slice(&base[..n], &mut out);
            for (i, (&g, &f)) in out.iter().zip(&full).enumerate() {
                assert_eq!(g.to_bits(), f.to_bits(), "n={n} i={i}");
            }
        }
    }

    /// `y = exp(y)` is a legal graph; the kernel must tolerate one buffer.
    #[test]
    fn aliased_input_and_output_are_supported_by_the_slice_form() {
        let mut buf: Vec<f32> = (0..N).map(|i| (i as f32) * 0.001 - 2.0).collect();
        let want: Vec<f32> = {
            let mut o = vec![0.0f32; N];
            exp_f32_slice(&buf, &mut o);
            o
        };
        let copy = buf.clone();
        exp_f32_slice(&copy, &mut buf);
        for (i, (&g, &w)) in buf.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "i={i}");
        }
    }
}

/// Falsifiers for the saturation removed from `tanh_ps` / `sigmoid_ps`.
///
/// Both kernels used to follow the `[-1, 1]` / `[0, 1]` clamp with a pair of
/// `vcmpps` + `vblendvps` that forced the saturated constant for `|x|` beyond
/// the rational's clamp range. That step is redundant: the input clamp means
/// the rational never sees an argument past `±9` / `±18`, and at those points
/// the result is already outside the output clamp, so the clamp alone
/// saturates. These tests keep the old sequence as a reference and assert the
/// current kernels reproduce it bit for bit.
#[cfg(all(test, target_arch = "x86_64"))]
mod saturation_absorption {
    use super::*;
    use std::arch::x86_64::*;

    /// `tanh_ps` as it was written before the blends were removed.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn tanh_ps_with_blend(x: __m256) -> __m256 {
        unsafe {
            let poly = avx2::tanh_ps(x);
            let above = _mm256_cmp_ps(x, _mm256_set1_ps(tanh_c::UPPER), _CMP_GT_OQ);
            let below = _mm256_cmp_ps(x, _mm256_set1_ps(tanh_c::LOWER), _CMP_LT_OQ);
            let r = _mm256_blendv_ps(poly, _mm256_set1_ps(1.0), above);
            _mm256_blendv_ps(r, _mm256_set1_ps(-1.0), below)
        }
    }

    /// `sigmoid_ps` as it was written before the blends were removed.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn sigmoid_ps_with_blend(x: __m256) -> __m256 {
        unsafe {
            let poly = avx2::sigmoid_ps(x);
            let above = _mm256_cmp_ps(x, _mm256_set1_ps(logistic_c::UPPER), _CMP_GT_OQ);
            let below = _mm256_cmp_ps(x, _mm256_set1_ps(logistic_c::LOWER), _CMP_LT_OQ);
            let r = _mm256_blendv_ps(poly, _mm256_set1_ps(1.0), above);
            _mm256_blendv_ps(r, _mm256_set1_ps(0.0), below)
        }
    }

    /// Runs both forms over one vector of inputs and returns the two results.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn pair(
        lean: unsafe fn(__m256) -> __m256,
        reference: unsafe fn(__m256) -> __m256,
        input: &[f32; 8],
    ) -> ([f32; 8], [f32; 8]) {
        unsafe {
            let v = _mm256_loadu_ps(input.as_ptr());
            let mut a = [0.0f32; 8];
            let mut b = [0.0f32; 8];
            _mm256_storeu_ps(a.as_mut_ptr(), lean(v));
            _mm256_storeu_ps(b.as_mut_ptr(), reference(v));
            (a, b)
        }
    }

    fn assert_same(
        lean: unsafe fn(__m256) -> __m256,
        reference: unsafe fn(__m256) -> __m256,
        input: &[f32; 8],
        what: &str,
    ) {
        let (a, b) = unsafe { pair(lean, reference, input) };
        for i in 0..8 {
            assert_eq!(
                a[i].to_bits(),
                b[i].to_bits(),
                "{what}({:e}): without blend {:e} ({:08x}), with blend {:e} ({:08x})",
                input[i],
                a[i],
                a[i].to_bits(),
                b[i],
                b[i].to_bits(),
            );
        }
    }

    /// Walks every `f32` in `[lo, hi]` by ULP, eight at a time, plus the
    /// negation of each.
    fn sweep(
        lean: unsafe fn(__m256) -> __m256,
        reference: unsafe fn(__m256) -> __m256,
        lo: f32,
        hi: f32,
        what: &str,
    ) -> u64 {
        let (mut bits, end) = (lo.to_bits(), hi.to_bits());
        let mut seen = 0u64;
        while bits <= end {
            let mut pos = [0.0f32; 8];
            let mut neg = [0.0f32; 8];
            for slot in 0..8 {
                let b = (bits + slot as u32).min(end);
                pos[slot] = f32::from_bits(b);
                neg[slot] = -pos[slot];
            }
            assert_same(lean, reference, &pos, what);
            assert_same(lean, reference, &neg, what);
            seen += 8;
            bits += 8;
        }
        seen
    }

    fn avx2() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }

    #[test]
    fn tanh_saturation_blend_is_redundant_near_the_boundary() {
        if !avx2() {
            return;
        }
        // Dense over the decade above the clamp, where an overshoot would show.
        let n = sweep(avx2::tanh_ps, tanh_ps_with_blend, 9.0, 128.0, "tanh");
        assert!(n > 32_000_000, "sweep covered only {n} values");
    }

    #[test]
    fn sigmoid_saturation_blend_is_redundant_near_the_boundary() {
        if !avx2() {
            return;
        }
        let n = sweep(
            avx2::sigmoid_ps,
            sigmoid_ps_with_blend,
            18.0,
            256.0,
            "sigmoid",
        );
        assert!(n > 20_000_000, "sweep covered only {n} values");
    }

    #[test]
    fn saturation_blend_is_redundant_for_special_values() {
        if !avx2() {
            return;
        }
        let specials = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
            // A signalling NaN and a non-canonical quiet payload: `blendv`
            // looked at the sign bit and `andnot` looks at every bit, so the
            // substitution is only safe if these pass through untouched too.
            f32::from_bits(0x7F80_0001),
            f32::from_bits(0xFFC0_DEAD),
            f32::MAX,
            f32::MIN,
        ];
        assert_same(avx2::tanh_ps, tanh_ps_with_blend, &specials, "tanh");
        assert_same(
            avx2::sigmoid_ps,
            sigmoid_ps_with_blend,
            &specials,
            "sigmoid",
        );

        // Exactly at, and one ULP either side of, both clamp boundaries.
        for &edge in &[tanh_c::LOWER, tanh_c::UPPER] {
            let e = edge.to_bits();
            let around = [
                f32::from_bits(e - 2),
                f32::from_bits(e - 1),
                edge,
                f32::from_bits(e + 1),
                f32::from_bits(e + 2),
                edge,
                edge,
                edge,
            ];
            assert_same(avx2::tanh_ps, tanh_ps_with_blend, &around, "tanh");
        }
        for &edge in &[logistic_c::LOWER, logistic_c::UPPER] {
            let e = edge.to_bits();
            let around = [
                f32::from_bits(e - 2),
                f32::from_bits(e - 1),
                edge,
                f32::from_bits(e + 1),
                f32::from_bits(e + 2),
                edge,
                edge,
                edge,
            ];
            assert_same(avx2::sigmoid_ps, sigmoid_ps_with_blend, &around, "sigmoid");
        }
    }

    /// The complete proof: every finite `f32` past the clamp, both signs.
    /// 1 047 527 424 values for `tanh` and 1 039 138 816 for `sigmoid`, which
    /// is minutes in an unoptimised test build, so it is not run by default.
    #[test]
    #[ignore = "exhaustive; run with --ignored"]
    fn saturation_blend_is_redundant_exhaustively() {
        if !avx2() {
            return;
        }
        sweep(avx2::tanh_ps, tanh_ps_with_blend, 9.0, f32::MAX, "tanh");
        sweep(
            avx2::sigmoid_ps,
            sigmoid_ps_with_blend,
            18.0,
            f32::MAX,
            "sigmoid",
        );
    }
}

/// Splitting an elementwise kernel across threads must not change its result.
///
/// This is not a tolerance check. Every kernel here is exactly
/// chunk-independent, so a parallel run has to be **bit-identical** to a serial
/// one — not merely close. The failure this guards against is a chunk that
/// lands on a different code path (short enough to drop out of the vector
/// path) or, for the bias kernels, one cut mid-row, which would rotate
/// `bias[i % width]` for every element after the cut. Either would make output
/// depend on the machine's core count.
///
/// Note on how the parallel side is obtained: `ThreadPool::install` runs its
/// closure *on a pool worker*, which trips the nesting guard in
/// [`run_chunked`] and silently serialises. So the parallel run is a plain
/// direct call — the test binary's global pool is multi-threaded — and only
/// the serial reference goes through a one-thread pool. An earlier version of
/// this test used `install` for both sides; it passed even with the row
/// alignment deliberately broken.
#[cfg(test)]
mod thread_invariance {
    use super::*;

    /// Long enough to be split, and not a multiple of the chunk size or the
    /// lane count. It *is* divisible by 3, so the width-3 case happens to
    /// divide evenly; the adversarial coverage comes from width 4099, which
    /// leaves a real partial final row, and from chunk boundaries that are not
    /// multiples of 8 (262 146 and 262 336 for widths 3 and 11), which is what
    /// would expose a cut made mid-row.
    const N: usize = 5 * PAR_MIN_LEN + 37;

    fn probe(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let t = i as f32 / 991.0;
                // Spans both saturation bands of every kernel here, plus the
                // near-zero region where the polynomials are least alike.
                (t.sin() * 24.0) + (i % 7) as f32 * 1e-7 - 3.0
            })
            .collect()
    }

    /// Runs `f` with the global pool serialised, i.e. what a one-core host
    /// would compute.
    fn serial<T: Send>(f: impl FnOnce() -> T + Send) -> T {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool")
            .install(f)
    }

    fn assert_same(name: &str, run: impl Fn(&[f32], &mut [f32]) + Sync) {
        if rayon::current_num_threads() < 2 {
            eprintln!(
                "skipped {name}: global pool is single-threaded, so this test \
                 would compare serial against serial and could not fail"
            );
            return;
        }
        let x = probe(N);
        let mut want = vec![0.0f32; N];
        serial(|| run(&x, &mut want));

        let mut got = vec![0.0f32; N];
        run(&x, &mut got);

        for (i, (&w, &g)) in want.iter().zip(&got).enumerate() {
            assert_eq!(
                w.to_bits(),
                g.to_bits(),
                "{name}: element {i} differs (serial {w:e}, parallel {g:e}) \
                 — splitting the slice changed the result"
            );
        }
    }

    #[test]
    fn unary_kernels_are_thread_count_invariant() {
        assert_same("tanh", tanh_f32_slice);
        assert_same("sqrt", sqrt_f32_slice);
        assert_same("sigmoid", sigmoid_f32_slice);
        assert_same("exp", exp_f32_slice);
        assert_same("erf", erf_f32_slice);
        assert_same("erf_gelu", erf_gelu_f32_slice);
        assert_same("tanh_gelu", tanh_gelu_f32_slice);
    }

    #[test]
    fn quick_gelu_is_thread_count_invariant() {
        for alpha in [1.702f32, 1.0, -0.5] {
            assert_same("quick_gelu", |x, y| quick_gelu_f32_slice(x, y, alpha));
        }
    }

    /// Widths are chosen to be coprime with the lane count and not to divide
    /// the chunk size, so a mid-row cut cannot go unnoticed.
    #[test]
    fn bias_kernels_are_thread_count_invariant() {
        for width in [1usize, 3, 7, 11, 64, 4096, 4099] {
            let bias: Vec<f32> = (0..width).map(|i| (i as f32) * 0.013 - 0.4).collect();
            assert_same("tanh_gelu_bias", |x, y| {
                tanh_gelu_bias_f32_slice(x, &bias, width, y)
            });
            assert_same("erf_gelu_bias", |x, y| {
                erf_gelu_bias_f32_slice(x, &bias, width, y)
            });
        }
    }

    /// The execution above can only use the core count this machine happens to
    /// have. The chunk policy is pure, so sweep it directly over thread counts
    /// and lengths the host cannot produce, and assert the two invariants the
    /// kernels depend on.
    #[test]
    fn chunk_policy_holds_across_thread_counts_and_lengths() {
        for threads in [1usize, 2, 3, 4, 7, 16, 64, 256, 4096] {
            for len in [
                0,
                1,
                8,
                PAR_MIN_CHUNK - 1,
                PAR_MIN_CHUNK,
                PAR_MIN_CHUNK + 1,
                PAR_MIN_LEN - 1,
                PAR_MIN_LEN,
                PAR_MIN_LEN + 1,
                N,
                1 << 22,
                (1 << 22) + 13,
            ] {
                if let Some(chunk) = par_chunk_len(len, threads) {
                    assert!(chunk < len, "chunk {chunk} !< len {len}");
                    assert_eq!(chunk % 8, 0, "chunk {chunk} is not a whole vector");
                    assert!(
                        chunk >= PAR_MIN_CHUNK,
                        "chunk {chunk} could drop below the vector threshold"
                    );
                }
                for width in [1usize, 3, 8, 64, 4099, PAR_MIN_LEN] {
                    if let Some(chunk) = par_chunk_len_rows(len, width, threads) {
                        assert!(chunk < len, "rows: chunk {chunk} !< len {len}");
                        assert_eq!(
                            chunk % width,
                            0,
                            "rows: chunk {chunk} cuts row width {width} in half"
                        );
                        assert!(
                            chunk >= PAR_MIN_CHUNK.min(len),
                            "rows: chunk {chunk} too short"
                        );
                    }
                }
            }
        }
    }

    /// `serial_scope` is what keeps the f16/bf16 sandwich off the pool. If it
    /// ever stopped suppressing the split, those paths would silently pick up
    /// the measured 0.59-0.79x regression again with nothing to catch it.
    #[test]
    fn serial_scope_suppresses_the_split() {
        assert!(!force_serial());
        serial_scope(|| {
            assert!(force_serial(), "guard did not take effect");
            assert_eq!(
                par_chunk_len_under_guard(1 << 20, 16),
                None,
                "run_chunked would still split inside serial_scope"
            );
        });
        assert!(!force_serial(), "guard leaked past its scope");
    }

    /// Mirrors the two early-outs `run_chunked` applies before consulting the
    /// policy, so the test above exercises the same condition the kernel does.
    fn par_chunk_len_under_guard(len: usize, threads: usize) -> Option<usize> {
        if len < PAR_MIN_LEN || force_serial() {
            return None;
        }
        par_chunk_len(len, threads)
    }

    /// The guard must be restored even if the closure unwinds, or one panicking
    /// kernel would serialise every later call on that thread for the rest of
    /// the process -- silently, since results stay correct either way.
    #[test]
    fn serial_scope_is_restored_after_a_panic() {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let r = std::panic::catch_unwind(|| serial_scope(|| panic!("boom")));
        std::panic::set_hook(prev);

        assert!(r.is_err(), "the panic should still propagate");
        assert!(
            !force_serial(),
            "guard leaked across an unwind: this thread is now serial forever"
        );
    }

    /// Nesting must restore the outer value, not reset to "parallel".
    #[test]
    fn serial_scope_nests() {
        serial_scope(|| {
            serial_scope(|| assert!(force_serial()));
            assert!(force_serial(), "inner scope cleared the outer guard");
        });
        assert!(!force_serial());
    }

    /// A zero width would divide by zero; a width whose row count overflows
    /// must not panic either.
    #[test]
    fn chunk_policy_rejects_degenerate_widths() {
        assert_eq!(par_chunk_len_rows(N, 0, 8), None);
        assert_eq!(par_chunk_len_rows(N, usize::MAX, 8), None);
        assert_eq!(par_chunk_len(N, 0), None);
    }
}

/// Activation entries must reach the pool through [`run_chunked`]. Numerical
/// equality alone cannot prove this: an entry that stays serial is trivially
/// split-invariant. These checks observe actual scheduler dispatches for
/// eligible tensors submitted from outside the pool.
#[cfg(test)]
mod parallel_reachability {
    use super::*;

    /// Over `PAR_MIN_LEN` so the parallel branch is eligible, and not a
    /// multiple of the chunk size or the lane count.
    const N: usize = PAR_MIN_LEN + 4099;

    fn assert_parallelises(name: &str, run: impl Fn(&[f32], &mut [f32])) {
        if rayon::current_num_threads() < 2 {
            eprintln!(
                "skipped {name}: global pool is single-threaded, so run_chunked \
                 would take its serial branch and this test could not fail"
            );
            return;
        }
        assert!(
            rayon::current_thread_index().is_none(),
            "this test must run outside the pool: run_chunked deliberately \
             stays serial when it is already inside a parallel region"
        );

        let x = vec![0.5f32; N];
        let mut y = vec![0.0f32; N];

        let before = parallel_dispatches();
        run(&x, &mut y);
        let after = parallel_dispatches();

        assert!(
            after > before,
            "{name}: a {N}-element call did not reach run_chunked's parallel \
             branch, so it runs single-threaded no matter how large the pool \
             is. A kernel that calls its backend directly and returns will \
             fail here."
        );
    }

    #[test]
    fn erf_and_exact_gelu_go_through_run_chunked() {
        assert_parallelises("erf", erf_f32_slice);
        assert_parallelises("erf_gelu", erf_gelu_f32_slice);
    }

    #[test]
    fn pure_rust_kernels_go_through_run_chunked() {
        assert_parallelises("tanh", tanh_f32_slice);
        assert_parallelises("sigmoid", sigmoid_f32_slice);
        assert_parallelises("sqrt", sqrt_f32_slice);
        assert_parallelises("tanh_gelu", tanh_gelu_f32_slice);
        assert_parallelises("exp", exp_f32_slice);
    }
}

/// `run_chunked` is generic, and where it is *instantiated* changes codegen.
///
/// #1130 wrapped `Clip` in `run_chunked` from `selection.rs`. The runtime path
/// for the other unary ops did not change by a single instruction, but moving
/// that one instantiation across a module boundary repartitioned the crate's
/// codegen units and the AVX2 unary kernels in this module stopped being
/// vectorised. Measured at n = 65536, one thread, same machine, same commit
/// except for that instantiation:
///
/// | op | instantiated here | instantiated in `selection.rs` |
/// |---|---|---|
/// | `Sqrt` | 21.5 us | 48.5 us |
/// | `Tanh` | 30.4 us | 54.7 us |
/// | `Sigmoid` | 32.2 us | 57.1 us |
/// | `QuickGelu` | 42.6 us | 64.6 us |
/// | `FastGelu` | 55.7 us | 79.2 us |
///
/// Nothing in the compiler promises that partitioning is stable, so the rule is
/// mechanical rather than clever: `run_chunked` stays private to this module,
/// and callers elsewhere go through `run_chunked_fn` or `clip_chunked`, which
/// are instantiated here. This test enforces it, because the failure mode is a
/// 2.3x slowdown in files the author never opened and no test result changes.
#[cfg(test)]
mod chunking_instantiation_is_local {
    #[test]
    fn no_module_outside_this_one_instantiates_run_chunked() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut offenders = Vec::new();
        let mut stack = vec![dir];
        while let Some(d) = stack.pop() {
            for entry in std::fs::read_dir(&d).expect("read src") {
                let path = entry.expect("dir entry").path();
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                if path.extension().is_some_and(|e| e == "rs")
                    && path.file_name().is_some_and(|f| f != "simd_activations.rs")
                {
                    let text = std::fs::read_to_string(&path).expect("read source");
                    for (i, line) in text.lines().enumerate() {
                        // `run_chunked_fn(` and `run_chunked_rows(` are fine: the
                        // first is not generic, the second is only used here.
                        if line.trim_start().starts_with("//") {
                            continue;
                        }
                        // Match the identifier on a word boundary, then require
                        // the next non-space token to open a call or a
                        // turbofish. That accepts `run_chunked(`, `run_chunked
                        // ::<T>(` and `run_chunked ()`, while rejecting
                        // `run_chunked_fn`, `run_chunked_rows`, test names like
                        // `silu_reaches_run_chunked_parallel_branch`, and prose
                        // that does not go on to open a call. It is a
                        // heuristic, not a parser: a call spelled through an
                        // aliased import, split across two lines, or generated
                        // by a macro would slip past it, and the literal text
                        // `run_chunked(` inside a string would trip it. It
                        // catches the accidental case, which is a plain call
                        // added in another module.
                        let is_word = |c: char| c.is_alphanumeric() || c == '_';
                        let calls = line.match_indices("run_chunked").any(|(at, _)| {
                            let before_ok =
                                line[..at].chars().next_back().is_none_or(|c| !is_word(c));
                            let rest = line[at + "run_chunked".len()..].trim_start();
                            before_ok && (rest.starts_with('(') || rest.starts_with("::<"))
                        });
                        if calls {
                            offenders.push(format!("{}:{}", path.display(), i + 1));
                        }
                    }
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "run_chunked is generic and must only be instantiated inside \
             simd_activations.rs; instantiating it elsewhere repartitioned the \
             crate's codegen units and cost up to 2.3x (Sqrt; 1.7-1.8x on Tanh and Sigmoid). Use \
             run_chunked_fn or add a wrapper next to clip_chunked instead. \
             Offending call sites: {offenders:?}"
        );
    }

    /// The host branch is cold, and inlining it into `run_chunked` costs 34%.
    ///
    /// `try_host`/`try_host_rows` decide with one relaxed load, and the split
    /// they guard only runs inside an ORT session whose intra-op pool has been
    /// proven parallel. `run_chunked`'s callers, meanwhile, are the hottest
    /// elementwise kernels in the crate. When the branch was written inline,
    /// `Relu` at 1 Mi and one thread went 236 -> 315 us with no runtime path
    /// change at all -- the same codegen-unit repartitioning as above. Adding
    /// an `eprintln!` for diagnosis moved it back to 237 us, which is how the
    /// cause was identified. `#[inline(never)]` pins it.
    #[test]
    fn the_host_branch_stays_outlined() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/kernels/simd_activations.rs");
        let text = std::fs::read_to_string(&path).expect("read source");
        for name in ["fn try_host<F>", "fn try_host_rows<F>"] {
            let at = text.find(name).unwrap_or_else(|| panic!("{name} exists"));
            assert!(
                text[..at]
                    .lines()
                    .next_back()
                    .is_some_and(|l| l.trim() == "#[inline(never)]"),
                "{name} must be preceded by #[inline(never)]: inlining the host \
                 branch into run_chunked repartitioned codegen units and cost \
                 Relu 34% at 1 Mi (236 -> 315 us) with no path change"
            );
        }
    }
}

/// The same hazard from the other side: keeping `run_chunked` private stops one
/// *known* way of repartitioning the crate, but the compiler is free to split it
/// sixteen ways regardless, and by default it does. Measured on the release
/// profile, this crate built as one codegen unit against the default sixteen:
///
/// | case (1 thread, p50 of 5 interleaved runs) | 16 CGUs | 1 CGU | ratio |
/// |---|---|---|---|
/// | `Sqrt` f32, 4096 elems | 0.639 ns/elem | 0.241 | 2.65x |
/// | `Tanh` f32, 4096 elems | 0.728 | 0.381 | 1.91x |
/// | `Sigmoid` f32, 4096 elems | 0.729 | 0.392 | 1.86x |
/// | `Sqrt` f16, 4096 elems | 0.907 | 0.511 | 1.78x |
/// | `Tanh` f32, 2 Mi elems | 0.202 | 0.099 | 2.04x |
/// | `QuickGelu` f32, 16 elems (control) | 8.56 | 8.66 | 0.99x |
///
/// 77 of 105 measured cases move by more than 1.15x; the ones that do not are
/// the 16-element shapes, where dispatch rather than the loop is the cost. That
/// is the signature of a de-vectorized inner loop, not of noise.
///
/// So the workspace pins `codegen-units = 1` for this package. That is a build
/// setting a rebase can drop without any test noticing, which is exactly how the
/// same class of regression reached `main` before, so this test reads it back.
#[cfg(test)]
mod codegen_units_are_pinned {
    /// Both shipping profiles must still build this crate as a single codegen
    /// unit.
    ///
    /// `bench` is checked too because a per-package override does not inherit
    /// from `release`, so dropping it would leave `cargo bench` measuring the
    /// de-vectorized build -- the one place a wrong number is most expensive.
    #[test]
    fn the_workspace_pins_one_codegen_unit_for_this_crate() {
        for profile in ["release", "bench"] {
            assert_pinned(profile);
        }
    }

    fn assert_pinned(profile: &str) {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(std::path::Path::parent)
            .expect("crates/<pkg> has a workspace root two levels up")
            .join("Cargo.toml");
        let text = std::fs::read_to_string(&manifest)
            .unwrap_or_else(|e| panic!("read {}: {e}", manifest.display()));
        let header = format!("[profile.{profile}.package.onnx-runtime-ep-cpu]");
        let Some(start) = text.find(&header) else {
            panic!(
                "{} no longer contains {header}; building this crate as the \
                 default sixteen codegen units de-vectorizes the AVX2 \
                 elementwise kernels and costs up to 2.65x",
                manifest.display()
            );
        };
        let section = &text[start + header.len()..];
        let section = &section[..section.find("\n[").unwrap_or(section.len())];
        let pinned = section.lines().any(|line| {
            let line = line.trim();
            line.starts_with("codegen-units")
                && line.split_once('=').is_some_and(|(_, value)| {
                    // Tolerate an inline comment: the most likely future edit to
                    // this line is someone explaining it, and a guard that fails
                    // on its own documentation teaches people to delete it.
                    let value = value.split('#').next().unwrap_or(value);
                    value.trim().trim_end_matches(',') == "1"
                })
        });
        assert!(
            pinned,
            "{header} exists but does not set `codegen-units = 1`; found:{section}"
        );
    }
}

/// The host-pool split: what happens when ORT lends us its intra-op threads.
///
/// The production host is ORT's `KernelContext_ParallelFor`, which needs a
/// live session to exercise. These tests stand a real thread pool in its
/// place, so everything on our side of the seam — the chunk policy, the
/// disjointness of the ranges, the suppression of the rayon path and of
/// nesting — is covered without one.
#[cfg(test)]
mod host_pool_split {
    use super::*;
    use onnx_runtime_ep_api::HostParallel;
    use onnx_runtime_ep_api::host_parallel;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicUsize, Ordering};

    thread_local! {
        /// Indices dispatched through the fake host from *this* thread since
        /// the last reset.
        ///
        /// Thread-local rather than a global atomic for the same reason
        /// `PARALLEL_DISPATCHES` is: the test binary runs these tests
        /// concurrently, and a global counter would let them bump each
        /// other's. The increment happens on whichever thread called
        /// `threaded_host`, which is also the thread that reads it back --
        /// including inside a task, which is what makes the nesting test
        /// work.
        static HOST_INDICES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    fn dispatched() -> usize {
        HOST_INDICES.with(std::cell::Cell::get)
    }

    fn reset_dispatched() {
        HOST_INDICES.with(|c| c.set(0));
    }

    /// Stands in for ORT: runs the indices on four real threads.
    ///
    /// Genuinely concurrent on purpose. A serial stand-in would still prove
    /// the arithmetic but not that the ranges are disjoint, which is the part
    /// that would corrupt an output tensor if it were wrong.
    ///
    /// # Safety
    ///
    /// Ignores `host`, so any pointer is valid for it.
    unsafe fn threaded_host(_host: *mut c_void, total: usize, body: &(dyn Fn(usize) + Sync)) {
        HOST_INDICES.with(|c| c.set(c.get() + total));
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        if index >= total {
                            break;
                        }
                        body(index);
                    }
                });
            }
        });
    }

    /// A host pool that has been seen running our chunks on its own threads.
    static HELPED: std::sync::atomic::AtomicU32 =
        std::sync::atomic::AtomicU32::new(host_parallel::HOST_HELPED);

    /// A host pool that never has, past its opening burst of probes: the
    /// kernels should keep the work on their own pool.
    static NEVER_HELPED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(
        (host_parallel::PROBE_MIN << 16) | host_parallel::PROBE_MIN,
    );

    fn fake_host() -> HostParallel {
        // SAFETY: `threaded_host` never dereferences its `host` argument, and
        // the probe cell is a `static`.
        unsafe {
            HostParallel::new(
                core::ptr::null_mut(),
                threaded_host,
                core::ptr::from_ref(&HELPED),
            )
        }
    }

    /// The same host, but one that has never been seen to help.
    fn unhelpful_host() -> HostParallel {
        // SAFETY: as `fake_host`.
        unsafe {
            HostParallel::new(
                core::ptr::null_mut(),
                threaded_host,
                core::ptr::from_ref(&NEVER_HELPED),
            )
        }
    }

    /// Long enough to be split, and deliberately not a multiple of the chunk
    /// size, so the final chunk is short.
    const N: usize = 5 * HOST_MIN_LEN + 37;

    fn probe(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (i as f32 / 991.0).sin() * 24.0 + (i % 7) as f32 * 1e-7 - 3.0)
            .collect()
    }

    /// Asserts the host split computes exactly what one call would.
    fn assert_same(name: &str, run: impl Fn(&[f32], &mut [f32]) + Sync) {
        let x = probe(N);
        let mut want = vec![0.0f32; N];
        serial_scope(|| run(&x, &mut want));

        reset_dispatched();
        let mut got = vec![0.0f32; N];
        host_parallel::scope(fake_host(), || run(&x, &mut got));
        assert!(
            dispatched() > 1,
            "{name}: the host pool was never asked to split anything"
        );

        for (i, (&w, &g)) in want.iter().zip(&got).enumerate() {
            assert_eq!(
                w.to_bits(),
                g.to_bits(),
                "{name}: element {i} differs (whole {w:e}, host-split {g:e})"
            );
        }
    }

    #[test]
    fn unary_kernels_match_the_unsplit_result() {
        assert_same("native_silu", super::super::activations::silu_f32_slice);
        assert_same("tanh", tanh_f32_slice);
        assert_same("sqrt", sqrt_f32_slice);
        assert_same("sigmoid", sigmoid_f32_slice);
        assert_same("exp", exp_f32_slice);
        assert_same("erf", erf_f32_slice);
        assert_same("erf_gelu", erf_gelu_f32_slice);
        assert_same("tanh_gelu", tanh_gelu_f32_slice);
        assert_same("quick_gelu", |x, y| quick_gelu_f32_slice(x, y, 1.702));
    }

    #[test]
    fn bias_kernels_match_the_unsplit_result() {
        for width in [1usize, 3, 11, 4096, 4099] {
            let bias: Vec<f32> = (0..width).map(|i| (i as f32) * 0.013 - 0.4).collect();
            assert_same("tanh_gelu_bias", |x, y| {
                tanh_gelu_bias_f32_slice(x, &bias, width, y)
            });
            assert_same("erf_gelu_bias", |x, y| {
                erf_gelu_bias_f32_slice(x, &bias, width, y)
            });
        }
    }

    /// The point of the whole change: with a host pool installed we must not
    /// also start our own.
    #[test]
    fn the_rayon_pool_is_not_used_when_a_host_is_installed() {
        if rayon::current_num_threads() < 2 {
            eprintln!("skipped: single-threaded rayon pool cannot show the difference");
            return;
        }
        let x = probe(N);
        let mut y = vec![0.0f32; N];

        reset_dispatched();
        host_parallel::scope(fake_host(), || tanh_f32_slice(&x, &mut y));
        let host_indices = dispatched();

        assert!(host_indices > 1, "the host pool was not used");
        assert_eq!(
            host_indices,
            host_chunk_len(N).expect("N is long enough to split").1,
            "every chunk should have been dispatched exactly once"
        );
    }

    /// Staged uninitialized writers (`write_f32_staged_uninit` and
    /// `write_mapped_rows!`) must preserve the host-pool 64K split, merge
    /// undersized `< SIMD_MIN_LEN` trailing tasks before dispatch, and remain
    /// bit-identical to `serial_scope` at both host and Rayon scales.
    #[test]
    #[cfg(not(miri))]
    fn staged_uninit_writers_use_host_pool_and_merge_short_tails() {
        // 1. Flat staged writer at `HOST_MIN_LEN + 1` (1-element remainder) on host pool.
        let n_flat = HOST_MIN_LEN + 1;
        let mut x_flat = probe(n_flat);
        x_flat[n_flat - 1] = -20.0;
        let mut want_flat = vec![0.0f32; n_flat];
        serial_scope(|| sigmoid_f32_slice(&x_flat, &mut want_flat));

        let mut got_flat = vec![std::mem::MaybeUninit::<f32>::uninit(); n_flat];
        reset_dispatched();
        host_parallel::scope(fake_host(), || {
            write_f32_staged_uninit(&x_flat, &mut got_flat, sigmoid_f32_slice);
        });
        assert!(
            dispatched() > 1,
            "flat staged writer must use host pool at 64K+"
        );
        let got_flat: Vec<f32> = got_flat
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        for (i, (&g, &w)) in got_flat.iter().zip(&want_flat).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "flat host mismatch at {i}");
        }

        // 2. Row staged writer (`width = 4096, 64 rows` -> 262,144 elements) on host pool.
        let width_big = 4096usize;
        let n_big = width_big * 64;
        let x_big = probe(n_big);
        let bias_big: Vec<f32> = (0..width_big).map(|i| (i as f32) * 0.001 - 0.5).collect();
        let mut want_big = vec![0.0f32; n_big];
        serial_scope(|| erf_gelu_bias_f32_slice(&x_big, &bias_big, width_big, &mut want_big));

        let mut got_big = vec![std::mem::MaybeUninit::<f32>::uninit(); n_big];
        let shape_big = [64, width_big];
        let strides_big = [width_big as i64, 1];
        let mut view_big = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(got_big.as_mut_ptr().cast()),
            onnx_runtime_ir::DataType::Float32,
            &shape_big,
            &strides_big,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        reset_dispatched();
        host_parallel::scope(fake_host(), || {
            write_mapped_rows!(
                "BiasGelu",
                &mut view_big,
                &x_big,
                width_big,
                &[crate::dtype::slice_byte_range(&bias_big)],
                |s, d| erf_gelu_bias_f32_slice(s, &bias_big, width_big, d),
            )
            .unwrap();
        });
        assert!(
            dispatched() > 1,
            "row staged writer must use host pool at 256K"
        );
        let got_big: Vec<f32> = got_big
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        for (i, (&g, &w)) in got_big.iter().zip(&want_big).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "row host mismatch at {i}");
        }

        // 3. `StagedRanges` never leaves an undersized `< SIMD_MIN_LEN` tail
        //    at parallel scale for flat (`1_048_577`) or narrow rows (`width = 7`, `1_048_607`).
        let flat_ranges = StagedRanges::new(PAR_MIN_LEN + 1, PAR_MIN_CHUNK);
        let flat_items: Vec<_> = (0..flat_ranges.count)
            .map(|i| flat_ranges.range(i))
            .collect();
        assert!(flat_items.iter().all(|&(_, len)| len >= SIMD_MIN_LEN));
        assert_eq!(
            flat_items.iter().map(|&(_, len)| len).sum::<usize>(),
            PAR_MIN_LEN + 1
        );

        let width_narrow = 7usize;
        let n_narrow = 1_048_607usize; // 149_801 * 7, leaves 7-elem tail without merge
        assert_eq!(n_narrow % width_narrow, 0);
        let row_chunk = par_chunk_len_rows(n_narrow, width_narrow, 4).unwrap();
        let row_ranges = StagedRanges::new(n_narrow, row_chunk);
        let row_items: Vec<_> = (0..row_ranges.count).map(|i| row_ranges.range(i)).collect();
        assert!(row_items.iter().all(|&(start, len)| {
            len >= SIMD_MIN_LEN && start % width_narrow == 0 && len % width_narrow == 0
        }));
        assert_eq!(
            row_items.iter().map(|&(_, len)| len).sum::<usize>(),
            n_narrow
        );
    }

    /// A kernel reached from inside a host task is already on a host thread.
    /// Splitting again would nest a pool inside the pool we were handed.
    #[test]
    fn a_nested_split_stays_serial() {
        // Long enough for the *rayon* path to fire, which is the one the
        // `in_host_task` guard exists to stop: a shorter slice would stay
        // serial with the guard deleted and the test could not fail.
        const NESTED: usize = PAR_MIN_LEN + 4099;
        let x = probe(NESTED);
        let mut y = vec![0.0f32; NESTED];
        host_parallel::scope(fake_host(), || {
            fake_host().run(2, &|_| {
                assert!(host_parallel::in_host_task());
                let before = dispatched();
                let rayon_before = parallel_dispatches();
                let mut inner = vec![0.0f32; NESTED];
                tanh_f32_slice(&x, &mut inner);
                assert_eq!(
                    dispatched(),
                    before,
                    "a kernel inside a host task dispatched to the host again"
                );
                assert_eq!(
                    parallel_dispatches(),
                    rayon_before,
                    "a kernel inside a host task dispatched to rayon"
                );
            });
            tanh_f32_slice(&x, &mut y);
        });
    }

    /// Below the gate the slice stays whole even with a host installed: the
    /// dispatch would cost more than the work it hands out.
    #[test]
    fn a_short_slice_is_not_dispatched() {
        let n = HOST_MIN_LEN - 8;
        let x = probe(n);
        let mut y = vec![0.0f32; n];
        reset_dispatched();
        host_parallel::scope(fake_host(), || tanh_f32_slice(&x, &mut y));
        assert_eq!(dispatched(), 0, "{n} elements should have stayed whole");

        let mut want = vec![0.0f32; n];
        serial_scope(|| tanh_f32_slice(&x, &mut want));
        assert!(want.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    /// A host pool that has never been seen doing our work is not using the
    /// machine, so ours may. Borrowing a single ORT thread instead measured
    /// 2-9x slower over 1-4 Mi at `intra_op = 1`, so this is worth asserting.
    #[test]
    fn an_unhelpful_host_is_not_borrowed() {
        if rayon::current_num_threads() < 2 {
            eprintln!("skipped: single-threaded rayon pool cannot show the difference");
            return;
        }
        let n = 2 * PAR_MIN_LEN;
        let x = probe(n);
        let mut y = vec![0.0f32; n];
        reset_dispatched();
        let before = parallel_dispatches();
        // Past the opening burst with nothing to show for it, which is the
        // steady state for a session whose host pool has no workers.
        NEVER_HELPED.store(
            (host_parallel::PROBE_MIN << 16) | host_parallel::PROBE_MIN,
            std::sync::atomic::Ordering::Relaxed,
        );
        host_parallel::scope(unhelpful_host(), || tanh_f32_slice(&x, &mut y));
        assert_eq!(
            dispatched(),
            0,
            "an unhelpful host pool was borrowed anyway"
        );
        assert_eq!(
            parallel_dispatches() - before,
            1,
            "the work should have gone to our own pool instead"
        );

        let mut want = vec![0.0f32; n];
        serial_scope(|| tanh_f32_slice(&x, &mut want));
        assert!(want.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    /// `serial_scope` has to keep suppressing the split on the host path too,
    /// or the f16/bf16 sandwich picks its measured regression back up.
    #[test]
    fn serial_scope_still_suppresses_the_split() {
        let x = probe(N);
        let mut y = vec![0.0f32; N];
        reset_dispatched();
        host_parallel::scope(fake_host(), || {
            serial_scope(|| tanh_f32_slice(&x, &mut y));
        });
        assert_eq!(dispatched(), 0);
    }

    /// The host chunk policy is pure, so sweep it over lengths and widths this
    /// machine's memory could not hold, and assert the invariants the kernels
    /// depend on: whole vectors, never below the vector threshold, and — for
    /// the bias kernels — never a cut through the middle of a row.
    #[test]
    fn host_chunk_policy_holds_across_lengths() {
        for len in [
            0,
            1,
            8,
            HOST_MIN_CHUNK - 1,
            HOST_MIN_CHUNK,
            HOST_MIN_CHUNK + 1,
            HOST_MIN_LEN - 1,
            HOST_MIN_LEN,
            HOST_MIN_LEN + 1,
            PAR_MIN_CHUNK,
            PAR_MIN_LEN,
            N,
            1 << 26,
            (1 << 26) + 13,
            usize::MAX / 2,
        ] {
            if let Some((chunk, count)) = host_chunk_len(len) {
                assert!(chunk < len, "chunk {chunk} !< len {len}");
                assert_eq!(chunk % 8, 0, "chunk {chunk} is not a whole vector");
                assert!(len >= HOST_MIN_LEN, "split below the gate");
                assert!(chunk >= HOST_MIN_CHUNK, "chunk {chunk} is too short");
                assert!(chunk >= SIMD_MIN_LEN, "chunk {chunk} would go scalar");
                assert_eq!(count, len.div_ceil(chunk));
                assert!(
                    (count - 1) * chunk < len,
                    "chunk {chunk} x {count} would dispatch an empty range"
                );
                assert!(count <= MAX_HOST_CHUNKS, "{count} chunks is past the cap");
            }
            for width in [1usize, 3, 8, 64, 4099, PAR_MIN_LEN] {
                if let Some((chunk, count)) = host_chunk_len_rows(len, width) {
                    assert!(chunk < len, "rows: chunk {chunk} !< len {len}");
                    assert_eq!(chunk % width, 0, "rows: chunk {chunk} cuts width {width}");
                    assert!(len >= HOST_MIN_LEN, "rows: split below the gate");
                    assert!(
                        chunk >= HOST_MIN_CHUNK.min(len),
                        "rows: chunk {chunk} short"
                    );
                    assert_eq!(count, len.div_ceil(chunk));
                    assert!((count - 1) * chunk < len, "rows: empty final range");
                }
            }
            assert_eq!(host_chunk_len_rows(len, 0), None, "width 0 must not split");
            if len < HOST_MIN_LEN {
                assert_eq!(host_chunk_len(len), None, "{len} is below the gate");
            }
        }
    }
}

/// Interleaved three-arm micro-measurement for the host-pool split.
///
/// This is the arm that decides PR #1143: everything measured before compared
/// *our rayon split against staying serial*, and serial won every row. Nothing
/// showed that dispatching the split onto the **host's** pool — the change this
/// PR actually makes — beats serial. This harness runs all three arms in one
/// process, interleaved per rep, so between-arm drift on a shared box cannot
/// flip the conclusion.
///
/// # Why a stand-in pool, and why it is trustworthy
///
/// A real ORT session cannot switch arms within one process — its rayon width
/// is a process global and its host install is a code path — so the three arms
/// are driven directly against the real `simd_activations` code paths. The one
/// thing that has to be reproduced faithfully is *why* our rayon split loses
/// under an ORT session: ORT's intra-op pool **spins**, so a second (rayon)
/// pool alongside it oversubscribes the cores. The stand-in models exactly
/// that — a persistent pool of workers that spin while idle (as ORT's do) and
/// claim indices dynamically when dispatched (`num_batch = 0` semantics) — and
/// it latches [`host_parallel::HOST_HELPED`] the honest way, by having a worker
/// (not the dispatcher) run one of the chunks, so `prefer_host` reaches its
/// steady state through the real mechanism rather than by fiat.
///
/// The `rayon split` arm is therefore a **built-in control**: its result is
/// already known from the PR's nine-row table (serial wins at `intra_op = 16`).
/// If this harness reproduces `rayon < serial`, the model is validated and its
/// `host-pool` number can be trusted. If it does not, the run is unusable and
/// we know it before drawing a conclusion.
///
/// Ignored by the normal gate; run with:
/// `EP_BENCH=1 cargo test --release -p onnx-runtime-ep-cpu --lib three_arm_bench -- --nocapture --ignored --test-threads=1`
#[cfg(test)]
mod three_arm_bench {
    use super::*;
    use onnx_runtime_ep_api::HostParallel;
    use onnx_runtime_ep_api::host_parallel;
    use std::ffi::c_void;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    /// State shared between the dispatcher and the stand-in pool's workers.
    ///
    /// A dispatch publishes the body (as its two raw fat-pointer words) and the
    /// index count, then bumps `generation`; workers pick the new generation up
    /// and claim indices off `cursor` until it is drained, recording progress
    /// in `done`. Everything is lock-free so idle workers can *spin*, which is
    /// the property that makes a coexisting rayon pool oversubscribe.
    struct Shared {
        generation: AtomicUsize,
        total: AtomicUsize,
        cursor: AtomicUsize,
        done: AtomicUsize,
        body_data: AtomicUsize,
        body_vtable: AtomicUsize,
        stop: AtomicBool,
        /// The probe cell `prefer_host` reads: starts at zero (opening burst)
        /// and reaches `HOST_HELPED` the first time a worker runs a chunk.
        probe: AtomicU32,
        /// Set by a worker (never the dispatcher) when it runs a chunk, so the
        /// dispatcher can latch the probe cell only on real positive evidence.
        worker_helped: AtomicBool,
    }

    impl Shared {
        fn new() -> Self {
            Self {
                generation: AtomicUsize::new(0),
                total: AtomicUsize::new(0),
                cursor: AtomicUsize::new(0),
                done: AtomicUsize::new(0),
                body_data: AtomicUsize::new(0),
                body_vtable: AtomicUsize::new(0),
                stop: AtomicBool::new(false),
                probe: AtomicU32::new(0),
                worker_helped: AtomicBool::new(false),
            }
        }

        /// Claims and runs indices off `cursor` for the current generation.
        ///
        /// Shared by the workers and the calling thread — ORT's own
        /// `ParallelFor` runs tasks on the caller too, so the calling thread is
        /// one of the `intra_op` threads, not a spectator. A worker flags
        /// `worker_helped` so the dispatcher can latch the probe cell.
        ///
        /// # Safety
        ///
        /// The published body pointer must still be valid, which the blocking
        /// dispatch guarantees for its whole duration.
        unsafe fn drain(&self, total: usize, is_worker: bool) {
            let data = self.body_data.load(Ordering::Relaxed);
            let vtable = self.body_vtable.load(Ordering::Relaxed);
            // SAFETY: `data`/`vtable` are the two words of a `&(dyn Fn(usize) +
            // Sync)` published under the `generation` release/acquire, and the
            // referent outlives the dispatch.
            let body: *const (dyn Fn(usize) + Sync) =
                unsafe { core::mem::transmute([data, vtable]) };
            let body = unsafe { &*body };
            let mut ran = false;
            loop {
                let index = self.cursor.fetch_add(1, Ordering::Relaxed);
                if index >= total {
                    break;
                }
                body(index);
                ran = true;
                self.done.fetch_add(1, Ordering::Relaxed);
            }
            if is_worker && ran {
                self.worker_helped.store(true, Ordering::Relaxed);
            }
        }
    }

    /// A persistent pool of spinning workers standing in for ORT's intra-op
    /// pool. Sized so that `workers + 1` (the calling thread) equals the
    /// modelled `intra_op_num_threads`.
    struct SpinPool {
        shared: Arc<Shared>,
        handles: Vec<std::thread::JoinHandle<()>>,
    }

    impl SpinPool {
        fn new(workers: usize) -> Self {
            let shared = Arc::new(Shared::new());
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                let shared = Arc::clone(&shared);
                handles.push(std::thread::spawn(move || {
                    let mut seen = 0usize;
                    loop {
                        if shared.stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let g = shared.generation.load(Ordering::Acquire);
                        if g != seen {
                            seen = g;
                            let total = shared.total.load(Ordering::Relaxed);
                            // SAFETY: the dispatch that bumped `generation` is
                            // blocked until `done == total`, so the body it
                            // published is alive for this whole drain.
                            unsafe { shared.drain(total, true) };
                        } else {
                            // Idle: burn the core, exactly as ORT's workers do
                            // between parallel regions. This is what makes the
                            // rayon arm oversubscribe.
                            std::hint::spin_loop();
                        }
                    }
                }));
            }
            Self { shared, handles }
        }

        /// The `HostParallel` handle our kernels see.
        fn handle(&self) -> HostParallel {
            // SAFETY: `spin_dispatch` reads the host pointer back as
            // `*const Shared`, and the probe pointer is the cell inside the same
            // `Arc`. The `Arc` in `self` keeps both alive for as long as the
            // handle is installed (the handle never escapes this struct).
            unsafe {
                HostParallel::new(
                    Arc::as_ptr(&self.shared).cast::<c_void>().cast_mut(),
                    spin_dispatch,
                    core::ptr::from_ref(&self.shared.probe),
                )
            }
        }
    }

    impl Drop for SpinPool {
        fn drop(&mut self) {
            self.shared.stop.store(true, Ordering::Relaxed);
            for h in self.handles.drain(..) {
                let _ = h.join();
            }
        }
    }

    /// Publishes one dispatch and drives it to completion on the pool + caller.
    ///
    /// # Safety
    ///
    /// `host` must be the `*const Shared` produced by [`SpinPool::handle`].
    unsafe fn spin_dispatch(host: *mut c_void, total: usize, body: &(dyn Fn(usize) + Sync)) {
        let shared = unsafe { &*host.cast::<Shared>() };
        let raw = body as *const (dyn Fn(usize) + Sync);
        let [data, vtable]: [usize; 2] = unsafe { core::mem::transmute(raw) };
        shared.worker_helped.store(false, Ordering::Relaxed);
        shared.total.store(total, Ordering::Relaxed);
        shared.cursor.store(0, Ordering::Relaxed);
        shared.done.store(0, Ordering::Relaxed);
        shared.body_data.store(data, Ordering::Relaxed);
        shared.body_vtable.store(vtable, Ordering::Relaxed);
        // Release the body/total stores to the workers, then help drain.
        shared.generation.fetch_add(1, Ordering::Release);
        // SAFETY: we published the body above and block below until every index
        // is done, so it stays valid for the whole call.
        unsafe { shared.drain(total, false) };
        while shared.done.load(Ordering::Acquire) < total {
            std::hint::spin_loop();
        }
        // Latch the probe the honest way: only if a worker (not this calling
        // thread) actually ran a chunk. A pool with no workers can never set
        // this, which is exactly the fact `prefer_host` is trying to learn.
        if shared.worker_helped.load(Ordering::Relaxed) {
            shared
                .probe
                .store(host_parallel::HOST_HELPED, Ordering::Relaxed);
        }
    }

    /// A reproducible non-degenerate input in a range that exercises every
    /// branch of the activation polynomials.
    fn probe(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (i as f32 / 977.0).sin() * 9.0 + (i % 13) as f32 * 1e-6 - 2.0)
            .collect()
    }

    fn pct(sorted: &[Duration], num: usize, den: usize) -> Duration {
        sorted[(sorted.len() * num / den).min(sorted.len() - 1)]
    }

    fn us(d: Duration) -> f64 {
        d.as_secs_f64() * 1e6
    }

    type Kernel = fn(&[f32], &mut [f32]);

    fn kernels() -> [(&'static str, Kernel); 2] {
        [
            ("Sqrt", sqrt_f32_slice as Kernel),
            ("Gelu", erf_gelu_f32_slice as Kernel),
        ]
    }

    /// The three arms at `intra_op = 16`, interleaved per rep.
    #[test]
    #[ignore = "measurement harness; run explicitly with EP_BENCH=1"]
    fn three_arm_intra_op_16() {
        if std::env::var("EP_BENCH").is_err() {
            return;
        }
        const N: usize = 1 << 20; // 1 Mi f32
        const REPS: usize = 201;
        const WARMUP: usize = 25;
        // The modelled intra-op width. Defaults to this box's physical core
        // count (14) rather than the spec's 16, because the stand-in's spinning
        // workers are *real* threads: on a 14-core box, 15 spinners + the caller
        // already oversubscribe, which starves the serial baseline before the
        // rayon arm even runs. Matching the core count gives every arm a clean
        // core and keeps the rayon arm the only one that oversubscribes.
        let intra_op: usize = std::env::var("EP_INTRA_OP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(14);

        // (intra_op - 1) spinning workers + the calling thread == intra_op threads.
        let pool = SpinPool::new(intra_op - 1);
        let host = pool.handle();
        let rayon_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(intra_op)
            .build()
            .expect("rayon pool");

        let x = probe(N);
        let mut out = vec![0.0f32; N];

        println!("\n=== three-arm, intra_op = {intra_op}, N = 1 Mi f32, p50 us (p10..p90) ===");
        println!(
            "host stand-in: {} spinning workers + caller; rayon: {intra_op} threads",
            intra_op - 1
        );
        for (name, kernel) in kernels() {
            // Interleave the arms within one process: each rep samples all
            // three back to back, so a busy neighbour hits every arm equally.
            let arms = ["serial", "rayon split", "host-pool split"];
            let mut samples: [Vec<Duration>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for _ in 0..WARMUP + REPS {
                let mut run_arm = |arm: usize| {
                    let t = Instant::now();
                    match arm {
                        0 => serial_scope(|| kernel(&x, &mut out)),
                        1 => rayon_pool.install(|| kernel(&x, &mut out)),
                        _ => host_parallel::scope(host, || kernel(&x, &mut out)),
                    }
                    t.elapsed()
                };
                for (arm, bucket) in samples.iter_mut().enumerate() {
                    let d = run_arm(arm);
                    bucket.push(d);
                }
            }
            // The host arm must have latched, or its numbers are the rayon
            // fall-through, not the host path.
            assert!(
                host.helped(),
                "{name}: the stand-in host was never seen to help; numbers invalid"
            );
            print!("{name:>5}: ");
            let mut p50s = [0.0f64; 3];
            for (i, arm) in arms.iter().enumerate() {
                let s = &mut samples[i];
                s.drain(..WARMUP);
                s.sort_unstable();
                p50s[i] = us(pct(s, 1, 2));
                print!(
                    "{arm} {:.0} ({:.0}..{:.0})  ",
                    us(pct(s, 1, 2)),
                    us(pct(s, 1, 10)),
                    us(pct(s, 9, 10))
                );
            }
            println!();
            println!(
                "       -> rayon/serial {:.2}x  host/serial {:.2}x  (control: rayon must be > 1x)",
                p50s[1] / p50s[0],
                p50s[2] / p50s[0]
            );
        }
    }

    /// The no-host fall-through on a free machine: rayon split must keep its
    /// large win over serial at `intra_op = 1`. No stand-in pool, so nothing
    /// spins and the machine is the native executor's to use.
    #[test]
    #[ignore = "measurement harness; run explicitly with EP_BENCH=1"]
    fn no_host_fall_through_intra_op_1() {
        if std::env::var("EP_BENCH").is_err() {
            return;
        }
        const REPS: usize = 151;
        const WARMUP: usize = 20;
        println!("\n=== no-host fall-through, free machine, p50 us (p10..p90) ===");
        for n_label in ["1 Mi", "4 Mi"] {
            let n = if n_label == "1 Mi" { 1 << 20 } else { 1 << 22 };
            let x = probe(n);
            let mut out = vec![0.0f32; n];
            for (name, kernel) in kernels() {
                let mut ser = Vec::with_capacity(REPS);
                let mut par = Vec::with_capacity(REPS);
                for r in 0..WARMUP + REPS {
                    let t = Instant::now();
                    serial_scope(|| kernel(&x, &mut out));
                    let ds = t.elapsed();
                    let t = Instant::now();
                    // No host installed and not inside rayon: run_chunked takes
                    // the rayon fall-through on the global pool.
                    kernel(&x, &mut out);
                    let dp = t.elapsed();
                    if r >= WARMUP {
                        ser.push(ds);
                        par.push(dp);
                    }
                }
                ser.sort_unstable();
                par.sort_unstable();
                let (s, prl) = (pct(&ser, 1, 2), pct(&par, 1, 2));
                println!(
                    "{n_label} {name:>5}: serial {:.0}  rayon {:.0}  -> {:.2}x faster",
                    us(s),
                    us(prl),
                    us(s) / us(prl)
                );
            }
        }
    }
}
