//! Native integer GEMM for `QLinearMatMul`, on the operand bytes.
//!
//! # Why this exists
//!
//! `QLinearMatMul`'s MLAS route is a research-build-only path (`--features
//! mlas`). The build this project ships had no integer GEMM at all: it widened
//! **both** operands to `Vec<i32>` per call and ran a scalar rank-1 update. For
//! `1x2048x2048` that is a 16 MiB materialisation of `B` on every call, and the
//! inner loop then streams those 16 MiB once per row of `A` instead of the
//! 4 MiB the weight actually occupies. Measured through an ORT session at one
//! thread, `ours/ORT` was **11.8x at M=1 and 12.0x at M=128** — by a wide margin
//! the largest loss in the matmul family.
//!
//! # What it computes
//!
//! Exactly what the scalar loop computed, which is the zero-point expansion
//!
//! ```text
//! sum_k (a_ik - za_i) * (b_kj - zb_j)
//!   == sum_k (a_ik - za_i) * b_kj  -  zb_j * sum_k (a_ik - za_i)
//! ```
//!
//! an identity over the integers. Every accumulation here is `i32` wrapping
//! arithmetic, i.e. exactly arithmetic mod 2^32, which is **associative and
//! commutative**. Blocking, re-ordering and vectorising the sum therefore
//! cannot change a single output bit, including on overflow — the property the
//! tests in this module assert directly rather than assume.
//!
//! # How it goes fast
//!
//! ARM64 uses a pack-free NEON register tile: up to four rows share each
//! eight-column B load. Tile rows are bounded by rows per worker so reuse
//! does not reduce available parallelism. Single-row and narrow-column work
//! keeps the compiler-vectorized portable route. No dot-product extension or
//! resident packed copy is required; all multiplication accumulates in i32.
//!
//! On x86:
//!
//! `vpmaddwd` (`_mm256_madd_epi16`) multiplies eight *pairs* of `i16` and sums
//! each pair into an `i32`: 16 multiply-accumulates per instruction, against
//! four for the widen-and-`vpmulld` shape LLVM produces from the scalar loop.
//! It is exact here rather than merely close: a centred `a` is in `[-255, 255]`
//! and a raw `b` in `[-128, 255]`, so a product is at most `65025` in magnitude
//! and the pairwise sum at most `130050` — nowhere near `i32` overflow, and
//! `vpmaddwd` does not saturate the way `vpmaddubsw` does. (That saturation is
//! precisely why the MLAS route has to translate operands into the `u8 x u8`
//! domain first; this kernel needs no such translation.)
//!
//! Using it requires `B`'s two `k` neighbours to sit next to each other, which
//! `B[k][n]` row-major does not give, so `B` is packed into 16-column,
//! `k`-pair-interleaved tiles. The pack is SIMD (four instructions per 16
//! columns per `k` pair) and costs about 1% of the GEMM it feeds; it is blocked
//! to a 256 KiB scratch panel that stays in L2 while every row of `A` sweeps
//! it, so `B` is read from memory once rather than once per row.

use rayon::prelude::*;

/// One quantized operand: its dense bytes and whether they are `i8` or `u8`.
#[derive(Clone, Copy)]
pub(crate) struct Operand<'a> {
    pub bytes: &'a [u8],
    pub signed: bool,
}

impl Operand<'_> {
    /// The element at `index`, widened to `i32` in its own sign domain.
    #[inline]
    fn at(&self, index: usize) -> i32 {
        let byte = self.bytes[index];
        if self.signed {
            byte as i8 as i32
        } else {
            i32::from(byte)
        }
    }
}

#[cfg(any(test, target_arch = "x86", target_arch = "x86_64"))]
mod avx2_plan;
#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
use avx2_plan::NC;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use avx2_plan::{KC, MR, NR, SlotIndexing};
use onnx_runtime_ep_api::{EpError, Result, WorkspaceView};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use std::mem::MaybeUninit;
use std::{alloc::Layout, marker::PhantomData};

/// Resolved native backend and scratch facts for one matrix geometry.
/// NEON and portable execution have no packing workspace.
pub(crate) struct Plan {
    m: usize,
    k: usize,
    n: usize,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    avx2: Option<avx2_plan::Plan>,
}

impl Plan {
    pub(crate) fn new(m: usize, k: usize, n: usize) -> Result<Self> {
        for (name, elements) in [
            ("A", m.checked_mul(k)),
            ("B", k.checked_mul(n)),
            ("products", m.checked_mul(n)),
        ] {
            if elements.is_none_or(|elements| elements > isize::MAX as usize) {
                return Err(EpError::KernelFailed(format!(
                    "native QGEMM [{m}, {k}] x [{k}, {n}]: {name} element count exceeds addressable storage; reduce matrix dimensions"
                )));
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let avx2 = if m != 0 && k != 0 && n != 0 && std::arch::is_x86_feature_detected!("avx2") {
            Some(avx2_plan::Plan::new(
                m,
                k,
                n,
                rayon::current_num_threads(),
                fused_max_rows(),
            )?)
        } else {
            None
        };
        Ok(Self {
            m,
            k,
            n,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            avx2,
        })
    }

    pub(crate) fn allocation_layout(&self) -> Layout {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(plan) = &self.avx2 {
            return plan.layout.allocation_layout();
        }
        Layout::new::<()>()
    }

    /// # Safety
    /// The complete operation loan is exclusively live through the returned
    /// bound execution; its region cannot overlap any input, output or other region.
    /// No payload is read and no workspace is written during binding.
    pub(crate) unsafe fn bind<'p, 's>(
        &'p self,
        region: WorkspaceView,
    ) -> Result<BoundPlan<'p, 's>> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(plan) = &self.avx2 {
            plan.validate_pool()?;
            let [pairs, panels] = plan.layout.bind(Some(region))?;
            // SAFETY: the checked nested layout proves both aligned, disjoint
            // exact regions. Caller lends exclusive backing for the operation.
            let pairs = unsafe {
                std::slice::from_raw_parts_mut(
                    pairs.ptr().0.cast::<MaybeUninit<i32>>(),
                    pairs.bytes() / 4,
                )
            };
            let panels = if panels.bytes() == 0 {
                &mut [][..]
            } else {
                unsafe {
                    std::slice::from_raw_parts_mut(
                        panels.ptr().0.cast::<MaybeUninit<i16>>(),
                        panels.bytes() / 2,
                    )
                }
            };
            return Ok(BoundPlan {
                plan: self,
                pairs,
                panels,
                _borrow: PhantomData,
            });
        }
        if region.bytes() != 0 {
            return Err(EpError::KernelFailed(format!(
                "native QGEMM borrowed backend received {} packing bytes; bind its zero-sized planned region",
                region.bytes()
            )));
        }
        Ok(BoundPlan {
            plan: self,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            pairs: &mut [],
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            panels: &mut [],
            _borrow: PhantomData,
        })
    }
}

/// A borrow of one operation's storage, reused serially across batches.
/// Inputs and output products are borrowed only for each run, never retained.
pub(crate) struct BoundPlan<'p, 's> {
    plan: &'p Plan,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pairs: &'s mut [MaybeUninit<i32>],
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    panels: &'s mut [MaybeUninit<i16>],
    _borrow: PhantomData<&'s mut [u8]>,
}

/// Smallest `m * k * n` worth splitting across the pool.
///
/// Inherited unchanged from the scalar loop this replaces: the fork is not free
/// and below this it costs more than the split saves.
const PARALLEL_MIN_WORK: usize = 1 << 16;

/// Rows up to which the pack-free kernel runs, in blocks of [`MR`].
///
/// The pack is not free: it writes `2 * k * n` bytes of widened `B` and then
/// re-reads that panel once per row block, so its traffic is
/// `3 * k * n + ceil(m / MR) * 2 * k * n` against the pack-free path's
/// `ceil(m / MR) * k * n`. What the pack buys back is arithmetic density --
/// its panel is pre-widened and pre-interleaved, so the inner loop is
/// `2 + 4 * R` uops per `R` rows of 32 multiply-accumulates against the
/// pack-free `6 + 4 * R`. Density wins only once the panel is re-read enough
/// times to amortise writing it, which is many row blocks, not one.
///
/// The boundary used to sit at `MR` itself, because the pack-free kernel had no
/// row blocking and physically could not take a fifth row. That put `m = 5` on
/// the packed path with two row blocks and nothing to amortise against, and it
/// measured as a **2.0x cliff** off `m = 4` (0.543 ms -> 1.090 ms) for 25%
/// more arithmetic.
///
/// Where the crossover actually lands was measured, not predicted, at
/// `k = n = 2048` on **one thread** (packed / fused, two repetitions):
///
/// | `m` | 4 | 5 | 6 | 8 | 9 | 10 | 11 | 12 | 16 |
/// |---|---|---|---|---|---|---|---|---|---|
/// | fused speedup | 0.99x | 1.48x | 1.42x | 1.16x | 1.06x | 1.02x | 0.90x | 0.94x | 0.84x |
///
/// `m = 4` is the null control -- the same path in both arms -- so its 0.99x
/// is the one-thread noise floor, about 1.5%.
///
/// So the pack does start repaying itself, at around ten rows. The default is
/// `2 * MR` rather than the last winning row: it is a whole number of row
/// blocks, it captures every unambiguous win, and it leaves the tied region
/// (9, 10) and the losing region (11 and up) on the packed path. An earlier
/// draft defaulted to 16 and **regressed `m = 12` by 6% and `m = 16` by 17%**;
/// the measurement above is what caught it.
///
/// **This bound only applies when the call is not being split**, and that
/// restriction is not a hedge -- it is a measured reversal. Re-run across the
/// pool, the same extension *loses*:
///
/// | `m`, 8 threads | 5 | 8 |
/// |---|---|---|
/// | fused speedup | 0.87x | 0.79x |
///
/// Serially the pack is latency on the critical path, so avoiding it wins.
/// Across the pool every worker has its own issue width but they share one
/// memory system, so what binds is the pack-free path's extra sweep of `B` per
/// row block, and the packed panel -- written once, then re-read from L2 --
/// wins from `MR + 1` up. Hence the `!parallel` term at the call site: above
/// `MR` the right answer is a function of the thread count, not of `m` alone.
///
/// Override with `ONNX_GENAI_CPU_QGEMM_FUSED_ROWS` to A/B the boundary; `0`
/// restores the historical `m <= MR`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn fused_max_rows() -> usize {
    use std::sync::OnceLock;
    static ROWS: OnceLock<usize> = OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("ONNX_GENAI_CPU_QGEMM_FUSED_ROWS")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .map(|rows| if rows == 0 { MR } else { rows })
            .unwrap_or(FUSED_MAX_ROWS)
    })
}

/// Default for [`fused_max_rows`]. See that function for the derivation.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const FUSED_MAX_ROWS: usize = 2 * MR;

/// `products[i][j] += sum_k (a[i][k] - za[i]) * b[k][j] - zb[j] * sum_k (a[i][k] - za[i])`.
///
/// `products` must be `m * n` and is accumulated into, so the caller decides
/// whether it starts zeroed. `a_zero_points` is per row of `A`, `b_zero_points`
/// per column of `B`; both are already widened.
///
/// Deterministic at every thread count: tasks own disjoint column blocks, and
/// within a block the accumulation order is fixed by the blocking constants,
/// not by the pool.
impl BoundPlan<'_, '_> {
    pub(crate) fn run(
        &mut self,
        a: Operand<'_>,
        b: Operand<'_>,
        a_zero_points: &[i32],
        b_zero_points: &[i32],
        products: &mut [i32],
    ) -> Result<()> {
        let (m, k, n) = (self.plan.m, self.plan.k, self.plan.n);
        debug_assert_eq!(products.len(), m * n);
        debug_assert_eq!(a_zero_points.len(), m);
        debug_assert_eq!(b_zero_points.len(), n);
        if m == 0 || n == 0 {
            return Ok(());
        }
        if k == 0 {
            return Ok(());
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(plan) = &self.plan.avx2 {
            // SAFETY: Plan captured the runtime AVX2 capability; bind checked the
            // pool and complete storage. Each batch exclusively borrows its lanes.
            plan.validate_pool()?;
            unsafe {
                accumulate_products_avx2(
                    a,
                    b,
                    a_zero_points,
                    products,
                    plan,
                    self.pairs,
                    self.panels,
                )
            }?;
        } else {
            accumulate_products(a, b, a_zero_points, m, k, n, products);
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        accumulate_products(a, b, a_zero_points, m, k, n, products);

        // The entire column compensation is zero for symmetric weights. Otherwise
        // consume each row's modular sum immediately instead of materializing an
        // m-element buffer. The K order within both reductions stays fixed; their
        // phase ordering is independent arithmetic.
        if b_zero_points.iter().all(|&zero| zero == 0) {
            return Ok(());
        }
        for (row, out) in products.chunks_mut(n).enumerate() {
            let zero = a_zero_points[row];
            let sum = (row * k..row * k + k).fold(0i32, |acc, index| {
                acc.wrapping_add(a.at(index).wrapping_sub(zero))
            });
            if sum == 0 {
                continue;
            }
            for (value, &zero) in out.iter_mut().zip(b_zero_points) {
                *value = value.wrapping_sub(sum.wrapping_mul(zero));
            }
        }
        Ok(())
    }
}

/// The `sum_k (a_ik - za_i) * b_kj` half. Dispatches to the AVX2 kernel when
/// the host has it, or row-reusing NEON on ARM64; otherwise uses the portable loop.
fn accumulate_products(
    a: Operand<'_>,
    b: Operand<'_>,
    a_zero_points: &[i32],
    m: usize,
    k: usize,
    n: usize,
    products: &mut [i32],
) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: the runtime probe establishes NEON availability.
        unsafe { accumulate_products_neon(a, b, a_zero_points, m, k, n, products) };
        return;
    }
    accumulate_products_scalar(a, b, a_zero_points, m, k, n, products);
}

/// Four rows reuse each borrowed eight-byte B load. Accumulators stay in
/// registers across K; no packed weight copy or scratch panel is allocated.
/// Widen B to i32 before multiplying so every signedness and wrapping sum has
/// exactly the portable loop's semantics, without saturating intermediates.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn accumulate_products_neon(
    a: Operand<'_>,
    b: Operand<'_>,
    a_zero_points: &[i32],
    m: usize,
    k: usize,
    n: usize,
    products: &mut [i32],
) {
    use std::arch::aarch64::*;

    let workers = if m * n * k >= PARALLEL_MIN_WORK {
        rayon::current_num_threads()
    } else {
        1
    };
    // Reuse B across rows only when the tile leaves at least one task per
    // worker. A single row has no reuse to amortize the strided tile traversal;
    // the compiler-vectorized contiguous loop is the better route there.
    let rows_per_tile = (m / workers).clamp(1, 4);
    if rows_per_tile == 1 || n < 8 {
        accumulate_products_scalar(a, b, a_zero_points, m, k, n, products);
        return;
    }

    #[target_feature(enable = "neon")]
    unsafe fn tile<const ROWS: usize>(
        a: Operand<'_>,
        b: Operand<'_>,
        a_zero_points: &[i32],
        k: usize,
        n: usize,
        row_start: usize,
        out: &mut [i32],
    ) {
        // Reuse requires at least two rows that actually contribute. Keep
        // the portable loop's zero-activation skip when a tile is empty or
        // has only one active row, rather than scanning B for zero products.
        let contributing = (0..ROWS)
            .filter(|&row| {
                let global = row_start + row;
                (0..k).any(|inner| a.at(global * k + inner) != a_zero_points[global])
            })
            .take(2)
            .count();
        if contributing < 2 {
            let start = row_start * k;
            accumulate_products_scalar(
                Operand {
                    bytes: &a.bytes[start..start + ROWS * k],
                    signed: a.signed,
                },
                b,
                &a_zero_points[row_start..row_start + ROWS],
                ROWS,
                k,
                n,
                out,
            );
            return;
        }
        // SAFETY: called only under the feature proof above. Every vector
        // accesses eight columns within one row; ragged columns are scalar.
        unsafe {
            for col in (0..n / 8 * 8).step_by(8) {
                let mut lo = [vdupq_n_s32(0); 4];
                let mut hi = [vdupq_n_s32(0); 4];
                for row in 0..ROWS {
                    lo[row] = vld1q_s32(out.as_ptr().add(row * n + col));
                    hi[row] = vld1q_s32(out.as_ptr().add(row * n + col + 4));
                }
                for inner in 0..k {
                    let raw = vld1_u8(b.bytes.as_ptr().add(inner * n + col));
                    let wide = if b.signed {
                        vmovl_s8(vreinterpret_s8_u8(raw))
                    } else {
                        vreinterpretq_s16_u16(vmovl_u8(raw))
                    };
                    let bl = vmovl_s16(vget_low_s16(wide));
                    let bh = vmovl_high_s16(wide);
                    for row in 0..ROWS {
                        let global_row = row_start + row;
                        let av = a
                            .at(global_row * k + inner)
                            .wrapping_sub(a_zero_points[global_row]);
                        lo[row] = vmlaq_n_s32(lo[row], bl, av);
                        hi[row] = vmlaq_n_s32(hi[row], bh, av);
                    }
                }
                for row in 0..ROWS {
                    vst1q_s32(out.as_mut_ptr().add(row * n + col), lo[row]);
                    vst1q_s32(out.as_mut_ptr().add(row * n + col + 4), hi[row]);
                }
            }
            for row in 0..ROWS {
                let global_row = row_start + row;
                for col in n / 8 * 8..n {
                    let mut acc = out[row * n + col];
                    for inner in 0..k {
                        let av = a
                            .at(global_row * k + inner)
                            .wrapping_sub(a_zero_points[global_row]);
                        acc = acc.wrapping_add(av.wrapping_mul(b.at(inner * n + col)));
                    }
                    out[row * n + col] = acc;
                }
            }
        }
    }
    // SAFETY: NEON is established by this function's caller; chunks below
    // contain one through four complete output rows.
    let block = |row_start: usize, out: &mut [i32]| unsafe {
        match out.len() / n {
            1 => tile::<1>(a, b, a_zero_points, k, n, row_start, out),
            2 => tile::<2>(a, b, a_zero_points, k, n, row_start, out),
            3 => tile::<3>(a, b, a_zero_points, k, n, row_start, out),
            4 => tile::<4>(a, b, a_zero_points, k, n, row_start, out),
            _ => unreachable!(),
        }
    };
    if workers > 1 {
        products
            .par_chunks_mut(rows_per_tile * n)
            .enumerate()
            .for_each(|(index, out)| block(index * rows_per_tile, out));
    } else {
        for (index, out) in products.chunks_mut(rows_per_tile * n).enumerate() {
            block(index * rows_per_tile, out);
        }
    }
}

/// Portable reference: the loop shape this module replaces, on bytes instead of
/// widened `i32`. Also the oracle both SIMD kernels are proven bit-equal against.
fn accumulate_products_scalar(
    a: Operand<'_>,
    b: Operand<'_>,
    a_zero_points: &[i32],
    m: usize,
    k: usize,
    n: usize,
    products: &mut [i32],
) {
    let row_work = |row: usize, out: &mut [i32]| {
        let zero = a_zero_points[row];
        for inner in 0..k {
            let centered = a.at(row * k + inner).wrapping_sub(zero);
            if centered == 0 {
                continue;
            }
            let base = inner * n;
            for (value, column) in out.iter_mut().zip(0..n) {
                *value = value.wrapping_add(centered.wrapping_mul(b.at(base + column)));
            }
        }
    };
    if m <= 1 || rayon::current_num_threads() <= 1 || m * n * k < PARALLEL_MIN_WORK {
        for (row, out) in products.chunks_mut(n).enumerate() {
            row_work(row, out);
        }
    } else {
        products
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(row, out)| row_work(row, out));
    }
}

/// `products` as a pointer that the block tasks may share.
///
/// A task owns the rectangle `[m0, m0 + mc) x [n0, n0 + nc)` and writes nothing
/// outside it. Column starts are multiples of `block_width` and row starts are
/// multiples of `block_height`, with `nc <= block_width` and `mc <=
/// block_height`, so the rectangles tile the output and no two tasks address
/// the same `i32`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
struct ProductsPtr(*mut i32);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl ProductsPtr {
    /// # Safety
    ///
    /// `offset` must be within the `products` slice this was built from.
    ///
    /// Taking the pointer through a method rather than reading `.0` also keeps
    /// closure capture on the whole struct, which is what carries `Send`.
    #[inline]
    unsafe fn at(&self, offset: usize) -> *mut i32 {
        // SAFETY: the caller keeps `offset` in bounds.
        unsafe { self.0.add(offset) }
    }
}
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
// SAFETY: the pointer is only ever offset into disjoint column ranges by the
// task that owns them; see `accumulate_products_avx2`.
unsafe impl Send for ProductsPtr {}
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
// SAFETY: as above.
unsafe impl Sync for ProductsPtr {}

/// AVX2 driver: pack `B` panel by panel, sweep `A` over each packed panel.
///
/// # Safety
///
/// The host must support AVX2. Operand/zero-point/product extents match the
/// checked plan. Pair and panel storage are its complete, disjoint exclusive
/// regions, and the prepared pool width is current. No callback may reenter
/// scheduling while it holds a worker slot.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_products_avx2(
    a: Operand<'_>,
    b: Operand<'_>,
    a_zero_points: &[i32],
    products: &mut [i32],
    plan: &avx2_plan::Plan,
    pair_storage: &mut [MaybeUninit<i32>],
    panels: &mut [MaybeUninit<i16>],
) -> Result<()> {
    let (m, k, n) = (plan.m, plan.k, plan.n);
    // `A` centred and paired along `k`, once for the whole call: lane `p` of
    // row `i` holds `(a[i][2p] - za_i, a[i][2p+1] - za_i)` as two `i16` in one
    // `i32`, which is what `vpbroadcastd` + `vpmaddwd` consume. `2 * m * k`
    // bytes, against the `4 * k * n` this kernel stops materialising.
    let pairs = plan.pairs;
    for row in 0..m {
        let zero = a_zero_points[row];
        for pair in 0..pairs {
            let lo = a.at(row * k + 2 * pair).wrapping_sub(zero);
            let hi = if 2 * pair + 1 < k {
                a.at(row * k + 2 * pair + 1).wrapping_sub(zero)
            } else {
                0
            };
            pair_storage[row * pairs + pair]
                .write(((lo as u16 as u32) | ((hi as u16 as u32) << 16)) as i32);
        }
    }

    // SAFETY: every exact pair was initialized above before shared consumers.
    let a_pairs = unsafe {
        std::slice::from_raw_parts(pair_storage.as_ptr().cast::<i32>(), pair_storage.len())
    };
    let (fused, block_width, column_blocks, block_height, blocks) = (
        plan.fused,
        plan.block_width,
        plan.column_blocks,
        plan.block_height,
        plan.blocks,
    );
    let slots = crate::scoped_scratch::ScratchSlots::new(
        "native QGEMM AVX2 panels",
        panels,
        plan.panel_width,
        plan.slots,
    )?;
    let base = ProductsPtr(products.as_mut_ptr());
    let run_block = |block: usize| {
        let n0 = (block % column_blocks) * block_width;
        let nc = block_width.min(n - n0);
        let m0 = (block / column_blocks) * block_height;
        if m0 >= m {
            return;
        }
        let mc = block_height.min(m - m0);
        if fused {
            // SAFETY: AVX2 is guaranteed by the caller. The kernel reads
            // `b[row * n + n0 .. + nc]` for `row < k` and `a_pairs[r * pairs +
            // p]` for `r < rows <= MR` and `p < pairs`, both offset to this row
            // group, and writes `products[(m0 + r) * n + n0 .. + nc]`, which is
            // this task's column block and no other row group's rows.
            //
            // The tile count per row falls as the row count rises so that the
            // `2 * R * T` accumulators keep fitting the register file.
            let mut row = 0;
            while row < mc {
                let rows = MR.min(mc - row);
                unsafe {
                    let a_pairs = a_pairs.as_ptr().add((m0 + row) * pairs);
                    let out = base.at((m0 + row) * n + n0);
                    match (rows, b.signed) {
                        (1, false) => {
                            accumulate_fused::<1, 4, false>(b, a_pairs, pairs, n, n0, nc, k, out)
                        }
                        (1, true) => {
                            accumulate_fused::<1, 4, true>(b, a_pairs, pairs, n, n0, nc, k, out)
                        }
                        (2, false) => {
                            accumulate_fused::<2, 2, false>(b, a_pairs, pairs, n, n0, nc, k, out)
                        }
                        (2, true) => {
                            accumulate_fused::<2, 2, true>(b, a_pairs, pairs, n, n0, nc, k, out)
                        }
                        (3, false) => {
                            accumulate_fused::<3, 1, false>(b, a_pairs, pairs, n, n0, nc, k, out)
                        }
                        (3, true) => {
                            accumulate_fused::<3, 1, true>(b, a_pairs, pairs, n, n0, nc, k, out)
                        }
                        (_, false) => {
                            accumulate_fused::<4, 1, false>(b, a_pairs, pairs, n, n0, nc, k, out)
                        }
                        (_, true) => {
                            accumulate_fused::<4, 1, true>(b, a_pairs, pairs, n, n0, nc, k, out)
                        }
                    }
                }
                row += MR;
            }
            return;
        }
        // One bounded slot per live callback, reused across every `k` block: `KC/2` pairs of
        // `NC` columns is 256 KiB, which stays in L2 while `A` sweeps it.
        let tiles = nc.div_ceil(NR);
        let index = plan.slot_index(block);
        // SAFETY: Serial callbacks are sequential; Task uses unique block IDs;
        // Worker uses the actual worker ID. No pack/compute callback can yield
        // to nested Rayon or user work while holding this slot. The blocking
        // iterator joins every callback before these borrowed panels retire.
        let compute = |panel: &mut [MaybeUninit<i16>]| {
            let mut k0 = 0;
            while k0 < k {
                let kc = KC.min(k - k0);
                let panel_pairs = kc.div_ceil(2);
                // SAFETY: AVX2 is guaranteed by the caller. `panel` is sized for
                // `KC/2 >= panel_pairs` pairs of `tiles * NR` columns, and the pack
                // reads `b[(k0 + row) * n + n0 + column]` only for `row < kc` and
                // `column < nc`, both in bounds.
                unsafe {
                    if b.signed {
                        pack_panel::<true>(b, panel, n, n0, nc, k0, kc, tiles);
                    } else {
                        pack_panel::<false>(b, panel, n, n0, nc, k0, kc, tiles);
                    }
                };
                let mut r0 = m0;
                while r0 < m0 + mc {
                    let rows = MR.min(m0 + mc - r0);
                    for tile in 0..tiles {
                        let c0 = n0 + tile * NR;
                        // From `nc`, as in `pack_panel`, so a `block_width` that is
                        // not a multiple of `NR` cannot make the two disagree.
                        let width = NR.min(nc - tile * NR);
                        // SAFETY: AVX2 as above. The tile reads `panel_pairs`
                        // pairs from tile `tile`, which `pack_panel` just wrote,
                        // and `a_pairs[(r0 + r) * pairs + p]` for `r < rows <= MR`
                        // and `p < panel_pairs`, in bounds because `k0 / 2 +
                        // panel_pairs <= pairs`. It writes `products[(r0 + r) * n +
                        // c0 .. + width]`, which lies inside this task's column
                        // block and inside `products`.
                        unsafe {
                            accumulate_tile(
                                panel.as_ptr().add(tile * (KC / 2) * NR * 2).cast::<i16>(),
                                a_pairs.as_ptr().add(r0 * pairs + k0 / 2),
                                pairs,
                                panel_pairs,
                                rows,
                                width,
                                base.at(r0 * n + c0),
                                n,
                            );
                        }
                    }
                    r0 += MR;
                }
                k0 += KC;
            }
        };
        unsafe { slots.with_slot(index, compute) };
    };

    if matches!(plan.indexing, SlotIndexing::Serial) {
        for block in 0..blocks {
            run_block(block);
        }
    } else {
        (0..blocks).into_par_iter().for_each(run_block);
    }
    Ok(())
}

/// Packs `B[k0..k0+kc][n0..n0+nc]` into `k`-pair-interleaved 16-column tiles.
///
/// Tile `t`, pair `p` occupies `panel[t * (KC/2) * NR * 2 + p * 32 ..][..32]`
/// as `(b[2p][c], b[2p+1][c])` for the tile's 16 columns in order. Missing
/// columns and a missing odd `k` partner are packed as zero, which contributes
/// a zero product rather than a special case in the inner loop.
///
/// # Safety
///
/// AVX2 required. `panel` must hold `tiles * (KC/2) * NR * 2` slots, and
/// `b` must address `(k0 + kc) * n` elements. No initialized i16 is assumed:
/// every consumed pair of 32 elements is written, including odd-K and column
/// padding, before its raw pointer is given to the microkernel. KC padding
/// outside those pairs is not initialized and must never be read.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_panel<const SIGNED: bool>(
    b: Operand<'_>,
    panel: &mut [MaybeUninit<i16>],
    n: usize,
    n0: usize,
    nc: usize,
    k0: usize,
    kc: usize,
    tiles: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    unsafe {
        for tile in 0..tiles {
            let c0 = tile * NR;
            let width = NR.min(nc - c0);
            let out = panel.as_mut_ptr().add(tile * (KC / 2) * NR * 2);
            let mut pair = 0;
            while 2 * pair < kc {
                let dst = out.add(pair * NR * 2);
                if width == NR {
                    let lo_row = b.bytes.as_ptr().add((k0 + 2 * pair) * n + n0 + c0);
                    let w0 = widen16::<SIGNED>(lo_row);
                    let w1 = if 2 * pair + 1 < kc {
                        widen16::<SIGNED>(lo_row.add(n))
                    } else {
                        _mm256_setzero_si256()
                    };
                    // `vpmovzx` leaves the 16 columns as four qwords
                    // `c0-3 | c4-7 | c8-11 | c12-15`, and `vpunpck*wd`
                    // interleaves *within* each 128-bit lane. Swapping the two
                    // middle qwords first makes `unpacklo` yield columns 0-7
                    // and `unpackhi` columns 8-15, both in order, so a lane of
                    // the accumulator maps to one column with no final permute.
                    let w0 = _mm256_permute4x64_epi64(w0, 0b1101_1000);
                    let w1 = _mm256_permute4x64_epi64(w1, 0b1101_1000);
                    _mm256_storeu_si256(dst.cast(), _mm256_unpacklo_epi16(w0, w1));
                    _mm256_storeu_si256(dst.add(16).cast(), _mm256_unpackhi_epi16(w0, w1));
                } else {
                    for column in 0..NR {
                        let (lo, hi) = if column < width {
                            let index = (k0 + 2 * pair) * n + n0 + c0 + column;
                            let lo = b.at(index) as i16;
                            let hi = if 2 * pair + 1 < kc {
                                b.at(index + n) as i16
                            } else {
                                0
                            };
                            (lo, hi)
                        } else {
                            (0, 0)
                        };
                        dst.add(column * 2).write(MaybeUninit::new(lo));
                        dst.add(column * 2 + 1).write(MaybeUninit::new(hi));
                    }
                }
                pair += 1;
            }
        }
    }
}

/// The pack-free kernel for `m <= MR`: interleaves `B`'s `k` pairs in registers
/// and feeds them straight to `vpmaddwd`.
///
/// `R` is the row count and `T` the number of 16-column tiles held in
/// registers, chosen by the caller so `2 * R * T` accumulators fit the sixteen
/// architectural `ymm` registers.
///
/// Two things keep this near the memory bound rather than the issue bound.
/// First the accumulators stay in registers for a whole `k` block, so the only
/// traffic in the inner loop is `B` itself. Second the column permutation
/// `vpunpck*wd` implies is *not* undone per iteration: the accumulators are
/// simply held in the permuted order `c0-3 c8-11 | c4-7 c12-15` and put back in
/// order once, when the block is flushed. That removes two `vperm` from every
/// sixteen columns of every `k` pair and leaves eight instructions per
/// thirty-two multiply-accumulates.
///
/// `B` is walked down a fixed column strip, so a `k` block's footprint is
/// `FUSED_KC` cache lines -- L1-resident -- and every line is read once.
///
/// # Safety
///
/// AVX2 required. `b` must address `k * n` bytes; `a_pairs` must address `R`
/// rows of `ceil(k/2)` `i32` at stride `pairs`; `out` must address `R` rows of
/// at least `column + 16 * T` `i32` at stride `n`, and this call writes only
/// `out[r * n + column .. + 16 * T]` for `r < R`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn fused_strip<const R: usize, const T: usize, const SIGNED: bool>(
    b: Operand<'_>,
    a_pairs: *const i32,
    pairs: usize,
    n: usize,
    column: usize,
    k0: usize,
    kc: usize,
    k: usize,
    out: *mut i32,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    unsafe {
        let mut acc = [[[_mm256_setzero_si256(); 2]; T]; R];
        let rows = b.bytes.as_ptr().add(k0 * n + column);
        for pair in 0..kc.div_ceil(2) {
            let lo_row = rows.add(2 * pair * n);
            let has_hi = k0 + 2 * pair + 1 < k;
            let mut av = [_mm256_setzero_si256(); R];
            for (row, av) in av.iter_mut().enumerate() {
                *av = _mm256_set1_epi32(*a_pairs.add(row * pairs + k0 / 2 + pair));
            }
            for tile in 0..T {
                let w0 = widen16::<SIGNED>(lo_row.add(tile * NR));
                let w1 = if has_hi {
                    widen16::<SIGNED>(lo_row.add(n + tile * NR))
                } else {
                    _mm256_setzero_si256()
                };
                let lo = _mm256_unpacklo_epi16(w0, w1);
                let hi = _mm256_unpackhi_epi16(w0, w1);
                for (av, acc) in av.iter().zip(acc.iter_mut()) {
                    acc[tile][0] = _mm256_add_epi32(acc[tile][0], _mm256_madd_epi16(*av, lo));
                    acc[tile][1] = _mm256_add_epi32(acc[tile][1], _mm256_madd_epi16(*av, hi));
                }
            }
        }
        // `vpunpcklwd` pairs the low four `i16` of *each* 128-bit lane, so the
        // first accumulator holds columns 0-3 and 8-11 and the second 4-7 and
        // 12-15. One `vperm2i128` each puts them back in order.
        for (row, acc) in acc.iter().enumerate() {
            for (tile, acc) in acc.iter().enumerate() {
                let dst = out.add(row * n + tile * NR);
                let low = _mm256_permute2x128_si256(acc[0], acc[1], 0x20);
                let high = _mm256_permute2x128_si256(acc[0], acc[1], 0x31);
                _mm256_storeu_si256(
                    dst.cast(),
                    _mm256_add_epi32(_mm256_loadu_si256(dst.cast()), low),
                );
                _mm256_storeu_si256(
                    dst.add(8).cast(),
                    _mm256_add_epi32(_mm256_loadu_si256(dst.add(8).cast()), high),
                );
            }
        }
    }
}

/// `k` rows a [`fused_strip`] call holds accumulators across. Even, so `k`
/// pairs never straddle two blocks. At 256 a strip's footprint is 256 cache
/// lines, which stays in L1 while the neighbouring strips of the same block are
/// walked.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const FUSED_KC: usize = 256;

/// Drives [`fused_strip`] across a column block: the widest strip the register
/// file allows, then a single tile, then a scalar remainder.
///
/// # Safety
///
/// AVX2 required. `b` must address `k * n` bytes, `a_pairs` `R` rows of
/// `ceil(k/2)` `i32` at stride `pairs`, and `out` `R` rows of `nc` `i32` at
/// stride `n`; only those are written.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_fused<const R: usize, const T: usize, const SIGNED: bool>(
    b: Operand<'_>,
    a_pairs: *const i32,
    pairs: usize,
    n: usize,
    n0: usize,
    nc: usize,
    k: usize,
    out: *mut i32,
) {
    unsafe {
        let mut k0 = 0;
        while k0 < k {
            let kc = FUSED_KC.min(k - k0);
            let mut column = 0;
            while column + NR * T <= nc {
                fused_strip::<R, T, SIGNED>(
                    b,
                    a_pairs,
                    pairs,
                    n,
                    n0 + column,
                    k0,
                    kc,
                    k,
                    out.add(column),
                );
                column += NR * T;
            }
            while column + NR <= nc {
                fused_strip::<R, 1, SIGNED>(
                    b,
                    a_pairs,
                    pairs,
                    n,
                    n0 + column,
                    k0,
                    kc,
                    k,
                    out.add(column),
                );
                column += NR;
            }
            // Fewer than sixteen columns left. A vector strip would have to
            // mask both the `B` load and the accumulator store, so the plain
            // loop is both simpler and, over at most fifteen columns, no
            // slower.
            for pair in 0..kc.div_ceil(2) {
                let index = (k0 + 2 * pair) * n + n0;
                let has_hi = k0 + 2 * pair + 1 < k;
                for (row, column) in (0..R).flat_map(|row| (column..nc).map(move |c| (row, c))) {
                    let packed = *a_pairs.add(row * pairs + k0 / 2 + pair) as u32;
                    let left = i32::from(packed as u16 as i16);
                    let right = i32::from((packed >> 16) as u16 as i16);
                    let mut sum = left.wrapping_mul(b.at(index + column));
                    if has_hi {
                        sum = sum.wrapping_add(right.wrapping_mul(b.at(index + n + column)));
                    }
                    let dst = out.add(row * n + column);
                    *dst = (*dst).wrapping_add(sum);
                }
            }
            k0 += FUSED_KC;
        }
    }
}

/// Sixteen operand bytes widened to `i16`, in the operand's own sign domain.
///
/// # Safety
///
/// AVX2 required; `src` must address 16 readable bytes.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn widen16<const SIGNED: bool>(src: *const u8) -> std::arch::x86_64::__m256i {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    unsafe {
        let raw = _mm_loadu_si128(src.cast());
        if SIGNED {
            _mm256_cvtepi8_epi16(raw)
        } else {
            _mm256_cvtepu8_epi16(raw)
        }
    }
}

/// Accumulates one `rows x width` register tile over `panel_pairs` `k` pairs.
///
/// # Safety
///
/// AVX2 required. `panel` must address `panel_pairs * 32` `i16`; `a_pairs` must
/// address `rows` rows of at least `panel_pairs` `i32` at stride `a_stride`;
/// `out` must address `rows` rows of at least `width` `i32` at stride
/// `out_stride`, and this call writes only those.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_tile(
    panel: *const i16,
    a_pairs: *const i32,
    a_stride: usize,
    panel_pairs: usize,
    rows: usize,
    width: usize,
    out: *mut i32,
    out_stride: usize,
) {
    unsafe {
        match rows {
            1 => tile::<1>(
                panel,
                a_pairs,
                a_stride,
                panel_pairs,
                width,
                out,
                out_stride,
            ),
            2 => tile::<2>(
                panel,
                a_pairs,
                a_stride,
                panel_pairs,
                width,
                out,
                out_stride,
            ),
            3 => tile::<3>(
                panel,
                a_pairs,
                a_stride,
                panel_pairs,
                width,
                out,
                out_stride,
            ),
            _ => tile::<4>(
                panel,
                a_pairs,
                a_stride,
                panel_pairs,
                width,
                out,
                out_stride,
            ),
        }
    }
}

/// The `R x 16` microkernel. See [`accumulate_tile`] for the safety contract.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn tile<const R: usize>(
    panel: *const i16,
    a_pairs: *const i32,
    a_stride: usize,
    panel_pairs: usize,
    width: usize,
    out: *mut i32,
    out_stride: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    unsafe {
        let mut acc = [[_mm256_setzero_si256(); 2]; R];
        for pair in 0..panel_pairs {
            let base = panel.add(pair * NR * 2);
            let b0 = _mm256_loadu_si256(base.cast());
            let b1 = _mm256_loadu_si256(base.add(16).cast());
            for (row, acc) in acc.iter_mut().enumerate() {
                let av = _mm256_set1_epi32(*a_pairs.add(row * a_stride + pair));
                acc[0] = _mm256_add_epi32(acc[0], _mm256_madd_epi16(av, b0));
                acc[1] = _mm256_add_epi32(acc[1], _mm256_madd_epi16(av, b1));
            }
        }
        if width == NR {
            for (row, acc) in acc.iter().enumerate() {
                let dst = out.add(row * out_stride);
                _mm256_storeu_si256(
                    dst.cast(),
                    _mm256_add_epi32(_mm256_loadu_si256(dst.cast()), acc[0]),
                );
                _mm256_storeu_si256(
                    dst.add(8).cast(),
                    _mm256_add_epi32(_mm256_loadu_si256(dst.add(8).cast()), acc[1]),
                );
            }
        } else {
            // Ragged right edge: the tile computed 16 columns because the panel
            // was zero-padded to 16, but only `width` of them exist in the
            // output.
            let mut lanes = [0i32; NR];
            for (row, acc) in acc.iter().enumerate() {
                _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc[0]);
                _mm256_storeu_si256(lanes.as_mut_ptr().add(8).cast(), acc[1]);
                let dst = out.add(row * out_stride);
                for (column, lane) in lanes.iter().enumerate().take(width) {
                    *dst.add(column) = (*dst.add(column)).wrapping_add(*lane);
                }
            }
        }
    }
}

#[cfg(test)]
fn qgemm_prepared(
    a: Operand<'_>,
    b: Operand<'_>,
    az: &[i32],
    bz: &[i32],
    m: usize,
    k: usize,
    n: usize,
    products: &mut [i32],
) {
    let plan = Plan::new(m, k, n).unwrap();
    let mut backing = vec![0u128; plan.allocation_layout().size().div_ceil(16)];
    let view = WorkspaceView::new(
        onnx_runtime_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
        plan.allocation_layout().size(),
    );
    // SAFETY: this test owns the aligned backing until the blocking call returns.
    let mut bound = unsafe { plan.bind(view) }.unwrap();
    bound.run(a, b, az, bz, products).unwrap();
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
fn avx2_accumulate_prepared(
    a: Operand<'_>,
    b: Operand<'_>,
    az: &[i32],
    m: usize,
    k: usize,
    n: usize,
    products: &mut [i32],
) {
    let plan = Plan::new(m, k, n).unwrap();
    assert!(
        plan.avx2.is_some(),
        "this oracle must execute the AVX2 backend"
    );
    let mut backing = vec![0u128; plan.allocation_layout().size().div_ceil(16)];
    let view = WorkspaceView::new(
        onnx_runtime_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
        plan.allocation_layout().size(),
    );
    // SAFETY: this fixture exclusively owns the aligned admitted backing.
    let mut bound = unsafe { plan.bind(view) }.unwrap();
    bound.run(a, b, az, &vec![0; n], products).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition, written the slowest and most obvious way there is.
    fn oracle(
        a: Operand<'_>,
        b: Operand<'_>,
        a_zero_points: &[i32],
        b_zero_points: &[i32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<i32> {
        let mut out = vec![0i32; m * n];
        for row in 0..m {
            for column in 0..n {
                let mut acc = 0i32;
                for inner in 0..k {
                    let left = a.at(row * k + inner).wrapping_sub(a_zero_points[row]);
                    let right = b.at(inner * n + column).wrapping_sub(b_zero_points[column]);
                    acc = acc.wrapping_add(left.wrapping_mul(right));
                }
                out[row * n + column] = acc;
            }
        }
        out
    }

    fn bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                (state >> 33) as u8
            })
            .collect()
    }

    fn zero_points(len: usize, signed: bool, seed: u64) -> Vec<i32> {
        bytes(len, seed)
            .into_iter()
            .map(|byte| {
                if signed {
                    byte as i8 as i32
                } else {
                    i32::from(byte)
                }
            })
            .collect()
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn avx2_pack_writes_every_loaded_pair_and_preserves_unused_padding() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            eprintln!("SKIPPED: actual AVX2 pack execution requires AVX2");
            return;
        }
        for k in [1usize, 511, 512, 513] {
            for n in [1usize, 15, 16, 17, 255, 256, 257] {
                for signed in [false, true] {
                    let source = bytes(k * n, 0xb7c3_129d);
                    let b = Operand {
                        bytes: &source,
                        signed,
                    };
                    let capacity = (KC / 2) * n.min(NC).div_ceil(NR) * NR * 2;
                    let mut storage = vec![MaybeUninit::<i16>::uninit(); capacity + 16];
                    storage[capacity..].fill(MaybeUninit::new(0x6d6d));
                    for dirty in [false, true] {
                        if dirty {
                            storage[..capacity].fill(MaybeUninit::new(0x2b2b));
                        }
                        for k0 in (0..k).step_by(KC) {
                            let kc = KC.min(k - k0);
                            for n0 in (0..n).step_by(NC) {
                                let nc = NC.min(n - n0);
                                let tiles = nc.div_ceil(NR);
                                // SAFETY: host AVX2 probe and complete planned panel capacity.
                                unsafe {
                                    if signed {
                                        pack_panel::<true>(
                                            b,
                                            &mut storage[..capacity],
                                            n,
                                            n0,
                                            nc,
                                            k0,
                                            kc,
                                            tiles,
                                        )
                                    } else {
                                        pack_panel::<false>(
                                            b,
                                            &mut storage[..capacity],
                                            n,
                                            n0,
                                            nc,
                                            k0,
                                            kc,
                                            tiles,
                                        )
                                    }
                                };
                                for tile in 0..tiles {
                                    for pair in 0..kc.div_ceil(2) {
                                        for col in 0..NR {
                                            for partner in 0..2 {
                                                let row = 2 * pair + partner;
                                                let column = tile * NR + col;
                                                let expected = if row < kc && column < nc {
                                                    b.at((k0 + row) * n + n0 + column) as i16
                                                } else {
                                                    0
                                                };
                                                let index = tile * (KC / 2) * NR * 2
                                                    + pair * NR * 2
                                                    + col * 2
                                                    + partner;
                                                // SAFETY: precisely the 32-element pair that pack
                                                // just wrote and the microkernel subsequently loads.
                                                assert_eq!(
                                                    unsafe { storage[index].assume_init() },
                                                    expected,
                                                    "K={k} N={n} tile={tile} pair={pair} dirty={dirty}"
                                                );
                                            }
                                        }
                                    }
                                }
                                assert!(
                                    storage[capacity..]
                                        .iter()
                                        .all(|v| unsafe { v.assume_init() } == 0x6d6d)
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn avx2_bound_loan_reuses_uninitialized_and_dirty_panels_across_batches() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            eprintln!("SKIPPED: actual bound AVX2 execution requires AVX2");
            return;
        }
        for (workers, k, n, mode) in [
            (1, 1, 17, SlotIndexing::Serial),
            (1, 513, 17, SlotIndexing::Serial),
            (8, 513, 17, SlotIndexing::Task),
            (4, 513, 257, SlotIndexing::Worker),
        ] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            pool.install(|| {
                let m=12;
                let plan=Plan::new(m,k,n).unwrap();
                let avx2=plan.avx2.as_ref().expect("must execute AVX2");
                assert!(!avx2.fused,"this packed-panel test requires the default fused-row threshold; unset ONNX_GENAI_CPU_QGEMM_FUSED_ROWS");
                assert_eq!(avx2.indexing,mode);
                let len=plan.allocation_layout().size();let words=len.div_ceil(16);
                let mut backing=vec![MaybeUninit::<u128>::uninit();words+2];
                backing[words..].fill(MaybeUninit::new(u128::MAX));
                let view=WorkspaceView::new(onnx_runtime_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),len);
                // SAFETY: this fixture exclusively owns aligned storage through all batches.
                {
                let mut bound=unsafe{plan.bind(view)}.unwrap();
                let mut a=bytes(m*k,0x1357_2468);let mut b=bytes(k*n,0xabcd_3421);
                for batch in 0..4 {
                    a.iter_mut().for_each(|v|*v=v.wrapping_add(17));
                    b.iter_mut().for_each(|v|*v=v.wrapping_add(29));
                    for (a_signed,b_signed) in [(false,false),(false,true),(true,false),(true,true)] {
                        let a=Operand{bytes:&a,signed:a_signed};let b=Operand{bytes:&b,signed:b_signed};
                        let az=zero_points(m,a_signed,0x5342_1fff);let bz=zero_points(n,b_signed,0x6677_1122);
                        let expected=oracle(a,b,&az,&bz,m,k,n);
                        let seed=i32::MAX.wrapping_sub(batch);
                        let mut products=vec![seed;m*n];
                        bound.run(a,b,&az,&bz,&mut products).unwrap();
                        assert_eq!(products,expected.into_iter().map(|v|v.wrapping_add(seed)).collect::<Vec<_>>());
                    }
                }
                }
                assert!(backing[words..].iter().all(|v|unsafe{v.assume_init()}==u128::MAX));
            });
        }
    }

    /// `qgemm` with SIMD dispatch forced off, so the portable path is covered
    /// even on a host with AVX2 or NEON.
    fn portable(
        a: Operand<'_>,
        b: Operand<'_>,
        a_zero_points: &[i32],
        b_zero_points: &[i32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<i32> {
        let mut out = vec![0i32; m * n];
        accumulate_products_scalar(a, b, a_zero_points, m, k, n, &mut out);
        for (row, chunk) in out.chunks_mut(n).enumerate() {
            let sum = (0..k).fold(0i32, |acc, inner| {
                acc.wrapping_add(a.at(row * k + inner).wrapping_sub(a_zero_points[row]))
            });
            for (value, &zero) in chunk.iter_mut().zip(b_zero_points) {
                *value = value.wrapping_sub(sum.wrapping_mul(zero));
            }
        }
        out
    }

    fn check(m: usize, k: usize, n: usize, a_signed: bool, b_signed: bool) {
        let a_bytes = bytes(m * k, 0x51ed_2701 ^ (m as u64));
        let b_bytes = bytes(k * n, 0x9e37_79b9 ^ (n as u64));
        let a = Operand {
            bytes: &a_bytes,
            signed: a_signed,
        };
        let b = Operand {
            bytes: &b_bytes,
            signed: b_signed,
        };
        let az = zero_points(m, a_signed, 0x1234_5677);
        let bz = zero_points(n, b_signed, 0x7654_3210);

        let expect = oracle(a, b, &az, &bz, m, k, n);
        let mut got = vec![0i32; m * n];
        qgemm_prepared(a, b, &az, &bz, m, k, n, &mut got);
        let label = format!("{m}x{k}x{n} a_signed={a_signed} b_signed={b_signed}");
        assert_eq!(got, expect, "{label}: qgemm disagrees with the oracle");
        assert_eq!(
            portable(a, b, &az, &bz, m, k, n),
            expect,
            "{label}: the portable arm disagrees with the oracle"
        );
    }

    #[test]
    fn matches_the_integer_oracle_across_shapes_and_signedness() {
        for &(m, k, n) in &[
            (1usize, 1usize, 1usize),
            (1, 3, 5),
            (1, 2048, 33),
            (1, 600, 200),
            (1, 513, 64),
            (2, 7, 16),
            (2, 300, 100),
            (3, 65, 17),
            (3, 257, 79),
            (4, 64, 64),
            (4, 259, 143),
            (5, 33, 47),
            (7, 129, 131),
            (8, 512, 256),
            (17, 31, 15),
            (33, 8, 259),
        ] {
            for a_signed in [false, true] {
                for b_signed in [false, true] {
                    check(m, k, n, a_signed, b_signed);
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_tiles_match_portable_with_ragged_rows_columns_and_seeded_accumulators() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        for m in 1..=9 {
            for n in 1..=19 {
                for k in [0, 1, 3, 33] {
                    let a_bytes = bytes(m * k, 7);
                    let b_bytes = bytes(k * n, 13);
                    for a_signed in [false, true] {
                        for b_signed in [false, true] {
                            let a = Operand {
                                bytes: &a_bytes,
                                signed: a_signed,
                            };
                            let b = Operand {
                                bytes: &b_bytes,
                                signed: b_signed,
                            };
                            // Arbitrary i32 zero points also prove no accidental
                            // narrowing of the centered activation in SIMD.
                            let az: Vec<_> = (0..m)
                                .map(|r| [i32::MIN, i32::MAX, -128, 255][r % 4])
                                .collect();
                            let mut expected = vec![i32::MAX - 17; m * n];
                            let mut actual = expected.clone();
                            pool.install(|| {
                                accumulate_products_scalar(a, b, &az, m, k, n, &mut expected);
                                // SAFETY: host NEON probe above; all operand and
                                // accumulator slices have the declared extents.
                                unsafe {
                                    accumulate_products_neon(a, b, &az, m, k, n, &mut actual)
                                };
                            });
                            assert_eq!(
                                actual, expected,
                                "{m}x{k}x{n}, signed={a_signed}/{b_signed}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_preserves_zero_activation_rows_and_existing_output() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let (m, k, n) = (9, 67, 23);
        let b_bytes = bytes(k * n, 13);
        let b = Operand {
            bytes: &b_bytes,
            signed: true,
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        for signed in [false, true] {
            for active_rows in [&[][..], &[8][..], &[0, 1, 8][..]] {
                let mut a_bytes = vec![0x80; m * k];
                for &row in active_rows {
                    a_bytes[row * k + 3] = 0xff;
                }
                let a = Operand {
                    bytes: &a_bytes,
                    signed,
                };
                let az = vec![if signed { -128 } else { 128 }; m];
                let mut expected = vec![i32::MAX; m * n];
                let mut actual = expected.clone();
                pool.install(|| {
                    accumulate_products_scalar(a, b, &az, m, k, n, &mut expected);
                    // SAFETY: NEON probe above; slices cover all extents.
                    unsafe { accumulate_products_neon(a, b, &az, m, k, n, &mut actual) };
                });
                assert_eq!(actual, expected, "signed={signed}, active={active_rows:?}");
            }
        }
    }

    /// The SIMD kernel and the portable loop must agree **bit for bit**, not
    /// approximately: they are two orderings of the same wrapping `i32` sum, and
    /// wrapping addition is associative. Driven at a shape wide enough to use
    /// every path — full tiles, a ragged right edge, several `k` panels and an
    /// odd `k` so the final pair has no partner.
    #[test]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn the_simd_kernel_is_bit_identical_to_the_portable_loop() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            eprintln!("skipping: host has no AVX2");
            return;
        }
        let (m, k, n) = (9usize, 1029usize, 279usize);
        let a_bytes = bytes(m * k, 0xabcd_1234);
        let b_bytes = bytes(k * n, 0x1357_9bdf);
        for (a_signed, b_signed) in [(false, false), (false, true), (true, false), (true, true)] {
            let a = Operand {
                bytes: &a_bytes,
                signed: a_signed,
            };
            let b = Operand {
                bytes: &b_bytes,
                signed: b_signed,
            };
            let az = zero_points(m, a_signed, 0x2222_3333);

            let mut simd = vec![0i32; m * n];
            // The helper asserts AVX2 was selected by the production plan.
            avx2_accumulate_prepared(a, b, &az, m, k, n, &mut simd);
            let mut portable = vec![0i32; m * n];
            accumulate_products_scalar(a, b, &az, m, k, n, &mut portable);
            assert_eq!(
                simd, portable,
                "a_signed={a_signed} b_signed={b_signed}: SIMD and portable disagree"
            );
        }
    }

    /// The two SIMD kernels are selected by `m` alone, so the bit-identity
    /// claim has to be made on both sides of that boundary. This is the
    /// pack-free side: `m <= MR`, the decode shape, driven at a `k` long enough
    /// to span several `FUSED_KC` blocks and an `n` that leaves a wide strip, a
    /// single tile and a scalar remainder all non-empty.
    #[test]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn the_pack_free_kernel_is_bit_identical_to_the_portable_loop() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            eprintln!("skipping: host has no AVX2");
            return;
        }
        let (k, n) = (1031usize, 279usize);
        // Past `MR` the kernel row-blocks rather than handing off to the pack,
        // so this must cross a block boundary (5), land exactly on one (8, 16)
        // and step past the last fused row (17) into the packed path.
        // Above `MR` the pack-free kernel is reached only when the call is not
        // being split, so these shapes would otherwise silently run the
        // *packed* path under the ambient global pool and this test would cover
        // nothing new. One worker forces the row-blocked path for the shapes
        // that can reach it -- 5, 7 and 8, which block as [4,1], [4,3] and
        // [4,4]. Past `fused_max_rows` (9, 12, 16, 17) both arms are packed, so
        // those rows check the packed path against the oracle and nothing more.
        // The ambient arm re-checks every shape on the packed path.
        let serial = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        for m in [1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 17] {
            let a_bytes = bytes(m * k, 0x5150_4948);
            let b_bytes = bytes(k * n, 0x0f1e_2d3c);
            for (a_signed, b_signed) in [(false, false), (true, true), (false, true)] {
                let a = Operand {
                    bytes: &a_bytes,
                    signed: a_signed,
                };
                let b = Operand {
                    bytes: &b_bytes,
                    signed: b_signed,
                };
                let az = zero_points(m, a_signed, 0x9999_1111);

                let mut portable = vec![0i32; m * n];
                accumulate_products_scalar(a, b, &az, m, k, n, &mut portable);
                for (workers, label) in [(1usize, "row-blocked"), (0, "ambient")] {
                    let mut simd = vec![0i32; m * n];
                    // The helper asserts the production plan selects AVX2.
                    let mut run = || avx2_accumulate_prepared(a, b, &az, m, k, n, &mut simd);
                    if workers == 1 {
                        serial.install(&mut run);
                    } else {
                        run();
                    }
                    assert_eq!(
                        simd, portable,
                        "m={m} a_signed={a_signed} b_signed={b_signed} {label}: \
                         pack-free and portable disagree"
                    );
                }
            }
        }
    }

    /// Overflow is not an edge case to avoid, it is behaviour to pin: the
    /// kernel is specified as wrapping `i32`, and re-ordering a wrapping sum
    /// cannot change it. A `k` this long with extremal operands wraps many
    /// times over.
    #[test]
    fn wrapping_overflow_is_reordering_invariant() {
        let (m, k, n) = (2usize, 40_960usize, 19usize);
        let a_bytes = vec![0xffu8; m * k];
        let b_bytes = vec![0x7fu8; k * n];
        let a = Operand {
            bytes: &a_bytes,
            signed: false,
        };
        let b = Operand {
            bytes: &b_bytes,
            signed: false,
        };
        let az = vec![0i32; m];
        let bz = vec![-128i32; n];
        let expect = oracle(a, b, &az, &bz, m, k, n);
        let mut got = vec![0i32; m * n];
        qgemm_prepared(a, b, &az, &bz, m, k, n, &mut got);
        assert_eq!(got, expect, "wrapping accumulation must survive blocking");
        assert!(
            expect.iter().any(|&value| value < 0),
            "the fixture must actually overflow, or it proves nothing"
        );
    }

    #[test]
    fn zero_and_sparse_column_offsets_preserve_seeded_wrapping_results() {
        for m in [1, 3, 8] {
            for k in [1, 5, 65] {
                for n in [1, 9, 17] {
                    let a_bytes = bytes(m * k, 0x219);
                    let b_bytes = bytes(k * n, 0x893);
                    for a_signed in [false, true] {
                        for b_signed in [false, true] {
                            let a = Operand {
                                bytes: &a_bytes,
                                signed: a_signed,
                            };
                            let b = Operand {
                                bytes: &b_bytes,
                                signed: b_signed,
                            };
                            let az = zero_points(m, a_signed, 0x71);
                            for offset_case in 0..4 {
                                let mut bz = vec![0; n];
                                match offset_case {
                                    0 => {}
                                    1 => bz[0] = i32::MAX,
                                    2 => bz[n - 1] = i32::MIN,
                                    _ => {
                                        for (j, value) in bz.iter_mut().enumerate() {
                                            *value = if j % 2 == 0 { 0 } else { -117 };
                                        }
                                    }
                                }
                                let seed: Vec<i32> = (0..m * n)
                                    .map(|i| i32::MAX.wrapping_sub(i as i32 * 17))
                                    .collect();
                                let mut actual = seed.clone();
                                let expected: Vec<_> = oracle(a, b, &az, &bz, m, k, n)
                                    .into_iter()
                                    .zip(&seed)
                                    .map(|(sum, &initial)| initial.wrapping_add(sum))
                                    .collect();
                                qgemm_prepared(a, b, &az, &bz, m, k, n, &mut actual);
                                assert_eq!(
                                    actual, expected,
                                    "{m}x{k}x{n}, signed={a_signed}/{b_signed}, offsets={offset_case}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// `products` is accumulated into, not overwritten: the caller owns the
    /// initial value and the batch loop relies on it being zero.
    #[test]
    fn the_result_is_accumulated_into_the_caller_s_buffer() {
        let (m, k, n) = (3usize, 40usize, 21usize);
        let a_bytes = bytes(m * k, 7);
        let b_bytes = bytes(k * n, 11);
        let a = Operand {
            bytes: &a_bytes,
            signed: false,
        };
        let b = Operand {
            bytes: &b_bytes,
            signed: false,
        };
        let az = vec![3i32; m];
        let bz = vec![9i32; n];
        let mut fresh = vec![0i32; m * n];
        qgemm_prepared(a, b, &az, &bz, m, k, n, &mut fresh);
        let mut seeded = vec![100i32; m * n];
        qgemm_prepared(a, b, &az, &bz, m, k, n, &mut seeded);
        for (seeded, fresh) in seeded.iter().zip(&fresh) {
            assert_eq!(*seeded, fresh.wrapping_add(100));
        }
    }

    /// Splitting across the pool must not move a bit. The column blocks are
    /// disjoint, so this is a claim about the code, not about floating point.
    #[test]
    fn the_thread_count_cannot_change_the_result() {
        for m in [5usize, 6, 9, 17] {
            let (k, n) = (300usize, 1100usize);
            let a_bytes = bytes(m * k, 0x4242);
            let b_bytes = bytes(k * n, 0x2424);
            let a = Operand {
                bytes: &a_bytes,
                signed: true,
            };
            let b = Operand {
                bytes: &b_bytes,
                signed: false,
            };
            let az = zero_points(m, true, 5);
            let bz = zero_points(n, false, 6);
            let mut reference = vec![0i32; m * n];
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap()
                .install(|| qgemm_prepared(a, b, &az, &bz, m, k, n, &mut reference));
            for threads in [2usize, 3, 8] {
                let mut got = vec![0i32; m * n];
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| qgemm_prepared(a, b, &az, &bz, m, k, n, &mut got));
                assert_eq!(got, reference, "{threads} threads changed the result");
            }
        }
    }

    /// `k == 0` contributes nothing, and `m == 0` / `n == 0` must not index.
    ///
    /// The zero-point slices are sized to `m` and `n` even in the cases that
    /// return immediately. [`BoundPlan::run`] documents them as one entry per row of `A`
    /// and per column of `B`, and asserts exactly that on entry; a caller whose
    /// `m` is zero still has `n` columns and still knows their zero points.
    /// Passing `&[]` for a non-zero `n` here tested the early return against a
    /// call the function does not accept — it passed only because
    /// `debug_assert` compiles out under `--release`, and failed the moment the
    /// same test ran in a debug profile.
    #[test]
    fn degenerate_extents_do_nothing() {
        let empty: Vec<u8> = Vec::new();
        let a = Operand {
            bytes: &empty,
            signed: false,
        };
        let mut out: Vec<i32> = Vec::new();
        qgemm_prepared(a, a, &[], &[0, 0, 0, 0], 0, 4, 4, &mut out);
        qgemm_prepared(a, a, &[1, 2], &[], 2, 4, 0, &mut out);
        let mut kept = vec![7i32; 6];
        qgemm_prepared(a, a, &[1, 2], &[1, 2, 3], 2, 0, 3, &mut kept);
        assert_eq!(kept, vec![7i32; 6], "k == 0 must leave the buffer alone");
    }

    /// Kernel-level A/B for the integer GEMM, with a built-in control.
    ///
    /// The session-level harness in `plugin_ort_e2e.rs` is the number that
    /// counts, but on a contended box its thread sweep is unusable: ORT's own
    /// pool spins while ours runs, so both sides move together and neither
    /// ratio means anything. This measures the kernel alone, which is what a
    /// blocking or threshold change actually moves.
    ///
    /// Measures only `sum_k (a - za) * b`, not the row sums, B zero-point
    /// correction or requantization. Both routes accumulate into identical
    /// buffers in the same explicit pool. `native_control` repeats the native
    /// route as an A/A null; `portable` is the compiler-vectorized byte loop.
    /// A microkernel result is not an end-to-end or MLAS graduation claim.
    ///
    /// Run: `cargo test -p onnx-runtime-ep-cpu --lib --release bench_qgemm_ab \
    ///   -- --ignored --nocapture`. Knobs: `QGEMM_AB_ITERS`, `QGEMM_AB_THREADS`
    /// (comma-separated), `QGEMM_AB_SHAPES` (`mxkxn`, comma-separated),
    /// `QGEMM_AB_TYPES` (`u8xu8,u8xi8,i8xu8,i8xi8`).
    #[test]
    #[ignore = "manual perf harness; run explicitly"]
    fn bench_qgemm_ab() {
        use std::time::Instant;

        let parse = |name: &str, fallback: &str| -> Vec<String> {
            std::env::var(name)
                .ok()
                .filter(|spec| !spec.trim().is_empty())
                .unwrap_or_else(|| fallback.to_string())
                .split(',')
                .map(|piece| piece.trim().to_string())
                .collect()
        };
        let iters: usize = std::env::var("QGEMM_AB_ITERS")
            .unwrap_or_else(|_| "21".into())
            .parse()
            .expect("QGEMM_AB_ITERS must be a positive integer");
        assert!(iters > 0, "QGEMM_AB_ITERS must be greater than zero");
        let threads: Vec<usize> = parse("QGEMM_AB_THREADS", "1,2,4,8,16")
            .iter()
            .map(|value| {
                value
                    .parse()
                    .expect("QGEMM_AB_THREADS must contain positive integers")
            })
            .collect();
        assert!(
            threads.iter().all(|&count| count > 0),
            "QGEMM_AB_THREADS entries must be greater than zero"
        );
        // Qwen2.5-14B-style quantized shapes: decode (m=1), a short prefill
        // (m=4, the last shape the pack-free kernel takes) and prefill (m=128).
        let shapes: Vec<(usize, usize, usize)> = parse(
            "QGEMM_AB_SHAPES",
            "1x2048x2048,1x5120x5120,4x2048x2048,128x2048x2048,128x5120x5120",
        )
        .iter()
        .map(|spec| {
            let parts: Vec<usize> = spec
                .split('x')
                .map(|value| {
                    value
                        .parse()
                        .expect("QGEMM_AB_SHAPES must contain mxkxn positive integer triples")
                })
                .collect();
            assert!(
                parts.len() == 3 && parts.iter().all(|&v| v > 0),
                "QGEMM_AB_SHAPES: expected mxkxn with positive extents, got {spec:?}"
            );
            (parts[0], parts[1], parts[2])
        })
        .collect();

        // CPU time includes every process thread, so spin and oversubscription
        // remain visible alongside elapsed latency. Unsupported platforms are
        // explicit rather than silently labelling wall time as CPU time.
        fn cpu_ms() -> Option<f64> {
            #[cfg(unix)]
            {
                let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
                // SAFETY: getrusage initializes the supplied rusage on success.
                let status = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
                assert_eq!(
                    status,
                    0,
                    "QGEMM A/B: getrusage failed: {}",
                    std::io::Error::last_os_error()
                );
                // SAFETY: successful getrusage initialized this structure.
                let usage = unsafe { usage.assume_init() };
                Some(
                    (usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) as f64 * 1e3
                        + (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) as f64 / 1e3,
                )
            }
            #[cfg(not(unix))]
            {
                None
            }
        }

        let types: Vec<_> = parse("QGEMM_AB_TYPES", "u8xu8")
            .into_iter()
            .map(|label| {
                let (a_signed, b_signed) = match label.as_str() {
                    "u8xu8" => (false, false),
                    "u8xi8" => (false, true),
                    "i8xu8" => (true, false),
                    "i8xi8" => (true, true),
                    _ => panic!("QGEMM_AB_TYPES: expected u8xu8,u8xi8,i8xu8,i8xi8; got {label:?}"),
                };
                (label, a_signed, b_signed)
            })
            .collect();
        println!("shape,dtypes,threads,arm,wall_p50_ms,cpu_p50_ms,wall_gmacs");
        for (dtypes, a_signed, b_signed) in types {
            for &(m, k, n) in &shapes {
                let a_bytes = bytes(m * k, 0x1111_2222);
                let b_bytes = bytes(k * n, 0x3333_4444);
                let a = Operand {
                    bytes: &a_bytes,
                    signed: a_signed,
                };
                let b = Operand {
                    bytes: &b_bytes,
                    signed: b_signed,
                };
                let az = zero_points(m, a_signed, 1);
                let mut products = vec![0i32; m * n];
                for &count in &threads {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(count)
                        .build()
                        .unwrap();
                    // Both arms run the same accumulation contract in the same
                    // pool. In particular, the portable control must not escape
                    // to Rayon's ambient pool while native uses `count` workers.
                    let mut native = vec![0i32; m * n];
                    let mut portable = vec![0i32; m * n];
                    pool.install(|| {
                        accumulate_products(a, b, &az, m, k, n, &mut native);
                        accumulate_products_scalar(a, b, &az, m, k, n, &mut portable);
                    });
                    assert_eq!(native, portable, "{m}x{k}x{n}, {count} workers");
                    let mut samples: [Vec<f64>; 3] =
                        std::array::from_fn(|_| Vec::with_capacity(iters));
                    let mut cpu_samples: [Vec<f64>; 3] =
                        std::array::from_fn(|_| Vec::with_capacity(iters));
                    for iteration in 0..iters {
                        // Rotate first arm. The third arm repeats native as an
                        // A/A control for order, thermal and pool-wakeup effects.
                        for offset in 0..3 {
                            let arm = (iteration + offset) % 3;
                            products.fill(0);
                            let cpu_start = cpu_ms();
                            let start = Instant::now();
                            pool.install(|| {
                                if arm != 1 {
                                    accumulate_products(a, b, &az, m, k, n, &mut products);
                                } else {
                                    accumulate_products_scalar(a, b, &az, m, k, n, &mut products);
                                }
                            });
                            samples[arm].push(start.elapsed().as_secs_f64() * 1e3);
                            if let (Some(start), Some(end)) = (cpu_start, cpu_ms()) {
                                cpu_samples[arm].push(end - start);
                            }
                            std::hint::black_box(&products);
                        }
                    }
                    for (index, arm) in ["native", "portable", "native_control"]
                        .into_iter()
                        .enumerate()
                    {
                        samples[index].sort_by(f64::total_cmp);
                        cpu_samples[index].sort_by(f64::total_cmp);
                        let p50 = samples[index][iters / 2];
                        let cpu = cpu_samples[index]
                            .get(iters / 2)
                            .map(|v| format!("{v:.4}"))
                            .unwrap_or_else(|| "unavailable".into());
                        let gmacs = (m * k * n) as f64 / (p50 * 1e-3) / 1e9;
                        println!("{m}x{k}x{n},{dtypes},{count},{arm},{p50:.4},{cpu},{gmacs:.2}");
                    }
                }
            }
        }
    }
}
