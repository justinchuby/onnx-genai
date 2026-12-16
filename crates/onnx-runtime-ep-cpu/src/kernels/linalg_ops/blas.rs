//! Fast BLAS-3 primitives (cache-blocked & SIMD GEMM, SYRK, and blocked TRSM)
//! shared across `Inverse`, `Cholesky`, `TriangularSolve`, `LuFactor`,
//! `LuSolve`, `Qr`, `Svd`, and `Eigh`.

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Reusable scratch buffers for strided BLAS-3 panel packing and GEMM output.
#[derive(Default)]
pub(crate) struct GemmScratch<T> {
    pub(crate) a: Vec<T>,
    pub(crate) b: Vec<T>,
    pub(crate) c: Vec<T>,
}

/// Scalar arithmetic + native BLAS-3 GEMM dispatch for `f32` and `f64`.
pub(crate) trait LinalgFloat:
    Copy
    + Default
    + PartialOrd
    + Send
    + Sync
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + MulAssign
    + Div<Output = Self>
    + DivAssign
    + Neg<Output = Self>
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    const NEG_ONE: Self;
    const EPSILON: Self;
    const MIN_POSITIVE: Self;
    const SAFE_SCALE_MAX: Self;
    const SAFE_SCALE_MIN: Self;
    const BLOCK_SIZE: usize;

    fn abs(self) -> Self;
    fn max(self, other: Self) -> Self;
    fn sqrt(self) -> Self;
    fn hypot(self, other: Self) -> Self;
    fn copysign(self, sign: Self) -> Self;
    fn is_finite(self) -> bool;
    fn from_f64(v: f64) -> Self;
    fn mul_add(self, a: Self, b: Self) -> Self;
    fn total_cmp_val(&self, other: &Self) -> std::cmp::Ordering;

    /// Compute contiguous row-major `c[m, n] = a[m, k] @ b[k, n]` (overwrite).
    fn gemm_contiguous(
        a: &[Self],
        b: &[Self],
        c: &mut [Self],
        m: usize,
        k: usize,
        n: usize,
        allow_parallel: bool,
    );
}

impl LinalgFloat for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const NEG_ONE: Self = -1.0;
    const EPSILON: Self = f32::EPSILON;
    const MIN_POSITIVE: Self = f32::MIN_POSITIVE;
    const SAFE_SCALE_MAX: Self = 1e15;
    const SAFE_SCALE_MIN: Self = 1e-15;
    const BLOCK_SIZE: usize = 64;

    #[inline(always)]
    fn abs(self) -> Self {
        f32::abs(self)
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        f32::max(self, other)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
    #[inline(always)]
    fn hypot(self, other: Self) -> Self {
        f32::hypot(self, other)
    }
    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        f32::copysign(self, sign)
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        f32::mul_add(self, a, b)
    }
    #[inline(always)]
    fn total_cmp_val(&self, other: &Self) -> std::cmp::Ordering {
        self.total_cmp(other)
    }

    fn gemm_contiguous(
        a: &[Self],
        b: &[Self],
        c: &mut [Self],
        m: usize,
        k: usize,
        n: usize,
        allow_parallel: bool,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if k == 0 {
            c[..m * n].fill(0.0);
            return;
        }
        #[cfg(all(not(miri), any(target_arch = "x86", target_arch = "x86_64")))]
        if crate::backend::has_simd_x86() {
            let work = m.saturating_mul(n).saturating_mul(k);
            if allow_parallel && work >= 131_072 {
                crate::kernels::matmul::x86_sgemm::sgemm_simd(a, b, c, m, k, n);
            } else {
                crate::kernels::matmul::x86_sgemm::sgemm_simd_panel(a, b, c, m, k, n);
            }
            return;
        }
        #[cfg(all(not(miri), target_arch = "aarch64"))]
        {
            sgemm_neon_fma(a, b, c, m, k, n, allow_parallel);
            return;
        }
        #[allow(unreachable_code)]
        {
            let _ = allow_parallel;
            gemm_tiled_generic(a, b, c, m, k, n);
        }
    }
}

impl LinalgFloat for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const NEG_ONE: Self = -1.0;
    const EPSILON: Self = f64::EPSILON;
    const MIN_POSITIVE: Self = f64::MIN_POSITIVE;
    const SAFE_SCALE_MAX: Self = 1e140;
    const SAFE_SCALE_MIN: Self = 1e-140;
    const BLOCK_SIZE: usize = 64;

    #[inline(always)]
    fn abs(self) -> Self {
        f64::abs(self)
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        f64::max(self, other)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline(always)]
    fn hypot(self, other: Self) -> Self {
        f64::hypot(self, other)
    }
    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        f64::copysign(self, sign)
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        f64::mul_add(self, a, b)
    }
    #[inline(always)]
    fn total_cmp_val(&self, other: &Self) -> std::cmp::Ordering {
        self.total_cmp(other)
    }

    fn gemm_contiguous(
        a: &[Self],
        b: &[Self],
        c: &mut [Self],
        m: usize,
        k: usize,
        n: usize,
        allow_parallel: bool,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if k == 0 {
            c[..m * n].fill(0.0);
            return;
        }
        #[cfg(all(not(miri), any(target_arch = "x86", target_arch = "x86_64")))]
        if crate::backend::has_simd_x86() {
            dgemm_avx2_fma(a, b, c, m, k, n, allow_parallel);
            return;
        }
        #[cfg(all(not(miri), target_arch = "aarch64"))]
        {
            dgemm_neon_fma(a, b, c, m, k, n, allow_parallel);
            return;
        }
        #[allow(unreachable_code)]
        {
            let _ = allow_parallel;
            gemm_tiled_generic(a, b, c, m, k, n);
        }
    }
}

/// Portable cache-blocked, 4×4 register-tiled row-major GEMM (`c = a @ b`).
fn gemm_tiled_generic<T: LinalgFloat>(a: &[T], b: &[T], c: &mut [T], m: usize, k: usize, n: usize) {
    const MC: usize = 64;
    const KC: usize = 64;
    const NC: usize = 64;

    c[..m * n].fill(T::ZERO);

    let mut i0 = 0;
    while i0 < m {
        let i_end = (i0 + MC).min(m);
        let mut p0 = 0;
        while p0 < k {
            let p_end = (p0 + KC).min(k);
            let mut j0 = 0;
            while j0 < n {
                let j_end = (j0 + NC).min(n);

                let mut i = i0;
                while i + 4 <= i_end {
                    let mut j = j0;
                    while j + 4 <= j_end {
                        let mut c00 = c[i * n + j];
                        let mut c01 = c[i * n + j + 1];
                        let mut c02 = c[i * n + j + 2];
                        let mut c03 = c[i * n + j + 3];

                        let mut c10 = c[(i + 1) * n + j];
                        let mut c11 = c[(i + 1) * n + j + 1];
                        let mut c12 = c[(i + 1) * n + j + 2];
                        let mut c13 = c[(i + 1) * n + j + 3];

                        let mut c20 = c[(i + 2) * n + j];
                        let mut c21 = c[(i + 2) * n + j + 1];
                        let mut c22 = c[(i + 2) * n + j + 2];
                        let mut c23 = c[(i + 2) * n + j + 3];

                        let mut c30 = c[(i + 3) * n + j];
                        let mut c31 = c[(i + 3) * n + j + 1];
                        let mut c32 = c[(i + 3) * n + j + 2];
                        let mut c33 = c[(i + 3) * n + j + 3];

                        for p in p0..p_end {
                            let b_row = &b[p * n + j..p * n + j + 4];
                            let b0 = b_row[0];
                            let b1 = b_row[1];
                            let b2 = b_row[2];
                            let b3 = b_row[3];

                            let a0 = a[i * k + p];
                            c00 = a0.mul_add(b0, c00);
                            c01 = a0.mul_add(b1, c01);
                            c02 = a0.mul_add(b2, c02);
                            c03 = a0.mul_add(b3, c03);

                            let a1 = a[(i + 1) * k + p];
                            c10 = a1.mul_add(b0, c10);
                            c11 = a1.mul_add(b1, c11);
                            c12 = a1.mul_add(b2, c12);
                            c13 = a1.mul_add(b3, c13);

                            let a2 = a[(i + 2) * k + p];
                            c20 = a2.mul_add(b0, c20);
                            c21 = a2.mul_add(b1, c21);
                            c22 = a2.mul_add(b2, c22);
                            c23 = a2.mul_add(b3, c23);

                            let a3 = a[(i + 3) * k + p];
                            c30 = a3.mul_add(b0, c30);
                            c31 = a3.mul_add(b1, c31);
                            c32 = a3.mul_add(b2, c32);
                            c33 = a3.mul_add(b3, c33);
                        }

                        c[i * n + j] = c00;
                        c[i * n + j + 1] = c01;
                        c[i * n + j + 2] = c02;
                        c[i * n + j + 3] = c03;

                        c[(i + 1) * n + j] = c10;
                        c[(i + 1) * n + j + 1] = c11;
                        c[(i + 1) * n + j + 2] = c12;
                        c[(i + 1) * n + j + 3] = c13;

                        c[(i + 2) * n + j] = c20;
                        c[(i + 2) * n + j + 1] = c21;
                        c[(i + 2) * n + j + 2] = c22;
                        c[(i + 2) * n + j + 3] = c23;

                        c[(i + 3) * n + j] = c30;
                        c[(i + 3) * n + j + 1] = c31;
                        c[(i + 3) * n + j + 2] = c32;
                        c[(i + 3) * n + j + 3] = c33;

                        j += 4;
                    }
                    for row in i..i + 4 {
                        for p in p0..p_end {
                            let av = a[row * k + p];
                            let b_slice = &b[p * n + j..p * n + j_end];
                            let c_slice = &mut c[row * n + j..row * n + j_end];
                            for (dst, &bv) in c_slice.iter_mut().zip(b_slice) {
                                *dst = av.mul_add(bv, *dst);
                            }
                        }
                    }
                    i += 4;
                }
                while i < i_end {
                    for p in p0..p_end {
                        let av = a[i * k + p];
                        let b_slice = &b[p * n + j0..p * n + j_end];
                        let c_slice = &mut c[i * n + j0..i * n + j_end];
                        for (dst, &bv) in c_slice.iter_mut().zip(b_slice) {
                            *dst = av.mul_add(bv, *dst);
                        }
                    }
                    i += 1;
                }
                j0 = j_end;
            }
            p0 = p_end;
        }
        i0 = i_end;
    }
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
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

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[inline]
fn caller_has_standard_fp_mode() -> bool {
    let mut mxcsr = 0u32;
    // SAFETY: `stmxcsr` writes the 32-bit MXCSR to a valid stack slot (SSE2 is baseline on x86_64).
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

#[cfg(all(not(miri), target_arch = "x86"))]
#[inline]
fn caller_has_standard_fp_mode() -> bool {
    false
}

/// Validate contiguous GEMM dimensions and dispatch row strips serially or
/// across workers (`MC = 64` row blocks).
#[cfg(all(
    not(miri),
    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
))]
fn dispatch_gemm_row_strips<T: LinalgFloat>(
    a: &[T],
    b: &[T],
    c: &mut [T],
    m: usize,
    k: usize,
    n: usize,
    allow_parallel: bool,
    run_strip: impl Fn(&[T], &[T], &mut [T], usize, usize, usize) + Sync,
) {
    let a_len = m.checked_mul(k).expect("GEMM A dimensions overflow");
    let b_len = k.checked_mul(n).expect("GEMM B dimensions overflow");
    let c_len = m.checked_mul(n).expect("GEMM C dimensions overflow");
    assert!(
        a.len() >= a_len && b.len() >= b_len && c.len() >= c_len,
        "GEMM buffer too small: a={} (need {a_len}), b={} (need {b_len}), c={} (need {c_len})",
        a.len(),
        b.len(),
        c.len(),
    );

    let a = &a[..a_len];
    let b = &b[..b_len];
    let c = &mut c[..c_len];
    c.fill(T::ZERO);

    const MC: usize = 64;
    let work = m.saturating_mul(n).saturating_mul(k);
    if allow_parallel
        && work >= 131_072
        && m >= 2 * MC
        && caller_has_standard_fp_mode()
        && !crate::task_runtime::in_task()
    {
        if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
            use rayon::prelude::*;
            c.par_chunks_mut(MC * n)
                .enumerate()
                .for_each(|(block_idx, c_chunk)| {
                    let i0 = block_idx * MC;
                    let rows = c_chunk.len() / n;
                    run_strip(&a[i0 * k..(i0 + rows) * k], b, c_chunk, rows, k, n);
                });
        } else {
            crate::task_runtime::chunk_runs_mut(c, n, MC, |first_row, c_chunk| {
                let rows = c_chunk.len() / n;
                run_strip(
                    &a[first_row * k..(first_row + rows) * k],
                    b,
                    c_chunk,
                    rows,
                    k,
                    n,
                );
            });
        }
    } else {
        run_strip(a, b, c, m, k, n);
    }
}

/// AArch64 NEON + FMA cache-blocked `4×8` f32 SGEMM (`c = a @ b`).
#[cfg(all(not(miri), target_arch = "aarch64"))]
fn sgemm_neon_fma(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    allow_parallel: bool,
) {
    dispatch_gemm_row_strips(
        a,
        b,
        c,
        m,
        k,
        n,
        allow_parallel,
        |a_s, b_s, c_s, r, k, n| {
            // SAFETY: NEON + FMA are mandatory baseline features on AArch64, and
            // `dispatch_gemm_row_strips` verified all slice extents.
            unsafe { sgemm_neon_fma_strip(a_s, b_s, c_s, r, k, n) };
        },
    );
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn sgemm_neon_fma_strip(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    use std::arch::aarch64::*;

    assert!(
        a.len() >= m * k && b.len() >= k * n && c.len() >= m * n,
        "sgemm_neon_fma_strip buffer length invariant violated"
    );

    const KC: usize = 64;
    const NC: usize = 64;

    let a_base = a.as_ptr();
    let b_base = b.as_ptr();
    let c_base = c.as_mut_ptr();

    let mut p0 = 0;
    while p0 < k {
        let p_end = (p0 + KC).min(k);
        let mut j0 = 0;
        while j0 < n {
            let j_end = (j0 + NC).min(n);

            let mut i = 0;
            while i + 4 <= m {
                let mut j = j0;
                while j + 8 <= j_end {
                    let c0 = unsafe { c_base.add(i * n + j) };
                    let c1 = unsafe { c_base.add((i + 1) * n + j) };
                    let c2 = unsafe { c_base.add((i + 2) * n + j) };
                    let c3 = unsafe { c_base.add((i + 3) * n + j) };

                    let mut acc00 = unsafe { vld1q_f32(c0) };
                    let mut acc01 = unsafe { vld1q_f32(c0.add(4)) };
                    let mut acc10 = unsafe { vld1q_f32(c1) };
                    let mut acc11 = unsafe { vld1q_f32(c1.add(4)) };
                    let mut acc20 = unsafe { vld1q_f32(c2) };
                    let mut acc21 = unsafe { vld1q_f32(c2.add(4)) };
                    let mut acc30 = unsafe { vld1q_f32(c3) };
                    let mut acc31 = unsafe { vld1q_f32(c3.add(4)) };

                    for p in p0..p_end {
                        let bp = unsafe { b_base.add(p * n + j) };
                        let bv0 = unsafe { vld1q_f32(bp) };
                        let bv1 = unsafe { vld1q_f32(bp.add(4)) };

                        let a0 = unsafe { *a_base.add(i * k + p) };
                        acc00 = vfmaq_n_f32(acc00, bv0, a0);
                        acc01 = vfmaq_n_f32(acc01, bv1, a0);

                        let a1 = unsafe { *a_base.add((i + 1) * k + p) };
                        acc10 = vfmaq_n_f32(acc10, bv0, a1);
                        acc11 = vfmaq_n_f32(acc11, bv1, a1);

                        let a2 = unsafe { *a_base.add((i + 2) * k + p) };
                        acc20 = vfmaq_n_f32(acc20, bv0, a2);
                        acc21 = vfmaq_n_f32(acc21, bv1, a2);

                        let a3 = unsafe { *a_base.add((i + 3) * k + p) };
                        acc30 = vfmaq_n_f32(acc30, bv0, a3);
                        acc31 = vfmaq_n_f32(acc31, bv1, a3);
                    }

                    unsafe {
                        vst1q_f32(c0, acc00);
                        vst1q_f32(c0.add(4), acc01);
                        vst1q_f32(c1, acc10);
                        vst1q_f32(c1.add(4), acc11);
                        vst1q_f32(c2, acc20);
                        vst1q_f32(c2.add(4), acc21);
                        vst1q_f32(c3, acc30);
                        vst1q_f32(c3.add(4), acc31);
                    }
                    j += 8;
                }
                while j + 4 <= j_end {
                    let c0 = unsafe { c_base.add(i * n + j) };
                    let c1 = unsafe { c_base.add((i + 1) * n + j) };
                    let c2 = unsafe { c_base.add((i + 2) * n + j) };
                    let c3 = unsafe { c_base.add((i + 3) * n + j) };

                    let mut acc0 = unsafe { vld1q_f32(c0) };
                    let mut acc1 = unsafe { vld1q_f32(c1) };
                    let mut acc2 = unsafe { vld1q_f32(c2) };
                    let mut acc3 = unsafe { vld1q_f32(c3) };

                    for p in p0..p_end {
                        let bv = unsafe { vld1q_f32(b_base.add(p * n + j)) };
                        acc0 = vfmaq_n_f32(acc0, bv, unsafe { *a_base.add(i * k + p) });
                        acc1 = vfmaq_n_f32(acc1, bv, unsafe { *a_base.add((i + 1) * k + p) });
                        acc2 = vfmaq_n_f32(acc2, bv, unsafe { *a_base.add((i + 2) * k + p) });
                        acc3 = vfmaq_n_f32(acc3, bv, unsafe { *a_base.add((i + 3) * k + p) });
                    }

                    unsafe {
                        vst1q_f32(c0, acc0);
                        vst1q_f32(c1, acc1);
                        vst1q_f32(c2, acc2);
                        vst1q_f32(c3, acc3);
                    }
                    j += 4;
                }
                if j < j_end {
                    for row in i..i + 4 {
                        for p in p0..p_end {
                            let av = unsafe { *a_base.add(row * k + p) };
                            for col in j..j_end {
                                unsafe {
                                    let dst = c_base.add(row * n + col);
                                    *dst = av.mul_add(*b_base.add(p * n + col), *dst);
                                }
                            }
                        }
                    }
                }
                i += 4;
            }
            while i < m {
                let mut j = j0;
                while j + 4 <= j_end {
                    let cp = unsafe { c_base.add(i * n + j) };
                    let mut acc = unsafe { vld1q_f32(cp) };
                    for p in p0..p_end {
                        let bv = unsafe { vld1q_f32(b_base.add(p * n + j)) };
                        acc = vfmaq_n_f32(acc, bv, unsafe { *a_base.add(i * k + p) });
                    }
                    unsafe { vst1q_f32(cp, acc) };
                    j += 4;
                }
                if j < j_end {
                    for p in p0..p_end {
                        let av = unsafe { *a_base.add(i * k + p) };
                        for col in j..j_end {
                            unsafe {
                                let dst = c_base.add(i * n + col);
                                *dst = av.mul_add(*b_base.add(p * n + col), *dst);
                            }
                        }
                    }
                }
                i += 1;
            }

            j0 = j_end;
        }
        p0 = p_end;
    }
}

/// AArch64 NEON + FMA cache-blocked `4×8` f64 DGEMM (`c = a @ b`).
#[cfg(all(not(miri), target_arch = "aarch64"))]
fn dgemm_neon_fma(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    m: usize,
    k: usize,
    n: usize,
    allow_parallel: bool,
) {
    dispatch_gemm_row_strips(
        a,
        b,
        c,
        m,
        k,
        n,
        allow_parallel,
        |a_s, b_s, c_s, r, k, n| {
            // SAFETY: NEON + FMA are mandatory baseline features on AArch64, and
            // `dispatch_gemm_row_strips` verified all slice extents.
            unsafe { dgemm_neon_fma_strip(a_s, b_s, c_s, r, k, n) };
        },
    );
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dgemm_neon_fma_strip(a: &[f64], b: &[f64], c: &mut [f64], m: usize, k: usize, n: usize) {
    use std::arch::aarch64::*;

    assert!(
        a.len() >= m * k && b.len() >= k * n && c.len() >= m * n,
        "dgemm_neon_fma_strip buffer length invariant violated"
    );

    const KC: usize = 64;
    const NC: usize = 64;

    let a_base = a.as_ptr();
    let b_base = b.as_ptr();
    let c_base = c.as_mut_ptr();

    let mut p0 = 0;
    while p0 < k {
        let p_end = (p0 + KC).min(k);
        let mut j0 = 0;
        while j0 < n {
            let j_end = (j0 + NC).min(n);

            let mut i = 0;
            while i + 4 <= m {
                let mut j = j0;
                while j + 8 <= j_end {
                    let c0 = unsafe { c_base.add(i * n + j) };
                    let c1 = unsafe { c_base.add((i + 1) * n + j) };
                    let c2 = unsafe { c_base.add((i + 2) * n + j) };
                    let c3 = unsafe { c_base.add((i + 3) * n + j) };

                    let mut acc00 = unsafe { vld1q_f64(c0) };
                    let mut acc01 = unsafe { vld1q_f64(c0.add(2)) };
                    let mut acc02 = unsafe { vld1q_f64(c0.add(4)) };
                    let mut acc03 = unsafe { vld1q_f64(c0.add(6)) };

                    let mut acc10 = unsafe { vld1q_f64(c1) };
                    let mut acc11 = unsafe { vld1q_f64(c1.add(2)) };
                    let mut acc12 = unsafe { vld1q_f64(c1.add(4)) };
                    let mut acc13 = unsafe { vld1q_f64(c1.add(6)) };

                    let mut acc20 = unsafe { vld1q_f64(c2) };
                    let mut acc21 = unsafe { vld1q_f64(c2.add(2)) };
                    let mut acc22 = unsafe { vld1q_f64(c2.add(4)) };
                    let mut acc23 = unsafe { vld1q_f64(c2.add(6)) };

                    let mut acc30 = unsafe { vld1q_f64(c3) };
                    let mut acc31 = unsafe { vld1q_f64(c3.add(2)) };
                    let mut acc32 = unsafe { vld1q_f64(c3.add(4)) };
                    let mut acc33 = unsafe { vld1q_f64(c3.add(6)) };

                    for p in p0..p_end {
                        let bp = unsafe { b_base.add(p * n + j) };
                        let bv0 = unsafe { vld1q_f64(bp) };
                        let bv1 = unsafe { vld1q_f64(bp.add(2)) };
                        let bv2 = unsafe { vld1q_f64(bp.add(4)) };
                        let bv3 = unsafe { vld1q_f64(bp.add(6)) };

                        let a0 = unsafe { *a_base.add(i * k + p) };
                        acc00 = vfmaq_n_f64(acc00, bv0, a0);
                        acc01 = vfmaq_n_f64(acc01, bv1, a0);
                        acc02 = vfmaq_n_f64(acc02, bv2, a0);
                        acc03 = vfmaq_n_f64(acc03, bv3, a0);

                        let a1 = unsafe { *a_base.add((i + 1) * k + p) };
                        acc10 = vfmaq_n_f64(acc10, bv0, a1);
                        acc11 = vfmaq_n_f64(acc11, bv1, a1);
                        acc12 = vfmaq_n_f64(acc12, bv2, a1);
                        acc13 = vfmaq_n_f64(acc13, bv3, a1);

                        let a2 = unsafe { *a_base.add((i + 2) * k + p) };
                        acc20 = vfmaq_n_f64(acc20, bv0, a2);
                        acc21 = vfmaq_n_f64(acc21, bv1, a2);
                        acc22 = vfmaq_n_f64(acc22, bv2, a2);
                        acc23 = vfmaq_n_f64(acc23, bv3, a2);

                        let a3 = unsafe { *a_base.add((i + 3) * k + p) };
                        acc30 = vfmaq_n_f64(acc30, bv0, a3);
                        acc31 = vfmaq_n_f64(acc31, bv1, a3);
                        acc32 = vfmaq_n_f64(acc32, bv2, a3);
                        acc33 = vfmaq_n_f64(acc33, bv3, a3);
                    }

                    unsafe {
                        vst1q_f64(c0, acc00);
                        vst1q_f64(c0.add(2), acc01);
                        vst1q_f64(c0.add(4), acc02);
                        vst1q_f64(c0.add(6), acc03);

                        vst1q_f64(c1, acc10);
                        vst1q_f64(c1.add(2), acc11);
                        vst1q_f64(c1.add(4), acc12);
                        vst1q_f64(c1.add(6), acc13);

                        vst1q_f64(c2, acc20);
                        vst1q_f64(c2.add(2), acc21);
                        vst1q_f64(c2.add(4), acc22);
                        vst1q_f64(c2.add(6), acc23);

                        vst1q_f64(c3, acc30);
                        vst1q_f64(c3.add(2), acc31);
                        vst1q_f64(c3.add(4), acc32);
                        vst1q_f64(c3.add(6), acc33);
                    }
                    j += 8;
                }
                while j + 4 <= j_end {
                    let c0 = unsafe { c_base.add(i * n + j) };
                    let c1 = unsafe { c_base.add((i + 1) * n + j) };
                    let c2 = unsafe { c_base.add((i + 2) * n + j) };
                    let c3 = unsafe { c_base.add((i + 3) * n + j) };

                    let mut acc00 = unsafe { vld1q_f64(c0) };
                    let mut acc01 = unsafe { vld1q_f64(c0.add(2)) };
                    let mut acc10 = unsafe { vld1q_f64(c1) };
                    let mut acc11 = unsafe { vld1q_f64(c1.add(2)) };
                    let mut acc20 = unsafe { vld1q_f64(c2) };
                    let mut acc21 = unsafe { vld1q_f64(c2.add(2)) };
                    let mut acc30 = unsafe { vld1q_f64(c3) };
                    let mut acc31 = unsafe { vld1q_f64(c3.add(2)) };

                    for p in p0..p_end {
                        let bp = unsafe { b_base.add(p * n + j) };
                        let bv0 = unsafe { vld1q_f64(bp) };
                        let bv1 = unsafe { vld1q_f64(bp.add(2)) };

                        let a0 = unsafe { *a_base.add(i * k + p) };
                        acc00 = vfmaq_n_f64(acc00, bv0, a0);
                        acc01 = vfmaq_n_f64(acc01, bv1, a0);

                        let a1 = unsafe { *a_base.add((i + 1) * k + p) };
                        acc10 = vfmaq_n_f64(acc10, bv0, a1);
                        acc11 = vfmaq_n_f64(acc11, bv1, a1);

                        let a2 = unsafe { *a_base.add((i + 2) * k + p) };
                        acc20 = vfmaq_n_f64(acc20, bv0, a2);
                        acc21 = vfmaq_n_f64(acc21, bv1, a2);

                        let a3 = unsafe { *a_base.add((i + 3) * k + p) };
                        acc30 = vfmaq_n_f64(acc30, bv0, a3);
                        acc31 = vfmaq_n_f64(acc31, bv1, a3);
                    }

                    unsafe {
                        vst1q_f64(c0, acc00);
                        vst1q_f64(c0.add(2), acc01);
                        vst1q_f64(c1, acc10);
                        vst1q_f64(c1.add(2), acc11);
                        vst1q_f64(c2, acc20);
                        vst1q_f64(c2.add(2), acc21);
                        vst1q_f64(c3, acc30);
                        vst1q_f64(c3.add(2), acc31);
                    }
                    j += 4;
                }
                while j + 2 <= j_end {
                    let c0 = unsafe { c_base.add(i * n + j) };
                    let c1 = unsafe { c_base.add((i + 1) * n + j) };
                    let c2 = unsafe { c_base.add((i + 2) * n + j) };
                    let c3 = unsafe { c_base.add((i + 3) * n + j) };

                    let mut acc0 = unsafe { vld1q_f64(c0) };
                    let mut acc1 = unsafe { vld1q_f64(c1) };
                    let mut acc2 = unsafe { vld1q_f64(c2) };
                    let mut acc3 = unsafe { vld1q_f64(c3) };

                    for p in p0..p_end {
                        let bv = unsafe { vld1q_f64(b_base.add(p * n + j)) };
                        acc0 = vfmaq_n_f64(acc0, bv, unsafe { *a_base.add(i * k + p) });
                        acc1 = vfmaq_n_f64(acc1, bv, unsafe { *a_base.add((i + 1) * k + p) });
                        acc2 = vfmaq_n_f64(acc2, bv, unsafe { *a_base.add((i + 2) * k + p) });
                        acc3 = vfmaq_n_f64(acc3, bv, unsafe { *a_base.add((i + 3) * k + p) });
                    }

                    unsafe {
                        vst1q_f64(c0, acc0);
                        vst1q_f64(c1, acc1);
                        vst1q_f64(c2, acc2);
                        vst1q_f64(c3, acc3);
                    }
                    j += 2;
                }
                if j < j_end {
                    for row in i..i + 4 {
                        for p in p0..p_end {
                            let av = unsafe { *a_base.add(row * k + p) };
                            for col in j..j_end {
                                unsafe {
                                    let dst = c_base.add(row * n + col);
                                    *dst = av.mul_add(*b_base.add(p * n + col), *dst);
                                }
                            }
                        }
                    }
                }
                i += 4;
            }
            while i < m {
                let mut j = j0;
                while j + 2 <= j_end {
                    let cp = unsafe { c_base.add(i * n + j) };
                    let mut acc = unsafe { vld1q_f64(cp) };
                    for p in p0..p_end {
                        let bv = unsafe { vld1q_f64(b_base.add(p * n + j)) };
                        acc = vfmaq_n_f64(acc, bv, unsafe { *a_base.add(i * k + p) });
                    }
                    unsafe { vst1q_f64(cp, acc) };
                    j += 2;
                }
                if j < j_end {
                    for p in p0..p_end {
                        let av = unsafe { *a_base.add(i * k + p) };
                        for col in j..j_end {
                            unsafe {
                                let dst = c_base.add(i * n + col);
                                *dst = av.mul_add(*b_base.add(p * n + col), *dst);
                            }
                        }
                    }
                }
                i += 1;
            }

            j0 = j_end;
        }
        p0 = p_end;
    }
}

/// AVX2 + FMA cache-blocked `4×8` f64 DGEMM (`c = a @ b`).
#[cfg(all(not(miri), any(target_arch = "x86", target_arch = "x86_64")))]
fn dgemm_avx2_fma(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    m: usize,
    k: usize,
    n: usize,
    allow_parallel: bool,
) {
    dispatch_gemm_row_strips(
        a,
        b,
        c,
        m,
        k,
        n,
        allow_parallel,
        |a_s, b_s, c_s, r, k, n| {
            // SAFETY: caller verified `has_simd_x86()` (AVX2 + FMA), and
            // `dispatch_gemm_row_strips` verified all slice extents.
            unsafe { dgemm_avx2_fma_strip(a_s, b_s, c_s, r, k, n) };
        },
    );
}

#[cfg(all(not(miri), any(target_arch = "x86", target_arch = "x86_64")))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dgemm_avx2_fma_strip(a: &[f64], b: &[f64], c: &mut [f64], m: usize, k: usize, n: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    assert!(
        a.len() >= m * k && b.len() >= k * n && c.len() >= m * n,
        "dgemm_avx2_fma_strip buffer length invariant violated"
    );

    const KC: usize = 64;
    const NC: usize = 64;

    let c_base = c.as_mut_ptr();
    let b_base = b.as_ptr();

    let mut p0 = 0;
    while p0 < k {
        let p_end = (p0 + KC).min(k);
        let mut j0 = 0;
        while j0 < n {
            let j_end = (j0 + NC).min(n);

            let mut i = 0;
            while i + 4 <= m {
                let mut j = j0;
                while j + 8 <= j_end {
                    let c0 = unsafe { c_base.add(i * n + j) };
                    let c1 = unsafe { c_base.add((i + 1) * n + j) };
                    let c2 = unsafe { c_base.add((i + 2) * n + j) };
                    let c3 = unsafe { c_base.add((i + 3) * n + j) };

                    let mut acc00 = unsafe { _mm256_loadu_pd(c0) };
                    let mut acc01 = unsafe { _mm256_loadu_pd(c0.add(4)) };
                    let mut acc10 = unsafe { _mm256_loadu_pd(c1) };
                    let mut acc11 = unsafe { _mm256_loadu_pd(c1.add(4)) };
                    let mut acc20 = unsafe { _mm256_loadu_pd(c2) };
                    let mut acc21 = unsafe { _mm256_loadu_pd(c2.add(4)) };
                    let mut acc30 = unsafe { _mm256_loadu_pd(c3) };
                    let mut acc31 = unsafe { _mm256_loadu_pd(c3.add(4)) };

                    for p in p0..p_end {
                        let bp = unsafe { b_base.add(p * n + j) };
                        let bv0 = unsafe { _mm256_loadu_pd(bp) };
                        let bv1 = unsafe { _mm256_loadu_pd(bp.add(4)) };

                        let a0 = _mm256_set1_pd(a[i * k + p]);
                        acc00 = _mm256_fmadd_pd(a0, bv0, acc00);
                        acc01 = _mm256_fmadd_pd(a0, bv1, acc01);

                        let a1 = _mm256_set1_pd(a[(i + 1) * k + p]);
                        acc10 = _mm256_fmadd_pd(a1, bv0, acc10);
                        acc11 = _mm256_fmadd_pd(a1, bv1, acc11);

                        let a2 = _mm256_set1_pd(a[(i + 2) * k + p]);
                        acc20 = _mm256_fmadd_pd(a2, bv0, acc20);
                        acc21 = _mm256_fmadd_pd(a2, bv1, acc21);

                        let a3 = _mm256_set1_pd(a[(i + 3) * k + p]);
                        acc30 = _mm256_fmadd_pd(a3, bv0, acc30);
                        acc31 = _mm256_fmadd_pd(a3, bv1, acc31);
                    }

                    unsafe {
                        _mm256_storeu_pd(c0, acc00);
                        _mm256_storeu_pd(c0.add(4), acc01);
                        _mm256_storeu_pd(c1, acc10);
                        _mm256_storeu_pd(c1.add(4), acc11);
                        _mm256_storeu_pd(c2, acc20);
                        _mm256_storeu_pd(c2.add(4), acc21);
                        _mm256_storeu_pd(c3, acc30);
                        _mm256_storeu_pd(c3.add(4), acc31);
                    }

                    j += 8;
                }
                while j + 4 <= j_end {
                    let c0 = unsafe { c_base.add(i * n + j) };
                    let c1 = unsafe { c_base.add((i + 1) * n + j) };
                    let c2 = unsafe { c_base.add((i + 2) * n + j) };
                    let c3 = unsafe { c_base.add((i + 3) * n + j) };

                    let mut acc0 = unsafe { _mm256_loadu_pd(c0) };
                    let mut acc1 = unsafe { _mm256_loadu_pd(c1) };
                    let mut acc2 = unsafe { _mm256_loadu_pd(c2) };
                    let mut acc3 = unsafe { _mm256_loadu_pd(c3) };

                    for p in p0..p_end {
                        let bv = unsafe { _mm256_loadu_pd(b_base.add(p * n + j)) };
                        acc0 = _mm256_fmadd_pd(_mm256_set1_pd(a[i * k + p]), bv, acc0);
                        acc1 = _mm256_fmadd_pd(_mm256_set1_pd(a[(i + 1) * k + p]), bv, acc1);
                        acc2 = _mm256_fmadd_pd(_mm256_set1_pd(a[(i + 2) * k + p]), bv, acc2);
                        acc3 = _mm256_fmadd_pd(_mm256_set1_pd(a[(i + 3) * k + p]), bv, acc3);
                    }

                    unsafe {
                        _mm256_storeu_pd(c0, acc0);
                        _mm256_storeu_pd(c1, acc1);
                        _mm256_storeu_pd(c2, acc2);
                        _mm256_storeu_pd(c3, acc3);
                    }
                    j += 4;
                }
                if j < j_end {
                    for row in i..i + 4 {
                        for p in p0..p_end {
                            let av = a[row * k + p];
                            for col in j..j_end {
                                unsafe {
                                    let dst = c_base.add(row * n + col);
                                    *dst = av.mul_add(*b_base.add(p * n + col), *dst);
                                }
                            }
                        }
                    }
                }
                i += 4;
            }
            while i < m {
                let mut j = j0;
                while j + 4 <= j_end {
                    let cp = unsafe { c_base.add(i * n + j) };
                    let mut acc = unsafe { _mm256_loadu_pd(cp) };
                    for p in p0..p_end {
                        let bv = unsafe { _mm256_loadu_pd(b_base.add(p * n + j)) };
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(a[i * k + p]), bv, acc);
                    }
                    unsafe { _mm256_storeu_pd(cp, acc) };
                    j += 4;
                }
                if j < j_end {
                    for p in p0..p_end {
                        let av = a[i * k + p];
                        for col in j..j_end {
                            unsafe {
                                let dst = c_base.add(i * n + col);
                                *dst = av.mul_add(*b_base.add(p * n + col), *dst);
                            }
                        }
                    }
                }
                i += 1;
            }

            j0 = j_end;
        }
        p0 = p_end;
    }
}

/// Strided row-major GEMM: `C = beta * C + alpha * opA(A) @ opB(B)`.
///
/// - If `!trans_a`, `A` is `m × k` with row stride `lda`.
/// - If `trans_a`, `A` is `k × m` with row stride `lda`.
/// - If `!trans_b`, `B` is `k × n` with row stride `ldb`.
/// - If `trans_b`, `B` is `n × k` with row stride `ldb`.
/// - `C` is `m × n` with row stride `ldc`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_strided<T: LinalgFloat>(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: &[T],
    lda: usize,
    b: &[T],
    ldb: usize,
    beta: T,
    c: &mut [T],
    ldc: usize,
    allow_parallel: bool,
    scratch: &mut GemmScratch<T>,
) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 || alpha == T::ZERO {
        if beta == T::ZERO {
            for r in 0..m {
                c[r * ldc..r * ldc + n].fill(T::ZERO);
            }
        } else if beta != T::ONE {
            for r in 0..m {
                for v in &mut c[r * ldc..r * ldc + n] {
                    *v *= beta;
                }
            }
        }
        return;
    }

    // Small-problem inline fast path avoids packing overhead.
    if m.saturating_mul(n).saturating_mul(k) < 1024 {
        if beta == T::ZERO {
            for r in 0..m {
                c[r * ldc..r * ldc + n].fill(T::ZERO);
            }
        } else if beta != T::ONE {
            for r in 0..m {
                for v in &mut c[r * ldc..r * ldc + n] {
                    *v *= beta;
                }
            }
        }
        if !trans_a && !trans_b {
            for i in 0..m {
                let c_row = &mut c[i * ldc..i * ldc + n];
                for p in 0..k {
                    let av = alpha * a[i * lda + p];
                    let b_row = &b[p * ldb..p * ldb + n];
                    for (dst, &bv) in c_row.iter_mut().zip(b_row) {
                        *dst = av.mul_add(bv, *dst);
                    }
                }
            }
        } else if !trans_a && trans_b {
            for i in 0..m {
                let a_row = &a[i * lda..i * lda + k];
                for j in 0..n {
                    let b_row = &b[j * ldb..j * ldb + k];
                    let mut sum = T::ZERO;
                    for (&av, &bv) in a_row.iter().zip(b_row) {
                        sum = av.mul_add(bv, sum);
                    }
                    c[i * ldc + j] = alpha.mul_add(sum, c[i * ldc + j]);
                }
            }
        } else if trans_a && !trans_b {
            for p in 0..k {
                let b_row = &b[p * ldb..p * ldb + n];
                for i in 0..m {
                    let av = alpha * a[p * lda + i];
                    let c_row = &mut c[i * ldc..i * ldc + n];
                    for (dst, &bv) in c_row.iter_mut().zip(b_row) {
                        *dst = av.mul_add(bv, *dst);
                    }
                }
            }
        } else {
            for i in 0..m {
                for j in 0..n {
                    let b_row = &b[j * ldb..j * ldb + k];
                    let mut sum = T::ZERO;
                    for (p, &bv) in b_row.iter().enumerate() {
                        sum = a[p * lda + i].mul_add(bv, sum);
                    }
                    c[i * ldc + j] = alpha.mul_add(sum, c[i * ldc + j]);
                }
            }
        }
        return;
    }

    // Pack into contiguous scratch buffers and dispatch to the SIMD BLAS-3 GEMM.
    scratch.a.resize(m * k, T::ZERO);
    if !trans_a {
        for i in 0..m {
            scratch.a[i * k..(i + 1) * k].copy_from_slice(&a[i * lda..i * lda + k]);
        }
    } else {
        for p in 0..k {
            for i in 0..m {
                scratch.a[i * k + p] = a[p * lda + i];
            }
        }
    }

    scratch.b.resize(k * n, T::ZERO);
    if !trans_b {
        for p in 0..k {
            scratch.b[p * n..(p + 1) * n].copy_from_slice(&b[p * ldb..p * ldb + n]);
        }
    } else {
        for j in 0..n {
            for p in 0..k {
                scratch.b[p * n + j] = b[j * ldb + p];
            }
        }
    }

    scratch.c.resize(m * n, T::ZERO);
    T::gemm_contiguous(
        &scratch.a[..m * k],
        &scratch.b[..k * n],
        &mut scratch.c[..m * n],
        m,
        k,
        n,
        allow_parallel,
    );

    if beta == T::ZERO && alpha == T::ONE {
        for i in 0..m {
            c[i * ldc..i * ldc + n].copy_from_slice(&scratch.c[i * n..(i + 1) * n]);
        }
    } else if beta == T::ONE && alpha == T::NEG_ONE {
        for i in 0..m {
            let dst = &mut c[i * ldc..i * ldc + n];
            let src = &scratch.c[i * n..(i + 1) * n];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d -= s;
            }
        }
    } else if beta == T::ONE && alpha == T::ONE {
        for i in 0..m {
            let dst = &mut c[i * ldc..i * ldc + n];
            let src = &scratch.c[i * n..(i + 1) * n];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += s;
            }
        }
    } else if beta == T::ZERO {
        for i in 0..m {
            let dst = &mut c[i * ldc..i * ldc + n];
            let src = &scratch.c[i * n..(i + 1) * n];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = alpha * s;
            }
        }
    } else {
        for i in 0..m {
            let dst = &mut c[i * ldc..i * ldc + n];
            let src = &scratch.c[i * n..(i + 1) * n];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = alpha.mul_add(s, beta * *d);
            }
        }
    }
}

/// Symmetric rank-k subtraction on the lower or upper triangle of `C[n, n]`:
/// - `lower == true`: `C_lower -= A @ A^T` where `A` is `n × k` (`lda`).
/// - `lower == false`: `C_upper -= A^T @ A` where `A` is `k × n` (`lda`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn syrk_sub_tri<T: LinalgFloat>(
    lower: bool,
    n: usize,
    k: usize,
    a: &[T],
    lda: usize,
    c: &mut [T],
    ldc: usize,
    allow_parallel: bool,
    scratch: &mut GemmScratch<T>,
) {
    if n == 0 || k == 0 {
        return;
    }
    let nb = T::BLOCK_SIZE;
    if lower {
        let mut j = 0;
        while j < n {
            let jb = nb.min(n - j);
            // Diagonal tile [j..j+jb, j..j+jb] (lower triangle only).
            for r in 0..jb {
                let a_r = &a[(j + r) * lda..(j + r) * lda + k];
                for col in 0..=r {
                    let a_c = &a[(j + col) * lda..(j + col) * lda + k];
                    let mut sum = T::ZERO;
                    for (&x, &y) in a_r.iter().zip(a_c) {
                        sum = x.mul_add(y, sum);
                    }
                    c[(j + r) * ldc + (j + col)] -= sum;
                }
            }
            // Off-diagonal rectangular block [j+jb..n, j..j+jb] via BLAS-3 GEMM.
            let rem = n - j - jb;
            if rem > 0 {
                gemm_strided(
                    false,
                    true,
                    rem,
                    jb,
                    k,
                    T::NEG_ONE,
                    &a[(j + jb) * lda..],
                    lda,
                    &a[j * lda..],
                    lda,
                    T::ONE,
                    &mut c[(j + jb) * ldc + j..],
                    ldc,
                    allow_parallel,
                    scratch,
                );
            }
            j += jb;
        }
    } else {
        let mut i = 0;
        while i < n {
            let ib = nb.min(n - i);
            // Diagonal tile [i..i+ib, i..i+ib] (upper triangle only).
            for p in 0..k {
                let row = &a[p * lda..p * lda + n];
                for r in 0..ib {
                    let ar = row[i + r];
                    let c_slice = &mut c[(i + r) * ldc + (i + r)..(i + r) * ldc + (i + ib)];
                    let a_slice = &row[i + r..i + ib];
                    for (dst, &ac) in c_slice.iter_mut().zip(a_slice) {
                        *dst -= ar * ac;
                    }
                }
            }
            // Off-diagonal rectangular block [i..i+ib, i+ib..n] via BLAS-3 GEMM.
            let rem = n - i - ib;
            if rem > 0 {
                gemm_strided(
                    true,
                    false,
                    ib,
                    rem,
                    k,
                    T::NEG_ONE,
                    &a[i..],
                    lda,
                    &a[i + ib..],
                    lda,
                    T::ONE,
                    &mut c[i * ldc + (i + ib)..],
                    ldc,
                    allow_parallel,
                    scratch,
                );
            }
            i += ib;
        }
    }
}

/// Blocked BLAS-3 triangular solve in place:
/// - `left == true`: solves `op(A) @ X = X` (`A` is `n × n`, `X` is `n × rhs`).
/// - `left == false`: solves `X @ op(A) = X` (`A` is `n × n`, `X` is `rhs × n`).
///
/// `upper` refers to the stored triangle of `A` (before any transpose `trans_a`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn trsm_blocked<T: LinalgFloat>(
    left: bool,
    upper: bool,
    trans_a: bool,
    unit_diag: bool,
    n: usize,
    rhs: usize,
    a: &[T],
    lda: usize,
    x: &mut [T],
    ldx: usize,
    allow_parallel: bool,
    scratch: &mut GemmScratch<T>,
) {
    if n == 0 || rhs == 0 {
        return;
    }
    let eff_upper = upper ^ trans_a;
    let nb = T::BLOCK_SIZE;

    if left {
        if !eff_upper {
            // Solve M @ X = X where M = op(A) is lower triangular.
            let mut i = 0;
            while i < n {
                let ib = nb.min(n - i);
                // Unblocked diagonal panel solve.
                for r in 0..ib {
                    let row = i + r;
                    for k in 0..r {
                        let m_rk = if !trans_a {
                            a[row * lda + (i + k)]
                        } else {
                            a[(i + k) * lda + row]
                        };
                        if m_rk != T::ZERO {
                            let (top, bot) = x.split_at_mut(row * ldx);
                            let x_k = &top[(i + k) * ldx..(i + k) * ldx + rhs];
                            let x_r = &mut bot[..rhs];
                            for (dst, &src) in x_r.iter_mut().zip(x_k) {
                                *dst -= m_rk * src;
                            }
                        }
                    }
                    if !unit_diag {
                        let diag = a[row * lda + row];
                        for dst in &mut x[row * ldx..row * ldx + rhs] {
                            *dst /= diag;
                        }
                    }
                }
                let rem = n - i - ib;
                if rem > 0 {
                    let (x_top, x_bot) = x.split_at_mut((i + ib) * ldx);
                    let a_sub = if !trans_a {
                        &a[(i + ib) * lda + i..]
                    } else {
                        &a[i * lda + (i + ib)..]
                    };
                    gemm_strided(
                        trans_a,
                        false,
                        rem,
                        rhs,
                        ib,
                        T::NEG_ONE,
                        a_sub,
                        lda,
                        &x_top[i * ldx..],
                        ldx,
                        T::ONE,
                        x_bot,
                        ldx,
                        allow_parallel,
                        scratch,
                    );
                }
                i += ib;
            }
        } else {
            // Solve M @ X = X where M = op(A) is upper triangular.
            let mut end = n;
            while end > 0 {
                let ib = nb.min(end);
                let i = end - ib;
                for r in (0..ib).rev() {
                    let row = i + r;
                    for k in r + 1..ib {
                        let m_rk = if !trans_a {
                            a[row * lda + (i + k)]
                        } else {
                            a[(i + k) * lda + row]
                        };
                        if m_rk != T::ZERO {
                            let (top, bot) = x.split_at_mut((i + k) * ldx);
                            let x_r = &mut top[row * ldx..row * ldx + rhs];
                            let x_k = &bot[..rhs];
                            for (dst, &src) in x_r.iter_mut().zip(x_k) {
                                *dst -= m_rk * src;
                            }
                        }
                    }
                    if !unit_diag {
                        let diag = a[row * lda + row];
                        for dst in &mut x[row * ldx..row * ldx + rhs] {
                            *dst /= diag;
                        }
                    }
                }
                if i > 0 {
                    let (x_top, x_bot) = x.split_at_mut(i * ldx);
                    let a_sub = if !trans_a { &a[i..] } else { &a[i * lda..] };
                    gemm_strided(
                        trans_a,
                        false,
                        i,
                        rhs,
                        ib,
                        T::NEG_ONE,
                        a_sub,
                        lda,
                        x_bot,
                        ldx,
                        T::ONE,
                        x_top,
                        ldx,
                        allow_parallel,
                        scratch,
                    );
                }
                end = i;
            }
        }
    } else if !eff_upper {
        // Solve X @ M = X where M = op(A) is lower triangular (`X` is `rhs × n`).
        let mut x_panel = Vec::new();
        let mut end = n;
        while end > 0 {
            let jb = nb.min(end);
            let j = end - jb;
            for row in 0..rhs {
                let x_row = &mut x[row * ldx..row * ldx + n];
                for c in (0..jb).rev() {
                    let col = j + c;
                    let mut acc = x_row[col];
                    for k in c + 1..jb {
                        let m_kc = if !trans_a {
                            a[(j + k) * lda + col]
                        } else {
                            a[col * lda + (j + k)]
                        };
                        acc -= x_row[j + k] * m_kc;
                    }
                    if !unit_diag {
                        acc /= a[col * lda + col];
                    }
                    x_row[col] = acc;
                }
            }
            if j > 0 {
                // X[:, 0..j] -= X[:, j..j+jb] @ M[j..j+jb, 0..j].
                // Copy X[:, j..j+jb] into a reused panel buffer since X[:, 0..j] and X[:, j..j+jb]
                // overlap the same backing slice.
                x_panel.resize(rhs * jb, T::ZERO);
                for row in 0..rhs {
                    x_panel[row * jb..(row + 1) * jb]
                        .copy_from_slice(&x[row * ldx + j..row * ldx + j + jb]);
                }
                let a_sub = if !trans_a { &a[j * lda..] } else { &a[j..] };
                gemm_strided(
                    false,
                    trans_a,
                    rhs,
                    j,
                    jb,
                    T::NEG_ONE,
                    &x_panel,
                    jb,
                    a_sub,
                    lda,
                    T::ONE,
                    x,
                    ldx,
                    allow_parallel,
                    scratch,
                );
            }
            end = j;
        }
    } else {
        // Solve X @ M = X where M = op(A) is upper triangular (`X` is `rhs × n`).
        let mut x_panel = Vec::new();
        let mut j = 0;
        while j < n {
            let jb = nb.min(n - j);
            for row in 0..rhs {
                let x_row = &mut x[row * ldx..row * ldx + n];
                for c in 0..jb {
                    let col = j + c;
                    let mut acc = x_row[col];
                    for k in 0..c {
                        let m_kc = if !trans_a {
                            a[(j + k) * lda + col]
                        } else {
                            a[col * lda + (j + k)]
                        };
                        acc -= x_row[j + k] * m_kc;
                    }
                    if !unit_diag {
                        acc /= a[col * lda + col];
                    }
                    x_row[col] = acc;
                }
            }
            let rem = n - j - jb;
            if rem > 0 {
                x_panel.resize(rhs * jb, T::ZERO);
                for row in 0..rhs {
                    x_panel[row * jb..(row + 1) * jb]
                        .copy_from_slice(&x[row * ldx + j..row * ldx + j + jb]);
                }
                let a_sub = if !trans_a {
                    &a[j * lda + (j + jb)..]
                } else {
                    &a[(j + jb) * lda + j..]
                };
                gemm_strided(
                    false,
                    trans_a,
                    rhs,
                    rem,
                    jb,
                    T::NEG_ONE,
                    &x_panel,
                    jb,
                    a_sub,
                    lda,
                    T::ONE,
                    &mut x[j + jb..],
                    ldx,
                    allow_parallel,
                    scratch,
                );
            }
            j += jb;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gen_f64(seed: u64, len: usize) -> Vec<f64> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
                2.0 * u - 1.0
            })
            .collect()
    }

    #[test]
    fn gemm_contiguous_f32_and_f64_match_generic_across_tails_and_parallel_thresholds() {
        for &(m, k, n) in &[
            (1, 1, 1),
            (3, 7, 5),
            (4, 13, 9),
            (7, 65, 15),
            (33, 70, 67),
            (71, 73, 69),
            // `m >= 2 * MC (128)` forces real multi-worker fan-out in `task_runtime`.
            (133, 69, 67),
        ] {
            let a64 = gen_f64(0x100 + m as u64, m * k);
            let b64 = gen_f64(0x200 + n as u64, k * n);
            let mut ref64 = vec![f64::NAN; m * n];
            gemm_tiled_generic(&a64, &b64, &mut ref64, m, k, n);
            for allow_parallel in [false, true] {
                let mut got64 = vec![f64::NAN; m * n];
                f64::gemm_contiguous(&a64, &b64, &mut got64, m, k, n, allow_parallel);
                for (idx, (&g, &r)) in got64.iter().zip(&ref64).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        r.to_bits(),
                        "f64 bit mismatch at ({m},{k},{n}) par={allow_parallel} idx={idx}: got={g} ref={r}"
                    );
                }
            }

            let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
            let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
            let mut ref32 = vec![f32::NAN; m * n];
            gemm_tiled_generic(&a32, &b32, &mut ref32, m, k, n);
            for allow_parallel in [false, true] {
                let mut got32 = vec![f32::NAN; m * n];
                f32::gemm_contiguous(&a32, &b32, &mut got32, m, k, n, allow_parallel);
                let tol = 1e-4f32 * (k as f32).sqrt();
                for (idx, (&g, &r)) in got32.iter().zip(&ref32).enumerate() {
                    assert!(
                        (g - r).abs() <= tol,
                        "f32 mismatch at ({m},{k},{n}) par={allow_parallel} idx={idx}: got={g} ref={r}"
                    );
                    #[cfg(all(not(miri), target_arch = "aarch64"))]
                    assert_eq!(
                        g.to_bits(),
                        r.to_bits(),
                        "aarch64 NEON f32 must be bit-identical to FMA generic at ({m},{k},{n}) par={allow_parallel} idx={idx}"
                    );
                }
            }
        }
    }
}
