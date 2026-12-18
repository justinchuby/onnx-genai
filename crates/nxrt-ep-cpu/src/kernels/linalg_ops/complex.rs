//! Fast blocked BLAS-3 complex linear algebra (`complex64` / `complex128`) for
//! `pkg.torch.aten` opset-1 operators when `complex = 1`.
//!
//! Complex matrices are packed in the runtime's interleaved `[..., M, N, 2]`
//! `[real, imag]` layout. BLAS-3 updates split panels into planar real/imag
//! scratch buffers and dispatch to [`LinalgFloat::gemm_contiguous`] so complex
//! factorizations inherit AVX2+FMA `x86_sgemm` / `dgemm` throughput while
//! remaining 100% portable.

use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use super::blas::LinalgFloat;
use super::decompositions::{DecompError, bidiag_svd_qr_solve, tridiag_ql_solve};

/// Complex scalar `re + i * im` over `f32` or `f64`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Complex<T> {
    pub(crate) re: T,
    pub(crate) im: T,
}

impl<T: LinalgFloat> Complex<T> {
    pub(crate) const ZERO: Self = Self {
        re: T::ZERO,
        im: T::ZERO,
    };
    pub(crate) const ONE: Self = Self {
        re: T::ONE,
        im: T::ZERO,
    };
    pub(crate) const NEG_ONE: Self = Self {
        re: T::NEG_ONE,
        im: T::ZERO,
    };

    #[inline(always)]
    pub(crate) const fn new(re: T, im: T) -> Self {
        Self { re, im }
    }

    #[inline(always)]
    pub(crate) const fn from_real(re: T) -> Self {
        Self { re, im: T::ZERO }
    }

    #[inline(always)]
    pub(crate) fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline(always)]
    pub(crate) fn norm_sq(self) -> T {
        self.re.mul_add(self.re, self.im * self.im)
    }

    #[inline(always)]
    pub(crate) fn abs(self) -> T {
        self.re.hypot(self.im)
    }

    #[inline(always)]
    pub(crate) fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    #[inline(always)]
    pub(crate) fn is_zero(self) -> bool {
        self.re == T::ZERO && self.im == T::ZERO
    }

    #[inline(always)]
    pub(crate) fn scale_real(self, s: T) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline(always)]
    pub(crate) fn div_real(self, s: T) -> Self {
        Self {
            re: self.re / s,
            im: self.im / s,
        }
    }

    /// Exact overflow-safe LAPACK L1 pivot norm key `(sum, half_sum)`:
    /// compares `|re| + |im|` directly when finite (preserving distinct subnormals),
    /// and breaks overflowing `Inf` ties via `0.5 * |re| + 0.5 * |im|`.
    #[inline(always)]
    pub(crate) fn abs1_pair(self) -> (T, T) {
        let ar = self.re.abs();
        let ai = self.im.abs();
        let half = T::from_f64(0.5);
        (ar + ai, ar * half + ai * half)
    }

    #[inline(always)]
    pub(crate) fn abs1_pair_gt(cand: (T, T), best: (T, T)) -> bool {
        cand.0 > best.0 || (cand.0 == best.0 && !cand.0.is_finite() && cand.1 > best.1)
    }

    #[inline(always)]
    pub(crate) fn div_pivot(self, pivot: Self) -> Self {
        if pivot.is_finite() {
            if self.re == pivot.re && self.im == pivot.im {
                return Self::ONE;
            }
            if self.re == -pivot.re && self.im == -pivot.im {
                return Self::NEG_ONE;
            }
        }
        self.div(pivot)
    }

    /// LAPACK `xLADIV` (`DLADIV`/`SLADIV`, Baudin-Smith) overflow/underflow-safe
    /// complex division (`self / rhs`).
    #[inline]
    pub(crate) fn div(self, rhs: Self) -> Self {
        #[inline(always)]
        fn ladiv2<T: LinalgFloat>(a: T, b: T, c: T, d: T, r: T, t: T) -> T {
            if r != T::ZERO {
                let br = b * r;
                if br != T::ZERO {
                    (a + br) * t
                } else {
                    a * t + (b * t) * r
                }
            } else if d == T::ZERO {
                a * t
            } else {
                (a + d * (b / c)) * t
            }
        }

        #[inline(always)]
        fn ladiv1<T: LinalgFloat>(a: T, b: T, c: T, d: T) -> (T, T) {
            let r = d / c;
            let t = T::ONE / d.mul_add(r, c);
            let p = ladiv2(a, b, c, d, r, t);
            let q = ladiv2(b, -a, c, d, r, t);
            (p, q)
        }

        let ab = self.re.abs().max(self.im.abs());
        let cd = rhs.re.abs().max(rhs.im.abs());
        let half = T::from_f64(0.5);
        let two = T::from_f64(2.0);
        let max_half = T::MAX * half;
        let min_safe = (T::MIN_POSITIVE * two) / T::EPSILON;
        let up_scale = two / (T::EPSILON * T::EPSILON);

        let mut a = self;
        let mut b = rhs;
        let mut a_shift: i8 = 0;
        let mut b_shift: i8 = 0;

        if cd > T::ZERO && ab.is_finite() && cd.is_finite() {
            if ab >= max_half {
                a = a.scale_real(half);
                a_shift = 1;
            } else if ab > T::ZERO && ab <= min_safe {
                a = a.scale_real(up_scale);
                a_shift = -1;
            }
            if cd >= max_half {
                b = b.scale_real(half);
                b_shift = 1;
            } else if cd <= min_safe {
                b = b.scale_real(up_scale);
                b_shift = -1;
            }
        }

        let (p, q_im) = if b.im.abs() <= b.re.abs() {
            ladiv1(a.re, a.im, b.re, b.im)
        } else {
            ladiv1(a.im, -a.re, b.im, -b.re)
        };
        let mut q = Self { re: p, im: q_im };

        if a_shift != b_shift {
            match a_shift {
                1 => q = q.scale_real(two),
                -1 => q = q.div_real(up_scale),
                _ => {}
            }
            match b_shift {
                1 => q = q.scale_real(half),
                -1 => q = q.scale_real(up_scale),
                _ => {}
            }
        }
        q
    }
}

impl<T: LinalgFloat> Add for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl<T: LinalgFloat> AddAssign for Complex<T> {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl<T: LinalgFloat> Sub for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl<T: LinalgFloat> SubAssign for Complex<T> {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl<T: LinalgFloat> Mul for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re.mul_add(rhs.re, -(self.im * rhs.im)),
            im: self.re.mul_add(rhs.im, self.im * rhs.re),
        }
    }
}

impl<T: LinalgFloat> Neg for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

pub(crate) fn from_interleaved<T: LinalgFloat>(flat: &[T]) -> Vec<Complex<T>> {
    debug_assert_eq!(flat.len() % 2, 0);
    flat.chunks_exact(2)
        .map(|pair| Complex::new(pair[0], pair[1]))
        .collect()
}

pub(crate) fn to_interleaved<T: LinalgFloat>(src: &[Complex<T>]) -> Vec<T> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &c in src {
        out.push(c.re);
        out.push(c.im);
    }
    out
}

/// Matrix operand modifier for complex BLAS-3 routines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MatOp {
    NoTrans,
    ConjTrans,
}

/// Reusable planar scratch buffers for complex BLAS-3 GEMM.
#[derive(Default)]
pub(crate) struct ComplexGemmScratch<T> {
    ar: Vec<T>,
    ai: Vec<T>,
    br: Vec<T>,
    bi: Vec<T>,
    cr: Vec<T>,
    ci: Vec<T>,
    tmp: Vec<T>,
}

#[inline]
fn div_complex_by_real<T: LinalgFloat>(vals: &mut [Complex<T>], scale: T) {
    let inv = T::ONE / scale;
    if inv.is_finite() {
        for v in vals.iter_mut() {
            v.re *= inv;
            v.im *= inv;
        }
    } else {
        for v in vals.iter_mut() {
            v.re /= scale;
            v.im /= scale;
        }
    }
}

#[inline]
fn read_op<T: LinalgFloat>(
    a: &[Complex<T>],
    lda: usize,
    r: usize,
    c: usize,
    op: MatOp,
) -> Complex<T> {
    match op {
        MatOp::NoTrans => a[r * lda + c],
        MatOp::ConjTrans => a[c * lda + r].conj(),
    }
}

/// Strided row-major complex GEMM: `C = beta * C + alpha * opA(A) @ opB(B)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cgemm_strided<T: LinalgFloat>(
    op_a: MatOp,
    op_b: MatOp,
    m: usize,
    n: usize,
    k: usize,
    alpha: Complex<T>,
    a: &[Complex<T>],
    lda: usize,
    b: &[Complex<T>],
    ldb: usize,
    beta: Complex<T>,
    c: &mut [Complex<T>],
    ldc: usize,
    allow_parallel: bool,
    scratch: &mut ComplexGemmScratch<T>,
) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 || alpha.is_zero() {
        if beta.is_zero() {
            for r in 0..m {
                c[r * ldc..r * ldc + n].fill(Complex::ZERO);
            }
        } else if beta != Complex::ONE {
            for r in 0..m {
                for v in &mut c[r * ldc..r * ldc + n] {
                    *v = *v * beta;
                }
            }
        }
        return;
    }

    // Small-problem inline path avoids planar packing overhead.
    if m.saturating_mul(n).saturating_mul(k) < 256 {
        if beta.is_zero() {
            for r in 0..m {
                c[r * ldc..r * ldc + n].fill(Complex::ZERO);
            }
        } else if beta != Complex::ONE {
            for r in 0..m {
                for v in &mut c[r * ldc..r * ldc + n] {
                    *v = *v * beta;
                }
            }
        }
        for i in 0..m {
            for j in 0..n {
                let mut sum = Complex::ZERO;
                for p in 0..k {
                    let av = read_op(a, lda, i, p, op_a);
                    let bv = read_op(b, ldb, p, j, op_b);
                    sum += av * bv;
                }
                c[i * ldc + j] += alpha * sum;
            }
        }
        return;
    }

    // Pack into planar real/imag buffers and invoke SIMD real GEMM (4× GEMM).
    scratch.ar.resize(m * k, T::ZERO);
    scratch.ai.resize(m * k, T::ZERO);
    match op_a {
        MatOp::NoTrans => {
            for i in 0..m {
                let row = &a[i * lda..i * lda + k];
                let dr = &mut scratch.ar[i * k..(i + 1) * k];
                let di = &mut scratch.ai[i * k..(i + 1) * k];
                for p in 0..k {
                    dr[p] = row[p].re;
                    di[p] = row[p].im;
                }
            }
        }
        MatOp::ConjTrans => {
            for p in 0..k {
                for i in 0..m {
                    let v = a[p * lda + i];
                    scratch.ar[i * k + p] = v.re;
                    scratch.ai[i * k + p] = -v.im;
                }
            }
        }
    }

    scratch.br.resize(k * n, T::ZERO);
    scratch.bi.resize(k * n, T::ZERO);
    match op_b {
        MatOp::NoTrans => {
            for p in 0..k {
                let row = &b[p * ldb..p * ldb + n];
                let dr = &mut scratch.br[p * n..(p + 1) * n];
                let di = &mut scratch.bi[p * n..(p + 1) * n];
                for j in 0..n {
                    dr[j] = row[j].re;
                    di[j] = row[j].im;
                }
            }
        }
        MatOp::ConjTrans => {
            for j in 0..n {
                for p in 0..k {
                    let v = b[j * ldb + p];
                    scratch.br[p * n + j] = v.re;
                    scratch.bi[p * n + j] = -v.im;
                }
            }
        }
    }

    let mn = m * n;
    scratch.cr.resize(mn, T::ZERO);
    scratch.ci.resize(mn, T::ZERO);
    scratch.tmp.resize(mn, T::ZERO);

    // cr = ar @ br - ai @ bi
    T::gemm_contiguous(
        &scratch.ar[..m * k],
        &scratch.br[..k * n],
        &mut scratch.cr[..mn],
        m,
        k,
        n,
        allow_parallel,
    );
    T::gemm_contiguous(
        &scratch.ai[..m * k],
        &scratch.bi[..k * n],
        &mut scratch.tmp[..mn],
        m,
        k,
        n,
        allow_parallel,
    );
    for (r, &t) in scratch.cr[..mn].iter_mut().zip(&scratch.tmp[..mn]) {
        *r -= t;
    }

    // ci = ar @ bi + ai @ br
    T::gemm_contiguous(
        &scratch.ar[..m * k],
        &scratch.bi[..k * n],
        &mut scratch.ci[..mn],
        m,
        k,
        n,
        allow_parallel,
    );
    T::gemm_contiguous(
        &scratch.ai[..m * k],
        &scratch.br[..k * n],
        &mut scratch.tmp[..mn],
        m,
        k,
        n,
        allow_parallel,
    );
    for (im, &t) in scratch.ci[..mn].iter_mut().zip(&scratch.tmp[..mn]) {
        *im += t;
    }

    if beta.is_zero() && alpha == Complex::ONE {
        for i in 0..m {
            let dst = &mut c[i * ldc..i * ldc + n];
            let sr = &scratch.cr[i * n..(i + 1) * n];
            let si = &scratch.ci[i * n..(i + 1) * n];
            for j in 0..n {
                dst[j] = Complex::new(sr[j], si[j]);
            }
        }
    } else if beta == Complex::ONE && alpha == Complex::NEG_ONE {
        for i in 0..m {
            let dst = &mut c[i * ldc..i * ldc + n];
            let sr = &scratch.cr[i * n..(i + 1) * n];
            let si = &scratch.ci[i * n..(i + 1) * n];
            for j in 0..n {
                dst[j].re -= sr[j];
                dst[j].im -= si[j];
            }
        }
    } else if beta == Complex::ONE && alpha == Complex::ONE {
        for i in 0..m {
            let dst = &mut c[i * ldc..i * ldc + n];
            let sr = &scratch.cr[i * n..(i + 1) * n];
            let si = &scratch.ci[i * n..(i + 1) * n];
            for j in 0..n {
                dst[j].re += sr[j];
                dst[j].im += si[j];
            }
        }
    } else {
        for i in 0..m {
            let dst = &mut c[i * ldc..i * ldc + n];
            let sr = &scratch.cr[i * n..(i + 1) * n];
            let si = &scratch.ci[i * n..(i + 1) * n];
            for j in 0..n {
                let prod = alpha * Complex::new(sr[j], si[j]);
                dst[j] = if beta.is_zero() {
                    prod
                } else {
                    dst[j] * beta + prod
                };
            }
        }
    }
}

/// Hermitian rank-k subtraction on the lower or upper triangle of `C[n, n]`:
/// - `lower == true`: `C_lower -= A @ A^H` where `A` is `n × k` (`lda`).
/// - `lower == false`: `C_upper -= A^H @ A` where `A` is `k × n` (`lda`).
#[allow(clippy::too_many_arguments)]
fn cherk_sub_tri<T: LinalgFloat>(
    lower: bool,
    n: usize,
    k: usize,
    a: &[Complex<T>],
    lda: usize,
    c: &mut [Complex<T>],
    ldc: usize,
    allow_parallel: bool,
    scratch: &mut ComplexGemmScratch<T>,
) {
    if n == 0 || k == 0 {
        return;
    }
    let nb = T::BLOCK_SIZE;
    if lower {
        let mut j = 0;
        while j < n {
            let jb = nb.min(n - j);
            for r in 0..jb {
                let a_r = &a[(j + r) * lda..(j + r) * lda + k];
                // Strict lower entries inside tile.
                for col in 0..r {
                    let a_c = &a[(j + col) * lda..(j + col) * lda + k];
                    let mut sum = Complex::ZERO;
                    for (&x, &y) in a_r.iter().zip(a_c) {
                        sum += x * y.conj();
                    }
                    c[(j + r) * ldc + (j + col)] -= sum;
                }
                // Preserve trailing diagonal imaginary lanes until each pivot is validated.
                let mut dsum = T::ZERO;
                for &x in a_r {
                    dsum += x.norm_sq();
                }
                c[(j + r) * ldc + (j + r)].re -= dsum;
            }
            let rem = n - j - jb;
            if rem > 0 {
                cgemm_strided(
                    MatOp::NoTrans,
                    MatOp::ConjTrans,
                    rem,
                    jb,
                    k,
                    Complex::NEG_ONE,
                    &a[(j + jb) * lda..],
                    lda,
                    &a[j * lda..],
                    lda,
                    Complex::ONE,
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
            for p in 0..k {
                let row = &a[p * lda..p * lda + n];
                for r in 0..ib {
                    let ar_conj = row[i + r].conj();
                    c[(i + r) * ldc + (i + r)].re -= row[i + r].norm_sq();
                    for col in r + 1..ib {
                        c[(i + r) * ldc + (i + col)] -= ar_conj * row[i + col];
                    }
                }
            }
            let rem = n - i - ib;
            if rem > 0 {
                cgemm_strided(
                    MatOp::ConjTrans,
                    MatOp::NoTrans,
                    ib,
                    rem,
                    k,
                    Complex::NEG_ONE,
                    &a[i..],
                    lda,
                    &a[i + ib..],
                    lda,
                    Complex::ONE,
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

/// Blocked BLAS-3 complex triangular solve in place:
/// - `left == true`: solves `op(A) @ X = X` (`A` is `n × n`, `X` is `n × rhs`).
/// - `left == false`: solves `X @ op(A) = X` (`A` is `n × n`, `X` is `rhs × n`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ctrsm_blocked<T: LinalgFloat>(
    left: bool,
    upper: bool,
    op_a: MatOp,
    unit_diag: bool,
    n: usize,
    rhs: usize,
    a: &[Complex<T>],
    lda: usize,
    x: &mut [Complex<T>],
    ldx: usize,
    allow_parallel: bool,
    scratch: &mut ComplexGemmScratch<T>,
) {
    if n == 0 || rhs == 0 {
        return;
    }
    let trans_a = op_a != MatOp::NoTrans;
    let eff_upper = upper ^ trans_a;
    let nb = T::BLOCK_SIZE;

    if left {
        if !eff_upper {
            let mut i = 0;
            while i < n {
                let ib = nb.min(n - i);
                for r in 0..ib {
                    let row = i + r;
                    for k in 0..r {
                        let m_rk = read_op(a, lda, row, i + k, op_a);
                        if !m_rk.is_zero() {
                            let (top, bot) = x.split_at_mut(row * ldx);
                            let x_k = &top[(i + k) * ldx..(i + k) * ldx + rhs];
                            let x_r = &mut bot[..rhs];
                            for (dst, &src) in x_r.iter_mut().zip(x_k) {
                                *dst -= m_rk * src;
                            }
                        }
                    }
                    if !unit_diag {
                        let diag = read_op(a, lda, row, row, op_a);
                        for dst in &mut x[row * ldx..row * ldx + rhs] {
                            *dst = dst.div(diag);
                        }
                    }
                }
                let rem = n - i - ib;
                if rem > 0 {
                    let (x_top, x_bot) = x.split_at_mut((i + ib) * ldx);
                    let panel_non_finite = (0..ib).any(|r| {
                        x_top[(i + r) * ldx..(i + r) * ldx + rhs]
                            .iter()
                            .any(|v| !v.is_finite())
                    });
                    if panel_non_finite {
                        for r in 0..rem {
                            let row_a = i + ib + r;
                            for p in 0..ib {
                                let coeff = read_op(a, lda, row_a, i + p, op_a);
                                if !coeff.is_zero() {
                                    let src = &x_top[(i + p) * ldx..(i + p) * ldx + rhs];
                                    let dst = &mut x_bot[r * ldx..r * ldx + rhs];
                                    for (d, &s) in dst.iter_mut().zip(src) {
                                        *d -= coeff * s;
                                    }
                                }
                            }
                        }
                    } else {
                        let a_sub = if !trans_a {
                            &a[(i + ib) * lda + i..]
                        } else {
                            &a[i * lda + (i + ib)..]
                        };
                        cgemm_strided(
                            op_a,
                            MatOp::NoTrans,
                            rem,
                            rhs,
                            ib,
                            Complex::NEG_ONE,
                            a_sub,
                            lda,
                            &x_top[i * ldx..],
                            ldx,
                            Complex::ONE,
                            x_bot,
                            ldx,
                            allow_parallel,
                            scratch,
                        );
                    }
                }
                i += ib;
            }
        } else {
            let mut end = n;
            while end > 0 {
                let ib = nb.min(end);
                let i = end - ib;
                for r in (0..ib).rev() {
                    let row = i + r;
                    for k in r + 1..ib {
                        let m_rk = read_op(a, lda, row, i + k, op_a);
                        if !m_rk.is_zero() {
                            let (top, bot) = x.split_at_mut((i + k) * ldx);
                            let x_r = &mut top[row * ldx..row * ldx + rhs];
                            let x_k = &bot[..rhs];
                            for (dst, &src) in x_r.iter_mut().zip(x_k) {
                                *dst -= m_rk * src;
                            }
                        }
                    }
                    if !unit_diag {
                        let diag = read_op(a, lda, row, row, op_a);
                        for dst in &mut x[row * ldx..row * ldx + rhs] {
                            *dst = dst.div(diag);
                        }
                    }
                }
                if i > 0 {
                    let (x_top, x_bot) = x.split_at_mut(i * ldx);
                    let panel_non_finite = (0..ib)
                        .any(|r| x_bot[r * ldx..r * ldx + rhs].iter().any(|v| !v.is_finite()));
                    if panel_non_finite {
                        for r in 0..i {
                            for p in 0..ib {
                                let coeff = read_op(a, lda, r, i + p, op_a);
                                if !coeff.is_zero() {
                                    let src = &x_bot[p * ldx..p * ldx + rhs];
                                    let dst = &mut x_top[r * ldx..r * ldx + rhs];
                                    for (d, &s) in dst.iter_mut().zip(src) {
                                        *d -= coeff * s;
                                    }
                                }
                            }
                        }
                    } else {
                        let a_sub = if !trans_a { &a[i..] } else { &a[i * lda..] };
                        cgemm_strided(
                            op_a,
                            MatOp::NoTrans,
                            i,
                            rhs,
                            ib,
                            Complex::NEG_ONE,
                            a_sub,
                            lda,
                            x_bot,
                            ldx,
                            Complex::ONE,
                            x_top,
                            ldx,
                            allow_parallel,
                            scratch,
                        );
                    }
                }
                end = i;
            }
        }
    } else if !eff_upper {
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
                        let m_kc = read_op(a, lda, j + k, col, op_a);
                        if !m_kc.is_zero() {
                            acc -= x_row[j + k] * m_kc;
                        }
                    }
                    if !unit_diag {
                        let diag = read_op(a, lda, col, col, op_a);
                        acc = acc.div(diag);
                    }
                    x_row[col] = acc;
                }
            }
            if j > 0 {
                let mut x_panel = vec![Complex::ZERO; rhs * jb];
                let mut panel_non_finite = false;
                for row in 0..rhs {
                    let sl = &x[row * ldx + j..row * ldx + j + jb];
                    if !panel_non_finite && sl.iter().any(|v| !v.is_finite()) {
                        panel_non_finite = true;
                    }
                    x_panel[row * jb..(row + 1) * jb].copy_from_slice(sl);
                }
                if panel_non_finite {
                    for row in 0..rhs {
                        for col in 0..j {
                            let mut acc = x[row * ldx + col];
                            for p in 0..jb {
                                let coeff = read_op(a, lda, j + p, col, op_a);
                                if !coeff.is_zero() {
                                    acc -= x_panel[row * jb + p] * coeff;
                                }
                            }
                            x[row * ldx + col] = acc;
                        }
                    }
                } else {
                    let a_sub = if !trans_a { &a[j * lda..] } else { &a[j..] };
                    cgemm_strided(
                        MatOp::NoTrans,
                        op_a,
                        rhs,
                        j,
                        jb,
                        Complex::NEG_ONE,
                        &x_panel,
                        jb,
                        a_sub,
                        lda,
                        Complex::ONE,
                        x,
                        ldx,
                        allow_parallel,
                        scratch,
                    );
                }
            }
            end = j;
        }
    } else {
        let mut j = 0;
        while j < n {
            let jb = nb.min(n - j);
            for row in 0..rhs {
                let x_row = &mut x[row * ldx..row * ldx + n];
                for c in 0..jb {
                    let col = j + c;
                    let mut acc = x_row[col];
                    for k in 0..c {
                        let m_kc = read_op(a, lda, j + k, col, op_a);
                        if !m_kc.is_zero() {
                            acc -= x_row[j + k] * m_kc;
                        }
                    }
                    if !unit_diag {
                        let diag = read_op(a, lda, col, col, op_a);
                        acc = acc.div(diag);
                    }
                    x_row[col] = acc;
                }
            }
            let rem = n - j - jb;
            if rem > 0 {
                let mut x_panel = vec![Complex::ZERO; rhs * jb];
                let mut panel_non_finite = false;
                for row in 0..rhs {
                    let sl = &x[row * ldx + j..row * ldx + j + jb];
                    if !panel_non_finite && sl.iter().any(|v| !v.is_finite()) {
                        panel_non_finite = true;
                    }
                    x_panel[row * jb..(row + 1) * jb].copy_from_slice(sl);
                }
                if panel_non_finite {
                    for row in 0..rhs {
                        for col in 0..rem {
                            let dst_col = j + jb + col;
                            let mut acc = x[row * ldx + dst_col];
                            for p in 0..jb {
                                let coeff = read_op(a, lda, j + p, dst_col, op_a);
                                if !coeff.is_zero() {
                                    acc -= x_panel[row * jb + p] * coeff;
                                }
                            }
                            x[row * ldx + dst_col] = acc;
                        }
                    }
                } else {
                    let a_sub = if !trans_a {
                        &a[j * lda + (j + jb)..]
                    } else {
                        &a[(j + jb) * lda + j..]
                    };
                    cgemm_strided(
                        MatOp::NoTrans,
                        op_a,
                        rhs,
                        rem,
                        jb,
                        Complex::NEG_ONE,
                        &x_panel,
                        jb,
                        a_sub,
                        lda,
                        Complex::ONE,
                        &mut x[j + jb..],
                        ldx,
                        allow_parallel,
                        scratch,
                    );
                }
            }
            j += jb;
        }
    }
}

/// Blocked right-looking complex LU factorization (`CGETRF` / `ZGETRF`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn clu_factor_blocked<T: LinalgFloat>(
    a: &mut [Complex<T>],
    pivots: &mut [i32],
    m: usize,
    n: usize,
    do_pivot: bool,
    fail_on_zero: bool,
    allow_parallel: bool,
    scratch: &mut ComplexGemmScratch<T>,
) -> i32 {
    let k_min = m.min(n);
    if k_min == 0 {
        return 0;
    }
    let nb = T::BLOCK_SIZE;
    let mut info: i32 = 0;
    let mut l11_buf: Vec<Complex<T>> = Vec::new();
    let mut l21_buf: Vec<Complex<T>> = Vec::new();

    let mut j = 0;
    while j < k_min {
        let jb = nb.min(k_min - j);

        for p in 0..jb {
            let col = j + p;
            let mut piv = col;
            if do_pivot {
                let mut best = a[col * n + col].abs1_pair();
                for r in col + 1..m {
                    let cand = a[r * n + col].abs1_pair();
                    if Complex::abs1_pair_gt(cand, best) {
                        best = cand;
                        piv = r;
                    }
                }
            }
            pivots[col] = (piv + 1) as i32;
            if piv != col {
                let (top, bot) = a.split_at_mut(piv * n);
                top[col * n + j..col * n + j + jb].swap_with_slice(&mut bot[j..j + jb]);
            }

            let diag = a[col * n + col];
            if diag.is_zero() {
                if info == 0 {
                    info = (col + 1) as i32;
                }
                if fail_on_zero {
                    return info;
                }
                continue;
            }

            for r in col + 1..m {
                a[r * n + col] = a[r * n + col].div_pivot(diag);
            }

            let rem_panel = j + jb - (col + 1);
            if rem_panel > 0 {
                let (top, bot) = a.split_at_mut((col + 1) * n);
                let piv_row = &top[col * n + col + 1..col * n + j + jb];
                for r_off in 0..(m - col - 1) {
                    let row_slice = &mut bot[r_off * n..(r_off + 1) * n];
                    let factor = row_slice[col];
                    if !factor.is_zero() {
                        let dst = &mut row_slice[col + 1..j + jb];
                        for (d, &u) in dst.iter_mut().zip(piv_row) {
                            *d -= factor * u;
                        }
                    }
                }
            }
        }

        if do_pivot {
            let right_start = j + jb;
            for col in j..j + jb {
                let piv = (pivots[col] - 1) as usize;
                if piv != col {
                    let (top, bot) = a.split_at_mut(piv * n);
                    if j > 0 {
                        top[col * n..col * n + j].swap_with_slice(&mut bot[..j]);
                    }
                    if right_start < n {
                        top[col * n + right_start..(col + 1) * n]
                            .swap_with_slice(&mut bot[right_start..n]);
                    }
                }
            }
        }

        let right_cols = n - (j + jb);
        if right_cols > 0 {
            l11_buf.resize(jb * jb, Complex::ZERO);
            for r in 0..jb {
                l11_buf[r * jb..(r + 1) * jb]
                    .copy_from_slice(&a[(j + r) * n + j..(j + r) * n + j + jb]);
            }
            ctrsm_blocked(
                true,
                false,
                MatOp::NoTrans,
                true,
                jb,
                right_cols,
                &l11_buf,
                jb,
                &mut a[j * n + j + jb..],
                n,
                allow_parallel,
                scratch,
            );

            let bot_rows = m - (j + jb);
            if bot_rows > 0 {
                l21_buf.resize(bot_rows * jb, Complex::ZERO);
                for r in 0..bot_rows {
                    let src_row = (j + jb + r) * n + j;
                    l21_buf[r * jb..(r + 1) * jb].copy_from_slice(&a[src_row..src_row + jb]);
                }
                let (top, bot) = a.split_at_mut((j + jb) * n);
                let u12_non_finite = (0..jb).any(|r| {
                    top[(j + r) * n + j + jb..(j + r) * n + n]
                        .iter()
                        .any(|v| !v.is_finite())
                });
                if u12_non_finite {
                    // Skip zero L21 factors so 0 * Inf cannot contaminate independent rows.
                    for r in 0..bot_rows {
                        let l_row = &l21_buf[r * jb..(r + 1) * jb];
                        let dst = &mut bot[r * n + j + jb..r * n + n];
                        for p in 0..jb {
                            let factor = l_row[p];
                            if !factor.is_zero() {
                                let u_row = &top[(j + p) * n + j + jb..(j + p) * n + n];
                                for (d, &u) in dst.iter_mut().zip(u_row) {
                                    *d -= factor * u;
                                }
                            }
                        }
                    }
                } else {
                    cgemm_strided(
                        MatOp::NoTrans,
                        MatOp::NoTrans,
                        bot_rows,
                        right_cols,
                        jb,
                        Complex::NEG_ONE,
                        &l21_buf,
                        jb,
                        &top[j * n + j + jb..],
                        n,
                        Complex::ONE,
                        &mut bot[j + jb..],
                        n,
                        allow_parallel,
                        scratch,
                    );
                }
            }
        }

        j += jb;
    }

    info
}

/// Invert a complex `n × n` matrix via blocked right-looking LU + blocked TRSM.
pub(crate) fn cinvert_matrix_blocked<T: LinalgFloat>(
    lu: &mut [Complex<T>],
    result: &mut [Complex<T>],
    n: usize,
    allow_parallel: bool,
    scratch: &mut ComplexGemmScratch<T>,
) -> Result<(), usize> {
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        if lu[0].is_zero() {
            return Err(0);
        }
        result[0] = Complex::ONE.div(lu[0]);
        return Ok(());
    }

    let mut pivots = vec![0i32; n];
    let info = clu_factor_blocked(lu, &mut pivots, n, n, true, true, allow_parallel, scratch);
    if info != 0 {
        return Err((info - 1) as usize);
    }

    result.fill(Complex::ZERO);
    let mut perm: Vec<usize> = (0..n).collect();
    for (k, &p) in pivots.iter().enumerate() {
        perm.swap(k, (p - 1) as usize);
    }
    for (row, &col) in perm.iter().enumerate() {
        result[row * n + col] = Complex::ONE;
    }

    ctrsm_blocked(
        true,
        false,
        MatOp::NoTrans,
        true,
        n,
        n,
        lu,
        n,
        result,
        n,
        allow_parallel,
        scratch,
    );
    ctrsm_blocked(
        true,
        true,
        MatOp::NoTrans,
        false,
        n,
        n,
        lu,
        n,
        result,
        n,
        allow_parallel,
        scratch,
    );
    Ok(())
}

/// Solve a complex LU-factored system in place on `x` (`CGETRS` / `ZGETRS`).
/// When `adjoint == true`, solves with conjugate transpose `A^H`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn clu_solve_single<T: LinalgFloat>(
    lu: &[Complex<T>],
    pivots: &[i32],
    x: &mut [Complex<T>],
    n: usize,
    rhs: usize,
    left: bool,
    adjoint: bool,
    allow_parallel: bool,
    scratch: &mut ComplexGemmScratch<T>,
) -> Result<(), (usize, i32)> {
    for (idx, &p) in pivots.iter().enumerate() {
        if p < 1 || (p as usize) > n {
            return Err((idx, p));
        }
    }
    if n == 0 || rhs == 0 {
        return Ok(());
    }

    if left {
        if !adjoint {
            for (k, &p) in pivots.iter().enumerate() {
                let piv = (p - 1) as usize;
                if piv != k {
                    let (a_idx, b_idx) = if k < piv { (k, piv) } else { (piv, k) };
                    let (top, bot) = x.split_at_mut(b_idx * rhs);
                    top[a_idx * rhs..(a_idx + 1) * rhs].swap_with_slice(&mut bot[..rhs]);
                }
            }
            ctrsm_blocked(
                true,
                false,
                MatOp::NoTrans,
                true,
                n,
                rhs,
                lu,
                n,
                x,
                rhs,
                allow_parallel,
                scratch,
            );
            ctrsm_blocked(
                true,
                true,
                MatOp::NoTrans,
                false,
                n,
                rhs,
                lu,
                n,
                x,
                rhs,
                allow_parallel,
                scratch,
            );
        } else {
            // A^H X = B  =>  U^H L^H P X = B
            ctrsm_blocked(
                true,
                true,
                MatOp::ConjTrans,
                false,
                n,
                rhs,
                lu,
                n,
                x,
                rhs,
                allow_parallel,
                scratch,
            );
            ctrsm_blocked(
                true,
                false,
                MatOp::ConjTrans,
                true,
                n,
                rhs,
                lu,
                n,
                x,
                rhs,
                allow_parallel,
                scratch,
            );
            for (k, &p) in pivots.iter().enumerate().rev() {
                let piv = (p - 1) as usize;
                if piv != k {
                    let (a_idx, b_idx) = if k < piv { (k, piv) } else { (piv, k) };
                    let (top, bot) = x.split_at_mut(b_idx * rhs);
                    top[a_idx * rhs..(a_idx + 1) * rhs].swap_with_slice(&mut bot[..rhs]);
                }
            }
        }
    } else if !adjoint {
        ctrsm_blocked(
            false,
            true,
            MatOp::NoTrans,
            false,
            n,
            rhs,
            lu,
            n,
            x,
            n,
            allow_parallel,
            scratch,
        );
        ctrsm_blocked(
            false,
            false,
            MatOp::NoTrans,
            true,
            n,
            rhs,
            lu,
            n,
            x,
            n,
            allow_parallel,
            scratch,
        );
        for row in x.chunks_exact_mut(n) {
            for (k, &p) in pivots.iter().enumerate().rev() {
                let piv = (p - 1) as usize;
                if piv != k {
                    row.swap(k, piv);
                }
            }
        }
    } else {
        // X A^H = B  =>  X U^H L^H P = B
        for row in x.chunks_exact_mut(n) {
            for (k, &p) in pivots.iter().enumerate() {
                let piv = (p - 1) as usize;
                if piv != k {
                    row.swap(k, piv);
                }
            }
        }
        ctrsm_blocked(
            false,
            false,
            MatOp::ConjTrans,
            true,
            n,
            rhs,
            lu,
            n,
            x,
            n,
            allow_parallel,
            scratch,
        );
        ctrsm_blocked(
            false,
            true,
            MatOp::ConjTrans,
            false,
            n,
            rhs,
            lu,
            n,
            x,
            n,
            allow_parallel,
            scratch,
        );
    }
    Ok(())
}

/// Blocked right-looking complex Hermitian Cholesky (`CPOTRF` / `ZPOTRF`).
///
/// - `upper == false`: `A = L L^H`, strict upper triangle zeroed.
/// - `upper == true`: `A = U^H U`, strict lower triangle zeroed.
///
/// Diagonal entries of `L`/`U` are strictly real positive (`im == 0`).
pub(crate) fn ccholesky_blocked<T: LinalgFloat>(
    a: &mut [Complex<T>],
    n: usize,
    upper: bool,
    allow_parallel: bool,
    scratch: &mut ComplexGemmScratch<T>,
) -> i32 {
    if n == 0 {
        return 0;
    }
    let nb = T::BLOCK_SIZE;
    let mut diag_buf: Vec<Complex<T>> = Vec::new();
    let mut panel_buf: Vec<Complex<T>> = Vec::new();

    // Clear the unused triangle up front so both successful and failed (`info > 0`)
    // factorizations return zeroed off-triangle entries, matching PyTorch `cholesky_ex`.
    if !upper {
        for r in 0..n {
            a[r * n + r + 1..(r + 1) * n].fill(Complex::ZERO);
        }
    } else {
        for r in 1..n {
            a[r * n..r * n + r].fill(Complex::ZERO);
        }
    }

    if !upper {
        let mut j = 0;
        while j < n {
            let jb = nb.min(n - j);

            for p in 0..jb {
                let row = j + p;
                let diag_re = a[row * n + row].re;
                if !diag_re.is_finite() {
                    return (row + 1) as i32;
                }
                let mut sum = diag_re;
                for c in 0..p {
                    sum -= a[row * n + j + c].norm_sq();
                }
                if !(sum > T::ZERO && sum.is_finite()) {
                    return (row + 1) as i32;
                }
                let diag = sum.sqrt();
                a[row * n + row] = Complex::from_real(diag);

                for i in p + 1..jb {
                    let ri = j + i;
                    let mut dot = a[ri * n + row];
                    for c in 0..p {
                        dot -= a[ri * n + j + c] * a[row * n + j + c].conj();
                    }
                    a[ri * n + row] = dot.div_real(diag);
                }
            }

            let rem = n - (j + jb);
            if rem > 0 {
                diag_buf.resize(jb * jb, Complex::ZERO);
                for r in 0..jb {
                    diag_buf[r * jb..(r + 1) * jb]
                        .copy_from_slice(&a[(j + r) * n + j..(j + r) * n + j + jb]);
                }
                let (_, bot) = a.split_at_mut((j + jb) * n);
                ctrsm_blocked(
                    false,
                    false,
                    MatOp::ConjTrans,
                    false,
                    jb,
                    rem,
                    &diag_buf,
                    jb,
                    &mut bot[j..],
                    n,
                    allow_parallel,
                    scratch,
                );

                panel_buf.resize(rem * jb, Complex::ZERO);
                for r in 0..rem {
                    panel_buf[r * jb..(r + 1) * jb]
                        .copy_from_slice(&bot[r * n + j..r * n + j + jb]);
                }
                cherk_sub_tri(
                    true,
                    rem,
                    jb,
                    &panel_buf,
                    jb,
                    &mut bot[j + jb..],
                    n,
                    allow_parallel,
                    scratch,
                );
            }

            j += jb;
        }

        for r in 0..n {
            a[r * n + r + 1..(r + 1) * n].fill(Complex::ZERO);
        }
    } else {
        let mut j = 0;
        while j < n {
            let jb = nb.min(n - j);

            for p in 0..jb {
                let col = j + p;
                let diag_re = a[col * n + col].re;
                if !diag_re.is_finite() {
                    return (col + 1) as i32;
                }
                let mut sum = diag_re;
                for r in 0..p {
                    sum -= a[(j + r) * n + col].norm_sq();
                }
                if !(sum > T::ZERO && sum.is_finite()) {
                    return (col + 1) as i32;
                }
                let diag = sum.sqrt();
                a[col * n + col] = Complex::from_real(diag);

                for c in p + 1..jb {
                    let ci = j + c;
                    let mut dot = a[col * n + ci];
                    for r in 0..p {
                        dot -= a[(j + r) * n + col].conj() * a[(j + r) * n + ci];
                    }
                    a[col * n + ci] = dot.div_real(diag);
                }
            }

            let rem = n - (j + jb);
            if rem > 0 {
                diag_buf.resize(jb * jb, Complex::ZERO);
                for r in 0..jb {
                    diag_buf[r * jb..(r + 1) * jb]
                        .copy_from_slice(&a[(j + r) * n + j..(j + r) * n + j + jb]);
                }
                let (top, bot) = a.split_at_mut((j + jb) * n);
                ctrsm_blocked(
                    true,
                    true,
                    MatOp::ConjTrans,
                    false,
                    jb,
                    rem,
                    &diag_buf,
                    jb,
                    &mut top[j * n + j + jb..],
                    n,
                    allow_parallel,
                    scratch,
                );

                panel_buf.resize(jb * rem, Complex::ZERO);
                for r in 0..jb {
                    panel_buf[r * rem..(r + 1) * rem]
                        .copy_from_slice(&top[(j + r) * n + j + jb..(j + r) * n + n]);
                }
                cherk_sub_tri(
                    false,
                    rem,
                    jb,
                    &panel_buf,
                    rem,
                    &mut bot[j + jb..],
                    n,
                    allow_parallel,
                    scratch,
                );
            }

            j += jb;
        }

        for r in 1..n {
            a[r * n..r * n + r].fill(Complex::ZERO);
        }
    }

    0
}

/// LAPACK `CLARFG`/`ZLARFG`-style complex Householder reflector:
/// constructs unitary `H = I - tau v v^H` (with `v[0] = 1`, `v[1..] = tail`)
/// such that `H^H [x0; tail] = [beta; 0]` with **real** `beta`.
fn householder_vec_complex<T: LinalgFloat>(
    x0: Complex<T>,
    tail: &mut [Complex<T>],
) -> (T, Complex<T>) {
    if !x0.is_finite() || tail.iter().any(|v| !v.is_finite()) {
        return (T::from_f64(f64::NAN), Complex::ZERO);
    }

    let mut tail_max = T::ZERO;
    for &v in tail.iter() {
        tail_max = tail_max.max(v.re.abs()).max(v.im.abs());
    }
    if tail_max == T::ZERO && x0.im == T::ZERO {
        return (x0.re, Complex::ZERO);
    }

    // Compute tail norm using its own max-element scale so a tiny nonzero tail
    // (e.g. `1e-200` under `x0 = 1`) never underflows to zero when squared.
    let tail_norm = if tail_max == T::ZERO {
        T::ZERO
    } else {
        let inv_t = T::ONE / tail_max;
        let inv_t_ok = inv_t.is_finite();
        let mut sigma = T::ZERO;
        for &v in tail.iter() {
            let sr = if inv_t_ok {
                v.re * inv_t
            } else {
                v.re / tail_max
            };
            let si = if inv_t_ok {
                v.im * inv_t
            } else {
                v.im / tail_max
            };
            sigma += sr.mul_add(sr, si * si);
        }
        tail_max * sigma.sqrt()
    };

    let s_all = x0.re.abs().max(x0.im.abs()).max(tail_norm);
    if s_all == T::ZERO {
        return (T::ZERO, Complex::ZERO);
    }
    let inv_s = T::ONE / s_all;
    let inv_s_ok = inv_s.is_finite();
    let x0_s = if inv_s_ok {
        x0.scale_real(inv_s)
    } else {
        x0.div_real(s_all)
    };
    let tn_s = if inv_s_ok {
        tail_norm * inv_s
    } else {
        tail_norm / s_all
    };
    let norm_s = x0_s.re.hypot(x0_s.im).hypot(tn_s);
    let beta_s = -norm_s.copysign(x0_s.re);
    let tau = Complex::new((beta_s - x0_s.re) / beta_s, -x0_s.im / beta_s);
    let denom_s = Complex::new(x0_s.re - beta_s, x0_s.im);

    let min_safe = T::MIN_POSITIVE / T::EPSILON;
    let quarter = T::from_f64(0.25);
    if s_all < min_safe {
        for v in tail.iter_mut() {
            let vs = if inv_s_ok {
                v.scale_real(inv_s)
            } else {
                v.div_real(s_all)
            };
            *v = vs.div(denom_s);
        }
    } else if s_all >= T::MAX * quarter {
        let denom_q = denom_s.scale_real(s_all * quarter);
        for v in tail.iter_mut() {
            *v = v.scale_real(quarter).div(denom_q);
        }
    } else {
        let denom = denom_s.scale_real(s_all);
        for v in tail.iter_mut() {
            *v = (*v).div(denom);
        }
    }
    (beta_s * s_all, tau)
}

/// Build the `jb × jb` upper-triangular complex compact WY factor `T` such that
/// `H_0 H_1 ... H_{jb-1} = I - V T V^H`.
fn build_cwy_t<T: LinalgFloat>(
    v: &[Complex<T>],
    rows: usize,
    jb: usize,
    taus: &[Complex<T>],
    t_mat: &mut [Complex<T>],
) {
    t_mat[..jb * jb].fill(Complex::ZERO);
    let mut z = vec![Complex::ZERO; jb];
    for p in 0..jb {
        let tau = taus[p];
        if tau.is_zero() {
            continue;
        }
        // z[0..p] = -tau * V[p..rows, 0..p]^H @ V[p..rows, p]
        for c in 0..p {
            let mut dot = v[p * jb + c].conj(); // V[p, p] == 1
            for r in p + 1..rows {
                dot += v[r * jb + c].conj() * v[r * jb + p];
            }
            z[c] = -(tau * dot);
        }
        for r in 0..p {
            let mut sum = Complex::ZERO;
            for c in r..p {
                sum += t_mat[r * jb + c] * z[c];
            }
            t_mat[r * jb + p] = sum;
        }
        t_mat[p * jb + p] = tau;
    }
}

/// Apply compact WY unitary block reflector from the left to `c` (`rows × cols`, stride `ldc`):
/// - `conj_trans_t == false`: `C <- (I - V T V^H) C`
/// - `conj_trans_t == true`:  `C <- (I - V T^H V^H) C`
#[allow(clippy::too_many_arguments)]
fn apply_cwy_left<T: LinalgFloat>(
    v: &[Complex<T>],
    t_mat: &[Complex<T>],
    rows: usize,
    jb: usize,
    cols: usize,
    conj_trans_t: bool,
    c: &mut [Complex<T>],
    ldc: usize,
    allow_parallel: bool,
    scratch: &mut ComplexGemmScratch<T>,
    w1: &mut Vec<Complex<T>>,
    w2: &mut Vec<Complex<T>>,
) {
    if rows == 0 || cols == 0 || jb == 0 {
        return;
    }
    w1.resize(jb * cols, Complex::ZERO);
    w2.resize(jb * cols, Complex::ZERO);
    cgemm_strided(
        MatOp::ConjTrans,
        MatOp::NoTrans,
        jb,
        cols,
        rows,
        Complex::ONE,
        v,
        jb,
        c,
        ldc,
        Complex::ZERO,
        w1,
        cols,
        allow_parallel,
        scratch,
    );
    cgemm_strided(
        if conj_trans_t {
            MatOp::ConjTrans
        } else {
            MatOp::NoTrans
        },
        MatOp::NoTrans,
        jb,
        cols,
        jb,
        Complex::ONE,
        t_mat,
        jb,
        w1,
        cols,
        Complex::ZERO,
        w2,
        cols,
        allow_parallel,
        scratch,
    );
    cgemm_strided(
        MatOp::NoTrans,
        MatOp::NoTrans,
        rows,
        cols,
        jb,
        Complex::NEG_ONE,
        v,
        jb,
        w2,
        cols,
        Complex::ONE,
        c,
        ldc,
        allow_parallel,
        scratch,
    );
}

/// Blocked complex Householder QR (`CGEQRF`/`ZGEQRF` + `CUNGQR`/`ZUNGQR`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn cqr_blocked<T: LinalgFloat>(
    a: &mut [Complex<T>],
    q_out: Option<&mut [Complex<T>]>,
    r_out: Option<&mut [Complex<T>]>,
    m: usize,
    n: usize,
    q_cols: usize,
    r_rows: usize,
    allow_parallel: bool,
    scratch: &mut ComplexGemmScratch<T>,
) {
    let k = m.min(n);
    let nb = T::BLOCK_SIZE.min(48);

    // Outer overflow/underflow-safe scaling into safe working range rather than unit
    // magnitude so wide dynamic-range matrices (e.g. diag(1e300, 1e-100)) keep small
    // diagonal entries without underflow while still preventing GEMM dot overflow.
    let mut max_abs = T::ZERO;
    for &v in a.iter() {
        if v.is_finite() {
            max_abs = max_abs.max(v.re.abs()).max(v.im.abs());
        }
    }
    let qr_hi = T::MAX / T::from_f64((64 * m.max(n).max(1)) as f64);
    let qr_lo = T::MIN_POSITIVE / T::EPSILON;
    let qr_scale = if max_abs > qr_hi {
        let factor = max_abs / qr_hi;
        div_complex_by_real(a, factor);
        factor
    } else if max_abs > T::ZERO && max_abs < qr_lo {
        let factor = max_abs / T::SAFE_SCALE_MIN;
        div_complex_by_real(a, factor);
        factor
    } else {
        T::ONE
    };

    let mut taus = vec![Complex::ZERO; k];
    let mut col_tail = vec![Complex::ZERO; m];
    let mut v_buf = Vec::new();
    let mut t_buf = Vec::new();
    let mut w1 = Vec::new();
    let mut w2 = Vec::new();

    let mut j = 0;
    while j < k {
        let jb = nb.min(k - j);
        let panel_rows = m - j;

        for p in 0..jb {
            let col = j + p;
            let tail_len = m - col - 1;
            let x0 = a[col * n + col];
            for r in 0..tail_len {
                col_tail[r] = a[(col + 1 + r) * n + col];
            }
            let (beta, tau) = householder_vec_complex(x0, &mut col_tail[..tail_len]);
            a[col * n + col] = Complex::from_real(beta);
            taus[col] = tau;
            for r in 0..tail_len {
                a[(col + 1 + r) * n + col] = col_tail[r];
            }

            if !tau.is_zero() {
                // Apply H_col^H = I - conj(tau) v v^H from the left to remaining panel columns.
                let tau_c = tau.conj();
                for c in col + 1..j + jb {
                    let mut dot = a[col * n + c];
                    for r in 0..tail_len {
                        dot += col_tail[r].conj() * a[(col + 1 + r) * n + c];
                    }
                    let w = tau_c * dot;
                    a[col * n + c] -= w;
                    for r in 0..tail_len {
                        a[(col + 1 + r) * n + c] -= w * col_tail[r];
                    }
                }
            }
        }

        let rem_cols = n - (j + jb);
        if rem_cols > 0 {
            v_buf.resize(panel_rows * jb, Complex::ZERO);
            v_buf.fill(Complex::ZERO);
            for p in 0..jb {
                v_buf[p * jb + p] = Complex::ONE;
                for r in p + 1..panel_rows {
                    v_buf[r * jb + p] = a[(j + r) * n + (j + p)];
                }
            }
            t_buf.resize(jb * jb, Complex::ZERO);
            build_cwy_t(&v_buf, panel_rows, jb, &taus[j..j + jb], &mut t_buf);
            apply_cwy_left(
                &v_buf,
                &t_buf,
                panel_rows,
                jb,
                rem_cols,
                true,
                &mut a[j * n + j + jb..],
                n,
                allow_parallel,
                scratch,
                &mut w1,
                &mut w2,
            );
        }

        j += jb;
    }

    if let Some(r_out) = r_out {
        r_out.fill(Complex::ZERO);
        for r in 0..r_rows.min(m) {
            let start = r.min(n);
            if qr_scale == T::ONE {
                r_out[r * n + start..r * n + n].copy_from_slice(&a[r * n + start..r * n + n]);
            } else {
                for c in start..n {
                    r_out[r * n + c] = a[r * n + c].scale_real(qr_scale);
                }
            }
        }
    }

    if let Some(q_out) = q_out {
        if q_cols == 0 || m == 0 {
            return;
        }
        q_out.fill(Complex::ZERO);
        for i in 0..m.min(q_cols) {
            q_out[i * q_cols + i] = Complex::ONE;
        }
        if k == 0 {
            return;
        }
        let num_blocks = k.div_ceil(nb);
        for blk in (0..num_blocks).rev() {
            let j = blk * nb;
            let jb = nb.min(k - j);
            let panel_rows = m - j;
            let active_cols = q_cols.saturating_sub(j);
            if active_cols == 0 {
                continue;
            }
            v_buf.resize(panel_rows * jb, Complex::ZERO);
            v_buf.fill(Complex::ZERO);
            for p in 0..jb {
                v_buf[p * jb + p] = Complex::ONE;
                for r in p + 1..panel_rows {
                    v_buf[r * jb + p] = a[(j + r) * n + (j + p)];
                }
            }
            t_buf.resize(jb * jb, Complex::ZERO);
            build_cwy_t(&v_buf, panel_rows, jb, &taus[j..j + jb], &mut t_buf);
            apply_cwy_left(
                &v_buf,
                &t_buf,
                panel_rows,
                jb,
                active_cols,
                false,
                &mut q_out[j * q_cols + j..],
                q_cols,
                allow_parallel,
                scratch,
                &mut w1,
                &mut w2,
            );
        }
    }
}

/// Apply a **real** Givens rotation `(c, s)` to two contiguous complex rows `(r0, r1)`
/// of width `width`:
/// - `row[r0]' = c * row[r0] + s * row[r1]`
/// - `row[r1]' = -s * row[r0] + c * row[r1]`
#[inline]
fn apply_real_givens_complex_rows<T: LinalgFloat>(
    mat: &mut [Complex<T>],
    width: usize,
    r0: usize,
    r1: usize,
    c: T,
    s: T,
) {
    debug_assert_ne!(r0, r1);
    let (lo, hi, c_eff, s_eff) = if r0 < r1 {
        (r0, r1, c, s)
    } else {
        (r1, r0, c, -s)
    };
    let (top, bot) = mat.split_at_mut(hi * width);
    let row_lo = &mut top[lo * width..(lo + 1) * width];
    let row_hi = &mut bot[..width];
    for (x, y) in row_lo.iter_mut().zip(row_hi.iter_mut()) {
        let xr = x.re;
        let xi = x.im;
        let yr = y.re;
        let yi = y.im;
        x.re = c_eff.mul_add(xr, s_eff * yr);
        x.im = c_eff.mul_add(xi, s_eff * yi);
        y.re = (-s_eff).mul_add(xr, c_eff * yr);
        y.im = (-s_eff).mul_add(xi, c_eff * yi);
    }
}

/// Complex Hermitian eigendecomposition (`CHEEV` / `ZHEEV`): `A = V diag(w) V^H`.
/// Eigenvalues `w` are strictly real and sorted ascending; columns of `V` are
/// orthonormal complex eigenvectors.
///
/// Reads only the selected triangle (`upper == false` -> lower, `upper == true` -> upper)
/// and treats diagonal entries as real (ignoring diagonal imaginary part per LAPACK `ZHEEV`).
pub(crate) fn ceigh_single<T: LinalgFloat>(
    a: &[Complex<T>],
    w_out: &mut [T],
    v_out: Option<&mut [Complex<T>]>,
    n: usize,
    upper: bool,
    allow_parallel: bool,
    scratch: &mut ComplexGemmScratch<T>,
) -> Result<(), DecompError> {
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        if !a[0].re.is_finite() {
            return Err(DecompError::NonFinite { row: 0, col: 0 });
        }
        w_out[0] = a[0].re;
        if let Some(v) = v_out {
            v[0] = Complex::ONE;
        }
        return Ok(());
    }

    // Hermitianize selected triangle into Z[n, n].
    let mut z = vec![Complex::ZERO; n * n];
    if !upper {
        for i in 0..n {
            let diag_re = a[i * n + i].re;
            if !diag_re.is_finite() {
                return Err(DecompError::NonFinite { row: i, col: i });
            }
            z[i * n + i] = Complex::from_real(diag_re);
            for j in 0..i {
                let v = a[i * n + j];
                if !v.is_finite() {
                    return Err(DecompError::NonFinite { row: i, col: j });
                }
                z[i * n + j] = v;
                z[j * n + i] = v.conj();
            }
        }
    } else {
        for i in 0..n {
            let diag_re = a[i * n + i].re;
            if !diag_re.is_finite() {
                return Err(DecompError::NonFinite { row: i, col: i });
            }
            z[i * n + i] = Complex::from_real(diag_re);
            for j in i + 1..n {
                let v = a[i * n + j];
                if !v.is_finite() {
                    return Err(DecompError::NonFinite { row: i, col: j });
                }
                z[i * n + j] = v;
                z[j * n + i] = v.conj();
            }
        }
    }

    // Split exact independent connected components BEFORE scaling.
    let mut visited = vec![false; n];
    let mut components: Vec<Vec<usize>> = Vec::new();
    let mut queue: Vec<usize> = Vec::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push(start);
        let mut comp = vec![start];
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let row = &z[u * n..(u + 1) * n];
            for (v, &val) in row.iter().enumerate() {
                if !visited[v] && v != u && !val.is_zero() {
                    visited[v] = true;
                    queue.push(v);
                    comp.push(v);
                }
            }
        }
        comp.sort_unstable();
        components.push(comp);
    }

    if components.len() == 1 {
        return ceigh_connected(&mut z, w_out, v_out, n, allow_parallel, scratch);
    }

    let mut all_w = vec![T::ZERO; n];
    let mut all_v_cols = v_out.as_ref().map(|_| vec![Complex::ZERO; n * n]);
    let mut col_cursor = 0usize;

    for comp in components {
        let mc = comp.len();
        if mc == 1 {
            let idx = comp[0];
            all_w[col_cursor] = z[idx * n + idx].re;
            if let Some(cols) = all_v_cols.as_deref_mut() {
                cols[col_cursor * n + idx] = Complex::ONE;
            }
            col_cursor += 1;
        } else {
            let mut sub = vec![Complex::ZERO; mc * mc];
            for (ri, &r_orig) in comp.iter().enumerate() {
                for (ci, &c_orig) in comp.iter().enumerate() {
                    sub[ri * mc + ci] = z[r_orig * n + c_orig];
                }
            }
            let mut sub_w = vec![T::ZERO; mc];
            let mut sub_v = v_out.as_ref().map(|_| vec![Complex::ZERO; mc * mc]);
            ceigh_connected(
                &mut sub,
                &mut sub_w,
                sub_v.as_deref_mut(),
                mc,
                allow_parallel,
                scratch,
            )?;
            for k in 0..mc {
                all_w[col_cursor + k] = sub_w[k];
                if let (Some(cols), Some(sv)) = (all_v_cols.as_deref_mut(), sub_v.as_deref()) {
                    for (ri, &r_orig) in comp.iter().enumerate() {
                        cols[(col_cursor + k) * n + r_orig] = sv[ri * mc + k];
                    }
                }
            }
            col_cursor += mc;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a_i, &b_i| all_w[a_i].total_cmp_val(&all_w[b_i]));
    for (out_idx, &src_idx) in order.iter().enumerate() {
        w_out[out_idx] = all_w[src_idx];
    }
    if let (Some(v_dst), Some(cols)) = (v_out, all_v_cols) {
        for (col_idx, &src_idx) in order.iter().enumerate() {
            let src_col = &cols[src_idx * n..(src_idx + 1) * n];
            for (row_idx, &val) in src_col.iter().enumerate() {
                v_dst[row_idx * n + col_idx] = val;
            }
        }
    }
    Ok(())
}

/// Core Hermitian eigensolver on a single connected component `z[n, n]`:
/// Complex Householder tridiagonalization -> real symmetric tridiagonal ->
/// shared `tridiag_ql_solve` -> unitary eigenvector back-transform.
fn ceigh_connected<T: LinalgFloat>(
    z: &mut [Complex<T>],
    w_out: &mut [T],
    v_out: Option<&mut [Complex<T>]>,
    n: usize,
    allow_parallel: bool,
    scratch: &mut ComplexGemmScratch<T>,
) -> Result<(), DecompError> {
    let mut max_abs = T::ZERO;
    for &val in z.iter() {
        max_abs = max_abs.max(val.re.abs()).max(val.im.abs());
    }
    if max_abs == T::ZERO {
        w_out.fill(T::ZERO);
        if let Some(v) = v_out {
            v.fill(Complex::ZERO);
            for i in 0..n {
                v[i * n + i] = Complex::ONE;
            }
        }
        return Ok(());
    }
    // Scale into [SAFE_SCALE_MIN, SAFE_SCALE_MAX] rather than 1.0 so wide dynamic-range
    // connected components (e.g. 1e300 coupled to 1e-100 via 1e-200) preserve small modes.
    let scale = if max_abs > T::SAFE_SCALE_MAX {
        let factor = max_abs / T::SAFE_SCALE_MAX;
        div_complex_by_real(z, factor);
        factor
    } else if max_abs < T::SAFE_SCALE_MIN {
        let factor = max_abs / T::SAFE_SCALE_MIN;
        div_complex_by_real(z, factor);
        factor
    } else {
        T::ONE
    };

    let mut d = vec![T::ZERO; n];
    let mut e = vec![T::ZERO; n];
    let mut taus = vec![Complex::ZERO; n.saturating_sub(1)];

    // 1. Complex Householder tridiagonalization (blocked ZLATRD + BLAS-3 HER2K for large n).
    let nb = 32usize;
    let mut j = 0;
    let mut v_panel = Vec::new();
    let mut w_panel = Vec::new();
    let mut col_tail = vec![Complex::ZERO; n];
    let mut y_vec = vec![Complex::ZERO; n];

    while j + nb + 1 < n {
        let jb = nb;
        let rem_all = n - j;
        v_panel.resize(rem_all * jb, Complex::ZERO);
        v_panel.fill(Complex::ZERO);
        w_panel.resize(rem_all * jb, Complex::ZERO);
        w_panel.fill(Complex::ZERO);

        for p in 0..jb {
            let i = j + p;
            // Apply pending rank-2 Hermitian updates Z -= V W^H + W V^H to column i (rows i..n).
            for r in p..rem_all {
                let mut acc = z[(j + r) * n + i];
                for l in 0..p {
                    acc -= v_panel[r * jb + l] * w_panel[p * jb + l].conj()
                        + w_panel[r * jb + l] * v_panel[p * jb + l].conj();
                }
                z[(j + r) * n + i] = acc;
            }
            d[i] = z[i * n + i].re;

            let tail_len = n - i - 2;
            let x0 = z[(i + 1) * n + i];
            for r in 0..tail_len {
                col_tail[r] = z[(i + 2 + r) * n + i];
            }
            let (beta, tau) = householder_vec_complex(x0, &mut col_tail[..tail_len]);
            e[i] = beta;
            taus[i] = tau;

            v_panel[(p + 1) * jb + p] = Complex::ONE;
            z[(i + 1) * n + i] = Complex::ONE;
            for r in 0..tail_len {
                let vr = col_tail[r];
                v_panel[(p + 2 + r) * jb + p] = vr;
                z[(i + 2 + r) * n + i] = vr;
            }

            if !tau.is_zero() {
                let m_sub = n - (i + 1);
                // y = Z_raw[i+1..n, i+1..n] @ v
                for r in 0..m_sub {
                    let row = &z[(i + 1 + r) * n + (i + 1)..(i + 1 + r) * n + n];
                    let mut sum = row[0];
                    for c in 1..m_sub {
                        sum += row[c] * col_tail[c - 1];
                    }
                    y_vec[r] = sum;
                }
                // Subtract pending (V W^H + W V^H) @ v for l in 0..p.
                for l in 0..p {
                    let mut dot_w = w_panel[(p + 1) * jb + l].conj();
                    let mut dot_v = v_panel[(p + 1) * jb + l].conj();
                    for r in 1..m_sub {
                        let vr = col_tail[r - 1];
                        dot_w += w_panel[(p + 1 + r) * jb + l].conj() * vr;
                        dot_v += v_panel[(p + 1 + r) * jb + l].conj() * vr;
                    }
                    for r in 0..m_sub {
                        y_vec[r] -= v_panel[(p + 1 + r) * jb + l] * dot_w
                            + w_panel[(p + 1 + r) * jb + l] * dot_v;
                    }
                }
                // rv = Re(v^H @ y) (real because Z_updated is Hermitian).
                let mut rv = y_vec[0].re;
                for r in 1..m_sub {
                    let c_dot = col_tail[r - 1].conj() * y_vec[r];
                    rv += c_dot.re;
                }
                // w = tau * y - 0.5 * |tau|^2 * rv * v
                let alpha = -T::from_f64(0.5) * tau.norm_sq() * rv;
                w_panel[(p + 1) * jb + p] = tau * y_vec[0] + Complex::from_real(alpha);
                for r in 1..m_sub {
                    w_panel[(p + 1 + r) * jb + p] =
                        tau * y_vec[r] + col_tail[r - 1].scale_real(alpha);
                }
            }
        }

        // Trailing BLAS-3 update Z22 -= V2 W2^H + W2 V2^H.
        let trail = n - (j + jb);
        cgemm_strided(
            MatOp::NoTrans,
            MatOp::ConjTrans,
            trail,
            trail,
            jb,
            Complex::NEG_ONE,
            &v_panel[jb * jb..],
            jb,
            &w_panel[jb * jb..],
            jb,
            Complex::ONE,
            &mut z[(j + jb) * n + (j + jb)..],
            n,
            allow_parallel,
            scratch,
        );
        cgemm_strided(
            MatOp::NoTrans,
            MatOp::ConjTrans,
            trail,
            trail,
            jb,
            Complex::NEG_ONE,
            &w_panel[jb * jb..],
            jb,
            &v_panel[jb * jb..],
            jb,
            Complex::ONE,
            &mut z[(j + jb) * n + (j + jb)..],
            n,
            allow_parallel,
            scratch,
        );
        // Keep trailing diagonal strictly real.
        for r in j + jb..n {
            z[r * n + r].im = T::ZERO;
        }

        j += jb;
    }

    // Finish remaining rows [j..n-1] (including i = n - 2 so e[n - 2] becomes real).
    for i in j..n - 1 {
        d[i] = z[i * n + i].re;
        let tail_len = n - i - 2;
        let x0 = z[(i + 1) * n + i];
        for r in 0..tail_len {
            col_tail[r] = z[(i + 2 + r) * n + i];
        }
        let (beta, tau) = householder_vec_complex(x0, &mut col_tail[..tail_len]);
        e[i] = beta;
        taus[i] = tau;
        z[(i + 1) * n + i] = Complex::ONE;
        for r in 0..tail_len {
            z[(i + 2 + r) * n + i] = col_tail[r];
        }
        if !tau.is_zero() && tail_len > 0 {
            let m_sub = n - (i + 1);
            for r in 0..m_sub {
                let row = &z[(i + 1 + r) * n + (i + 1)..(i + 1 + r) * n + n];
                let mut sum = row[0];
                for c in 1..m_sub {
                    sum += row[c] * col_tail[c - 1];
                }
                y_vec[r] = sum;
            }
            let mut rv = y_vec[0].re;
            for r in 1..m_sub {
                rv += (col_tail[r - 1].conj() * y_vec[r]).re;
            }
            let alpha = -T::from_f64(0.5) * tau.norm_sq() * rv;
            // w_r = tau * y_r + alpha * v_r
            y_vec[0] = tau * y_vec[0] + Complex::from_real(alpha);
            for r in 1..m_sub {
                y_vec[r] = tau * y_vec[r] + col_tail[r - 1].scale_real(alpha);
            }
            for r in 0..m_sub {
                let vr = if r == 0 {
                    Complex::ONE
                } else {
                    col_tail[r - 1]
                };
                let wr = y_vec[r];
                let row = &mut z[(i + 1 + r) * n + (i + 1)..(i + 1 + r) * n + n];
                row[0] -= vr * y_vec[0].conj() + wr;
                for c in 1..m_sub {
                    let vc = col_tail[c - 1];
                    row[c] -= vr * y_vec[c].conj() + wr * vc.conj();
                }
                row[r].im = T::ZERO;
            }
        }
    }
    d[n - 1] = z[(n - 1) * n + (n - 1)].re;
    e[n - 1] = T::ZERO;

    // 2. Accumulate unitary Q via compact WY ORGQR (all n - 1 reflectors, including
    //    the 1×1 phase reflector at i = n - 2), then store Q^T (plain transpose)
    //    so eigenvector columns are contiguous rows for real QL Givens rotations.
    let mut q_cols: Option<Vec<Complex<T>>> = if v_out.is_some() {
        let mut q = vec![Complex::ZERO; n * n];
        for i in 0..n {
            q[i * n + i] = Complex::ONE;
        }
        let num_reflectors = n - 1;
        let q_nb = T::BLOCK_SIZE.min(48);
        let mut v_buf = Vec::new();
        let mut t_buf = Vec::new();
        let mut w1 = Vec::new();
        let mut w2 = Vec::new();
        let num_blocks = num_reflectors.div_ceil(q_nb);
        for blk in (0..num_blocks).rev() {
            let start = blk * q_nb;
            let jb = q_nb.min(num_reflectors - start);
            let row0 = start + 1;
            let panel_rows = n - row0;
            v_buf.resize(panel_rows * jb, Complex::ZERO);
            v_buf.fill(Complex::ZERO);
            for p in 0..jb {
                v_buf[p * jb + p] = Complex::ONE;
                for r in p + 1..panel_rows {
                    v_buf[r * jb + p] = z[(row0 + r) * n + (start + p)];
                }
            }
            t_buf.resize(jb * jb, Complex::ZERO);
            build_cwy_t(&v_buf, panel_rows, jb, &taus[start..start + jb], &mut t_buf);
            apply_cwy_left(
                &v_buf,
                &t_buf,
                panel_rows,
                jb,
                panel_rows,
                false,
                &mut q[row0 * n + row0..],
                n,
                allow_parallel,
                scratch,
                &mut w1,
                &mut w2,
            );
        }
        // Plain transpose Q -> Q^T so column k of Q is contiguous row k.
        let mut qt = vec![Complex::ZERO; n * n];
        for r in 0..n {
            for c in 0..n {
                qt[c * n + r] = q[r * n + c];
            }
        }
        Some(qt)
    } else {
        None
    };

    // 3. Reuse the exact shared real symmetric tridiagonal QL solver!
    tridiag_ql_solve(&mut d, &mut e, n, |r0, r1, c, s| {
        if let Some(qt_mat) = q_cols.as_deref_mut() {
            apply_real_givens_complex_rows(qt_mat, n, r0, r1, c, s);
        }
    })?;

    // 4. Sort ascending, rescale, and write V = (Q^T)^T.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a_i, &b_i| d[a_i].total_cmp_val(&d[b_i]));
    for (out_idx, &src_idx) in order.iter().enumerate() {
        w_out[out_idx] = d[src_idx] * scale;
    }
    if let (Some(v_out), Some(qt_mat)) = (v_out, q_cols) {
        for (col_idx, &src_idx) in order.iter().enumerate() {
            let src_row = &qt_mat[src_idx * n..(src_idx + 1) * n];
            for (row_idx, &val) in src_row.iter().enumerate() {
                v_out[row_idx * n + col_idx] = val;
            }
        }
    }
    Ok(())
}

/// Complex Singular Value Decomposition (`CGESVD` / `ZGESVD`): `A = U diag(S) Vh`.
/// Singular values `S` are strictly real, non-negative, and sorted descending.
#[allow(clippy::too_many_arguments)]
pub(crate) fn csvd_single<T: LinalgFloat>(
    a: &[Complex<T>],
    m: usize,
    n: usize,
    full_matrices: bool,
    u_out: Option<&mut [Complex<T>]>,
    s_out: Option<&mut [T]>,
    vh_out: Option<&mut [Complex<T>]>,
    allow_parallel: bool,
    scratch: &mut ComplexGemmScratch<T>,
) -> Result<(), DecompError> {
    let k = m.min(n);
    if k == 0 {
        if let Some(u) = u_out
            && full_matrices
            && m > 0
        {
            u.fill(Complex::ZERO);
            for i in 0..m {
                u[i * m + i] = Complex::ONE;
            }
        }
        if let Some(vh) = vh_out
            && full_matrices
            && n > 0
        {
            vh.fill(Complex::ZERO);
            for i in 0..n {
                vh[i * n + i] = Complex::ONE;
            }
        }
        return Ok(());
    }

    if let Some(idx) = a.iter().position(|v| !v.is_finite()) {
        return Err(DecompError::NonFinite {
            row: idx / n,
            col: idx % n,
        });
    }

    // Wide matrix (m < n): solve A^H = U_t S Vh_t, then A = (Vh_t)^H S (U_t)^H.
    if m < n {
        let mut ah = vec![Complex::ZERO; n * m];
        for r in 0..m {
            for c in 0..n {
                ah[c * m + r] = a[r * n + c].conj();
            }
        }
        let ut_cols = if full_matrices { n } else { k };
        let vht_rows = if full_matrices { m } else { k };
        let mut ut_buf = vh_out.as_ref().map(|_| vec![Complex::ZERO; n * ut_cols]);
        let mut vht_buf = u_out.as_ref().map(|_| vec![Complex::ZERO; vht_rows * m]);
        csvd_tall(
            &ah,
            n,
            m,
            full_matrices,
            ut_buf.as_deref_mut(),
            s_out,
            vht_buf.as_deref_mut(),
            allow_parallel,
            scratch,
        )?;
        if let (Some(u), Some(vht)) = (u_out, vht_buf) {
            for r in 0..vht_rows {
                for c in 0..m {
                    u[c * vht_rows + r] = vht[r * m + c].conj();
                }
            }
        }
        if let (Some(vh), Some(ut)) = (vh_out, ut_buf) {
            for r in 0..n {
                for c in 0..ut_cols {
                    vh[c * n + r] = ut[r * ut_cols + c].conj();
                }
            }
        }
        return Ok(());
    }

    csvd_tall(
        a,
        m,
        n,
        full_matrices,
        u_out,
        s_out,
        vh_out,
        allow_parallel,
        scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn csvd_tall<T: LinalgFloat>(
    a: &[Complex<T>],
    m: usize,
    n: usize,
    full_matrices: bool,
    mut u_out: Option<&mut [Complex<T>]>,
    mut s_out: Option<&mut [T]>,
    mut vh_out: Option<&mut [Complex<T>]>,
    allow_parallel: bool,
    scratch: &mut ComplexGemmScratch<T>,
) -> Result<(), DecompError> {
    debug_assert!(m >= n && n >= 1);
    let u_cols = if full_matrices { m } else { n };

    if n == 1 {
        let mut scale = T::ZERO;
        for &v in a {
            scale = scale.max(v.re.abs()).max(v.im.abs());
        }
        if scale == T::ZERO {
            if let Some(s) = s_out.as_deref_mut() {
                s[0] = T::ZERO;
            }
            if let Some(vh) = vh_out.as_deref_mut() {
                vh[0] = Complex::ONE;
            }
            if let Some(u) = u_out.as_deref_mut() {
                u.fill(Complex::ZERO);
                for i in 0..m.min(u_cols) {
                    u[i * u_cols + i] = Complex::ONE;
                }
            }
            return Ok(());
        }

        let mut u_scaled = a.to_vec();
        div_complex_by_real(&mut u_scaled, scale);
        let mut sum = T::ZERO;
        for &sv in &u_scaled {
            sum += sv.norm_sq();
        }
        let norm_s = sum.sqrt();
        let norm = scale * norm_s;
        if let Some(s) = s_out.as_deref_mut() {
            s[0] = norm;
        }
        if let Some(vh) = vh_out.as_deref_mut() {
            vh[0] = Complex::ONE;
        }
        if let Some(u) = u_out.as_deref_mut() {
            if !full_matrices {
                for (dst, &src) in u.iter_mut().zip(u_scaled.iter()) {
                    *dst = src.div_real(norm_s);
                }
            } else {
                let mut r_dummy = vec![Complex::ZERO; m];
                cqr_blocked(
                    &mut u_scaled,
                    Some(u),
                    Some(&mut r_dummy),
                    m,
                    1,
                    m,
                    m,
                    allow_parallel,
                    scratch,
                );
                // r_dummy[0] is real (from householder_vec_complex); align sign with S[0] >= 0.
                let r0 = r_dummy[0];
                let r0_abs = r0.abs();
                if r0_abs > T::ZERO {
                    let phase = r0.div_real(r0_abs);
                    for r in 0..m {
                        u[r * m] = u[r * m] * phase;
                    }
                }
            }
        }
        return Ok(());
    }

    // Chan's R-SVD pre-reduction for very tall complex matrices.
    if m > 2 * n && n >= 16 {
        let mut a_work = a.to_vec();
        let mut r_mat = vec![Complex::ZERO; n * n];
        if let Some(u) = u_out {
            let mut q_mat = vec![Complex::ZERO; m * u_cols];
            cqr_blocked(
                &mut a_work,
                Some(&mut q_mat),
                Some(&mut r_mat),
                m,
                n,
                u_cols,
                n,
                allow_parallel,
                scratch,
            );
            let mut u_r = vec![Complex::ZERO; n * n];
            csvd_tall_direct(
                &r_mat,
                n,
                n,
                false,
                Some(&mut u_r),
                s_out,
                vh_out,
                allow_parallel,
                scratch,
            )?;
            if full_matrices {
                for r in 0..m {
                    u[r * m + n..(r + 1) * m].copy_from_slice(&q_mat[r * m + n..(r + 1) * m]);
                }
            }
            cgemm_strided(
                MatOp::NoTrans,
                MatOp::NoTrans,
                m,
                n,
                n,
                Complex::ONE,
                &q_mat,
                u_cols,
                &u_r,
                n,
                Complex::ZERO,
                u,
                u_cols,
                allow_parallel,
                scratch,
            );
        } else {
            cqr_blocked(
                &mut a_work,
                None,
                Some(&mut r_mat),
                m,
                n,
                0,
                n,
                allow_parallel,
                scratch,
            );
            csvd_tall_direct(
                &r_mat,
                n,
                n,
                false,
                None,
                s_out,
                vh_out,
                allow_parallel,
                scratch,
            )?;
        }
        return Ok(());
    }

    csvd_tall_direct(
        a,
        m,
        n,
        full_matrices,
        u_out,
        s_out,
        vh_out,
        allow_parallel,
        scratch,
    )
}

/// Complex Householder bidiagonalization (`CGEBRD`/`ZGEBRD`) -> real upper
/// bidiagonal -> shared `bidiag_svd_qr_solve` -> unitary `U` and `Vh`.
#[allow(clippy::too_many_arguments)]
fn csvd_tall_direct<T: LinalgFloat>(
    a_in: &[Complex<T>],
    m: usize,
    n: usize,
    full_matrices: bool,
    u_out: Option<&mut [Complex<T>]>,
    s_out: Option<&mut [T]>,
    vh_out: Option<&mut [Complex<T>]>,
    allow_parallel: bool,
    scratch: &mut ComplexGemmScratch<T>,
) -> Result<(), DecompError> {
    let compute_uv = u_out.is_some() || vh_out.is_some();
    let u_cols = if full_matrices { m } else { n };

    let mut scale = T::ZERO;
    for &v in a_in {
        scale = scale.max(v.re.abs()).max(v.im.abs());
    }
    if scale == T::ZERO {
        if let Some(s) = s_out {
            s.fill(T::ZERO);
        }
        if let Some(u) = u_out {
            u.fill(Complex::ZERO);
            for i in 0..m.min(u_cols) {
                u[i * u_cols + i] = Complex::ONE;
            }
        }
        if let Some(vh) = vh_out {
            vh.fill(Complex::ZERO);
            for i in 0..n {
                vh[i * n + i] = Complex::ONE;
            }
        }
        return Ok(());
    }

    let mut a: Vec<Complex<T>> = a_in.to_vec();
    let scale_factor = if scale > T::SAFE_SCALE_MAX {
        let factor = scale / T::SAFE_SCALE_MAX;
        div_complex_by_real(&mut a, factor);
        factor
    } else if scale < T::SAFE_SCALE_MIN {
        let factor = scale / T::SAFE_SCALE_MIN;
        div_complex_by_real(&mut a, factor);
        factor
    } else {
        T::ONE
    };

    let mut d = vec![T::ZERO; n];
    let mut e = vec![T::ZERO; n];
    let mut tau_q = vec![Complex::ZERO; n];
    let mut tau_p = vec![Complex::ZERO; n.saturating_sub(1)];
    let mut tmp_vec = vec![Complex::ZERO; m.max(n)];

    // 1. Complex Householder bidiagonalization (blocked ZLABRD + BLAS-3 GEMM for n >= 64).
    let nb = 32usize;
    let mut j = 0;
    let mut u_panel = Vec::new();
    let mut v_panel = Vec::new();
    let mut x_panel = Vec::new();
    let mut y_panel = Vec::new();

    while j + nb < n {
        let jb = nb;
        let rem_m = m - j;
        let rem_n = n - j;
        u_panel.resize(rem_m * jb, Complex::ZERO);
        u_panel.fill(Complex::ZERO);
        v_panel.resize(rem_n * jb, Complex::ZERO);
        v_panel.fill(Complex::ZERO);
        x_panel.resize(rem_m * jb, Complex::ZERO);
        x_panel.fill(Complex::ZERO);
        y_panel.resize(rem_n * jb, Complex::ZERO);
        y_panel.fill(Complex::ZERO);

        for p in 0..jb {
            let i = j + p;
            // Apply previous p updates A -= U Y^H + X V^H to column i (rows i..m).
            for r in p..rem_m {
                let mut acc = a[(j + r) * n + i];
                for l in 0..p {
                    acc -= u_panel[r * jb + l] * y_panel[p * jb + l].conj()
                        + x_panel[r * jb + l] * v_panel[p * jb + l].conj();
                }
                a[(j + r) * n + i] = acc;
            }

            // Left reflector Q_i = I - tau_q[i] u u^H so Q_i^H col_i = [d[i]; 0] (real d[i]).
            let col_tail_len = m - i - 1;
            let x0 = a[i * n + i];
            for r in 0..col_tail_len {
                tmp_vec[r] = a[(i + 1 + r) * n + i];
            }
            let (beta_d, tq) = householder_vec_complex(x0, &mut tmp_vec[..col_tail_len]);
            d[i] = beta_d;
            tau_q[i] = tq;
            u_panel[p * jb + p] = Complex::ONE;
            for r in 0..col_tail_len {
                let vr = tmp_vec[r];
                u_panel[(p + 1 + r) * jb + p] = vr;
                a[(i + 1 + r) * n + i] = vr;
            }

            // Y[:, p] = tau_q * A_updated[i..m, i+1..n]^H @ u_p so U Y^H = (tau_q^H u u^H) A.
            if !tq.is_zero() {
                let cols_after = rem_n - (p + 1);
                for c in 0..cols_after {
                    y_panel[(p + 1 + c) * jb + p] = a[i * n + (i + 1 + c)].conj();
                }
                for r in 0..col_tail_len {
                    let ur = tmp_vec[r];
                    if !ur.is_zero() {
                        let a_row = &a[(i + 1 + r) * n + (i + 1)..(i + 1 + r) * n + n];
                        for c in 0..cols_after {
                            y_panel[(p + 1 + c) * jb + p] += a_row[c].conj() * ur;
                        }
                    }
                }
                for l in 0..p {
                    let mut dot_u = u_panel[p * jb + l].conj();
                    let mut dot_x = x_panel[p * jb + l].conj();
                    for r in 0..col_tail_len {
                        let ur = tmp_vec[r];
                        dot_u += u_panel[(p + 1 + r) * jb + l].conj() * ur;
                        dot_x += x_panel[(p + 1 + r) * jb + l].conj() * ur;
                    }
                    for c in 0..cols_after {
                        let idx = (p + 1 + c) * jb;
                        let yl = y_panel[idx + l];
                        y_panel[idx + p] -= yl * dot_u + v_panel[idx + l] * dot_x;
                    }
                }
                for c in 0..cols_after {
                    let idx = (p + 1 + c) * jb + p;
                    y_panel[idx] = tq * y_panel[idx];
                }
            }

            // Update row i (cols i+1..n): A -= sum_{l<=p} U_l Y_l^H + sum_{l<p} X_l V_l^H.
            for c in p + 1..rem_n {
                let mut acc = a[i * n + (j + c)];
                for l in 0..=p {
                    acc -= u_panel[p * jb + l] * y_panel[c * jb + l].conj();
                }
                for l in 0..p {
                    acc -= x_panel[p * jb + l] * v_panel[c * jb + l].conj();
                }
                a[i * n + (j + c)] = acc;
            }

            // Right reflector P_i = I - tau_p[i] v v^H so row_i @ P_i = [e[i], 0, ...] (real e[i]).
            // Compute reflector on conj(row_i)!
            let row_tail_len = n - i - 2;
            let r0 = a[i * n + i + 1].conj();
            for c in 0..row_tail_len {
                tmp_vec[c] = a[i * n + i + 2 + c].conj();
            }
            let (beta_e, tp) = householder_vec_complex(r0, &mut tmp_vec[..row_tail_len]);
            e[i] = beta_e;
            tau_p[i] = tp;
            v_panel[(p + 1) * jb + p] = Complex::ONE;
            for c in 0..row_tail_len {
                let vr = tmp_vec[c];
                v_panel[(p + 2 + c) * jb + p] = vr;
                // Store v (not conj(v)) along row i for ORGQR of P = P_0 ... P_{n-2}.
                a[i * n + i + 2 + c] = vr;
            }

            // X[:, p] = tau_p * A_updated[i+1..m, i+1..n] @ v_p so X V^H = A (tau_p v v^H).
            if !tp.is_zero() {
                let rows_after = rem_m - (p + 1);
                for r in 0..rows_after {
                    let a_row = &a[(i + 1 + r) * n + (i + 1)..(i + 1 + r) * n + n];
                    let mut sum = a_row[0];
                    for c in 0..row_tail_len {
                        sum += a_row[1 + c] * tmp_vec[c];
                    }
                    x_panel[(p + 1 + r) * jb + p] = sum;
                }
                for l in 0..=p {
                    let mut dot_y = y_panel[(p + 1) * jb + l].conj();
                    for c in 0..row_tail_len {
                        dot_y += y_panel[(p + 2 + c) * jb + l].conj() * tmp_vec[c];
                    }
                    for r in 0..rows_after {
                        let idx = (p + 1 + r) * jb;
                        x_panel[idx + p] -= u_panel[idx + l] * dot_y;
                    }
                }
                for l in 0..p {
                    let mut dot_v = v_panel[(p + 1) * jb + l].conj();
                    for c in 0..row_tail_len {
                        dot_v += v_panel[(p + 2 + c) * jb + l].conj() * tmp_vec[c];
                    }
                    for r in 0..rows_after {
                        let idx = (p + 1 + r) * jb;
                        let xl = x_panel[idx + l];
                        x_panel[idx + p] -= xl * dot_v;
                    }
                }
                for r in 0..rows_after {
                    let idx = (p + 1 + r) * jb + p;
                    x_panel[idx] = tp * x_panel[idx];
                }
            }
        }

        let trail_m = m - (j + jb);
        let trail_n = n - (j + jb);
        if trail_m > 0 && trail_n > 0 {
            cgemm_strided(
                MatOp::NoTrans,
                MatOp::ConjTrans,
                trail_m,
                trail_n,
                jb,
                Complex::NEG_ONE,
                &u_panel[jb * jb..],
                jb,
                &y_panel[jb * jb..],
                jb,
                Complex::ONE,
                &mut a[(j + jb) * n + (j + jb)..],
                n,
                allow_parallel,
                scratch,
            );
            cgemm_strided(
                MatOp::NoTrans,
                MatOp::ConjTrans,
                trail_m,
                trail_n,
                jb,
                Complex::NEG_ONE,
                &x_panel[jb * jb..],
                jb,
                &v_panel[jb * jb..],
                jb,
                Complex::ONE,
                &mut a[(j + jb) * n + (j + jb)..],
                n,
                allow_parallel,
                scratch,
            );
        }

        j += jb;
    }

    // Unblocked complex bidiagonalization for remaining columns [j..n].
    for i in j..n {
        let col_tail_len = m - i - 1;
        let x0 = a[i * n + i];
        for r in 0..col_tail_len {
            tmp_vec[r] = a[(i + 1 + r) * n + i];
        }
        let (beta_d, tq) = householder_vec_complex(x0, &mut tmp_vec[..col_tail_len]);
        d[i] = beta_d;
        tau_q[i] = tq;
        for r in 0..col_tail_len {
            a[(i + 1 + r) * n + i] = tmp_vec[r];
        }
        if !tq.is_zero() && i + 1 < n {
            let tq_c = tq.conj();
            for c in i + 1..n {
                let mut dot = a[i * n + c];
                for r in 0..col_tail_len {
                    dot += tmp_vec[r].conj() * a[(i + 1 + r) * n + c];
                }
                let w = tq_c * dot;
                a[i * n + c] -= w;
                for r in 0..col_tail_len {
                    a[(i + 1 + r) * n + c] -= w * tmp_vec[r];
                }
            }
        }

        if i + 1 < n {
            let row_tail_len = n - i - 2;
            let r0 = a[i * n + i + 1].conj();
            for c in 0..row_tail_len {
                tmp_vec[c] = a[i * n + i + 2 + c].conj();
            }
            let (beta_e, tp) = householder_vec_complex(r0, &mut tmp_vec[..row_tail_len]);
            e[i] = beta_e;
            tau_p[i] = tp;
            for c in 0..row_tail_len {
                a[i * n + i + 2 + c] = tmp_vec[c];
            }
            if !tp.is_zero() && i + 1 < m {
                for r in i + 1..m {
                    let row = &mut a[r * n + i + 1..r * n + n];
                    let mut dot = row[0];
                    for c in 0..row_tail_len {
                        dot += row[1 + c] * tmp_vec[c];
                    }
                    let w = tp * dot;
                    row[0] -= w;
                    for c in 0..row_tail_len {
                        row[1 + c] -= w * tmp_vec[c].conj();
                    }
                }
            }
        }
    }
    e[n - 1] = T::ZERO;

    // 2. Accumulate unitary U (stored as plain transpose U^T so columns are rows)
    //    and Vh = P^H via blocked compact WY ORGQR.
    let mut ut: Option<Vec<Complex<T>>> = if compute_uv && u_out.is_some() {
        let mut u = vec![Complex::ZERO; m * u_cols];
        for i in 0..m.min(u_cols) {
            u[i * u_cols + i] = Complex::ONE;
        }
        let q_nb = T::BLOCK_SIZE.min(48);
        let mut v_buf = Vec::new();
        let mut t_buf = Vec::new();
        let mut w1 = Vec::new();
        let mut w2 = Vec::new();
        let num_blocks = n.div_ceil(q_nb);
        for blk in (0..num_blocks).rev() {
            let start = blk * q_nb;
            let jb = q_nb.min(n - start);
            let panel_rows = m - start;
            let active_cols = u_cols - start;
            v_buf.resize(panel_rows * jb, Complex::ZERO);
            v_buf.fill(Complex::ZERO);
            for p in 0..jb {
                v_buf[p * jb + p] = Complex::ONE;
                for r in p + 1..panel_rows {
                    v_buf[r * jb + p] = a[(start + r) * n + (start + p)];
                }
            }
            t_buf.resize(jb * jb, Complex::ZERO);
            build_cwy_t(
                &v_buf,
                panel_rows,
                jb,
                &tau_q[start..start + jb],
                &mut t_buf,
            );
            apply_cwy_left(
                &v_buf,
                &t_buf,
                panel_rows,
                jb,
                active_cols,
                false,
                &mut u[start * u_cols + start..],
                u_cols,
                allow_parallel,
                scratch,
                &mut w1,
                &mut w2,
            );
        }
        // Plain transpose U -> U^T.
        let mut ut_mat = vec![Complex::ZERO; u_cols * m];
        for r in 0..m {
            for c in 0..u_cols {
                ut_mat[c * m + r] = u[r * u_cols + c];
            }
        }
        Some(ut_mat)
    } else {
        None
    };

    let mut vh: Option<Vec<Complex<T>>> = if compute_uv && vh_out.is_some() {
        let mut p_mat = vec![Complex::ZERO; n * n];
        for i in 0..n {
            p_mat[i * n + i] = Complex::ONE;
        }
        // All n - 1 right reflectors (including the 1×1 phase reflector at i = n - 2).
        let num_right = n - 1;
        let q_nb = T::BLOCK_SIZE.min(48);
        let mut v_buf = Vec::new();
        let mut t_buf = Vec::new();
        let mut w1 = Vec::new();
        let mut w2 = Vec::new();
        let num_blocks = num_right.div_ceil(q_nb);
        for blk in (0..num_blocks).rev() {
            let start = blk * q_nb;
            let jb = q_nb.min(num_right - start);
            let row0 = start + 1;
            let panel_rows = n - row0;
            v_buf.resize(panel_rows * jb, Complex::ZERO);
            v_buf.fill(Complex::ZERO);
            for p in 0..jb {
                v_buf[p * jb + p] = Complex::ONE;
                for r in p + 1..panel_rows {
                    v_buf[r * jb + p] = a[(start + p) * n + (row0 + r)];
                }
            }
            t_buf.resize(jb * jb, Complex::ZERO);
            build_cwy_t(
                &v_buf,
                panel_rows,
                jb,
                &tau_p[start..start + jb],
                &mut t_buf,
            );
            apply_cwy_left(
                &v_buf,
                &t_buf,
                panel_rows,
                jb,
                panel_rows,
                false,
                &mut p_mat[row0 * n + row0..],
                n,
                allow_parallel,
                scratch,
                &mut w1,
                &mut w2,
            );
        }
        // Vh = P^H (conjugate transpose of P).
        let mut vh_mat = vec![Complex::ZERO; n * n];
        for r in 0..n {
            for c in 0..n {
                vh_mat[c * n + r] = p_mat[r * n + c].conj();
            }
        }
        Some(vh_mat)
    } else {
        None
    };

    // 3. Reuse the exact shared real relative-accuracy bidiagonal QR SVD solver!
    bidiag_svd_qr_solve(
        &mut d,
        &mut e,
        n,
        |r0, r1, c, s| {
            if let Some(ut_mat) = ut.as_deref_mut() {
                apply_real_givens_complex_rows(ut_mat, m, r0, r1, c, s);
            }
        },
        |r0, r1, c, s| {
            if let Some(vh_mat) = vh.as_deref_mut() {
                apply_real_givens_complex_rows(vh_mat, n, r0, r1, c, s);
            }
        },
    )?;

    // 4. Make singular values non-negative, rescale, and sort descending.
    for i in 0..n {
        if d[i] < T::ZERO {
            d[i] = -d[i];
            if let Some(ut_mat) = ut.as_deref_mut() {
                for v in &mut ut_mat[i * m..(i + 1) * m] {
                    *v = -*v;
                }
            } else if let Some(vh_mat) = vh.as_deref_mut() {
                for v in &mut vh_mat[i * n..(i + 1) * n] {
                    *v = -*v;
                }
            }
        }
        d[i] *= scale_factor;
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a_i, &b_i| d[b_i].total_cmp_val(&d[a_i]));

    if let Some(s) = s_out {
        for (out_idx, &src_idx) in order.iter().enumerate() {
            s[out_idx] = d[src_idx];
        }
    }
    if let (Some(u), Some(ut_mat)) = (u_out, ut) {
        for (col_idx, &src_idx) in order.iter().enumerate() {
            let src_row = &ut_mat[src_idx * m..(src_idx + 1) * m];
            for (row_idx, &val) in src_row.iter().enumerate() {
                u[row_idx * u_cols + col_idx] = val;
            }
        }
        for col_idx in n..u_cols {
            let src_row = &ut_mat[col_idx * m..(col_idx + 1) * m];
            for (row_idx, &val) in src_row.iter().enumerate() {
                u[row_idx * u_cols + col_idx] = val;
            }
        }
    }
    if let (Some(vh_dst), Some(vh_mat)) = (vh_out, vh) {
        for (row_idx, &src_idx) in order.iter().enumerate() {
            vh_dst[row_idx * n..(row_idx + 1) * n]
                .copy_from_slice(&vh_mat[src_idx * n..(src_idx + 1) * n]);
        }
    }
    Ok(())
}
